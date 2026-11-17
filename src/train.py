"""Train the autoencoder on NORMAL images only, then evaluate it.  Owner: student B.

- Training data: normal images from the train split.
- Early stopping: reconstruction loss on the normal images of the val split.
- Threshold: chosen on the whole val split (normal + pneumonia), applied to test.

Run:  python -m src.train --epochs 30 --latent-channels 4
"""
import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import load_all, normal_only
from src.evaluate import choose_threshold, evaluate, print_report
from src.model import ConvAutoencoder, anomaly_scores, reconstruct
from src.utils import RESULTS_DIR, get_device, set_seed


def make_loader(images: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    x = torch.from_numpy(images).unsqueeze(1)  # (N, 1, H, W)
    return DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=shuffle)


def train(model, train_imgs, val_imgs, device, epochs=30, lr=1e-3, batch_size=64, patience=5):
    """Minimise MSE between input and reconstruction.  Keeps the best weights on val."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    train_loader = make_loader(train_imgs, batch_size, shuffle=True)
    val_loader = make_loader(val_imgs, batch_size, shuffle=False)

    history = {"train_loss": [], "val_loss": []}
    best_val, best_state, bad_epochs = float("inf"), None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for (x,) in train_loader:
            x = x.to(device)
            loss = loss_fn(model(x), x)  # the input is its own target
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        train_loss = total / len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_loss = sum(loss_fn(model(x.to(device)), x.to(device)).item() * len(x)
                           for (x,) in val_loader) / len(val_loader.dataset)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"epoch {epoch:3d} | train {train_loss:.5f} | val {val_loss:.5f}")

        if val_loss < best_val:
            best_val, bad_epochs = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stopping (no improvement for {patience} epochs)")
                break

    model.load_state_dict(best_state)
    return history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=64, help="image size; the model expects 64")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latent-channels", type=int, default=4)
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    print(f"device: {device}")

    splits = load_all(args.size)
    train_normal = normal_only(splits["train"])
    val_normal = normal_only(splits["val"])
    print(f"training on {len(train_normal)} normal images, early stopping on {len(val_normal)}")

    model = ConvAutoencoder(latent_channels=args.latent_channels)
    history = train(model, train_normal, val_normal, device,
                    epochs=args.epochs, lr=args.lr, batch_size=args.batch_size)

    scores = {}
    for name in ("val", "test"):
        imgs = splits[name].images
        scores[name] = anomaly_scores(imgs, reconstruct(model, imgs, device))

    threshold = choose_threshold(scores["val"], splits["val"].labels)
    result = evaluate(scores["test"], splits["test"].labels, threshold)
    print_report(f"AE C={args.latent_channels} (test)", result)

    RESULTS_DIR.mkdir(exist_ok=True)
    tag = f"ae_c{args.latent_channels}_size{args.size}"
    torch.save(model.state_dict(), RESULTS_DIR / f"{tag}.pt")
    (RESULTS_DIR / f"{tag}.json").write_text(json.dumps({**result, "history": history}, indent=2))
    print(f"saved results/{tag}.pt and results/{tag}.json")


if __name__ == "__main__":
    main()
