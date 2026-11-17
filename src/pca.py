"""PCA baseline: a linear "autoencoder".  Owner: student A.

PCA keeps the k directions that best explain the normal training images
(the bottleneck), then reconstructs each image from those k numbers.
The anomaly score is the same as for the autoencoder: mean squared error.

Run:  python -m src.pca --components 64
"""
import argparse
import json

import numpy as np
from sklearn.decomposition import PCA

from src.data import load_all, normal_only
from src.evaluate import choose_threshold, evaluate, print_report
from src.utils import RESULTS_DIR, set_seed


def fit_pca(normal_images: np.ndarray, n_components: int) -> PCA:
    flat = normal_images.reshape(len(normal_images), -1)
    return PCA(n_components=n_components, random_state=42).fit(flat)


def reconstruct(pca: PCA, images: np.ndarray) -> np.ndarray:
    flat = images.reshape(len(images), -1)
    recon = pca.inverse_transform(pca.transform(flat))
    return np.clip(recon, 0.0, 1.0).reshape(images.shape)


def anomaly_scores(images: np.ndarray, recon: np.ndarray) -> np.ndarray:
    """s(I) = mean over pixels of (I - I_hat)^2, one number per image."""
    return ((images - recon) ** 2).mean(axis=(1, 2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--components", type=int, default=64)
    args = parser.parse_args()

    set_seed(42)
    splits = load_all(args.size)
    pca = fit_pca(normal_only(splits["train"]), args.components)

    scores = {}
    for name in ("val", "test"):
        s = splits[name]
        scores[name] = anomaly_scores(s.images, reconstruct(pca, s.images))

    threshold = choose_threshold(scores["val"], splits["val"].labels)
    result = evaluate(scores["test"], splits["test"].labels, threshold)
    print_report(f"PCA k={args.components} (test)", result)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"pca_k{args.components}_size{args.size}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
