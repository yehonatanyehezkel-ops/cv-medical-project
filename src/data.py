"""Loading PneumoniaMNIST.  Owner: student A.

Labels: 0 = normal, 1 = pneumonia.
Images are returned as float32 arrays of shape (N, H, W) scaled to [0, 1].

Run `python -m src.data` to download the data and print a summary.
"""
from dataclasses import dataclass

import numpy as np
from medmnist import PneumoniaMNIST

from src.utils import DATA_DIR

NORMAL, PNEUMONIA = 0, 1


@dataclass
class Split:
    images: np.ndarray  # (N, H, W) float32 in [0, 1]
    labels: np.ndarray  # (N,) int, 0 = normal, 1 = pneumonia


def load_split(split: str, size: int = 64) -> Split:
    """Load one of the official splits: "train", "val" or "test"."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds = PneumoniaMNIST(split=split, download=True, size=size, root=str(DATA_DIR))
    images = ds.imgs.astype(np.float32) / 255.0
    labels = ds.labels.reshape(-1).astype(np.int64)
    return Split(images, labels)


def load_all(size: int = 64) -> dict:
    """Load train, val and test at once."""
    return {s: load_split(s, size) for s in ("train", "val", "test")}


def normal_only(split: Split) -> np.ndarray:
    """Keep only the normal images.  The autoencoder is trained on these alone."""
    return split.images[split.labels == NORMAL]


def summary(splits: dict) -> None:
    for name, s in splits.items():
        n_normal = int((s.labels == NORMAL).sum())
        n_pneu = int((s.labels == PNEUMONIA).sum())
        print(f"{name:5s}: {len(s.labels):5d} images | normal {n_normal:5d} | "
              f"pneumonia {n_pneu:5d} | shape {s.images.shape[1:]}")


if __name__ == "__main__":
    summary(load_all(size=64))
