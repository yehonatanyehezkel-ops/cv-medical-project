"""Small helpers shared by every script."""
import random
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def set_seed(seed: int = 42) -> None:
    """Make runs reproducible (same seed -> same results)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Use the GPU when there is one (e.g. on Colab), otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
