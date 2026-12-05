"""Utilities for setting random seeds so experiments are reproducible."""

import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for Python, NumPy, and PyTorch.

    Args:
        seed: Integer seed value to use across all random number generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Make cuDNN operations deterministic where possible
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
