"""Optional deterministic mode for network training (off by default).

Existing results were produced without it. Enabling it makes repeated runs of one seed
identical on the same machine and software stack; it does not make results identical
across platforms or PyTorch versions.
"""

import os
import random

import numpy as np
import torch

_ENABLED = False


def enable(on: bool = True) -> None:
    """Turn deterministic mode on or off for subsequent training calls."""
    global _ENABLED
    _ENABLED = bool(on)
    if _ENABLED:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
    else:
        torch.use_deterministic_algorithms(False)


def is_enabled() -> bool:
    return _ENABLED


def seed_all(seed: int) -> None:
    """Seed python, numpy and torch (sklearn models take random_state=seed directly)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if _ENABLED:
        random.seed(seed)
        torch.cuda.manual_seed_all(seed)
