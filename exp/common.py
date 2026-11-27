"""Shared utilities: seeding, device, logging."""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
RESULTS_ROOT = PROJECT_ROOT / "results"


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed every RNG and (optionally) request deterministic kernels.

    an earlier internal review (reproducibility F1): the original version set only four RNGs and
    left cuDNN/CuBLAS free to pick different algorithms per run, so "seed variance"
    mixed algorithmic nondeterminism with genuine seed variance.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def env_fingerprint() -> dict:
    """Everything needed to know whether a rerun happens under the same stack."""
    import platform
    import torch
    d = dict(python=platform.python_version(), torch=torch.__version__,
             cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
             platform=platform.platform())
    try:
        d["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        d["gpu"] = None
    return d


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class JsonlLogger:
    """Append-only jsonl writer; one dict per line."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, row: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list:
    rows = []
    p = Path(path)
    if not p.exists():
        return rows
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def config_sha256(cfg: dict) -> str:
    """Stable hash of a run configuration, used to make resume honest."""
    import hashlib
    payload = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def elapsed(self) -> float:
        return time.time() - self.t0
