"""Dataset loading. Small vision datasets are kept as uint8 tensors and moved to GPU
by the trainer, so the training loop never waits on a DataLoader.

Split policy (fixes internal review DECISIONS L-04):
  * fit  : the training split minus the validation carve-out
  * val  : `val_size` examples carved out of the TRAINING split; this is the only
           accuracy a practitioner can observe online at checkpoint t
  * test : the official test split, used ONLY as the final ranking ground truth
Keeping val and test disjoint is what makes the detector claims leakage-free.
"""
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

from common import DATA_ROOT

META = {
    "cifar10": dict(n_classes=10, in_ch=3, size=32,
                    mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)),
    "cifar100": dict(n_classes=100, in_ch=3, size=32,
                     mean=(0.5071, 0.4865, 0.4409), std=(0.2673, 0.2564, 0.2762)),
    "svhn": dict(n_classes=10, in_ch=3, size=32,
                 mean=(0.4377, 0.4438, 0.4728), std=(0.1980, 0.2010, 0.1970)),
    "mnist": dict(n_classes=10, in_ch=1, size=28,
                  mean=(0.1307,), std=(0.3081,)),
    "fashion": dict(n_classes=10, in_ch=1, size=28,
                    mean=(0.2860,), std=(0.3530,)),
}


def _to_tensors(ds):
    """Handle PIL-backed torchvision datasets: -> uint8 tensors [N,C,H,W]."""
    arr = np.stack([np.array(x, copy=True) for x, _ in ds])
    ys = torch.tensor([int(y) for _, y in ds], dtype=torch.long)
    if arr.ndim == 4:                       # HWC
        xs = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    elif arr.ndim == 3:                     # HW (grayscale)
        xs = torch.from_numpy(arr).unsqueeze(1).contiguous()
    else:
        raise ValueError(f"unexpected sample shape {arr.shape}")
    if xs.dtype != torch.uint8:
        xs = xs.to(torch.uint8)
    return xs, ys


# Fixed split seed: the validation carve-out and its ordering must be IDENTICAL for
# every run in every pool, otherwise per-sample paired tests (McNemar) in exp/fcr.py
# compare correctness on different samples and are mathematically invalid.
# (an earlier internal review, reproducibility F1/F2)
SPLIT_SEED = 12345


def load_dataset(name: str, max_train: int | None = None, max_test: int | None = None,
                 seed: int = 0, val_size: int = 5000) -> dict:
    root = str(DATA_ROOT)
    Path(root).mkdir(parents=True, exist_ok=True)
    if name == "cifar10":
        tr = datasets.CIFAR10(root, train=True, download=True)
        te = datasets.CIFAR10(root, train=False, download=True)
    elif name == "cifar100":
        tr = datasets.CIFAR100(root, train=True, download=True)
        te = datasets.CIFAR100(root, train=False, download=True)
    elif name == "svhn":
        tr = datasets.SVHN(root, split="train", download=True)
        te = datasets.SVHN(root, split="test", download=True)
    elif name == "mnist":
        tr = datasets.MNIST(root, train=True, download=True)
        te = datasets.MNIST(root, train=False, download=True)
    elif name == "fashion":
        tr = datasets.FashionMNIST(root, train=True, download=True)
        te = datasets.FashionMNIST(root, train=False, download=True)
    else:
        raise ValueError(f"unknown dataset {name}")

    xtr_all, ytr_all = _to_tensors(tr)
    xte, yte = _to_tensors(te)

    # A cap on the number of training/test examples must not change WHICH examples are
    # used from run to run: the validation carve-out below is drawn from xtr_all, and the
    # per-sample paired tests (McNemar) are only valid if every run sees the same
    # validation images. an earlier round: this used the run `seed` (and seed+1 for test), so any
    # --max-train run silently broke that invariant; the fixed SPLIT_SEED family is used
    # instead. `seed` is kept in the signature for callers but no longer affects the split.
    if max_train is not None and xtr_all.shape[0] > max_train:
        g = torch.Generator().manual_seed(SPLIT_SEED)
        idx = torch.randperm(xtr_all.shape[0], generator=g)[:max_train]
        xtr_all, ytr_all = xtr_all[idx], ytr_all[idx]
    if max_test is not None and xte.shape[0] > max_test:
        g = torch.Generator().manual_seed(SPLIT_SEED + 1)
        idx = torch.randperm(xte.shape[0], generator=g)[:max_test]
        xte, yte = xte[idx], yte[idx]

    # carve validation out of the training split (disjoint from test).
    # SPLIT_SEED is deliberately NOT derived from the run seed: every run must see
    # the same validation samples, otherwise the per-sample paired tests in
    # exp/fcr.py compare correctness on different samples and are invalid.
    g = torch.Generator().manual_seed(SPLIT_SEED)
    n = xtr_all.shape[0]
    val_size = min(int(val_size), max(1, n // 5))
    perm = torch.randperm(n, generator=g)
    va_idx, fit_idx = perm[:val_size], perm[val_size:]
    xva, yva = xtr_all[va_idx], ytr_all[va_idx]
    xtr, ytr = xtr_all[fit_idx], ytr_all[fit_idx]

    meta = dict(META[name])
    meta.update(name=name, n_train=int(xtr.shape[0]), n_val=int(xva.shape[0]),
                n_test=int(xte.shape[0]), split_seed=SPLIT_SEED)
    return dict(Xtr=xtr, ytr=ytr, Xva=xva, yva=yva, Xte=xte, yte=yte,
                va_idx=va_idx, meta=meta)
