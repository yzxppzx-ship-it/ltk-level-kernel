"""Probe-size bias of the participation-ratio estimate of d_eff.

The paper promises a sample-size invariance check for the effective-dimension estimate
(participation ratio is known to be biased at finite sample size). This script trains a
small CIFAR-100 model for a short budget and then recomputes d_eff on probe subsets of
increasing size, from 250 to the full test set. If the estimate has converged by the
2000-sample probe used throughout the paper, the reported d_eff values are comparable
across configurations; if not, the bias moves with probe size and must be reported.

Output: results/probe_size_check.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS_ROOT, get_device, set_seed  # noqa: E402
from data import load_dataset  # noqa: E402
from models import build_model  # noqa: E402
from spectral import embed_dataset, spectrum_metrics  # noqa: E402
from train import make_prep, rand_crop_flip  # noqa: E402

PROBE_SIZES = [250, 500, 1000, 2000, 5000, 10000]


def main():
    dev = get_device()
    set_seed(0)
    data = load_dataset("cifar100", max_train=20000)
    prep = make_prep(data["meta"], dev)
    Xtr, ytr = data["Xtr"].to(dev), data["ytr"].to(dev)
    Xte = data["Xte"].to(dev)
    model = build_model("resnet", 3, 100, width=1.0, depth="r14").to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9, nesterov=True)
    epochs = 15
    bs = 256
    print(f"training {epochs} epochs on {Xtr.shape[0]} images ...", flush=True)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(Xtr.shape[0], device=dev)
        for bi in range(Xtr.shape[0] // bs):
            idx = perm[bi * bs:(bi + 1) * bs]
            xb = rand_crop_flip(prep(Xtr[idx]))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(xb), ytr[idx])
            loss.backward()
            opt.step()
    # embedding on the full test set once, then subsample
    F_all = embed_dataset(model, Xte, prep, bs=1024)
    print("full embedding:", tuple(F_all.shape), flush=True)

    rng = np.random.default_rng(0)
    rows = []
    for n in PROBE_SIZES:
        n = min(n, F_all.shape[0])
        reps = 20 if n < F_all.shape[0] else 1
        vals = []
        for _ in range(reps):
            idx = rng.choice(F_all.shape[0], size=n, replace=False)
            m = spectrum_metrics(F_all[idx])
            vals.append(m["deff"])
        rows.append(dict(probe_n=n, reps=reps,
                         deff_mean=round(float(np.mean(vals)), 4),
                         deff_sd=round(float(np.std(vals, ddof=1)) if reps > 1 else 0.0, 4),
                         rel_bias_vs_full=None))
    full = rows[-1]["deff_mean"]
    for r in rows:
        r["rel_bias_vs_full"] = round((r["deff_mean"] - full) / full, 4) if full else None
    out = RESULTS_ROOT / "probe_size_check.json"
    out.write_text(json.dumps(dict(model="resnet-r14", dataset="cifar100",
                                   epochs=epochs, rows=rows), indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
    print(f"\nwrote {out}")
    print("reading: rel_bias_vs_full is the fractional bias of the participation ratio at "
          "that probe size relative to the full test set; the paper uses 2000 samples, so a "
          "small bias there means the reported d_eff values are comparable across pools.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
