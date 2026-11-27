"""LC-PFN as a deployable learned opponent for early model selection.

Why this file exists: the paper cites LC-PFN (Adriaensen et al., NeurIPS 2023) as the
state-of-the-art learning-curve extrapolator, and rounds 5-8 of review kept asking why it is
never run.  The obstacles were environmental, not scientific: the PyPI package refuses
Python 3.14 (`requires-python <3.12`), and the released checkpoints are pickled torch modules
that PyTorch >= 2.6 refuses to load without `weights_only=False`.  Both are worked around here
without touching the installed environment:

  * the package is imported from a vendored source tree (`_lcpfn_src/...`) via sys.path;
  * the checkpoint is loaded by temporarily restoring the pre-2.6 `torch.load` default.

The ranker is deployable by construction: it sees only the validation-accuracy prefix (an
online observable) and predicts that curve's endpoint.  The endpoint is used as a *score*, and
the pool's final TEST accuracy remains the untouched ground truth.

Output: results/lcpfn_ranker.json
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "_lcpfn_src" / "automl-lcpfn-db93c7c"))

from common import RESULTS_ROOT  # noqa: E402
from reliability import exact_signflip, holm  # noqa: E402

POOLS = [("cifar10", "cross"), ("cifar100", "cross"), ("cifar100", "sep2"),
         ("cifar100", "vit")]
MODEL = os.environ.get("LCPFN_MODEL", "EMSIZE512_NLAYERS12_NBUCKETS1000")


def load_lcpfn():
    """Load the released checkpoint despite torch>=2.6's weights_only default.

    Two version mismatches are patched here rather than by editing the vendored source:
    torch>=2.6 refuses pickled modules by default, and torch 2.11's TransformerEncoder passes
    an `is_causal` keyword that the (2022-era) layer in lcpfn.layer does not accept.
    """
    import lcpfn  # noqa: F401 - imported for its side effect of making the package visible
    from lcpfn.layer import TransformerEncoderLayer
    _orig_fwd = TransformerEncoderLayer.forward

    def _fwd(self, src, src_mask=None, src_key_padding_mask=None, **kw):
        return _orig_fwd(self, src, src_mask, src_key_padding_mask)

    TransformerEncoderLayer.forward = _fwd
    _orig = torch.load
    torch.load = lambda *a, **k: _orig(*a, **{**k, "weights_only": False})  # noqa: S301
    try:
        model = lcpfn.LCPFN(MODEL)
    finally:
        torch.load = _orig
    model.eval()
    # The pickle carries its own module path (`transformer.*`), which can resolve to a
    # different class object than `lcpfn.layer`; patch the instances themselves so the
    # `is_causal` keyword is dropped wherever the layer actually comes from.
    import inspect
    import types
    for m in model.modules():
        if type(m).__name__ == "GELU" and not hasattr(m, "approximate"):
            # torch >= 2.4's GELU gained an `approximate` attribute; the pickled 2022 layers
            # do not carry it, so set the default the forward pass expects.
            m.approximate = "none"
        if type(m).__name__ != "TransformerEncoderLayer":
            continue
        if "is_causal" in inspect.signature(m.forward).parameters:
            continue

        def _inst_fwd(self, src, src_mask=None, src_key_padding_mask=None, *a, **k):
            return type(self).forward(self, src, src_mask, src_key_padding_mask)

        m.forward = types.MethodType(_inst_fwd, m)
    return model


def load_pool(ds, pool):
    by = {}
    for d in glob.glob(str(RESULTS_ROOT / "runs" / f"{ds}_{pool}_*")):
        f, fin = os.path.join(d, "metrics.jsonl"), os.path.join(d, "final.json")
        if not (os.path.exists(f) and os.path.exists(fin)):
            continue
        rows = [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]
        if len(rows) < 40:
            continue
        parts = os.path.basename(d).split("_")
        by.setdefault(int(parts[2]), {})[int(parts[3][1:])] = dict(
            val=np.array([r["val_acc"] for r in rows], float),
            final=float(json.load(open(fin, encoding="utf-8"))["final_test_acc"]))
    if not by:
        return {}, []
    common = sorted(set.intersection(*[set(v) for v in by.values()]))
    return by, common


@torch.no_grad()
def predict_endpoint(model, y_prefix, t, T):
    """Predicted validation accuracy at epoch T given epochs 1..t."""
    x = torch.arange(1, t + 1, dtype=torch.float32).unsqueeze(1)
    y = torch.from_numpy(np.asarray(y_prefix[:t], dtype=np.float32)).unsqueeze(1)
    xt = torch.tensor([[float(T)]])
    out = model.predict_mean(x_train=x, y_train=y, x_test=xt)
    return float(out.flatten()[0])


def main():
    t0 = time.time()
    model = load_lcpfn()
    out = dict(model=MODEL, protocols={}, n_forward=0)
    scores_all = {}
    for ds, pool in POOLS:
        by, seeds = load_pool(ds, pool)
        if not by:
            continue
        idxs = sorted(by)
        y = np.array([np.mean([by[i][s]["final"] for s in seeds]) for i in idxs])  # truth
        T = min(min(len(by[i][s]["val"]) for s in seeds) for i in idxs)
        rec = dict(n_configs=len(idxs), n_seeds=len(seeds), n_epochs=T, by_t={})
        seed_deltas = {s: [] for s in seeds}
        for t in (10, 20, 30, 40):
            if t >= T:
                continue
            per_seed = []
            for s in seeds:
                sc = np.array([predict_endpoint(model, by[i][s]["val"], t, T) for i in idxs])
                base = np.array([by[i][s]["val"][t - 1] for i in idxs])
                out["n_forward"] += len(idxs)
                pick_l = int(np.argmax(sc))
                pick_b = int(np.argmax(base))
                per_seed.append(dict(sr_lcpfn=float(y.max() - y[pick_l]),
                                     sr_b0=float(y.max() - y[pick_b]),
                                     pick_lcpfn=pick_l, pick_b0=pick_b))
            d = np.array([r["sr_lcpfn"] - r["sr_b0"] for r in per_seed], float)
            for j, s in enumerate(seeds):
                seed_deltas[s].append(float(d[j]))
            rec["by_t"][str(t)] = dict(
                sr_lcpfn=float(np.mean([r["sr_lcpfn"] for r in per_seed])),
                sr_b0=float(np.mean([r["sr_b0"] for r in per_seed])),
                delta=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                p_exact=float(exact_signflip(d)),
                same_pick_share=float(np.mean([r["pick_lcpfn"] == r["pick_b0"]
                                               for r in per_seed])))
            print(f"{ds}/{pool} t={t}: LCPFN SR {rec['by_t'][str(t)]['sr_lcpfn']:.5f} "
                  f"B0 {rec['by_t'][str(t)]['sr_b0']:.5f} "
                  f"delta {rec['by_t'][str(t)]['delta']:+.5f} "
                  f"p={rec['by_t'][str(t)]['p_exact']:.4f}", flush=True)
        per_seed_mean = [float(np.mean(seed_deltas[s])) for s in seeds]
        rec["delta_mean_over_t"] = float(np.mean(per_seed_mean))
        rec["p_exact_over_t"] = float(exact_signflip(np.array(per_seed_mean)))
        scores_all[f"{ds}/{pool}"] = rec
    keys = sorted(scores_all)
    if keys:
        ps = np.array([scores_all[k]["p_exact_over_t"] for k in keys], float)
        adj = holm(ps)
        for k, a in zip(keys, adj):
            scores_all[k]["p_holm"] = float(a)
    out["protocols"] = scores_all
    out["runtime_s"] = round(time.time() - t0, 1)
    (RESULTS_ROOT / "lcpfn_ranker.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote results/lcpfn_ranker.json ({out['n_forward']} forward passes, "
          f"{out['runtime_s']}s)")
    for k in keys:
        print(f"  {k}: delta={scores_all[k]['delta_mean_over_t']:+.5f} "
              f"p={scores_all[k]['p_exact_over_t']:.4f} holm={scores_all[k]['p_holm']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
