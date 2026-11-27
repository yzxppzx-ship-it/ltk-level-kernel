"""P3a: LC-PFN as a deployable ranker on the external benchmark (3500 pools).

an earlier round.  The paper's own "strongest remaining experiment".  For every LCBench pool and
checkpoint t, predict each member's validation accuracy at epoch 50 from its prefix 1..t with
the released 512-embedding, 12-layer checkpoint, rank by the prediction, and score the pick
against the true final accuracy.  B0 is scored on the same pools and checkpoints.

The deployment matches the CIFAR arm (predict the endpoint, rank by the prediction, identity
normaliser), so the two are comparable; the normaliser sensitivity is a separate question.

Writes one cache file per dataset under results/lcpfn_lcbench/ so a restart resumes.

Output: results/lcpfn_lcbench.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import RESULTS_ROOT  # noqa: E402

CACHE = RESULTS_ROOT / "lcpfn_lcbench"


def predict_endpoint_dev(model, y_prefix, t, T, dev):
    """Predicted validation accuracy at epoch T, on the model's device."""
    import torch
    x = torch.arange(1, t + 1, dtype=torch.float32).unsqueeze(1).to(dev)
    y = torch.from_numpy(np.asarray(y_prefix[:t], dtype=np.float32)).unsqueeze(1).to(dev)
    xt = torch.tensor([[float(T)]], dtype=torch.float32).to(dev)
    with torch.no_grad():
        out = model.predict_mean(x_train=x, y_train=y, x_test=xt)
    return float(out.flatten()[0])


def nr(y, pick):
    spread = float(y.max() - y.min())
    return (float(y.max() - y[pick]) / spread) if spread > 1e-9 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-ds", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1, help="take every k-th pool (1 = all)")
    args = ap.parse_args()

    import lcbench_replication as lr
    import torch
    from lcpfn_ranker import load_lcpfn

    lcb = HERE.parent / "data" / "lcbench"
    datasets = sorted(d.name for d in lcb.iterdir() if d.is_dir())
    if args.limit_ds:
        datasets = datasets[:args.limit_ds]
    CACHE.mkdir(parents=True, exist_ok=True)
    model = load_lcpfn()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    model.eval()
    t0 = time.time()
    fwd = 0
    for di, ds in enumerate(datasets):
        cf = CACHE / f"{ds}.json"
        if cf.exists():
            print(f"[{di + 1}/{len(datasets)}] {ds}: cached")
            continue
        d = lr.load_dataset(ds)
        rng = np.random.default_rng(lr.POOL_SEED)
        pools, _ = lr.make_pools(d["fin"], rng)
        rows = []
        for pi, (fam, pid, members, _band) in enumerate(pools):
            if args.stride > 1 and pi % args.stride:
                continue
            y = np.asarray([d["fin"][j] for j in members], float)
            if float(y.max() - y.min()) <= 1e-9:
                continue
            rec = dict(family=fam, M=len(members))
            for t in lr.CKPTS:
                va = np.array([d["val"][j][t - 1] for j in members], float)
                pred = np.array([predict_endpoint_dev(model, d["val"][j], t, lr.N_EPOCHS, dev)
                                 for j in members], float)
                fwd += len(members)
                rec[f"B0_{t}"] = nr(y, int(np.argmax(va)))
                rec[f"lcpfn_{t}"] = nr(y, int(np.argmax(pred)))
            rows.append(rec)
        cf.write_text(json.dumps(rows), encoding="utf-8")
        print(f"[{di + 1}/{len(datasets)}] {ds}: {len(rows)} pools, "
              f"{time.time() - t0:.0f}s, {fwd} forwards")

    rows = []
    missing = []
    for ds in datasets:
        cf = CACHE / f"{ds}.json"
        if not cf.exists():
            missing.append(ds)
        if cf.exists():
            for r in json.loads(cf.read_text(encoding="utf-8")):
                r["ds"] = ds
                rows.append(r)
    if missing:
        print(f"WARNING: {len(missing)} datasets missing from cache: {missing[:3]}...")
    # pre-commit guards: a partial run must not overwrite the full result file
    partial = bool(missing) or len(datasets) < 35 or args.stride > 1
    ts_rep = [t for t in lr.CKPTS if t < lr.N_EPOCHS]   # t=T is the full curve; skip it
    n_fwd = int(sum(r["M"] * len(ts_rep) for r in rows))
    out = dict(n_pools=len(rows), n_datasets=len(datasets), n_forward=n_fwd,
               checkpoint_grid=ts_rep, partial=partial, protocols={})
    for t in ts_rep:
        b0 = np.array([r[f"B0_{t}"] for r in rows])
        lp = np.array([r[f"lcpfn_{t}"] for r in rows])
        out["protocols"][str(t)] = dict(b0=round(float(b0.mean()), 4),
                                        lcpfn=round(float(lp.mean()), 4),
                                        delta=round(float((lp - b0).mean()), 4),
                                        lcpfn_win=round(float((lp < b0 - 1e-9).mean()), 4))
    b0 = np.mean([[r[f"B0_{t}"] for t in ts_rep] for r in rows], axis=1)
    lp = np.mean([[r[f"lcpfn_{t}"] for t in ts_rep] for r in rows], axis=1)
    out["overall"] = dict(b0=round(float(b0.mean()), 4), lcpfn=round(float(lp.mean()), 4),
                          delta=round(float((lp - b0).mean()), 4),
                          lcpfn_win=round(float((lp < b0 - 1e-9).mean()), 4))
    # dataset-cluster bootstrap on the paired delta (datasets are the clusters)
    delta = lp - b0
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["ds"], []).append(i)
    gidx = [np.array(v) for v in groups.values()]
    rng = np.random.default_rng(20261124)
    reps = []
    for _ in range(2000):
        pick = rng.integers(0, len(gidx), len(gidx))
        reps.append(float(np.concatenate([delta[gidx[k]] for k in pick]).mean()))
    out["delta_ci"] = [round(float(np.percentile(reps, 2.5)), 4),
                       round(float(np.percentile(reps, 97.5)), 4)]
    out["by_family"] = {f: dict(
        n=sum(1 for r in rows if r["family"] == f),
        b0=round(float(np.mean([b0[i] for i, r in enumerate(rows) if r["family"] == f])), 4),
        lcpfn=round(float(np.mean([lp[i] for i, r in enumerate(rows) if r["family"] == f])), 4))
        for f in ("random6", "random20", "tight6")}
    target = RESULTS_ROOT / ("lcpfn_lcbench.partial.json" if partial else "lcpfn_lcbench.json")
    target.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
