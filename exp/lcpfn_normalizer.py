"""Is LC-PFN used fairly on the external benchmark?  Normaliser sensitivity.

Reviewers C and E1 noted that the released LC-PFN prior assumes curves normalised to
[0, 1] (``get_default_normalizer``), while our external comparison fed raw validation
accuracy with the identity normaliser.  This stage repeats the same deployment with the
package's default normaliser and with a per-curve min-max normaliser, paired per pool,
so the paper can say whether the conclusion is a deployment artefact.

Deployment is otherwise identical to exp/lcpfn_lcbench.py: predict the validation accuracy
at epoch 50 from the prefix 1..t, rank by the prediction, identity/P(best) not used.

Output: results/lcpfn_normalizer.json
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


def nr(y, pick):
    spread = float(y.max() - y.min())
    return (float(y.max() - y[pick]) / spread) if spread > 1e-9 else 0.0


def minmax_normalizer(y_prefix):
    import torch
    lo = float(torch.as_tensor(y_prefix).min())
    hi = float(torch.as_tensor(y_prefix).max())
    rng = max(hi - lo, 1e-6)

    def fwd(y):
        # clamp: float32 division can produce 1.0000005, which the model's range check rejects
        return torch.clamp((y - lo) / rng, 0.0, 1.0)

    def inv(x):
        return x * rng + lo
    return fwd, inv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-ds", type=int, default=10)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--out", default=str(RESULTS_ROOT / "lcpfn_normalizer.json"))
    args = ap.parse_args()

    import torch
    import lcbench_replication as lr
    from lcpfn_ranker import load_lcpfn
    from lcpfn.utils import get_default_normalizer, identity_normalizer

    lcb = HERE.parent / "data" / "lcbench"
    datasets = sorted(d.name for d in lcb.iterdir() if d.is_dir())[:args.limit_ds]
    model = load_lcpfn()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    model.eval()

    def predict(y_prefix, t, T, normalizer):
        x = torch.arange(1, t + 1, dtype=torch.float32).unsqueeze(1).to(dev)
        y = torch.from_numpy(np.asarray(y_prefix[:t], dtype=np.float32)).unsqueeze(1).to(dev)
        xt = torch.tensor([[float(T)]], dtype=torch.float32).to(dev)
        with torch.no_grad():
            out = model.predict_mean(x_train=x, y_train=y, x_test=xt, normalizer=normalizer)
        return float(out.flatten()[0])

    rows = []
    t0 = time.time()
    for di, ds in enumerate(datasets):
        d = lr.load_dataset(ds)
        rng = np.random.default_rng(lr.POOL_SEED)
        pools, _ = lr.make_pools(d["fin"], rng)
        for pi, (fam, pid, members, _band) in enumerate(pools):
            if args.stride > 1 and pi % args.stride:
                continue
            y = np.asarray([d["fin"][j] for j in members], float)
            if float(y.max() - y.min()) <= 1e-9:
                continue
            rec = dict(ds=ds, family=fam, M=len(members))
            for t in lr.CKPTS[:4]:
                va = np.array([d["val"][j][t - 1] for j in members], float)
                rec[f"B0_{t}"] = nr(y, int(np.argmax(va)))
                for name, mk in (("identity", lambda j: identity_normalizer()),
                                 ("default", lambda j: get_default_normalizer()),
                                 ("minmax", lambda j: minmax_normalizer(d["val"][j][:t]))):
                    pred = np.array([predict(d["val"][j], t, lr.N_EPOCHS, mk(j))
                                     for j in members], float)
                    rec[f"{name}_{t}"] = nr(y, int(np.argmax(pred)))
            rows.append(rec)
        print(f"[{di + 1}/{len(datasets)}] {ds}: {len(rows)} pools, {time.time() - t0:.0f}s")

    TS = lr.CKPTS[:4]
    out = dict(n_pools=len(rows), n_datasets=len(datasets), stride=args.stride,
               protocols={}, overall={}, delta_ci={})
    for t in TS:
        out["protocols"][str(t)] = {
            k: round(float(np.mean([r[f"{k}_{t}"] for r in rows])), 4)
            for k in ("B0", "identity", "default", "minmax")}
    for name in ("identity", "default", "minmax"):
        v = np.mean([[r[f"{name}_{t}"] for t in TS] for r in rows], axis=1)
        b = np.mean([[r[f"B0_{t}"] for t in TS] for r in rows], axis=1)
        d = v - b
        groups = {}
        for i, r in enumerate(rows):
            groups.setdefault(r["ds"], []).append(i)
        gidx = [np.array(x) for x in groups.values()]
        rng2 = np.random.default_rng(20261124)
        reps = [float(np.concatenate([d[gidx[k]] for k in
                                      rng2.integers(0, len(gidx), len(gidx))]).mean())
                for _ in range(2000)]
        out["overall"][name] = dict(nr=round(float(v.mean()), 4),
                                    delta=round(float(d.mean()), 4),
                                    win=round(float((v < b - 1e-9).mean()), 4))
        out["delta_ci"][name] = [round(float(np.percentile(reps, 2.5)), 4),
                                 round(float(np.percentile(reps, 97.5)), 4)]
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["overall"], indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
