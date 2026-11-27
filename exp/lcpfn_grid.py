"""LC-PFN on the same 16-checkpoint grid as every other ranker.

Reviewer an earlier round: the stored LC-PFN delta averaged checkpoints 10/20/30 because the loop
skipped t >= T (T=40), so it was not comparable with Table 7's 10-40 grid.  This stage
re-runs the same deployment on t = 10,12,...,40 and reports the per-pool paired delta and
exact sign-flip p on the 16-point grid, alongside the 10-30 value.

Output: results/lcpfn_grid.json
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import RESULTS_ROOT  # noqa: E402
from lcpfn_ranker import MODEL, load_lcpfn, load_pool  # noqa: E402
from reliability import exact_signflip  # noqa: E402

POOLS = [("cifar10", "cross"), ("cifar100", "cross"), ("cifar100", "sep2"),
         ("cifar100", "vit")]
TS = tuple(range(10, 41, 2))


def main():
    import torch
    model = load_lcpfn()
    out = dict(model=MODEL, grid=list(TS), pools={}, n_forward=0)

    def predict(y_prefix, t, T):
        x = torch.arange(1, t + 1, dtype=torch.float32).unsqueeze(1)
        y = torch.from_numpy(np.asarray(y_prefix[:t], dtype=np.float32)).unsqueeze(1)
        xt = torch.tensor([[float(T)]])
        with torch.no_grad():
            r = model.predict_mean(x_train=x, y_train=y, x_test=xt)
        return float(r.flatten()[0])

    ps = []
    for ds, pool in POOLS:
        by, seeds = load_pool(ds, pool)
        if not by:
            continue
        idxs = sorted(by)
        y = np.array([np.mean([by[i][s]["final"] for s in seeds]) for i in idxs])
        T = min(min(len(by[i][s]["val"]) for s in seeds) for i in idxs)
        seed_deltas = {s: [] for s in seeds}
        by_t = {}
        for t in TS:
            if t > T:
                continue
            per = []
            for s in seeds:
                sc = np.array([predict(by[i][s]["val"], t, T) for i in idxs])
                base = np.array([by[i][s]["val"][t - 1] for i in idxs])
                out["n_forward"] += len(idxs)
                per.append(float((y.max() - y[int(np.argmax(sc))])
                                 - (y.max() - y[int(np.argmax(base))])))
                seed_deltas[s].append(per[-1])
            by_t[str(t)] = dict(delta=float(np.mean(per)),
                                p_exact=float(exact_signflip(np.array(per))))
        per_seed = np.array([float(np.mean(seed_deltas[s])) for s in seeds])
        out["pools"][f"{ds}/{pool}"] = dict(
            n_seeds=len(seeds), n_configs=len(idxs), n_epochs=T,
            delta_pp=round(100 * float(per_seed.mean()), 3),
            p=round(float(exact_signflip(per_seed)), 5),
            delta_10_30_pp=round(100 * float(np.mean([by_t[str(t)]["delta"]
                                                      for t in (10, 20, 30) if str(t) in by_t])), 3),
            by_t={k: {kk: round(vv, 6) for kk, vv in v.items()} for k, v in by_t.items()},
            per_seed_delta=[round(float(v), 6) for v in per_seed])
        ps.append(out["pools"][f"{ds}/{pool}"]["p"])
        r = out["pools"][f"{ds}/{pool}"]
        print(f"{ds}/{pool}: 16-pt delta {r['delta_pp']:+.3f}pp p={r['p']} "
              f"| 10-30 {r['delta_10_30_pp']:+.3f}pp")

    if ps:
        order = np.argsort(ps)
        m = len(ps)
        adj = np.empty(m)
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, min(1.0, (m - rank) * ps[idx]))
            adj[idx] = running
        out["holm"] = {k: round(float(v), 5) for k, v in
                       zip([f"{d}/{p}" for d, p in POOLS], adj)}
    (RESULTS_ROOT / "lcpfn_grid.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["holm"], indent=1))
    print("wrote results/lcpfn_grid.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
