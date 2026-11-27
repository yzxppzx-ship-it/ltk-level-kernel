"""Orchestrator: run every (config, seed) of a pool, resumably.

Usage:
  python exp/run_pool.py --dataset cifar10 --pool tie --seeds 0 1 2 --epochs 60
  python exp/run_pool.py --dataset cifar10 --pool tie --seeds 0 --epochs 2 --limit 1  # smoke
"""
import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS_ROOT, config_sha256, get_device  # noqa: E402
from data import load_dataset  # noqa: E402
from pool import get_pool  # noqa: E402
from train import train_run  # noqa: E402

FIELDS = ["run_id", "dataset", "pool", "pool_idx", "seed", "model", "depth", "width",
          "lr", "wd", "aug", "label_smoothing", "epochs", "final_test_acc",
          "final_test_loss", "n_params", "wall_sec", "deff"]


def append_row(csv_path: Path, row: dict):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--limit", type=int, default=None, help="max configs (smoke test)")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--width-scale", type=float, default=1.0,
                    help="global multiplier on config width (compute scaling)")
    ap.add_argument("--channels-last", action="store_true", default=None,
                    help="use channels_last memory format (~25%% faster conv)")
    ap.add_argument("--proj-schedule", default=None,
                    help="spectral intervention, e.g. '20:32,40:4' "
                         "(epoch<=20 -> rank 32, then rank 4). Forces d_eff trajectory.")
    ap.add_argument("--tag", default="", help="suffix appended to run_id")
    ap.add_argument("--out", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    device = get_device()
    data = load_dataset(args.dataset, max_train=args.max_train)
    print(f"dataset={args.dataset} train={data['meta']['n_train']} "
          f"test={data['meta']['n_test']} device={device}", flush=True)

    configs = get_pool(args.pool)
    if args.limit:
        configs = configs[:args.limit]
    out_root = Path(args.out) if args.out else (RESULTS_ROOT / "runs")
    csv_path = ((out_root / f"index_{args.dataset}_{args.pool}.csv") if args.out
                else (RESULTS_ROOT / f"index_{args.dataset}_{args.pool}.csv"))

    sched = None
    if args.proj_schedule:
        sched = [[int(a), int(b)] for a, b in
                 (x.split(":") for x in args.proj_schedule.split(","))]
        print(f"spectral intervention schedule (epoch_threshold:rank): {sched}", flush=True)

    t0 = time.time()
    total = len(configs) * len(args.seeds)
    done = 0
    for pi, cfg_base in enumerate(configs):
        for seed in args.seeds:
            run_id = f"{args.dataset}_{args.pool}_{pi:02d}_s{seed}"
            if args.tag:
                run_id += f"_{args.tag}"
            out_dir = out_root / run_id
            done += 1
            cfg = dict(cfg_base)
            cfg.update(dataset=args.dataset, seed=seed, epochs=args.epochs,
                       batch_size=args.batch_size, run_id=run_id,
                       channels_last=bool(args.channels_last),
                       proj_rank_schedule=sched, proj_seed=seed,
                       width=round(cfg_base.get("width", 1.0) * args.width_scale, 3))
            # honest resume: skip only when the finished run used the SAME config
            fin = out_dir / "final.json"
            if fin.exists():
                try:
                    with open(fin, encoding="utf-8") as f:
                        old = json.load(f)
                except Exception:
                    old = {}
                if old.get("config_sha256") == config_sha256(cfg):
                    print(f"[{done}/{total}] skip {run_id} (config unchanged)", flush=True)
                    continue
                print(f"[{done}/{total}] stale {run_id} (config changed) -> rerun", flush=True)
                shutil.rmtree(out_dir, ignore_errors=True)
            elif out_dir.exists():
                # an earlier round: an interrupted run has metrics.jsonl (and maybe val_correct.npy)
                # but no final.json. Re-entering train_run would APPEND a second episode to
                # the existing metrics.jsonl, and every analysis stage then silently drops
                # the run because len(metrics rows) != val_correct.shape[0]. Clear it.
                print(f"[{done}/{total}] partial {run_id} (no final.json) -> restart",
                      flush=True)
                shutil.rmtree(out_dir, ignore_errors=True)
            print(f"[{done}/{total}] {run_id} lr={cfg['lr']} wd={cfg['wd']} "
                  f"w={cfg['width']} aug={cfg['aug']} ls={cfg['label_smoothing']}",
                  flush=True)
            summary = train_run(cfg, data, out_dir, device, verbose=args.verbose)
            append_row(csv_path, dict(
                run_id=run_id, dataset=args.dataset, pool=args.pool, pool_idx=pi,
                seed=seed, model=cfg["model"], depth=cfg["depth"],
                width=cfg["width"], lr=cfg["lr"], wd=cfg["wd"], aug=cfg["aug"],
                label_smoothing=cfg["label_smoothing"], epochs=cfg["epochs"],
                final_test_acc=summary["final_test_acc"],
                final_test_loss=summary["final_test_loss"],
                n_params=summary["n_params"], wall_sec=round(summary["wall_sec"], 1),
                deff=round(summary["deff"], 3)))
            print(f"    -> acc={summary['final_test_acc']:.4f} "
                  f"loss={summary['final_test_loss']:.4f} "
                  f"d_eff={summary['deff']:.1f} "
                  f"{summary['wall_sec']:.0f}s", flush=True)

    dt = time.time() - t0
    print(f"done {total} runs in {dt/60:.1f} min "
          f"({dt/max(1,total):.0f}s/run avg)", flush=True)


if __name__ == "__main__":
    main()
