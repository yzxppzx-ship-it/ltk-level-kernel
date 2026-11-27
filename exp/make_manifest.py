"""Write results/SNAPSHOT.json and results/MANIFEST.sha256.

The an earlier round submission shipped a SNAPSHOT.json describing 150 runs and 12 budget runs while
the disk held 222 and 18, and nothing compared the two: a provenance file that is not
generated from the artifact it describes is worse than no provenance file.  Both files here
are derived, never typed, and the analysis driver regenerates them at the end of every run.

SNAPSHOT.json  -- what is on disk: run counts per pool and epoch budget, seed counts, pool
                  sizes, environment fingerprint, and the mtime of the newest run.
MANIFEST.sha256 -- sha256 of every derived result file, so a release can be checked without
                  re-running the analysis.
"""
import glob
import hashlib
import json
import os
import platform
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS_ROOT, env_fingerprint  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rebuild_indexes():
    """Regenerate results/index_<dataset>_<pool>.csv from the run directories.

    The indexes are append-only logs written by run_pool.py, so a resumed or re-run pool
    leaves a partial history (the CIFAR-10 index ended up with a single row while 84 runs
    existed on disk). They are used for provenance, so they are rebuilt from final.json here
    rather than trusted.
    """
    import csv
    fields = ["run_id", "dataset", "pool", "pool_idx", "seed", "model", "depth", "width",
              "lr", "wd", "aug", "label_smoothing", "epochs", "final_test_acc",
              "final_test_loss", "n_params", "wall_sec", "deff"]
    rows = defaultdict(list)
    for root in (RESULTS_ROOT / "runs", RESULTS_ROOT / "budget_runs"):
        for d in sorted(glob.glob(str(root / "*"))):
            fin = os.path.join(d, "final.json")
            if not os.path.exists(fin):
                continue
            j = json.loads(Path(fin).read_text(encoding="utf-8"))
            parts = os.path.basename(d).split("_")
            c = j["cfg"]
            rows[(c["dataset"], parts[1])].append(dict(
                run_id=j["run_id"], dataset=c["dataset"], pool=parts[1],
                pool_idx=int(parts[2]), seed=int(c["seed"]), model=c.get("model"),
                depth=c.get("depth"), width=c.get("width"), lr=c.get("lr"), wd=c.get("wd"),
                aug=c.get("aug"), label_smoothing=c.get("label_smoothing"),
                epochs=c.get("epochs"), final_test_acc=j["final_test_acc"],
                final_test_loss=j["final_test_loss"], n_params=j["n_params"],
                wall_sec=round(j["wall_sec"], 1), deff=round(j["deff"], 3)))
    for (ds, pool), rs in sorted(rows.items()):
        p = RESULTS_ROOT / f"index_{ds}_{pool}.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rs)
    print(f"rebuilt {len(rows)} index files")


def main():
    # an earlier round (artifact review): the manifest used to be hashed BEFORE rebuild_indexes()
    # rewrote the index CSVs, so four of its own entries were stale on arrival. Everything
    # that can change is finalised first; hashing is the last step.
    rebuild_indexes()

    runs = defaultdict(set)          # (dataset, pool, epochs) -> {seeds}
    configs = defaultdict(set)       # (dataset, pool, epochs) -> {config indices}
    newest = 0.0
    for root, tag in ((RESULTS_ROOT / "runs", "short"), (RESULTS_ROOT / "budget_runs", "budget")):
        for d in sorted(glob.glob(str(root / "*"))):
            fin = os.path.join(d, "final.json")
            if not os.path.exists(fin):
                continue
            try:
                j = json.loads(Path(fin).read_text(encoding="utf-8"))
            except Exception:
                continue
            parts = os.path.basename(d).split("_")
            key = (j["cfg"]["dataset"], parts[1], int(j["cfg"]["epochs"]))
            runs[key].add(int(j["cfg"]["seed"]))
            configs[key].add(int(parts[2]))
            newest = max(newest, os.path.getmtime(fin))

    snap = dict(
        generated_by="exp/make_manifest.py",
        environment=dict(env_fingerprint(), python_impl=platform.python_implementation(),
                         machine=platform.machine()),
        counts={
            f"{ds}/{pool}/ep{ep}": dict(
                n_configs=len(configs[(ds, pool, ep)]),
                n_seeds=len(runs[(ds, pool, ep)]),
                n_runs=len(glob.glob(str((RESULTS_ROOT / ("runs" if ep == 40 else "budget_runs"))
                                         / f"{ds}_{pool}_*" / "final.json"))),
                seeds=sorted(runs[(ds, pool, ep)]),
            )
            for (ds, pool, ep) in sorted(runs)
        },
        total_short_runs=len(glob.glob(str(RESULTS_ROOT / "runs" / "*" / "final.json"))),
        total_budget_runs=len(glob.glob(str(RESULTS_ROOT / "budget_runs" / "*" / "final.json"))),
        newest_run_mtime=newest,
        plot_data=dict(
            external_benchmark="LCBench (LCBenchLite mirror); see exp/fetch_lcbench.py",
            external_datasets=len(glob.glob(str(Path(__file__).resolve().parents[1]
                                                  / "data" / "lcbench" / "*"))),
        ),
    )
    (RESULTS_ROOT / "SNAPSHOT.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")
    print(f"wrote results/SNAPSHOT.json ({snap['total_short_runs']} short + "
          f"{snap['total_budget_runs']} budget runs)")

    lines = []
    for p in sorted(RESULTS_ROOT.iterdir()):
        if p.is_file() and p.suffix in (".json", ".csv") and p.name != "MANIFEST.sha256":
            lines.append(f"{sha256(p)}  results/{p.name}")
    # raw per-run artifacts: enough to re-derive every table without retraining
    for root_name in ("runs", "budget_runs", "runs_r13"):
        for d in sorted((RESULTS_ROOT / root_name).glob("*")):
            for fname in ("final.json", "metrics.jsonl"):
                f = d / fname
                if f.exists():
                    lines.append(f"{sha256(f)}  results/{root_name}/{d.name}/{fname}")
    # external benchmark inputs (if fetched)
    lcb = Path(__file__).resolve().parents[1] / "data" / "lcbench"
    if lcb.exists():
        for d in sorted(lcb.glob("*")):
            for f in sorted(d.glob("*.parquet.gzip")):
                lines.append(f"{sha256(f)}  data/lcbench/{d.name}/{f.name}")
    (RESULTS_ROOT / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote results/MANIFEST.sha256 ({len(lines)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
