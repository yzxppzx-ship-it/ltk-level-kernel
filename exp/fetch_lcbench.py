"""Fetch the LCBench learning-curve benchmark (LCBenchLite mirror) for the external replication.

Why this file exists: the paper's only external-validity gap was that LCBench/NAS-Bench
were unreachable from the machine.  The machine now has outbound HTTPS, and LCBenchLite
serves one small gzip-parquet pair per dataset from GitHub, so the whole benchmark is a
~250 MB download with no GPU.

Source: https://github.com/ltiao/LCBenchLite  (mirror of the official LCBench release;
        same 2000 configurations x 35 OpenML datasets x 52 epochs, see Zimmer et al. 2021)

Layout written:
    data/lcbench/<dataset>/config.parquet.gzip
    data/lcbench/<dataset>/metrics.parquet.gzip

Idempotent: skips a file that already parses, never persists a truncated download.
"""
from __future__ import annotations

import io
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://raw.githubusercontent.com/ltiao/LCBenchLite/main/{ds}/{stem}.parquet.gzip"

DATASETS = (
    "APSFailure", "Amazon_employee_access", "Australian", "Fashion-MNIST",
    "KDDCup09_appetency", "MiniBooNE", "adult", "airlines", "albert",
    "bank-marketing", "blood-transfusion-service-center", "car", "christine",
    "cnae-9", "connect-4", "covertype", "credit-g", "dionis", "fabert",
    "helena", "higgs", "jannis", "jasmine",
    "jungle_chess_2pcs_raw_endgame_complete", "kc1", "kr-vs-kp",
    "mfeat-factors", "nomao", "numerai28.6", "phoneme", "segment", "shuttle",
    "sylvine", "vehicle", "volkert",
)

OUT = Path(__file__).resolve().parents[1] / "data" / "lcbench"


def _ok(path: Path, stem: str) -> bool:
    if not path.exists():
        return False
    try:
        df = pd.read_parquet(path, engine="pyarrow")
    except Exception:
        return False
    if stem == "config":
        return len(df) == 2000
    return len(df) == 104000


def fetch(ds: str) -> tuple[str, str]:
    d = OUT / ds
    d.mkdir(parents=True, exist_ok=True)
    status = []
    for stem in ("config", "metrics"):
        path = d / f"{stem}.parquet.gzip"
        if _ok(path, stem):
            status.append(f"{stem}=cached")
            continue
        t0 = time.time()
        url = BASE.format(ds=ds, stem=stem)
        raw = urllib.request.urlopen(url, timeout=180).read()
        df = pd.read_parquet(io.BytesIO(raw), engine="pyarrow")  # validate first
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(path)
        status.append(f"{stem}={len(raw)/1e6:.1f}MB/{time.time()-t0:.1f}s/{len(df)}rows")
    return ds, " ".join(status)


def main(argv: list[str]) -> int:
    wanted = argv[1:] or list(DATASETS)
    OUT.mkdir(parents=True, exist_ok=True)
    failures = []
    for i, ds in enumerate(wanted, 1):
        try:
            name, st = fetch(ds)
            print(f"[{i}/{len(wanted)}] {name}: {st}", flush=True)
        except Exception as e:  # noqa: BLE001 - report and continue, a missing dataset is data
            failures.append((ds, repr(e)))
            print(f"[{i}/{len(wanted)}] {ds}: FAIL {e!r}", flush=True)
    print(f"done. failures={failures}", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
