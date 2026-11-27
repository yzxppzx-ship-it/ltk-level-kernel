#!/usr/bin/env bash
# One command to rebuild every number, table, figure and the PDF.
#
#   bash paper/build.sh          # analysis + tables + numbers + figures + pdf
#   bash paper/build.sh --fast   # skip the analysis, reuse results/ (tables+numbers+pdf)
#
# Why a script: the previous workflow was four commands typed from memory plus a manual
# "remember to delete main.aux", and it produced a stale-build class of error that cost a
# review round. Everything that touches number generation is here, in order.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-python}"
FAST=0
FULL=0
[[ "${1:-}" == "--fast" ]] && FAST=1
[[ "${1:-}" == "--full" ]] && FULL=1

if [[ $FULL -eq 1 ]]; then
  echo "== external inputs =="
  "$PY" exp/fetch_lcbench.py
  "$PY" exp/lcpfn_ranker.py
fi

if [[ $FAST -eq 0 ]]; then
  echo "== analysis =="
  if [[ $FULL -eq 1 ]]; then
    "$PY" exp/analyze_all.py --min-configs 6 --min-t 10 --external
  else
    "$PY" exp/analyze_all.py --min-configs 6 --min-t 10
  fi
fi

echo "== tables =="
"$PY" exp/make_tables.py

echo "== numbers =="
"$PY" exp/make_numbers.py

echo "== figures =="
"$PY" figs/make_figs.py

echo "== verify =="
# Earlier: the verifier used to run only after make_numbers had rewritten numbers.tex from
# the same data, so it could not detect a stale analysis. It now also checks that every
# derived artifact is newer than the newest run (--fresh) and that no macro used in the prose
# still holds the placeholder value. --fast skips the freshness check by design, because it
# also skips the analysis that would satisfy it.
if [[ $FAST -eq 0 ]]; then
  "$PY" exp/verify_paper_numbers.py --fresh
else
  "$PY" exp/verify_paper_numbers.py
fi

echo "== latex =="
cd paper
# MiKTeX is a native Windows binary, so its config/data directories must be given as
# Windows paths; a POSIX path here makes pdflatex abort with "internal error" while still
# leaving a log that looks clean. Hence cygpath, and hence the explicit rc checks below.
if command -v cygpath >/dev/null 2>&1; then
  export MIKTEX_USERCONFIG="$(cygpath -w "$ROOT/.miktex/config")"
  export MIKTEX_USERDATA="$(cygpath -w "$ROOT/.miktex/data")"
fi
export TEXINPUTS=".;../texdeps;"
mkdir -p build
# Earlier: pdflatex writes main.aux/.bbl/.out into build/ (-output-directory), so deleting
# only the paper/ copies left the *real* cross-reference file in place. A stale build/aux
# can resolve a \ref to a label that no longer exists (or to an old page number), which is
# the stale-artifact failure this script exists to prevent. Remove both locations.
rm -f main.aux main.bbl main.out main.log
rm -f build/main.aux build/main.bbl build/main.out build/main.log
cp -f refs.bib build/refs.bib

rc1=0
pdflatex -interaction=nonstopmode -output-directory=build main.tex > build/l1.txt 2>&1 || rc1=$?
( cd build && bibtex main > bib.log 2>&1 ) || true
rc2=0
pdflatex -interaction=nonstopmode -output-directory=build main.tex > build/l2.txt 2>&1 || rc2=$?
rc3=0
pdflatex -interaction=nonstopmode -output-directory=build main.tex > build/l3.txt 2>&1 || rc3=$?

if [[ $rc1 -ne 0 || $rc3 -ne 0 ]]; then
  echo "pdflatex failed (rc=$rc1/$rc2/$rc3) -- tail of build/l3.txt:" >&2
  tail -20 build/l3.txt >&2
  exit 1
fi

bad=$(grep -c '^! ' build/l3.txt || true)
over=$(grep -c 'Overfull' build/l3.txt || true)
undef=$(grep -c 'undefined' build/l3.txt || true)
pages=$(grep -o '([0-9]* pages' build/l3.txt | tail -1 || true)
echo "errors=$bad overfull=$over undefined=$undef $pages"
cp -f build/main.pdf manuscript.pdf
echo "wrote paper/manuscript.pdf"
# The supplement is a separate document with its own bibliography; build it here so the
# package the authors submit always has both PDFs in sync.
pdflatex -interaction=nonstopmode -output-directory=build supplement.tex > build/s1.txt 2>&1 || true
( cd build && bibtex supplement > sbib.log 2>&1 ) || true
pdflatex -interaction=nonstopmode -output-directory=build supplement.tex > build/s2.txt 2>&1 || true
pdflatex -interaction=nonstopmode -output-directory=build supplement.tex > build/s3.txt 2>&1 || true
sbad=$(grep -c '^! ' build/s3.txt || true)
sundef=$(grep -c 'undefined' build/s3.txt || true)
spages=$(grep -o '([0-9]* pages' build/s3.txt | tail -1 || true)
echo "supplement: errors=$sbad undefined=$sundef $spages"
cp -f build/supplement.pdf supplement.pdf
echo "wrote paper/supplement.pdf"
# Earlier: 'overfull' was computed and printed but never acted on, so the "0 overfull"
# claim in the handover had no enforcement behind it. It is a warning rather than a hard
# failure because an overfull box does not invalidate a number.
if [[ "$over" != "0" ]]; then
  echo "WARNING: $over overfull box(es) -- inspect build/l3.txt" >&2
fi
if [[ "$bad" != "0" || "$undef" != "0" ]]; then
  echo "BUILD PROBLEMS -- inspect paper/build/l3.txt" >&2
  exit 1
fi
if [[ "$sbad" != "0" || "$sundef" != "0" ]]; then
  echo "SUPPLEMENT BUILD PROBLEMS -- inspect paper/build/s3.txt" >&2
  exit 1
fi
