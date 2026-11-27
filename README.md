# ltk-level-kernel

Code and paper sources for the manuscript **"A Loss-Trajectory Kernel for Early Model
Selection Is a Level Kernel on Rank-One Pools: Identity, Audit, and a Design-Time Screen"**,
submitted to *Neurocomputing*.

This repository holds the analysis pipeline, the figure generator and the LaTeX sources. The
per-run artefacts (432 short-budget pool runs, the 120-epoch arm, the two supplementary pools
and the LCBench replication) are archived on Zenodo; see the DOI in the manuscript's Data
availability statement.

## Reproduce

1. Download the Zenodo archive and unpack it so that its `results/` directory sits next to this
   repository's `exp/`, `figs/` and `paper/`.
2. Run, from this repository's root:

```bash
bash paper/build.sh --fast     # rebuild every table, number, figure and the PDF
bash paper/build.sh --full     # optionally re-run the analysis and fetch the external inputs
python exp/verify_paper_numbers.py
```

The LaTeX build needs a TeX distribution providing `pdflatex` and `bibtex`. Local copies of
the class and style files are shipped under `paper/texdeps/`, so the build does not depend on
the state of your TeX installation.

## Contents

| Path | What it holds |
|---|---|
| `exp/` | the analysis pipeline, one module per stage, plus `verify_paper_numbers.py` |
| `figs/` | the figure generator and the vector figures it produces |
| `paper/` | LaTeX sources, generated tables, number macros, `build.sh` |

## Licenses

- Code: MIT, see `LICENSE`.
- Data and text: CC-BY-4.0, see `LICENSE-DATA`.

