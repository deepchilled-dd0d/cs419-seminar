# Report build (WR-09)

From the repository root:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -cd docs/report/main.tex
```

Requires a LaTeX distribution with pdfLaTeX, BibTeX, latexmk, Latin Modern,
microtype, geometry, AMS packages, graphicx, booktabs, enumitem, placeins,
xurl, hyperref and cleveref. On Debian/Ubuntu these are supplied by
`latexmk texlive-latex-extra texlive-fonts-recommended`.

Output: `docs/report/main.pdf`. Local latexmk settings can place auxiliary
files in `.aux/`; inspect its `main.log` for unresolved citations and overflow.
The bibliography is built automatically from `references.bib`. All inputs are
relative to `docs/report/`; `-cd` makes the build independent of the caller's directory.
PDFs and auxiliary files are ignored and must not be committed.

The abstract summarizes the saved four-task experiment. Sections distinguish
published results, team measurements and interpretation. Provenance is recorded
in `docs/results/`: `metrics_all_tasks.json`, per-task metric JSON, rankings,
run metadata, and manifests. The pilot is reported separately.

To validate the archived rankings without overwriting metrics:

```sh
python src/evaluate_retrieval.py --task energy --check-reference --check-only
python src/evaluate_retrieval.py --task government_reports --check-reference --check-only
python src/evaluate_retrieval.py --task healthcare_industry --check-reference --check-only
python src/evaluate_retrieval.py --task artificial_intelligence --check-reference --check-only
```

These checks require Python and NumPy, not model weights or a GPU. They validate
saved artifacts, not independent model reproduction. See `src/README.md` for
full experiment commands and `../management/review_checklist.md` for review evidence.
