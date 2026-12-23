# Artifact and evidence audit

Audit of current main artifacts and WR-11 closeout branch, 23/12/2026. This is
a source and saved-artifact review, not named-owner approval, an independent
experiment, or a live rehearsal.

| Area | Evidence inspected | Finding / action | Still needed |
| --- | --- | --- | --- |
| Task plan and merge state | `git log` shows PR #12 and #13 merged into `origin/main`; WR-11 starts from that main. | Task statuses now identify merged PRs and current branch artifacts. | Named team review. |
| RE-02 | Report background and new summary background; paper citations. | Added missing summary source covering page retrieval, OCR/layout, BM25, dense and late interaction retrieval, visual evidence, and team baseline. | Duyên review. |
| Report | `main.tex`, all included `docs/report/*.tex`, freshly compiled text/PDF. | Structure and claims align across methods, setup, results, limitations, conclusion. Team measures are separated from paper values; timing and provenance limits remain explicit. | Section-owner approval. |
| Citations and figures | `references.bib`, report/deck sources, paper v6 Sections 4–5/Table 2, local demo image. | Citation links resolve; deck distinguishes ten-task published values from four-task team values. No paper figure is copied; slide 8 uses the saved ViDoRe gold page as team evidence. | Owner verification of technical interpretation. |
| Numeric claims | `metrics_all_tasks.json`, per-task metrics, `comparison.md`, rankings and metadata. | Four tasks × 100 queries support macro nDCG@5 96.3/88.5/87.7 and paired query bootstrap +7.8 [5.2, 10.4]. Paper's 81.3/65.5 are ten-task values. Timing is separate-session and does not support paired speed claims. | Source-at-run provenance is incomplete. |
| Notebook provenance | Both notebook JSONs and `run_metadata_*.json`. | Notebooks have no outputs/execution counts. Notebook-version values are null/empty. Archived runs cite code commits but also report dirty source changes; exact executed sources cannot be reconstructed. | Owners provide version/source provenance or rerun pinned code. |
| Compute / RE-05 | `nvidia-smi`, local Python imports, Kaggle CLI account kernel list. | RTX 3050 4 GiB is available but unsuitable for T4-equivalent timing; `bitsandbytes`, `datasets`, `rank_bm25`, and `pytesseract` are absent. Kaggle auth works, but no relevant existing account kernel exists and notebooks are unexecuted templates. | Fresh Kaggle GPU kernel with explicit version and downloadable outputs for paired timing. The smoke run is not a full-pool timing comparison; its status/output will be recorded separately. |
| RE-08 | `reproduction_check.md` and run metadata. | Prior Energy smoke/full rerun reports matching ranks/metrics; it is not an independent GPU rerun. | Independent reviewer/rerun remains open. |
| Slides / identity | Rendered 12-slide PDF and source. | Title + ten content slides + references; motivation, results, paper figure values, offline example and clear caveats included. Replaced stale “Buffer Overflow” title with “Stack Overflow” in report and deck. | Speakers check their claims. |
| Speaker materials | Speaker notes and Q&A. | Five speaker segments and technical questions are prepared; proposed timing is labeled provisional. | Group practice and course Q&A. |
| Rehearsal | `docs/summary/rehearsal_notes.md`. | Added a timed run-of-show, blank measurement record, demo fallback, and actions. | Real group rehearsal; no rehearsal claimed. |

## Reproducible checks

Run from the repository root:

```bash
python -m unittest discover -s src/tests
python src/evaluate_retrieval.py --aggregate --check-reference --check-only
latexmk -g -pdf -interaction=nonstopmode -halt-on-error -cd docs/report/main.tex
latexmk -g -pdf -interaction=nonstopmode -halt-on-error -cd docs/presentation/presentation.tex
```

The current visual pass renders all 19 report pages and 12 slides from fresh
PDFs. Every page/frame is present; contact sheets showed no clipped tables,
equations, image, or references. This layout pass does not replace content
approval by the named speakers.
