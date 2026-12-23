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
| Notebook provenance | Both source notebooks and archived plus new run metadata. | Historical notebooks have no outputs/execution counts. Historical version values are null/empty and archived sources were dirty. The new paired run records version 2 and a clean main commit. | Historical owners may provide exact source/version evidence; new run does not recover it. |
| Compute / RE-05 | `nvidia-smi`, local Python imports, Kaggle CLI and completed private Kaggle kernel versions 1 and 2. | Local RTX 3050 has 4 GiB and lacks optional packages. Version 2 completed a fresh-OCR paired run over 100 queries × 977 Energy pages on Kaggle dual T4s; both metadata files share one session ID, clean commit, and explicit notebook version. | Full Energy outputs and computed metrics are archived at `docs/results/paired/energy_full_cf2be6b9cfd44eedaa5d9c76cda4a083/`. Full-pool pairs for the other three tasks remain open. |
| RE-08 | `reproduction_check.md`, fresh Kaggle smoke and full Energy outputs, evaluator checks. | Smoke has identical ColPali ranks/scores; BM25 q003 swaps non-gold pages 5/6. Full run validates 100 × 977 rankings and five hand references. Quality agrees with archived Energy metrics after rounding. | Small and full Energy reruns are documented; historical source recovery remains impossible from older blank/dirty provenance. |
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
