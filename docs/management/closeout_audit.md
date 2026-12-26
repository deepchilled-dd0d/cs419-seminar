# Artifact and evidence audit

A fresh audit of `origin/main` at 8264d266, checked 23/12/2026. This is
a source and saved-artifact review, not named-owner approval, an independent
experiment, or a live rehearsal.

| Area | Evidence inspected | Finding / action | Still needed |
| --- | --- | --- | --- |
| Task plan and merge state | `git log` shows PR #12, #13 and #14 merged into `origin/main` at 8264d266. | This audit branch starts from the merged PR #14 commit. The earlier task-plan references to WR-11 branch-only work were stale and have been updated for this branch. | Named team review. |
| RE-02 | Report background and new summary background; paper citations. | Added missing summary source covering page retrieval, OCR/layout, BM25, dense and late interaction retrieval, visual evidence, and team baseline. | Duyên review. |
| Report | `main.tex`, all included `docs/report/*.tex`, freshly compiled text/PDF. | Structure and claims align across methods, setup, results, limitations, conclusion. Team measures are separated from paper values; timing and provenance limits remain explicit. | Section-owner approval. |
| Citations and figures | `references.bib`, report/deck sources, paper v6 Sections 4–5/Table 2, paper Figures 1 and 3 (right), local demo image. | Citation links resolve; deck distinguishes ten-task published values from four-task team values. Slides 1 and 6 reproduce paper Figures 3 (right) and 1 with citations; slides 9 and 11 use saved ViDoRe gold pages (`gov010`, `pe038`) as team evidence. | Owner verification of technical interpretation. |
| Numeric claims | `metrics_all_tasks.json`, per-task metrics, `comparison.md`, rankings and metadata. | Four tasks × 100 queries support macro nDCG@5 96.3/88.5/87.7 and paired query bootstrap +7.8 [5.2, 10.4]. Paper's 81.3/65.5 are ten-task values. Timing is separate-session and does not support paired speed claims. | Source-at-run provenance is incomplete. |
| Notebook provenance | Both source notebooks and archived plus new run metadata. | Historical notebooks have no outputs/execution counts. Historical version values are null/empty and archived sources were dirty. New paired runs record versions 2 and 3 with clean main commit provenance. | Historical owners may provide exact source/version evidence; new runs do not recover it. |
| Compute / RE-05 | Local `nvidia-smi` and Kaggle kernel versions 1, 2 and 3. | Local RTX 3050 has 4 GiB and lacks optional packages. Kaggle v2 paired all 100 Energy queries × 977 pages; v3 paired all 100 queries × 972/965/968 pages for Government/Healthcare/AI. Each task pair records shared session, clean commit, explicit notebook version and fresh OCR. | Full archives and evaluator output are under `docs/results/paired/`; paired runs complete for all four tasks. Archived original run provenance remains incomplete. |
| RE-08 | `reproduction_check.md`, Energy paired archive, three-task paired archive, evaluator reference checks. | Paired full-pool runs now cover all four tasks; hand references and closed-form checks pass and the combined paired quality reproduces the archived aggregate. The old reproduction note incorrectly said three tasks and the 977-page Energy run were not rerun; it now points to current evidence. | Historical source recovery remains impossible from older blank/dirty provenance. |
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

On this audit branch, unit tests pass (44 tests, four skipped because local
optional dependencies are unavailable); evaluator aggregate/reference checks
pass for the four tasks; fresh report and deck builds produce 19 and 12 pages.
PDFs are ignored build artifacts. The earlier contact-sheet inspection remains
evidence for the prior artifacts, not a newly repeated visual inspection here.
This build pass does not replace content approval by named speakers.
