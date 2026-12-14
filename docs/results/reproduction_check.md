# Reproduction check (RE-08)

Owner: Duyên · supports: Kỳ

**Date:** 11/12/2026 (UTC) · **Code:** `main` at `fc331b4`, clean tree (`git.dirty = false`) · **Kaggle:** 2 interactive sessions, Tesla T4, Tesseract 5.3.4, Internet on.

## Verdict

The archived `full` results (Energy, 25 queries x 100 pages) reproduce exactly. ColPali and BM25 rankings are identical for all
25 queries, and nDCG@5 / Recall@5 are identical to `docs/results/metrics.json`. The experiment is ready to use in the report.

## What was rerun

| Step | Command (repository root) | Compared with |
| --- | --- | --- |
| Unit tests | `python -m unittest discover -s src/tests` | 44 pass; only the MaxSim test is skipped (no `torch` locally) |
| ColPali, smoke | `colpali_evaluation.ipynb`, `TASKS=["energy"]`, `MODE="smoke"` | `rankings_colpali_smoke.json` |
| ColPali, full | `python src/run_colpali.py --subset full` | `rankings_colpali.json` |
| BM25, full (fresh OCR) | `python src/run_bm25.py --subset full --force-ocr` | `rankings_bm25.json` |
| Scoring | `python src/evaluate_retrieval.py --check-reference` on the new files | `metrics.json` |

New outputs were written outside the repository; nothing in `docs/results/` was overwritten.

## Results

| Check | Result |
| --- | --- |
| ColPali smoke (3 queries) | identical order of all 10 pages, max score difference 0 |
| ColPali full | 25/25 queries identical (all 100 pages), max score difference 0; `fp16-full`, batch 4, `official` |
| BM25 full | 25/25 queries identical, max score difference 0; 100 pages OCR'd afresh, 0 extraction failures |
| Evaluator checks | self-check, ranking validity (25 x 100), 4/4 hand-checked ranks, closed-form nDCG@5 / Recall@5 on every query: all pass |
| nDCG@5 | BM25 0.9200, ColPali 0.9772 (same as `metrics.json`, including bootstrap intervals and per-query values) |
| Recall@5 | BM25 0.920, ColPali 1.000 (same) |
| `bm25_chunk` (not archived for `full`) | nDCG@5 0.9200, equal to the page variant |

## Discrepancies and how they were handled

1. **Archived BM25 smoke is not comparable.** `rankings_bm25_smoke.json` is a local dev run (Windows, Tesseract v5.5.3); the Kaggle
   rerun (Tesseract 5.3.4) differs on q003 (order) and by up to 0.83 in score. OCR version, not code, explains it. The `full`
   rerun, which uses the same OCR version as the archived run, is the valid check.
2. **`git.dirty = true` in the archived metadata** (commit `2085754`). The reruns are clean at `fc331b4` and give identical rankings,
   so the dirty flag did not affect the results.
3. **Timings are not reproduced and are not claimed to be.** BM25 OCR used 1 worker in the archived `full` run and 4 workers now
   (2.46 s/page vs 0.92 s/page wall); ColPali indexing 0.355 vs 0.339 s/page on a different GPU of the T4 x2 instance. Timings are
   separate-session observations, as `comparison.md` states.
4. **Paired-session checks warn** because BM25 and ColPali ran in separate notebooks. Archived rankings also have no stored hash;
   new runs do.

No code defect was found, so no issue was opened. `src/README.md` now documents the `full` rerun (section "Reproduction check").

## Not covered

Only Energy `smoke` and `full` were rerun; the three 100-query tasks and the 977-page Energy run were not. The MaxSim unit test
ran only through the Kaggle ColPali run, not locally.
