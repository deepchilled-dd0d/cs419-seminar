# RE-08 reproduction check

Updated 23/12/2026 against the artifacts merged in PR #14 (main commit
`8264d266`). Full-pool paired Kaggle runs are now archived for all four tasks:
Energy in `paired/energy_full_cf2be6b9cfd44eedaa5d9c76cda4a083/`, and
Government, Healthcare and Artificial Intelligence in
`paired/three_tasks_full_575829bd49034435a78b23cdee437a9a/`.

## Checks repeated locally

From the repository root:

| Check | Result |
| --- | --- |
| `python -m unittest discover -s src/tests` | 44 passed, 4 skipped because optional local dependencies are unavailable |
| `python src/evaluate_retrieval.py --aggregate --check-reference --check-only` | Passed; all four task aggregates and saved hand references checked. Macro nDCG@5: BM25 88.5, chunked BM25 87.7, ColPali 96.3; paired ColPali − BM25 +7.77 points, 95% bootstrap CI [5.21, 10.38]. |
| `latexmk -g -pdf -interaction=nonstopmode -halt-on-error -cd docs/report/main.tex` | Passed; 19 pages, citations resolved. |
| `latexmk -g -pdf -interaction=nonstopmode -halt-on-error -cd docs/presentation/presentation.tex` | Passed; 12 slides. |

The paired archive READMEs record Kaggle sessions, notebook versions, clean
source commits, pool sizes, environment, metric checks and timing boundaries.
The three-task archive reports completed 100-query runs for each task; the
Energy archive reports the corresponding full-pool run. Combined paired
quality matches the archived four-task aggregate after rounding. Fresh local
evaluation checks saved ranking and metric artifacts; it does not independently
re-execute the Kaggle models.

## Limits and remaining actions

The original historical runs still lack recoverable source/version provenance;
new paired runs do not repair that history. Timing values remain observations
with different CPU/GPU workloads and phase boundaries, not a controlled speed
comparison. Four local unit tests were skipped due to missing optional
dependencies. Human review of report/deck claims, a real group rehearsal, and
course delivery remain pending; no approval or rehearsal is implied here.
