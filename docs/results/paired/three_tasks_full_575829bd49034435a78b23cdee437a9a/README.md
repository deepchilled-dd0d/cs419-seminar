# Paired full-pool Government, Healthcare and AI runs

Private Kaggle kernel: [CS419 RE05 Paired Smoke, version 3](https://www.kaggle.com/code/thinlcquch/cs419-re05-paired-smoke)
completed 23/12/2026 UTC. Tasks: Government reports (100 × 972 pages),
Healthcare industry (100 × 965), and Artificial intelligence (100 × 968).
Each BM25 run did fresh OCR. Within every task, whole-page BM25, chunked
BM25, and ColPali share session ID `575829bd49034435a78b23cdee437a9a`.
Notebook version and clean code commit are recorded in each metadata file.
All runs use manifest 1.2.0, seed 419, pinned task manifests/dataset revisions,
dual Tesla T4 GPUs, 4 CPUs, 31.3 GiB RAM, fp16 ColPali page batch 4 and the
released `vidore/colpali-v1.3-hf` checkpoint. The permitted fp16 deviation is
recorded because T4 has no native bf16.

## Quality verification

Each task's complete 100-query rankings pass the shared evaluator, hand
references (2 Government, 2 Healthcare, 1 AI), and closed-form metric checks.
Paired provenance checks pass for each system pair. The combined new paired
outputs for all four tasks (Energy version 2 plus these three version 3 runs)
reproduce the archived macro results exactly after rounding:

| Task | BM25 page nDCG@5 | BM25 chunks | ColPali | ColPali − BM25 [paired 95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Government reports | 85.68 | 84.21 | 96.09 | +10.40 [5.03, 16.27] |
| Healthcare industry | 87.77 | 88.49 | 97.89 | +10.12 [5.02, 15.57] |
| Artificial intelligence | 96.10 | 92.80 | 96.63 | +0.53 [-3.54, 4.18] |
| Four-task macro, including Energy v2 | 88.54 | 87.70 | 96.31 | +7.77 [5.21, 10.38] |

These four-task values are available in the included evaluator output
`metrics_all_tasks.json`; the new paired quality results match the existing
report tables. The AI difference is inconclusive.

## Timing observations

| Task | Pages | Fresh BM25 OCR + build (s/page) | ColPali page encoding (s/page) | BM25 query (ms) | Chunk query (ms) | ColPali query (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Government reports | 972 | 0.983 | 0.364 | 4.25 | 10.97 | 35.62 |
| Healthcare industry | 965 | 0.954 | 0.338 | 4.36 | 10.06 | 34.98 |
| Artificial intelligence | 968 | 0.899 | 0.365 | 4.43 | 9.20 | 35.66 |

BM25 runs on CPU; ColPali page encoding and query encoding/MaxSim use GPU.
BM25 indexing timing includes fresh OCR wall time and index build; ColPali's
page encoding excludes image decoding and model loading. The paired session
removes cross-session variation for these task runs, but CPU/GPU and phase
boundaries still differ, so it does not establish a controlled speedup.
Queries are complete rankings for the same per-task pools; ColPali query time
includes encoding plus MaxSim and sorting.

## Archived outputs and recheck

`kaggle_outputs.zip` contains all 27 result files: complete rankings for all
three systems/tasks, run metadata, OCR caches and runner logs. `kaggle_kernel.log`
is the execution log. `metrics_all_tasks.json` combines these runs with the
Energy full-pool paired run archived in the adjacent `energy_full_...` folder.
After extracting `kaggle_outputs.zip` into a temporary result directory, verify
each task from the repository root, for example:

```bash
python src/evaluate_retrieval.py --results-dir <unzipped-output-dir> --task government_reports --mode paper --check-only --check-reference
python src/evaluate_retrieval.py --results-dir <unzipped-output-dir> --task healthcare_industry --mode paper --check-only --check-reference
python src/evaluate_retrieval.py --results-dir <unzipped-output-dir> --task artificial_intelligence --mode paper --check-only --check-reference
```
