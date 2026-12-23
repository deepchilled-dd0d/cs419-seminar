# RE-05: BM25 and ColPali runs on the frozen evaluation subset

Runs the two systems of `docs/summary/evaluation_protocol.tex` on the pages and queries fixed in
`docs/results/evaluation_manifest.json` (RE-04) and saves everything RE-06 needs: full rankings, run
metadata (versions, hardware, timings, memory, index size, extraction failures) and logs.

| System | What it does | Where |
| --- | --- | --- |
| A: BM25 | Tesseract OCR of each page image, then two variants from one OCR pass: `bm25` = one document per page, `bm25_chunk` = paragraph-aligned chunks (<= 1200 chars) with page score = max over chunks, like the paper's text pipeline (`rank_bm25.BM25Okapi`, k1=1.5, b=0.75) | `bm25_pipeline.py`, `run_bm25.py`, `bm25_evaluation.ipynb` |
| B: ColPali | `vidore/colpali-v1.3-hf` on the page images, MaxSim over the full multi-vector page embedding | `colpali_pipeline.py`, `run_colpali.py`, `colpali_evaluation.ipynb` |

Shared code: `retrieval_common.py` (manifest, hash-checked images, ranking convention, timers, metadata),
`hardware.py` (platform/GPU detection and the automatic configuration plan). Tests: `python -m unittest discover -s src/tests`.

## Run it

Every command works from the repository root. **Tasks** (protocol amendment 1.2.0) are ViDoRe practical tasks in the
paper's setting (all 100 queries over all ~970 unique pages): `energy`, `government_reports`, `healthcare_industry`,
`artificial_intelligence`. Use `--task <name>` (and `--mode smoke` for a 3-query / 10-page check). Energy also has the
original subsets of its manifest (`--subset full | reduced | smoke`, 25 queries); `--task energy` = `--subset paper_energy`.
Per-task manifests: `docs/results/manifests/<task>_manifest.json` (built by `src/build_task_manifest.py`).

```bash
pip install -r src/requirements.txt          # install PyTorch first, see below
python src/run_colpali.py --plan-only        # show detected hardware and the plan, load nothing
python src/run_bm25.py    --subset smoke
python src/run_colpali.py --subset smoke
python src/run_bm25.py    --task government_reports --mode smoke
python src/run_bm25.py    --task government_reports
python src/run_colpali.py --task government_reports   # official run: use an fp16/bf16 GPU (Kaggle/Colab T4 or better)
```

* **Local (Windows/Linux):** install PyTorch for your CUDA first (<https://pytorch.org/get-started/locally/>), then
  `requirements.txt`. BM25 needs the Tesseract program (Windows: UB-Mannheim installer; the runner also looks in
  `C:\Program Files\Tesseract-OCR`, or set `TESSERACT_CMD`).
* **Kaggle / Colab:** open the notebook (upload it or `File > Import` from GitHub), turn **Internet on** and pick a GPU
  (T4 is enough for the official ColPali run). The first cell clones `main` by default. Set `REPO_BRANCH` if you are
  testing a PR. For a private repository, add a `GITHUB_TOKEN` secret with read access. The notebooks install
  `tesseract-ocr` with `apt` when needed.
  Sessions are temporary: the last cell zips `docs/results/` for download. Put the Kaggle notebook version in
  `NOTEBOOK_VERSION` so it is recorded.
* **Notebooks vs CLI:** the notebooks only call the same functions as the CLIs.
* **One official run (Kaggle, GPU T4, Internet on):** run `colpali_evaluation.ipynb` then `bm25_evaluation.ipynb`. They loop
  over `TASKS` (default: the three tasks added in 1.2.0; Energy is already done) with `MODE = "paper"`; try `MODE = "smoke"`
  first (a few minutes). Expected time on a T4 for the three tasks: ColPali about 1 hour (6 GB model download once,
  3 indexing repetitions of ~970 pages per task), BM25 about 45 minutes (OCR of ~2,900 pages on 4 CPUs). Each notebook
  ends with one zip that contains only its own result files (and the per-task OCR caches); unzip both into `docs/results/`.
  For the protocol's same-session timing, set `RUN_PAIRED = True` in `colpali_evaluation.ipynb` instead: it runs BM25 (fresh
  OCR) and then ColPali for every task under one `session_id`, into `docs/results/paired/<session_id>/`.

### Collect comparable timings on Kaggle

In `colpali_evaluation.ipynb`, set `RUN_PAIRED = True`, fill in `NOTEBOOK_VERSION`, and run `SUBSET = "smoke"` first.
Then select `SUBSET = "full"` and rerun the paired cell on a GPU. It runs BM25 with fresh OCR and ColPali in the same
session and records a shared session ID. Each run gets its own `docs/results/paired/<session_id>/` folder and a download
containing the compact results. Use `python src/evaluate_retrieval.py --results-dir <paired-results-folder>` to score the
full pair. The archived full runs were measured in separate Kaggle sessions and have no paired session ID.

## Automatic hardware adaptation (ColPali)

`hardware.detect_environment()` records platform (Kaggle / Colab / local), every GPU (name, total and *free* VRAM,
compute capability, native bf16), RAM, CPUs and library versions. `hardware.plan_colpali()` turns that into an ordered
list of candidates and `colpali_pipeline.select_and_load()` loads each one and **probes it with a real batch**; CUDA
out-of-memory or NaN/inf embeddings fall through to the next candidate or a smaller batch. All attempts are written to
`run_metadata_colpali*.json` (`config_selection.attempts`).

| Candidate (tried in this order) | Used when | Page batch sizes tried |
| --- | --- | --- |
| `bf16-full` | GPU with native bf16 (Ampere or newer: A100, L4, RTX 30xx/40xx) and ~7 GiB free | 4, 2, 1 |
| `fp16-full` | GPU without bf16 (T4, P100) | 4, 2, 1 |
| `bf16-full-emulated` | T4/P100 only if fp16 gives NaN/inf | 4, 2, 1 |
| `int8` | weights in fp16 do not fit (e.g. 6 GiB GPU) | 2, 1 |
| `nf4` | int8 does not fit or fails | 2, 1 |
| `fp32-cpu` | only with `--allow-cpu` and no GPU; smoke tests only | 1 |

`int8` / `nf4` quantize **only the language model** (126 linear layers). The vision tower, the projector and the final
projection head stay in bf16/fp16: quantizing the head breaks the embedding normalization, and page detail matters.
Measured weights on GPU: int8 3.6 GiB, nf4 2.7 GiB (full precision ~5.9 GiB).

Rules: only one GPU is used (the one with the most free memory) so timings are fair; the batch size never goes above the
protocol's 4; every step below the protocol reference is listed in `deviations_from_protocol`. Expected outcomes: T4 15 GB
-> fp16, batch 4; L4/A100 -> bf16, batch 4; RTX 3050 6 GB -> int8 or nf4, batch 1-2. Use `--force-config` / `--batch-size` to override.

The Hugging Face cache is moved automatically to the drive with most free space if the default drive has less than
8 GiB free (set `HF_HOME` yourself to override). The model is about 6 GB; the dataset file is 274 MB.

### Official vs dev runs

`run_class` in the metadata says what a run is: `official` = full precision on a complete subset (`full` or `paper_energy`); `dev_quantized`,
`dev_cpu`, `dev_smoke`, `dev_reduced` = development runs. **Quantization changes the embeddings, so a quantized
run's rankings are not interchangeable with an fp16/bf16 run** and its timings are not comparable with other
hardware. Use a paired run with fresh OCR for like-for-like timings under the protocol.

## Outputs (`docs/results/`)

`rankings_<system>.json` is `{query_id: [{"page_id", "score"}, ...]}`, always the complete pool, sorted by score
descending with ties broken by `page_id` ascending. `<system>` is `bm25`, `bm25_chunk` or `colpali`. Subsets other than
`full` get a suffix (`rankings_bm25_chunk_paper_energy.json`, `rankings_bm25_smoke.json`), so they never overwrite another
subset's file. A diagnostic (non-official) run on a complete subset gets an extra suffix such as `_full_dev_quantized` or
`_paper_energy_dev_quantized`, applied to the ranking, metadata, log and ColPali index; the evaluator selects it with
`--colpali-run-class dev_quantized` (or `dev_cpu`).

`run_metadata_<system>.json` records versions, hardware, parameters, timings with their boundaries, peak GPU memory, index
size, extraction failures, tie statistics, per-query gold ranks, deviations, the `session_id` of a paired run and, for new
runs, the SHA-256 of the rankings file. `ocr_text_tesseract[_<task>].json` caches OCR text by image hash and engine version.
`logs/` holds the execution logs. ColPali embeddings go to the selected output directory's `artifacts/`, or
`src/artifacts/` with default paths. RE-06's `evaluate_retrieval.py` computes the official nDCG@5 and Recall@5; the
`sanity_metrics_not_official` field is only a quick check.

Pins live in the run metadata; the manifest holds no run-time pins, so `src/build_evaluation_manifest.py` keeps reproducing it
exactly (manifest 1.1.0 only *appended* the `paper_energy` subset to 1.0.0).

## What has been verified (and what has not)

| Check | Result |
| --- | --- |
| Unit tests (`python -m unittest discover -s src/tests`) | 44 pass: hardware plan with fake profiles, ranking convention, protocol worked example, manifests 1.1.0 / 1.2.0 (only appended; subset sizes; pins), task plumbing, BM25 toy case, chunking and max-pooling, MaxSim vs naive loop, metric code, evaluation input validation (provenance, ranking hashes, CRLF), isolation of diagnostic outputs, stored reference cases |
| Kaggle, Tesla T4, `full` (25 / 100), 10/12/2026 | ColPali auto-selected `fp16-full`, batch 4, no NaN, `official`; BM25 with Tesseract 5.3.4 `official`; separate sessions |
| Kaggle, Tesla T4, `paper_energy` (100 / 977), 10/12/2026 (UTC) | ColPali `fp16-full`, batch 4, first attempt, no NaN, 0.31 s/page, peak 6.8 GiB; BM25 Tesseract 5.3.4 with 4 OCR workers, 0.84 s/page wall; all three runs `official`. Scored in `docs/results/metrics_paper_energy.json` |
| Kaggle, Tesla T4, `paper_<task>` for the three added tasks, 11/12/2026 (UTC) | ColPali `fp16-full`, batch 4, first attempt for every task, 0.33-0.39 s/page, peak 6.8 GiB; BM25 Tesseract 5.3.4, 4 OCR workers, 0.91-1.00 s/page wall; all nine runs `official`. Scored per task and with `--aggregate` (`docs/results/metrics_all_tasks.json`), discussed in `docs/results/comparison.md` |
| Kaggle, Tesla T4, versioned paired full-pool reruns, 23/12/2026 (UTC) | Energy run in kernel version 2; Government, Healthcare and AI in version 3. Both systems share a session per task; BM25 uses fresh Tesseract OCR. Complete rankings, metadata, logs and paired evaluator outputs are archived under `docs/results/paired/`. Four-task quality agrees with the original metrics after rounding; see `docs/results/comparison.md`. |
| Local, `paper_energy` and the three added tasks, 11/12/2026, **dev only** | BM25 paper runs on all tasks; ColPali `nf4` on the 6 GB laptop GPU for Energy; manifests reproduce byte for byte; both notebooks looped over the three tasks in `smoke` mode, and `RUN_PAIRED` was run in `smoke` mode (one `session_id` for BM25 and ColPali, ranking hashes verified by the evaluator). These numbers are not reported anywhere |
| Paired full-pool Kaggle runs, 23/12/2026 | all four tasks now have a per-task same-session run with fresh OCR and explicit notebook version. These supplement, and do not overwrite, the archived four-task run outputs. |

Local run versions: Python 3.13, torch 2.11.0+cu128, transformers 5.27.0, bitsandbytes 0.50.2, rank_bm25 0.2.2.
The Kaggle versions are in the run metadata.

## Scoring the rankings (RE-06)

```
python src/evaluate_retrieval.py --check-reference                    # 25 / 100 subset -> docs/results/metrics.json
python src/evaluate_retrieval.py --subset paper_energy --check-reference   # 100 / 977 -> metrics_paper_energy.json
python src/evaluate_retrieval.py --task healthcare_industry --check-reference   # one more task -> metrics_paper_<task>.json
python src/evaluate_retrieval.py --aggregate                            # every task with results -> metrics_all_tasks.json
python src/evaluate_retrieval.py --check-only --check-reference         # validate without writing
```

It needs only `numpy`. It scores every system whose rankings exist (`bm25`, `bm25_chunk`, `colpali`), refuses inputs whose
required provenance fails (pins, subset, counts, run class, rankings hash when recorded), runs the self-check, a closed-form
check on every query and, with `--check-reference`, the hand-checked ranks of that subset, and compares ColPali with each BM25 variant
(paired bootstrap). `--aggregate` reports each task and the macro average over tasks (each task weighted equally,
like the paper's "Avg." column) with a bootstrap that resamples queries within each task, next to the paper's Table 2
values for the same tasks. Results and discussion: `docs/results/comparison.md`.

## Protocol details implemented

Within a task, the same pages, queries and labels for every system; complete rankings; warm-up of 4 pages and 3 queries (discarded);
indexing repeated 3x (OCR is measured once, from a fresh pass, and flagged `ocr_timing_valid: false` if the text came from
the cache; it runs in parallel on several single-threaded Tesseract processes, so `ocr_seconds_per_page` is a latency under
load and `ocr_wall_seconds_per_page` is the throughput, see `ocr_workers`; JPEG decoding is excluded); 5 query passes at batch size 1 with encode and scoring timed separately; `torch.cuda.synchronize()` before
every timer read; peak GPU memory reset per phase; index size in memory and on disk (paper: 257.5 KiB/page; 1030 vectors x 128 x 2 bytes).
The ColPali query prefix `"Query: "` (what the checkpoint was trained with; the processor default is `"Question: "`) is set
explicitly and checked on the encoded token ids at run time.

## Reproduction check (RE-08)

The notebooks run `smoke` or `paper` only. To rerun the archived 25-query, 100-page `full` subset on Kaggle (T4, Internet on), run the
notebook's clone and install cells, then add one cell: `!python src/run_colpali.py --subset full` in `colpali_evaluation.ipynb`, or
`!python src/run_bm25.py --subset full --force-ocr` in `bm25_evaluation.ipynb`. Results go to `docs/results/` of the clone, so zip and
download them before the session ends. Score with `python src/evaluate_retrieval.py --results-dir <folder> --check-reference`. The
2026-12-11 rerun matched the archived rankings and metrics exactly; see `docs/results/reproduction_check.md`.

## Troubleshooting

* `CERTIFICATE_VERIFY_FAILED` when downloading: the runners use `truststore` (OS certificate store) if installed; or `pip install pip-system-certs`.
* Very slow model loading, `429 Too Many Requests` or odd errors while loading with transformers 5: transformers 5 downloads
  "hub kernels" for every layer when the `kernels` package is installed. The runner sets `USE_HUB_KERNELS=NO` before importing
  transformers (recorded in the metadata); set `HF_TOKEN` if you still hit Hub rate limits.
* `Tesseract not found`: set `TESSERACT_CMD`, or `apt-get install -y tesseract-ocr` on Kaggle/Colab.
* Out of disk: the HF cache needs ~8 GB; set `HF_HOME` to a bigger drive.
* `No ColPali configuration fits this machine`: GPU has < ~3.6 GiB free (the 4-bit model needs ~2.8 GiB plus headroom); use Kaggle/Colab.
* fp16 on a Kaggle Tesla T4 gave finite embeddings and a correct MaxSim cross-check for this model (runs of 10-11/12/2026).
  If fp16 ever yields non-finite embeddings, the runner tries emulated bf16 and reports the change.
* RAM: ColPali keeps all decoded pages in memory (about 11 MB each, ~11 GB for 977 pages); Kaggle (31 GB) and a 16 GB+ laptop are fine.
* Why `colpali-v1.2-hf` is not offered: its card says it was trained with a five-token `<unused0>` query buffer while the
  `transformers` processor appends ten `<pad>` tokens, so a faithful run needs its own query path (not implemented).
