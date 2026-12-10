# RE-05: BM25 and ColPali runs on the frozen evaluation subset

Runs the two systems of `docs/summary/evaluation_protocol.tex` on the pages and queries fixed in
`docs/results/evaluation_manifest.json` (RE-04) and saves everything RE-06 needs: full rankings, run
metadata (versions, hardware, timings, memory, index size, extraction failures) and logs.

| System | What it does | Where |
| --- | --- | --- |
| A: BM25 | Tesseract OCR of each page image, one BM25 document per page (`rank_bm25.BM25Okapi`, k1=1.5, b=0.75) | `bm25_pipeline.py`, `run_bm25.py`, `bm25_evaluation.ipynb` |
| B: ColPali | `vidore/colpali-v1.3-hf` on the page images, MaxSim over the full multi-vector page embedding | `colpali_pipeline.py`, `run_colpali.py`, `colpali_evaluation.ipynb` |

Shared code: `retrieval_common.py` (manifest, hash-checked images, ranking convention, timers, metadata),
`hardware.py` (platform/GPU detection and the automatic configuration plan). Tests: `python -m unittest discover -s src/tests`.

## Run it

Every command works from the repository root. Subsets are the pre-registered ones from the manifest:
`smoke` (3 queries / 10 pages, pipeline check only), `reduced` (25 / 50) and `full` (25 / 100).

```bash
pip install -r src/requirements.txt          # install PyTorch first, see below
python src/run_colpali.py --plan-only        # show detected hardware and the plan, load nothing
python src/run_bm25.py    --subset smoke
python src/run_colpali.py --subset smoke
python src/run_bm25.py    --subset full
python src/run_colpali.py --subset full      # official run: use an fp16/bf16 GPU (Kaggle/Colab T4 or better)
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

`run_class` in the metadata says what a run is: `official` = full precision on the `full` subset; `dev_quantized`,
`dev_cpu`, `dev_smoke`, `dev_reduced` = development runs. **Quantization changes the embeddings, so a quantized
run's rankings are not interchangeable with an fp16/bf16 run** and its timings are not comparable with other
hardware. Use a paired run with fresh OCR for like-for-like timings under the protocol.

## Outputs (`docs/results/`)

`rankings_<system>.json` is `{query_id: [{"page_id", "score"}, ...]}`, always the complete pool, sorted by score
descending with ties broken by `page_id` ascending. Non-`full` subsets get a suffix (`rankings_bm25_smoke.json`), so they
never overwrite an official file. A diagnostic full-pool run also has a suffix such as `_full_dev_quantized` or
`_full_dev_cpu`, applied to the ranking, metadata, log, and ColPali index. The evaluator can select it with
`--colpali-run-class dev_quantized` or `--colpali-run-class dev_cpu`.

`run_metadata_<system>.json` records versions, hardware, parameters, timings, peak GPU memory, index size,
extraction failures, tie statistics, per-query gold ranks, deviations and, for new runs, a ranking hash.
`ocr_text_tesseract.json` caches OCR text by image hash and engine version. `logs/` holds the execution logs.
ColPali embeddings go to the selected output directory's `artifacts/`, or `src/artifacts/` with default paths.
RE-06's `evaluate_retrieval.py` computes the official nDCG@5 and Recall@5.

Pins live in the run metadata; the manifest is not edited, so `src/build_evaluation_manifest.py` keeps reproducing it exactly.

## What has been verified (and what has not)

| Check | Result |
| --- | --- |
| Unit tests (`python -m unittest discover -s src/tests`) | 32 pass, including evaluation input validation, isolation of diagnostic outputs, and the stored reference cases |
| BM25 `full` on CPU (Tesseract 5.5.3), local | all 100 pages OCR'd (0 extraction failures), ~1.7 s/page, complete rankings for 25 queries |
| ColPali `smoke` on RTX 3050 6 GB, local | auto-selected `int8`, page batch 2 (`dev_quantized`); 257.5 KiB/page = paper; peak 4.2 GiB; MaxSim equals `processor.score_retrieval` (rel. diff 0.002); query prefix verified on token ids |
| Both notebooks executed end to end (`smoke`) | OK |
| Archived Kaggle `full` runs | BM25 on CPU with Tesseract 5.3.4 and ColPali fp16 on Tesla T4, in separate sessions |
| Paired `full` Kaggle rerun | Pending execution on a GPU |

Local run versions: Python 3.13, torch 2.11.0+cu128, transformers 5.27.0, bitsandbytes 0.50.2, rank_bm25 0.2.2.
The Kaggle versions are in the archived run metadata.

## Scoring the rankings (RE-06)

```
python src/evaluate_retrieval.py                               # evaluate a valid run
python src/evaluate_retrieval.py --check-reference              # also reproduce the archived hand checks
python src/evaluate_retrieval.py --check-only --check-reference # validate without writing
```

It needs only `numpy`. Results and discussion: `docs/results/comparison.md`.

## Protocol details implemented

Same 100 pages/25 queries/labels for both systems; complete rankings; warm-up of 4 pages and 3 queries (discarded);
indexing repeated 3x (OCR is measured once, from a fresh pass, and flagged `ocr_timing_valid: false` if the text came from
the cache); 5 query passes at batch size 1 with encode and scoring timed separately; `torch.cuda.synchronize()` before
every timer read; peak GPU memory reset per phase; index size in memory and on disk (paper: 257.5 KiB/page; 1030 vectors x 128 x 2 bytes).
The ColPali query prefix `"Query: "` (what the checkpoint was trained with; the processor default is `"Question: "`) is set
explicitly and checked on the encoded token ids at run time.

## Troubleshooting

* `CERTIFICATE_VERIFY_FAILED` when downloading: the runners use `truststore` (OS certificate store) if installed; or `pip install pip-system-certs`.
* Very slow model loading, `429 Too Many Requests` or odd errors while loading with transformers 5: transformers 5 downloads
  "hub kernels" for every layer when the `kernels` package is installed. The runner sets `USE_HUB_KERNELS=NO` before importing
  transformers (recorded in the metadata); set `HF_TOKEN` if you still hit Hub rate limits.
* `Tesseract not found`: set `TESSERACT_CMD`, or `apt-get install -y tesseract-ocr` on Kaggle/Colab.
* Out of disk: the HF cache needs ~8 GB; set `HF_HOME` to a bigger drive.
* `No ColPali configuration fits this machine`: GPU has < ~3.6 GiB free (the 4-bit model needs ~2.8 GiB plus headroom); use Kaggle/Colab.
* If fp16 yields non-finite embeddings, the runner tries emulated bf16 and reports the change.
