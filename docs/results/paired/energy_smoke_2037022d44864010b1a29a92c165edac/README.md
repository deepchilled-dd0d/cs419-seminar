# Kaggle paired Energy smoke check

Private Kaggle kernel: [CS419 RE05 Paired Smoke, version 1](https://www.kaggle.com/code/thinlcquch/cs419-re05-paired-smoke)
Run class: `dev_smoke`; subset: Energy smoke (3 queries × 10 pages); date:
23/12/2026 UTC. Both systems share session ID
`2037022d44864010b1a29a92c165edac`. This checks the paired execution path; it
is not a full-pool timing comparison and is not used in the report's official
results.

The ColPali run used `vidore/colpali-v1.3-hf` revision
`133a9eb02947310513f52f8f0d39d622e0eab8dc`, fp16, page batch 4, on a Kaggle
Tesla T4. It recorded 0.279 s/page indexing, 28.0 ms mean query time, and
257.5 KiB/page embeddings. BM25 used Tesseract 5.3.4 and four OCR workers;
fresh OCR wall time was 0.965 s/page. These are smoke observations on ten
pages, not comparable full-dataset performance estimates.

`python src/evaluate_retrieval.py --results-dir docs/results/paired/energy_smoke_2037022d44864010b1a29a92c165edac --subset smoke --check-only`
validates rankings and closed-form metrics for all three systems. Each has
nDCG@5 1.0 and Recall@5 1.0 on the three smoke queries. Compared with the
archived Energy smoke rankings, ColPali page ordering and scores match exactly.
BM25 matches on q001 and q005; on q003, two non-gold pages swap positions 5
and 6. Its top-five metric remains unchanged. The smoke comparison therefore
exposes small OCR/score sensitivity and does not establish full-run
reproducibility.

The folder contains the three complete ranking files, metadata for both
systems and both BM25 variants, the compact OCR cache, and runner logs. The
Kaggle execution log is `cs419-re05-paired-smoke.log` at the kernel output
page. Notebook metadata records this kernel/version; the historical full-run
version fields remain unavailable.
