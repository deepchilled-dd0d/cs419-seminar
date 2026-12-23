# BM25 vs ColPali on four ViDoRe practical tasks (RE-06)

Version 3.1 · last updated 11/12/2026 (Asia/Ho_Chi_Minh) · owner: Thịnh · reviewer: Kỳ

Version 3.1 merges the review corrections of version 1.1 (storage definition, hand checks behind `--check-reference`,
separate-session wording, q012 wording) into version 3.0. It reports the paper-aligned setting on **four** ViDoRe practical tasks (protocol amendments 1.1.0 and 1.2.0):
Energy, Government reports, Healthcare industry, Artificial intelligence. Each task has 100 queries ranked over all of
its ~970 unique pages. Earlier results are kept in the appendices: Energy details (version 2.0) in Appendix A, and the
first 25-query, 100-page run (version 1.0) in Appendix B.

Every number comes from the files below, all produced by `python src/evaluate_retrieval.py` from the saved rankings and
run metadata:

- `docs/results/metrics_all_tasks.json` (`--aggregate`)
- `docs/results/metrics_paper_<task>.json` (`--task <task>`, or `--subset paper_energy`)
- `docs/results/metrics.json` (the 25-query run)

The only numbers not taken from those files are the hand checks and the published values, which are labelled as such.

Statements are kept apart as **(M) team measurement**, **(P) published by the paper** and **(I) interpretation**.

## 1. Setup (M)

| Item | Value |
| --- | --- |
| Tasks | ViDoRe `syntheticDocQA_{energy, government_reports, healthcare_industry, artificial_intelligence}_test`, each pinned to a dataset revision and file SHA-256 (Energy: `docs/results/evaluation_manifest.json`; others: `docs/results/manifests/<task>_manifest.json`) |
| Per task | All 100 queries, ranked over all unique pages of the split: 977 / 972 / 965 / 968 pages. One gold page per query. 400 queries in total |
| Metrics | nDCG@5 (primary) and Recall@5; binary gain; ties broken by page_id ascending; one implementation for all systems and tasks |
| Uncertainty | Per task: 95% percentile bootstrap over queries (10,000 resamples, seed 419); Recall@5 uses a 95% Wilson interval. Across tasks: macro average (each task weighted equally, like the paper's "Avg."), with a bootstrap that resamples queries **within** each task. Differences are paired on the same draws |
| `bm25` | Tesseract 5.3.4 OCR (`--oem 1 --psm 3`, eng); one `rank_bm25.BM25Okapi` document per page (k1 1.5, b 0.75) |
| `bm25_chunk` | Same OCR text, split into paragraph-aligned chunks of ≤ 1200 characters (2.25–2.68 chunks per page; the paper reports 2.1). Page score = max over the page's chunks |
| `colpali` | `vidore/colpali-v1.3-hf@133a9eb0`, fp16, page batch 4, MaxSim. The automatic plan chose `fp16-full` on the first attempt for every task |
| Runs | Kaggle, 4 CPUs, 31.3 GiB RAM, 2 × Tesla T4. All 12 runs are `official`. Energy ran on 10/12/2026 (commit `5bdecf0`); the other three tasks ran on 11/12/2026 (commit `6cdbe73`), ColPali first and BM25 afterwards |
| Deviations | ColPali: fp16 instead of bf16, because the T4 has no native bf16 (allowed by the protocol). BM25: OCR on 4 parallel single-threaded Tesseract processes (amendment 1.1.0) |

## 2. The metric code was checked (M)

Checks 1, 2, 4 and the required parts of 5 run every time `evaluate_retrieval.py` runs; the hand checks (3) run with
`--check-reference`. Any failure stops the script before metrics are written.

1. **Worked example.** The protocol's worked example is reproduced: gold ranks (1, 2, 4, 7, 5) give nDCG@5 0.4897 and Recall@5 0.8.
2. **Closed form.** On every query of every system and task (1,200 query-system pairs), the general DCG/IDCG code equals 1/log2(r+1), where r is found by a plain scan of the ranking.
3. **Hand checks.** Rankings were computed by hand from the raw ranking files: 5 for Energy (Appendix A), plus the 5 below. All 10 agree with the code.

   | System | Query | Raw file | Hand value (nDCG@5, Recall@5) |
   | --- | --- | --- | --- |
   | colpali | gov029 | gold 4th (15.79 / 15.69 / 15.42 / **15.17**) | 1/log2(5) = 0.4307, 1 |
   | bm25 | gov010 | gold has score 0, 960th; 18 pages score 0, the first at 955th | 0, 0 |
   | bm25 | hc058 | gold 4th (32.00 / 30.57 / 24.43 / **23.69**) | 0.4307, 1 |
   | colpali | hc027 | gold 3rd (23.74 / 23.02 / **22.89**) | 1/log2(4) = 0.5, 1 |
   | colpali | ai012 | gold 7th (score 12.96; 5th-ranked page 13.17) | 0, 0 |

4. **Validity.** Every ranking holds the complete pool, with no duplicates and only finite scores, in the protocol's order.
5. **Provenance.** Every run records the dataset revision and file hash of its manifest, the manifest version and seed, its subset and counts, run class `official`, and OCR timing measured in the run itself. Runs made with the current code also store the SHA-256 of their rankings file, which the evaluator verifies; the runs reported here predate that field, so for them the hash check is reported as unavailable.
6. **ColPali stability.** MaxSim equals `processor.score_retrieval` (max relative difference 2.8–3.7e-4). Embeddings were identical across the 3 indexing repetitions, and rankings were identical across the 5 query passes.

## 3. Retrieval quality (M)

nDCG@5 × 100 per task, and the macro average (95% CI):

| Task | BM25, whole page | BM25, chunks | ColPali v1.3 | ColPali − BM25 (whole page) [paired 95% CI] |
| --- | --- | --- | --- | --- |
| Energy | 84.6 [78.2, 90.6] | 85.3 | **94.6** [90.2, 98.3] | **+10.0** [+4.3, +16.1] |
| Government reports | 85.7 [79.6, 91.3] | 84.2 | **96.1** [93.4, 98.4] | **+10.4** [+5.0, +16.3] |
| Healthcare industry | 87.8 [82.4, 92.7] | 88.5 | **97.9** [95.9, 99.6] | **+10.1** [+5.0, +15.6] |
| Artificial intelligence | 96.1 [93.5, 98.4] | 92.8 | **96.6** [92.9, 99.6] | +0.5 [−3.5, +4.2] |
| **Macro average** | **88.5** [86.0, 91.1] | 87.7 [84.9, 90.3] | **96.3** [94.7, 97.8] | **+7.8** [+5.2, +10.4] |

Recall@5, the macro average over the four tasks: BM25 0.943, BM25 with chunks 0.935, ColPali 0.983.

| Comparison over all 400 queries (macro) | Δ nDCG@5 [95% CI] | Queries better / worse / equal |
| --- | --- | --- |
| ColPali − BM25, whole page | **+0.078** [+0.052, +0.104] | 65 / 14 / 321 |
| ColPali − BM25, chunks | **+0.086** [+0.060, +0.114] | 71 / 13 / 316 |
| BM25 chunks − BM25 whole page | −0.008 [−0.025, +0.008] | 26 / 34 / 340 |

- **Overall:** ColPali has the higher mean in every task. The gap is clearly positive overall and in Energy, Government reports and Healthcare industry, each by about 10 points.
- **Artificial intelligence:** whole-page BM25 is about as good as ColPali (96.1 vs 96.6), and the interval of the difference contains 0.
- **Chunking with max-pooling** gives no gain overall. It is **worse** on Artificial intelligence: −3.3 points, CI [−6.6, −0.6]. On the other tasks the difference is within ±1.5 points and its CI contains 0.

## 4. Where each system wins: text on the gold page (M, descriptive)

The 400 queries are split into quartiles by the number of OCR tokens on their gold page, pooling all tasks
(`metrics_all_tasks.json` → `by_gold_page_text_length_descriptive`). Whole-page BM25 is compared with ColPali.

| OCR tokens on the gold page | n | BM25 nDCG@5 | ColPali nDCG@5 | Δ | BM25 better / ColPali better |
| --- | --- | --- | --- | --- | --- |
| 0–245 (least text) | 100 | 0.768 | 0.938 | **+0.170** | 3 / 27 |
| 246–364 | 100 | 0.914 | 0.976 | +0.062 | 1 / 15 |
| 364–478 | 100 | 0.930 | 0.988 | +0.057 | 1 / 12 |
| 478–938 (most text) | 100 | 0.930 | 0.952 | +0.021 | **9** / 11 |

These quartiles mix tasks, and no test is applied. The table is a description, not an estimate of an effect.

## 5. Typical failures, read from single pages (M for ranks, I for causes)

**BM25 fails when the answer is not in the OCR text as words.**

| Pattern | Examples (gold rank BM25 → ColPali) |
| --- | --- |
| Visible heading missed by OCR | gov010 "… according to the image": the heading gives the answer, but OCR yields 0 tokens. BM25 score 0 (960th) → ColPali 1st. [Page inspection](error_analysis.md#gov010--a-visible-heading-absent-from-ocr) |
| Diagram or flowchart | hc099 / hc100, emergency-department discharge flowchart (115 tokens): 411 / 353 → 1 / 2 |
| Chart whose answer is visual | pe020 "which hour had the highest generation": 604 → 1 |
| Broken OCR (rotated page) | pe038: 894 (score 0) → 52 |
| Little term overlap on list pages | gov060 / gov061, an abbreviation list (100 tokens): 9 / 69 → 2 / 1. For pe050 (= q012), the directory page is 101st → 1st. The original aligns the surname with the Warsaw address, while OCR reads those fields in separate blocks and only `twardy` matches a query token. [Page inspection](error_analysis.md#pe050--the-surname-is-the-only-exact-query-token) |
| Query refers to unseen context | Government reports: the 6 queries flagged `context_cue` ("the image", "this text", …) average BM25 0.544 vs ColPali 0.917 |

**ColPali's losses are mostly on dense running text, where the query shares many words with the page.**

| Query | BM25 → ColPali | Gold-page OCR tokens |
| --- | --- | --- |
| ai058 "main approaches for representing mental objects in AI" | 1 → 8 | 609 |
| ai071 "possible outcomes of an innovative use of COTS …" | 1 → 6 | 191 |
| ai012 "recommended practices for reducing dependencies" | 2 → 7 | 348 |
| pe024 "reasons for the U.S. to be concerned about energy security" | 1 → 15 | 604 |
| gov020 / gov021 language-testing paradigms | 1 → 2 | 672 / 846 |

## 6. Efficiency (M)

| Task | OCR, wall time per page (4 workers) | BM25 query, whole page / chunks | ColPali indexing per page | ColPali query (encode + MaxSim) | ColPali peak GPU memory (indexing / query) |
| --- | --- | --- | --- | --- | --- |
| Energy | 0.84 s | 4.2 / 8.4 ms | 0.308 s | 33.9 ms (28.6 + 5.3) | 6.76 / 6.36 GiB |
| Government reports | 1.00 s | 4.0 / 9.1 ms | 0.390 s | 37.0 ms (31.1 + 6.0) | 6.77 / 6.32 GiB |
| Healthcare industry | 0.96 s | 3.9 / 8.7 ms | 0.327 s | 35.0 ms (29.8 + 5.2) | 6.76 / 6.33 GiB |
| Artificial intelligence | 0.91 s | 3.8 / 8.1 ms | 0.388 s | 36.8 ms (30.9 + 5.8) | 6.76 / 6.34 GiB |

- **Stored index size.** ColPali uses 257.5 KiB per page on disk everywhere (1030 × 128 × fp16 plus a small file header). BM25 is counted as the serialized `BM25Okapi` object **plus** the UTF-8 OCR text it needs: 3.76–4.45 KiB per page for whole pages and 4.05–4.87 KiB per page for chunks. This differs from the paper's sparse-embedding size (section 7).
- **OCR latency.** A single Tesseract call took 3.4–4.0 s per page under parallel load. Tokenize and build of the whole corpus took about 0.2 s.
- **ColPali indexing varied between tasks** (0.31–0.39 s/page), but was stable within a task: the standard deviation across repetitions was at most 5.8 s for a whole pass of ~970 pages. Whether the cause is page size or Kaggle machine load was not checked.
- **Separate sessions, one machine type.** BM25 and ColPali ran in separate notebooks (separate sessions) on the same machine type, and these runs carry no shared `session_id`. Treat the timings as per-run observations. The protocol's same-session comparison needs a paired rerun (`RUN_PAIRED = True` in `colpali_evaluation.ipynb`, which runs BM25 with fresh OCR and then ColPali under one `session_id`). The BM25 numbers are CPU time; the ColPali numbers are GPU time.
- **The "MaxSim" time includes Python sorting** of the ~970-page ranking.

## 7. Published findings (P) and how they compare

ColPali paper (arXiv:2407.01449v6), Table 2, nDCG@5 × 100. "BM25" here is the paper's Unstructured + OCR / BM25 row.

| Task | Paper BM25 | Our BM25 (whole page / chunks) | Paper ColPali | Our ColPali v1.3 | Paper gap | Our gap (whole page) |
| --- | --- | --- | --- | --- | --- | --- |
| Energy | 85.9 | 84.6 / 85.3 | 91.0 | 94.6 | +5.1 | +10.0 |
| Government reports | 83.9 | 85.7 / 84.2 | 92.7 | 96.1 | +8.8 | +10.4 |
| Healthcare industry | 87.2 | 87.8 / 88.5 | 94.4 | 97.9 | +7.2 | +10.1 |
| Artificial intelligence | 92.8 | 96.1 / 92.8 | 96.2 | 96.6 | +3.4 | +0.5 |
| Average of these four | 87.5 | 88.5 / 87.7 | 93.6 | 96.3 | +6.1 | +7.8 |

What is and is not shared with the paper:

- **Same:** the data splits, queries, gold pages and metric.
- **Different text baseline:** the paper uses Unstructured with layout detection; we use Tesseract with paragraph chunks.
- **Different checkpoint:** the paper's ColPali versus the later v1.3.
- **Different hardware and dtype:** the paper used an L4 with bf16; we used a T4 with fp16.
- **Pool size:** our pools are 965–977 distinct pages because some of the 1,000 rows repeat a page. We do not know how the paper counted repeated rows.

Published efficiency figures, for comparison only (order of magnitude; different GPU):

| Quantity | Paper | Ours |
| --- | --- | --- |
| Page encoding | 0.39 s/page (L4, Table 5) | 0.31–0.39 s/page (T4) |
| Query encoding | ~30 ms (§5.2) | 28.6–31.1 ms |
| Late interaction | ~1 ms per 1000 pages (§5.2) | 5.2–6.0 ms; ours includes sorting |
| Index size | 257.5 KB/page (Table 4) | 257.5 KiB/page; same bytes |

## 8. Interpretation (I)

1. **ColPali beats an OCR + BM25 pipeline on these four tasks.** The macro gap is +7.8 nDCG@5 points, CI [+5.2, +10.4], in the same direction as the paper's +6.1 on the same tasks. This supports the paper's R1 claim for English practical tasks; it says nothing about the academic tasks or French.
2. **Our baseline is about as strong as the paper's.** Our text baseline is within −1.3 to +3.3 points of the paper's on every task, and its macro average is 88.5 against 87.5. So the gap is not caused by a weak baseline.
3. **Our ColPali scores higher than the paper's on every task** (+0.4 to +3.6 points). The later v1.3 checkpoint is the most likely reason, but we did not test it.
4. **The advantage depends on how much of the page is text.**
   - On pages with little text (charts, diagrams, image-only pages, forms), ColPali gains 17 points on average.
   - On the densest text pages the gain falls to about 2 points, and BM25 wins 9 of the 20 queries where the two systems differ.
   - **Artificial intelligence** is the task where BM25 is strongest, both in the paper and here.
   - The paper also notes that text-dense documents are the hardest for compressing ColPali's vectors (Shift, §5.2).
   - Our quartile table fits this picture, but it is descriptive and mixes tasks.
5. **Our chunking did not reproduce the paper's benefit of max-pooling over chunks** (footnote 5). It made no difference overall, and on Artificial intelligence it hurt. Our chunks only approximate Unstructured's layout-aware chunks, so this is not evidence against the paper.
6. **Cost trade-off on this machine:**
   - **Indexing:** ColPali indexes 2.3–2.9× faster per page than parallel OCR.
   - **Queries:** ColPali answers a query 4–10× slower than BM25.
   - **Hardware and storage:** ColPali needs a GPU with about 7 GiB free, and its stored index is about 53–69× the BM25 index plus OCR text.

## 9. Limitations

- **Scope:** four English synthetic tasks from one benchmark. The academic tasks and the French Shift task are not covered.
- **Synthetic queries:** they were generated by a vision-language model from the gold page and then filtered by people (paper A.2). Some depend on context; the regular-expression `context_cue` flag is approximate.
- **One gold page per query:** other pages that could answer the query count as wrong, which affects tables of near-identical items (e.g. pe007, pe092).
- **Not the paper's systems:** our text pipeline is not the paper's, and our ColPali checkpoint is not the paper's model.
- **Timing:** one machine type but separate notebooks and days (Energy on 10/12, the other tasks on 11/12). There is one parallel OCR pass per task and no CPU RAM measurement.
- **Text-length analysis:** descriptive only. Modality strata exist only for the 25-query Energy subset.
- **No tuning on these queries.** The chunk budget was fixed beforehand from OCR text length.

## 10. Reproduce

```
python src/evaluate_retrieval.py --aggregate                                       # -> docs/results/metrics_all_tasks.json
python src/evaluate_retrieval.py --task government_reports --check-reference     # one task -> metrics_paper_<task>.json
python src/evaluate_retrieval.py --subset paper_energy --check-reference          # Energy (also: --task energy)
python src/evaluate_retrieval.py --check-reference                                # 25-query run -> metrics.json
python -m unittest discover -s src/tests
```

---

## Appendix A. Energy details (`paper_energy`, version 2.0 of this file)

**Run.** Kaggle, 10/12/2026; ColPali started 19:13 UTC and BM25 19:30 UTC.

**Quality.**

| System | nDCG@5 | Recall@5 | MRR | Recall@1 |
| --- | --- | --- | --- | --- |
| BM25 | 0.8460 | 0.90 | 0.8342 | 0.78 |
| BM25 chunks | 0.8529 | 0.90 | 0.8438 | 0.80 |
| ColPali | 0.9465 | 0.96 | 0.9447 | 0.93 |

**Paired differences.**

| Comparison | Δ nDCG@5 [95% CI] | Better / worse queries |
| --- | --- | --- |
| ColPali − BM25 | +0.1005 [+0.0433, +0.1611] | 18 / 3 |
| ColPali − BM25 chunks | +0.0936 [+0.0369, +0.1537] | 16 / 2 |
| BM25 chunks − BM25 | +0.0069 [−0.0274, +0.0416] | 6 / 6 |

**Hand checks.** All five agree with the code:
- colpali pe092: gold 5th, 0.3869
- colpali pe090: gold 14th, 0
- bm25_chunk pe006: gold 4th, 0.4307
- bm25 pe034: gold 3rd, 0.5
- bm25 pe038: gold 894th, score 0, in a tie of 165 zero-score pages

Queries where any system's gold page is outside the top 5 (gold rank BM25 / BM25 chunks / ColPali):

| Query | Ranks | Query |
| --- | --- | --- |
| pe006 | 8 / 4 / 1 | Pierce Lane reconstruction project county |
| pe007 | 15 / 18 / 9 | highway improvements for District 9 |
| pe018 | 12 / 1 / 1 | California peak demand 2030 (gold OCR: 14 tokens) |
| pe020 | 604 / 541 / 1 | hour with the highest generation (chart) |
| pe024 | 1 / 1 / 15 | U.S. energy-security concerns (dense text) |
| pe038 | 894 / 894 / 52 | gases "mentioned in the table" (rotated page) |
| pe049 | 5 / 13 / 1 | institute of Andrei Vladescu |
| pe050 | 101 / 92 / 1 | country of Leszek Twardy's organization |
| pe054 | 1 / 7 / 1 | industry that Servico caters to |
| pe065 | 13 / 16 / 1 | altitude limit "for these models" |
| pe069 | 8 / 8 / 1 | greenhouse gas reduction for 2050 |
| pe081 | 7 / 6 / 1 | national energy policy topics |
| pe090 | 801 / 794 / 14 | "companies and their locations listed on the page" |

## Appendix B. First run: Energy, 25 queries × 100 pages (`full`, manifest 1.0.0)

**Run.** Kaggle, 10/12/2026; whole-page BM25 only. Source: `docs/results/metrics.json`.

| | nDCG@5 [95% CI] | Recall@5 [95% Wilson] | MRR |
| --- | --- | --- | --- |
| BM25 (whole page) | 0.9200 [0.8000, 1.0000] | 0.92 [0.75, 0.98] | 0.9216 |
| ColPali v1.3 (fp16) | 0.9772 [0.9317, 1.0000] | 1.00 [0.87, 1.00] | 0.9700 |
| Δ ColPali − BM25 | +0.0572 [0.0000, +0.1545] | | |

- **What the numbers mean:** ColPali scored equal to or higher than BM25 on every query. Its Recall@5 of 1.00 means all 25 gold pages were in the top five; it placed 24 at rank 1 and q008 at rank 4 (nDCG@5 0.9772). The Wilson interval for Recall@5 is 0.87–1.00, and these measurements describe one selected 100-page pool.
- **Why the setting was changed:** with 100 pages, both systems sat near the ceiling and the difference rested on two queries (q008, q012). This is why the paper-aligned setting was added.
- **Resources (separate sessions):** ColPali 0.355 s per indexed page, 30.0 ms per query, 6.34 GiB peak GPU memory; BM25 2.46 s per page for sequential OCR, 0.56 ms per query. Stored index: ColPali 26,369,654 B on disk (257.52 KiB/page) vs BM25 434,812 B including OCR text (4.25 KiB/page), about 61×.
- **Hand checks:**
  - colpali q008: gold 4th, 0.4307
  - bm25 q008: gold 91st, score 0
  - bm25 q012: gold 34th
  - bm25 q001: gold 1st

  All four agree with the code.
- **Modality strata** (descriptive; 10 / 10 / 5 queries):

  | Pages | BM25 nDCG@5 | ColPali nDCG@5 |
  | --- | --- | --- |
  | Text | 1.000 | 1.000 |
  | Table / chart / figure | 0.900 | 0.943 |
  | Layout-heavy | 0.800 | 1.000 |

## Supplemental paired Energy rerun (23/12/2026)

A new versioned private Kaggle run (`cs419-re05-paired-smoke`, version 2) ran
the full 100-query / 977-page Energy pool with BM25 (fresh OCR) and ColPali
under one session ID. Full ranking files, metadata, logs and evaluator metrics
are archived at
[`docs/results/paired/energy_full_cf2be6b9cfd44eedaa5d9c76cda4a083/`](paired/energy_full_cf2be6b9cfd44eedaa5d9c76cda4a083/README.md).
All three systems validate; quality values agree with the archived Energy
metrics after rounding (ColPali 94.65 vs whole-page BM25 84.60, paired delta
+10.05 [4.33, 16.11]).

Same-session timing observations: fresh BM25 OCR wall time 0.843 s/page with
four CPU workers; ColPali page-image encoding 0.371 s/page on T4 fp16, batch
4; complete query ranking 4.11 ms for whole-page BM25, 7.90 ms for chunked
BM25 and 35.70 ms for ColPali. BM25 indexing includes OCR and index build;
ColPali timing excludes JPEG decoding and model loading. These CPU/GPU phases
have different boundaries; the paired session does not make them a controlled
speedup experiment. Historical notebook-version/source provenance is not
recovered by this new run.

## Supplemental paired Government, Healthcare and AI reruns (23/12/2026)

Kaggle kernel version 3 ran the full Government reports, Healthcare industry,
and Artificial intelligence task pools with fresh BM25 OCR. Each task's two
systems shared a session ID. Full result archive and per-task timing details:
[`three task pair record`](paired/three_tasks_full_575829bd49034435a78b23cdee437a9a/README.md).
The evaluator verified every task against its saved hand references and
closed-form metric check. Combining these results with the Energy paired run
preserves the report's 4-task macro quality numbers exactly after rounding.

| Task | Pages | BM25 OCR + build (s/page) | ColPali encoding (s/page) | BM25 query (ms) | Chunk query (ms) | ColPali query (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Government reports | 972 | 0.983 | 0.364 | 4.25 | 10.97 | 35.62 |
| Healthcare industry | 965 | 0.954 | 0.338 | 4.36 | 10.06 | 34.98 |
| Artificial intelligence | 968 | 0.899 | 0.365 | 4.43 | 9.20 | 35.66 |

Each pair ran on the same Kaggle session with BM25 on CPU and ColPali on a
Tesla T4 GPU. BM25 indexing includes fresh OCR and index construction; ColPali
page encoding excludes image decoding and model loading. These paired
deployment timings still have different hardware and phase boundaries and do
not establish a hardware-controlled speedup.
