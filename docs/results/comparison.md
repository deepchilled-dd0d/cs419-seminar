# BM25 vs ColPali on ViDoRe Energy (RE-06)

Version 2.0 · last updated 11/12/2026 (Asia/Ho_Chi_Minh) · owner: Thịnh · reviewer: Kỳ

Version 2.0 makes the **paper-aligned run** (`paper_energy`: 100 queries, 977 pages, protocol amendment 1.1.0) the main
result. The first run on 25 queries and 100 pages (version 1.0 of this file) is kept in section 7.

Every number comes from `docs/results/metrics_paper_energy.json` (main run) or `docs/results/metrics.json` (25-query run).
Both files are produced by `python src/evaluate_retrieval.py [--subset paper_energy]` from the saved rankings and run metadata.
The only numbers not taken from those files are the hand checks in section 2 and the published values in section 5, which are
labelled as such.

Three kinds of statements are kept apart: **(M) team measurement**, **(P) published by the paper**, **(I) interpretation**.

## 1. Setup (M)

| Item | Value |
| --- | --- |
| Data | ViDoRe `syntheticDocQA_energy_test`, revision `a2f2f358…`; subset `paper_energy` of manifest 1.1.0: **all 100 queries**, ranked over **all 977 unique pages** of the split (the paper's setting: 100 queries, 1000 pages); one gold page per query |
| Metrics | nDCG@5 (primary), Recall@5; binary gain; ties by page_id ascending; one implementation for all systems |
| Uncertainty | nDCG@5: 95% percentile bootstrap over queries (10,000 resamples, seed 419); Recall@5: 95% Wilson interval; differences: paired bootstrap on the same resamples |
| `bm25` | Tesseract 5.3.4 OCR (`--oem 1 --psm 3`, eng) → one `rank_bm25.BM25Okapi` document per page (k1 1.5, b 0.75) |
| `bm25_chunk` | Same OCR text cut into paragraph-aligned chunks of ≤ 1200 characters (2.25 chunks/page; the paper reports 2.1), one BM25 index over all 2,196 chunks; page score = max over the page's chunks (the paper's max-pooling) |
| `colpali` | `vidore/colpali-v1.3-hf@133a9eb0`, fp16, page batch 4, MaxSim; config chosen automatically (`fp16-full`, first attempt) |
| Run | Kaggle, interactive, 4 CPUs, 31.3 GiB RAM, 2 × Tesla T4 (ColPali on `cuda:0`); code commit `5bdecf0`; all three runs `official`, manifest 1.1.0 |
| Deviations | ColPali: fp16 instead of bf16 (T4 has no native bf16; allowed). BM25: OCR on 4 parallel single-threaded Tesseract processes (amendment 1.1.0) |

## 2. The metric code was checked (M)

`src/evaluate_retrieval.py` runs all of these checks on every execution and stops if one fails.

1. **Protocol worked example.** Gold ranks (1, 2, 4, 7, 5) give mean nDCG@5 0.4897 and Recall@5 0.8. Reproduced, using the general DCG/IDCG formula.
2. **Closed form on every query.** For each of the 100 queries and each system, the general code equals 1/log2(r+1) (0 if r > 5), with the gold rank r found by a plain scan of the list. Passed for 300 of 300 query-system pairs.
3. **Rankings checked by hand from the raw `rankings_*_paper_energy.json`**:

   | System | Query | What the raw file shows | Hand value (nDCG@5, Recall@5) | Code |
   | --- | --- | --- | --- | --- |
   | colpali | pe092 | gold is 5th (scores 19.66 / 19.58 / 19.39 / 19.26 / **19.01** / 18.28) | 1/log2(6) = 0.3869, 1 | 0.3869, 1 |
   | colpali | pe090 | gold is 14th (score 17.18; top score 18.67) | 0, 0 | 0, 0 |
   | bm25_chunk | pe006 | gold is 4th (18.15 / 18.12 / 17.67 / **16.74**) | 1/log2(5) = 0.4307, 1 | 0.4307, 1 |
   | bm25 | pe034 | gold is 3rd (37.69 / 32.83 / **32.30**) | 1/log2(4) = 0.5, 1 | 0.5, 1 |
   | bm25 | pe038 | gold has score 0 and is 894th; 165 pages score 0 and the first of them is 813th (zero-score tie, broken by page_id) | 0, 0 | 0, 0 |

   The 25-query run has its own four hand checks (section 7); they still pass.
4. **Ranking validity.** For all three systems, every query ranks all 977 pages, with no duplicates, no non-finite scores, and in the order "score descending, page_id ascending".
5. **Provenance.** All runs record the same dataset revision and file hash as the manifest, manifest 1.1.0, subset `paper_energy`, run class `official` and the same code commit. BM25 OCR timing was measured in the run (it did not come from the cache).
6. **Consistency.** The OCR text of the 100 pages used in the 25-query run is identical in the old cache and the new one (same Tesseract 5.3.4), and the quick sanity numbers in each run's metadata equal the values below.

## 3. Retrieval quality, `paper_energy` (M)

| | nDCG@5 [95% CI] | Recall@5 [95% Wilson] | MRR | Recall@1 | Recall@10 | Gold not in top 5 |
| --- | --- | --- | --- | --- | --- | --- |
| BM25, whole page | 0.8460 [0.7821, 0.9057] | 0.90 [0.83, 0.95] | 0.8342 | 0.78 | 0.93 | 10 |
| BM25, chunks + max | 0.8529 [0.7881, 0.9121] | 0.90 [0.83, 0.95] | 0.8438 | 0.80 | 0.93 | 10 |
| ColPali v1.3 (fp16) | **0.9465** [0.9018, 0.9828] | **0.96** [0.90, 0.98] | 0.9447 | 0.93 | 0.97 | 4 |

Paired differences in nDCG@5, on the same 100 queries:

| Comparison | Δ nDCG@5 [95% paired CI] | Better / worse / equal queries | Δ Recall@5 |
| --- | --- | --- | --- |
| ColPali − BM25 (whole page) | **+0.1005** [+0.0433, +0.1611] | 18 / 3 / 79 | +0.06 |
| ColPali − BM25 (chunks) | **+0.0936** [+0.0369, +0.1537] | 16 / 2 / 82 | +0.06 |
| BM25 chunks − BM25 whole page | +0.0069 [−0.0274, +0.0416] | 6 / 6 / 88 | 0.00 |

- **Both ColPali intervals exclude 0.** Neither did the 25-query run (section 7).
- **The two BM25 variants are indistinguishable** on this data: 6 queries are better with chunks, 6 are worse, and the interval is centred near 0.
- **Strata:** no modality strata are reported for this subset, because only the 25 sampled gold pages were tagged by hand (amendment 1.1.0).

Queries where any system's gold page is outside the top 5 (gold rank per system):

| Query | BM25 | BM25 chunks | ColPali | Query text (shortened) |
| --- | --- | --- | --- | --- |
| pe006 | 8 | 4 | 1 | which county the Pierce Lane reconstruction project is in |
| pe007 | 15 | 18 | 9 | types of highway improvements listed for District 9 in Illinois |
| pe018 | 12 | 1 | 1 | projected peak electricity demand in California for 2030 (gold page OCR'd to 14 tokens) |
| pe020 | 604 | 541 | 1 | which hour of the day had the highest electricity generation in 2019 (chart) |
| pe024 | 1 | 1 | 15 | reasons for the U.S. to be concerned about the security of its energy supply (dense text) |
| pe038 | 894 | 894 | 52 | major greenhouse gases "mentioned in the table" (= q008, rotated page; context-dependent) |
| pe049 | 5 | 13 | 1 | institute where Andrei Vladescu works |
| pe050 | 101 | 92 | 1 | country of Leszek Twardy's organization (= q012) |
| pe054 | 1 | 7 | 1 | industry that Servico caters to |
| pe065 | 13 | 16 | 1 | altitude operating limit "for these models" |
| pe069 | 8 | 8 | 1 | total greenhouse gas reduction projected for 2050 |
| pe081 | 7 | 6 | 1 | topics related to national energy policy options |
| pe090 | 801 | 794 | 14 | "companies and their locations listed on the page" |

## 4. Efficiency, `paper_energy` (M)

| | BM25 (CPU) | ColPali v1.3 fp16 (T4) |
| --- | --- | --- |
| Indexing time per page | OCR: **0.84 s** wall time per page with 4 parallel workers (825 s for 977 pages); 3.35 s single-thread latency per page; plus tokenize + build for the whole corpus: 0.21 s | **0.308 s** (3 repetitions of 977 pages, batch 4; 301.2 ± 0.9 s per repetition) |
| Query latency (batch 1, 500 measurements) | 4.2 ms (whole page), 8.4 ms (chunks) | 33.9 ms = 28.6 ms encode + 5.3 ms MaxSim and ranking over 977 pages |
| Index size | 1.93 MB (whole page) / 2.22 MB (chunks) as a BM25 pickle, about 2 KiB per page; OCR text 1.83 MB | 257.6 MB = 257.5 KiB per page (1030 × 128 × fp16) |
| Peak GPU memory | none | 6.76 GiB while indexing, 6.36 GiB while querying (max allocated) |
| Peak CPU RAM | not measured | not measured |

How to read these numbers:

- **Two notebooks run one after the other**, not one process: ColPali started at 19:13 UTC and BM25 at 19:30 UTC, on the same Kaggle machine type (4 CPUs, 31.3 GiB, 2 × T4). Both runs are marked git-dirty: they write their own output files into the clone.
- **Different hardware does the work.** BM25 time is CPU OCR and ColPali time is GPU encoding, so this compares two complete pipelines on one machine, not two algorithms on equal hardware.
- **OCR time depends on how it is run.** With 4 parallel workers it is 0.84 s/page (throughput). A single Tesseract call took 3.35 s under that load. In the 25-query run, sequential multi-threaded OCR took 2.46 s/page.
- **The ColPali "MaxSim" time includes building and sorting the Python ranking of 977 pages.** It does not isolate the late-interaction operation itself.
- **The BM25 index size is a pickle of the `BM25Okapi` object**, which includes the tokenized corpus. This is a different quantity from the paper's sparse-embedding size.
- **The ColPali scores are stable.** The MaxSim implementation matches `processor.score_retrieval` (max relative difference 3.4e-4 on 2 queries), the 3 indexing repetitions produced identical embeddings (drift 0), and the 5 query passes produced identical rankings.

## 5. Published findings (P) and how they compare

From the ColPali paper (arXiv:2407.01449v6):

| Quantity | Paper | This study (M) | Comparable? |
| --- | --- | --- | --- |
| Energy, nDCG@5, text baseline | **85.9**: Unstructured + OCR, BM25 (Table 2) | **85.3** (BM25 chunks), 84.6 (whole page) | Same data, query set and metric. Different text pipeline: the paper uses Unstructured with layout detection, ours is Tesseract plus paragraph chunks |
| Energy, nDCG@5, ColPali | **91.0** (Table 2) | **94.65** | Same data, queries and metric. Different checkpoint: the paper's model vs. the later `colpali-v1.3`. Different dtype and hardware: bf16 on L4 vs fp16 on T4 |
| Page encoding | 0.39 s/page, L4, bf16, batch 4 (Table 5, §5.2) | 0.308 s/page, T4, fp16, batch 4 | Order of magnitude only (different GPU and dtype) |
| Query encoding | ~30 ms (§5.2, batch 1, L4) | 28.6 ms (T4) | Order of magnitude only |
| Late interaction | ~1 ms per 1000 pages (§5.2) | 5.3 ms including Python ranking | No: our number includes sorting |
| Index size | 257.5 KB/page (Table 4) | 257.5 KiB/page | Yes: 1030 × 128 × 2 bytes |

Our pool has 977 pages because the 1000 rows of the split contain 977 distinct pages. Our pool and the paper's corpus come from the same split. We do not know how the paper treated the duplicated rows.

## 6. Interpretation (I)

1. **On this ViDoRe task, ColPali retrieves better than an OCR + BM25 pipeline, and the gap is now statistically supported.** It wins on 16–18 of 100 queries, loses on 2–3, and the 95% interval of the gap excludes 0 against both BM25 variants. This matches the paper's direction and finding R1 for this one task. It is one domain, so we make no claim about other ViDoRe tasks.
2. **Our BM25 lands close to the paper's text baseline (85.3 vs 85.9)** even though the pipelines differ, so the comparison is not distorted by a weak baseline. Our ColPali scores higher than the paper's 91.0. The most likely reason is the later checkpoint, but we did not test this, so it stays a hypothesis.
3. **Chunking with max-pooling made no measurable difference here (+0.007, CI around 0).** The paper reports that max-pooling over chunks was more effective than whole pages (footnote 5). We do not see that on this task with this chunking. The chunks only roughly approximate the paper's Unstructured chunks, so this does not contradict the paper; it is simply not reproduced.
4. **Where BM25 fails, the cause is mostly that the answer is not in the OCR text as words.** These are readings of single pages, not measured rates:
   - **The information is visual.** In pe020 the answer ("Hour 20") is the highest bar of a chart; the OCR text has the axis labels but nothing that says which hour is highest (BM25 rank 604, ColPali rank 1).
   - **The OCR is broken.** pe038 (q008) is a rotated table that Tesseract turns into garbled text, so BM25 gives it a score of exactly 0. pe018's gold page produced only 14 tokens.
   - **The layout splits related text.** In pe050 (q012), a list of names and addresses in columns: OCR keeps "Twardy, L." but separates it from the address and the country, so the query shares only one word with the page.
   - **The query is not self-contained.** pe090 ("companies and their locations listed on the page") shares only the word "the" with its page. pe038 and pe065 ("these models") also depend on context. ColPali still ranks pe090 14th and pe038 52nd, so it is not solving these either; it is only less affected.
5. **ColPali's misses are different.** pe024 asks about a page of dense running text, where the query shares 18 words with the page. BM25 ranks it 1st and ColPali 15th. The paper notes that text-dense documents (its Shift set) are the hardest case for compressing ColPali's page vectors. That fits our case, but one page cannot show it. pe007 and pe092 are pages from long tables of near-identical road projects or addresses; all systems struggle there, and ColPali's gold for pe092 is exactly 5th, separated from the 6th by only 0.73 score points.
6. **Cost trade-off in this run:**
   - **Indexing:** ColPali is about 2.7× faster per page than parallel OCR on the same machine (0.31 s vs 0.84 s).
   - **Queries:** ColPali is about 4–8× slower (34 ms vs 4–8 ms).
   - **Hardware and storage:** ColPali needs a GPU with about 7 GiB free, and its index is about 115–135× larger (257.5 KiB vs 1.9–2.2 KiB per page).
   This matches the qualitative picture in the paper, with the timing caveats of section 4.

## 7. The first run: 25 queries, 100 pages (`full`, manifest 1.0.0)

Kept because it was the frozen RE-04 protocol. Source: `docs/results/metrics.json`. It ran on Kaggle on 10/12/2026 (T4, Tesseract 5.3.4, whole-page BM25 only).

| | nDCG@5 [95% CI] | Recall@5 [95% Wilson] | MRR |
| --- | --- | --- | --- |
| BM25 (whole page) | 0.9200 [0.8000, 1.0000] | 0.92 [0.75, 0.98] | 0.9216 |
| ColPali v1.3 (fp16) | 0.9772 [0.9317, 1.0000] | 1.00 [0.87, 1.00] | 0.9700 |
| Δ ColPali − BM25 | +0.0572 [0.0000, +0.1545] | | |

- **What changed with the larger pool:** with 100 pages per query, both systems were near the ceiling (chance floor 0.0295), the difference rested on two queries (q008, q012), and its interval touched 0. Moving to 977 pages and 100 queries lowered both scores (ColPali Recall@5 from 1.00 to 0.96) and made the difference measurable. It is why the paper-aligned setting was added.
- **Hand checks for this run:** ColPali q008 has its gold 4th (0.4307). BM25 q008 has its gold 91st with score 0. BM25 q012 has its gold 34th. BM25 q001 has its gold 1st. All four agree with the code.
- **Modality strata (descriptive, 10/10/5 queries):**
  - text pages: both systems 1.000;
  - table, chart and figure pages: BM25 0.900, ColPali 0.943;
  - layout-heavy pages: BM25 0.800, ColPali 1.000.

## 8. Limitations

- **One task and one language** (English energy documents). The paper reports ten tasks.
- **Synthetic queries.** The queries were generated by a vision-language model from the gold page and then filtered by people (paper A.2), and some depend on context (pe038, pe065, pe090).
- **One gold page per query.** Other pages that could answer a query count as wrong; tables of similar items (pe007, pe092) are the likely cases.
- **Our text baseline is not the paper's.** We use Tesseract with paragraph chunks instead of Unstructured, which does layout detection and table handling.
- **Our ColPali checkpoint is v1.3, not the paper's model.** We did not run v1.2: its model card says it expects a different query buffer than the `transformers` processor adds.
- **Timing is from two notebooks on one machine type, not one process.** There is one OCR pass, in parallel, and no CPU RAM measurement.
- **No strata for `paper_energy`.** Modality tags exist only for the 25 sampled gold pages.
- **No parameter of any system was tuned on these queries.** The chunk size was fixed from OCR text length alone.

## 9. Reproduce

```
python src/evaluate_retrieval.py --subset paper_energy   # -> docs/results/metrics_paper_energy.json
python src/evaluate_retrieval.py                          # 25-query run -> docs/results/metrics.json
python -m unittest discover -s src/tests
```
