# BM25 vs ColPali: comparison on the frozen RE-04 subset (RE-06)

Version 1.0 · last updated 10/12/2026 (Asia/Ho_Chi_Minh) · owner: Thịnh · reviewer: Kỳ

Source of every number below: `docs/results/metrics.json`, produced by `python src/evaluate_retrieval.py` from the
saved rankings and run metadata of RE-05. Nothing here was typed in from memory except the hand checks in section 2
and the published numbers in section 5, which are labelled as such.

Three kinds of statements are kept apart: **(M) team measurement**, **(P) published by the paper**, **(I) interpretation**.

## 1. Setup (M)

| Item | Value |
| --- | --- |
| Data | ViDoRe `syntheticDocQA_energy_test`, revision `a2f2f358…`, subset `full`: 25 queries, 100 candidate pages, one gold page per query |
| Metrics | nDCG@5 (primary), Recall@5; binary gain; ties by page_id ascending; one implementation for both systems |
| Uncertainty | nDCG@5: 95% percentile bootstrap over queries (10,000 resamples, seed 419); Recall@5: 95% Wilson; difference: paired bootstrap, same resamples |
| BM25 (System A) | Tesseract 5.3.4 (`--oem 1 --psm 3`, eng) → whole-page `rank_bm25.BM25Okapi` (k1 1.5, b 0.75); run class `official`, 0 deviations |
| ColPali (System B) | `vidore/colpali-v1.3-hf@133a9eb0`, fp16, page batch 4, MaxSim; run class `official`; only deviation: fp16 instead of bf16 (T4 has no native bf16, allowed by protocol) |
| Hardware | Kaggle interactive session, 4 CPUs, 31.3 GiB RAM; ColPali on a Tesla T4 (2 T4 visible, `cuda:1` used) |

## 2. Metric implementation was checked by hand (M)

`src/evaluate_retrieval.py` runs these checks on every execution and stops if one fails.

1. **Protocol worked example.** Gold ranks (1, 2, 4, 7, 5) give nDCG@5 (1, 0.6309, 0.4307, 0, 0.3869), mean 0.4897; Recall@5 = 4/5 = 0.8. Reproduced.
   The code uses the general DCG/IDCG formula, so this also confirms the protocol's one-gold-page shortcut.
2. **Real rankings computed by hand from the raw `rankings_*.json`** (gold page located by reading the list, nDCG@5 = 1/log2(rank+1) if rank ≤ 5):

   | System | Query | What the raw file shows | Hand value | Code |
   | --- | --- | --- | --- | --- |
   | ColPali | q008 | gold `…ac513b7_p0187` is 4th, scores 12.88 / 12.47 / 12.15 / **11.75** | 1/log2(5) = 0.4307, Recall@5 = 1 | 0.4307, 1 |
   | BM25 | q008 | gold has score 0.0 and is 91st (zero-score tie broken by page_id) | 0, Recall@5 = 0 | 0, 0 |
   | BM25 | q012 | gold is 34th (score 4.62; top-1 scores 10.19) | 0, Recall@5 = 0 | 0, 0 |
   | BM25 | q001 | gold is 1st (score 41.15 vs 18.01 for the runner-up) | 1, Recall@5 = 1 | 1, 1 |
3. **Ranking validity.** For both systems, all 25 queries rank all 100 pool pages, without duplicates or non-finite scores, in the order "score descending, page_id ascending".
4. **Cross-check with RE-05.** RE-05's separate sanity numbers (BM25 0.92 / 0.92, ColPali 0.9772 / 1.0) are the same as the numbers below.

## 3. Retrieval quality (M)

| | nDCG@5 [95% CI] | Recall@5 [95% Wilson] | MRR | Recall@1 | Recall@10 | Gold not in top 5 |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 (OCR) | 0.9200 [0.8000, 1.0000] | 0.92 [0.75, 0.98] | 0.9216 | 0.92 | 0.92 | q008, q012 |
| ColPali v1.3 (fp16) | 0.9772 [0.9317, 1.0000] | 1.00 [0.87, 1.00] | 0.9700 | 0.96 | 1.00 | none |
| Δ (ColPali − BM25) | **+0.0572** [0.0000, +0.1545] | +0.08 | | | | |

- The two systems rank the gold page identically on 23 of 25 queries (23 queries with Δ = 0). ColPali is better on q008 (gold rank 4 vs 91) and q012 (rank 1 vs 34). BM25 is never better.
- Chance floor for nDCG@5 with 100 pages is 0.0295 and for Recall@5 is 0.05 (protocol); both systems are far above it.

By modality of the gold page (descriptive only, 10/10/5 queries, no significance claim):

| Stratum | n | BM25 nDCG@5 | ColPali nDCG@5 |
| --- | --- | --- | --- |
| text | 10 | 1.000 | 1.000 |
| table / chart / figure | 10 | 0.900 | 0.943 |
| layout-heavy | 5 | 0.800 | 1.000 |

## 4. Efficiency (M), one Kaggle session type, but not one process

| | BM25 (CPU) | ColPali v1.3 fp16 (T4) |
| --- | --- | --- |
| Indexing time per page | 2.46 s (OCR, 1 sequential pass, std 1.03 s) + 0.027 s for the whole corpus (tokenize + build) | 0.355 s (mean of 3 repetitions of 100 pages, batch 4; run-to-run std 0.62 s per 100 pages) |
| Query latency (batch 1, 125 measurements) | 0.56 ms (p95 0.75 ms) | 30.0 ms (p95 31.2 ms): 29.2 ms encode + 0.8 ms MaxSim over 100 pages |
| Index size | 247,472 B pickle = 2.4 KiB/page (OCR text alone: 187,340 B) | 26,368,000 B = 257.5 KiB/page (1030 × 128 × fp16) |
| Peak GPU memory | none (CPU only) | 6.34 GiB indexing, 5.57 GiB query (max allocated) |
| Peak CPU RAM | not measured | not measured |

Reading these numbers requires care:

- **Same session type, not the same session.** BM25 ran at 13:52 UTC and ColPali at 13:46 UTC, in two separate notebooks on identical CPU/RAM (4 CPUs, 31.3 GiB). Both runs used the same commit `2085754` and both recorded `git.dirty = true` (cause not investigated; the runs write their own output files into the clone). The protocol asks for timings from one session on one machine; this is "two sessions of the same machine type".
- **Different hardware does the work.** BM25 timing is CPU-only OCR; ColPali timing is GPU. This is a comparison of two complete pipelines, not of two algorithms on equal hardware.
- **BM25 indexing is dominated by OCR, a third-party engine** run once (the protocol allows 1 OCR pass). On the same 100 pages the laptop (20 CPUs, Tesseract 5.5.3) measured 1.27 s/page, so OCR time depends strongly on the machine.
- **The BM25 "index size" is a pickle of the `BM25Okapi` object** (which includes the tokenized corpus). It is not the same quantity as the paper's sparse-embedding size (see 5), so the two are not directly comparable.
- The MaxSim implementation matches `processor.score_retrieval` (max relative difference 2.3e-4 on 2 queries), and the 5 query passes produced the same ranking every time.

## 5. Published findings (P), for context only

From the ColPali paper (arXiv:2407.01449v6):

- **Table 2, Energy column of ViDoRe (nDCG@5):** BM25 on Unstructured + OCR text: 85.9; ColPali: 91.0.
- **Table 4, embedding size:** ColPali (float16) 257.5 KB per page; BM25 sparse embedding 1.56 ± 0.51 KB.
- **Table 5, indexing latency:** ColPali page encoding 0.39 s per page (batch 4), measured over 1000 pages from all ViDoRe test splits.

These are **not** comparable with section 3 in absolute value. The paper scores the whole Energy test split (a much larger retrieval pool) with the original ColPali checkpoint, while this study ranks 100 pages with the later v1.3 checkpoint. A 100-page pool is much easier, which is why both of our scores are higher.
The *sign* of the difference agrees (ColPali above BM25). The sizes of the gaps (+5.1 points in the paper, +5.7 here) are not evidence of agreement: ours rests on 2 of 25 queries.
Our 257.5 KiB/page equals the paper's 257.5 KB figure, which is exactly 1030 × 128 × 2 B; the paper's "KB" is most likely this value in KiB (not verified in the paper's text).

## 6. Interpretation (I)

1. **ColPali is at least as good as BM25 here and better on the 2 hardest queries, but this subset cannot establish a general advantage.** The paired interval for Δ nDCG@5 touches 0 (lower bound 0.0000): with 25 queries, the result depends on two queries.
2. **BM25's q008 failure has a visible cause.** The gold page (a table, `…ac513b7_p0187`) seems to have been OCR'd as rotated: Tesseract returned 181 tokens of garbled text (e.g. "PITY YoIng :J90ySyIO M …") with none of the query terms ("major", "greenhouse", "gases", "table", "mentioned"), so its BM25 score is exactly 0 and it falls into the zero-score tie. The same garbling was produced by the laptop's Tesseract 5.5.3. Because this garbage has more than 20 tokens, the extraction-failure rule (< 20 tokens) did not flag it. This agrees with the paper's argument that a text pipeline's quality is limited by OCR, but it is one page, not a measured rate.
3. **BM25's q012 failure is a different kind**: its gold page has non-zero BM25 score (4.62) but 33 pages score higher, so this looks like lexical mismatch (the query asks for a country), not OCR failure. We did not inspect that page's OCR text, so this is a hypothesis.
4. **ColPali's only imperfect query (q008, rank 4) is the same query that defeated OCR**, and its gold page is only 0.17 score points above the 5th-ranked page (11.75 vs 11.58), so even this rank is not a wide margin.
5. **Cost trade-off in this run:** ColPali indexes ~7× faster per page than the OCR pipeline on this machine (0.36 s vs 2.46 s), answers a query ~50× slower (30 ms vs 0.6 ms), needs a GPU (6.3 GiB peak) and an index ~100× larger (257.5 vs 2.4 KiB/page). This matches the qualitative picture in the paper (indexing speed vs. storage), but our timings are single-session measurements with the caveats of section 4.
6. **Sensitivity to the OCR engine version.** On the laptop (Tesseract 5.5.3) the BM25 gold ranks for the two missed queries were 80 and 34; with Tesseract 5.3.4 on Kaggle they are 91 and 34. The headline metrics are identical (both queries miss either way), but rankings below the top 5 depend on the OCR version, so the OCR version must be quoted with every BM25 number.

## 7. Limitations

- 25 queries and 1 gold page each; one query moves Recall@5 by 0.04 and nDCG@5 by up to 0.04. All intervals are wide.
- Both quality scores are close to the ceiling; this subset cannot separate systems that are both good (the protocol's threats section applies).
- Modality tags are a single reviewer's judgement (protocol); strata are descriptive.
- Timing: one session per system, ColPali on `cuda:1` of a 2×T4 machine (the runner picks the GPU with the most free memory; `cuda:0` showed 8.1 GiB free at start); see section 4.
- No parameters of either system were tuned on these queries.

## 8. Reproduce

```
python src/evaluate_retrieval.py                 # self-check, hand check, evaluation -> docs/results/metrics.json
python src/evaluate_retrieval.py --check-only    # only the checks
python -m unittest discover -s src/tests
```
