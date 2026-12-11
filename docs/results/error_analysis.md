# RE-07 · Retrieval failure analysis

The team evaluated whole-page Tesseract OCR + BM25 and ColPali v1.3 fp16 on the frozen ViDoRe Energy subset. Both systems ranked the same 100 pages for each of the 25 English queries. Each query has one labelled relevant page. The analysis uses the saved full rankings, the OCR cache from the Kaggle BM25 run, and the original page images verified against the manifest's SHA-256 hashes. Rebuilding BM25 from the OCR cache reproduced the page order and scores of all 25 saved rankings. [Manifest](evaluation_manifest.json) · [BM25 rankings](rankings_bm25.json) · [ColPali rankings](rankings_colpali.json) · [OCR cache](ocr_text_tesseract.json)

## Results on the frozen subset

| Outcome in top 5 | Queries |
| --- | ---: |
| Both retrieved the labelled page | 23 |
| ColPali only | 2 (`q008`, `q012`) |
| BM25 only | 0 |
| Neither | 0 |

BM25 scored **0.9200 nDCG@5 and 0.92 Recall@5**. ColPali scored **0.9772 and 1.00**. ColPali placed 24 labelled pages first and the remaining page fourth, so it retrieved all 25 within the top five. Its Recall@5 Wilson 95% interval is **[0.867, 1.000]**. The difference in nDCG@5 is **+0.0572**, with a paired bootstrap 95% interval of **[0.0000, 0.1545]**. This difference comes entirely from two queries. Both systems placed the labelled page first for all 10 text-tagged queries. One of 10 table/chart/figure queries and one of five layout-heavy queries account for the gains in those groups. Those group counts are descriptive. [Metrics](metrics.json)

## q008 · Sideways table, garbled OCR, and a label caveat

*What are the major greenhouse gases mentioned in the table?*

| Page | BM25 | ColPali |
| --- | --- | --- |
| Labelled page `5a89ed07-8780-4ad6-8f4b-a43daac513b7_p0187` | Rank **91**, score 0.000 | Rank **4**, score 11.751 |
| BM25's highest-ranked page `d2aed42e-f707-4790-8fc1-a82a34564599_p0040` | Rank 1, score 13.205 | |
| ColPali's highest-ranked page `46fd1d06-4ecc-4415-843b-d022fadeb4de_p0020` | | Rank 1, score 12.881 |

![Original ViDoRe page for q008. The emissions worksheet is sideways while the page number is upright.](../assets/re07_q008_gold.jpg)

*ViDoRe Energy, manifest page `5a89ed07-8780-4ad6-8f4b-a43daac513b7_p0187`, in the original orientation seen by both systems.* [Dataset](https://huggingface.co/datasets/vidore/syntheticDocQA_energy_test)

- **OCR evidence.** The source page contains a sideways worksheet with the header abbreviations CO₂, CH₄ and N₂O. The saved OCR contains 181 tokens, mostly garbled, and shares zero tokens with the actual query under BM25's tokenizer. This explains the gold page's score of 0. It ties with 16 other zero-score pages and the fixed page-ID tie-break places it at 91. The rule that flags pages with fewer than 20 OCR tokens missed this case. BM25's top page is a textbook exercise sheet and its OCR overlaps on incidental terms such as `table` and `what`.
- **ColPali's rank-four result.** The three higher-ranked pages discuss greenhouse-gas emissions from honey production, contain elemental-composition tables for biomass, and show a mobility-emissions chart and table, respectively. They illustrate plausible competing matches for an underspecified question. The saved scores show their ordering. Establishing which image regions drove it would require an attribution analysis.
- **Relevance and answer coverage.** The query's phrase “the table” leaves the document unspecified, and the manifest flags the query as context-dependent. The table visibly contains three of the seven gases listed in the stored answer. The remaining four are not evident on that page. The analysis keeps the frozen page label and records the answer-coverage gap. Rank four counts as a retrieval hit under that label, with nDCG@5 of 0.4307.

## q012 · Weak term overlap on a directory page

*Which country is Leszek Twardy's organization located in?*

| Page | BM25 | ColPali |
| --- | --- | --- |
| Labelled page `64043de5-2d0a-4526-92bd-8ee909e65f14_p0097` | Rank **34**, score 4.623 | Rank **1**, score 16.130 |
| BM25's highest-ranked page `8ea11af2-554e-4acf-b797-e3485ed0e7e8_p0016` | Rank 1, score 10.195 | |
| ColPali's highest-ranked competing page `1c826861-f3d0-4f96-b886-f77523e981e3_p0022` | | Rank 2, score 12.864 |

The original directory places **“Twardy, L.”** in the left column and **“Polish Power Grid Company”** with a Warsaw, Poland address in the matching entry on the right. The OCR recovered the surname and the country, but read the names separately from the address blocks. The only exact query token on the page was `twardy`. BM25's top result, a page about plastic pollution, matched unrelated words including `organization` and `which`. ColPali's next result was a different contacts directory. These observations support weak lexical overlap for BM25. The layout gives a reader evidence for the country association. Which features ColPali used to rank the page first remains untested. [Source page ID and answer](evaluation_manifest.json) · [Indexed OCR text](ocr_text_tesseract.json)

## q001 · Both systems succeed when OCR preserves the chart evidence

For the question about average OPEC spare production capacity in 2014–2023, both systems rank `1da66e0e-0228-4095-b05a-ab0acc86ca16_p0005` first. The chart footnote gives **2.8 million barrels per day**, and the indexed OCR preserves both the date range and that value. BM25's next page was a textbook exercise sheet. ColPali's next page, `1da66e0e-0228-4095-b05a-ab0acc86ca16_p0021`, contains related oil and gas charts from the same source document but gives a different time window and measure. This case shows that a question about a chart can also be a strong lexical match when OCR captures the relevant annotation. [BM25 rankings](rankings_bm25.json) · [ColPali rankings](rankings_colpali.json)

![Original ViDoRe page for q001. The chart and its footnote identify the 2014–2023 average.](../assets/re07_q001_gold.jpg)

*U.S. Energy Information Administration, Short-Term Energy Outlook, May 2024. Original ViDoRe Energy JPEG.* [Dataset](https://huggingface.co/datasets/vidore/syntheticDocQA_energy_test)

## Scope and resource trade-offs

- **Sample and labels.** The team used a 100-page Energy pool and one gold page per query. The paper's Energy evaluation uses about 1,000 candidates and the paper's OCR baseline uses Unstructured and chunk-level scoring. The team uses Tesseract with whole-page BM25 and the later ColPali v1.3 checkpoint. Absolute scores depend on these conditions. Both the small sample and the two decisive queries limit what can be concluded beyond this pool. [Evaluation protocol](../summary/evaluation_protocol.tex) · [Paper, §3.1 and Table 2](../assets/ColPali.pdf)
- **Timing.** The BM25 CPU session recorded 2.46 s/page for OCR, plus about 0.027 s to tokenize and build the whole index, and 0.56 ms mean query latency. The separate T4 session recorded 0.355 s/page for ColPali indexing and 30.0 ms mean query latency, with 6.34 GiB peak allocated during indexing. A paired run in one Kaggle session is needed for the timing comparison specified by the protocol. [Run comparison](comparison.md)
- **Storage.** The saved ColPali index is 26,369,654 B on disk. The serialized BM25 index and UTF-8 OCR text total 434,812 B. This is about **61×** under the team's storage definition. [BM25 metadata](run_metadata_bm25.json) · [ColPali metadata](run_metadata_colpali.json)

## Follow-up tests proposed for the team

1. **Orientation-aware OCR.** Run OCR after detecting and correcting rotated regions on the same frozen pool. Check whether q008's gas abbreviations are recovered, whether the gold rank improves, and how much indexing costs. Test an acronym expansion such as `GHG` separately, since rotation alone cannot add query wording absent from the printed page.
2. **Layout-aware lexical baseline.** Preserve name/address blocks and evaluate a surname-aware query variant for directory-style questions. Use q012 to diagnose the change, then evaluate on fresh queries to avoid choosing rules based on the test cases.
3. **Larger pool and adjudication.** Keep the original query and relevance labels for the primary result. In a separate run, add same-topic distractors and independently judge plausible alternatives and page-level answer coverage. Report ranks and paired intervals under each protocol.
4. **ColPali storage.** Test token pooling with a factor of three on the fixed pool. Compare Recall@5, nDCG@5, index bytes and query latency, with a separate check on dense text. The paper reported 66.7% fewer vectors and 97.8% of original retrieval performance on average. Those values come from the authors' experiment. [Paper, §5.2 and Figure 3](../assets/ColPali.pdf)
