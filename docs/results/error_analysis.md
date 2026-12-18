# RE-07 · Retrieval failure analysis on four ViDoRe tasks

## Evaluation and evidence

This analysis covers the 400 queries in the pinned Energy, Government reports, Healthcare industry, and Artificial intelligence test splits. Each task uses 100 queries and its full pool of distinct pages. Tesseract OCR with whole-page BM25, BM25 with paragraph chunks and max scoring per page, and ColPali v1.3 (fp16) rank the same candidates within each task. Query IDs such as `pe038` refer to these full-pool runs. Each query has one labelled page.

For each of the 1,200 query–system pairs, we located the labelled page in the saved ranking and checked the rank against the per-query metrics. A top-five hit means that page ranks 1–5. For the selected cases, we compared the archived OCR using the baseline's lowercased alphanumeric tokenizer and inspected labelled pages and selected higher-ranked pages. Images came from the pinned Parquet files and matched their per-page SHA-256 hashes in the manifests. The cases illustrate observed patterns. They were selected after examining the rankings, so their mix cannot estimate how common each mechanism is. [Evaluation protocol](../summary/evaluation_protocol.tex) · [Energy manifest](evaluation_manifest.json) · [Other task manifests](manifests/) · [Rankings, metadata and OCR inputs](comparison.md#1-setup-m)

## Top-five outcomes

The table compares ColPali with whole-page BM25. All counts use the supplied labels.

| Task | Candidate pages | Both hit | ColPali only | BM25 only | Neither hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Energy](metrics_paper_energy.json) | 977 | 89 | 7 | 1 | 3 |
| [Government reports](metrics_paper_government_reports.json) | 972 | 92 | 8 | 0 | 0 |
| [Healthcare industry](metrics_paper_healthcare_industry.json) | 965 | 95 | 5 | 0 | 0 |
| [Artificial intelligence](metrics_paper_artificial_intelligence.json) | 968 | 97 | 0 | 3 | 0 |
| **Total** | | **373** | **20** | **4** | **3** |

Against BM25 with chunks, ColPali yields **371** shared hits, **22** ColPali-only hits, **3** chunked BM25-only hits, and **4** shared misses. Recall@5 is **98.25%** for ColPali, **94.25%** for whole-page BM25, and **93.50%** for chunked BM25. Macro nDCG@5 × 100 is **96.31**, **88.54**, and **87.70**, respectively. The paired ColPali advantage over whole-page BM25 is **7.77 points** (95% CI **[5.21, 10.38]**, from a paired bootstrap that resamples queries within tasks). In Artificial Intelligence it is **0.53 points** (95% CI **[−3.54, 4.18]**). On this task, whole-page BM25 finds the labelled page in the top five for all 100 queries and ColPali does so for 97. Across the four tasks, ColPali has higher nDCG@5 than whole-page BM25 on 65 queries. This includes queries where both systems find the labelled page in the top five and ColPali ranks it higher. [Aggregate metrics](metrics_all_tasks.json)

## Where BM25 misses

### gov010 · A visible heading absent from OCR

**Gold ranks:** whole-page BM25 **960**, chunked BM25 **960**, ColPali **1**. The question asks which countries face public financial management challenges. The labelled page `26a0b975-3e05-44a8-a0d9-6741f6bfda08_p0022` explicitly identifies low-income countries in its large heading. Tesseract returned only a slash and whitespace. With zero alphanumeric tokens, both BM25 variants scored the page zero. ColPali's runner-up (`p0024` of the same report) repeats the heading and also contains the answer. The benchmark credits only the designated page. The image supports an OCR extraction failure on visible text. Determining which regions ColPali used would require an attribution test. [BM25 ranking](rankings_bm25_paper_government_reports.json) · [ColPali ranking](rankings_colpali_paper_government_reports.json) · [OCR cache](ocr_text_tesseract_government_reports.json)

![Government reports page for gov010 with the answer in its heading](../assets/re07_gov010_gold.jpg)

### hc099 and hc100 · Two questions about one sideways flowchart

**Gold ranks:** whole-page BM25 **411 / 353**, chunked BM25 **313 / 246**, ColPali **1 / 2**, in query order. The shared page `f9a9090d-d662-486d-8398-62eaa20ffd3f_p0010` shows a sideways emergency-department discharge flowchart with separate boxes for intermediate and final outcomes. Its OCR produced 115 tokens, including the terms `emergency`, `department`, `discharge`, and `process`, while the words in the outcome boxes are largely garbled. Both BM25 rankings led with `p0038` from the same report, which contains a prose summary of the discharge process and related interventions. For `hc100`, ColPali also ranked that prose page first, just 0.039 points ahead of the labelled flowchart on its own score scale. These are two retrieval outcomes on one source page. [BM25 ranking](rankings_bm25_paper_healthcare_industry.json) · [ColPali ranking](rankings_colpali_paper_healthcare_industry.json) · [OCR cache](ocr_text_tesseract_healthcare_industry.json)

![Healthcare industry page for hc099 and hc100 with the sideways discharge flowchart](../assets/re07_hc099_gold.jpg)

### pe050 · The surname is the only exact query token

**Gold ranks:** whole-page BM25 **101**, chunked BM25 **92**, ColPali **1**. The directory page `64043de5-2d0a-4526-92bd-8ee909e65f14_p0097` aligns “Twardy, L.” with the Polish Power Grid Company and a Warsaw, Poland address. Tesseract extracted the surname and country in separate blocks. Only `twardy` from the query matched exactly. Whole-page BM25 ranked a New Hampshire biomass report first (`ec15b1e9-786c-4d19-ab27-b2046293b72f_p0002`), whose OCR matches generic query tokens such as `country` and `located`. The single-token overlap explains the weak lexical match to the labelled page. The visual alignment shows how a reader can link the surname to the address. [Energy OCR cache](ocr_text_tesseract.json) · [BM25 ranking](rankings_bm25_paper_energy.json) · [ColPali ranking](rankings_colpali_paper_energy.json)

## Where ColPali misses

### ai058 · Related textbook pages outrank the passage

**Gold ranks:** whole-page BM25 **1**, chunked BM25 **1**, ColPali **8**. In `83acc7e2-fa92-4918-89be-0aa342693b91_p0489`, the paragraph near the bottom begins a list of three approaches to representing mental objects. The archived OCR preserves `mental`, `objects`, and `approaches`. The sentence describing the third approach runs past the bottom edge of the labelled page. All seven higher-ranked ColPali pages come from the same textbook. Rank 1 (`p1060`) discusses philosophy of mind in the historical notes. Rank 2 (`p0470`) has the section heading “Mental Events and Mental Objects” and develops modal logic and possible worlds, one of the listed approaches. The result shows competition among pages with related material. The images and scores alone leave the reasons for ColPali's ordering open. [AI manifest](manifests/artificial_intelligence_manifest.json) · [BM25 ranking](rankings_bm25_paper_artificial_intelligence.json) · [ColPali ranking](rankings_colpali_paper_artificial_intelligence.json) · [OCR cache](ocr_text_tesseract_artificial_intelligence.json)

## Where both systems miss

These are all three shared top-five misses for whole-page BM25 and ColPali. The scores use the manifest labels, including when a competing page contains relevant material. [Energy manifest](evaluation_manifest.json) · [Full Energy metrics](metrics_paper_energy.json) · [BM25 ranking](rankings_bm25_paper_energy.json) · [ColPali ranking](rankings_colpali_paper_energy.json)

| Query | Whole-page BM25 / chunked BM25 / ColPali | Page evidence |
| --- | --- | --- |
| `pe007` · Types of highway improvements in Illinois District 9 | 15 / 18 / 9 | The labelled page `04a016c8-2e61-4e1f-ae28-07b1b6e02cbc_p0934` lists the stored improvements. ColPali ranks `p0949` first, a page with the same District 9 heading and table layout that lists some of the same categories, including miscellaneous improvements and land acquisition. |
| `pe038` · Greenhouse gases in a table | 894 / 894 / 52 | The sideways worksheet `5a89ed07-8780-4ad6-8f4b-a43daac513b7_p0187` contains CO₂, CH₄ and N₂O, three of the seven gases in the stored answer. Its OCR has 181 tokens and zero query-token overlap. Whole-page BM25 gives the page score 0 in a 165-page tie. ColPali ranks an alternative greenhouse-gas statistics table first (`ac6c6d88-1148-440f-a28a-29dab2703d76_p0235`). The phrase “the table” gives the retriever no document identifier. |
| `pe090` · Companies and locations listed on the page | 801 / 794 / 14 | The labelled lobbying register page `d674bc51-708b-4305-a4f4-4ead6f6ed842_p0214` lists the expected company and address pairs. ColPali ranks `p0512` from the same source file first, which also lists company and address pairs for a different registrant. The broad question fits either kind of page. Only `the` matches exactly in the labelled page's OCR. |

![Energy page for pe038 with the sideways emissions worksheet](../assets/re07_q008_gold.jpg)

## A chart where all systems succeed

For `pe013`, all three systems place `1da66e0e-0228-4095-b05a-ab0acc86ca16_p0005` first. Its OPEC chart has a footnote giving the 2014–2023 average of 2.8 million barrels per day, and Tesseract preserves both the date range and the value. The same chart annotation gives BM25 a lexical match and gives a human reader the requested value. [Original page](../assets/re07_q001_gold.jpg) · [Energy OCR cache](ocr_text_tesseract.json)

The pilot and full run include the same source query and labelled page for `q008`/`pe038`. ColPali scored the page about 11.75 in each run at saved precision. Its rank fell from 4 of 100 to 52 of 977 as more pages outranked it. This example shows why the pilot's top-five result depends on the candidate pool. The aggregate findings above use the four full pools. [Pilot ColPali ranking](rankings_colpali.json) · [Full Energy ColPali ranking](rankings_colpali_paper_energy.json)

## Scope and resource costs

The experiment measures page ranking on four practical ViDoRe tasks. It uses one label per query. The inspected alternatives in `gov010` and `pe090` illustrate how answer coverage and label coverage can differ. The team's Tesseract pipeline and ColPali v1.3 differ from the paper's Unstructured pipeline and original ColPali checkpoint. The four tasks cover a portion of the paper's benchmark. The cases support explanations for individual queries. Testing a general effect of rotation, layout or text density would require a controlled comparison. [Team comparison](comparison.md#7-published-findings-p-and-how-they-compare) · [ColPali paper, §3.1 and Table 2](https://arxiv.org/abs/2407.01449v6)

Across the saved runs, whole-page BM25 used **3.76–4.45 KiB per page** including the serialized index and OCR text. ColPali's serialized fp16 index used **257.5 KiB per page**. Mean latency per query ranged from **3.8 to 4.2 ms** for whole-page BM25 on CPU and **33.9 to 37.0 ms** for ColPali in the T4 runs, including query encoding, MaxSim, and sorting. OCR took **0.84–1.00 s/page** of wall time with four workers. ColPali GPU indexing took **0.31–0.39 s/page** and peaked at **6.76–6.77 GiB** of allocated GPU memory. The timings come from separate Kaggle sessions. A paired run is needed for a same-session comparison. [Run metadata and measurement boundaries](comparison.md#6-efficiency-m)

## Proposed follow-up experiments

1. **OCR that handles rotation and page design.** Compare region rotation and contrast or layout-aware OCR as separate changes on the frozen pools. Track recovered query tokens, top-five outcomes and OCR wall time for sideways tables and flowcharts as well as designed title pages.
2. **Combine lexical and visual rankings.** Evaluate rank fusion on held-out queries. The one-sided hits motivate the test. Measure Recall@5 and nDCG@5 alongside the cost of running both retrievers.
3. **Judge plausible alternatives.** Ask two reviewers to label answer coverage on sampled competing pages, including the District 9 table and lobbying register. Keep the official single-page results and report independently adjudicated scores as an additional experiment.
4. **Reduce ColPali storage.** Test token pooling with a factor of three and report index bytes, query time, and retrieval metrics on the full pools and on dense text. The authors reported 66.7% fewer vectors and 97.8% of original retrieval performance on average under their setup. [ColPali paper, §5.2](https://arxiv.org/abs/2407.01449v6)
