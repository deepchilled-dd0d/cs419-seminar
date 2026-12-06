# Retrieval error analysis

The team analysis is pending the fixed evaluation manifest, the two saved rankings, the metric output, and the extraction log. The examples below come from the supplied paper.

## Published observations

![An energy chart with a ColPali patch similarity heatmap for the underlined query token “hour”](../assets/colpali_hour_similarity.png)

*Source: Faysse et al. (2025), Figure 3 (right), p. 9.* In this Energy example, the heatmap shows that the query token **hour** matches words such as *hourly* and *hours* and parts of the chart’s horizontal axis. The heatmap illustrates similarity within one page. The page’s rank would require scores for the other candidate pages. [Paper](../assets/ColPali.pdf)

The reference model reports **45.6 Recall@1 on DocVQA** on the paper’s 0–100 scale. The result shows that rank-one misses remain common for that task. Table 6 provides aggregate scores, so it cannot tell us whether a particular miss came from unreadable text, similar distractors, or incomplete relevance labels. [Paper, Table 6](../assets/ColPali.pdf)

## Team analysis protocol

1. Join both saved rankings to the fixed manifest by query and page ID. For each query, log the best labelled rank for BM25 and ColPali, plus the count of labelled pages in the top five. A system hits when it retrieves at least one labelled page in the top five. Use the full label set to compute Recall@5 and nDCG@5. Where a ranking is truncated, record `>5` for a miss outside the saved top five. Record missing query outputs as missing data.
2. Count queries where both systems hit, only ColPali hits, only BM25 hits, or both miss. Within each observed outcome, choose a case with evidence that explains the ranking. Cover text, tables/charts, and layout when the subset contains them. Report denominators and keep ambiguous cases visible.
3. Open the gold page and the highest-ranked competing page for each selected case. Compare the image with the actual text indexed by BM25. Record the decisive snippet, cell, figure label, or layout cue. If the retrieved page also satisfies the query, record a possible label gap and preserve the frozen labels in the scored results.
4. Distinguish observations from hypotheses. For example, an empty or malformed extraction log plus a legible gold-page label supports an extraction failure. It takes a controlled rerun with improved text to attribute the rank loss to extraction. With no diagnostic evidence, mark the cause indeterminate.

Record each team example using these fields:

| Fields | What to retain |
| --- | --- |
| Query and relevance | Query ID and text, labelled page IDs, evidence type |
| Outcome | Best labelled rank and top competing page ID for each system, top-five outcome |
| Evidence | Links to the saved rankings, page image and actual BM25 text or extraction log |
| Interpretation | Observed mismatch, plausible cause, alternative explanation, follow-up test |

## Proposed improvements

- If the relevant text is legible in the image and absent from the index, compare the original BM25 run with improved OCR on the same candidates. Measure how many misses it recovers and the additional extraction cost.
- If ColPali index storage is a constraint, test a pooling factor of three on the frozen subset. Compare index bytes, query latency, and both metrics. Report changes for dense-text pages separately when the subset has sufficient examples. [Paper, §5.2 and Figure 3](../assets/ColPali.pdf)
- If similar pages repeatedly outrank the gold page, inspect their visual evidence and lexical overlap first. Add more same-topic distractors in a separate run to measure sensitivity while retaining the original labelled pages.
