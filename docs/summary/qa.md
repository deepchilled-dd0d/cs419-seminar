# Seminar Q&A

## Nhi · Limitations, failure analysis, and conclusion

**How fair is the BM25 comparison?** Both systems rank the same candidate pages for the same queries and are evaluated against the same labels. The comparison estimates the difference between two retrieval pipelines, including the effect of text extraction. A rerun with better OCR on the same pages can test how much the extraction step contributes.

**How do we tell why a page was missed?** Compare the labelled page with the pages each system ranked higher. Check whether BM25's indexed text contains the evidence and whether similar distractors contain the same terms or visual cues. If another retrieved page satisfies the query, record a possible label gap. A heatmap can show what one token matches within a page. Explaining a ranking additionally requires comparing the candidate pages. [Paper, §5.3 and Appendix D](https://arxiv.org/html/2407.01449v6)

**Why use both nDCG@5 and Recall@5?** Recall@5 measures the fraction of labelled relevant pages retrieved in the first five positions. nDCG@5 gives higher ranks more credit and normalizes the result against the ideal ranking. A query can have the same Recall@5 when its only relevant page moves from rank one to rank five, while its nDCG@5 falls.

**Why can ColPali index pages quickly while using more storage?** In the paper's setup, a forward pass on page images replaces layout detection, OCR, and captioning. The resulting index stores 1,030 vectors per page in the reference configuration. At 128 dimensions and two bytes per value, that is 257.5 KiB for the raw embeddings per page. The paper's 0.39 versus 7.22 seconds per page compares those particular indexing pipelines on an NVIDIA L4 setup. [Paper, Appendix B.3–B.4](https://arxiv.org/html/2407.01449v6)

**What would token pooling change?** It reduces the number of stored patch vectors. With a pooling factor of three, the authors stored 66.7% fewer vectors and retained 97.8% of the original retrieval performance on average. Shift, the text-dense task highlighted by the authors, degraded more. A rerun on the team's fixed subset would measure its effect on quality, storage, and query latency. [Paper, §5.2 and Figure 3](https://arxiv.org/html/2407.01449v6)

**What can the team's four-task run establish?** It can compare retrieval quality and measured resource use for the chosen labelled pages, queries, and execution settings. Claims about other languages, much larger corpora, or generated answers require their own evaluations. The group's measured nDCG@5 and Recall@5 should come from the saved metric output.


**What did the team measure?** On 400 queries over four separate full-task pools,
macro nDCG@5 (0–100) is 96.3 for ColPali v1.3, 88.5 for whole-page BM25 and
87.7 for chunks. The paired gain over whole pages is 7.8 [5.2, 10.4]; AI alone
has no clear difference. The paper's 81.3/65.5 numbers cover ten tasks and a
different checkpoint and text pipeline.

**Is this independently reproducible?** Saved rankings pass evaluator checks.
New versioned full-pool paired reruns cover all four tasks and record clean
code commits and shared session IDs per task, but historical runs still have
missing notebook versions and dirty-source provenance. These reruns do not
recover their exact historical source.
Each task's paired timing uses one Kaggle session, but BM25 OCR runs on CPU and
ColPali encoding on GPU with different timing boundaries, so they do not
establish a hardware-controlled speedup. The new runs do not recover the
historical source provenance.

**Does MaxSim require training at query time?** No. The authors train projection
and LoRA adapters with gold-versus-hardest-in-batch-negative loss. Our experiment
uses a released checkpoint. Pages are encoded offline; queries and MaxSim run online.
