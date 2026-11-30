# Report and presentation review

Initial review of the `main` sources on 30/11/2026, with follow-up owned by Nhi under WR-11. [Task plan](tasks.md)

## Findings and follow-up

| Status | Finding and review action | Dependency |
| --- | --- | --- |
| Open | `docs/report/main.tex` is empty. After integration, review the abstract, introduction and background, then read the compiled report for section order, references, figures and consistency. | WR-01–WR-03, WR-09 |
| Open | `docs/presentation/presentation.tex` is empty. Include the two prepared frames after content slide 8. Review all slides against the report and check the displayed figure and source references. | WR-10 |
| Open | The evaluation manifest, rankings, metrics, and extraction logs were unavailable at initial review. Cross-check every team claim against the saved artifacts and replace the pending analysis with evidence from the chosen subset. | RE-04–RE-08, WR-05, WR-06 |
| Open | The shared summary says offline indexing stores each page's “vector” and describes training as widening the gap between the two highest-scoring documents. In the report and slides, use multiple page vectors and identify the training pair as the gold page and the highest-scoring in-batch negative. | WR-04, WR-10; paper §4.1 |
| Checked in Nhi's drafts | Published ViDoRe figures name the metric, scale, baseline and source. The failure example identifies its published source, and the suggested OCR and pooling changes are framed as follow-up tests. Check the same points again after integration. | WR-07, WR-08, PR-05 |
| Checked in isolated builds | Compiled and inspected the research note, the two report sections, and both Beamer frames. Check section and slide layout again in the group's assembled report and deck. | WR-09, WR-10 |

## Final review gates

- [ ] **Accuracy and coverage.** Check page-level retrieval, text extraction and BM25, offline page encoding, online query encoding and MaxSim, ViDoRe, the evaluation setup, findings, limitations, and conclusion. Use figures and equations consistent with the supplied paper.
- [ ] **Evaluation.** Thịnh verifies candidate and query IDs, relevance conventions, tie handling, nDCG@5 and Recall@5, and displayed values against the fixed manifest and saved runs. Check interpretation of queries with multiple relevant pages and any OCR-only failure claims.
- [ ] **Resource measurements.** Check GPU/VRAM, dtype, batch size, warmup, timing boundaries, units, and the stated definition of index size. Published and team results must use their own measurement conditions.
- [ ] **Attribution.** Trace every borrowed figure, table, and numeric result to its source. Confirm `references.bib` includes the ICLR 2025 ColPali paper and citations resolve in the compiled report.
- [ ] **Formatting and demo.** Open compiled PDFs, check text and captions fit, verify table and chart readability, and try the offline demo backup. Check both Nhi frames after the final deck theme is applied.
- [ ] **Timing.** Time the rehearsal against the course allocation. The current plan gives Nhi three minutes for slides 9–10, including the closing handoff to Q&A.
- [ ] **Corrections.** Lạc coordinates fixes. Recheck each changed artifact against the original finding before marking it resolved and note the reviewed commit or PDF build.
