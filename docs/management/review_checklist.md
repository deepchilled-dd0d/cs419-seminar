# Report and presentation review

WR-09 integration and WR-10/WR-11 artifact review, 18/12/2026, branch `WR-09`.
This records automated and source review, not approval by named team members.

## Findings resolved

| Finding | Correction and evidence |
| --- | --- |
| Report integration and references incomplete | Added abstract, BibTeX database and build README; dataset precedes setup; all section inputs included. `latexmk` resolves citations and cross-references. |
| Deck main empty | Built title + 10 content slides + references; integrated the two closing frames with team results. |
| Conclusion and limitations describe a future experiment | Replaced with four-task measurements and real failure cases; separated the 25-query pilot. |
| Background mentions whole pages only | Describes whole-page and chunked BM25 with maximum chunk-to-page aggregation. |
| Protocol version falsely described as entirely frozen before runs | Distinguishes frozen pilot and later amendments prompted by pilot ceiling effects. |
| Unsupported causal and hardware claims | Removed attribution of checkpoint gains as most likely; distinguishes descriptive density results, peak allocation and minimum VRAM; preserves separate-session caveat. |
| Evaluator credited with runner-only checks | Distinguishes saved processor/stability diagnostics from evaluator checks. |
| Absent saved demo | Slide 8 embeds the archived rotated-table image and main-pool ranks 894 / 894 / 52; README explains offline fallback and pilot differences. |
| Notes and Q&A stale, paper links broken | Added all five speaking parts, synchronized closing notes and Q&A, replaced missing local paper links with the versioned paper URL. |
| Wide tables and build debris | Table-fit environment uses graphicx; auxiliary directories ignored; no generated PDFs staged. |

## Completed artifact checks

- [x] Coverage: problem, BM25/dense/cross-encoder background, architecture, offline/online paths, MaxSim toy example, authors' training, benchmark, setup, results, resources, failures and conclusion.
- [x] Published figures checked against [paper v6](https://arxiv.org/html/2407.01449v6), especially Section 4 and Table 2. Published averages cover ten tasks; team averages cover four.
- [x] Four evaluator runs: `python src/evaluate_retrieval.py --task <task> --check-reference --check-only`, each exits 0. Complete rankings and metric closed form agree for all 1,200 query/system pairs; ten archived hand references agree. Dataset/provenance consistency checks pass; this does not recover dirty source changes.
- [x] Headline values and confidence interval agree with `metrics_all_tasks.json`; tables follow saved per-task metrics and `comparison.md`. One gold per query, deterministic ties, fixed pools and bootstrap conditions are described.
- [x] Resource definitions include CPU versus GPU, float16, page batch 4, warmup/repeats, query timing boundaries, embedding bytes versus serialized BM25 plus OCR, and separate sessions.
- [x] Report and deck compile with pdfLaTeX/latexmk; bibliography uses BibTeX. Final logs have no undefined references/citations or overfull boxes.
- [x] Rendered and visually inspected all 19 report pages and all 12 slides. Tables, equations, references and embedded example fit. The demo image loads from a local file and requires no online service.

## Remaining external checks

- [ ] Named section owners independently approve their material, including Kaggle notebook versions and executed source differences. These cannot be reconstructed from the saved metadata.
- [ ] RE-08 independent GPU rerun; evaluator validation of saved outputs does not complete reproduction.
- [ ] Confirm the course duration and rehearse with all speakers. Notes budget 3 minutes each (15 minutes total), but actual pacing and transitions remain unmeasured.

Local validation logs are `/tmp/wr09_report_build.log`, `/tmp/wr09_deck_build.log`
and `/tmp/wr09_evaluation.log`; review renders are ignored under `tmp/pdfs/`.
Rebuild commands and evidence paths are committed in the two build READMEs so
review does not depend on these temporary logs. Generated PDFs remain local.
