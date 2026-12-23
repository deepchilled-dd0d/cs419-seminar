# Report and presentation review

Artifact audit refreshed on WR-11_review-closeout, 23/12/2026. PRs #12 and
#13 are merged into `main`; this branch adds the RE-02 summary, item-by-item
audit, preparation worksheet, status corrections, and group-name correction.
Review is by source and saved artifacts. This is not approval by any named
teammate.

## Resolved findings and current evidence

| Finding | Correction and evidence |
| --- | --- |
| RE-02 summary deliverable absent | Added `docs/summary/retrieval_background.tex`; report background remains in `docs/report/background.tex`. |
| Stale branch statuses | `tasks.md` now identifies merged PR #12/#13 artifacts, WR-11 additions, and owner-review status. |
| Ambiguous reproduction status | `tasks.md` now records the fresh Kaggle smoke rerun and its BM25 rank-5/6 swap; archived full-run source provenance remains missing. |
| Team identity in final artifacts | Replaced “Buffer Overflow” with “Stack Overflow” in report and deck title metadata. |
| Rehearsal gap | Added `docs/summary/rehearsal_notes.md` with provisional run-of-show and blank fields; no rehearsal is claimed. |
| Audit evidence too general | Added [item-by-item closeout audit](closeout_audit.md) with inspected files, findings, and unresolved steps. |
| Report/deck integration | Report inputs and bibliography compile; deck is title + ten content slides + references. Rendered PDFs have 19 and 12 pages. |
| Paper vs team values | Report and deck separately label published ten-task 81.3/65.5 and team four-task 96.3/88.5/87.7. |
| Saved example and demo fallback | Slide 8 contains the local ViDoRe `pe038` image, main-pool ranks 894/894/52 and offline instructions in the presentation README. |

## Quantitative evidence reviewed

- `metrics_all_tasks.json`, per-task metric files, `comparison.md`, rankings,
  metadata and logs support the reported 400-query macro metrics and paired
  bootstrap difference. A fresh evaluator run is recorded on this branch.
- Archived four-task timing observations remain separate-session comparisons.
  A new full-pool Energy pair now measures both systems in one session, but
  CPU/GPU execution and phase boundaries differ; no controlled speedup claim
  is supported.
- The archived Energy reproduction check reports matching rankings and
  metrics, but it does not resolve missing notebook versions, dirty source at
  run time, or independent review. A fresh Kaggle Energy smoke run also
  completed: ColPali ordering/scores match exactly, BM25 q001/q005 match, and
  BM25 q003 swaps two non-gold pages between ranks 5 and 6. All smoke metrics
  remain nDCG@5/Recall@5 1.0; the observed difference is disclosed in the
  [paired smoke output record](../results/paired/energy_smoke_2037022d44864010b1a29a92c165edac/README.md). The full-pool Energy run validates all 100 × 977 rankings and five hand references; its quality matches archived Energy metrics after rounding. Full rankings, metadata, logs and timing notes are in the [versioned full paired record](../results/paired/energy_full_cf2be6b9cfd44eedaa5d9c76cda4a083/README.md).
- Local GPU inspection found an RTX 3050 with 4 GiB VRAM. Kaggle CLI
  authentication works, but available notebooks are unexecuted templates. A new private Energy paired smoke
  kernel was launched as a versioned path check; it cannot recover historical
  source provenance or replace a full-pool paired run.

## Still open

- [ ] Named owners independently review their report/slide sections and
  resolve executed-source / notebook-version provenance.
- [x] Full-pool paired Kaggle run completed for Energy; see archived full
  ranking and metadata outputs.
- [ ] Full-pool paired Kaggle run for Government, Healthcare and AI is running
  as private kernel version 3; outputs and status must be added after completion.
- [x] Independent small-slice Kaggle smoke rerun completed and ranking
  differences recorded; it does not reproduce the full archived evaluation.
- [ ] Confirm course duration, perform group rehearsal, and record actual
  speaker/demo timing in `rehearsal_notes.md`.
- [ ] Deliver presentation and answer course questions on the scheduled date.

## Local validation

See the reproducible commands and current inspection scope in
[`closeout_audit.md`](closeout_audit.md). Generated PDFs and renders remain
local; the PR contains source, evidence instructions and the audit, not PDFs.
