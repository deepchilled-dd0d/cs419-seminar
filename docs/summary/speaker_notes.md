# Speaker notes — synchronized with the integrated deck

Plan: 15 minutes for ten content slides, plus approximately five minutes Q&A.
This is a proposed schedule, not a measured rehearsal or confirmed course allocation.

## Lạc — slides 1–2, 0:00–3:00

Start with the retrieval unit: a page, not a generated answer. Explain what OCR
can lose in a chart or table. State the guiding question. Introduce ViDoRe and
multi-vector image retrieval as the paper's two contributions. Its 81.3 versus
65.5 average covers ten tasks; the team's four-task evaluation uses a later
checkpoint. Hand over to Kỳ for the text pipeline.

## Kỳ — slide 3, 3:00–6:00

Explain BM25's lexical scoring and why extraction belongs to the measured
pipeline. Briefly distinguish dense bi-encoders, cross-encoders and late
interaction. Describe Tesseract and both BM25 variants: identical OCR, whole
pages versus paragraph chunks with maximum chunk score per page. The team's
chunking lacks the paper's layout model. Hand over to Duyên for direct image encoding.

## Duyên — slides 4–5, 6:00–9:00

Follow the offline and online paths. Store 1,030 vectors per page, each with
128 dimensions; encode a text query only when searching. For each query vector,
select the largest similarity with any page vector, then sum. Work through the
2 versus 1.4 toy scores. Distinguish authors' training (gold versus hardest
in-batch negative, LoRA and projection) from team inference. Hand over to Thịnh.

## Thịnh — slides 6–8, 9:00–12:00

Spend about 45 seconds on the protocol: 400 queries, four separate pools,
one gold each, nDCG rewards rank, Recall@5 only tests inclusion. Spend 75 seconds
on results: 96.3 versus 88.5 / 87.7, paired +7.8 [5.2, 10.4] against whole-page
BM25; AI is inconclusive. Separate ten-task published averages from team numbers.
Describe the original four-task resource measurements as CPU/GPU deployments in
separate sessions. A supplemental full-pool Energy pair now ran in one Kaggle
session: 0.371 s/page ColPali image encoding and 0.843 s/page BM25 OCR plus
indexing. Emphasize that CPU/GPU timing boundaries differ and do not imply a
controlled speedup; see `docs/results/paired/energy_full_cf2be6b9cfd44eedaa5d9c76cda4a083/README.md`.
Use the last minute for the embedded rotated-table example: `pe038`, ranks
894 / 894 / 52 in 977 pages. Both miss; the pilot's `q008` has different ranks.
Hand over to Nhi for scope and conclusions. Use the PDF offline if a live demo fails.

## Nhi — slides 9–10, 12:00–15:00

Contrast the zero-OCR `gov010` success for ColPali with dense-text `ai058`,
where BM25 wins. These suggest mechanisms but do not prove causes. Cover
synthetic English queries, single-source labels, resource costs and incomplete
source provenance. Close with the team's measured gain and larger index/slower
queries. Stronger OCR and pooling are proposed experiments. Thank the audience
and invite questions. No published heatmap is used in the final deck.
