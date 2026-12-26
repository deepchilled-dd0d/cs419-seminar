# Presentation and offline demo

Build from the repository root:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -cd docs/presentation/presentation.tex
```

Requires pdfLaTeX, latexmk, Beamer (Madrid theme), Latin Modern and booktabs.
`latexmk` reruns LaTeX as needed to update cross-references and the frame count.
Output: `docs/presentation/presentation.pdf` (12 slides: title, ten content
slides, references). Generated PDFs and auxiliary files are ignored.

## Offline fallback

Open the PDF before presenting. Slide 8 embeds the saved Energy gold image
`../assets/re07_q008_gold.jpg` and the measured ranks; no network, model or
GPU is needed. Show the rotated table and query `pe038`. Whole-page BM25 and
chunked BM25 rank it 894; ColPali ranks it 52, all outside the top five among
977 pages. The earlier pilot calls this query `q008` and ranks it 91 / 4:
these are different pools. Do not substitute the pilot result for the main run.

Evidence: `../results/rankings_{bm25,bm25_chunk,colpali}_paper_energy.json`,
`../results/evaluation_manifest.json` and `../results/error_analysis.md`.
The displayed image is from the pinned ViDoRe Energy dataset (MIT), not a
newly generated visualization. The PDF is the saved demo output; rankings
remain the machine-readable backup.

## Speaking plan

Use the [15-minute script](presentation_script.md) for the current two-speaker
plan: Lạc covers the title and content slides 1–5 in about six minutes; Kỳ
covers slides 6–10 in about nine minutes. It assumes slower delivery with
pauses and keeps Q&A separate. Use the slide 8 example during the talk; the
full silent video is available separately.

An expanded [five-member script for 13–14 minutes](presentation_script_five_members_13_14_min.md)
is also available, with the original speaker assignments.

The [earlier five-member notes](../summary/speaker_notes.md) are retained as
background. The two-speaker script is the current speaking assignment.
Actual timing must be checked in a spoken rehearsal.

## Silent video demo

`build_demo.py` renders a roughly two-minute walkthrough of saved Energy
rankings and four-task metrics. It reads the JSON artifacts directly; it does
not run OCR or model inference. Requires Pillow, DejaVu Sans and ffmpeg with
the OpenH264 encoder.

```sh
python docs/presentation/build_demo.py
```

Default output: `output/submission/cs419_colpali/demo.mp4` (silent H.264, 720p).
Use `--out <path>` to choose another location.
