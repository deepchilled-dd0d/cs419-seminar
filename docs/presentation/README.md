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

For a shorter delivery, use the [10-minute script](presentation_script.md),
split across all five members with slide cues and handoffs. The schedule below
is the original 15-minute plan.

Fifteen minutes of content plus Q&A is provisional; confirm the course allocation.
Lạc: slides 1–2 (3 min); Kỳ: slide 3 (3 min); Duyên: slides 4–5 (3 min);
Thịnh: slides 6–8 including the demo (3 min); Nhi: slides 9–10 (3 min).
Notes: `../summary/speaker_notes.md`. Actual rehearsal, transitions and timings
must be recorded by the speakers; they are not established by a PDF build.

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
