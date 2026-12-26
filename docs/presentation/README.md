# Presentation and offline demo

Build from the repository root:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -cd docs/presentation/presentation.tex
```

Requires pdfLaTeX, latexmk, Beamer (Madrid theme), Latin Modern and booktabs.
`latexmk` reruns LaTeX as needed to update cross-references and the frame count.
Output: `docs/presentation/presentation.pdf` (14 slides: title, twelve content
slides, references). Slide 1 reproduces paper Figure 3 (right) and slide 6
reproduces paper Figure 1, both cited on the slide. Slide 4 uses the team
schematic `../assets/colpali_pipeline.png`. Generated PDFs and auxiliary files
are ignored.

Content slides: 1–3 problem, contributions, BM25 baseline; 4–5 ColPali pipeline
and MaxSim; 6 published results (Table 2 ablation, Table 5 indexing); 7 team
protocol; 8 team quality versus the paper; 9 where ColPali wins (text-density
quartiles, `gov010`, `ai058`); 10 costs versus the paper; 11 failure cases and
limits (`pe038`); 12 conclusion.

## Offline fallback

Open the PDF before presenting. The examples are embedded; no network, model
or GPU is needed. Slide 9 shows Government `gov010`: the gold page yields no
OCR tokens, whole-page BM25 ranks it 960 and ColPali ranks it 1 of 972.
Slide 11 shows the rotated Energy table `pe038`: whole-page and chunked BM25
rank it 894, ColPali 52, all outside the top five among 977 pages. The earlier
pilot calls this query `q008` and ranks it 91 / 4: these are different pools.
Do not substitute the pilot result for the main run.

Evidence: `../results/rankings_{bm25,bm25_chunk,colpali}_paper_{energy,government_reports}.json`,
the manifests and `../results/error_analysis.md`. The displayed images are from
the pinned ViDoRe Energy and Government reports splits (MIT), not newly
generated visualizations. The PDF is the saved demo output; rankings
remain the machine-readable backup.

## Speaking plan

Use the [15-minute script](presentation_script.md) for the current two-speaker
plan: Lạc covers the title and content slides 1–6 in about 6 minutes 40
seconds; Kỳ covers slides 7–12 in about eight minutes. It assumes slower delivery with
pauses and keeps Q&A separate. Use the slide 9 and slide 11 examples during the talk; the
full silent video is available separately.

An expanded [five-member script for 13–14 minutes](presentation_script_five_members_13_14_min.md)
is also available: Lạc 1–2, Thịnh 3, Duyên 4–6, Kỳ 7–10, Nhi 11–12.

The [earlier five-member notes](../summary/speaker_notes.md) are retained as
background. The two-speaker script is the current speaking assignment.
Actual timing must be checked in a spoken rehearsal.

## Silent video demo

`build_demo.py` renders an 82-second, 720p silent input-to-output walkthrough
from saved artifacts. It reads manifests, rankings and the saved gold-page
images directly; it does not run OCR or model inference.

1. The idea: a text query plus a pool of page images goes in; a ranked page
   list comes out - not a generated answer.
2. Government `gov010`: typed query, ColPali's actual top 5, and the labelled
   page shown at rank 1 versus BM25 rank 960.
3. Energy `pe038`: ColPali's actual top 5, with the labelled sideways table
   at rank 52 versus BM25 rank 894 - all outside top 5.
4. Summary: input/output distinction, four-task macro quality and costs.

Requires Pillow and ffmpeg with libx264 (the `imageio-ffmpeg` package is also
detected). If neither is available, it falls back to OpenCV's `mp4v` writer.

```sh
python docs/presentation/build_demo.py
```

Default output: `output/submission/cs419_colpali/demo.mp4` (silent H.264, 720p).
Use `--out <path>` to choose another location and `--ffmpeg <path>` to point at
a specific ffmpeg binary.
