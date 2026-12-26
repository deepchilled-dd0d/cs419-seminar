# Presentation script — 15 minutes, two speakers

Lạc (you) opens, explains the method and the paper's results; Kỳ takes the
longer section on the experiment, results and conclusion. Updated on
26/12/2026 for the twelve-content-slide deck. Aim for **about 95–100 spoken
words per minute**, with pauses for the equation, tables and page images. The
schedule includes slide changes and pauses; Q&A is separate. Timing is a
rehearsal target, not a measured duration.

“Slide 1” below means the content slide numbered 1 in its title, after the
opening title page. Italic instructions are stage cues, not spoken text.

| Speaker | Content | Target |
| --- | --- | --- |
| Lạc | Title and slides 1–2: motivation and contributions | 0:00–1:50 |
| Lạc | Slide 3: background and baseline | 1:50–2:50 |
| Lạc | Slides 4–5: architecture and MaxSim | 2:50–5:20 |
| Lạc | Slide 6: published results | 5:20–6:40 |
| Kỳ | Slide 7: evaluation protocol | 6:40–8:00 |
| Kỳ | Slide 8: quality versus the paper | 8:00–9:40 |
| Kỳ | Slide 9: where ColPali wins | 9:40–11:00 |
| Kỳ | Slide 10: costs | 11:00–12:10 |
| Kỳ | Slides 11–12: failure case, limits and conclusion | 12:10–14:40 |
| — | Buffer for handoff, slide changes or a slower explanation | 14:40–15:00 |

**Split: Lạc about 6 minutes 40 seconds; Kỳ about 8 minutes, plus a shared
20-second buffer.** Use the embedded examples on slides 9 and 11 during this
talk. Playing the full demo video as well would require cutting other material
or extending the window; keep it for the separate demo or Q&A.

## Lạc — title and slides 1–6 · 0:00–6:40

### Title and slide 1 · Why retrieve whole pages?

Hello everyone. We’re Stack Overflow. Today we’ll present ColPali, a method
for finding relevant document pages directly from their images, and share
what happened when we tested it against OCR and BM25.

*Point to the highlighted chart.*

Imagine searching an energy report for the hour when electricity generation
was highest. The answer might be the peak of a chart. Extracted text could
contain the chart labels but lose how the values relate to the hours. This
figure from the paper shows ColPali focusing on the chart for the word “hour”.

That gives us the motivation: **a page contains more than words**. If
extraction loses charts, tables or layout, the search system starts at a
disadvantage. Our task is to find the relevant page; producing an answer
would be a separate step.

*Pause briefly, then move to slide 2.*

### Slide 2 · Paper contributions and our question

The paper makes two contributions. ViDoRe is a benchmark for retrieving
pages across different document types, topics and languages. ColPali is a
model that represents page images using multiple vectors and compares them
with a text query. It was trained on about 119,000 English query–page pairs.

The authors claim better quality, fast queries and fast indexing than text
pipelines. Our group tested a later released checkpoint on four English tasks,
to see how the quality gain compares with the memory and time costs.

### Slide 3 · Background and baseline

Our text pipeline first uses Tesseract OCR to read the page image. BM25
then scores the extracted text against the query. It rewards matching terms,
with adjustments for word rarity, repetition and document length.

We tried whole pages and smaller paragraph-based chunks. In the chunked
version, the page receives its highest chunk score.

**BM25 can only use the text that extraction preserves.** It can work well
for a rare name, but a missing table heading cannot contribute to the score.

Dense bi-encoders instead represent a text chunk with one vector.
Cross-encoders read the query and candidate together. ColPali keeps multiple
vectors and compares them at search time.

### Slide 4 · Offline and online stages

*Point to each row of the diagram and leave a short pause between them.*

Offline, ColPali cuts each page image into 1,024 patches with a vision
encoder and passes them through a language model, using PaliGemma. It stores
1,030 vectors per page, each with 128 dimensions.

Online, it encodes only the text query and compares its vectors with those
stored page vectors. We don’t encode the page image again for every search.

Keeping separate vectors lets different query tokens match different parts
of the page.

### Slide 5 · MaxSim and training

*Point to the equation. Explain it slowly rather than reading the symbols.*

For each query vector, MaxSim finds the most similar vector on the page.
Then it adds those best matches to produce the page score.

In this toy example, page A gives matches of one and one, so it scores two.
Page B gives 0.7 and 0.7, so it scores 1.4. Page A ranks higher.
These are illustrative values, not trained-model outputs.

*Pause for the audience to compare the two rows.*

During training, the authors encourage the correct page to score above the
hardest wrong page in the same batch. They train LoRA adapters and the
projection while keeping the vision encoder frozen. Our group uses a released
checkpoint for inference; we don’t train it.

### Slide 6 · Published results

*Point to the table, then to the indexing line under the figure.*

Across the paper’s ten tasks, ColPali achieved average nDCG at five of
**81.3, compared with 65.5 for its OCR and BM25 baseline**, on a scale of 100.
Kỳ will explain the metric when we reach our experiment.

The table shows where the gain comes from. A fine-tuned image model reaches
58.6, and adding the language model with a single vector gives 58.8. **The
jump to 81.3 comes from keeping many vectors with late interaction.**

ColPali is also faster to index: 0.39 seconds per page, against 7.22 for the
paper’s pipeline with layout detection, OCR and captioning. The price is
257.5 kilobytes per page and about 30 milliseconds per query.

Kỳ will now take us through our experiment and what the results mean.

## Kỳ — slides 7–12 · 6:40–14:40

### Slide 7 · Team evaluation protocol

Thanks, Lạc. The first thing we wanted was a fair comparison of the inputs.
We used four English ViDoRe tasks: Energy, Government reports, Healthcare
and AI. Each has 100 queries, so there are 400 in total.

A query searches only its own task’s pool of roughly 970 pages, as in the
paper. A smaller pilot with 100 pages was too easy: ColPali put every correct
page in its top five, and the difference rested on two queries.

Every system ranks the same pages against the same labels, with one labelled
source page per query. Our main metric is nDCG at five: first place gives full
credit, a lower position in the top five gets less, and anything outside the
top five gets zero. Recall at five only asks whether the page appears in the
top five.

ColPali runs on a Kaggle T4 GPU, while OCR and BM25 use the CPU. Keep that
hardware difference in mind when we discuss timing.

### Slide 8 · Quality versus the paper

*Point to the macro-average row; give the audience a few seconds to read it.*

The main result is **96.3 for ColPali, compared with 88.5 for whole-page
BM25 and 87.7 for chunked BM25**. These are averages across our four tasks,
each with equal weight. Against whole-page BM25, the gain is about 7.8 points,
with a paired confidence interval from 5.2 to 10.4.

*Point to the paper column.*

On the same four tasks the paper reports a gap of 6.1, so **our result points
in the same direction**. Our BM25 is as strong as the paper’s, 88.5 against
87.5, so the gap is not a weak-baseline effect.

On AI, whole-page BM25 already reaches 96.1, compared with 96.6 for ColPali.
That difference is too uncertain to claim a clear advantage. Simple chunking
also did not improve BM25; our paragraph chunks are simpler than the paper’s
layout-aware pipeline.

### Slide 9 · Where ColPali wins

*Point to the first and last rows of the table.*

We split the 400 queries by how much OCR text their correct page has.
**On pages with the least text, ColPali gains 17 points; on the densest pages,
only 2.**

*Point to the page image.*

For this Government query, the labelled page produced no OCR tokens. BM25
ranked it 960th, while ColPali ranked it first. But on an AI example with
dense text, BM25 ranked the labelled page first and ColPali put it eighth.
Matching query terms can still favour BM25.

### Slide 10 · What does it cost?

*Point to each row of the table.*

In same-session reruns, ColPali encoded pages in roughly 0.34 to 0.37 seconds,
against 0.84 to 0.98 seconds for OCR plus BM25. One uses a GPU and the other
CPUs, so these are deployment measurements, not a hardware-controlled speedup.

Queries go the other way: about 35 milliseconds for ColPali against about 4
for BM25. ColPali’s embeddings use 257.5 kibibytes per page, 53 to 69 times
the BM25 index. The paper’s token pooling could cut that by two thirds, but
we did not test it.

### Slide 11 · A failure and our limits

*Point to the upright page number, then the sideways table.*

This is the original page as both systems saw it: the table is printed
sideways. The query asks for the greenhouse gases in the table. Among 977
candidates, both BM25 variants rank the labelled page 894th; ColPali ranks it
52nd. **All systems miss the top five.** Garbled OCR and small rotated text
are plausible difficulties, but this example alone cannot prove the cause.

Our scope matters too. These are four English tasks with generated queries
and one source-page label each, so another useful page could count as a miss.
Our systems also differ from the paper’s: a different OCR pipeline, a later
checkpoint and a T4 GPU.

### Slide 12 · Conclusion

Our conclusion is that **direct image retrieval worked well on these four
tasks**, in the same direction as the paper. It helps most where OCR cannot
read the evidence. The gain comes with slower queries, a GPU and a larger
index, and BM25 remains a useful option on text-heavy pages.

Next, we would test stronger OCR, pooling page vectors to reduce storage,
and larger or multilingual collections. Those are proposed experiments,
not improvements we have already demonstrated.

Thank you. We’re happy to take questions.

*Leave the references slide visible for Q&A.*

## Rehearsal notes

Aim to hand over at 6:40. Kỳ should reach the results table around 8:00, the
page examples around 9:40 and the sideways table around 12:10. Speak numbers
slowly and pause after the three macro scores; there is no need to read every
row or software version.

If running late, shorten the bi-encoder sentence on slide 3, the pilot sentence
on slide 7 and the pooling sentence on slide 10. Keep the main quality result,
the paper comparison, the text-density pattern, the resource trade-off and the
limitations. If finishing early, let the audience inspect the tables and images
instead of adding new claims. Time a spoken rehearsal before treating this as
a firm 15-minute fit. If the 15-minute allocation includes Q&A, reserve time for
it by shortening the spoken material further.
