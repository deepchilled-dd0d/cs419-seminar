# Presentation script — 15 minutes, two speakers

Lạc (you) opens and explains the method; Kỳ takes the longer section on the
experiment, results and conclusion. Aim for **about 95–100 spoken words per
minute**, with pauses for the equation, table and page image. The schedule
includes slide changes and pauses; Q&A is separate. Timing is a rehearsal
target, not a measured duration.

“Slide 1” below means the content slide numbered 1 in its title, after the
opening title page. Italic instructions are stage cues, not spoken text.

| Speaker | Content | Target |
| --- | --- | --- |
| Lạc | Title and slides 1–2: motivation and contributions | 0:00–2:15 |
| Lạc | Slide 3: background and baseline | 2:15–3:20 |
| Lạc | Slides 4–5: architecture and MaxSim | 3:20–6:00 |
| Kỳ | Slide 6: evaluation protocol | 6:00–7:50 |
| Kỳ | Slide 7: quality and resource costs | 7:50–10:40 |
| Kỳ | Slide 8: saved retrieval example | 10:40–12:10 |
| Kỳ | Slides 9–10: limits and conclusion | 12:10–14:40 |
| — | Buffer for handoff, slide changes or a slower explanation | 14:40–15:00 |

**Split: Lạc about 6 minutes; Kỳ about 8 minutes 40 seconds, plus a shared
20-second buffer.** Use the embedded example on slide 8 during this talk.
Playing the full 2:05 demo video as well would require cutting other material
or extending the window; keep it for the separate demo or Q&A.

## Lạc — title and slides 1–5 · 0:00–6:00

### Title and slide 1 · Why retrieve whole pages?

Hello everyone. We’re Stack Overflow. Today we’ll present ColPali, a method
for finding relevant document pages directly from their images, and share
what happened when we tested it against OCR and BM25.

Imagine searching an energy report for the hour when electricity generation
was highest. The answer might be the peak of a chart. Extracted text could
contain the chart labels but lose how the values relate to the hours.

That gives us the motivation: **a page contains more than words**. Charts,
tables and layout can all carry information that matters for retrieval.
If extraction loses that information, the search system starts at a disadvantage.

Our task is to find the relevant page. Producing an answer from that page
would be a separate step.

*Pause briefly, then move to slide 2.*

### Slide 2 · Paper contributions and our question

The paper makes two contributions. ViDoRe is a benchmark for retrieving
pages across different document types, topics and languages. ColPali is a
model that represents page images using multiple vectors and compares them
with a text query.

Across the paper’s ten tasks, ColPali achieved average nDCG at five of
81.3, compared with 65.5 for its OCR and BM25 baseline, on a scale of 100.
Kỳ will explain the metric when we reach our experiment.

Our group tested a later released checkpoint on four English tasks. We
wanted to see how the quality gain compares with the memory and time costs
when the systems search the same pages.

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

*Point to each path and leave a short pause between them.*

Offline, ColPali processes each page through a vision encoder and language
model, using PaliGemma. It stores 1,030 vectors per page, each with 128 dimensions.

Online, it encodes the text query and compares its vectors with those stored
page vectors. We don’t encode the page image again for every search.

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

Kỳ will now take us through the experiment and what the results mean.

## Kỳ — slides 6–10 · 6:00–14:40

### Slide 6 · Team evaluation protocol

Thanks, Lạc. The first thing we wanted was a fair comparison of the inputs.
We used four English ViDoRe tasks: Energy, Government reports, Healthcare
and AI. Each has 100 queries, so there are 400 in total.

A query searches only its own task’s pool of roughly 970 pages. Every system
ranks the same pages, and we evaluate those rankings against the same labels.
Each query has one labelled source page.

Our main metric is nDCG at five. With one labelled page, placing it first
gives full credit. A lower position in the top five gets less credit, and
anything outside the top five gets zero.

Recall at five asks a simpler question: did the labelled page appear anywhere
in those five results? It does not distinguish first place from fifth place.

*Pause before moving to the results table.*

We use the same evaluator for every system. ColPali runs on a Kaggle T4 GPU,
while OCR and BM25 use the CPU. Keep that hardware difference in mind when
we discuss timing.

### Slide 7 · What improved, and what did it cost?

*Point to the macro-average row; give the audience a few seconds to read it.*

The main result is **96.3 for ColPali, compared with 88.5 for whole-page
BM25 and 87.7 for chunked BM25**. These are averages across our four tasks,
on a zero-to-100 scale. Each task has equal weight.

Against whole-page BM25, the gain is about 7.8 points. The paired confidence
interval runs from 5.2 to 10.4 points. We compare the systems on the same
queries, which helps us describe uncertainty in their difference.

Look at the individual rows, though. The gap is clear on Energy, Government
and Healthcare. On AI, whole-page BM25 already reaches 96.1, compared with
96.6 for ColPali. That difference is too uncertain to claim a clear advantage.

Simple chunking also did not improve BM25 on average. This does not tell us
that all chunking is ineffective: our paragraph chunks are simpler than the
paper’s layout-aware pipeline.

*Pause, then point to the resource measurements below the table.*

The extra retrieval quality has a cost. ColPali queries took about 34 to
37 milliseconds, while the BM25 variants were faster. ColPali’s stored
embeddings also use 257.5 kibibytes per page.

The newer paired runs measured roughly 0.34 to 0.37 seconds per page for
ColPali encoding and 0.84 to 0.98 seconds for OCR plus BM25 index construction.
Those systems ran in the same session for each task. But one uses a GPU
and the other uses CPUs, with different timing boundaries. These are useful
deployment measurements, rather than a hardware-controlled speedup.

### Slide 8 · A failure worth looking at

*Point to the rotated table. Pause so the audience can inspect its orientation.*

The query asks: “What are the major greenhouse gases mentioned in the table?”

Among 977 candidates, whole-page and chunked BM25 both rank the labelled
page 894th. ColPali ranks it 52nd.

ColPali is closer, but **all three systems miss the top five**. Under our
metrics, all three get zero for this query. A better rank can still be an
unsuccessful retrieval at the chosen cutoff.

The OCR is garbled, and the page contains small, sideways text. Those are
plausible difficulties, but this example alone cannot prove what caused
either system to fail.

The slide also shows an earlier pilot with only 100 candidates. Its ranks
are different. We keep that pilot separate because success in a smaller
pool does not establish success when more distractors are added.

### Slide 9 · Limits and contrasting cases

The averages also hide cases where each system wins.

For one Government query, the labelled page produced no OCR tokens. BM25
ranked it 960th, while ColPali ranked it first. That illustrates how losing
text can make lexical retrieval difficult.

But on an AI example, BM25 ranked the labelled page first and ColPali put
it eighth. Dense text with matching query terms can still favour BM25.

Our scope matters too. These are four English tasks with generated queries
and one source-page label each. Another useful page could count as a miss
because it is not the labelled source.

ColPali’s embeddings were also about 53 to 69 times larger than the BM25
representation. New paired runs improve the execution records, but cannot
recover every detail of the older runs.

### Slide 10 · Conclusion

Our conclusion is that **direct image retrieval worked well on these four
tasks**, with the strongest average quality. The gain comes with a larger
index and slower queries in our measured deployments. BM25 remains a useful
option, particularly when text extraction works well.

Next, we would test stronger OCR, pooling page vectors to reduce storage,
and larger or multilingual collections. Those are proposed experiments,
not improvements we have already demonstrated.

Thank you. We’re happy to take questions.

*Leave the references slide visible for Q&A.*

## Rehearsal notes

Aim to hand over at 6:00. Kỳ should reach the results table around 7:50 and
the rotated-table example around 10:40. Speak numbers slowly and pause after
the three macro scores; there is no need to read every row or software version.

If running late, shorten the explanation of chunking and omit the pilot-pool
paragraph. Keep the main quality result, resource trade-off and limitations.
If finishing early, let the audience inspect the table and image instead of
adding new claims. Time a spoken rehearsal before treating this as a firm
15-minute fit. If the 15-minute allocation includes Q&A, reserve time for it
by shortening the spoken material further.
