# Presentation script — 13–14 minutes, five speakers

Expanded from the original five-member script and updated on 26/12/2026 for
the twelve-content-slide deck. This is a separate version;
`presentation_script.md` remains the two-speaker version. Q&A is separate.
Aim for about **115–120 spoken words per minute**, with short pauses at the
equation, results table and page examples. The target is about 14 minutes
including handoffs; confirm the timing in a spoken rehearsal.

“Slide 1” means the content slide numbered 1 in its title; the title page is
separate. Italic text gives stage directions. Bold phrases mark the key ideas.

| Speaker | Content | Target |
| --- | --- | --- |
| Lạc | Title and slides 1–2: problem and contributions | 0:00–1:50 |
| Thịnh | Slide 3: retrieval background and BM25 | 1:50–3:40 |
| Duyên | Slides 4–6: architecture, MaxSim and published results | 3:40–6:50 |
| Kỳ | Slides 7–10: protocol, quality, where ColPali wins, costs | 6:50–11:40 |
| Nhi | Slides 11–12: failure cases, limits and conclusion | 11:40–14:00 |

**Kỳ covers four content slides, more than any other speaker, and has the
longest turn at about five minutes.** Speaking order: Lạc → Thịnh → Duyên →
Kỳ → Nhi. Duyên now also presents the paper's results on slide 6, because the
ablation follows directly from the method.

Use the embedded page examples during the talk (slides 9 and 11). The separate
demo video is available for the demo or Q&A; playing it in full would exceed
this schedule unless other material is cut.

## Lạc — opening, slides 1–2

*Title page; then move to slide 1.*

Hello everyone. We’re Stack Overflow, and today we’re presenting ColPali, a
method for finding relevant document pages directly from their images.

*Slide 1; point to the highlighted chart.*

Imagine searching an energy report for the hour when electricity generation
was highest. The answer might be the peak of a chart. A search system that
only reads extracted text may find the chart labels, but lose the relationship
between the values and the hours. This figure from the paper shows ColPali
attending to the chart region for the query word “hour”.

That is our starting point: **a page contains more than words**. Tables,
figures and layout can all help us decide whether a page answers a question.
The task here is to retrieve that page. Generating the final answer would be
a separate step.

*Slide 2.*

The paper makes two main contributions. First, ViDoRe provides a benchmark
for page retrieval across different topics, document types and languages.
Second, ColPali represents page images using multiple vectors, then matches
those vectors against the query. The authors trained it on about 119,000
English query–page pairs.

They claim three things: better retrieval quality, fast queries and fast
indexing compared with text pipelines. Duyên will show their numbers.

We tested a released checkpoint against OCR and BM25 on four English tasks.
Our question was: what retrieval quality and resource trade-offs do we observe?

Thịnh will explain the text baseline first.

## Thịnh — slide 3

Thanks, Lạc. Before comparing the systems, let’s look at what the text
pipeline has to do.

We start with a page image and use Tesseract OCR to turn it into text. BM25
then scores that text against the query. Roughly speaking, it rewards
matching words, gives more weight to informative terms, and adjusts for
repeated words and document length.

For example, a rare technical name shared by the query and a page can be a
strong signal. That makes BM25 a useful baseline, especially for text-heavy
pages. But **it can only search the text that survives extraction**. If OCR
misses a table heading, BM25 never gets to use that heading.

We tested two versions. The first treats each whole page as one document.
The second splits the same OCR text into smaller paragraph-based chunks.
Each chunk gets a score, and the page receives its highest chunk score.
Chunking can let one relevant paragraph stand out, but it can also separate
related evidence, so we need to measure whether it actually helps.

There are also neural alternatives. A dense bi-encoder compresses each text
chunk into one vector. A cross-encoder reads the query and candidate together,
which allows closer comparison but requires more work per candidate.

ColPali keeps multiple vectors and delays their detailed comparison until
search time. It also reads the page image directly. Our baseline is simpler
than the paper’s layout-aware pipeline, so this comparison measures the
complete systems we implemented.

Duyên will show how the image approach works.

## Duyên — slides 4–6

*Slide 4; point to the offline row, then the online row.*

ColPali separates the work into two stages.

Offline, each page image is cut into 1,024 patches by a vision encoder, then
passed through a language model, using the PaliGemma backbone. A projection
produces vectors with 128 dimensions. In this setup, a page has 1,030 vectors,
mostly corresponding to image patches. We compute and store them once.

Online, we encode only the text query and compare its vectors with the stored
page vectors. We don’t run the page images through the model again for each search.

**Keeping separate page vectors is the key idea.** Different parts of a
query can match different parts of a page, rather than relying on one
compressed representation of everything.

*Slide 5; point to the equation, then the toy table.*

The scoring operation is called MaxSim. For each query vector, find its
highest similarity with any vector on the page. Then add those best matches
together. That gives the page score.

In our toy example, the query has two vectors. Page A matches both strongly,
so its score is one plus one: two. Page B matches each only partly, so its
score is 0.7 plus 0.7: 1.4. A ranks higher. These are illustrative numbers,
not outputs from the trained model.

*Pause for a few seconds so the audience can compare the rows.*

During training, the authors encourage the correct page to score above the
hardest wrong page in the same batch. They train LoRA adapters and the
projection while keeping the vision encoder frozen. Our group uses an existing
checkpoint for inference; we don’t train it.

*Slide 6; point to the table, then to the indexing line under the figure.*

So what did the paper find? Across its ten tasks, ColPali averaged an nDCG at
five of **81.3, compared with 65.5 for OCR and BM25**. We’ll explain the
metric in a moment.

The table shows where the gain comes from. A plain image model, SigLIP, scores
51.4. Fine-tuning it gives 58.6. Feeding the image through the language model
but keeping one vector gives about the same, 58.8. **The big jump, to 81.3,
comes from keeping many vectors and using late interaction.**

It is also faster to index. The paper’s text pipeline needs 7.22 seconds per
page for layout detection, OCR and captioning; ColPali needs 0.39. The cost is
storage, 257.5 kilobytes per page, and about 30 milliseconds to encode a query.

Kỳ will now explain how we tested these claims ourselves.

## Kỳ — slides 7–10

*Slide 7. Start around 6:50; move to slide 8 around 8:00.*

Thanks, Duyên. Now let’s see what happens when we apply the method to our
fixed evaluation setting.

We used four English ViDoRe tasks: Energy, Government reports, Healthcare
and AI. Each has 100 queries searching all of its roughly 970 pages, the same
setting as the paper. Each task has its own candidate pool; an Energy query
does not search Healthcare pages.

We started with a smaller pilot: 25 queries and 100 pages. It was too easy.
ColPali found every page in its top five, and the difference between the
systems rested on just two queries. With the full pool, picking a page at
random lands in the top five only about 0.5% of the time.

Our main metric is nDCG at five. It rewards putting the labelled page near
the top: first place gets full credit, lower places get less, and anything
outside the top five gets zero. Recall at five simply checks whether that
page appears anywhere in the first five results.

*Pause briefly before changing to the results slide.*

*Slide 8; point to the macro row, then the paper column. About 1 minute 30 seconds.*

The headline result is **96.3 for ColPali, versus 88.5 for whole-page BM25
and 87.7 for chunked BM25**, on a zero-to-100 scale. The gain over whole-page
BM25 is 7.8 points, with a paired confidence interval from 5.2 to 10.4.

Now compare with the paper on the same four tasks. The paper’s gap is 6.1
points; ours is 7.8, so **the result points in the same direction**. Our BM25
scores 88.5 against the paper’s 87.5, so the gap is not caused by a weak
baseline.

On AI alone, the difference is too uncertain to claim a clear advantage.
Simple chunking also did not improve BM25 overall, and it was worse on AI.
Our paragraph chunks are simpler than the paper’s layout-aware pipeline, so
that result should not be treated as a test of every chunking strategy.

*Slide 9; point to the first and last rows of the table, then to the page image.*

So where does ColPali win? We split the 400 queries by how much OCR text
their correct page has. **On pages with the least text, ColPali gains 17
points; on the densest pages, only 2**, and BM25 wins almost half of the
queries where the two systems differ.

This Government page is an example. Its title is stylised white text on a
picture, and OCR extracted nothing. BM25 ranked it 960th; ColPali ranked it
first. A chart about hourly generation and a hospital flowchart show the same
pattern.

But on dense running text, BM25 can win. For an AI query about representing
mental objects, BM25 ranked the correct page first and ColPali eighth.
Dense text with matching query terms can still favour a lexical system.

*Slide 10; point to each row of the table.*

What does the quality cost? We reran both systems in one session per task.
ColPali indexed pages in about 0.34 to 0.37 seconds, while OCR plus BM25
took 0.84 to 0.98 seconds. That matches the paper’s message that skipping OCR
speeds up indexing, although our GPU and CPU timings are not a
hardware-controlled comparison.

Queries are the other way round: about 35 milliseconds for ColPali against
4 for BM25. ColPali’s embeddings use 257.5 kibibytes per page, 53 to 69 times
the BM25 index. The paper suggests pooling similar patch vectors, which removes
two thirds of the vectors while keeping about 98% of the quality. We did not
test that.

Nhi will close with what these results support and where they stop.

## Nhi — slides 11–12

*Slide 11; point to the page number at the bottom, then to the sideways table.*

Averages don’t tell us everything, so let’s look at a failure. This is the
original page, as both systems saw it: the page number is upright, but the
table is printed sideways. The query asks about the greenhouse gases in this
table.

BM25 ranks the correct page 894th, while ColPali ranks it 52nd. ColPali is
closer, but **both miss the top five**. Garbled OCR and small rotated text
suggest difficulties; they don’t prove the cause.

Our scope also limits the claims. We cover four English tasks with generated
questions, and no academic or French tasks. Each query has one labelled source
page, which means another useful page can still count as a miss. And our
systems are not exactly the paper’s: a different OCR pipeline, a later
checkpoint, and a different GPU.

ColPali also needs about 7 gigabytes of GPU memory while indexing. New paired
reruns improve our execution records, but they don’t recover every detail of
the historical runs.

*Slide 12.*

To conclude: the paper reports a large gain over OCR and BM25, and faster
indexing. **Our experiment supports that direction** on four tasks: ColPali
reached 96.3 against 88.5.

The benefit is largest on pages whose evidence OCR cannot read, such as
charts, diagrams and image-only pages. On dense text, BM25 remains competitive.
And the gain costs slower queries, a GPU and a much larger index.

The next experiments would be stronger OCR, pooling the page vectors to
reduce storage, and testing larger or multilingual collections. Those are
proposals, not improvements we have already demonstrated.

Thank you. We’re happy to take questions.

*Move to the references slide for Q&A; no need to read it aloud.*

## Rehearsal cues

Keep handoffs to one sentence. Thịnh presents slide 3, then Duyên explains
the architecture, MaxSim and the paper's results on slides 4–6. Kỳ takes over
at slide 7 around 6:50, reaches the results on slide 8 around 8:00, the text
breakdown on slide 9 around 9:30 and costs on slide 10 around 10:40. Nhi begins
slide 11 around 11:40 and closes around 14:00.

Pause at the MaxSim toy table, the ablation table, the macro-average row and
the two page images. If running late, shorten the dense/cross-encoder paragraph
on slide 3, the pilot paragraph on slide 7 and the pooling sentence on slide 10.
Keep the main finding, the paper comparison, the text-density pattern, the AI
caveat, the resource trade-off and the scope limits. The schedule excludes the
separate video and Q&A; confirm it with a spoken rehearsal.
