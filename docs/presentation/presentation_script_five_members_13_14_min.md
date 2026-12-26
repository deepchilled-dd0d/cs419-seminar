# Presentation script — 13–14 minutes, five speakers

Expanded from the original five-member script. This is a separate version;
`presentation_script.md` remains the two-speaker version. Q&A is separate.
Aim for about **115–120 spoken words per minute**, with short pauses at the
equation, results table and page example. The target is about 13 minutes
30 seconds including handoffs; confirm the timing in a spoken rehearsal.

“Slide 1” means the content slide numbered 1 in its title; the title page is
separate. Italic text gives stage directions. Bold phrases mark the key ideas.

| Speaker | Content | Target |
| --- | --- | --- |
| Lạc | Title and slides 1–2: problem and contributions | 0:00–2:05 |
| Thịnh | Slide 3: retrieval background and BM25 | 2:05–4:35 |
| Duyên | Slides 4–5: architecture and MaxSim | 4:35–7:00 |
| Kỳ | Slides 6–8: evaluation, results and retrieval example | 7:00–11:00 |
| Nhi | Slides 9–10: limits and conclusion | 11:00–13:30 |

**Kỳ covers three content slides, more than any other speaker, and has the
longest turn at about four minutes.** Speaking order: Lạc → Thịnh → Duyên →
Kỳ → Nhi. Thịnh takes the baseline slide so everyone still has a clear role.

Use the embedded page example during the talk. The separate 2:05 demo video
is available for the demo or Q&A; playing it in full would exceed this schedule
unless other material is cut.

## Lạc — opening, slides 1–2

*Title page; then move to slide 1.*

Hello everyone. We’re Stack Overflow, and today we’re presenting ColPali, a
method for finding relevant document pages directly from their images.

Imagine searching an energy report for the hour when electricity generation
was highest. The answer might be the peak of a chart. A search system that
only reads extracted text may find the chart labels, but lose the relationship
between the values and the hours. By the time retrieval starts, useful
information may already be missing.

That is our starting point: **a page contains more than words**. Tables,
figures and layout can all help us decide whether a page answers a question.
The task here is to retrieve that page. Generating the final answer would be
a separate step.

*Slide 2.*

The paper makes two main contributions. First, ViDoRe provides a benchmark
for page retrieval across different topics, document types and languages.
Second, ColPali represents page images using multiple vectors, then matches
those vectors against the query.

Across the paper’s ten tasks, ColPali achieved an average nDCG at five of
81.3, compared with 65.5 for its OCR and BM25 baseline. We’ll explain that
metric shortly.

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
The idea is that a relevant paragraph should still stand out inside a long page.

For instance, a page may discuss several topics, but only one paragraph contains
the query terms. Chunking gives that paragraph its own score. However, it can
also separate related evidence, so we need to measure whether it actually helps.

There are also neural alternatives. A dense bi-encoder compresses each text
chunk into one vector. A cross-encoder reads the query and candidate together,
which allows closer comparison but requires more work per candidate.

ColPali keeps multiple vectors and delays their detailed comparison until
search time. It also reads the page image directly. Our baseline is simpler
than the paper’s layout-aware pipeline, so this comparison measures the
complete systems we implemented.

Duyên will show how the image approach works.

## Duyên — slides 4–5

*Slide 4; point to the offline and online paths.*

ColPali separates the work into two stages.

Offline, each page image passes through a vision encoder and a language
model, using the PaliGemma backbone. A projection produces vectors with
128 dimensions. In this setup, a page has 1,030 vectors, mostly corresponding
to image patches. We compute and store them once.

Online, we encode the text query and compare its vectors with the stored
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

The cost of keeping these separate matches is that we store many vectors
and compare more of them during search. That is why the method’s retrieval
quality and its resource use need to be considered together.

During training, the authors encourage the correct page to score above the
hardest wrong page in the same batch. They train LoRA adapters and the
projection while keeping the vision encoder frozen.

Our group uses an existing checkpoint for inference; we don’t train it.
Kỳ will now explain how we evaluated it.

## Kỳ — slides 6–8

*Slide 6. Start around 7:00; move to slide 7 around 8:20.*

Thanks, Duyên. Now let’s see what happens when we apply that method to our
fixed evaluation setting.

We used four English ViDoRe tasks: Energy, Government reports, Healthcare
and AI. Each has 100 queries searching roughly 970 pages. All systems rank
the same candidates against the same labels.

That gives 400 queries in total. Each task has its own candidate pool; an
Energy query does not search Healthcare pages. We save complete rankings,
so the results can be checked later without rerunning the models.

Our main metric is nDCG at five. It rewards putting the labelled page near
the top: first place gets full credit, lower places get less, and anything
outside the top five gets zero. Recall at five simply checks whether that
page appears anywhere in the first five results.

*Pause briefly before changing to the results slide.*

*Slide 7; point to the macro row. Spend about 1 minute 50 seconds here.*

The headline result is **96.3 for ColPali, versus 88.5 for whole-page BM25
and 87.7 for chunked BM25**, on a zero-to-100 scale. The gain over whole-page
BM25 is 7.8 points, with a paired confidence interval from 5.2 to 10.4.
But on AI alone, the difference is too uncertain to claim a clear advantage.

The macro average gives each task equal weight. Our paired comparison uses
the same queries for both systems, so the interval describes uncertainty in
their difference. It does not establish the same gain on a new collection.
Simple chunking also did not improve BM25 overall. Our paragraph chunks
are simpler than the paper’s layout-aware pipeline, so that result should
not be treated as a test of every chunking strategy.

ColPali queries took about 34 to 37 milliseconds, and its embeddings used
257.5 kibibytes per page. BM25 queries were faster. The GPU image pipeline
also indexed faster than CPU OCR in the measured deployments; that is not
a comparison on identical processing hardware.

Newer paired runs put both systems in the same session for each task, with
clean source records. They measured about 0.34 to 0.37 seconds per page for
ColPali encoding and 0.84 to 0.98 seconds for OCR plus BM25 indexing. The
CPU/GPU difference still matters when interpreting those numbers.

*Slide 8; point to the rotated table. Aim to reach this slide around 10:10.*

Here’s a useful failure. The query asks about greenhouse gases in this table.
BM25 ranks the correct page 894th, while ColPali ranks it 52nd. ColPali is
closer, but **both miss the top five**. Garbled OCR and small rotated text
suggest difficulties; they don’t prove the cause.

This is why we inspect examples as well as averages: getting closer to the
correct page is still a failure when the application only keeps five results.
The earlier pilot used a smaller pool and different ranks, so we keep that
setting separate from the full-pool example shown here.

Nhi will close with what these results support and where they stop.

## Nhi — slides 9–10

*Slide 9.*

That example matters because the average score doesn’t tell us everything.

There are cases where the visual approach helps a lot. For one Government
query, the correct page produced no OCR text. BM25 ranked it 960th, while
ColPali ranked it first. But we also found an AI example where BM25 ranked
the correct page first and ColPali put it eighth. Dense text with matching
query terms can still favour a lexical system.

So **the benefit depends on the pages and the queries**. Our evaluation
covers four English tasks with generated questions. Each query has one
labelled source page, which means another useful page can still count as a miss.
We cannot extend these findings to every language or a much larger collection.

Storage is another practical limit. ColPali’s embeddings were about 53 to
69 times larger than the BM25 representation. New paired reruns improve
our execution records, but they don’t recover every detail of the historical runs.

*Slide 10.*

Our conclusion is that direct image retrieval worked well in this setting.
ColPali had the strongest average retrieval quality, while BM25 remained
competitive on AI and used less storage and query time.

The next experiments would be stronger OCR, pooling the page vectors to
reduce storage, and testing larger or multilingual collections. Those are
proposals, not improvements we have already demonstrated.

The main takeaway is that preserving visual information can improve page
retrieval, but the quality gain comes with resource costs we need to measure.

Thank you. We’re happy to take questions.

*Move to the references slide for Q&A; no need to read it aloud.*

## Rehearsal cues

Keep handoffs to one sentence. Thịnh presents slide 3, then Duyên explains
the architecture and MaxSim on slides 4–5. Kỳ takes over at slide 6 around
7:00, covers results on slide 7 around 8:20, and reaches the example on slide
8 around 10:10. Nhi begins slide 9 around 11:00 and closes around 13:30.

Kỳ now has more slides, rather than a longer explanation of just the baseline.
Pause at the MaxSim toy table, macro-average row and rotated page. If running
late, shorten the chunking example and paired-timing details. Keep the main
finding, AI caveat, resource trade-off and scope limitations. The schedule
excludes the separate video and Q&A; confirm it with a spoken rehearsal.
