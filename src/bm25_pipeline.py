"""System A of the RE-05 comparison: OCR of every page image, then Okapi BM25.

One OCR pass feeds two retrieval variants that are scored side by side:

* ``bm25``       -- the protocol's baseline: the whole page is one BM25 document (no chunking).
* ``bm25_chunk`` -- closer to the paper's text pipeline (Sec. 3.2): the page is cut into paragraph-aligned
  chunks of at most ``MAX_CHUNK_CHARS`` characters, every chunk is a BM25 document, and the page score is
  the **max over the page's chunk scores** (the paper's max-pooling; ~2.1 chunks per page there).

Both use lower-cased alphanumeric tokens, no stemming or stop-word removal, ``BM25Okapi`` with k1=1.5 and
b=0.75. A page with fewer than 20 tokens is logged as an extraction failure but stays in the pool.
Pinned here by RE-05: OCR engine = Tesseract (LSTM engine, automatic page segmentation, English).
"""
from __future__ import annotations

import importlib.metadata as importlib_metadata
import os
import pickle
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hardware
import retrieval_common as rc

TESSERACT_CONFIG = "--oem 1 --psm 3"
OCR_LANG = "eng"
MIN_TOKENS = 20                      # fewer extracted tokens = extraction failure
BM25_K1, BM25_B, BM25_EPSILON = 1.5, 0.75, 0.25
TOKEN_RE = re.compile(r"[^\W_]+")    # alphanumeric runs, unicode aware, underscores excluded
WARMUP_PAGES, WARMUP_QUERIES, QUERY_PASSES = 4, 3, 5
CACHE_NAME = "ocr_text_tesseract.json"
#: Chunk budget. Fixed in advance from OCR text length only (no relevance labels): 1200 characters gives about
#: 2 chunks per page on this data, like the paper's ~2.1 (Sec. 5.2, footnote 13). Never tuned on query results.
MAX_CHUNK_CHARS = 1200
PAPER_CHUNKS_PER_PAGE = 2.1
#: System names of the two variants (they also name the result files).
VARIANTS = {"page": "bm25", "chunk": "bm25_chunk"}


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


# ----------------------------------------------------------------------------------- OCR
def find_tesseract():
    """Locate the Tesseract executable (env ``TESSERACT_CMD``, PATH, then usual install paths)."""
    env = os.environ.get("TESSERACT_CMD")
    if env and Path(env).exists():
        return env
    found = shutil.which("tesseract")
    if found:
        return found
    for p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
              "/usr/bin/tesseract", "/usr/local/bin/tesseract"):
        if Path(p).exists():
            return p
    raise RuntimeError("Tesseract not found. Kaggle/Colab: `apt-get install -y tesseract-ocr`; Windows: install it "
                       "and/or set the TESSERACT_CMD environment variable to tesseract.exe.")


def tesseract_version(cmd):
    out = subprocess.run([cmd, "--version"], capture_output=True, text=True, check=True)
    return (out.stdout or out.stderr).splitlines()[0].strip()


def ocr_page(image, cmd):
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = cmd
    return pytesseract.image_to_string(image, lang=OCR_LANG, config=TESSERACT_CONFIG)


def default_ocr_workers():
    return max(1, min(os.cpu_count() or 1, 8))


def _load_cache(path, header):
    path = Path(path)
    if not path.exists():
        return {"header": header, "pages": {}}
    import json

    cache = json.loads(path.read_text(encoding="utf-8"))
    if cache.get("header") != header:      # different engine/version/config: do not reuse
        return {"header": header, "pages": {}}
    return cache


def run_ocr(pages, raw_by_id, cmd, cache_path, force=False, workers=1, log=print):
    """OCR every page, reusing a valid cache.

    With ``workers > 1`` the pages are processed by that many Tesseract processes at once, each limited to
    one thread (``OMP_THREAD_LIMIT=1``); ``seconds`` per page is then the latency of one single-threaded
    call under that load, and ``wall_seconds`` is the elapsed time of the whole pass. JPEG decoding is
    outside the timed call. Returns ``(texts, latencies, wall_seconds, cache_hits, header)``; times only
    cover pages that were actually OCR'd in this run, never cached ones.
    """
    header = {"engine": tesseract_version(cmd), "config": TESSERACT_CONFIG, "lang": OCR_LANG}
    cache = _load_cache(cache_path, header)
    todo = [p for p in pages if force or cache["pages"].get(p["page_id"], {}).get("image_sha256") != p["image_sha256"]]
    hits = len(pages) - len(todo)
    previous_omp = os.environ.get("OMP_THREAD_LIMIT")
    if workers > 1:
        os.environ["OMP_THREAD_LIMIT"] = "1"
    try:
        for p in todo[:WARMUP_PAGES]:          # warm-up: result and time discarded (protocol)
            ocr_page(rc.decode_image(raw_by_id[p["page_id"]]), cmd)

        def work(p):
            image = rc.decode_image(raw_by_id[p["page_id"]])
            with rc.Timer() as t:
                text = ocr_page(image, cmd)
            return p, text, t.seconds

        fresh, results = [], []
        wall_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for done, (p, text, seconds) in enumerate(pool.map(work, todo), 1):
                pid = p["page_id"]
                cache["pages"][pid] = {"image_sha256": p["image_sha256"], "text": text,
                                       "n_tokens": len(tokenize(text)), "seconds": round(seconds, 3)}
                fresh.append(seconds)
                if done % 25 == 0 or done == len(todo):
                    log(f"OCR {done}/{len(todo)} pages, {time.perf_counter() - wall_start:.0f}s elapsed")
        wall = time.perf_counter() - wall_start if todo else 0.0
    finally:
        if previous_omp is None:
            os.environ.pop("OMP_THREAD_LIMIT", None)
        else:
            os.environ["OMP_THREAD_LIMIT"] = previous_omp
    rc.write_json(cache_path, {"header": header, "pages": dict(sorted(cache["pages"].items()))})
    texts = {p["page_id"]: cache["pages"][p["page_id"]]["text"] for p in pages}
    return texts, fresh, wall, hits, header


# ------------------------------------------------------------------------------- chunking
def split_paragraphs(text):
    """Tesseract separates blocks / paragraphs of its text output by blank lines."""
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def make_chunks(text, max_chars=MAX_CHUNK_CHARS):
    """Greedy, paragraph-aligned chunks of at most ``max_chars`` (a longer paragraph is its own chunk).

    A page without any text yields one empty chunk so that it stays in the pool with score 0.
    """
    chunks, current, size = [], [], 0
    for par in split_paragraphs(text):
        if current and size + len(par) > max_chars:
            chunks.append("\n\n".join(current))
            current, size = [], 0
        current.append(par)
        size += len(par) + 2
    if current:
        chunks.append("\n\n".join(current))
    return chunks or [""]


# --------------------------------------------------------------------------------- BM25
class Index:
    """Okapi BM25 over *units* (whole pages, or chunks); a page scores the max over its own units."""

    def __init__(self, units_by_page, page_ids):
        import numpy as np
        from rank_bm25 import BM25Okapi

        self.page_ids = list(page_ids)
        self.tokenized, starts = [], []
        for pid in self.page_ids:
            starts.append(len(self.tokenized))
            self.tokenized.extend(tokenize(unit) for unit in units_by_page[pid])
        self.starts = np.asarray(starts)
        self.bm25 = BM25Okapi(self.tokenized, k1=BM25_K1, b=BM25_B, epsilon=BM25_EPSILON)

    def rank(self, query_text):
        import numpy as np

        scores = np.maximum.reduceat(np.asarray(self.bm25.get_scores(tokenize(query_text))), self.starts)
        return rc.rank_pages({pid: float(x) for pid, x in zip(self.page_ids, scores)})


def negative_idf_terms(tokenized_docs):
    """Terms occurring in more than half of the units (raw Okapi idf < 0; rank_bm25 floors these)."""
    from collections import Counter

    df = Counter(t for doc in tokenized_docs for t in set(doc))
    return sum(1 for n in df.values() if 2 * n > len(tokenized_docs))


def _evaluate_variant(name, units_by_page, page_ids, queries, pages, index_reps, log):
    """Build the index (timed, repeated) and rank every query (timed, 5 passes); returns a result dict."""
    build_times, index = [], None
    for _ in range(max(1, index_reps)):
        with rc.Timer() as t:
            index = Index(units_by_page, page_ids)
        build_times.append(t.seconds)
    for q in queries[:WARMUP_QUERIES]:
        index.rank(q["query"])
    latencies, rankings = [], None
    for _ in range(QUERY_PASSES):
        current = {}
        for q in queries:
            with rc.Timer() as t:
                ranked = index.rank(q["query"])
            latencies.append(t.seconds)
            current[q["query_id"]] = ranked
        if rankings is not None and current != rankings:
            raise RuntimeError("non-deterministic BM25 ranking between passes")
        rankings = current
    rc.validate_rankings(rankings, queries, pages)
    log(f"{name}: {len(index.tokenized)} BM25 documents over {len(page_ids)} pages")
    return {"index": index, "build_times": build_times, "latencies": latencies, "rankings": rankings}


def run(subset="full", out_dir=None, index_reps=3, force_ocr=False, notebook_version=None,
        manifest_path=rc.MANIFEST_PATH, parquet_path=None, ocr_workers=None, variants=("page", "chunk"),
        session_id=None):
    started_utc, git = rc.utc_now(), rc.git_state()   # before any output is written (git dirty = code state)
    hardware.choose_hf_home(needed_gib=1.0)      # dataset file is 274 MB; before any Hugging Face import
    log_paths = rc.result_paths("bm25", subset, out_dir)
    log = rc.setup_logger(log_paths["log"], "bm25").info
    manifest = rc.load_manifest(manifest_path)
    queries, pages = rc.select_subset(manifest, subset)
    qrels = rc.qrels_for(manifest, queries)
    profile = hardware.detect_environment()
    workers = ocr_workers or default_ocr_workers()
    log(f"BM25 run: subset={subset} ({len(queries)} queries, {len(pages)} pages) on {profile['platform']}; "
        f"variants {[VARIANTS[v] for v in variants]}; OCR workers {workers}")

    log("loading pinned page images (hash-checked)...")
    raw_by_id = rc.load_page_bytes(manifest, pages, parquet_path)
    page_ids = [p["page_id"] for p in pages]

    cmd = find_tesseract()
    cache_path = (Path(out_dir) if out_dir else rc.RESULTS_DIR) / rc.ocr_cache_name(manifest, CACHE_NAME)
    texts, fresh, ocr_wall, hits, header = run_ocr(pages, raw_by_id, cmd, cache_path, force=force_ocr,
                                                   workers=workers, log=log)
    log(f"OCR done: {len(fresh)} fresh pages in {ocr_wall:.0f}s, {hits} from cache ({header['engine']})")
    page_tokens = {pid: len(tokenize(texts[pid])) for pid in page_ids}
    failures = [{"page_id": pid, "n_tokens": n} for pid, n in page_tokens.items() if n < MIN_TOKENS]
    if failures:
        log(f"extraction failures (<{MIN_TOKENS} tokens): {len(failures)}")

    chunks_by_page = {pid: make_chunks(texts[pid]) for pid in page_ids}
    n_chunks = [len(c) for c in chunks_by_page.values()]
    chunking = {"max_chars": MAX_CHUNK_CHARS, "unit": "paragraph-aligned greedy chunks (paragraphs = blank-line "
                "separated blocks of the Tesseract output)", "page_score": "max over the page's chunk scores",
                "total_chunks": sum(n_chunks), "chunks_per_page_mean": sum(n_chunks) / len(n_chunks),
                "chunks_per_page_max": max(n_chunks), "paper_chunks_per_page": PAPER_CHUNKS_PER_PAGE}
    log(f"chunking: {chunking['chunks_per_page_mean']:.2f} chunks/page (paper: {PAPER_CHUNKS_PER_PAGE})")
    units = {"page": {pid: [texts[pid]] for pid in page_ids}, "chunk": chunks_by_page}

    n = len(pages)
    fresh_total = sum(fresh)
    ocr_meta = {"engine": header["engine"], "pytesseract": _ver("pytesseract"), "config": TESSERACT_CONFIG,
                "lang": OCR_LANG, "workers": workers, "fresh_pages": len(fresh), "cache_hit_pages": hits,
                "cache_file": rc.rel_path(cache_path), "min_tokens_for_success": MIN_TOKENS,
                "extraction_failures": failures}
    deviations = [] if hardware.is_official_subset(subset) else [
        f"subset '{subset}' instead of the full subset; must be labelled as such"]
    if workers > 1:
        deviations.append(f"{workers} OCR workers, each Tesseract limited to one thread: per-page OCR time is a "
                          "single-thread latency under parallel load; indexing time is OCR wall time / pages")
    metas = {}
    for key in variants:
        name = VARIANTS[key]
        res = _evaluate_variant(name, units[key], page_ids, queries, pages, index_reps, log)
        paths = rc.result_paths(name, subset, out_dir)
        rankings, bm25 = res["rankings"], res["index"].bm25
        rankings_sha256 = rc.write_json(paths["rankings"], rc.rankings_to_json(rankings))
        meta = rc.run_header(name, subset, manifest, profile,
                             run_class="official" if hardware.is_official_subset(subset) else f"dev_{subset}",
                             deviations=deviations, notebook_version=notebook_version, session_id=session_id,
                             started_utc=started_utc, git=git)
        meta.update({
            "ocr": ocr_meta,
            "bm25": {"library": "rank_bm25", "version": _ver("rank_bm25"), "class": "BM25Okapi", "k1": BM25_K1,
                     "b": BM25_B, "epsilon": BM25_EPSILON, "tokenizer": TOKEN_RE.pattern + " on lower-cased text",
                     "unit": "whole page" if key == "page" else f"chunk (<= {MAX_CHUNK_CHARS} chars), page = max over chunks",
                     "corpus_size": bm25.corpus_size, "average_idf": bm25.average_idf,
                     "terms_with_negative_raw_idf": negative_idf_terms(res["index"].tokenized),
                     "negative_idf_handling": "rank_bm25 replaces idf<0 by epsilon * average_idf"},
            "chunking": chunking if key == "chunk" else None,
            "timing": {
                "indexing": {
                    "ocr_seconds_total": fresh_total if fresh else None,
                    "ocr_wall_seconds": ocr_wall if fresh else None,
                    "ocr_workers": workers,
                    "ocr_seconds_per_page": rc.summarize(fresh),
                    "ocr_wall_seconds_per_page": (ocr_wall / len(fresh)) if fresh else None,
                    "ocr_repetitions": 1,
                    "ocr_timing_valid": hits == 0,
                    "tokenize_and_build_seconds": rc.summarize(res["build_times"]),
                    "tokenize_and_build_repetitions": len(res["build_times"]),
                    "per_page_seconds_total": ((ocr_wall + rc.summarize(res["build_times"])["mean"]) / n)
                    if hits == 0 else None,
                    "boundary": "encoded page bytes -> decode (untimed) -> OCR text -> tokens -> BM25 index; OCR is shared "
                                "by both BM25 variants (model/data loading excluded)",
                },
                "query": {"n_measurements": len(res["latencies"]), "passes": QUERY_PASSES, "batch_size": 1,
                          "seconds": rc.summarize(res["latencies"]),
                          "boundary": "query string -> complete ranking of the pool (tokenize + score + page max + sort)"},
                "device": "cpu",
            },
            "index_size_bytes": {"ocr_text_utf8": sum(len(texts[pid].encode("utf-8")) for pid in page_ids),
                                 "bm25_pickle": len(pickle.dumps(bm25))},
            "ties": rc.tie_stats(rankings, qrels),
            "gold_ranks": rc.gold_ranks(rankings, qrels),
            "sanity_metrics_not_official": rc.quick_metrics(rankings, qrels),
            "outputs": {"rankings": rc.rel_path(paths["rankings"]), "log": rc.rel_path(log_paths["log"]),
                        "rankings_sha256": rankings_sha256},
        })
        rc.write_json(paths["metadata"], meta)
        log(f"{name}: sanity only (official metric = RE-06): {meta['sanity_metrics_not_official']}")
        log(f"wrote {paths['rankings']} and {paths['metadata']}")
        metas[name] = meta
    return metas


def _ver(name):
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None
