"""System A of the RE-05 comparison: OCR of every page image, then page-level Okapi BM25.

Frozen choices (docs/summary/evaluation_protocol.tex, Sec. "Systems under test"):
the whole page is one BM25 document (no chunking), lower-cased alphanumeric tokens, no stemming
or stop-word removal, ``BM25Okapi`` with k1=1.5 and b=0.75. A page with fewer than 20 tokens is
logged as an extraction failure but stays in the pool.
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


def _load_cache(path, header):
    path = Path(path)
    if not path.exists():
        return {"header": header, "pages": {}}
    import json

    cache = json.loads(path.read_text(encoding="utf-8"))
    if cache.get("header") != header:      # different engine/version/config: do not reuse
        return {"header": header, "pages": {}}
    return cache


def run_ocr(pages, images, cmd, cache_path, force=False, log=print):
    """OCR every page (sequentially, so per-page times are meaningful), reusing a valid cache.

    Returns ``(texts, fresh_seconds, cache_hits, header)``; ``fresh_seconds`` only covers pages that were
    actually OCR'd in this run, never cached ones.
    """
    header = {"engine": tesseract_version(cmd), "config": TESSERACT_CONFIG, "lang": OCR_LANG}
    cache = _load_cache(cache_path, header)
    texts, fresh_seconds, hits = {}, [], 0
    todo = [p for p in pages if force or cache["pages"].get(p["page_id"], {}).get("image_sha256") != p["image_sha256"]]
    for p in todo[:WARMUP_PAGES]:          # warm-up: result and time discarded (protocol)
        ocr_page(images[p["page_id"]], cmd)
    for i, p in enumerate(pages, 1):
        pid = p["page_id"]
        entry = cache["pages"].get(pid)
        if not force and entry and entry["image_sha256"] == p["image_sha256"]:
            texts[pid] = entry["text"]
            hits += 1
            continue
        with rc.Timer() as t:
            text = ocr_page(images[pid], cmd)
        texts[pid] = text
        fresh_seconds.append(t.seconds)
        cache["pages"][pid] = {"image_sha256": p["image_sha256"], "text": text, "n_tokens": len(tokenize(text)),
                               "seconds": round(t.seconds, 3)}
        log(f"OCR {i}/{len(pages)} {pid[:8]}..{pid[-5:]} {t.seconds:.1f}s {cache['pages'][pid]['n_tokens']} tokens")
    rc.write_json(cache_path, {"header": header, "pages": dict(sorted(cache["pages"].items()))})
    return texts, fresh_seconds, hits, header


# --------------------------------------------------------------------------------- BM25
def build_index(tokenized_docs):
    from rank_bm25 import BM25Okapi

    return BM25Okapi(tokenized_docs, k1=BM25_K1, b=BM25_B, epsilon=BM25_EPSILON)


def negative_idf_terms(tokenized_docs):
    """Terms occurring in more than half of the pages (raw Okapi idf < 0; rank_bm25 floors these)."""
    from collections import Counter

    df = Counter(t for doc in tokenized_docs for t in set(doc))
    return sum(1 for n in df.values() if 2 * n > len(tokenized_docs))


def score_query(bm25, page_ids, query_text):
    scores = bm25.get_scores(tokenize(query_text))
    return rc.rank_pages({pid: float(s) for pid, s in zip(page_ids, scores)})


def run(subset="full", out_dir=None, index_reps=3, force_ocr=False, notebook_version=None,
        manifest_path=rc.MANIFEST_PATH, parquet_path=None, session_id=None):
    started_utc, git = rc.utc_now(), rc.git_state()
    hardware.choose_hf_home(needed_gib=1.0)      # dataset file is 274 MB; before any Hugging Face import
    paths = rc.result_paths("bm25", subset, out_dir)
    log = rc.setup_logger(paths["log"], "bm25").info
    manifest = rc.load_manifest(manifest_path)
    queries, pages = rc.select_subset(manifest, subset)
    qrels = rc.qrels_for(manifest, queries)
    profile = hardware.detect_environment()
    log(f"BM25 run: subset={subset} ({len(queries)} queries, {len(pages)} pages) on {profile['platform']}")

    log("loading pinned page images (hash-checked)...")
    images = rc.load_page_images(manifest, pages, parquet_path)
    page_ids = [p["page_id"] for p in pages]

    cmd = find_tesseract()
    cache_path = (Path(out_dir) if out_dir else rc.RESULTS_DIR) / CACHE_NAME
    texts, fresh, hits, header = run_ocr(pages, images, cmd, cache_path, force=force_ocr, log=log)
    log(f"OCR done: {len(fresh)} fresh pages, {hits} from cache ({header['engine']})")

    # ---- indexing: tokenize + build, repeated; OCR is measured once (protocol allows this)
    build_times, bm25, tokenized = [], None, None
    for _ in range(max(1, index_reps)):
        with rc.Timer() as t:
            tokenized = [tokenize(texts[pid]) for pid in page_ids]
            bm25 = build_index(tokenized)
        build_times.append(t.seconds)
    n_tokens = {pid: len(tok) for pid, tok in zip(page_ids, tokenized)}
    failures = [{"page_id": pid, "n_tokens": n} for pid, n in n_tokens.items() if n < MIN_TOKENS]
    if failures:
        log(f"extraction failures (<{MIN_TOKENS} tokens): {len(failures)}")

    # ---- querying: warm-up, then QUERY_PASSES passes over the queries, batch size 1
    for q in queries[:WARMUP_QUERIES]:
        score_query(bm25, page_ids, q["query"])
    latencies, rankings = [], None
    for _ in range(QUERY_PASSES):
        current = {}
        for q in queries:
            with rc.Timer() as t:
                ranked = score_query(bm25, page_ids, q["query"])
            latencies.append(t.seconds)
            current[q["query_id"]] = ranked
        if rankings is not None and current != rankings:
            raise RuntimeError("non-deterministic BM25 ranking between passes")
        rankings = current
    rc.validate_rankings(rankings, queries, pages)

    # ---- outputs
    rankings_sha256 = rc.write_json(paths["rankings"], rc.rankings_to_json(rankings))
    ocr_text_bytes = sum(len(texts[pid].encode("utf-8")) for pid in page_ids)
    n = len(pages)
    fresh_total = sum(fresh)
    n_docs = bm25.corpus_size
    meta = rc.run_header("bm25", subset, manifest, profile,
                         run_class="official" if subset == "full" else f"dev_{subset}",
                         deviations=([] if subset == "full" else [f"subset '{subset}' instead of 'full'; must be labelled as such"]),
                         notebook_version=notebook_version, session_id=session_id,
                         started_utc=started_utc, git=git)
    meta.update({
        "ocr": {"engine": header["engine"], "pytesseract": _ver("pytesseract"), "config": TESSERACT_CONFIG,
                "lang": OCR_LANG, "sequential": True, "fresh_pages": len(fresh), "cache_hit_pages": hits,
                "cache_file": rc.rel_path(cache_path), "min_tokens_for_success": MIN_TOKENS,
                "extraction_failures": failures},
        "bm25": {"library": "rank_bm25", "version": _ver("rank_bm25"), "class": "BM25Okapi", "k1": BM25_K1,
                 "b": BM25_B, "epsilon": BM25_EPSILON, "tokenizer": TOKEN_RE.pattern + " on lower-cased text",
                 "unit": "whole page", "corpus_size": n_docs, "average_idf": bm25.average_idf,
                 "terms_with_negative_raw_idf": negative_idf_terms(tokenized),
                 "negative_idf_handling": "rank_bm25 replaces idf<0 by epsilon * average_idf"},
        "timing": {
            "indexing": {
                "ocr_seconds_total": fresh_total if fresh else None,
                "ocr_seconds_per_page": rc.summarize(fresh),
                "ocr_repetitions": 1,
                "ocr_timing_valid": hits == 0,
                "tokenize_and_build_seconds": rc.summarize(build_times),
                "tokenize_and_build_repetitions": len(build_times),
                 "per_page_seconds_total": ((fresh_total + rc.summarize(build_times)["mean"]) / n)
                 if hits == 0 else None,
                "boundary": "page images in memory -> OCR text -> tokens -> BM25 index (model/data loading excluded)",
            },
            "query": {"n_measurements": len(latencies), "passes": QUERY_PASSES, "batch_size": 1,
                      "seconds": rc.summarize(latencies),
                      "boundary": "query string -> complete ranking of the pool (tokenize + score + sort)"},
            "device": "cpu",
        },
        "index_size_bytes": {"ocr_text_utf8": ocr_text_bytes, "bm25_pickle": len(pickle.dumps(bm25))},
        "ties": rc.tie_stats(rankings, qrels),
        "gold_ranks": rc.gold_ranks(rankings, qrels),
        "sanity_metrics_not_official": rc.quick_metrics(rankings, qrels),
        "outputs": {"rankings": rc.rel_path(paths["rankings"]), "log": rc.rel_path(paths["log"]),
                    "rankings_sha256": rankings_sha256},
    })
    rc.write_json(paths["metadata"], meta)
    log(f"sanity only (official metric = RE-06): {meta['sanity_metrics_not_official']}")
    log(f"wrote {paths['rankings']} and {paths['metadata']}")
    return meta


def _ver(name):
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None
