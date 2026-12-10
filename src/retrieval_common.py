"""Shared plumbing for the RE-05 runners (BM25 and ColPali).

Everything that must be *identical* for both systems lives here: loading the frozen manifest,
fetching the pinned page images and verifying their hashes, producing full rankings with the
protocol's tie-breaking rule, timing helpers and run-metadata output.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "docs" / "results"
MANIFEST_PATH = RESULTS_DIR / "evaluation_manifest.json"
SUBSETS = ("smoke", "reduced", "full", "paper_energy")   # subsets of the Energy manifest
TASK_MANIFEST_DIR = RESULTS_DIR / "manifests"
#: ViDoRe practical tasks run in the paper-aligned setting (amendment 1.2.0). Energy lives in the main manifest.
PAPER_TASKS = ("energy", "government_reports", "healthcare_industry", "artificial_intelligence")


def resolve_task(task, mode="paper"):
    """``(manifest_path, subset)`` for a task; mode ``paper`` = all queries x all pages, ``smoke`` = pipeline check."""
    if task not in PAPER_TASKS:
        raise ValueError(f"unknown task {task!r}; choose from {PAPER_TASKS}")
    if mode not in ("paper", "smoke"):
        raise ValueError("mode must be 'paper' or 'smoke'")
    if task == "energy":
        return MANIFEST_PATH, {"paper": "paper_energy", "smoke": "smoke"}[mode]
    return TASK_MANIFEST_DIR / f"{task}_manifest.json", f"{mode}_{task}"


def ocr_cache_name(manifest, default="ocr_text_tesseract.json"):
    """One OCR cache file per task manifest (the Energy manifest keeps the original name)."""
    task = manifest.get("task_id")
    return default if not task else default.replace(".json", f"_{task}.json")


# ------------------------------------------------------------------------------ manifest
def load_manifest(path=MANIFEST_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def select_subset(manifest, name):
    """Return ``(queries, pages)`` of a pre-registered subset, in manifest order."""
    if name not in manifest["subsets"]:
        raise ValueError(f"unknown subset {name!r}; choose from {sorted(manifest['subsets'])}")
    sub = manifest["subsets"][name]
    qids, pids = set(sub["query_ids"]), set(sub["page_ids"])
    queries = [q for q in manifest["queries"] if q["query_id"] in qids]
    pages = [p for p in manifest["candidate_pool"] if p["page_id"] in pids]
    if len(queries) != sub["n_queries"] or len(pages) != sub["n_pages"]:
        raise ValueError(f"subset {name!r} does not match the manifest counts")
    return queries, pages


def qrels_for(manifest, queries):
    return {q["query_id"]: manifest["qrels"][q["query_id"]] for q in queries}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------- images
def init_network():
    """Use the operating system's certificate store if ``truststore`` is installed.

    Fixes ``CERTIFICATE_VERIFY_FAILED`` behind corporate proxies / antivirus HTTPS inspection,
    where Python's bundled CA list does not contain the intercepting certificate.
    """
    try:
        import truststore

        truststore.inject_into_ssl()
        return True
    except Exception:
        return False


def fetch_parquet(manifest):
    """Download the pinned parquet file (exact revision) and verify its SHA-256."""
    init_network()
    from huggingface_hub import hf_hub_download

    d = manifest["dataset"]
    path = hf_hub_download(d["hf_repo"], d["file"], repo_type=d["hf_repo_type"], revision=d["revision"])
    digest = sha256_file(path)
    if digest != d["file_sha256"]:
        raise RuntimeError(f"parquet SHA-256 mismatch: {digest} != {d['file_sha256']}")
    return path


def load_page_bytes(manifest, pages, parquet_path=None):
    """Return ``{page_id: encoded image bytes}``; every image is checked against its manifest hash.

    Encoded bytes are ~0.3 MB per page; decoded RGB pages are ~11 MB, so 977 pages would need ~11 GB.
    """
    import pyarrow.parquet as pq

    parquet_path = parquet_path or fetch_parquet(manifest)
    column = pq.ParquetFile(parquet_path).read(columns=["image"]).column("image")
    raw_by_id = {}
    for p in pages:
        raw = column[p["parquet_row"]].as_py()["bytes"]
        digest = hashlib.sha256(raw).hexdigest()
        if digest != p["image_sha256"]:
            raise RuntimeError(f"image hash mismatch for {p['page_id']}: {digest}")
        raw_by_id[p["page_id"]] = raw
    return raw_by_id


def decode_image(raw):
    import io

    from PIL import Image

    return Image.open(io.BytesIO(raw)).convert("RGB")


def load_page_images(manifest, pages, parquet_path=None):
    """Return ``{page_id: PIL.Image (RGB)}`` (all decoded, see ``load_page_bytes`` for the memory cost)."""
    return {pid: decode_image(raw) for pid, raw in load_page_bytes(manifest, pages, parquet_path).items()}


# ------------------------------------------------------------------------------ rankings
def rank_pages(scores):
    """Protocol ranking convention: score descending, ties broken by page_id ascending.

    ``scores`` maps ``page_id -> float``. NaN scores are rejected (invalid run).
    """
    for pid, s in scores.items():
        if s is None or (isinstance(s, float) and math.isnan(s)):
            raise ValueError(f"NaN/None score for page {pid}")
    return sorted(((pid, float(s)) for pid, s in scores.items()), key=lambda t: (-t[1], t[0]))


def rankings_to_json(rankings):
    return {qid: [{"page_id": pid, "score": s} for pid, s in ranked] for qid, ranked in rankings.items()}


def validate_rankings(rankings, queries, pages):
    """Every query must rank every pool page exactly once (protocol: complete rankings)."""
    pool = sorted(p["page_id"] for p in pages)
    for q in queries:
        got = sorted(pid for pid, _ in rankings[q["query_id"]])
        if got != pool:
            raise ValueError(f"ranking for {q['query_id']} is not the complete pool")


def gold_ranks(rankings, qrels):
    """1-based rank of the gold page per query."""
    ranks = {}
    for qid, ranked in rankings.items():
        gold = next(iter(qrels[qid]))
        ranks[qid] = 1 + [pid for pid, _ in ranked].index(gold)
    return ranks


def tie_stats(rankings, qrels):
    """How many queries have the gold page tied (exactly equal score) with another page."""
    tied = []
    for qid, ranked in rankings.items():
        gold = next(iter(qrels[qid]))
        gold_score = dict(ranked)[gold]
        if sum(1 for _, s in ranked if s == gold_score) > 1:
            tied.append(qid)
    return {"queries_with_gold_tied": len(tied), "query_ids": tied}


def quick_metrics(rankings, qrels, k=5):
    """nDCG@k / Recall@k for a *sanity check only*. The official implementation is RE-06's."""
    ranks = gold_ranks(rankings, qrels)
    n = len(ranks)
    ndcg = sum(1 / math.log2(r + 1) for r in ranks.values() if r <= k) / n
    recall = sum(1 for r in ranks.values() if r <= k) / n
    return {f"ndcg@{k}": round(ndcg, 4), f"recall@{k}": round(recall, 4), "n_queries": n}


# ------------------------------------------------------------------------------- timing
def cuda_sync(device=None):
    try:
        import torch

        if torch.cuda.is_available() and device not in (None, "cpu"):
            torch.cuda.synchronize(device)
    except Exception:
        pass


class Timer:
    """Wall-clock timer that synchronizes CUDA before reading the clock (protocol rule)."""

    def __init__(self, device=None):
        self.device, self.seconds = device, 0.0

    def __enter__(self):
        cuda_sync(self.device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        cuda_sync(self.device)
        self.seconds = time.perf_counter() - self._t0
        return False


def reset_peak_memory(device):
    try:
        import torch

        if device not in (None, "cpu") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
    except Exception:
        pass


def read_peak_memory(device):
    try:
        import torch

        if device not in (None, "cpu") and torch.cuda.is_available():
            gib = 1024 ** 3
            return {"max_allocated_gib": round(torch.cuda.max_memory_allocated(device) / gib, 3),
                    "max_reserved_gib": round(torch.cuda.max_memory_reserved(device) / gib, 3)}
    except Exception:
        pass
    return None


def summarize(values):
    """Mean / std / median / p95 / min / max / n of a list of seconds."""
    v = sorted(values)
    if not v:
        return None
    p95 = v[min(len(v) - 1, math.ceil(0.95 * len(v)) - 1)]
    return {"n": len(v), "mean": statistics.fmean(v), "std": statistics.pstdev(v) if len(v) > 1 else 0.0,
            "median": statistics.median(v), "p95": p95, "min": v[0], "max": v[-1]}


# ------------------------------------------------------------------------------ outputs
def result_paths(system, subset, out_dir=None):
    """Protocol file names; non-full subsets get a suffix so they never overwrite official files."""
    out = Path(out_dir) if out_dir else RESULTS_DIR
    suffix = "" if subset == "full" else f"_{subset}"
    return {
        "rankings": out / f"rankings_{system}{suffix}.json",
        "metadata": out / f"run_metadata_{system}{suffix}.json",
        "log": out / "logs" / f"{system}{suffix}_run.txt",   # not .log: the repo .gitignore ignores *.log
    }


def rel_path(path):
    """Repo-relative POSIX path for metadata (no machine-specific absolute paths)."""
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(path).name


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def setup_logger(log_path, name):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False          # avoid duplicate lines through the root logger
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(log_path, mode="w", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def git_state():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "docs/results"],
                                    cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip())
        return {"commit": sha, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def run_header(system, subset, manifest, profile, run_class, deviations, notebook_version=None):
    """Fields common to both systems' run metadata."""
    sub = manifest["subsets"][subset]
    return {
        "system": system,
        "subset": subset,
        "n_queries": sub["n_queries"],
        "n_pages": sub["n_pages"],
        "run_class": run_class,
        "deviations_from_protocol": deviations,
        "started_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "notebook_version": notebook_version,
        "git": git_state(),
        "manifest": {"version": manifest["manifest_version"], "dataset_revision": manifest["dataset"]["revision"],
                     "dataset_file_sha256": manifest["dataset"]["file_sha256"],
                     "seed": manifest["sampling"]["seed"]},
        "environment": profile,
    }
