"""Build paper-aligned manifests for further ViDoRe practical tasks (protocol amendment 1.2.0).

Each task gets ``docs/results/manifests/<task>_manifest.json`` with the same schema as the Energy manifest:
every query row of the pinned test split, ranked over every unique page of that split (the ColPali paper's
setting: 100 queries, 1000 pages per task), plus a small ``smoke_<task>`` subset for pipeline checks.
Energy itself stays in ``docs/results/evaluation_manifest.json`` (subset ``paper_energy``).

Deterministic: re-running with the same pinned files reproduces the manifests byte for byte (no timestamps).

    python src/build_task_manifest.py                     # all tasks (downloads ~1 GB once into the HF cache)
    python src/build_task_manifest.py --task government_reports --parquet <local copy>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "docs" / "results" / "manifests"
FILENAME = "data/test-00000-of-00001.parquet"
SEED = 419
SMOKE_QUERIES, SMOKE_DISTRACTORS = 3, 7

#: Pinned on 11/12/2026 from the Hugging Face API (dataset sha) and the downloaded file (sha256).
TASKS = {
    "government_reports": {
        "hf_repo": "vidore/syntheticDocQA_government_reports_test",
        "revision": "91cf66572d89c9cccac0661de227acaf04b44f64",
        "file_sha256": "2e17b2fbadba82f5ae8e4ea2defb51b119250e8a6e82d8bf39006667256039d2",
        "prefix": "gov", "topic": "government reports", "paper_column": "Gov.",
    },
    "healthcare_industry": {
        "hf_repo": "vidore/syntheticDocQA_healthcare_industry_test",
        "revision": "d973f3da3e60c8eaf566efa2f7d2a1515cba40ed",
        "file_sha256": "1a584eddf008ad2730d03920628e90f92188b1791ea57ec71de17a501963b117",
        "prefix": "hc", "topic": "healthcare industry", "paper_column": "Health.",
    },
    "artificial_intelligence": {
        "hf_repo": "vidore/syntheticDocQA_artificial_intelligence_test",
        "revision": "5694fec64c57f7380f918435f9234b96d817b82a",
        "file_sha256": "af23787f71e0128709053f29fde93047c9810940e2876f3095e89aff9f5ac24b",
        "prefix": "ai", "topic": "artificial intelligence", "paper_column": "AI",
    },
}

PAGE_RE = re.compile(r"/(?P<doc>[0-9a-f-]{36})\.pdf/page_(?P<page>\d+)\.jpg$")
#: Wording that refers to something the retriever cannot see ("the table", "these models"). Automatic and
#: deliberately broad: it only marks queries for error analysis, it never removes them.
CONTEXT_CUE_RE = re.compile(r"\b(?:the|this) (?:table|passage|page|text|document|figure|chart|graph|image|diagram|slide)\b"
                            r"|\bthese\b", re.IGNORECASE)


def page_id_of(image_filename):
    m = PAGE_RE.search(image_filename)
    if not m:
        raise ValueError(f"unexpected image_filename: {image_filename}")
    return f"{m['doc']}_p{int(m['page']):04d}", m["doc"], int(m["page"])


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(task, parquet_path=None):
    spec = TASKS[task]
    import pyarrow.parquet as pq

    if parquet_path is None:
        try:
            import truststore

            truststore.inject_into_ssl()
        except Exception:
            pass
        from huggingface_hub import hf_hub_download

        parquet_path = hf_hub_download(spec["hf_repo"], FILENAME, repo_type="dataset", revision=spec["revision"])
    digest = sha256_file(parquet_path)
    if digest != spec["file_sha256"]:
        raise SystemExit(f"{task}: parquet sha256 mismatch: {digest} != {spec['file_sha256']}")
    rows = pq.ParquetFile(parquet_path).read().to_pylist()

    pages, queries = {}, []
    for row_index, r in enumerate(rows):
        pid, doc, page_no = page_id_of(r["image_filename"])
        if int(r["page"]) != page_no:
            raise SystemExit(f"{task}: page column disagrees with filename at row {row_index}")
        sha = hashlib.sha256(r["image"]["bytes"]).hexdigest()
        p = pages.setdefault(pid, {"page_id": pid, "source_pdf": doc, "page_number": page_no,
                                   "image_filename": r["image_filename"], "image_sha256": sha, "parquet_rows": []})
        if p["image_sha256"] != sha:
            raise SystemExit(f"{task}: same page_id with different bytes: {pid}")
        p["parquet_rows"].append(row_index)
        if r["query"] is not None:
            queries.append({"query": r["query"], "answer": r["answer"], "gold_page_id": pid, "parquet_row": row_index})

    queries.sort(key=lambda q: (q["gold_page_id"], q["query"]))
    if len({q["query"] for q in queries}) != len(queries):
        raise SystemExit(f"{task}: duplicate query text")
    out_queries = []
    for i, q in enumerate(queries, 1):
        out_queries.append({"query_id": f"{spec['prefix']}{i:03d}", "query": q["query"], "gold_page_id": q["gold_page_id"],
                            "answer": q["answer"], "parquet_row": q["parquet_row"],
                            "flags": ["context_cue"] if CONTEXT_CUE_RE.search(q["query"]) else []})
    sha_count = {}
    for p in pages.values():
        sha_count[p["image_sha256"]] = sha_count.get(p["image_sha256"], 0) + 1
    pool = [{"page_id": pid, "role": "paper_pool", "source_pdf": p["source_pdf"], "page_number": p["page_number"],
             "image_filename": p["image_filename"], "image_sha256": p["image_sha256"], "parquet_row": p["parquet_rows"][0]}
            for pid, p in sorted(pages.items())]

    # smoke subset: 3 seeded queries + 7 seeded non-gold pages (pipeline check only)
    rng = random.Random(f"{SEED}:{task}:smoke")
    smoke_q = sorted(rng.sample(out_queries, SMOKE_QUERIES), key=lambda q: q["query_id"])
    gold_pages = {q["gold_page_id"] for q in out_queries}
    smoke_gold = sorted({q["gold_page_id"] for q in smoke_q})
    smoke_dis = sorted(rng.sample(sorted(set(pages) - gold_pages), SMOKE_DISTRACTORS))
    query_pages = [q["gold_page_id"] for q in out_queries]
    stats = {
        "parquet_rows": len(rows), "rows_with_query": len(queries), "unique_pages": len(pages),
        "unique_pages_with_query": len(gold_pages),
        "pages_with_more_than_one_query": sum(1 for pid in gold_pages if query_pages.count(pid) > 1),
        "unique_source_pdfs": len({p["source_pdf"] for p in pages.values()}),
        "pages_sharing_identical_image_bytes": sum(1 for p in pages.values() if sha_count[p["image_sha256"]] > 1),
        "queries_with_context_cue": sum(1 for q in out_queries if q["flags"]),
    }
    manifest = {
        "manifest_version": "1.2.0",
        "task": "RE-04 amendment 1.2.0",
        "task_id": task,
        "dataset": {
            "hf_repo": spec["hf_repo"], "hf_repo_type": "dataset", "revision": spec["revision"], "file": FILENAME,
            "file_sha256": spec["file_sha256"], "license": "mit",
            "vidore_task": f"syntheticDocQA_{task} (ViDoRe practical task, topic: {spec['topic']})",
            "paper_reference": f"ColPali (arXiv:2407.01449v6), Sec. 3.1 / Table 1: 1000 pages, 100 queries; Table 2 column '{spec['paper_column']}'",
            "full_set_statistics": stats,
        },
        "sampling": {
            "seed": SEED, "procedure": [
                "paper_<task>: every query row of the split (query IDs in (gold_page_id, query) order), ranked over every unique page.",
                "smoke_<task>: 3 queries and 7 non-gold pages drawn with random.Random('419:<task>:smoke'); pipeline check only.",
                "Flag 'context_cue': automatic regex on the query wording (see src/build_task_manifest.py); analysis only."],
            "generator": "src/build_task_manifest.py",
        },
        "relevance": {"type": "binary", "gold_pages_per_query": 1, "relevant_gain": 1,
                      "source": "ViDoRe construction: each query was generated from, and validated against, exactly one page.",
                      "unjudged_pages": "treated as not relevant"},
        "metrics": {"primary": "nDCG@5", "secondary": "Recall@5", "k": 5,
                    "ranking_ties": "sort by score descending, ties broken by page_id ascending",
                    "reference_values_rank_to_ndcg5": {"1": 1.0, "2": round(1 / math.log2(3), 6), "3": 0.5,
                                                       "4": round(1 / math.log2(5), 6), "5": round(1 / math.log2(6), 6), ">=6": 0.0}},
        "queries": out_queries,
        "qrels": {q["query_id"]: {q["gold_page_id"]: 1} for q in out_queries},
        "subsets": {
            f"smoke_{task}": {"purpose": "pipeline check only; never reported as a result",
                              "query_ids": [q["query_id"] for q in smoke_q], "n_queries": len(smoke_q),
                              "page_ids": sorted(set(smoke_gold) | set(smoke_dis)), "n_pages": len(set(smoke_gold) | set(smoke_dis))},
            f"paper_{task}": {"purpose": "paper-aligned setting: all queries over all unique pages of the test split",
                              "query_ids": [q["query_id"] for q in out_queries], "n_queries": len(out_queries),
                              "page_ids": sorted(pages), "n_pages": len(pages)},
        },
        "candidate_pool": pool,
    }
    out = OUT_DIR / f"{task}_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(REPO_ROOT)}: {len(out_queries)} queries, {len(pages)} pages; {json.dumps(stats)}")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", choices=sorted(TASKS), action="append", help="default: all tasks")
    ap.add_argument("--parquet", help="local copy of the pinned parquet file (only with a single --task)")
    a = ap.parse_args(argv)
    tasks = a.task or sorted(TASKS)
    if a.parquet and len(tasks) != 1:
        ap.error("--parquet needs exactly one --task")
    for t in tasks:
        build(t, a.parquet)


if __name__ == "__main__":
    main()
