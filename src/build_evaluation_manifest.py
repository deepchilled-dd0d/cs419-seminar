"""Build docs/results/evaluation_manifest.json (task RE-04).

Deterministically samples the fixed evaluation subset from one ViDoRe test set
pinned to an exact Hugging Face revision. Re-running with the same revision and
seed must reproduce the committed manifest byte for byte (it has no timestamps).

Version 1.1.0 adds the subset ``paper_energy`` (all 100 queries over all unique pages, the
setting of the ColPali paper, Sec. 3.1 / Table 1) next to the original 25-query subsets.
Nothing that existed in 1.0.0 was changed; entries were only appended.

Usage:
    python src/build_evaluation_manifest.py [--parquet PATH] [--out PATH]

Without --parquet the pinned file is downloaded (~274 MB) through huggingface_hub.
Requires: pyarrow, huggingface_hub.
"""
import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

REPO_ID = "vidore/syntheticDocQA_energy_test"
REVISION = "a2f2f358463b03b84506849460ab5094a358526c"
FILENAME = "data/test-00000-of-00001.parquet"
EXPECTED_SHA256 = "2b690d4b00123ca92700c84ef6ac091f4f10473b3b90c5551e0ad897db98d7cd"

SEED = 419
N_QUERIES = 25
N_DISTRACTORS = 75

# Manual visual annotation of the 25 gold pages (one reviewer, from downscaled
# page images; to be double-checked by the team). Keyed by page_id: (primary
# stratum, extra tags). Strata: text | table_chart_figure | layout_heavy.
# Annotation does NOT influence sampling; it is only used to stratify analysis.
MODALITY_TAGS = {
    "1da66e0e-0228-4095-b05a-ab0acc86ca16_p0005": ("table_chart_figure", ["chart", "text"]),  # q001
    "1da66e0e-0228-4095-b05a-ab0acc86ca16_p0021": ("table_chart_figure", ["chart"]),  # q002
    "1fb1a5b4-dc92-4b2c-a492-e645d641bd2b_p0174": ("text", ["slide"]),  # q003
    "3068874d-45a3-4f21-8ec2-b8de94e780b8_p0028": ("text", []),  # q004
    "3a80a33b-462a-47e3-876a-c4b0cc2540cf_p0025": ("layout_heavy", ["multi_column", "callout_box"]),  # q005
    "3a80a33b-462a-47e3-876a-c4b0cc2540cf_p0102": ("layout_heavy", ["multi_column", "sidebar"]),  # q006
    "4e0978ef-c1c9-4887-a451-31f9ad2b5002_p0017": ("table_chart_figure", ["chart", "table", "text"]),  # q007
    "5a89ed07-8780-4ad6-8f4b-a43daac513b7_p0187": ("table_chart_figure", ["table", "rotated_page"]),  # q008
    "5b202385-dd1f-456d-a7dd-401fe78f2856_p0072": ("text", []),  # q009
    "5d10e46d-8edc-4262-8c17-0975016325ff_p0025": ("text", ["figure_caption_only"]),  # q010
    "64043de5-2d0a-4526-92bd-8ee909e65f14_p0070": ("table_chart_figure", ["chart", "text"]),  # q011
    "64043de5-2d0a-4526-92bd-8ee909e65f14_p0097": ("layout_heavy", ["tabular_list", "no_ruling_lines"]),  # q012
    "685e37cf-4fe0-427b-999e-2f49eed68230_p0003": ("text", ["headings"]),  # q013
    "6ccb1888-e525-45b1-9802-10d473b8f622_p0116": ("text", ["equation"]),  # q014
    "771e78a5-d823-4dfc-8dcc-abff6c1819b3_p0029": ("table_chart_figure", ["figure", "chart", "text"]),  # q015
    "771e78a5-d823-4dfc-8dcc-abff6c1819b3_p0088": ("text", ["headings"]),  # q016
    "798b1fe8-a6a7-4275-856e-f7ad6b2a066e_p0028": ("text", ["headings", "bullets"]),  # q017
    "798b1fe8-a6a7-4275-856e-f7ad6b2a066e_p0110": ("table_chart_figure", ["table"]),  # q018
    "9707cd2d-3e02-4a48-a5b5-b31040517606_p0199": ("table_chart_figure", ["table"]),  # q019
    "ac6c6d88-1148-440f-a28a-29dab2703d76_p0116": ("table_chart_figure", ["table"]),  # q020
    "ac6c6d88-1148-440f-a28a-29dab2703d76_p0196": ("table_chart_figure", ["table"]),  # q021
    "cb517aa5-4764-4807-a557-c4c544ea6793_p0200": ("text", ["scan_degraded", "monospace"]),  # q022
    "cb7262a4-1e99-42c6-8213-75fecbf7f98a_p0040": ("text", []),  # q023
    "d674bc51-708b-4305-a4f4-4ead6f6ed842_p0810": ("layout_heavy", ["form"]),  # q024
    "d674bc51-708b-4305-a4f4-4ead6f6ed842_p0882": ("layout_heavy", ["form", "web_printout", "table"]),  # q025
}

# Queries whose wording depends on context that a retriever cannot see.
CONTEXT_DEPENDENT = {"q008", "q009"}

PAGE_RE = re.compile(r"energy_test/(?P<doc>[0-9a-f-]{36})\.pdf/page_(?P<page>\d+)\.jpg$")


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", help="local copy of the pinned parquet file")
    ap.add_argument("--out", default="docs/results/evaluation_manifest.json")
    args = ap.parse_args()

    import pyarrow.parquet as pq

    path = args.parquet
    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(REPO_ID, FILENAME, repo_type="dataset", revision=REVISION)
    digest = sha256_file(path)
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"parquet sha256 mismatch: {digest} != {EXPECTED_SHA256}")

    table = pq.ParquetFile(path).read()
    rows = table.to_pylist()

    # One record per unique page; remember every parquet row it appears in.
    pages = {}
    queries = []
    for row_index, r in enumerate(rows):
        pid, doc, page_no = page_id_of(r["image_filename"])
        if int(r["page"]) != page_no:
            raise SystemExit(f"page column disagrees with filename at row {row_index}")
        sha = hashlib.sha256(r["image"]["bytes"]).hexdigest()
        p = pages.setdefault(
            pid,
            {"page_id": pid, "source_pdf": doc, "page_number": page_no,
             "image_filename": r["image_filename"], "image_sha256": sha,
             "parquet_rows": []},
        )
        if p["image_sha256"] != sha:
            raise SystemExit(f"same page_id with different bytes: {pid}")
        p["parquet_rows"].append(row_index)
        if r["query"] is not None:
            queries.append({"query": r["query"], "answer": r["answer"],
                            "gold_page_id": pid, "parquet_row": row_index})

    # --- sample queries: canonical order, seeded shuffle, one query per gold page
    queries.sort(key=lambda q: (q["gold_page_id"], q["query"]))
    rng_q = random.Random(f"{SEED}:queries")
    shuffled = queries[:]
    rng_q.shuffle(shuffled)
    chosen, used_pages = [], set()
    for q in shuffled:
        if q["gold_page_id"] in used_pages:
            continue
        chosen.append(q)
        used_pages.add(q["gold_page_id"])
        if len(chosen) == N_QUERIES:
            break
    chosen.sort(key=lambda q: (q["gold_page_id"], q["query"]))
    for i, q in enumerate(chosen, 1):
        q["query_id"] = f"q{i:03d}"

    # --- sample distractors: pages with no query anywhere and unique image bytes
    gold_sha = {pages[pid]["image_sha256"] for pid in used_pages}
    query_pages = {q["gold_page_id"] for q in queries}
    sha_count = {}
    for p in pages.values():
        sha_count[p["image_sha256"]] = sha_count.get(p["image_sha256"], 0) + 1
    eligible = sorted(
        pid for pid, p in pages.items()
        if pid not in query_pages
        and p["image_sha256"] not in gold_sha
        and sha_count[p["image_sha256"]] == 1
    )
    rng_d = random.Random(f"{SEED}:distractors")
    drawn = rng_d.sample(eligible, N_DISTRACTORS)  # draw order = nesting order
    draw_rank = {pid: i for i, pid in enumerate(drawn, 1)}
    distractors = sorted(drawn)

    if set(MODALITY_TAGS) != used_pages:
        raise SystemExit("MODALITY_TAGS keys do not match the sampled gold pages; re-annotate")
    pool_ids = sorted(used_pages | set(distractors))
    pool = []
    for pid in pool_ids:
        p = pages[pid]
        role = "gold" if pid in used_pages else "distractor"
        entry = {"page_id": pid, "role": role, "source_pdf": p["source_pdf"],
                 "page_number": p["page_number"], "image_filename": p["image_filename"],
                 "image_sha256": p["image_sha256"], "parquet_row": p["parquet_rows"][0]}
        if role == "gold":
            entry["primary_modality"], entry["modality_tags"] = MODALITY_TAGS[pid]
        else:
            entry["draw_rank"] = draw_rank[pid]
        pool.append(entry)

    # Pre-registered fallback subsets (nested: smoke < reduced < full). Distractors
    # are taken in draw order so shrinking the pool never needs a new random draw.
    def subset(query_ids, n_distractors, purpose):
        gold = sorted(q["gold_page_id"] for q in chosen if q["query_id"] in query_ids)
        dis = sorted(p for p, r in draw_rank.items() if r <= n_distractors)
        return {"purpose": purpose, "query_ids": sorted(query_ids), "n_queries": len(query_ids),
                "page_ids": sorted(gold + dis), "n_pages": len(gold) + len(dis)}

    first_per_stratum = {}
    for q in chosen:  # chosen is sorted by query_id order
        first_per_stratum.setdefault(MODALITY_TAGS[q["gold_page_id"]][0], q["query_id"])
    subsets = {
        "smoke": subset(set(first_per_stratum.values()), 7,
                        "pipeline check only (first query of each stratum + 7 distractors); never reported as a result"),
        "reduced": subset({q["query_id"] for q in chosen}, 25,
                          "fallback if the full pool cannot be run (all queries, 25 distractors); must be labelled as reduced"),
        "full": subset({q["query_id"] for q in chosen}, N_DISTRACTORS, "primary evaluation"),
    }

    stats = {
        "parquet_rows": len(rows),
        "rows_with_query": len(queries),
        "unique_pages": len(pages),
        "unique_pages_with_query": len(query_pages),
        "pages_with_more_than_one_query": sum(
            1 for pid in query_pages if sum(q["gold_page_id"] == pid for q in queries) > 1),
        "unique_source_pdfs": len({p["source_pdf"] for p in pages.values()}),
        "eligible_distractors": len(eligible),
    }

    # --- paper_energy (manifest 1.1.0): every query row, every unique page of the test set.
    # Appended after the original entries so that all 1.0.0 content stays untouched.
    all_queries = sorted(queries, key=lambda q: (q["gold_page_id"], q["query"]))
    context_rows = {q["parquet_row"] for q in chosen if q["query_id"] in CONTEXT_DEPENDENT}
    paper_queries = []
    for i, q in enumerate(all_queries, 1):
        paper_queries.append({
            "query_id": f"pe{i:03d}", "query": q["query"], "gold_page_id": q["gold_page_id"],
            "answer": q["answer"], "parquet_row": q["parquet_row"],
            "flags": ["context_dependent"] if q["parquet_row"] in context_rows else []})
    original_pool_size = len(pool)
    in_pool = set(pool_ids)
    for pid in sorted(pages):
        if pid in in_pool:
            continue
        p = pages[pid]
        pool.append({"page_id": pid, "role": "paper_pool", "source_pdf": p["source_pdf"],
                     "page_number": p["page_number"], "image_filename": p["image_filename"],
                     "image_sha256": p["image_sha256"], "parquet_row": p["parquet_rows"][0]})
    subsets["paper_energy"] = {
        "purpose": "paper-aligned setting: all 100 queries ranked over all 977 unique pages of the test split "
                   "(ColPali paper Sec. 3.1, Table 1); primary evaluation of manifest 1.1.0",
        "query_ids": sorted(q["query_id"] for q in paper_queries), "n_queries": len(paper_queries),
        "page_ids": sorted(pages), "n_pages": len(pages)}
    stats["pages_sharing_identical_image_bytes"] = sum(1 for p in pages.values() if sha_count[p["image_sha256"]] > 1)

    manifest = {
        "manifest_version": "1.1.0",
        "task": "RE-04",
        "dataset": {
            "hf_repo": REPO_ID, "hf_repo_type": "dataset", "revision": REVISION,
            "file": FILENAME, "file_sha256": EXPECTED_SHA256, "license": "mit",
            "vidore_task": "syntheticDocQA_energy (ViDoRe practical task, topic: energy)",
            "paper_reference": "ColPali (arXiv:2407.01449v6), Sec. 3.1 / Table 1: 1000 pages, 100 queries",
            "full_set_statistics": stats,
        },
        "sampling": {
            "seed": SEED, "rng": "python random.Random(str seed), see build script",
            "query_stream": f"{SEED}:queries", "distractor_stream": f"{SEED}:distractors",
            "n_queries": N_QUERIES, "n_gold_pages": len(used_pages),
            "n_distractors": N_DISTRACTORS, "pool_size": original_pool_size,
            "procedure": [
                "Collect the rows that carry a query; sort by (gold_page_id, query).",
                "Shuffle with the query stream; accept queries in order, skipping any whose gold page was already accepted, until n_queries are accepted.",
                "Eligible distractors: unique pages that have no query anywhere in the full set and whose image bytes occur exactly once in the full set and differ from every gold page.",
                "Draw n_distractors eligible pages without replacement with the distractor stream.",
                "Candidate pool = gold pages + distractors, sorted by page_id.",
            ],
            "generator": "src/build_evaluation_manifest.py",
        },
        "relevance": {
            "type": "binary", "gold_pages_per_query": 1, "relevant_gain": 1,
            "source": "ViDoRe construction: each query was generated from, and validated against, exactly one page.",
            "unjudged_pages": "treated as not relevant",
        },
        "metrics": {
            "primary": "nDCG@5", "secondary": "Recall@5", "k": 5,
            "ndcg_gain": "binary; DCG@k = sum_{i<=k} rel_i / log2(i+1)",
            "ndcg_ideal": "IDCG@k = 1 (one relevant page per query)",
            "recall": "Recall@5 = 1 if the gold page is in the top 5 else 0 (equals Success@5 with one gold page)",
            "aggregation": "arithmetic mean over queries; also report per-query values",
            "ranking_ties": "sort by score descending, ties broken by page_id ascending",
            "ranking_depth": "full ranking of all pool pages saved per query",
            "reference_values_rank_to_ndcg5": {
                "1": 1.0, "2": round(1 / math.log2(3), 6), "3": 0.5,
                "4": round(1 / math.log2(5), 6), "5": round(1 / math.log2(6), 6), ">=6": 0.0,
            },
        },
        "timing_protocol": {
            "see": "docs/summary/evaluation_protocol.tex, Sec. Timing and resources",
            "warmup": {"indexing_pages": 4, "queries": 3, "discarded": True},
            "repetitions": {"indexing": 3, "queries": 5},
            "statistic": "mean and std of per-run means; also report median",
            "query_unit": "single query, batch size 1",
            "device_sync": "torch.cuda.synchronize() before each timer read",
            "to_record": ["gpu_name", "vram_gb", "driver", "cuda", "torch", "transformers",
                          "dtype", "batch_size", "kaggle_notebook_version", "python"],
        },
        "systems": {
            "bm25": {"status": "to be pinned in RE-05", "page_text": "OCR of the page image (no text layer exists)",
                     "ocr_engine": None, "k1": 1.5, "b": 0.75, "package": None},
            "colpali": {"status": "to be pinned in RE-05", "checkpoint": None,
                        "checkpoint_revision": None, "dtype": None, "batch_size": None},
        },
        "queries": [
            {"query_id": q["query_id"], "query": q["query"], "gold_page_id": q["gold_page_id"],
             "answer": q["answer"], "parquet_row": q["parquet_row"],
             "flags": ["context_dependent"] if q["query_id"] in CONTEXT_DEPENDENT else []}
            for q in chosen
        ] + paper_queries,
        "qrels": {**{q["query_id"]: {q["gold_page_id"]: 1} for q in chosen},
                  **{q["query_id"]: {q["gold_page_id"]: 1} for q in paper_queries}},
        "subsets": subsets,
        "candidate_pool": pool,
    }

    manifest["amendments"] = [{
        "version": "1.1.0", "date": "11/12/2026",
        "change": "Added subset 'paper_energy' (queries pe001..pe100, 977 pool pages with role 'paper_pool'). "
                  "No existing field of 1.0.0 was modified."}]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(chosen)} queries / {len(pool_ids)} pages (+ paper_energy: {len(paper_queries)} / {len(pages)})")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
