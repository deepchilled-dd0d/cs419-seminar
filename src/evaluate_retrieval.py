"""RE-06: score the saved BM25 and ColPali rankings with ONE metric implementation.

Reads   docs/results/evaluation_manifest.json   (queries, qrels, modality tags)
        docs/results/rankings_<system>.json     (query id -> [{page_id, score}, ...], best first)
        docs/results/run_metadata_<system>.json (timings, memory, index size, environment)
Writes  docs/results/metrics.json

The metric code below is deliberately independent of src/retrieval_common.py (RE-05): RE-05's
`quick_metrics` is only a sanity check; this file is the official implementation (protocol,
section "Metrics and ranking conventions"). It uses the general DCG/IDCG formula, not the
"one gold page" shortcut, so the shortcut in the protocol is itself checked by the self-check.

    python src/evaluate_retrieval.py              # self-check, then evaluate, then write metrics.json
    python src/evaluate_retrieval.py --subset paper_energy   # 100 queries x 977 pages (ColPali paper setting)
    python src/evaluate_retrieval.py --task government_reports  # another ViDoRe task, paper setting
    python src/evaluate_retrieval.py --aggregate               # all tasks: per task + macro average -> metrics_all_tasks.json
    python src/evaluate_retrieval.py --subset smoke
    python src/evaluate_retrieval.py --check-only --check-reference
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retrieval_common as rc  # noqa: E402  (only for file locations; no metric code is shared)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "docs" / "results"
MANIFEST = RESULTS / "evaluation_manifest.json"
#: bm25 = whole-page BM25 (protocol baseline); bm25_chunk = paper-like chunks + max-pooling; colpali = ColPali.
ALL_SYSTEMS = ("bm25", "bm25_chunk", "colpali")
SYSTEMS = ("bm25", "colpali")          # the two systems of the original 25-query run (archived 'full' files)
K = 5
BOOTSTRAP_RESAMPLES = 10_000
SEED = 419


# --------------------------------------------------------------------------------------- metrics
def dcg_at_k(gains, k):
    """DCG@k = sum_{i<=k} gain_i / log2(i + 1), i is the 1-based rank."""
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains[:k], start=1))


def ndcg_at_k(ranked_ids, qrel, k=K):
    """nDCG@k with graded gains from `qrel` (page_id -> gain); unjudged pages have gain 0."""
    gains = [qrel.get(p, 0) for p in ranked_ids]
    ideal = sorted(qrel.values(), reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg_at_k(gains, k) / idcg if idcg > 0 else 0.0


def recall_at_k(ranked_ids, qrel, k=K):
    relevant = {p for p, g in qrel.items() if g > 0}
    return len(relevant & set(ranked_ids[:k])) / len(relevant)


def reciprocal_rank(ranked_ids, qrel):
    for i, p in enumerate(ranked_ids, start=1):
        if qrel.get(p, 0) > 0:
            return 1.0 / i
    return 0.0


def first_relevant_rank(ranked_ids, qrel):
    for i, p in enumerate(ranked_ids, start=1):
        if qrel.get(p, 0) > 0:
            return i
    return None


def wilson_interval(successes, n, z=1.959964):
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def percentile_ci(samples, level=0.95):
    lo = (1 - level) / 2 * 100
    return (float(np.percentile(samples, lo)), float(np.percentile(samples, 100 - lo)))


def bootstrap_indices(n_queries, resamples=BOOTSTRAP_RESAMPLES, seed=SEED):
    """One shared set of resampled query indices, so every comparison uses the same draws."""
    return np.random.default_rng(seed).integers(0, n_queries, size=(resamples, n_queries))


# ------------------------------------------------------------------------------------ validation
def validate_ranking(system, rankings, query_ids, page_ids):
    """Protocol rules: full pool for every query, no duplicates, finite scores, fixed tie-break."""
    problems = []
    pool = set(page_ids)
    for q in query_ids:
        entries = rankings.get(q)
        if entries is None:
            problems.append(f"{system}: query {q} missing")
            continue
        ids = [e["page_id"] for e in entries]
        if len(ids) != len(set(ids)):
            problems.append(f"{system}/{q}: duplicate pages")
        if set(ids) != pool:
            problems.append(f"{system}/{q}: ranking covers {len(set(ids) & pool)}/{len(pool)} pool pages, "
                            f"{len(set(ids) - pool)} foreign pages")
        scores = [e["score"] for e in entries]
        if not all(isinstance(s, (int, float)) and math.isfinite(s) for s in scores):
            problems.append(f"{system}/{q}: non-finite score")
            continue
        expected = sorted(entries, key=lambda e: (-e["score"], e["page_id"]))
        if [e["page_id"] for e in expected] != ids:
            problems.append(f"{system}/{q}: order is not 'score descending, page_id ascending'")
    extra = set(rankings) - set(query_ids)
    if extra:
        problems.append(f"{system}: unexpected queries {sorted(extra)[:5]}")
    return problems


# ----------------------------------------------------------------------------------- self-check
WORKED_EXAMPLE_RANKS = (1, 2, 4, 7, 5)
WORKED_EXAMPLE_NDCG = (1.0, 0.6309, 0.4307, 0.0, 0.3869)   # protocol table, 4 decimals
WORKED_EXAMPLE_MEAN_NDCG = 0.4897
WORKED_EXAMPLE_MEAN_RECALL = 0.8


def synthetic_ranking(rank_of_gold, n_pages=20):
    ids = [f"p{i:02d}" for i in range(1, n_pages + 1)]
    gold = ids.pop(rank_of_gold - 1)
    return ids[: rank_of_gold - 1] + [gold] + ids[rank_of_gold - 1:], {gold: 1}


def self_check():
    """Reproduce the protocol's worked example, the closed form, a graded case and edge cases."""
    report = {}
    ndcgs, recalls = [], []
    for r, expected in zip(WORKED_EXAMPLE_RANKS, WORKED_EXAMPLE_NDCG):
        ranked, qrel = synthetic_ranking(r)
        v = ndcg_at_k(ranked, qrel)
        assert abs(v - expected) < 5e-5, (r, v, expected)
        closed = 1 / math.log2(r + 1) if r <= K else 0.0
        assert abs(v - closed) < 1e-12, (r, v, closed)           # protocol's closed form
        ndcgs.append(v)
        recalls.append(recall_at_k(ranked, qrel))
    mean_ndcg, mean_recall = float(np.mean(ndcgs)), float(np.mean(recalls))
    assert abs(mean_ndcg - WORKED_EXAMPLE_MEAN_NDCG) < 5e-5, mean_ndcg
    assert abs(mean_recall - WORKED_EXAMPLE_MEAN_RECALL) < 1e-12, mean_recall
    report["worked_example"] = {"gold_ranks": list(WORKED_EXAMPLE_RANKS), "ndcg_per_query": [round(x, 4) for x in ndcgs],
                                "mean_ndcg@5": round(mean_ndcg, 4), "mean_recall@5": mean_recall, "passed": True}
    # graded gains (not used by the experiment; checks that the general formula really is nDCG)
    ranked = ["a", "b", "c", "d", "e", "f"]
    qrel = {"a": 1, "c": 2}
    expected = (1 / 1 + 2 / 2) / (2 / 1 + 1 / 2)        # DCG = 1/log2(2) + 2/log2(4); IDCG = 2/log2(2) + 1/log2(3)
    expected = (1 / math.log2(2) + 2 / math.log2(4)) / (2 / math.log2(2) + 1 / math.log2(3))
    assert abs(ndcg_at_k(ranked, qrel) - expected) < 1e-12
    # edge cases: gold exactly at the cut-off, gold just outside, gold missing from the list
    assert abs(ndcg_at_k(*synthetic_ranking(5)) - 1 / math.log2(6)) < 1e-12
    assert ndcg_at_k(*synthetic_ranking(6)) == 0.0 and recall_at_k(*synthetic_ranking(6)) == 0.0
    assert ndcg_at_k(["x", "y"], {"gold": 1}) == 0.0 and reciprocal_rank(["x", "y"], {"gold": 1}) == 0.0
    # Wilson interval quoted in the protocol: 20/25 -> [0.61, 0.91]
    lo, hi = wilson_interval(20, 25)
    assert abs(lo - 0.61) < 0.005 and abs(hi - 0.91) < 0.005, (lo, hi)
    report["wilson_20_of_25"] = [round(lo, 3), round(hi, 3)]
    report["passed"] = True
    return report


def hand_check(manifest, rankings_by_system, expected):
    """Compare the code against values computed by hand from the raw ranking files.

    `expected` maps (system, query_id) -> (gold_rank, ndcg@5, recall@5) written down independently
    in docs/results/comparison.md. The gold rank is also re-derived here with a plain loop.
    """
    qrels = manifest["qrels"]
    out = []
    for (system, q), (rank, ndcg, rec) in expected.items():
        entries = rankings_by_system[system][q]
        ids = [e["page_id"] for e in entries]
        (gold,) = qrels[q]
        plain_rank = ids.index(gold) + 1
        v = ndcg_at_k(ids, qrels[q])
        ok = (plain_rank == rank and abs(v - ndcg) < 5e-5 and recall_at_k(ids, qrels[q]) == rec)
        out.append({"system": system, "query_id": q, "gold_rank": plain_rank, "ndcg@5": round(v, 4),
                    "recall@5": recall_at_k(ids, qrels[q]), "hand_value": [rank, ndcg, rec], "match": ok})
    return out


# Values worked out by hand from the raw rankings (see "Hand-checked rankings" in comparison.md), per subset.
# (system, query) -> (gold rank, nDCG@5, Recall@5)
HAND_CHECKED = {
    "full": {
        ("colpali", "q008"): (4, 0.4307, 1.0),       # 1 / log2(5)
        ("bm25", "q008"): (91, 0.0, 0.0),
        ("bm25", "q012"): (34, 0.0, 0.0),
        ("bm25", "q001"): (1, 1.0, 1.0),
    },
    "paper_energy": {
        ("colpali", "pe092"): (5, 0.3869, 1.0),      # 1 / log2(6), gold exactly at the cut-off
        ("colpali", "pe090"): (14, 0.0, 0.0),
        ("bm25_chunk", "pe006"): (4, 0.4307, 1.0),
        ("bm25", "pe034"): (3, 0.5, 1.0),
        ("bm25", "pe038"): (894, 0.0, 0.0),         # score 0, inside a tie of 165 zero-score pages
    },
    "paper_government_reports": {
        ("colpali", "gov029"): (4, 0.4307, 1.0),
        ("bm25", "gov010"): (960, 0.0, 0.0),        # gold page has no OCR text: score 0, tie of 18 zero-score pages
    },
    "paper_healthcare_industry": {
        ("bm25", "hc058"): (4, 0.4307, 1.0),
        ("colpali", "hc027"): (3, 0.5, 1.0),
    },
    "paper_artificial_intelligence": {
        ("colpali", "ai012"): (7, 0.0, 0.0),
    },
}


def closed_form_check(rankings, qrels, query_ids):
    """For every query: the general DCG/IDCG code must equal 1/log2(r+1) (r <= 5, else 0) with r found by a plain scan.

    Cheap independent recomputation that works for any subset (the hand check only covers four real rankings).
    """
    mismatches = []
    for q in query_ids:
        ids = [e["page_id"] for e in rankings[q]]
        (gold,) = qrels[q]
        r = ids.index(gold) + 1
        expected = 1 / math.log2(r + 1) if r <= K else 0.0
        if abs(ndcg_at_k(ids, qrels[q]) - expected) > 1e-12 or recall_at_k(ids, qrels[q]) != (1.0 if r <= K else 0.0):
            mismatches.append(q)
    return {"queries_checked": len(query_ids), "mismatches": mismatches, "passed": not mismatches}


# --------------------------------------------------------------------------------- evaluation
def per_query_table(system, rankings, qrels, query_ids):
    rows = {}
    for q in query_ids:
        ids = [e["page_id"] for e in rankings[q]]
        rows[q] = {
            "gold_rank": first_relevant_rank(ids, qrels[q]),
            "ndcg@5": ndcg_at_k(ids, qrels[q]),
            "recall@5": recall_at_k(ids, qrels[q]),
            "recall@1": recall_at_k(ids, qrels[q], 1),
            "recall@10": recall_at_k(ids, qrels[q], 10),
            "rr": reciprocal_rank(ids, qrels[q]),
        }
    return rows


def summarize_system(rows, query_ids, boot_idx):
    n = len(query_ids)
    nd = np.array([rows[q]["ndcg@5"] for q in query_ids])
    rc = np.array([rows[q]["recall@5"] for q in query_ids])
    boot = nd[boot_idx].mean(axis=1)
    lo, hi = percentile_ci(boot)
    wl, wh = wilson_interval(int(rc.sum()), n)
    return {
        "n_queries": n,
        "ndcg@5": float(nd.mean()), "ndcg@5_ci95_bootstrap": [lo, hi],
        "recall@5": float(rc.mean()), "recall@5_ci95_wilson": [wl, wh],
        "mrr": float(np.mean([rows[q]["rr"] for q in query_ids])),
        "recall@1": float(np.mean([rows[q]["recall@1"] for q in query_ids])),
        "recall@10": float(np.mean([rows[q]["recall@10"] for q in query_ids])),
        "queries_gold_not_in_top5": [q for q in query_ids if rows[q]["recall@5"] == 0],
        "gold_rank_median": float(np.median([rows[q]["gold_rank"] for q in query_ids])),
    }


def compare_systems(a_rows, b_rows, query_ids, boot_idx, a_name="a", b_name="b"):
    """Paired comparison B - A on per-query nDCG@5 (same bootstrap draws for every comparison)."""
    d = np.array([b_rows[q]["ndcg@5"] - a_rows[q]["ndcg@5"] for q in query_ids])
    boot = d[boot_idx].mean(axis=1)
    lo, hi = percentile_ci(boot)
    return {
        "a": a_name, "b": b_name,
        "delta_ndcg@5_b_minus_a": float(d.mean()),
        "delta_ci95_paired_bootstrap": [lo, hi],
        "bootstrap_resamples": int(boot_idx.shape[0]), "seed": SEED,
        "queries_b_better": [q for q, x in zip(query_ids, d) if x > 1e-12],
        "queries_a_better": [q for q, x in zip(query_ids, d) if x < -1e-12],
        "queries_equal": [q for q, x in zip(query_ids, d) if abs(x) <= 1e-12],
        "delta_recall@5_b_minus_a": float(np.mean([b_rows[q]["recall@5"] - a_rows[q]["recall@5"] for q in query_ids])),
    }


def modality_strata(manifest, rows_by_system, query_ids):
    """Descriptive only (protocol): mean nDCG@5 / Recall@5 per primary modality of the gold page."""
    pool = {p["page_id"]: p for p in manifest["candidate_pool"]}
    strata = {}
    for q in query_ids:
        (gold,) = manifest["qrels"][q]
        if "primary_modality" not in pool[gold]:      # only the 25 sampled gold pages were tagged by hand
            return {}
        strata.setdefault(pool[gold]["primary_modality"], []).append(q)
    out = {}
    for name, qs in sorted(strata.items()):
        out[name] = {"n_queries": len(qs), "query_ids": qs}
        for s, rows in rows_by_system.items():
            out[name][s] = {"ndcg@5": float(np.mean([rows[q]["ndcg@5"] for q in qs])),
                            "recall@5": float(np.mean([rows[q]["recall@5"] for q in qs]))}
    return out


def efficiency(meta):
    """Pull timing / memory / index size out of a run_metadata file, unchanged, with its context."""
    env = meta["environment"]
    t = meta["timing"]
    out = {
        "run_class": meta["run_class"], "subset": meta["subset"],
        "deviations_from_protocol": meta["deviations_from_protocol"],
        "platform": env["platform"], "kaggle_kernel_run_type": env.get("kaggle_kernel_run_type"),
        "started_utc": meta["started_utc"], "git_commit": meta["git"]["commit"], "git_dirty": meta["git"]["dirty"],
        "cpu_count": env["cpu_count"], "ram_gib": env["ram_gib"],
        "gpus": [{k: g[k] for k in ("name", "total_gib", "free_gib") if k in g} for g in env["gpus"]],
        "timing_device": t.get("device"), "session_id": meta.get("session_id"),
        "notebook_version": meta.get("notebook_version"), "cuda_driver_version": env.get("cuda_driver_version"),
    }
    if meta["system"].startswith("bm25"):
        index_sizes = meta["index_size_bytes"]
        total_bytes = index_sizes["bm25_pickle"] + index_sizes["ocr_text_utf8"]
        out.update({
            "ocr_engine": meta["ocr"]["engine"], "ocr_extraction_failures": meta["ocr"]["extraction_failures"],
            "indexing_seconds_per_page_total": t["indexing"]["per_page_seconds_total"],
            # None when the OCR text came from the cache (ocr_timing_valid is then false)
            "indexing_ocr_seconds_per_page_mean": (t["indexing"]["ocr_seconds_per_page"] or {}).get("mean"),
            "indexing_ocr_seconds_per_page_std": (t["indexing"]["ocr_seconds_per_page"] or {}).get("std"),
            "indexing_ocr_timing_valid": t["indexing"]["ocr_timing_valid"],
            "indexing_ocr_workers": t["indexing"].get("ocr_workers", 1),
            "indexing_ocr_wall_seconds": t["indexing"].get("ocr_wall_seconds"),
            "indexing_ocr_wall_seconds_per_page": t["indexing"].get("ocr_wall_seconds_per_page"),
            "chunks_per_page_mean": (meta.get("chunking") or {}).get("chunks_per_page_mean"),
            "indexing_ocr_repetitions": t["indexing"]["ocr_repetitions"],
            "indexing_tokenize_and_build_seconds_mean": t["indexing"]["tokenize_and_build_seconds"]["mean"],
            "query_seconds_mean": t["query"]["seconds"]["mean"], "query_seconds_p95": t["query"]["seconds"]["p95"],
            "query_n_measurements": t["query"]["n_measurements"],
            "index_bytes": total_bytes,
            "index_bytes_pickle": index_sizes["bm25_pickle"],
            "index_bytes_ocr_text": index_sizes["ocr_text_utf8"],
            "index_kib_per_page": total_bytes / 1024 / meta["n_pages"],
            "peak_gpu_memory": None,
            "ties_gold_tied_queries": meta["ties"]["query_ids"],
        })
    else:
        idx, q, size = t["indexing"], t["query"], meta["index_size"]
        out.update({
            "model_config": meta["model"]["config"], "dtype": meta["model"]["dtype"],
            "quantization": meta["model"]["quantization"], "page_batch_size": meta["model"]["page_batch_size"],
            "model_device": meta["model"]["device"], "timing_device": meta["model"]["device"],
            "indexing_seconds_per_page_mean": idx["per_page_seconds_mean"],
            "indexing_total_seconds_mean": idx["total_seconds"]["mean"],
            "indexing_total_seconds_std": idx["total_seconds"]["std"],
            "indexing_repetitions": idx["repetitions"],
            "query_encode_seconds_mean": q["encode_seconds"]["mean"],
            "query_score_seconds_mean": q["score_seconds"]["mean"],
            "query_seconds_mean": q["total_seconds"]["mean"], "query_seconds_p95": q["total_seconds"]["p95"],
            "query_n_measurements": q["n_measurements"],
            "index_bytes": size["in_memory_bytes"], "index_kib_per_page": size["kib_per_page"],
            "index_bytes_on_disk": size["on_disk_bytes"],
            "paper_index_kib_per_page": size["paper_kib_per_page"],
            "peak_gpu_memory_indexing_max_allocated_gib": max(
                (m["max_allocated_gib"] for m in idx["peak_gpu_memory_per_repetition"] if m is not None), default=None),
            "peak_gpu_memory_query_max_allocated_gib": (q["peak_gpu_memory"] or {}).get("max_allocated_gib"),
            "maxsim_crosscheck_max_relative_difference": (
                meta["maxsim_crosscheck_vs_processor_score_retrieval"] or {}).get("max_relative_difference"),
            "ties_gold_tied_queries": meta["ties"]["query_ids"],
        })
    return out


def provenance_checks(manifest, metas, subset_name, digests, colpali_run_class):
    """Separate invalid inputs from limitations on comparing performance."""
    checks = []

    def add(name, ok, detail="", *, required=False):
        checks.append({"check": name, "ok": bool(ok), "detail": detail, "required": required})

    ds = manifest["dataset"]
    subset = manifest["subsets"][subset_name]
    for s, m in metas.items():
        pin = m.get("manifest") or {}
        add(f"{s}: system matches file", m.get("system") == s, required=True)
        add(f"{s}: subset == {subset_name}", m.get("subset") == subset_name, m.get("subset"), required=True)
        add(f"{s}: subset counts match manifest",
            all(m.get(key) == subset[key] for key in ("n_pages", "n_queries")), required=True)
        add(f"{s}: dataset revision pinned in manifest", pin.get("dataset_revision") == ds["revision"], required=True)
        add(f"{s}: dataset file sha256 pinned in manifest",
            pin.get("dataset_file_sha256") == ds["file_sha256"], required=True)
        run_version = pin.get("version")
        # 1.1.0 only appended 'paper_energy'; subsets that already existed in 1.0.0 are byte-identical in both versions
        compatible = run_version == manifest["manifest_version"] or (
            run_version == "1.0.0" and subset_name in ("smoke", "reduced", "full"))
        add(f"{s}: manifest version compatible and seed match",
            compatible and pin.get("seed") == manifest["sampling"]["seed"],
            run_version if run_version == manifest["manifest_version"] else f"{run_version} (subset unchanged since then)",
            required=True)
        expected = (m.get("outputs") or {}).get("rankings_sha256")
        add(f"{s}: ranking hash matches run metadata", expected == digests[s],
            "" if expected else "hash unavailable for archived runs", required=expected is not None)
        if subset_name == "full" or subset_name.startswith("paper_"):
            expected_class = colpali_run_class if s == "colpali" else "official"
            add(f"{s}: run_class == {expected_class}", m.get("run_class") == expected_class,
                m.get("run_class"), required=True)
    b = metas["colpali"]
    for name, a in metas.items():
        if name == "colpali":
            continue
        a_commit, b_commit = a["git"].get("commit"), b["git"].get("commit")
        add(f"{name} vs colpali: same code commit", a_commit and a_commit == b_commit,
            f"{(a_commit or '')[:8]} / {(b_commit or '')[:8]}")
        add(f"{name} vs colpali: same platform", a["environment"]["platform"] == b["environment"]["platform"])
        add(f"{name} vs colpali: same machine type (cpu count, RAM)",
            (a["environment"]["cpu_count"], a["environment"]["ram_gib"])
            == (b["environment"]["cpu_count"], b["environment"]["ram_gib"]))
        add(f"{name}: OCR timing measured in this run (not from cache)", a["timing"]["indexing"]["ocr_timing_valid"])
        add(f"{name} vs colpali: same benchmark session", a.get("session_id") and a["session_id"] == b.get("session_id"),
            "paired run identifier must be present in both metadata files")
    return checks


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------- all tasks
#: ColPali paper, Table 2 (nDCG@5 x 100): "Unstructured + OCR / BM25" and "ColPali" rows, practical English tasks.
PAPER_TABLE2 = {
    "energy": {"bm25_unstructured_ocr": 85.9, "colpali": 91.0},
    "government_reports": {"bm25_unstructured_ocr": 83.9, "colpali": 92.7},
    "healthcare_industry": {"bm25_unstructured_ocr": 87.2, "colpali": 94.4},
    "artificial_intelligence": {"bm25_unstructured_ocr": 92.8, "colpali": 96.2},
}


TOKEN_RE = __import__("re").compile(r"[^\W_]+")   # the BM25 tokenizer, used only to measure page text length


def text_density_quartiles(per_task, tasks):
    """Descriptive: BM25 vs ColPali by the amount of OCR text on the gold page (quartiles over all queries)."""
    items = []
    for t in tasks:
        rows = per_task[t]["rows"]
        for q in per_task[t]["query_ids"]:
            n = per_task[t]["gold_tokens"].get(q)
            if n is None or "bm25" not in rows or "colpali" not in rows:
                return None
            items.append((n, f"{t}/{q}", rows["bm25"][q]["ndcg@5"], rows["colpali"][q]["ndcg@5"]))
    items.sort()
    out, k = [], len(items)
    for i in range(4):
        part = items[i * k // 4:(i + 1) * k // 4]
        out.append({"quartile": i + 1, "gold_page_ocr_tokens": [part[0][0], part[-1][0]], "n_queries": len(part),
                    "bm25_ndcg@5": float(np.mean([x[2] for x in part])), "colpali_ndcg@5": float(np.mean([x[3] for x in part])),
                    "delta_colpali_minus_bm25": float(np.mean([x[3] - x[2] for x in part])),
                    "queries_bm25_better": sum(1 for x in part if x[2] > x[3] + 1e-12),
                    "queries_colpali_better": sum(1 for x in part if x[3] > x[2] + 1e-12)})
    return {"note": "quartiles of the number of OCR tokens on each query's gold page, pooled over tasks; whole-page BM25; "
                    "descriptive only (no test, tasks mixed)", "quartiles": out}


def stratified_bootstrap_indices(sizes, resamples=BOOTSTRAP_RESAMPLES, seed=SEED):
    """Per task, resampled query indices (queries are resampled *within* each task, as tasks are fixed)."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, size=(resamples, n)) for n in sizes]


def aggregate(results, out):
    """Macro average over tasks (the paper's 'Avg.' column style) with stratified bootstrap intervals."""
    tasks, per_task = [], {}
    for task in rc.PAPER_TASKS:
        manifest_path, subset = rc.resolve_task(task, "paper")
        if not Path(manifest_path).exists():
            continue
        manifest = load_json(manifest_path)
        found = {n: results / f"rankings_{n}_{subset}.json" for n in ALL_SYSTEMS}
        found = {n: p for n, p in found.items() if p.exists()}
        if "colpali" not in found or not any(n.startswith("bm25") for n in found):
            print(f"{task}: rankings missing, skipped ({sorted(found)})")
            continue
        sub = manifest["subsets"][subset]
        qids, pids = sub["query_ids"], sub["page_ids"]
        ranking_bytes = {n: p.read_bytes() for n, p in found.items()}
        rankings = {n: json.loads(data) for n, data in ranking_bytes.items()}
        digests = {n: hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() for n, data in ranking_bytes.items()}
        metas_t = {n: load_json(results / f"run_metadata_{n}_{subset}.json") for n in found}
        invalid = [p["check"] for p in provenance_checks(manifest, metas_t, subset, digests, "official")
                   if p["required"] and not p["ok"]]
        if invalid:
            print(f"{task}: INVALID PROVENANCE", invalid)
            return 1
        problems = [x for n in rankings for x in validate_ranking(n, rankings[n], qids, pids)]
        closed = {n: closed_form_check(rankings[n], manifest["qrels"], qids) for n in rankings}
        if problems or not all(c["passed"] for c in closed.values()):
            print(f"{task}: INVALID", problems[:5], closed)
            return 1
        metas = metas_t
        rows = {n: per_query_table(n, rankings[n], manifest["qrels"], qids) for n in rankings}
        cache = results / rc.ocr_cache_name(manifest)
        ocr_pages = load_json(cache)["pages"] if cache.exists() else {}
        gold_tokens = {q: (len(TOKEN_RE.findall(ocr_pages[g]["text"].lower())) if g in ocr_pages else None)
                       for q in qids for g in manifest["qrels"][q]}
        per_task[task] = {"subset": subset, "query_ids": qids, "n_pages": len(pids), "rows": rows, "gold_tokens": gold_tokens,
                          "run_class": {n: m["run_class"] for n, m in metas.items()},
                          "git_commit": {n: (m["git"]["commit"] or "")[:8] for n, m in metas.items()}}
        tasks.append(task)
    if not tasks:
        print("no task has complete rankings")
        return 1
    systems = [n for n in ALL_SYSTEMS if all(n in per_task[t]["rows"] for t in tasks)]
    boot = stratified_bootstrap_indices([len(per_task[t]["query_ids"]) for t in tasks])

    def per_query_vector(task, system, metric):
        rows = per_task[task]["rows"][system]
        return np.array([rows[q][metric] for q in per_task[task]["query_ids"]])

    def macro(system, metric):
        vals = [per_query_vector(t, system, metric) for t in tasks]
        point = float(np.mean([v.mean() for v in vals]))
        dist = np.mean([v[b].mean(axis=1) for v, b in zip(vals, boot)], axis=0)
        return point, percentile_ci(dist)

    def macro_delta(a, b):
        vals = [per_query_vector(t, b, "ndcg@5") - per_query_vector(t, a, "ndcg@5") for t in tasks]
        point = float(np.mean([v.mean() for v in vals]))
        dist = np.mean([v[bi].mean(axis=1) for v, bi in zip(vals, boot)], axis=0)
        d = np.concatenate(vals)
        return {"a": a, "b": b, "delta_ndcg@5_b_minus_a": point, "delta_ci95_stratified_bootstrap": list(percentile_ci(dist)),
                "queries_b_better": int((d > 1e-12).sum()), "queries_a_better": int((d < -1e-12).sum()),
                "queries_equal": int((np.abs(d) <= 1e-12).sum()),
                "tasks_where_b_mean_higher": [t for t, v in zip(tasks, vals) if v.mean() > 1e-12]}

    per_task_out = {}
    for t in tasks:
        n = len(per_task[t]["query_ids"])
        idx = bootstrap_indices(n)
        summ = {s: summarize_system(per_task[t]["rows"][s], per_task[t]["query_ids"], idx) for s in systems}
        per_task_out[t] = {
            "subset": per_task[t]["subset"], "n_queries": n, "n_pages": per_task[t]["n_pages"],
            "run_class": per_task[t]["run_class"], "git_commit": per_task[t]["git_commit"],
            **{s: {k: summ[s][k] for k in ("ndcg@5", "ndcg@5_ci95_bootstrap", "recall@5", "recall@5_ci95_wilson", "mrr")}
               for s in systems},
            "paper_table2_ndcg@5_x100": PAPER_TABLE2.get(t),
        }
        for b in ("bm25", "bm25_chunk"):
            if b in systems:
                c = compare_systems(per_task[t]["rows"][b], per_task[t]["rows"]["colpali"], per_task[t]["query_ids"], idx, b, "colpali")
                per_task_out[t][f"colpali_vs_{b}"] = {k: c[k] for k in ("delta_ndcg@5_b_minus_a", "delta_ci95_paired_bootstrap")}
    macro_out = {}
    for s in systems:
        nd, nd_ci = macro(s, "ndcg@5")
        rc5, rc_ci = macro(s, "recall@5")
        macro_out[s] = {"ndcg@5": nd, "ndcg@5_ci95_stratified_bootstrap": list(nd_ci),
                        "recall@5": rc5, "recall@5_ci95_stratified_bootstrap": list(rc_ci)}
    comparisons = {f"colpali_vs_{b}": macro_delta(b, "colpali") for b in ("bm25", "bm25_chunk") if b in systems}
    if "bm25" in systems and "bm25_chunk" in systems:
        comparisons["bm25_chunk_vs_bm25"] = macro_delta("bm25", "bm25_chunk")
    paper = [PAPER_TABLE2[t] for t in tasks if t in PAPER_TABLE2]
    density = text_density_quartiles(per_task, tasks)
    result = {
        "task": "RE-06", "tasks": tasks, "systems": systems,
        "aggregation": "macro average over tasks (each task weighted equally, like the paper's Avg. column); intervals: "
                       "95% percentile bootstrap resampling queries within each task (10,000 resamples, seed 419)",
        "macro": macro_out, "comparisons": comparisons, "per_task": per_task_out,
        "paper_table2_macro_over_these_tasks_x100": {
            "bm25_unstructured_ocr": float(np.mean([p["bm25_unstructured_ocr"] for p in paper])),
            "colpali": float(np.mean([p["colpali"] for p in paper]))} if len(paper) == len(tasks) else None,
        "by_gold_page_text_length_descriptive": density,
        "all_runs_official": all(c == "official" for t in tasks for c in per_task[t]["run_class"].values()),
    }
    rc.write_json(out, result)
    print(f"wrote {out}")
    print(f"{'task':26s}" + "".join(f"{s:>12s}" for s in systems) + "   paper BM25 / ColPali")
    for t in tasks:
        p = PAPER_TABLE2.get(t, {})
        print(f"{t:26s}" + "".join(f"{100 * per_task_out[t][s]['ndcg@5']:12.1f}" for s in systems)
              + f"   {p.get('bm25_unstructured_ocr', '-')} / {p.get('colpali', '-')}")
    print(f"{'macro average':26s}" + "".join(f"{100 * macro_out[s]['ndcg@5']:12.1f}" for s in systems))
    for name, c in comparisons.items():
        lo, hi = c["delta_ci95_stratified_bootstrap"]
        print(f"{name:24s} delta {c['delta_ndcg@5_b_minus_a']:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
              f"better/worse/equal {c['queries_b_better']}/{c['queries_a_better']}/{c['queries_equal']}")
    if not result["all_runs_official"]:
        print("NOTE: not all runs are official (dev runs included); do not report these numbers")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subset", default="full", help="subset of the manifest (default: full)")
    ap.add_argument("--manifest", default=str(MANIFEST), help="manifest file (default: the Energy manifest)")
    ap.add_argument("--task", choices=rc.PAPER_TASKS, help="shortcut for --manifest/--subset (paper setting)")
    ap.add_argument("--mode", choices=("paper", "smoke"), default="paper", help="with --task")
    ap.add_argument("--aggregate", action="store_true",
                    help="combine all tasks whose paper-setting rankings exist -> metrics_all_tasks.json")
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--out", default=None, help="default: <results-dir>/metrics.json (suffix _<subset> if not full)")
    ap.add_argument("--check-only", action="store_true", help="validate inputs and run self-checks without writing metrics")
    ap.add_argument("--check-reference", action="store_true", help="also check the archived full-run hand values")
    ap.add_argument("--colpali-run-class", default="official", choices=("official", "dev_quantized", "dev_cpu"),
                    help="select a saved full-pool ColPali run")
    args = ap.parse_args(argv)
    if args.check_reference and args.colpali_run_class != "official":
        ap.error("the archived reference uses the official ColPali run")

    results = Path(args.results_dir)
    if args.aggregate:
        return aggregate(results, Path(args.out) if args.out else results / "metrics_all_tasks.json")
    if args.task:
        args.manifest, args.subset = rc.resolve_task(args.task, args.mode)
    suffix = "" if args.subset == "full" else f"_{args.subset}"
    manifest = load_json(args.manifest)
    if args.subset not in manifest["subsets"]:
        print(f"subset {args.subset!r} is not in {args.manifest}; choose from {sorted(manifest['subsets'])}")
        return 1
    if args.check_reference and args.subset not in HAND_CHECKED:
        ap.error(f"no hand-checked reference values for subset {args.subset!r}")
    if args.colpali_run_class != "official" and not (args.subset == "full" or args.subset.startswith("paper_")):
        ap.error("an explicit ColPali run class applies only to the full and paper_* subsets")
    paths = {n: rc.result_paths(n, args.subset, results,
                                run_class=args.colpali_run_class if n == "colpali" else None) for n in ALL_SYSTEMS}
    if args.colpali_run_class != "official":
        suffix = f"{suffix or '_full'}_{args.colpali_run_class}"
    sub = manifest["subsets"][args.subset]
    query_ids, page_ids = sub["query_ids"], sub["page_ids"]
    qrels = manifest["qrels"]

    sc = self_check()
    print(f"self-check passed: worked example mean nDCG@5 {sc['worked_example']['mean_ndcg@5']}, "
          f"Recall@5 {sc['worked_example']['mean_recall@5']}")

    systems = [n for n in ALL_SYSTEMS if paths[n]["rankings"].exists()]
    if "colpali" not in systems or not any(n.startswith("bm25") for n in systems):
        print(f"need rankings of colpali and at least one BM25 variant for subset {args.subset}; found {systems}")
        return 1
    bm25_systems = [n for n in systems if n.startswith("bm25")]
    primary_bm25 = "bm25_chunk" if "bm25_chunk" in systems else "bm25"
    try:
        ranking_bytes = {n: paths[n]["rankings"].read_bytes() for n in systems}
        rankings = {n: json.loads(data) for n, data in ranking_bytes.items()}
        # Git may check out a ranking with CRLF on Windows.
        digests = {n: hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() for n, data in ranking_bytes.items()}
        metas = {n: load_json(paths[n]["metadata"]) for n in systems}
    except (OSError, ValueError) as exc:
        print(f"Cannot read evaluation inputs: {exc}", file=sys.stderr)
        return 1

    provenance = provenance_checks(manifest, metas, args.subset, digests, args.colpali_run_class)
    invalid = [p["check"] for p in provenance if p["required"] and not p["ok"]]
    if invalid:
        print("INVALID PROVENANCE:", *invalid, sep="\n  ", file=sys.stderr)
        return 1

    problems = [p for n in systems for p in validate_ranking(n, rankings[n], query_ids, page_ids)]
    if problems:
        print("INVALID RANKINGS:", *problems[:20], sep="\n  ")
        return 1
    print(f"rankings valid: {len(query_ids)} queries x {len(page_ids)} pages for {', '.join(systems)}")

    hand = []
    if args.check_reference:
        hand = hand_check(manifest, rankings, {k: v for k, v in HAND_CHECKED[args.subset].items() if k[0] in rankings})
        bad = [h for h in hand if not h["match"]]
        print(f"hand check: {len(hand) - len(bad)}/{len(hand)} real rankings agree with the values computed by hand")
        if bad:
            print("HAND CHECK MISMATCH:", *bad, sep="\n  ")
            return 1
    closed = {n: closed_form_check(rankings[n], qrels, query_ids) for n in systems}
    if not all(c["passed"] for c in closed.values()):
        print("CLOSED-FORM CHECK FAILED:", closed)
        return 1
    print(f"closed-form check: general nDCG@5/Recall@5 code equals 1/log2(r+1) on all {len(query_ids)} queries of every system")
    if args.check_only:
        return 0

    rows = {n: per_query_table(n, rankings[n], qrels, query_ids) for n in systems}
    boot_idx = bootstrap_indices(len(query_ids))
    summary = {n: summarize_system(rows[n], query_ids, boot_idx) for n in systems}
    comparisons = {f"colpali_vs_{n}": compare_systems(rows[n], rows["colpali"], query_ids, boot_idx, n, "colpali")
                   for n in bm25_systems}
    if len(bm25_systems) == 2:
        comparisons["bm25_chunk_vs_bm25"] = compare_systems(rows["bm25"], rows["bm25_chunk"], query_ids, boot_idx,
                                                                 "bm25", "bm25_chunk")

    queries = {q["query_id"]: q for q in manifest["queries"]}
    metrics = {
        "task": "RE-06",
        "subset": args.subset,
        "systems": systems,
        "primary_bm25": primary_bm25,
        "protocol": {"primary": "nDCG@5", "secondary": "Recall@5", "k": K, "gain": "binary, one gold page per query",
                     "ties": "score descending, page_id ascending", "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                     "bootstrap_seed": SEED, "recall_interval": "Wilson 95%"},
        "inputs": {"manifest_version": manifest["manifest_version"], "dataset_revision": manifest["dataset"]["revision"],
                   "rankings": {n: rc.rel_path(paths[n]["rankings"]) for n in systems},
                   "run_metadata": {n: rc.rel_path(paths[n]["metadata"]) for n in systems}},
        "self_check": sc,
        "hand_check": hand,
        "closed_form_check": closed,
        "provenance_checks": provenance,
        "same_session_timing_verified": all(
            p["ok"] for p in provenance if p["check"].endswith("same benchmark session")),
        "quality": {**{n: summary[n] for n in systems}, "comparisons": comparisons},
        "modality_strata_descriptive": modality_strata(manifest, rows, query_ids),
        "per_query": {q: {"flags": queries[q]["flags"], **{n: rows[n][q] for n in systems}} for q in query_ids},
        "efficiency": {n: efficiency(metas[n]) for n in systems},
    }
    out = Path(args.out) if args.out else results / f"metrics{suffix}.json"
    rc.write_json(out, metrics)
    print(f"wrote {out}")
    for n in systems:
        r = summary[n]
        print(f"{n:11s} nDCG@5 {r['ndcg@5']:.4f} [{r['ndcg@5_ci95_bootstrap'][0]:.4f}, {r['ndcg@5_ci95_bootstrap'][1]:.4f}]  "
              f"Recall@5 {r['recall@5']:.3f} [{r['recall@5_ci95_wilson'][0]:.3f}, {r['recall@5_ci95_wilson'][1]:.3f}]  "
              f"MRR {r['mrr']:.4f}")
    for name, c in comparisons.items():
        print(f"{name:24s} delta nDCG@5 ({c['b']} - {c['a']}) {c['delta_ndcg@5_b_minus_a']:+.4f} "
              f"[{c['delta_ci95_paired_bootstrap'][0]:+.4f}, {c['delta_ci95_paired_bootstrap'][1]:+.4f}]")
    failed = [p for p in metrics["provenance_checks"] if not p["ok"]]
    if failed:
        print("provenance checks NOT satisfied:", *[f"{p['check']} ({p['detail']})" for p in failed], sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
