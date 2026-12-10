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
    python src/evaluate_retrieval.py --subset smoke
    python src/evaluate_retrieval.py --check-only
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "docs" / "results"
MANIFEST = RESULTS / "evaluation_manifest.json"
#: bm25 = whole-page BM25 (protocol baseline); bm25_chunk = paper-like chunks + max-pooling; colpali = ColPali.
ALL_SYSTEMS = ("bm25", "bm25_chunk", "colpali")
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
        "timing_device": t.get("device"),
    }
    if meta["system"].startswith("bm25"):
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
            "index_bytes": meta["index_size_bytes"]["bm25_pickle"],
            "index_bytes_ocr_text": meta["index_size_bytes"]["ocr_text_utf8"],
            "index_kib_per_page": meta["index_size_bytes"]["bm25_pickle"] / 1024 / meta["n_pages"],
            "peak_gpu_memory": None,
            "ties_gold_tied_queries": meta["ties"]["query_ids"],
        })
    else:
        idx, q, size = t["indexing"], t["query"], meta["index_size"]
        out.update({
            "model_config": meta["model"]["config"], "dtype": meta["model"]["dtype"],
            "quantization": meta["model"]["quantization"], "page_batch_size": meta["model"]["page_batch_size"],
            "model_device": meta["model"]["device"],
            "indexing_seconds_per_page_mean": idx["per_page_seconds_mean"],
            "indexing_total_seconds_mean": idx["total_seconds"]["mean"],
            "indexing_total_seconds_std": idx["total_seconds"]["std"],
            "indexing_repetitions": idx["repetitions"],
            "query_encode_seconds_mean": q["encode_seconds"]["mean"],
            "query_score_seconds_mean": q["score_seconds"]["mean"],
            "query_seconds_mean": q["total_seconds"]["mean"], "query_seconds_p95": q["total_seconds"]["p95"],
            "query_n_measurements": q["n_measurements"],
            "index_bytes": size["in_memory_bytes"], "index_kib_per_page": size["kib_per_page"],
            "paper_index_kib_per_page": size["paper_kib_per_page"],
            "peak_gpu_memory_indexing_max_allocated_gib": max(m["max_allocated_gib"] for m in idx["peak_gpu_memory_per_repetition"]),
            "peak_gpu_memory_query_max_allocated_gib": q["peak_gpu_memory"]["max_allocated_gib"],
            "maxsim_crosscheck_max_relative_difference": meta["maxsim_crosscheck_vs_processor_score_retrieval"]["max_relative_difference"],
            "ties_gold_tied_queries": meta["ties"]["query_ids"],
        })
    return out


def provenance_checks(manifest, metas, subset_name):
    """Things that must hold for the comparison to be valid; each is recorded, failures are reported."""
    checks = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    ds = manifest["dataset"]
    for s, m in metas.items():
        add(f"{s}: subset == {subset_name}", m["subset"] == subset_name, m["subset"])
        add(f"{s}: dataset revision pinned in manifest", m["manifest"]["dataset_revision"] == ds["revision"])
        add(f"{s}: dataset file sha256 pinned in manifest", m["manifest"]["dataset_file_sha256"] == ds["file_sha256"])
        run_version = m["manifest"]["version"]
        # 1.1.0 only appended 'paper_energy'; subsets that already existed in 1.0.0 are byte-identical in both versions
        same_subset = run_version == manifest["manifest_version"] or (
            run_version == "1.0.0" and subset_name in ("smoke", "reduced", "full"))
        add(f"{s}: manifest version compatible with this subset", same_subset,
            run_version if run_version == manifest["manifest_version"] else f"{run_version} (subset unchanged since then)")
        add(f"{s}: run_class", m["run_class"] == "official", m["run_class"])
    b = metas["colpali"]
    for name, a in metas.items():
        if name == "colpali":
            continue
        add(f"{name} vs colpali: same code commit", a["git"]["commit"] == b["git"]["commit"],
            f'{(a["git"]["commit"] or "?")[:8]} / {(b["git"]["commit"] or "?")[:8]}')
        add(f"{name} vs colpali: same platform", a["environment"]["platform"] == b["environment"]["platform"])
        add(f"{name} vs colpali: same machine type (cpu count, RAM)", (a["environment"]["cpu_count"], a["environment"]["ram_gib"])
            == (b["environment"]["cpu_count"], b["environment"]["ram_gib"]))
        add(f"{name}: OCR timing measured in this run (not from cache)", a["timing"]["indexing"]["ocr_timing_valid"])
    return checks


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subset", default="full", choices=("smoke", "reduced", "full", "paper_energy"))
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--out", default=None, help="default: <results-dir>/metrics.json (suffix _<subset> if not full)")
    ap.add_argument("--check-only", action="store_true", help="run the self-check and the hand check, write nothing")
    args = ap.parse_args(argv)

    results = Path(args.results_dir)
    suffix = "" if args.subset == "full" else f"_{args.subset}"
    manifest = load_json(MANIFEST)
    sub = manifest["subsets"][args.subset]
    query_ids, page_ids = sub["query_ids"], sub["page_ids"]
    qrels = manifest["qrels"]

    sc = self_check()
    print(f"self-check passed: worked example mean nDCG@5 {sc['worked_example']['mean_ndcg@5']}, "
          f"Recall@5 {sc['worked_example']['mean_recall@5']}")

    systems = [n for n in ALL_SYSTEMS if (results / f"rankings_{n}{suffix}.json").exists()]
    if "colpali" not in systems or not any(n.startswith("bm25") for n in systems):
        print(f"need rankings of colpali and at least one BM25 variant for subset {args.subset}; found {systems}")
        return 1
    bm25_systems = [n for n in systems if n.startswith("bm25")]
    primary_bm25 = "bm25_chunk" if "bm25_chunk" in systems else "bm25"
    rankings = {n: load_json(results / f"rankings_{n}{suffix}.json") for n in systems}
    metas = {n: load_json(results / f"run_metadata_{n}{suffix}.json") for n in systems}

    problems = [p for n in systems for p in validate_ranking(n, rankings[n], query_ids, page_ids)]
    if problems:
        print("INVALID RANKINGS:", *problems[:20], sep="\n  ")
        return 1
    print(f"rankings valid: {len(query_ids)} queries x {len(page_ids)} pages for {', '.join(systems)}")

    hand = []
    if args.subset in HAND_CHECKED:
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
                   "rankings": {n: f"docs/results/rankings_{n}{suffix}.json" for n in systems},
                   "run_metadata": {n: f"docs/results/run_metadata_{n}{suffix}.json" for n in systems}},
        "self_check": sc,
        "hand_check": hand,
        "closed_form_check": closed,
        "provenance_checks": provenance_checks(manifest, metas, args.subset),
        "quality": {**{n: summary[n] for n in systems}, "comparisons": comparisons},
        "modality_strata_descriptive": modality_strata(manifest, rows, query_ids),
        "per_query": {q: {"flags": queries[q]["flags"], **{n: rows[n][q] for n in systems}} for q in query_ids},
        "efficiency": {n: efficiency(metas[n]) for n in systems},
    }
    out = Path(args.out) if args.out else results / f"metrics{suffix}.json"
    out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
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
