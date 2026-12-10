"""Tests for ranking conventions, the manifest subsets, BM25 tokenization and MaxSim."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import retrieval_common as rc  # noqa: E402


class RankingTests(unittest.TestCase):
    def test_ties_broken_by_page_id_ascending(self):
        ranked = rc.rank_pages({"b": 1.0, "a": 1.0, "c": 2.0, "d": 0.0})
        self.assertEqual([p for p, _ in ranked], ["c", "a", "b", "d"])

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            rc.rank_pages({"a": float("nan"), "b": 1.0})

    def test_diagnostic_full_paths_do_not_touch_official_paths(self):
        official = rc.result_paths("colpali", "full", run_class="official")
        for run_class in ("dev_quantized", "dev_cpu"):
            diagnostic = rc.result_paths("colpali", "full", run_class=run_class)
            self.assertTrue(set(official.values()).isdisjoint(diagnostic.values()))
            self.assertIn(run_class, diagnostic["rankings"].name)
        self.assertEqual(official["rankings"].name, "rankings_colpali.json")

    def test_incomplete_ranking_rejected(self):
        queries, pages = [{"query_id": "q1"}], [{"page_id": "a"}, {"page_id": "b"}]
        with self.assertRaises(ValueError):
            rc.validate_rankings({"q1": [("a", 1.0)]}, queries, pages)
        rc.validate_rankings({"q1": [("a", 1.0), ("b", 0.0)]}, queries, pages)

    def test_protocol_worked_example(self):
        """Evaluation protocol Sec. 6.2: gold ranks (1,2,4,7,5) -> nDCG@5 = 0.4897, Recall@5 = 0.8."""
        pool = [f"p{i}" for i in range(10)]
        rankings, qrels = {}, {}
        for qid, rank in enumerate((1, 2, 4, 7, 5)):
            order = [p for p in pool if p != "gold"]
            order.insert(rank - 1, "gold")
            rankings[f"q{qid}"] = [(p, float(len(order) - i)) for i, p in enumerate(order)]
            qrels[f"q{qid}"] = {"gold": 1}
        self.assertEqual(rc.gold_ranks(rankings, qrels), {"q0": 1, "q1": 2, "q2": 4, "q3": 7, "q4": 5})
        m = rc.quick_metrics(rankings, qrels)
        self.assertAlmostEqual(m["ndcg@5"], 0.4897, places=4)
        self.assertAlmostEqual(m["recall@5"], 0.8, places=4)

    def test_tie_stats(self):
        r = {"q1": [("a", 1.0), ("g", 1.0), ("b", 0.0)], "q2": [("g", 2.0), ("a", 1.0), ("b", 0.0)]}
        q = {"q1": {"g": 1}, "q2": {"g": 1}}
        self.assertEqual(rc.tie_stats(r, q)["queries_with_gold_tied"], 1)


class ManifestTests(unittest.TestCase):
    def test_subsets_match_the_protocol(self):
        m = rc.load_manifest()
        for name, nq, np_ in (("smoke", 3, 10), ("reduced", 25, 50), ("full", 25, 100)):
            queries, pages = rc.select_subset(m, name)
            self.assertEqual((len(queries), len(pages)), (nq, np_))
            ids = {p["page_id"] for p in pages}
            self.assertTrue(all(next(iter(m["qrels"][q["query_id"]])) in ids for q in queries))


class Bm25Tests(unittest.TestCase):
    def setUp(self):
        try:
            import rank_bm25  # noqa: F401
        except ImportError:
            self.skipTest("rank_bm25 not installed")
        import bm25_pipeline
        self.bp = bm25_pipeline

    def test_tokenizer(self):
        self.assertEqual(self.bp.tokenize("PG&E's Rate-2 (2024)_x"), ["pg", "e", "s", "rate", "2", "2024", "x"])

    def test_ranking_on_toy_corpus(self):
        docs = {"p1": "nuclear reactor accident at chernobyl", "p2": "solar panels thermal image of the plant",
                "p3": "pipeline constraints natural gas storage", "p4": "wind turbines and offshore farms"}
        ids = list(docs)
        bm = self.bp.build_index([self.bp.tokenize(t) for t in docs.values()])
        ranked = self.bp.score_query(bm, ids, "chernobyl accident")
        self.assertEqual(ranked[0][0], "p1")
        self.assertEqual(len(ranked), 4)


class MaxSimTests(unittest.TestCase):
    def test_matches_naive_loop(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        import colpali_pipeline as cp
        g = torch.Generator().manual_seed(0)
        q = torch.nn.functional.normalize(torch.randn(7, 16, generator=g), dim=-1)
        d = torch.nn.functional.normalize(torch.randn(5, 30, 16, generator=g), dim=-1)
        fast = cp.maxsim_scores(q, d)
        naive = torch.tensor([sum(max(float(q[i] @ d[n, j]) for j in range(30)) for i in range(7)) for n in range(5)])
        self.assertTrue(torch.allclose(fast, naive.float(), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
