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
        for name, nq, np_ in (("smoke", 3, 10), ("reduced", 25, 50), ("full", 25, 100), ("paper_energy", 100, 977)):
            queries, pages = rc.select_subset(m, name)
            self.assertEqual((len(queries), len(pages)), (nq, np_))
            ids = {p["page_id"] for p in pages}
            self.assertTrue(all(next(iter(m["qrels"][q["query_id"]])) in ids for q in queries))


    def test_manifest_1_1_only_appended(self):
        m = rc.load_manifest()
        self.assertEqual(m["manifest_version"], "1.1.0")
        self.assertEqual(len(m["queries"]), 125)
        self.assertEqual(len(m["qrels"]), 125)
        self.assertEqual(len(m["candidate_pool"]), 977)
        self.assertEqual([q["query_id"] for q in m["queries"][:25]], [f"q{i:03d}" for i in range(1, 26)])
        self.assertEqual(sum(1 for p in m["candidate_pool"] if p["role"] == "gold"), 25)
        self.assertEqual(sum(1 for p in m["candidate_pool"] if p["role"] == "distractor"), 75)
        # original 100-page pool comes first, unchanged order
        self.assertTrue(all(p["role"] != "paper_pool" for p in m["candidate_pool"][:100]))

    def test_paper_energy_uses_every_query_row_and_unique_page(self):
        m = rc.load_manifest()
        queries, pages = rc.select_subset(m, "paper_energy")
        self.assertEqual(len({q["query"] for q in queries}), 100)
        self.assertEqual(len({p["page_id"] for p in pages}), 977)
        for q in queries:                       # every query has exactly one gold page, and it is in the pool
            (gold,) = m["qrels"][q["query_id"]]
            self.assertEqual(gold, q["gold_page_id"])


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
        index = self.bp.Index({pid: [text] for pid, text in docs.items()}, ids)
        ranked = index.rank("chernobyl accident")
        self.assertEqual(ranked[0][0], "p1")
        self.assertEqual(len(ranked), 4)

    def test_chunk_variant_scores_a_page_by_its_best_chunk(self):
        units = {"a": ["intro about nothing", "the chernobyl accident reactor"],
                 "b": ["solar panels", "wind turbines"],
                 "c": [""]}                                  # no text: stays in the pool with score 0
        index = self.bp.Index(units, ["a", "b", "c"])
        ranked = dict(index.rank("chernobyl accident"))
        flat = self.bp.Index({"x": [units["a"][1]], "y": [units["b"][0]], "z": [units["b"][1]]}, ["x", "y", "z"])
        self.assertGreater(ranked["a"], 0.0)
        self.assertEqual(ranked["b"], 0.0)
        self.assertEqual(ranked["c"], 0.0)
        # page score == max over its chunk scores
        scores = index.bm25.get_scores(self.bp.tokenize("chernobyl accident"))
        self.assertAlmostEqual(ranked["a"], float(max(scores[0], scores[1])))
        self.assertEqual(len(index.rank("chernobyl accident")), 3)
        self.assertEqual(len(flat.page_ids), 3)

    def test_make_chunks_is_paragraph_aligned_and_lossless(self):
        text = "alpha beta\n\ngamma delta\n\n\nepsilon zeta eta\n\n" + ("long " * 40).strip()
        chunks = self.bp.make_chunks(text, max_chars=30)
        paragraphs = self.bp.split_paragraphs(text)
        self.assertEqual(len(paragraphs), 4)
        self.assertEqual(self.bp.tokenize(" ".join(chunks)), self.bp.tokenize(text))     # nothing lost or reordered
        self.assertTrue(all(len(c) <= 30 for c in chunks[:-1] if "\n\n" in c))          # only single long paragraphs exceed
        self.assertEqual(self.bp.make_chunks("", 30), [""])
        self.assertEqual(self.bp.make_chunks("  \n\n ", 30), [""])
        self.assertEqual(len(self.bp.make_chunks("short text", 1200)), 1)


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
