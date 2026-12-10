import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import evaluate_retrieval as ev


class MetricTests(unittest.TestCase):
    def test_self_check_reproduces_protocol_worked_example(self):
        report = ev.self_check()
        self.assertEqual(report["worked_example"]["mean_ndcg@5"], 0.4897)
        self.assertEqual(report["worked_example"]["mean_recall@5"], 0.8)

    def test_closed_form_for_one_gold_page(self):
        for r in range(1, 12):
            ranked, qrel = ev.synthetic_ranking(r)
            expected = 1 / math.log2(r + 1) if r <= 5 else 0.0
            self.assertAlmostEqual(ev.ndcg_at_k(ranked, qrel), expected, places=12)
            self.assertEqual(ev.recall_at_k(ranked, qrel), 1.0 if r <= 5 else 0.0)

    def test_wilson_matches_protocol_example(self):
        lo, hi = ev.wilson_interval(20, 25)
        self.assertAlmostEqual(lo, 0.61, places=2)
        self.assertAlmostEqual(hi, 0.91, places=2)

    def test_bootstrap_is_deterministic_and_paired(self):
        a, b = ev.bootstrap_indices(25), ev.bootstrap_indices(25)
        self.assertTrue((a == b).all())
        self.assertEqual(a.shape, (ev.BOOTSTRAP_RESAMPLES, 25))

    def test_identical_systems_have_zero_difference(self):
        rows = {f"q{i}": {"ndcg@5": 1.0 / (i + 1), "recall@5": 1.0} for i in range(5)}
        out = ev.compare_systems(rows, rows, list(rows), ev.bootstrap_indices(5, 200))
        self.assertEqual(out["delta_ndcg@5_colpali_minus_bm25"], 0.0)
        self.assertEqual(out["delta_ci95_paired_bootstrap"], [0.0, 0.0])


class ValidationTests(unittest.TestCase):
    pool = ["a", "b", "c"]

    def rk(self, order, scores):
        return {"q1": [{"page_id": p, "score": s} for p, s in zip(order, scores)]}

    def test_valid_ranking_with_tie_broken_by_page_id(self):
        # tie between b and c must list b first
        self.assertEqual(ev.validate_ranking("s", self.rk(["a", "b", "c"], [2.0, 1.0, 1.0]), ["q1"], self.pool), [])
        self.assertTrue(ev.validate_ranking("s", self.rk(["a", "c", "b"], [2.0, 1.0, 1.0]), ["q1"], self.pool))

    def test_missing_page_nan_and_missing_query_are_rejected(self):
        self.assertTrue(ev.validate_ranking("s", {"q1": [{"page_id": "a", "score": 1.0}]}, ["q1"], self.pool))
        self.assertTrue(ev.validate_ranking("s", self.rk(["a", "b", "c"], [float("nan"), 1.0, 0.5]), ["q1"], self.pool))
        self.assertTrue(ev.validate_ranking("s", {}, ["q1"], self.pool))


if __name__ == "__main__":
    unittest.main()
