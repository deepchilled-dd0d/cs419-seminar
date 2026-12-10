import contextlib
import hashlib
import io
import json
import math
import shutil
import sys
import tempfile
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


class EvaluationInputTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.results = Path(temp.name)
        for system in ev.SYSTEMS:
            for prefix in ("rankings", "run_metadata"):
                name = f"{prefix}_{system}.json"
                shutil.copyfile(ev.RESULTS / name, self.results / name)

    def run_evaluator(self, *flags):
        self.out = self.results / "metrics.json"
        report = io.StringIO()
        with contextlib.redirect_stdout(report), contextlib.redirect_stderr(report):
            code = ev.main(["--results-dir", str(self.results), "--out", str(self.out), *flags])
        return code, report.getvalue()

    def rewrite_metadata(self, update):
        path = self.results / "run_metadata_colpali.json"
        meta = ev.load_json(path)
        update(meta)
        path.write_text(json.dumps(meta), encoding="utf-8")

    def test_valid_full_rerun_is_independent_of_reference_ranks(self):
        path = self.results / "rankings_bm25.json"
        ranks = ev.load_json(path)
        first, second = ranks["q001"][:2]
        first["score"], second["score"] = second["score"], first["score"]
        ranks["q001"][:2] = [second, first]
        path.write_text(json.dumps(ranks), encoding="utf-8")
        metadata = self.results / "run_metadata_bm25.json"
        meta = ev.load_json(metadata)
        meta["outputs"]["rankings_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        metadata.write_text(json.dumps(meta), encoding="utf-8")
        code, report = self.run_evaluator()
        self.assertEqual(code, 0, report)
        self.assertEqual(ev.load_json(self.out)["per_query"]["q001"]["bm25"]["gold_rank"], 2)
        code, report = self.run_evaluator("--check-only", "--check-reference")
        self.assertEqual(code, 1, report)
        self.assertIn("HAND CHECK MISMATCH", report)

    def test_wrong_parquet_revision_or_hash_blocks_metrics(self):
        metadata = self.results / "run_metadata_colpali.json"
        original = metadata.read_bytes()
        for key in ("dataset_revision", "dataset_file_sha256"):
            with self.subTest(key=key):
                metadata.write_bytes(original)
                self.rewrite_metadata(lambda meta: meta["manifest"].update({key: "wrong"}))
                code, report = self.run_evaluator()
                self.assertEqual(code, 1, report)
                self.assertFalse(self.out.exists())

    def test_mismatched_ranking_hash_blocks_metrics(self):
        self.rewrite_metadata(lambda meta: meta["outputs"].update(rankings_sha256="wrong"))
        code, report = self.run_evaluator()
        self.assertEqual(code, 1, report)
        self.assertIn("ranking hash matches", report)
        self.assertFalse(self.out.exists())

    def test_git_line_endings_preserve_ranking_hash(self):
        path = self.results / "rankings_colpali.json"
        lf = path.read_bytes().replace(b"\r\n", b"\n")
        self.rewrite_metadata(lambda meta: meta["outputs"].update(rankings_sha256=hashlib.sha256(lf).hexdigest()))
        path.write_bytes(lf.replace(b"\n", b"\r\n"))
        code, report = self.run_evaluator()
        self.assertEqual(code, 0, report)

    def test_archived_runs_preserve_quality_and_use_complete_bm25_storage(self):
        code, report = self.run_evaluator("--check-reference")
        self.assertEqual(code, 0, report)
        metrics = ev.load_json(self.out)
        self.assertEqual(metrics["quality"]["colpali"]["recall@5"], 1.0)
        self.assertAlmostEqual(metrics["quality"]["bm25"]["ndcg@5"], 0.92)
        self.assertFalse(metrics["same_session_timing_verified"])
        self.assertEqual(metrics["efficiency"]["bm25"]["index_bytes"], 434812)
        self.assertEqual(metrics["efficiency"]["colpali"]["index_bytes_on_disk"], 26369654)


if __name__ == "__main__":
    unittest.main()
