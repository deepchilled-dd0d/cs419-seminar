"""Tests for the additional ViDoRe task manifests (amendment 1.2.0) and the task plumbing."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_task_manifest as btm  # noqa: E402
import hardware as hw  # noqa: E402
import retrieval_common as rc  # noqa: E402


class TaskManifestTests(unittest.TestCase):
    def test_every_task_manifest_matches_its_pins_and_the_paper_setting(self):
        for task, spec in btm.TASKS.items():
            path, subset = rc.resolve_task(task, "paper")
            m = rc.load_manifest(path)
            self.assertEqual(m["task_id"], task)
            self.assertEqual(m["manifest_version"], "1.2.0")
            self.assertEqual((m["dataset"]["revision"], m["dataset"]["file_sha256"]), (spec["revision"], spec["file_sha256"]))
            queries, pages = rc.select_subset(m, subset)
            self.assertEqual(len(queries), 100)
            self.assertEqual(len(pages), m["dataset"]["full_set_statistics"]["unique_pages"])
            self.assertGreater(len(pages), 950)
            ids = {p["page_id"] for p in pages}
            for q in queries:
                self.assertTrue(q["query_id"].startswith(spec["prefix"]))
                (gold,) = m["qrels"][q["query_id"]]
                self.assertEqual(gold, q["gold_page_id"])
                self.assertIn(gold, ids)

    def test_smoke_subsets_are_small_and_contain_their_gold_pages(self):
        for task in btm.TASKS:
            path, subset = rc.resolve_task(task, "smoke")
            m = rc.load_manifest(path)
            queries, pages = rc.select_subset(m, subset)
            self.assertEqual(len(queries), 3)
            self.assertLessEqual(len(pages), 10)
            ids = {p["page_id"] for p in pages}
            self.assertTrue(all(q["gold_page_id"] in ids for q in queries))

    def test_query_ids_do_not_collide_across_manifests(self):
        seen = set()
        for task in rc.PAPER_TASKS:
            m = rc.load_manifest(rc.resolve_task(task, "paper")[0])
            ids = {q["query_id"] for q in m["queries"]}
            self.assertFalse(seen & ids, task)
            seen |= ids


class PlumbingTests(unittest.TestCase):
    def test_resolve_task(self):
        self.assertEqual(rc.resolve_task("energy", "paper"), (rc.MANIFEST_PATH, "paper_energy"))
        self.assertEqual(rc.resolve_task("energy", "smoke")[1], "smoke")
        path, subset = rc.resolve_task("government_reports", "paper")
        self.assertEqual(subset, "paper_government_reports")
        self.assertEqual(path.name, "government_reports_manifest.json")
        with self.assertRaises(ValueError):
            rc.resolve_task("shift_project")

    def test_ocr_cache_name_per_task(self):
        self.assertEqual(rc.ocr_cache_name({}), "ocr_text_tesseract.json")
        self.assertEqual(rc.ocr_cache_name({"task_id": "healthcare_industry"}), "ocr_text_tesseract_healthcare_industry.json")

    def test_official_subsets(self):
        for s in ("full", "paper_energy", "paper_government_reports"):
            self.assertTrue(hw.is_official_subset(s), s)
        for s in ("smoke", "reduced", "smoke_government_reports"):
            self.assertFalse(hw.is_official_subset(s), s)

    def test_context_cue_regex(self):
        self.assertTrue(btm.CONTEXT_CUE_RE.search("What are the gases mentioned in the table?"))
        self.assertTrue(btm.CONTEXT_CUE_RE.search("What is the altitude limit for these models?"))
        self.assertFalse(btm.CONTEXT_CUE_RE.search("What restrictions apply above the Simplified Acquisition Threshold?"))


class AggregateTests(unittest.TestCase):
    def test_stratified_bootstrap_is_deterministic_and_per_task(self):
        try:
            import evaluate_retrieval as ev
        except ImportError:
            self.skipTest("numpy not installed")
        a, b = ev.stratified_bootstrap_indices([100, 50], 200), ev.stratified_bootstrap_indices([100, 50], 200)
        self.assertEqual([x.shape for x in a], [(200, 100), (200, 50)])
        self.assertTrue(all((x == y).all() for x, y in zip(a, b)))
        self.assertLess(a[1].max(), 50)


if __name__ == "__main__":
    unittest.main()
