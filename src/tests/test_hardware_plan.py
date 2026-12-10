"""Unit tests for the automatic hardware plan (no GPU needed: profiles are faked)."""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hardware as hw  # noqa: E402


def gpu(index, name, total, free, cc):
    return {"index": index, "name": name, "total_gib": total, "free_gib": free,
            "compute_capability": list(cc), "bf16_native": cc[0] >= 8}


def profile(*gpus):
    return {"platform": "local", "python": "3.13", "ram_gib": 16, "cpu_count": 8, "gpus": list(gpus)}


def ids(plan):
    return [c["id"] for c in plan["candidates"]]


class PlanTests(unittest.TestCase):
    def test_rtx3050_6gb_goes_quantized(self):
        plan = hw.plan_colpali(profile(gpu(0, "RTX 3050 6GB Laptop", 6.0, 5.2, (8, 6))))
        self.assertEqual(ids(plan), ["int8", "nf4"])
        self.assertIn("bf16-full", plan["skipped"])
        self.assertIsNone(plan["blocked_reason"])
        self.assertEqual(plan["candidates"][0]["batches"], [2, 1])

    def test_t4_15gb_full_precision_batch4_with_fp16_then_emulated_bf16(self):
        plan = hw.plan_colpali(profile(gpu(0, "Tesla T4", 15.0, 14.5, (7, 5))))
        self.assertEqual(ids(plan), ["fp16-full", "bf16-full-emulated", "int8", "nf4"])
        self.assertEqual(plan["candidates"][0]["dtype"], "fp16")
        self.assertEqual(plan["candidates"][0]["batches"], [4, 2, 1])

    def test_kaggle_two_t4_uses_the_gpu_with_most_free_memory_only(self):
        plan = hw.plan_colpali(profile(gpu(0, "Tesla T4", 15.0, 9.0, (7, 5)), gpu(1, "Tesla T4", 15.0, 14.6, (7, 5))))
        self.assertTrue(all(c["device_index"] == 1 for c in plan["candidates"]))

    def test_l4_and_a100_use_native_bf16(self):
        for name, total, cc in (("L4", 24.0, (8, 9)), ("A100", 40.0, (8, 0))):
            plan = hw.plan_colpali(profile(gpu(0, name, total, total - 0.5, cc)))
            self.assertEqual(plan["candidates"][0]["id"], "bf16-full")
            self.assertEqual(plan["candidates"][0]["dtype"], "bf16")

    def test_small_gpu_only_4bit_and_tiny_gpu_blocked(self):
        self.assertEqual(ids(hw.plan_colpali(profile(gpu(0, "4GB", 4.0, 3.8, (8, 6))))), ["nf4"])
        tiny = hw.plan_colpali(profile(gpu(0, "2GB", 2.0, 1.6, (8, 6))))
        self.assertEqual(tiny["candidates"], [])
        self.assertIn("Kaggle/Colab", tiny["blocked_reason"])

    def test_cpu_only_blocked_unless_allowed(self):
        self.assertTrue(hw.plan_colpali(profile())["blocked_reason"])
        plan = hw.plan_colpali(profile(), allow_cpu=True)
        self.assertEqual(ids(plan), ["fp32-cpu"])

    def test_deviations_and_run_class(self):
        nf4 = hw.plan_colpali(profile(gpu(0, "RTX 3050", 6.0, 5.2, (8, 6))))["candidates"][1]
        dev = hw.deviations_for(nf4, 1, "smoke")
        self.assertTrue(any("quantization" in d for d in dev))
        self.assertTrue(any("batch size 1" in d for d in dev))
        self.assertTrue(any("subset 'smoke'" in d for d in dev))
        self.assertEqual(hw.run_class(nf4, "full"), "dev_quantized")
        t4 = hw.plan_colpali(profile(gpu(0, "T4", 15.0, 14.5, (7, 5))))["candidates"][0]
        self.assertEqual(hw.run_class(t4, "full"), "official")
        self.assertEqual(hw.run_class(t4, "reduced"), "dev_reduced")
        self.assertEqual(hw.run_class(t4, "paper_energy"), "official")
        self.assertEqual(len(hw.deviations_for(t4, 4, "paper_energy")), 1)  # a complete subset is not a deviation
        self.assertEqual(len(hw.deviations_for(t4, 4, "full")), 1)  # only the fp16 note

    def test_never_plans_a_batch_larger_than_the_protocol(self):
        plan = hw.plan_colpali(profile(gpu(0, "A100", 80.0, 79.0, (8, 0))))
        self.assertTrue(all(max(c["batches"]) <= hw.PROTOCOL_BATCH for c in plan["candidates"]))


class HfHomeTests(unittest.TestCase):
    def test_moves_cache_to_biggest_drive_when_default_is_small(self):
        home = os.path.expanduser("~")
        env = {}
        out = hw.choose_hf_home(8.0, environ=env, free_gib_by_root={home: 4.6, "D:\\": 52.0, "E:\\": 5.2})
        self.assertEqual(out["hf_home"], os.path.join("D:\\", "hf_cache"))
        self.assertEqual(env["HF_HOME"], out["hf_home"])

    def test_respects_user_setting_and_roomy_default(self):
        home = os.path.expanduser("~")
        self.assertEqual(hw.choose_hf_home(environ={"HF_HOME": "X:/c"})["hf_home"], "X:/c")
        self.assertIsNone(hw.choose_hf_home(8.0, environ={}, free_gib_by_root={home: 100.0})["hf_home"])


if __name__ == "__main__":
    unittest.main()
