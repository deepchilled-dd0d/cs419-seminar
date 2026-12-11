"""Hardware / platform detection and automatic ColPali configuration (task RE-05).

Two layers:

* ``detect_environment()`` looks at the machine (Kaggle / Colab / local, GPUs, free VRAM,
  compute capability, RAM, disk) and returns a plain ``dict`` ("profile").
* ``plan_colpali(profile)`` is a *pure function* of that profile. It returns the ordered list
  of model configurations to try, best fidelity first. Because it only reads a dict it can be
  unit-tested with fake profiles (see ``src/tests/test_hardware_plan.py``).

Policy (docs/summary/evaluation_protocol.tex, Sec. "Timing and resource protocol"):
the protocol reference is full precision (bf16 where the GPU supports it, else fp16) with
page batch size 4. The automation only ever steps *down* from that reference and every
step is reported through ``deviations_for()``; it never picks a larger batch to go faster.
Quantized runs are therefore labelled ``dev_quantized`` and are not official results.
"""
from __future__ import annotations

import importlib.metadata as importlib_metadata
import os
import platform
import shutil
import string
import subprocess
import sys

GIB = 1024 ** 3

#: Approximate resident weight size of the ColPali-3B model per precision, in GiB.
# int8 / nf4 quantize only the language model (measured on an RTX 3050: int8 3.61 GiB, nf4 2.71 GiB).
WEIGHT_GIB = {"bf16": 5.9, "fp16": 5.9, "int8": 3.7, "nf4": 2.8, "fp32": 11.8}
#: Weights + this much headroom (CUDA context, activations) must fit in *free* VRAM for a
#: candidate to be tried at all. The real batch size is then found by probing, not guessed.
HEADROOM_GIB = 0.8
#: Subsets that count as a complete evaluation (everything else is smoke / fallback and labelled dev_*).
OFFICIAL_SUBSETS = ("full", "paper_energy")


def is_official_subset(subset):
    """``full`` (25 / 100) and every paper-aligned ``paper_<task>`` subset are complete evaluations."""
    return subset in OFFICIAL_SUBSETS or subset.startswith("paper_")
#: Reference page batch size of the protocol (paper Appendix B.4).
PROTOCOL_BATCH = 4
#: Disk needed for the model weights plus the dataset parquet in the Hugging Face cache.
HF_CACHE_NEEDED_GIB = 8.0

_LIB_NAMES = [
    "torch", "transformers", "accelerate", "bitsandbytes", "rank_bm25", "pytesseract",
    "pillow", "numpy", "pyarrow", "huggingface_hub", "psutil",
]


# --------------------------------------------------------------------------- detection
def detect_platform():
    """Return ``"kaggle"``, ``"colab"`` or ``"local"``."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.isdir("/kaggle/working"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") or "google.colab" in sys.modules:
        return "colab"
    return "local"


def _lib_versions():
    versions = {}
    for name in _LIB_NAMES:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _ram_gib():
    try:
        import psutil

        return round(psutil.virtual_memory().total / GIB, 1)
    except Exception:  # psutil missing: not essential
        return None


def detect_gpus():
    """List CUDA GPUs with total/free memory and compute capability. Empty list if none."""
    try:
        import torch
    except Exception:
        return [], None
    if not torch.cuda.is_available():
        return [], torch.__version__
    gpus = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        major, minor = torch.cuda.get_device_capability(i)
        gpus.append({
            "index": i,
            "name": torch.cuda.get_device_name(i),
            "total_gib": round(total / GIB, 2),
            "free_gib": round(free / GIB, 2),
            "compute_capability": [major, minor],
            # Ampere (8.0) and newer have native bfloat16; T4 (7.5) / P100 (6.0) do not.
            "bf16_native": major >= 8,
        })
    return gpus, torch.__version__


def detect_environment(cache_dir=None):
    """Collect everything that matters for choosing a configuration and for the metadata."""
    gpus, torch_version = detect_gpus()
    cuda_version = None
    try:
        import torch

        cuda_version = torch.version.cuda
    except Exception:
        pass
    probe_path = cache_dir or os.path.expanduser("~")
    try:
        disk_free = round(shutil.disk_usage(probe_path).free / GIB, 1)
    except OSError:
        disk_free = None
    driver_version = None
    if gpus:
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True, stderr=subprocess.DEVNULL, timeout=5,
            )
            driver_version = next((line.strip() for line in output.splitlines() if line.strip()), None)
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        "platform": detect_platform(),
        "kaggle_kernel_run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_gib": _ram_gib(),
        "disk_free_gib_at_cache": disk_free,
        "torch": torch_version,
        "cuda_runtime": cuda_version,
        "cuda_driver_version": driver_version,
        "gpus": gpus,
        "libs": _lib_versions(),
    }


def choose_hf_home(needed_gib=HF_CACHE_NEEDED_GIB, environ=None, free_gib_by_root=None):
    """Decide where the Hugging Face cache should live. Call before importing transformers.

    Respects an explicit ``HF_HOME`` / ``HF_HUB_CACHE``. Otherwise keeps the default location
    if it has room, and on Windows falls back to the drive with the most free space (the
    default drive is often small). ``free_gib_by_root`` lets tests inject fake drives.
    Returns ``{"hf_home": path-or-None, "reason": str}`` and sets ``HF_HOME`` when it moves it.
    """
    env = os.environ if environ is None else environ
    if env.get("HF_HOME") or env.get("HF_HUB_CACHE"):
        return {"hf_home": env.get("HF_HOME") or env.get("HF_HUB_CACHE"), "reason": "set by user"}
    default_root = os.path.expanduser("~")
    if free_gib_by_root is None:
        free_gib_by_root = {}
        roots = [default_root]
        if os.name == "nt":
            roots += [f"{c}:\\" for c in string.ascii_uppercase if os.path.exists(f"{c}:\\")]
        for root in roots:
            try:
                free_gib_by_root[root] = shutil.disk_usage(root).free / GIB
            except OSError:
                pass
    if free_gib_by_root.get(default_root, 0) >= needed_gib:
        return {"hf_home": None, "reason": f"default cache has >= {needed_gib} GiB free"}
    candidates = {r: f for r, f in free_gib_by_root.items() if r != default_root and f >= needed_gib}
    if not candidates:
        return {"hf_home": None, "reason": f"no drive with >= {needed_gib} GiB free; downloads may fail"}
    best = max(candidates, key=candidates.get)
    path = os.path.join(best, "hf_cache")
    env["HF_HOME"] = path
    return {"hf_home": path, "reason": f"default drive too small; using {best} ({candidates[best]:.0f} GiB free)"}


# ------------------------------------------------------------------------------ planning
def _candidate(cid, quant, dtype, compute_dtype, device_index, free_gib):
    weights = WEIGHT_GIB[quant or dtype]
    return {
        "id": cid,
        "quant": quant,              # None | "int8" | "nf4"
        "dtype": dtype,              # dtype of the non-quantized parameters: bf16 | fp16 | fp32
        "compute_dtype": compute_dtype,
        "device": f"cuda:{device_index}" if device_index is not None else "cpu",
        "device_index": device_index,
        "batches": [PROTOCOL_BATCH, 2, 1] if quant is None and device_index is not None
        else ([2, 1] if device_index is not None else [1]),
        "weights_gib": weights,
        "free_gib": free_gib,
    }


def plan_colpali(profile, allow_cpu=False):
    """Ordered candidate configurations for this machine, best fidelity first.

    Each candidate is tried in order by loading it and probing real batches; the first one
    that loads, does not run out of memory and yields finite embeddings is used (see
    ``colpali_pipeline.select_and_load``). This function only prunes candidates that cannot
    possibly fit in the *free* VRAM of the GPU with the most free memory.

    Returns ``{"candidates": [...], "device": ..., "blocked_reason": str|None}``.
    """
    gpus = profile.get("gpus") or []
    if not gpus:
        if not allow_cpu:
            return {
                "candidates": [], "device": None,
                "blocked_reason": "no CUDA GPU detected. ColPali (3B) needs a GPU; use Kaggle/Colab "
                                  "or pass --allow-cpu for a (very slow) smoke test only.",
            }
        return {"candidates": [_candidate("fp32-cpu", None, "fp32", "fp32", None, None)],
                "device": "cpu", "blocked_reason": None}

    gpu = max(gpus, key=lambda g: g["free_gib"])  # one GPU only: deterministic, fair timing
    free = gpu["free_gib"]
    native = "bf16" if gpu.get("bf16_native") else "fp16"
    candidates = [_candidate(f"{native}-full", None, native, native, gpu["index"], free)]
    if native == "fp16":
        # T4 / P100: fp16 can overflow in Gemma; bf16 is emulated (slower) but safe.
        candidates.append(_candidate("bf16-full-emulated", None, "bf16", "bf16", gpu["index"], free))
    candidates.append(_candidate("int8", "int8", native, native, gpu["index"], free))
    candidates.append(_candidate("nf4", "nf4", native, native, gpu["index"], free))

    feasible = [c for c in candidates if c["weights_gib"] + HEADROOM_GIB <= free]
    reason = None
    if not feasible:
        reason = (f"GPU '{gpu['name']}' has only {free:.1f} GiB free; even 4-bit weights "
                  f"({WEIGHT_GIB['nf4']} GiB) + headroom do not fit. Use Kaggle/Colab.")
    return {"candidates": feasible, "device": gpu["name"], "blocked_reason": reason,
            "skipped": [c["id"] for c in candidates if c not in feasible]}


def deviations_for(config, batch_size, subset, workers=None):
    """Human-readable list of every deviation from the protocol reference for a final run."""
    out = []
    if config["quant"]:
        out.append(f"{config['quant']} quantization (bitsandbytes) instead of full precision; "
                   "embeddings differ from the reference, results are dev-only")
    if config["id"] == "bf16-full-emulated":
        out.append("bfloat16 emulated on a GPU without native bf16 (timing not representative)")
    if config["id"] == "fp32-cpu":
        out.append("CPU float32 run; timings not comparable")
    if config["dtype"] == "fp16" and not config["quant"]:
        out.append("float16 instead of bfloat16 (GPU has no native bf16); allowed by the protocol")
    if batch_size != PROTOCOL_BATCH:
        out.append(f"page batch size {batch_size} instead of the protocol's {PROTOCOL_BATCH} "
                   "(limited by free memory)")
    if not is_official_subset(subset):
        out.append(f"subset '{subset}' instead of the full subset; must be labelled as such")
    if workers and workers > 1:
        out.append(f"{workers} OCR workers: indexing time is not a sequential per-page time")
    return out


def run_class(config, subset):
    """``official`` only for full-precision runs on the full subset; everything else is dev."""
    if config["quant"]:
        return "dev_quantized"
    if config["id"] == "fp32-cpu":
        return "dev_cpu"
    return "official" if is_official_subset(subset) else f"dev_{subset}"


def describe_plan(profile, plan):
    """Printable summary used at the top of the notebooks/CLIs."""
    lines = [f"platform: {profile['platform']} | python {profile['python']} | "
             f"RAM {profile['ram_gib']} GiB | CPUs {profile['cpu_count']}"]
    if profile["gpus"]:
        for g in profile["gpus"]:
            lines.append(f"GPU {g['index']}: {g['name']} | {g['total_gib']} GiB total, "
                         f"{g['free_gib']} GiB free | cc {g['compute_capability'][0]}.{g['compute_capability'][1]}"
                         f" | native bf16: {g['bf16_native']}")
    else:
        lines.append("GPU: none detected")
    if plan["blocked_reason"]:
        lines.append("BLOCKED: " + plan["blocked_reason"])
    for c in plan["candidates"]:
        lines.append(f"  try {c['id']:<20} weights ~{c['weights_gib']} GiB, batch sizes {c['batches']}")
    if plan.get("skipped"):
        lines.append("  skipped (cannot fit): " + ", ".join(plan["skipped"]))
    return "\n".join(lines)


if __name__ == "__main__":
    prof = detect_environment()
    print(describe_plan(prof, plan_colpali(prof)))
