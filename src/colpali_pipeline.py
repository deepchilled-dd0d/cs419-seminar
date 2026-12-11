"""System B of the RE-05 comparison: a released ColPali checkpoint applied to the page images.

Late interaction (paper Sec. 4.1):  s(q, d) = sum_i max_j <q_i, d_j>  over the full multi-vector
page embedding (no pooling or compression). Every page is encoded by the same fixed-size
image pipeline, so all pages have the same number of vectors (1030 x 128 for this checkpoint).

The model configuration is chosen automatically (``hardware.plan_colpali``): candidates are loaded
and *probed with a real batch*; CUDA out-of-memory or non-finite embeddings move on to the next
candidate / smaller batch, and every attempt is written to the run metadata.
"""
from __future__ import annotations

import gc
import importlib.metadata as importlib_metadata
import os
import time
from pathlib import Path

import hardware
import retrieval_common as rc

CHECKPOINT = "vidore/colpali-v1.3-hf"
CHECKPOINT_REVISION = "133a9eb02947310513f52f8f0d39d622e0eab8dc"
#: The checkpoint was trained with this query prefix, but the processor's class default is
#: "Question: " (model card note) -- it is set explicitly and verified on the token ids.
QUERY_PREFIX = "Query: "
WARMUP_PAGES, WARMUP_QUERIES, QUERY_PASSES = 4, 3, 5
#: Modules kept in full precision when quantizing. Only the language model is quantized: quantizing the final
#: projection head (``embedding_proj_layer``) makes ``embeddings.norm()`` fail with a Byte tensor, and the vision
#: tower / projector matter for fine page detail (verified with transformers 5.27 + bitsandbytes 0.50.2).
QUANT_SKIP_MODULES = ["embedding_proj_layer", "vlm.multi_modal_projector", "vlm.vision_tower"]  # full dotted names
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"

# transformers >= 5 downloads "hub kernels" (rotary / activation) from the Hugging Face Hub for every layer
# when the `kernels` package is installed. Unauthenticated this hits the API rate limit (HTTP 429), slows the
# load to minutes and made quantized loads fail (verified with transformers 5.27). It also makes numerics and
# timings depend on kernels fetched from the network, so it is switched off before transformers is imported.
os.environ.setdefault("USE_HUB_KERNELS", "NO")


class QueryPrefixError(RuntimeError):
    """The checkpoint's query prefix is not applied by this transformers version (fatal, not a memory issue)."""


class NonFiniteEmbeddings(RuntimeError):
    """Embeddings contained NaN/inf (typically fp16 overflow); try another dtype."""


# ---------------------------------------------------------------------------- loading
def _torch():
    import torch

    return torch


def load_model(cfg, log=print):
    """Load ``(model, processor)`` for one candidate configuration."""
    torch = _torch()
    rc.init_network()                     # OS certificate store (corporate proxies / antivirus)
    from transformers import ColPaliForRetrieval, ColPaliProcessor

    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    kwargs = {"revision": CHECKPOINT_REVISION,
              "device_map": {"": cfg["device_index"]} if cfg["device_index"] is not None else "cpu"}
    if cfg["quant"]:
        from transformers import BitsAndBytesConfig

        if cfg["quant"] == "int8":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=QUANT_SKIP_MODULES)
        else:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                llm_int8_skip_modules=QUANT_SKIP_MODULES,
                bnb_4bit_compute_dtype=dtypes[cfg["compute_dtype"]])
    log(f"loading {CHECKPOINT}@{CHECKPOINT_REVISION[:8]} as {cfg['id']} ...")
    try:                                   # transformers >= 4.56 / 5.x
        model = ColPaliForRetrieval.from_pretrained(CHECKPOINT, dtype=dtypes[cfg["dtype"]], **kwargs)
    except TypeError:                      # older releases
        model = ColPaliForRetrieval.from_pretrained(CHECKPOINT, torch_dtype=dtypes[cfg["dtype"]], **kwargs)
    model.eval()
    processor = ColPaliProcessor.from_pretrained(CHECKPOINT, revision=CHECKPOINT_REVISION)
    processor.query_prefix = QUERY_PREFIX
    return model, processor


def verify_query_prefix(processor):
    """Fail loudly if the query prefix is not really part of the encoded query."""
    ids = processor(text=["probe"])["input_ids"][0]
    text = processor.tokenizer.decode(ids)
    if (QUERY_PREFIX + "probe") not in text:
        raise QueryPrefixError(f"query prefix {QUERY_PREFIX!r} is not applied by this transformers version: {text!r}. "
                               "Install transformers>=5 (see src/requirements.txt).")
    return text


def _free_gpu():
    gc.collect()
    torch = _torch()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# -------------------------------------------------------------------------- encoding
def encode_pages(model, processor, images, batch_size, log=None, log_every=200):
    """Encode PIL images -> tensor ``[N, P, D]`` on the model's device (no padding needed).

    ``log`` (optional) reports progress every ``log_every`` pages; a log call costs microseconds.
    """
    torch = _torch()
    chunks = []
    for i in range(0, len(images), batch_size):
        batch = processor(images=images[i:i + batch_size]).to(model.device)
        with torch.no_grad():
            chunks.append(model(**batch).embeddings)
        done = min(i + batch_size, len(images))
        if log and (done // log_every > i // log_every or done == len(images)):
            log(f"  encoded {done}/{len(images)} pages")
    lengths = {c.shape[1] for c in chunks}
    if len(lengths) != 1:
        raise RuntimeError(f"pages have different vector counts {lengths}; padding is not implemented")
    return torch.cat(chunks, dim=0)


def encode_query(model, processor, text):
    torch = _torch()
    batch = processor(text=[text]).to(model.device)
    with torch.no_grad():
        return model(**batch).embeddings[0]


def maxsim_scores(query_emb, pages_fp32):
    """``s(q,d) = sum_i max_j <q_i, d_j>`` for every page; ``query_emb [Lq,D]``, ``pages [N,P,D]``."""
    torch = _torch()
    sims = torch.einsum("qd,npd->nqp", query_emb.float(), pages_fp32)
    return sims.max(dim=-1).values.sum(dim=-1)


def _check_finite(emb):
    torch = _torch()
    if not bool(torch.isfinite(emb).all()):
        raise NonFiniteEmbeddings("non-finite values in embeddings")


# -------------------------------------------------------- automatic configuration
def select_and_load(plan, probe_images, queries_probe, forced_id=None, forced_batch=None, log=print):
    """Walk the candidate ladder; return ``(model, processor, cfg, batch_size, attempts)``."""
    torch = _torch()
    attempts = []
    for cfg in plan["candidates"]:
        if forced_id and cfg["id"] != forced_id:
            continue
        batches = [forced_batch] if forced_batch else cfg["batches"]
        model = processor = None
        try:
            t0 = time.perf_counter()
            model, processor = load_model(cfg, log)
            load_seconds = time.perf_counter() - t0
            prefix_text = verify_query_prefix(processor)
            for bs in batches:
                try:
                    emb = encode_pages(model, processor, probe_images[:bs], bs)
                    _check_finite(emb)
                    _check_finite(encode_query(model, processor, queries_probe))
                    attempts.append({"config": cfg["id"], "batch_size": bs, "outcome": "ok"})
                    log(f"selected {cfg['id']} with page batch size {bs}")
                    return model, processor, cfg, bs, attempts, {"load_seconds": load_seconds,
                                                                 "prefix_check": prefix_text}
                except torch.cuda.OutOfMemoryError:
                    attempts.append({"config": cfg["id"], "batch_size": bs, "outcome": "cuda_out_of_memory"})
                    log(f"{cfg['id']} batch {bs}: out of memory, trying a smaller batch")
                    _free_gpu()
                except NonFiniteEmbeddings:
                    attempts.append({"config": cfg["id"], "batch_size": bs, "outcome": "non_finite_embeddings"})
                    log(f"{cfg['id']}: non-finite embeddings, trying the next configuration")
                    break
        except torch.cuda.OutOfMemoryError:
            attempts.append({"config": cfg["id"], "batch_size": None, "outcome": "cuda_out_of_memory_on_load"})
            log(f"{cfg['id']}: out of memory while loading")
        except QueryPrefixError:
            raise
        except Exception as exc:  # e.g. bitsandbytes missing/unsupported: keep trying other candidates
            attempts.append({"config": cfg["id"], "batch_size": None, "outcome": f"error: {type(exc).__name__}: {exc}"[:300]})
            log(f"{cfg['id']}: failed to load ({type(exc).__name__}: {exc})")
        model = processor = None
        _free_gpu()
    raise SystemExit("No ColPali configuration fits this machine. Attempts: " + repr(attempts))


# --------------------------------------------------------------------------- main run
def run(subset="full", out_dir=None, index_reps=3, batch_size=None, force_config=None, allow_cpu=False,
        notebook_version=None, manifest_path=rc.MANIFEST_PATH, parquet_path=None, plan_only=False,
        session_id=None):
    started_utc, git = rc.utc_now(), rc.git_state()
    hf = hardware.choose_hf_home()          # must happen before transformers / huggingface_hub are used
    if "torch" in __import__("sys").modules:
        _free_gpu()                         # a previous task's model in the same process must not shrink the plan
    startup_messages = []

    def log_startup(message):
        startup_messages.append(message)
        print(message, flush=True)

    manifest = rc.load_manifest(manifest_path)
    queries, pages = rc.select_subset(manifest, subset)
    qrels = rc.qrels_for(manifest, queries)
    profile = hardware.detect_environment()
    plan = hardware.plan_colpali(profile, allow_cpu=allow_cpu)
    log_startup("hardware / plan:\n" + hardware.describe_plan(profile, plan))
    log_startup(f"Hugging Face cache: {hf['reason']}" + (f" -> {hf['hf_home']}" if hf["hf_home"] else ""))
    if plan_only:
        return {"profile": profile, "plan": plan}
    if plan["blocked_reason"]:
        raise SystemExit(plan["blocked_reason"])
    torch = _torch()

    if batch_size is not None and not 1 <= batch_size <= hardware.PROTOCOL_BATCH:
        raise ValueError(f"page batch size must be between 1 and {hardware.PROTOCOL_BATCH}")
    log_startup("loading pinned page images (hash-checked)...")
    images_by_id = rc.load_page_images(manifest, pages, parquet_path)
    page_ids = [p["page_id"] for p in pages]
    images = [images_by_id[pid] for pid in page_ids]

    model, processor, cfg, bs, attempts, load_info = select_and_load(
        plan, images, queries[0]["query"], forced_id=force_config, forced_batch=batch_size, log=log_startup)
    device = cfg["device"]
    deviations = hardware.deviations_for(cfg, bs, subset)
    run_class = hardware.run_class(cfg, subset)
    paths = rc.result_paths("colpali", subset, out_dir, run_class=run_class)
    log = rc.setup_logger(paths["log"], "colpali", startup_messages=startup_messages).info
    log(f"run_class={run_class}; deviations: {deviations or 'none'}")

    # ---------------- indexing: warm-up (discarded), then repetitions of the whole pool
    encode_pages(model, processor, images[:WARMUP_PAGES], bs)
    index_times, index_peaks, first_emb, emb = [], [], None, None
    for rep in range(max(1, index_reps)):
        log(f"indexing repetition {rep + 1}/{max(1, index_reps)} ({len(images)} pages, batch {bs})")
        emb = None                              # free the previous repetition (the first one stays in first_emb)
        rc.reset_peak_memory(device)
        with rc.Timer(device) as t:
            emb = encode_pages(model, processor, images, bs, log=log)
        index_times.append(t.seconds)
        index_peaks.append(rc.read_peak_memory(device))
        first_emb = emb if first_emb is None else first_emb
    # max |difference| between the first and last repetition, in slices (a full float32 copy of 977 pages is 0.5 GB)
    drift = max(float((emb[i:i + 64].float() - first_emb[i:i + 64].float()).abs().max())
                for i in range(0, emb.shape[0], 64))
    first_emb = None
    _check_finite(emb)
    n_vec, dim = emb.shape[1], emb.shape[2]
    stored_bytes = emb.numel() * emb.element_size()
    artifact_dir = Path(out_dir) / "artifacts" if out_dir else ARTIFACT_DIR
    index_file = artifact_dir / paths["artifact_name"]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    torch.save(emb.cpu(), index_file)
    pages_fp32 = emb.float()                # scoring copy (not part of the stored index size)

    # ---------------- querying: warm-up, then QUERY_PASSES passes at batch size 1
    for q in queries[:WARMUP_QUERIES]:
        maxsim_scores(encode_query(model, processor, q["query"]), pages_fp32)
    rc.reset_peak_memory(device)
    enc_t, score_t, total_t, rankings, changed = [], [], [], None, 0
    for _ in range(QUERY_PASSES):
        current = {}
        for q in queries:
            with rc.Timer(device) as te:
                qe = encode_query(model, processor, q["query"])
            with rc.Timer(device) as ts:
                scores = maxsim_scores(qe, pages_fp32).cpu().tolist()
                ranked = rc.rank_pages(dict(zip(page_ids, scores)))
            enc_t.append(te.seconds)
            score_t.append(ts.seconds)
            total_t.append(te.seconds + ts.seconds)
            current[q["query_id"]] = ranked
        if rankings is None:
            rankings = current
        else:
            changed += sum(1 for qid in current if [p for p, _ in current[qid]] != [p for p, _ in rankings[qid]])
    query_peak = rc.read_peak_memory(device)
    rc.validate_rankings(rankings, queries, pages)

    # ---------------- cross-check our MaxSim against the library's score_retrieval (untimed)
    crosscheck = None
    if hasattr(processor, "score_retrieval"):
        diffs = []
        for q in queries[:2]:
            qe = encode_query(model, processor, q["query"])
            ours = maxsim_scores(qe, pages_fp32).cpu()
            lib = processor.score_retrieval(qe.unsqueeze(0), emb)[0].float().cpu()
            diffs.append(float((ours - lib).abs().max() / lib.abs().max().clamp(min=1e-6)))
        crosscheck = {"max_relative_difference": max(diffs), "queries_checked": len(diffs)}

    # ---------------- outputs
    rankings_sha256 = rc.write_json(paths["rankings"], rc.rankings_to_json(rankings))
    n = len(pages)
    meta = rc.run_header("colpali", subset, manifest, profile, run_class, deviations, notebook_version,
                         session_id=session_id, started_utc=started_utc, git=git)
    meta.update({
        "model": {"checkpoint": CHECKPOINT, "revision": CHECKPOINT_REVISION, "query_prefix": QUERY_PREFIX,
                  "prefix_check_decoded": load_info["prefix_check"], "config": cfg["id"], "quantization": cfg["quant"],
                  "dtype": cfg["dtype"], "compute_dtype": cfg["compute_dtype"], "device": device,
                  "page_batch_size": bs, "protocol_batch_size": hardware.PROTOCOL_BATCH,
                  "model_load_seconds_excluded_from_timing": load_info["load_seconds"],
                  "transformers": _ver("transformers"), "torch": torch.__version__,
                  "use_hub_kernels_env": os.environ.get("USE_HUB_KERNELS")},
        "config_selection": {"attempts": attempts, "hf_cache": hf,
                             "plan_skipped": plan.get("skipped", [])},
        "timing": {
            "indexing": {"repetitions": len(index_times), "warmup_pages": WARMUP_PAGES,
                         "total_seconds": rc.summarize(index_times),
                         "per_page_seconds_mean": rc.summarize(index_times)["mean"] / n,
                         "boundary": "decoded page images -> processor + forward pass -> embeddings on device "
                                     "(model load and JPEG decode excluded)",
                         "peak_gpu_memory_per_repetition": index_peaks,
                         "embedding_drift_between_repetitions_max_abs": drift},
            "query": {"passes": QUERY_PASSES, "warmup_queries": WARMUP_QUERIES, "batch_size": 1,
                      "n_measurements": len(total_t), "encode_seconds": rc.summarize(enc_t),
                      "score_seconds": rc.summarize(score_t), "total_seconds": rc.summarize(total_t),
                      "peak_gpu_memory": query_peak,
                      "queries_whose_ranking_changed_between_passes": changed,
                      "boundary": "query string -> encode -> MaxSim over the pool -> sorted ranking"},
        },
        "index_size": {"vectors_per_page": n_vec, "dimension": dim, "dtype": str(emb.dtype),
                       "in_memory_bytes": stored_bytes, "on_disk_bytes": os.path.getsize(index_file),
                       "kib_per_page": stored_bytes / n / 1024,
                       "paper_kib_per_page": 257.5, "file": rc.rel_path(index_file)},
        "maxsim_crosscheck_vs_processor_score_retrieval": crosscheck,
        "ties": rc.tie_stats(rankings, qrels),
        "gold_ranks": rc.gold_ranks(rankings, qrels),
        "sanity_metrics_not_official": rc.quick_metrics(rankings, qrels),
        "outputs": {"rankings": rc.rel_path(paths["rankings"]), "log": rc.rel_path(paths["log"]),
                    "rankings_sha256": rankings_sha256},
    })
    rc.write_json(paths["metadata"], meta)
    log(f"sanity only (official metric = RE-06): {meta['sanity_metrics_not_official']}")
    log(f"wrote {paths['rankings']} and {paths['metadata']}")
    return meta


def _ver(name):
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None
