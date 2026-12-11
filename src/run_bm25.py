"""CLI for the BM25 baseline (RE-05).  Example:  python src/run_bm25.py --subset smoke"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bm25_pipeline  # noqa: E402
import retrieval_common as rc  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", default="full",
                    help="subset of the manifest (Energy: smoke | reduced | full | paper_energy; default: full)")
    ap.add_argument("--manifest", default=str(rc.MANIFEST_PATH), help="manifest file (default: the Energy manifest)")
    ap.add_argument("--task", choices=rc.PAPER_TASKS,
                    help="shortcut for --manifest/--subset: a ViDoRe practical task in the paper setting")
    ap.add_argument("--mode", choices=("paper", "smoke"), default="paper", help="with --task: paper (default) or smoke")
    ap.add_argument("--out-dir", help="write results here instead of docs/results")
    ap.add_argument("--index-reps", type=int, default=3, help="repetitions of tokenize+index build")
    ap.add_argument("--force-ocr", action="store_true", help="ignore the OCR cache and re-OCR every page")
    ap.add_argument("--ocr-workers", type=int, default=None,
                    help="parallel single-threaded Tesseract processes (default: min(CPUs, 8); 1 = sequential)")
    ap.add_argument("--variants", nargs="+", choices=sorted(bm25_pipeline.VARIANTS), default=["page", "chunk"],
                    help="page = whole-page BM25 ('bm25'); chunk = paper-like chunks + max-pooling ('bm25_chunk')")
    ap.add_argument("--parquet", help="local copy of the pinned parquet file (skips download)")
    ap.add_argument("--session-id", help="shared identifier when BM25 and ColPali are run as one paired session")
    ap.add_argument("--notebook-version", help="free text recorded in the run metadata (e.g. Kaggle version)")
    a = ap.parse_args(argv)
    if a.task:
        a.manifest, a.subset = rc.resolve_task(a.task, a.mode)
    return bm25_pipeline.run(subset=a.subset, manifest_path=a.manifest, out_dir=a.out_dir, index_reps=a.index_reps, force_ocr=a.force_ocr,
                             notebook_version=a.notebook_version, parquet_path=a.parquet,
                             ocr_workers=a.ocr_workers, variants=tuple(a.variants),
                             session_id=a.session_id)


if __name__ == "__main__":
    main()
