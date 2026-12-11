"""CLI for the ColPali system (RE-05).

Examples:
  python src/run_colpali.py --plan-only          # just show the detected hardware and the plan
  python src/run_colpali.py --subset smoke       # 3 queries / 10 pages, pipeline check
  python src/run_colpali.py --subset full        # official run (use an fp16/bf16 GPU: Kaggle/Colab)
  python src/run_colpali.py --task government_reports        # another ViDoRe task, paper setting (100 / ~970)
  python src/run_colpali.py --task government_reports --mode smoke
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import colpali_pipeline  # noqa: E402
import retrieval_common as rc  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", default="full",
                    help="subset of the manifest (Energy: smoke | reduced | full | paper_energy; default: full)")
    ap.add_argument("--manifest", default=str(rc.MANIFEST_PATH), help="manifest file (default: the Energy manifest)")
    ap.add_argument("--task", choices=rc.PAPER_TASKS,
                    help="shortcut for --manifest/--subset: a ViDoRe practical task in the paper setting")
    ap.add_argument("--mode", choices=("paper", "smoke"), default="paper", help="with --task: paper (default) or smoke")
    ap.add_argument("--out-dir", help="write results here instead of docs/results")
    ap.add_argument("--index-reps", type=int, default=3, help="repetitions of the whole-pool indexing pass")
    ap.add_argument("--batch-size", type=int, help="force the page batch size (default: automatic)")
    ap.add_argument("--force-config", help="only try this candidate (e.g. bf16-full, fp16-full, int8, nf4)")
    ap.add_argument("--allow-cpu", action="store_true", help="allow a very slow CPU run (smoke tests only)")
    ap.add_argument("--plan-only", action="store_true", help="print detected hardware and plan, then exit")
    ap.add_argument("--parquet", help="local copy of the pinned parquet file (skips download)")
    ap.add_argument("--session-id", help="shared identifier when BM25 and ColPali are run as one paired session")
    ap.add_argument("--notebook-version", help="free text recorded in the run metadata (e.g. Kaggle version)")
    a = ap.parse_args(argv)
    if a.task:
        a.manifest, a.subset = rc.resolve_task(a.task, a.mode)
    return colpali_pipeline.run(subset=a.subset, manifest_path=a.manifest, out_dir=a.out_dir, index_reps=a.index_reps, batch_size=a.batch_size,
                                force_config=a.force_config, allow_cpu=a.allow_cpu, notebook_version=a.notebook_version,
                                parquet_path=a.parquet, plan_only=a.plan_only,
                                session_id=a.session_id)


if __name__ == "__main__":
    main()
