from __future__ import annotations

import argparse
from pathlib import Path
import sys

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from batch_solve import DEFAULT_OUT_JSONL, batch_solve
from download_charts import DEFAULT_OUT_DIR, DEFAULT_REPO, download_charts
from mai_solver.hand_solver import SolverConfig


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download a batch of simai files and run the C++ hand solver on all of them."
    )
    parser.add_argument("--repo", default=DEFAULT_REPO, help=f"GitHub repo 'owner/name' (default: {DEFAULT_REPO}).")
    parser.add_argument("--branch", default=None, help="Branch name (auto-detected if omitted).")
    parser.add_argument("-n", "--count", type=int, default=75, help="Number of simai files to download (default: 75).")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_OUT_DIR, help=f"Raw download directory (default: {DEFAULT_OUT_DIR}).")
    parser.add_argument("-o", "--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL, help=f"Output JSONL path (default: {DEFAULT_OUT_JSONL}).")
    parser.add_argument("--parquet", type=Path, default=None, help="Optional Parquet output path (e.g. data/processed/features.parquet).")
    parser.add_argument("--include-placements", action="store_true", help="Include full per-note hand_placements in output.")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading and solve files already in --raw-dir.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent download threads (default: 8).")
    parser.add_argument("--top-n", type=int, default=3, help="Top-N local bottlenecks per category (default: 3).")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    if not args.skip_download:
        download_charts(
            repo=args.repo,
            out_dir=args.raw_dir,
            count=args.count,
            branch=args.branch,
            workers=args.workers,
        )

    cfg = SolverConfig()
    cfg.top_n_bottlenecks = args.top_n

    batch_solve(
        input_dir=args.raw_dir,
        out_jsonl=args.out_jsonl,
        parquet_path=args.parquet,
        config=cfg,
        include_placements=args.include_placements,
    )


if __name__ == "__main__":
    main()
