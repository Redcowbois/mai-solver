from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1]
for _p in (_SRC_DIR, _SRC_DIR / "parser"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from main import solve_simai_file
from mai_solver.hand_solver import SolverConfig

DEFAULT_IN_DIR = Path("data/raw/corpus")
DEFAULT_OUT_JSONL = Path("data/processed/solved_charts.jsonl")


def discover_simai_files(input_dir: Path) -> list[Path]:
    """Recursively find all .txt and .simai files in `input_dir`."""
    files = [
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".txt", ".simai"}
    ]
    files.sort()
    return files


def _try_write_parquet(records: list[dict[str, Any]], parquet_path: Path) -> bool:
    """Export records to Parquet if pyarrow or pandas is installed."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist(records)
        pq.write_table(table, parquet_path, compression="snappy")
        return True
    except ImportError:
        try:
            import pandas as pd

            parquet_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(records).to_parquet(parquet_path, index=False)
            return True
        except ImportError:
            return False


def batch_solve(
    input_dir: Path = DEFAULT_IN_DIR,
    out_jsonl: Path = DEFAULT_OUT_JSONL,
    parquet_path: Path | None = None,
    config: SolverConfig | None = None,
    include_placements: bool = False,
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Run the C++ hand solver on all simai files in `input_dir` and save structured results."""
    cfg = config if config is not None else SolverConfig()
    files = discover_simai_files(input_dir)
    if limit > 0:
        files = files[:limit]

    if not files:
        print(f"No .txt/.simai files found in {input_dir}.")
        return []

    t_start = time.perf_counter()
    records: list[dict[str, Any]] = []
    file_errors: list[tuple[Path, str]] = []
    feasible_count = 0
    infeasible_count = 0
    by_level: dict[str, list[dict[str, Any]]] = defaultdict(list)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for file_path in files:
            try:
                solved = solve_simai_file(
                    file_path,
                    config=cfg,
                    include_placements=include_placements,
                )
            except Exception as exc:
                file_errors.append((file_path, str(exc)))
                continue

            meta = solved["metadata"]
            for chart_entry in solved["charts"]:
                if chart_entry["note_group_count"] == 0:
                    continue

                record: dict[str, Any] = {
                    "source_file": solved["source_file"],
                    "title": meta.get("title", ""),
                    "artist": meta.get("artist", ""),
                    "wholebpm": meta.get("wholebpm", ""),
                    **chart_entry,
                }
                records.append(record)
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")

                if chart_entry["is_feasible"]:
                    feasible_count += 1
                    lvl = str(chart_entry.get("level") or "?")
                    by_level[lvl].append(chart_entry["kinematic_data"])
                else:
                    infeasible_count += 1

    elapsed = time.perf_counter() - t_start
    total_charts = feasible_count + infeasible_count
    feas_pct = (feasible_count / total_charts * 100.0) if total_charts else 0.0

    print(f"\n=== Batch Solve Summary ({elapsed:.2f}s) ===")
    print(f"Files scanned : {len(files)} (parse errors: {len(file_errors)})")
    print(f"Charts solved : {total_charts} | Feasible: {feasible_count} ({feas_pct:.1f}%) | Infeasible: {infeasible_count}")
    print(f"JSONL written : {out_jsonl}")

    if parquet_path is not None and records:
        if _try_write_parquet(records, parquet_path):
            print(f"Parquet saved : {parquet_path}")
        else:
            print("Parquet skipped: install 'pyarrow' (e.g. `uv add pyarrow`) to enable Parquet export.")

    if by_level:
        print("\nAverage Kinematics by Reported Level (feasible charts):")
        print(f"  {'Level':<8s} {'Charts':>6s} {'MeanVel':>9s} {'PeakVel':>9s} {'Cross%':>8s} {'Jacks':>7s} {'PeakNPS':>8s}")
        for lvl in sorted(by_level.keys(), key=lambda s: (len(s), s)):
            items = by_level[lvl]
            n = len(items)
            avg_mv = sum(d["mean_velocity"] for d in items) / n
            avg_pv = sum(d["peak_velocity"] for d in items) / n
            avg_cr = sum(d["crossover_duration_pct"] for d in items) / n
            avg_jk = sum(d["jack_count"] for d in items) / n
            avg_nps = sum(d["peak_rolling_nps"] for d in items) / n
            print(f"  {lvl:<8s} {n:>6d} {avg_mv:>9.5f} {avg_pv:>9.5f} {avg_cr:>7.2f}% {avg_jk:>7.1f} {avg_nps:>8.2f}")

    if file_errors:
        print(f"\nFirst {min(5, len(file_errors))} parse errors:")
        for fp, err in file_errors[:5]:
            print(f"  {fp.name}: {err}")

    return records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch-solve a directory of .simai / maidata.txt files.")
    parser.add_argument("-i", "--input-dir", type=Path, default=DEFAULT_IN_DIR, help=f"Directory of simai files (default: {DEFAULT_IN_DIR}).")
    parser.add_argument("-o", "--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL, help=f"Output JSONL file (default: {DEFAULT_OUT_JSONL}).")
    parser.add_argument("--parquet", type=Path, default=None, help="Optional Parquet output path (requires pyarrow or pandas).")
    parser.add_argument("--include-placements", action="store_true", help="Include full per-note hand_placements arrays in output.")
    parser.add_argument("--limit", type=int, default=0, help="Max files to solve (0 = all).")
    parser.add_argument("--top-n", type=int, default=3, help="Top-N local bottlenecks per category (default: 3).")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = SolverConfig()
    cfg.top_n_bottlenecks = args.top_n

    batch_solve(
        input_dir=args.input_dir,
        out_jsonl=args.out_jsonl,
        parquet_path=args.parquet,
        config=cfg,
        include_placements=args.include_placements,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
