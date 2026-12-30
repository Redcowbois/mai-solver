from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1]
for _p in (_SRC_DIR, _SRC_DIR / "parser"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from main import serialize_kinematics, serialize_placement
from mai_solver.chart_objects import NoteType
from mai_solver.hand_solver import SolverConfig, solve
from simai_parser import parse_chart, parse_maidata_file

DEFAULT_IN_DIR = Path("data/raw")
DEFAULT_OUT_JSONL = Path("data/processed/solved_all_dedup.jsonl")


def discover_simai_files(input_dir: Path) -> list[Path]:
    """Recursively find all .txt and .simai files in `input_dir`."""
    files = [
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".txt", ".simai"}
    ]
    files.sort()
    return files


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_chart_str(chart_str: str) -> str:
    return re.sub(r"\s+", "", chart_str)


def _make_song_id(meta: dict[str, str], file_path: Path) -> str:
    title = meta.get("title", "").strip().lower()
    artist = meta.get("artist", "").strip().lower()
    if title:
        raw = f"{title}__{artist}" if artist else title
        cleaned = re.sub(r"\s+", "_", raw)
        return cleaned
    stem = file_path.parent.name if file_path.name.lower() == "maidata.txt" else file_path.stem
    return stem.strip().lower()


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


def batch_solve_dedup(
    input_dir: Path = DEFAULT_IN_DIR,
    out_jsonl: Path = DEFAULT_OUT_JSONL,
    parquet_path: Path | None = None,
    config: SolverConfig | None = None,
    include_placements: bool = False,
    dedup_by_title_diff: bool = False,
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Recursively solve all simai files under `input_dir`, skipping duplicate files and duplicate charts."""
    cfg = config if config is not None else SolverConfig()
    files = discover_simai_files(input_dir)
    if limit > 0:
        files = files[:limit]

    if not files:
        print(f"No .txt/.simai files found in {input_dir}.")
        return []

    t_start = time.perf_counter()
    seen_file_hashes: set[str] = set()
    seen_chart_hashes: set[str] = set()
    seen_title_diffs: set[tuple[str, int]] = set()

    dup_files = 0
    dup_charts = 0
    non_simai_files = 0
    file_errors: list[tuple[Path, str]] = []
    feasible_count = 0
    infeasible_count = 0
    records: list[dict[str, Any]] = []
    by_level: dict[str, list[dict[str, Any]]] = defaultdict(list)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for file_path in files:
            try:
                file_hash = _sha256_bytes(file_path.read_bytes())
            except OSError as exc:
                file_errors.append((file_path, str(exc)))
                continue

            if file_hash in seen_file_hashes:
                dup_files += 1
                continue
            seen_file_hashes.add(file_hash)

            try:
                parsed = parse_maidata_file(file_path)
            except Exception as exc:
                file_errors.append((file_path, str(exc)))
                continue

            if not parsed["charts"]:
                non_simai_files += 1
                continue

            meta = parsed["metadata"]
            song_id = _make_song_id(meta, file_path)

            for diff_idx in sorted(parsed["charts"].keys()):
                raw_chart = parsed["charts"][diff_idx]
                norm_chart = _normalize_chart_str(raw_chart)
                if not norm_chart:
                    continue

                chart_hash = _sha256_bytes(norm_chart.encode("utf-8"))
                if chart_hash in seen_chart_hashes:
                    dup_charts += 1
                    continue

                title_diff_key = (song_id, diff_idx)
                if dedup_by_title_diff and title_diff_key in seen_title_diffs:
                    dup_charts += 1
                    continue

                try:
                    groups = parse_chart(raw_chart)
                except Exception as exc:
                    file_errors.append((file_path, f"diff {diff_idx}: {exc}"))
                    continue

                if not groups:
                    continue

                seen_chart_hashes.add(chart_hash)
                seen_title_diffs.add(title_diff_key)

                tap_count = sum(1 for g in groups for n in g.notes if n.note_type == NoteType.TAP)
                hold_count = sum(1 for g in groups for n in g.notes if n.note_type == NoteType.HOLD)
                output = solve(groups, cfg)
                kin_dict = serialize_kinematics(output.kinematic_data)

                record: dict[str, Any] = {
                    "song_id": song_id,
                    "chart_hash": chart_hash[:16],
                    "source_file": str(file_path),
                    "title": meta.get("title", ""),
                    "artist": meta.get("artist", ""),
                    "wholebpm": meta.get("wholebpm", ""),
                    "difficulty": diff_idx,
                    "level": parsed["levels"].get(diff_idx),
                    "note_group_count": len(groups),
                    "tap_count": tap_count,
                    "hold_count": hold_count,
                    "is_feasible": output.is_feasible,
                    "kinematic_data": kin_dict,
                }
                if include_placements:
                    record["hand_placements"] = [serialize_placement(p) for p in output.hand_placements]

                records.append(record)
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")

                if output.is_feasible:
                    feasible_count += 1
                    lvl = str(record["level"] or "?")
                    by_level[lvl].append(kin_dict)
                else:
                    infeasible_count += 1

    elapsed = time.perf_counter() - t_start
    total_charts = feasible_count + infeasible_count
    feas_pct = (feasible_count / total_charts * 100.0) if total_charts else 0.0

    print(f"\n=== Deduplicated Batch Solve Summary ({elapsed:.2f}s) ===")
    print(f"Files scanned    : {len(files)} (dup files: {dup_files}, non-simai: {non_simai_files}, errors: {len(file_errors)})")
    print(f"Unique charts    : {total_charts} (dup charts skipped: {dup_charts})")
    print(f"Feasibility      : {feasible_count}/{total_charts} ({feas_pct:.1f}%) | Infeasible: {infeasible_count}")
    print(f"JSONL written    : {out_jsonl}")

    if parquet_path is not None and records:
        if _try_write_parquet(records, parquet_path):
            print(f"Parquet saved    : {parquet_path}")
        else:
            print("Parquet skipped  : install 'pyarrow' (e.g. `uv add pyarrow`) to enable Parquet export.")

    if by_level:
        def _level_sort_key(lvl: str) -> tuple[int, float, str]:
            m = re.match(r"^(\d+)(\+)?$", lvl)
            if m:
                return (0, float(m.group(1)) + (0.5 if m.group(2) else 0.0), lvl)
            return (1, 0.0, lvl)

        print("\nAverage Kinematics by Reported Level (feasible charts):")
        print(f"  {'Level':<8s} {'Charts':>6s} {'MeanVel':>9s} {'PeakVel':>9s} {'Cross%':>8s} {'Jacks':>7s} {'PeakNPS':>8s}")
        for lvl in sorted(by_level.keys(), key=_level_sort_key):
            items = by_level[lvl]
            n = len(items)
            avg_mv = sum(d["mean_velocity"] for d in items) / n
            avg_pv = sum(d["peak_velocity"] for d in items) / n
            avg_cr = sum(d["crossover_duration_pct"] for d in items) / n
            avg_jk = sum(d["jack_count"] for d in items) / n
            avg_nps = sum(d["peak_rolling_nps"] for d in items) / n
            print(f"  {lvl:<8s} {n:>6d} {avg_mv:>9.5f} {avg_pv:>9.5f} {avg_cr:>7.2f}% {avg_jk:>7.1f} {avg_nps:>8.2f}")

    if file_errors:
        print(f"\nFirst {min(5, len(file_errors))} errors:")
        for fp, err in file_errors[:5]:
            print(f"  {fp.name}: {err}")

    return records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recursively solve all .simai / maidata.txt charts under data/raw with deduplication."
    )
    parser.add_argument("-i", "--input-dir", type=Path, default=DEFAULT_IN_DIR, help=f"Root directory to scan (default: {DEFAULT_IN_DIR}).")
    parser.add_argument("-o", "--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL, help=f"Output JSONL file (default: {DEFAULT_OUT_JSONL}).")
    parser.add_argument("--parquet", type=Path, default=None, help="Optional Parquet output path.")
    parser.add_argument("--include-placements", action="store_true", help="Include full per-note hand_placements arrays.")
    parser.add_argument("--dedup-by-title-diff", action="store_true", help="Also skip charts sharing the same (song_id, difficulty), even if ST vs DX differ.")
    parser.add_argument("--limit", type=int, default=0, help="Max files to scan (0 = all).")
    parser.add_argument("--top-n", type=int, default=3, help="Top-N local bottlenecks per category (default: 3).")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = SolverConfig()
    cfg.top_n_bottlenecks = args.top_n

    batch_solve_dedup(
        input_dir=args.input_dir,
        out_jsonl=args.out_jsonl,
        parquet_path=args.parquet,
        config=cfg,
        include_placements=args.include_placements,
        dedup_by_title_diff=args.dedup_by_title_diff,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
