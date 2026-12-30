from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR / "parser") not in sys.path:
    sys.path.insert(0, str(_SRC_DIR / "parser"))

from mai_solver.chart_objects import NoteType
from mai_solver.hand_solver import (
    BottleneckWindow,
    HandPlacement,
    KinematicData,
    SolverConfig,
    solve,
)
from simai_parser import parse_chart, parse_maidata_file


def _r2(val: float) -> float:
    return round(float(val), 2)


def _r5(val: float) -> float:
    return round(float(val), 5)


def serialize_config(config: SolverConfig) -> dict[str, Any]:
    return {
        "beam_width": config.beam_width,
        "v_max": _r5(config.v_max),
        "weight_velocity": _r2(config.weight_velocity),
        "weight_crossover": _r2(config.weight_crossover),
        "weight_jack": _r2(config.weight_jack),
        "weight_side": _r2(config.weight_side),
        "weight_vmax_penalty": _r2(config.weight_vmax_penalty),
        "jack_window": _r2(config.jack_window),
        "top_n_bottlenecks": config.top_n_bottlenecks,
        "left_hand_pos": [_r2(config.left_hand_pos[0]), _r2(config.left_hand_pos[1])],
        "right_hand_pos": [_r2(config.right_hand_pos[0]), _r2(config.right_hand_pos[1])],
    }


def serialize_bottleneck(window: BottleneckWindow) -> dict[str, Any]:
    is_vel = window.type.name == "VELOCITY_SPIKE"
    return {
        "type": window.type.name,
        "start_time_ms": _r2(window.start_time_ms),
        "end_time_ms": _r2(window.end_time_ms),
        "severity": _r5(window.severity) if is_vel else _r2(window.severity),
        "note_count": window.note_count,
        "hand": window.hand,
        "buttons": list(window.buttons),
    }


def serialize_kinematics(data: KinematicData) -> dict[str, Any]:
    return {
        "is_feasible": data.is_feasible,
        "mean_velocity": _r5(data.mean_velocity),
        "peak_velocity": _r5(data.peak_velocity),
        "crossover_duration_pct": _r2(data.crossover_duration_pct),
        "hand_balance": _r2(data.hand_balance),
        "jack_count": data.jack_count,
        "hold_overlap_count": data.hold_overlap_count,
        "peak_rolling_nps": _r2(data.peak_rolling_nps),
        "bottlenecks": [serialize_bottleneck(w) for w in data.bottlenecks],
    }


def serialize_placement(placement: HandPlacement) -> dict[str, Any]:
    return {
        "time_ms": _r2(placement.time),
        "left_hand_pos": [_r2(placement.left_hand_pos[0]), _r2(placement.left_hand_pos[1])],
        "right_hand_pos": [_r2(placement.right_hand_pos[0]), _r2(placement.right_hand_pos[1])],
        "left_action": placement.left_action.name,
        "right_action": placement.right_action.name,
    }


def solve_simai_file(
    file_path: str | Path,
    config: SolverConfig | None = None,
    difficulty: int | None = None,
    include_placements: bool = True,
) -> dict[str, Any]:
    """Parse a .simai (maidata.txt) file, run the C++ solver, and return a JSON-serializable dict."""
    path = Path(file_path)
    cfg = config if config is not None else SolverConfig()
    parsed = parse_maidata_file(path)

    available_diffs = sorted(parsed["charts"].keys())
    if difficulty is not None:
        if difficulty not in parsed["charts"]:
            raise ValueError(
                f"Difficulty {difficulty} not found in {path}. Available: {available_diffs}"
            )
        target_diffs = [difficulty]
    else:
        target_diffs = available_diffs

    solved_charts: list[dict[str, Any]] = []
    for diff_idx in target_diffs:
        groups = parse_chart(parsed["charts"][diff_idx])
        tap_count = sum(1 for g in groups for n in g.notes if n.note_type == NoteType.TAP)
        hold_count = sum(1 for g in groups for n in g.notes if n.note_type == NoteType.HOLD)

        output = solve(groups, cfg)
        entry: dict[str, Any] = {
            "difficulty": diff_idx,
            "level": parsed["levels"].get(diff_idx),
            "note_group_count": len(groups),
            "tap_count": tap_count,
            "hold_count": hold_count,
            "is_feasible": output.is_feasible,
            "kinematic_data": serialize_kinematics(output.kinematic_data),
        }
        if include_placements:
            entry["hand_placements"] = [serialize_placement(p) for p in output.hand_placements]
        solved_charts.append(entry)

    return {
        "source_file": str(path),
        "metadata": parsed["metadata"],
        "config": serialize_config(cfg),
        "charts": solved_charts,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parse a .simai (maidata.txt) file, run the maimai hand solver, and emit JSON."
    )
    parser.add_argument("simai_file", type=Path, help="Path to the input .simai / maidata.txt file.")
    parser.add_argument("-d", "--difficulty", type=int, default=None, help="Solve only a specific difficulty index (e.g. 5 for Master).")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output JSON file path (prints to stdout if omitted).")
    parser.add_argument("--no-placements", action="store_true", help="Omit per-note hand_placements array from output JSON.")
    parser.add_argument("--indent", type=int, default=2, help="JSON indentation level (default: 2).")

    # Optional SolverConfig overrides
    parser.add_argument("--beam-width", type=int, default=None)
    parser.add_argument("--v-max", type=float, default=None)
    parser.add_argument("--weight-velocity", type=float, default=None)
    parser.add_argument("--weight-crossover", type=float, default=None)
    parser.add_argument("--weight-jack", type=float, default=None)
    parser.add_argument("--weight-side", type=float, default=None)
    parser.add_argument("--weight-vmax-penalty", type=float, default=None)
    parser.add_argument("--jack-window", type=float, default=None)
    parser.add_argument("--top-n", type=int, default=None, help="Top-N local bottlenecks per category.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = SolverConfig()

    if args.beam_width is not None:
        cfg.beam_width = args.beam_width
    if args.v_max is not None:
        cfg.v_max = args.v_max
    if args.weight_velocity is not None:
        cfg.weight_velocity = args.weight_velocity
    if args.weight_crossover is not None:
        cfg.weight_crossover = args.weight_crossover
    if args.weight_jack is not None:
        cfg.weight_jack = args.weight_jack
    if args.weight_side is not None:
        cfg.weight_side = args.weight_side
    if args.weight_vmax_penalty is not None:
        cfg.weight_vmax_penalty = args.weight_vmax_penalty
    if args.jack_window is not None:
        cfg.jack_window = args.jack_window
    if args.top_n is not None:
        cfg.top_n_bottlenecks = args.top_n

    result = solve_simai_file(
        file_path=args.simai_file,
        config=cfg,
        difficulty=args.difficulty,
        include_placements=not args.no_placements,
    )
    payload = json.dumps(result, indent=args.indent, ensure_ascii=False)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
