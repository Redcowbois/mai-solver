from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_IN_JSONL = Path("src/llm_training/seed_dataset/seed_charts.jsonl")
DEFAULT_OUT_JSONL = Path("src/llm_training/seed_dataset/seed_template.jsonl")
DEFAULT_V_MAX = 0.035

# Exact fixed system prompt from src/llm_training/schema.md
SYSTEM_PROMPT = (
    "You are an expert maimai rhythm-game coach and chart analyst. "
    "Analyze the provided biomechanical solver telemetry (tap and hold notes only; "
    "slides and touch zones are excluded by the parser) and give concise, actionable coaching. "
    "Ground every claim strictly in the provided JSON: only cite timestamps, button numbers (1-8), "
    "hand labels (LEFT, RIGHT, BOTH), and metric values that appear in the input. "
    "Never invent patterns, lyrics, slides, touch notes, or numbers. "
    "If peak_velocity exceeds v_max, flag it as an extreme overspeed burst rather than assuming "
    "the chart is unplayable."
)

BOTTLENECK_CYCLE = ("VELOCITY_SPIKE", "NPS_BURST", "CROSSOVER_WINDOW", "JACK_CLUSTER")


def build_full_chart_telemetry(rec: dict[str, Any], v_max: float = DEFAULT_V_MAX) -> dict[str, Any]:
    """Strip internal/meta fields and return the clean full_chart telemetry payload per schema.md."""
    kin = rec["kinematic_data"]
    return {
        "title": rec.get("title", ""),
        "level": rec.get("level"),
        "wholebpm": rec.get("wholebpm", ""),
        "note_group_count": rec["note_group_count"],
        "tap_count": rec["tap_count"],
        "hold_count": rec["hold_count"],
        "is_feasible": rec["is_feasible"],
        "v_max": v_max,
        "kinematic_data": {
            "mean_velocity": kin["mean_velocity"],
            "peak_velocity": kin["peak_velocity"],
            "crossover_duration_pct": kin["crossover_duration_pct"],
            "hand_balance": kin["hand_balance"],
            "jack_count": kin["jack_count"],
            "hold_overlap_count": kin["hold_overlap_count"],
            "peak_rolling_nps": kin["peak_rolling_nps"],
            "bottlenecks": kin.get("bottlenecks", []),
        },
    }


def build_single_window_telemetry(
    rec: dict[str, Any],
    preferred_type: str,
    v_max: float = DEFAULT_V_MAX,
) -> dict[str, Any] | None:
    """Strip internal fields and extract one bottleneck window per schema.md."""
    bottlenecks = rec["kinematic_data"].get("bottlenecks", [])
    if not bottlenecks:
        return None

    chosen = next((b for b in bottlenecks if b["type"] == preferred_type), bottlenecks[0])
    return {
        "title": rec.get("title", ""),
        "level": rec.get("level"),
        "v_max": v_max,
        "bottleneck": chosen,
    }


def build_seed_templates(
    in_jsonl: Path = DEFAULT_IN_JSONL,
    out_path: Path = DEFAULT_OUT_JSONL,
    single_window_ratio: float = 0.4,
    v_max: float = DEFAULT_V_MAX,
    pretty_json: bool = False,
) -> list[dict[str, Any]]:
    """Build schema-compliant seed templates with system prompt filled and user/assistant empty."""
    records = [
        json.loads(line)
        for line in in_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Deterministically mark ~40% of charts as single_window (spread evenly across difficulty range)
    n = len(records)
    target_single = round(n * single_window_ratio)
    step = n / target_single if target_single > 0 else n + 1
    single_indices = {int(round(i * step)) for i in range(target_single)}

    templates: list[dict[str, Any]] = []
    single_counter = 0

    for idx, rec in enumerate(records):
        want_single = idx in single_indices
        task_type = "full_chart"
        telemetry: dict[str, Any]

        if want_single:
            preferred = BOTTLENECK_CYCLE[single_counter % len(BOTTLENECK_CYCLE)]
            win_payload = build_single_window_telemetry(rec, preferred_type=preferred, v_max=v_max)
            if win_payload is not None:
                task_type = "single_window"
                telemetry = win_payload
                single_counter += 1
            else:
                telemetry = build_full_chart_telemetry(rec, v_max=v_max)
        else:
            telemetry = build_full_chart_telemetry(rec, v_max=v_max)

        row: dict[str, Any] = {
            "song_id": rec["song_id"],
            "difficulty": rec["difficulty"],
            "level": rec.get("level"),
            "task_type": task_type,
            "telemetry": telemetry,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ""},
                {"role": "assistant", "content": ""},
            ],
        }
        templates.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if pretty_json or out_path.suffix.lower() == ".json":
        out_path.write_text(json.dumps(templates, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        with out_path.open("w", encoding="utf-8") as fout:
            for row in templates:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    fc = sum(1 for t in templates if t["task_type"] == "full_chart")
    sw = sum(1 for t in templates if t["task_type"] == "single_window")
    print(f"Wrote {len(templates)} seed templates ({fc} full_chart, {sw} single_window) -> {out_path}")
    return templates


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Strip internal fields from seed_charts.jsonl and build schema-compliant empty templates."
    )
    parser.add_argument("-i", "--in-jsonl", type=Path, default=DEFAULT_IN_JSONL)
    parser.add_argument("-o", "--out-path", type=Path, default=DEFAULT_OUT_JSONL)
    parser.add_argument("--single-window-ratio", type=float, default=0.4, help="Fraction of rows using single_window (default: 0.4).")
    parser.add_argument("--v-max", type=float, default=DEFAULT_V_MAX)
    parser.add_argument("--pretty", action="store_true", help="Write a pretty-printed JSON array instead of JSONL.")
    args = parser.parse_args()

    build_seed_templates(
        in_jsonl=args.in_jsonl,
        out_path=args.out_path,
        single_window_ratio=args.single_window_ratio,
        v_max=args.v_max,
        pretty_json=args.pretty,
    )


if __name__ == "__main__":
    main()
