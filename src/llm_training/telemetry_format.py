from __future__ import annotations

from enum import Enum
import json
from typing import Any

DEFAULT_V_MAX = 0.035

SYSTEM_PROMPT = (
    "You are an expert maimai rhythm-game coach and chart analyst. "
    "Analyze the provided biomechanical solver telemetry (tap and hold notes only; "
    "slides and touch zones are excluded by the parser) and give concise, actionable coaching. "
    "Ground every claim strictly in the provided JSON: only cite timestamps (in seconds), button numbers (1-8), "
    "hand labels (LEFT, RIGHT, BOTH), speed tiers (very slow, slow, medium, fast, very fast, impossibly fast), "
    "and metric values that appear in the input. Never invent patterns, lyrics, slides, touch notes, or numbers. "
    "If peak_speed or a VELOCITY_SPIKE is 'impossibly fast', flag it as an extreme overspeed burst rather than "
    "assuming the chart is unplayable."
)

BOTTLENECK_CYCLE = ("VELOCITY_SPIKE", "NPS_BURST", "CROSSOVER_WINDOW", "JACK_CLUSTER")


class SpeedTier(str, Enum):
    VERY_SLOW = "very slow"
    SLOW = "slow"
    MEDIUM = "medium"
    FAST = "fast"
    VERY_FAST = "very fast"
    IMPOSSIBLY_FAST = "impossibly fast"


def classify_peak_speed(vel: float, v_max: float = DEFAULT_V_MAX) -> SpeedTier:
    """Bucket a peak/spike velocity (units/ms) into a human-readable SpeedTier."""
    if vel > v_max:
        return SpeedTier.IMPOSSIBLY_FAST
    if vel >= 0.025:
        return SpeedTier.VERY_FAST
    if vel >= 0.015:
        return SpeedTier.FAST
    if vel >= 0.008:
        return SpeedTier.MEDIUM
    if vel >= 0.004:
        return SpeedTier.SLOW
    return SpeedTier.VERY_SLOW


def classify_mean_speed(vel: float) -> SpeedTier:
    """Bucket a chart-wide mean velocity (units/ms) into a human-readable SpeedTier."""
    if vel >= 0.0040:
        return SpeedTier.IMPOSSIBLY_FAST
    if vel >= 0.0028:
        return SpeedTier.VERY_FAST
    if vel >= 0.0018:
        return SpeedTier.FAST
    if vel >= 0.0010:
        return SpeedTier.MEDIUM
    if vel >= 0.0004:
        return SpeedTier.SLOW
    return SpeedTier.VERY_SLOW


def ms_to_s(val_ms: float) -> float:
    return round(float(val_ms) / 1000.0, 2)


def convert_bottleneck(b: dict[str, Any], v_max: float = DEFAULT_V_MAX) -> dict[str, Any]:
    """Convert bottleneck timestamps ms->s and VELOCITY_SPIKE/CROSSOVER_WINDOW severity (idempotent)."""
    btype = b["type"]
    start_s = b["start_time_s"] if "start_time_s" in b else ms_to_s(b["start_time_ms"])
    end_s = b["end_time_s"] if "end_time_s" in b else ms_to_s(b["end_time_ms"])

    raw_sev = b["severity"]
    if btype == "VELOCITY_SPIKE":
        sev: Any = raw_sev if isinstance(raw_sev, str) else classify_peak_speed(float(raw_sev), v_max).value
    elif btype == "CROSSOVER_WINDOW":
        sev = round(float(raw_sev), 2) if "start_time_s" in b else ms_to_s(float(raw_sev))
    else:
        sev = raw_sev

    return {
        "type": btype,
        "start_time_s": start_s,
        "end_time_s": end_s,
        "severity": sev,
        "note_count": b["note_count"],
        "hand": b["hand"],
        "buttons": b["buttons"],
    }


def convert_telemetry(telemetry: dict[str, Any], task_type: str) -> dict[str, Any]:
    """Convert telemetry ms->s and velocity numbers->SpeedTier enum (idempotent)."""
    v_max = float(telemetry.get("v_max", DEFAULT_V_MAX))

    if task_type == "single_window":
        return {
            "title": telemetry.get("title", ""),
            "level": telemetry.get("level", "?"),
            "bottleneck": convert_bottleneck(telemetry["bottleneck"], v_max),
        }

    kin = telemetry["kinematic_data"]
    mean_speed = kin["mean_speed"] if "mean_speed" in kin else classify_mean_speed(float(kin["mean_velocity"])).value
    peak_speed = (
        kin["peak_speed"] if "peak_speed" in kin else classify_peak_speed(float(kin["peak_velocity"]), v_max).value
    )

    new_kin = {
        "mean_speed": mean_speed,
        "peak_speed": peak_speed,
        "crossover_duration_pct": kin["crossover_duration_pct"],
        "hand_balance": kin["hand_balance"],
        "jack_count": kin["jack_count"],
        "hold_overlap_count": kin["hold_overlap_count"],
        "peak_rolling_nps": kin["peak_rolling_nps"],
        "bottlenecks": [convert_bottleneck(b, v_max) for b in kin.get("bottlenecks", [])],
    }

    return {
        "title": telemetry.get("title", ""),
        "level": telemetry.get("level", "?"),
        "wholebpm": telemetry.get("wholebpm", ""),
        "note_group_count": telemetry["note_group_count"],
        "tap_count": telemetry["tap_count"],
        "hold_count": telemetry["hold_count"],
        "is_feasible": telemetry["is_feasible"],
        "kinematic_data": new_kin,
    }


def build_full_chart_telemetry(rec: dict[str, Any], v_max: float = DEFAULT_V_MAX) -> dict[str, Any]:
    """Strip internal/meta fields and return a raw full_chart telemetry payload."""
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
    preferred_type: str = "VELOCITY_SPIKE",
    v_max: float = DEFAULT_V_MAX,
    bottleneck_index: int | None = None,
) -> dict[str, Any] | None:
    """Strip internal fields and extract one bottleneck window by index or preferred type."""
    bottlenecks = rec["kinematic_data"].get("bottlenecks", [])
    if not bottlenecks:
        return None

    if bottleneck_index is not None:
        if bottleneck_index < 0 or bottleneck_index >= len(bottlenecks):
            raise IndexError(f"bottleneck_index {bottleneck_index} out of range (0..{len(bottlenecks) - 1})")
        chosen = bottlenecks[bottleneck_index]
    else:
        chosen = next((b for b in bottlenecks if b["type"] == preferred_type), bottlenecks[0])

    return {
        "title": rec.get("title", ""),
        "level": rec.get("level"),
        "v_max": v_max,
        "bottleneck": chosen,
    }


def format_telemetry_for_llm(
    solved_record: dict[str, Any],
    *,
    task_type: str = "full_chart",
    bottleneck_index: int | None = None,
    preferred_type: str = "VELOCITY_SPIKE",
    v_max: float = DEFAULT_V_MAX,
) -> dict[str, Any]:
    """Convert a raw solved chart record (from solve_simai_file or JSONL) into v2 LLM telemetry JSON."""
    if task_type == "single_window":
        raw_payload = build_single_window_telemetry(
            solved_record,
            preferred_type=preferred_type,
            v_max=v_max,
            bottleneck_index=bottleneck_index,
        )
        if raw_payload is None:
            raise ValueError("Cannot format single_window telemetry: chart has no bottlenecks.")
    elif task_type == "full_chart":
        raw_payload = build_full_chart_telemetry(solved_record, v_max=v_max)
    else:
        raise ValueError(f"Unsupported task_type: {task_type!r}")

    return convert_telemetry(raw_payload, task_type)


def build_llm_messages(
    solved_record: dict[str, Any],
    user_question: str,
    *,
    task_type: str = "full_chart",
    bottleneck_index: int | None = None,
    preferred_type: str = "VELOCITY_SPIKE",
    v_max: float = DEFAULT_V_MAX,
) -> list[dict[str, str]]:
    """Build exact [system, user] chat messages matching the fine-tuned Qwen v2 training format."""
    telemetry = format_telemetry_for_llm(
        solved_record,
        task_type=task_type,
        bottleneck_index=bottleneck_index,
        preferred_type=preferred_type,
        v_max=v_max,
    )
    telemetry_json = json.dumps(telemetry, indent=2, ensure_ascii=False)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{user_question.strip()}\n\n```json\n{telemetry_json}\n```"},
    ]
