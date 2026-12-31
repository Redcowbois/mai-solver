from __future__ import annotations

import argparse
from enum import Enum
import json
from pathlib import Path
import random
from typing import Any

DEFAULT_TEMPLATE_PATH = Path("src/llm_training/seed_dataset/seed_template.jsonl")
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


# Casual, natural young-adult variations inspired by user_questions.md
FULL_CHART_QUESTIONS = [
    "yo can you break down why this chart feels so tough and where the hardest parts are?",
    "give me a quick coaching rundown on this chart—what should I practice first?",
    "where are the biggest difficulty spikes in this song?",
    "how rough are the stamina, speed, and crossover demands here?",
    "how should I actually train for this chart?",
    "tldr on the overall difficulty and the scariest moments in this chart?",
    "is this chart more speed-heavy, jack-heavy, or crossover-heavy? drop some practice tips",
    "I'm tryna push my score up on this one—what sections and skills should I focus on?",
    "can you look over this chart's numbers and give me a short practice plan?",
    "what's actually making this chart hard based on the solver data?",
    "ngl this chart looks kinda wild, where am I most likely to choke?",
    "break down this chart for me and tell me what to drill so I don't drop accuracy",
    "is this mostly a stamina check or a tech chart? how do I prep for it?",
    "can you tell me which parts of this song need the most attention?",
    "walk me through the main bottlenecks here and what I should work on first",
]

SINGLE_WINDOW_QUESTIONS = [
    "how do I actually execute and practice this bottleneck section?",
    "why does this specific window feel so physically rough?",
    "break down what's going on in this hard part and give me a drill for it",
    "I keep dropping accuracy in this window lol—what's the best way to handle it?",
    "explain the hand movement here and how I can clean it up",
    "what makes this part so tricky and how should I approach it?",
    "got a quick coaching tip for getting through this section cleanly?",
    "how do I keep my hands relaxed and accurate during this window?",
    "wait why am I getting cooked at {start}s–{end}s? how do I play this?",
    "my hands always get tangled in this window ({start}s to {end}s), any advice?",
    "what should I focus on so I don't lose rhythm during this {btype}?",
    "this {start}s section feels super awkward—how should I practice it?",
]

BTYPE_CASUAL = {
    "VELOCITY_SPIKE": "speed spike",
    "NPS_BURST": "fast burst",
    "CROSSOVER_WINDOW": "crossover section",
    "JACK_CLUSTER": "jack section",
}


def _fmt_btns(buttons: list[int], max_show: int = 8) -> str:
    if len(buttons) <= max_show:
        return "[" + ", ".join(str(b) for b in buttons) + "]"
    shown = ", ".join(str(b) for b in buttons[:max_show])
    return f"[{shown}] and continuing across {len(buttons)} total hits"


def _fmt_num(val: float) -> str:
    f = float(val)
    return str(int(f)) if f.is_integer() else f"{f:g}"


def _hand_phrase(hand: str) -> str:
    h = hand.upper()
    if h == "LEFT":
        return "your left hand"
    if h == "RIGHT":
        return "your right hand"
    return "both hands"


def _convert_bottleneck(b: dict[str, Any], v_max: float = DEFAULT_V_MAX) -> dict[str, Any]:
    """Convert bottleneck timestamps ms->s and VELOCITY_SPIKE/CROSSOVER_WINDOW severity (idempotent)."""
    btype = b["type"]
    start_s = b["start_time_s"] if "start_time_s" in b else ms_to_s(b["start_time_ms"])
    end_s = b["end_time_s"] if "end_time_s" in b else ms_to_s(b["end_time_ms"])

    raw_sev = b["severity"]
    if btype == "VELOCITY_SPIKE":
        sev: Any = raw_sev if isinstance(raw_sev, str) else classify_peak_speed(float(raw_sev), v_max).value
    elif btype == "CROSSOVER_WINDOW":
        # Raw severity is duration in ms; if already converted (start_time_s present), keep as seconds.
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


def _convert_telemetry(telemetry: dict[str, Any], task_type: str) -> dict[str, Any]:
    """Convert telemetry ms->s and velocity numbers->SpeedTier enum (idempotent)."""
    v_max = float(telemetry.get("v_max", DEFAULT_V_MAX))

    if task_type == "single_window":
        return {
            "title": telemetry.get("title", ""),
            "level": telemetry.get("level", "?"),
            "bottleneck": _convert_bottleneck(telemetry["bottleneck"], v_max),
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
        "bottlenecks": [_convert_bottleneck(b, v_max) for b in kin.get("bottlenecks", [])],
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


def _balance_note(balance: float) -> str:
    if balance >= 0.58:
        return f"leans toward your left hand with a hand balance of {balance}"
    if balance <= 0.42:
        return f"leans toward your right hand with a hand balance of {balance}"
    return f"stays evenly split between both hands with a hand balance of {balance}"


def _select_representative_bottlenecks(bottlenecks: list[dict[str, Any]], max_items: int = 4) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    seen_types: set[str] = set()
    for b in bottlenecks:
        if b["type"] not in seen_types:
            chosen.append(b)
            seen_types.add(b["type"])
        if len(chosen) >= max_items:
            return chosen
    for b in bottlenecks:
        if b not in chosen:
            chosen.append(b)
        if len(chosen) >= max_items:
            break
    return chosen


def _describe_bottleneck_bullet(b: dict[str, Any]) -> str:
    btype = b["type"]
    start = b["start_time_s"]
    end = b["end_time_s"]
    sev = b["severity"]
    hand = b["hand"]
    hand_txt = _hand_phrase(hand)
    btns = _fmt_btns(b["buttons"])
    n_notes = b["note_count"]

    if btype == "VELOCITY_SPIKE":
        if sev == SpeedTier.IMPOSSIBLY_FAST.value:
            return (
                f"- **Speed Spike from {start}s to {end}s with {hand_txt} across buttons {btns}:** "
                f"This is an extreme overspeed jump rated `{sev}`, so you need to move early and keep your hand travel compact."
            )
        if sev in {SpeedTier.FAST.value, SpeedTier.VERY_FAST.value}:
            return (
                f"- **Speed Spike from {start}s to {end}s with {hand_txt} across buttons {btns}:** "
                f"This is a sharp jump rated `{sev}` that asks for quick repositioning."
            )
        return (
            f"- **Speed Spike from {start}s to {end}s with {hand_txt} across buttons {btns}:** "
            f"This is one of the quickest transitions in the chart, still rated `{sev}` and comfortable to reach."
        )

    if btype == "NPS_BURST":
        nps_txt = _fmt_num(sev)
        if sev >= 15.0:
            return (
                f"- **Fast Burst from {start}s to {end}s with {hand_txt} across buttons {btns}:** "
                f"This high-density burst hits {nps_txt} notes per second across {n_notes} notes, testing stamina and clean alternation."
            )
        if sev >= 8.0:
            return (
                f"- **Fast Burst from {start}s to {end}s with {hand_txt} across buttons {btns}:** "
                f"This moderately dense stream runs at {nps_txt} notes per second across {n_notes} notes and calls for steady rhythm control."
            )
        return (
            f"- **Fast Burst from {start}s to {end}s with {hand_txt} across buttons {btns}:** "
            f"Note density peaks at {nps_txt} notes per second across {n_notes} notes, keeping a relaxed and readable pace."
        )

    if btype == "CROSSOVER_WINDOW":
        if sev >= 0.8:
            return (
                f"- **Arm Crossover from {start}s to {end}s with {hand_txt} across buttons {btns}:** "
                f"This extended {sev}s crossover covers {n_notes} notes, so keeping your shoulders loose helps prevent hand collisions."
            )
        return (
            f"- **Arm Crossover from {start}s to {end}s with {hand_txt} across buttons {btns}:** "
            f"This brief {sev}s crossover spans {n_notes} notes and asks for a smooth return back to neutral."
        )

    # JACK_CLUSTER
    jack_hits = _fmt_num(sev)
    return (
        f"- **Jack Cluster from {start}s to {end}s with {hand_txt} on buttons {btns}:** "
        f"This rapid same-button cluster chains {jack_hits} consecutive jack repeats across {n_notes} hits, calling for light wrist bounce or planned hand alternation."
    )


def generate_full_chart_answer(telemetry: dict[str, Any]) -> str:
    lvl = telemetry.get("level", "?")
    kin = telemetry["kinematic_data"]
    ms_tier = kin["mean_speed"]
    ps_tier = kin["peak_speed"]
    cross = kin["crossover_duration_pct"]
    bal = kin["hand_balance"]
    jacks = kin["jack_count"]
    hold_ov = kin["hold_overlap_count"]
    nps = kin["peak_rolling_nps"]
    nps_txt = _fmt_num(nps)
    bottlenecks = kin.get("bottlenecks", [])

    if ps_tier == SpeedTier.IMPOSSIBLY_FAST.value and ms_tier == SpeedTier.IMPOSSIBLY_FAST.value:
        speed_clause = (
            f"Both average hand movement and peak transitions reach an `{ps_tier}` pace, flagging extreme overspeed "
            f"demands alongside a {nps_txt} notes per second peak"
        )
    elif ps_tier == SpeedTier.IMPOSSIBLY_FAST.value:
        speed_clause = (
            f"Average movement runs `{ms_tier}`, while peak speed hits `{ps_tier}`, flagging an extreme overspeed "
            f"burst alongside a {nps_txt} notes per second peak"
        )
    elif ps_tier in {SpeedTier.FAST.value, SpeedTier.VERY_FAST.value} or nps >= 13.0:
        speed_clause = (
            f"It maintains `{ms_tier}` average hand speed with `{ps_tier}` spikes and a {nps_txt} notes per second peak"
        )
    elif ps_tier == SpeedTier.MEDIUM.value or nps >= 7.0:
        speed_clause = (
            f"It runs at a manageable `{ms_tier}` average pace with `{ps_tier}` peak speed and a {nps_txt} notes per second peak"
        )
    else:
        speed_clause = (
            f"This is a gentle, approachable chart with `{ms_tier}` average speed and `{ps_tier}` peak speed, "
            f"topping out at {nps_txt} notes per second"
        )

    extras: list[str] = [
        f"{cross}% crossover time" if cross > 0.0 else "no arm crossovers",
        f"{jacks} jacks" if jacks > 0 else "no jacks",
    ]
    if hold_ov > 0:
        extras.append(f"{hold_ov} overlapping holds")

    if len(extras) == 3:
        extras_str = f"{extras[0]}, {extras[1]}, and {extras[2]}"
    else:
        extras_str = f"{extras[0]} and {extras[1]}"

    overview = (
        f"This level {lvl} chart has {telemetry['tap_count']} taps and {telemetry['hold_count']} holds, "
        f"and {_balance_note(bal)}. {speed_clause}, with {extras_str}."
    )

    picked = _select_representative_bottlenecks(bottlenecks, max_items=4)
    if picked:
        bn_lines = "\n".join(_describe_bottleneck_bullet(b) for b in picked)
    else:
        bn_lines = "- No major local bottlenecks were detected in this chart."

    drills: list[str] = []
    if ps_tier == SpeedTier.IMPOSSIBLY_FAST.value:
        drills.append(
            "Slow down the `impossibly fast` overspeed jump first and focus on starting your hand movement early so you arrive on beat."
        )
    elif ps_tier in {SpeedTier.FAST.value, SpeedTier.VERY_FAST.value}:
        drills.append(
            f"Practice compact hand paths through the `{ps_tier}` jumps to cut down wasted movement."
        )

    if nps >= 12.0:
        drills.append(f"Work on keeping an even alternating rhythm during the {nps_txt} notes per second bursts without tensing up.")
    elif nps >= 6.0:
        drills.append(f"Lock in steady timing across the {nps_txt} notes per second peak sections before pushing speed.")
    else:
        drills.append(f"Focus on clean tap timing and relaxed hand positioning across the {nps_txt} notes per second sections.")

    if jacks > 0:
        drills.append(
            f"Drill light single-hand control or planned hand-switching for the {jacks} jack hits so your accuracy stays consistent."
        )
    if cross >= 2.0:
        drills.append(
            f"Rehearse the crossover sections, which cover {cross}% of the chart, at a slower pace so your arms stay loose and return smoothly to neutral."
        )
    elif hold_ov > 0 and len(drills) < 3:
        drills.append(
            f"Keep steady pressure through the {hold_ov} overlapping holds while keeping your free hand relaxed."
        )

    if bal >= 0.58 and len(drills) < 3:
        drills.append(f"Build left-hand endurance since the chart leans left with a hand balance of {bal}.")
    elif bal <= 0.42 and len(drills) < 3:
        drills.append(f"Build right-hand endurance since the chart leans right with a hand balance of {bal}.")

    practice_lines = "\n".join(f"{i + 1}. {d}" for i, d in enumerate(drills[:3]))

    return (
        f"### Difficulty Overview\n{overview}\n\n"
        f"### Key Bottlenecks\n{bn_lines}\n\n"
        f"### Practice Focus\n{practice_lines}"
    )


def generate_single_window_answer(telemetry: dict[str, Any]) -> str:
    lvl = telemetry.get("level", "?")
    b = telemetry["bottleneck"]
    btype = b["type"]
    start = b["start_time_s"]
    end = b["end_time_s"]
    sev = b["severity"]
    n_notes = b["note_count"]
    hand = b["hand"]
    hand_txt = _hand_phrase(hand)
    btns = _fmt_btns(b["buttons"])

    if btype == "VELOCITY_SPIKE":
        if sev == SpeedTier.IMPOSSIBLY_FAST.value:
            analysis = (
                f"From {start}s to {end}s on this level {lvl} chart, {hand_txt} hits an extreme speed spike "
                f"across buttons {btns} rated `{sev}`, making it an overspeed burst."
            )
            tips = [
                f"Anticipate the move across buttons {btns} early and keep your hand low so {hand_txt} arrives on time.",
                f"Practice this jump at 80–90% speed until the path feels automatic before bringing it back to full tempo.",
            ]
        elif sev in {SpeedTier.FAST.value, SpeedTier.VERY_FAST.value}:
            analysis = (
                f"Between {start}s and {end}s on this level {lvl} chart, {hand_txt} makes a sharp speed spike "
                f"across buttons {btns} rated `{sev}`."
            )
            tips = [
                f"Keep {hand_txt} hovering low between buttons {btns} so you can snap cleanly without over-swinging.",
                f"Read slightly ahead of {start}s so your arm starts moving on the beat instead of reacting late.",
            ]
        else:
            analysis = (
                f"From {start}s to {end}s on this level {lvl} chart, this is one of the quickest transitions in the chart, "
                f"moving {hand_txt} across buttons {btns} at a `{sev}` pace."
            )
            tips = [
                f"Take a direct, relaxed path across buttons {btns} with {hand_txt}—there is no need to rush the motion.",
                f"Focus on landing cleanly on the beat at {end}s rather than swinging fast.",
            ]

    elif btype == "NPS_BURST":
        nps_txt = _fmt_num(sev)
        analysis = (
            f"Between {start}s and {end}s on this level {lvl} chart, a fast burst packs {n_notes} notes "
            f"at {nps_txt} notes per second across buttons {btns} using {hand_txt}."
        )
        if sev >= 12.0:
            tips = [
                f"Lock into an even left-right alternating rhythm across buttons {btns} and keep your wrists relaxed at {nps_txt} notes per second.",
                f"Loop the {start}s to {end}s section slightly slowed down until every tap lands evenly on the beat.",
            ]
        else:
            tips = [
                f"Keep a steady, relaxed alternating rhythm through the {n_notes} notes on buttons {btns} at {nps_txt} notes per second.",
                "Focus on consistent timing and light taps rather than hitting harder during the burst.",
            ]

    elif btype == "CROSSOVER_WINDOW":
        analysis = (
            f"From {start}s to {end}s on this level {lvl} chart, this arm crossover lasts {sev}s across {n_notes} notes "
            f"on buttons {btns} with {hand_txt}, keeping your left hand to the right of your right hand."
        )
        tips = [
            f"Keep your elbows loose and slightly staggered in height while hitting buttons {btns} so your arms don't collide during the {sev}s crossover.",
            f"Practice the exit at {end}s so both hands uncross cleanly back to their home sides.",
        ]

    else:  # JACK_CLUSTER
        jack_hits = _fmt_num(sev)
        analysis = (
            f"Between {start}s and {end}s on this level {lvl} chart, {hand_txt} faces a jack cluster "
            f"on buttons {btns} with {jack_hits} consecutive repeats across {n_notes} rapid hits."
        )
        tips = [
            f"Use compact, bouncy wrist taps on buttons {btns} with {hand_txt}—stiffening your arm will cause early or late drift.",
            f"If the {n_notes}-hit cluster feels tight at full speed, try bringing the opposite hand in to alternate cleanly.",
        ]

    tip_lines = "\n".join(f"- {t}" for t in tips)
    return f"### Section Analysis\n{analysis}\n\n### Execution & Practice Tip\n{tip_lines}"


def validate_row(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    msgs = row.get("messages", [])
    if len(msgs) != 3:
        return ["messages length != 3"]
    if any(not m.get("content", "").strip() for m in msgs):
        errors.append("empty message content")

    asst = msgs[2]["content"]
    if "(" in asst or ")" in asst:
        errors.append("parenthesis found in assistant content")
    if "NPS" in asst:
        errors.append("raw NPS abbreviation found in assistant content")

    ttype = row["task_type"]
    if ttype == "full_chart":
        for h in ("### Difficulty Overview", "### Key Bottlenecks", "### Practice Focus"):
            if h not in asst:
                errors.append(f"missing heading {h}")
        ps = row["telemetry"]["kinematic_data"]["peak_speed"]
        mentions_overspeed = "overspeed" in asst.lower() or "impossibly fast" in asst.lower()
        if ps == SpeedTier.IMPOSSIBLY_FAST.value and not mentions_overspeed:
            errors.append("missed impossibly fast overspeed flag")
        if ps != SpeedTier.IMPOSSIBLY_FAST.value and mentions_overspeed:
            errors.append("false impossibly fast overspeed flag")
    else:
        for h in ("### Section Analysis", "### Execution & Practice Tip"):
            if h not in asst:
                errors.append(f"missing heading {h}")

    lower_asst = asst.lower()
    for bad in ("slide", "touch sensor", "star note", "touch zone", " ms", "units/ms"):
        if bad in lower_asst:
            errors.append(f"forbidden term '{bad}'")

    return errors


def populate_templates(path: Path = DEFAULT_TEMPLATE_PATH, seed: int = 42) -> None:
    _ = random.Random(seed)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    fc_idx = 0
    sw_idx = 0
    all_errors: list[tuple[int, list[str]]] = []

    for i, row in enumerate(rows):
        telemetry = _convert_telemetry(row["telemetry"], row["task_type"])
        row["telemetry"] = telemetry
        telemetry_json = json.dumps(telemetry, indent=2, ensure_ascii=False)

        row["messages"][0]["content"] = SYSTEM_PROMPT

        if row["task_type"] == "full_chart":
            q = FULL_CHART_QUESTIONS[fc_idx % len(FULL_CHART_QUESTIONS)]
            fc_idx += 1
            answer = generate_full_chart_answer(telemetry)
        else:
            b = telemetry["bottleneck"]
            q_tmpl = SINGLE_WINDOW_QUESTIONS[sw_idx % len(SINGLE_WINDOW_QUESTIONS)]
            sw_idx += 1
            q = q_tmpl.format(
                start=b["start_time_s"],
                end=b["end_time_s"],
                btype=BTYPE_CASUAL.get(b["type"], "section"),
            )
            answer = generate_single_window_answer(telemetry)

        row["messages"][1]["content"] = f"{q}\n\n```json\n{telemetry_json}\n```"
        row["messages"][2]["content"] = answer

        errs = validate_row(row)
        if errs:
            all_errors.append((i, errs))

    with path.open("w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Populated {len(rows)} rows in {path} ({fc_idx} full_chart, {sw_idx} single_window).")
    print(f"Validation errors: {len(all_errors)}")
    for idx, errs in all_errors[:5]:
        print(f"  row {idx}: {errs}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert ms->s, bucket velocities to SpeedTier enum, and populate seed_template.jsonl."
    )
    parser.add_argument("-f", "--file", type=Path, default=DEFAULT_TEMPLATE_PATH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    populate_templates(args.file, args.seed)


if __name__ == "__main__":
    main()
