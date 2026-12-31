from __future__ import annotations

import json
from pathlib import Path
import pytest

from llm_training import (
    SYSTEM_PROMPT,
    SpeedTier,
    build_llm_messages,
    classify_mean_speed,
    classify_peak_speed,
    format_telemetry_for_llm,
    ms_to_s,
)
from llm_training.build_seed_template import (
    build_full_chart_telemetry,
    build_single_window_telemetry,
)
from llm_training.distill_teacher import split_dataset_option_a
from llm_training.eval_responses import evaluate_dataset, evaluate_row
from llm_training.populate_seed_samples import (
    _convert_bottleneck,
    _convert_telemetry,
)


def _sample_raw_record() -> dict:
    return {
        "song_id": "test_song__artist",
        "chart_hash": "abc123",
        "source_file": "data/raw/test_song.txt",
        "title": "Test Song",
        "artist": "Artist",
        "wholebpm": "180",
        "difficulty": 5,
        "level": "13.5",
        "note_group_count": 400,
        "tap_count": 450,
        "hold_count": 40,
        "is_feasible": True,
        "kinematic_data": {
            "mean_velocity": 0.0021,
            "peak_velocity": 0.038,
            "crossover_duration_pct": 3.5,
            "hand_balance": 0.5,
            "jack_count": 12,
            "hold_overlap_count": 5,
            "peak_rolling_nps": 16.0,
            "bottlenecks": [
                {
                    "type": "VELOCITY_SPIKE",
                    "start_time_ms": 45120.0,
                    "end_time_ms": 45160.0,
                    "severity": 0.038,
                    "note_count": 1,
                    "hand": "LEFT",
                    "buttons": [5, 2],
                },
                {
                    "type": "NPS_BURST",
                    "start_time_ms": 60000.0,
                    "end_time_ms": 61000.0,
                    "severity": 16.0,
                    "note_count": 16,
                    "hand": "BOTH",
                    "buttons": [1, 2, 3, 4, 5, 6, 7, 8],
                },
                {
                    "type": "CROSSOVER_WINDOW",
                    "start_time_ms": 80500.0,
                    "end_time_ms": 81750.0,
                    "severity": 1250.0,
                    "note_count": 4,
                    "hand": "BOTH",
                    "buttons": [6, 1, 7, 2],
                },
            ],
        },
    }


def _valid_full_chart_row(peak_speed: str = "fast") -> dict:
    overspeed_text = (
        " Peak speed reaches `impossibly fast`, flagging an extreme overspeed burst."
        if peak_speed == SpeedTier.IMPOSSIBLY_FAST.value
        else ""
    )
    return {
        "song_id": "test_song__artist",
        "difficulty": 5,
        "level": "13.5",
        "task_type": "full_chart",
        "telemetry": {
            "title": "Test Song",
            "level": "13.5",
            "wholebpm": "180",
            "note_group_count": 400,
            "tap_count": 450,
            "hold_count": 40,
            "is_feasible": True,
            "kinematic_data": {
                "mean_speed": "fast",
                "peak_speed": peak_speed,
                "crossover_duration_pct": 3.5,
                "hand_balance": 0.5,
                "jack_count": 12,
                "hold_overlap_count": 5,
                "peak_rolling_nps": 16.0,
                "bottlenecks": [
                    {
                        "type": "VELOCITY_SPIKE",
                        "start_time_s": 45.12,
                        "end_time_s": 45.16,
                        "severity": peak_speed,
                        "note_count": 1,
                        "hand": "LEFT",
                        "buttons": [5, 2],
                    },
                    {
                        "type": "NPS_BURST",
                        "start_time_s": 60.0,
                        "end_time_s": 61.0,
                        "severity": 16.0,
                        "note_count": 16,
                        "hand": "BOTH",
                        "buttons": [1, 2, 3, 4, 5, 6, 7, 8],
                    },
                ],
            },
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Break down this chart."},
            {
                "role": "assistant",
                "content": (
                    "### Difficulty Overview\n"
                    f"This level 13.5 chart peaks at 16 notes per second with `fast` average speed.{overspeed_text}\n\n"
                    "### Key Bottlenecks\n"
                    "- **Speed Spike from 45.12s to 45.16s with your left hand across buttons [5, 2]:** Quick transition.\n"
                    "- **Fast Burst from 60.0s to 61.0s with both hands across buttons [1, 2, 3, 4, 5, 6, 7, 8]:** Hits 16 notes per second.\n\n"
                    "### Practice Focus\n"
                    "1. Keep your alternation clean at 16 notes per second around 60s."
                ),
            },
        ],
    }


def _valid_single_window_row() -> dict:
    return {
        "song_id": "test_song__artist",
        "difficulty": 5,
        "level": "13.5",
        "task_type": "single_window",
        "telemetry": {
            "title": "Test Song",
            "level": "13.5",
            "bottleneck": {
                "type": "VELOCITY_SPIKE",
                "start_time_s": 45.12,
                "end_time_s": 45.16,
                "severity": "fast",
                "note_count": 1,
                "hand": "LEFT",
                "buttons": [5, 2],
            },
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "How do I play this section?"},
            {
                "role": "assistant",
                "content": (
                    "### Section Analysis\n"
                    "From 45.12s to 45.16s, your left hand moves across buttons [5, 2] at a `fast` pace.\n\n"
                    "### Execution & Practice Tip\n"
                    "- Move early and keep your hand low across buttons [5, 2]."
                ),
            },
        ],
    }


class TestSpeedTierAndTelemetryConversion:
    @pytest.mark.parametrize(
        ("vel", "expected"),
        [
            (0.001, SpeedTier.VERY_SLOW),
            (0.004, SpeedTier.SLOW),
            (0.008, SpeedTier.MEDIUM),
            (0.015, SpeedTier.FAST),
            (0.025, SpeedTier.VERY_FAST),
            (0.035, SpeedTier.VERY_FAST),
            (0.0351, SpeedTier.IMPOSSIBLY_FAST),
        ],
    )
    def test_classify_peak_speed_boundaries(self, vel: float, expected: SpeedTier):
        assert classify_peak_speed(vel) == expected

    @pytest.mark.parametrize(
        ("vel", "expected"),
        [
            (0.0002, SpeedTier.VERY_SLOW),
            (0.0004, SpeedTier.SLOW),
            (0.0010, SpeedTier.MEDIUM),
            (0.0018, SpeedTier.FAST),
            (0.0028, SpeedTier.VERY_FAST),
            (0.0040, SpeedTier.IMPOSSIBLY_FAST),
        ],
    )
    def test_classify_mean_speed_boundaries(self, vel: float, expected: SpeedTier):
        assert classify_mean_speed(vel) == expected

    def test_ms_to_s_rounding(self):
        assert ms_to_s(45124.0) == 45.12
        assert ms_to_s(1250.0) == 1.25

    def test_full_chart_strip_and_v2_conversion_is_idempotent(self):
        raw_rec = _sample_raw_record()
        stripped = build_full_chart_telemetry(raw_rec)
        for forbidden_key in ("song_id", "chart_hash", "source_file", "artist"):
            assert forbidden_key not in stripped

        v2 = _convert_telemetry(stripped, "full_chart")
        kin = v2["kinematic_data"]
        assert kin["mean_speed"] == "fast"
        assert kin["peak_speed"] == "impossibly fast"
        assert "mean_velocity" not in kin
        assert "v_max" not in v2

        b_spike, b_nps, b_cross = kin["bottlenecks"]
        assert b_spike["start_time_s"] == 45.12
        assert b_spike["end_time_s"] == 45.16
        assert b_spike["severity"] == "impossibly fast"
        assert b_nps["severity"] == 16.0
        assert b_cross["severity"] == 1.25

        # Running conversion a second time must be a no-op
        assert _convert_telemetry(v2, "full_chart") == v2

    def test_single_window_selection_and_conversion(self):
        raw_rec = _sample_raw_record()
        win = build_single_window_telemetry(raw_rec, preferred_type="CROSSOVER_WINDOW")
        assert win is not None
        assert win["bottleneck"]["type"] == "CROSSOVER_WINDOW"

        v2 = _convert_telemetry(win, "single_window")
        assert v2["bottleneck"]["start_time_s"] == 80.5
        assert v2["bottleneck"]["end_time_s"] == 81.75
        assert v2["bottleneck"]["severity"] == 1.25
        assert _convert_telemetry(v2, "single_window") == v2

        empty_rec = _sample_raw_record()
        empty_rec["kinematic_data"]["bottlenecks"] = []
        assert build_single_window_telemetry(empty_rec, preferred_type="NPS_BURST") is None

    def test_convert_bottleneck_idempotent(self):
        raw_b = _sample_raw_record()["kinematic_data"]["bottlenecks"][2]
        converted = _convert_bottleneck(raw_b)
        assert converted["severity"] == 1.25
        assert _convert_bottleneck(converted) == converted

    def test_format_telemetry_for_llm_and_build_messages(self):
        raw_rec = _sample_raw_record()

        fc = format_telemetry_for_llm(raw_rec, task_type="full_chart")
        assert fc["kinematic_data"]["peak_speed"] == "impossibly fast"
        assert fc["kinematic_data"]["bottlenecks"][0]["start_time_s"] == 45.12

        sw = format_telemetry_for_llm(raw_rec, task_type="single_window", bottleneck_index=2)
        assert sw["bottleneck"]["type"] == "CROSSOVER_WINDOW"
        assert sw["bottleneck"]["severity"] == 1.25

        msgs = build_llm_messages(raw_rec, "Break down this chart.")
        assert len(msgs) == 2
        assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert msgs[1]["role"] == "user"
        assert "Break down this chart." in msgs[1]["content"]
        assert '"peak_speed": "impossibly fast"' in msgs[1]["content"]

        with pytest.raises(IndexError):
            format_telemetry_for_llm(raw_rec, task_type="single_window", bottleneck_index=99)


class TestEvalResponses:
    def test_valid_rows_pass_strictly(self):
        for row in (
            _valid_full_chart_row("fast"),
            _valid_full_chart_row("impossibly fast"),
            _valid_single_window_row(),
        ):
            res = evaluate_row(row)
            assert res == {"format": [], "grounding": [], "hallucinations": []}

    def test_detects_format_violations(self):
        row = _valid_full_chart_row("fast")
        row["messages"][2]["content"] = (
            "### Difficulty Overview\n"
            "Peaks at 16 NPS (very intense) over 100 ms with an impossibly fast jump."
        )
        res = evaluate_row(row)
        joined = " | ".join(res["format"])
        assert "parenthesis" in joined
        assert "raw NPS" in joined
        assert "forbidden unit 'ms'" in joined
        assert "missing heading ### Key Bottlenecks" in joined
        assert "missing heading ### Practice Focus" in joined
        assert "false impossibly fast overspeed flag" in joined

    def test_detects_missed_overspeed_flag(self):
        row = _valid_full_chart_row("impossibly fast")
        row["messages"][2]["content"] = row["messages"][2]["content"].replace("impossibly fast", "very fast").replace(
            "overspeed", "quick"
        )
        res = evaluate_row(row)
        assert "missed impossibly fast overspeed flag" in res["format"]

    def test_detects_grounding_violations(self):
        row = _valid_single_window_row()
        row["messages"][2]["content"] = (
            "### Section Analysis\n"
            "From 99.99s to 45.16s, your left hand hits buttons [5, 7] at 18 notes per second.\n\n"
            "### Execution & Practice Tip\n"
            "- Stay relaxed."
        )
        res = evaluate_row(row)
        assert any("99.99s" in e for e in res["grounding"])
        assert any("ungrounded button 7" in e for e in res["grounding"])

    def test_detects_hallucinations(self):
        row = _valid_single_window_row()
        row["messages"][2]["content"] = (
            "### Section Analysis\n"
            "From 45.12s to 45.16s, follow the slide and touch zone onto buttons [5, 9].\n\n"
            "### Execution & Practice Tip\n"
            "- Watch the star note."
        )
        res = evaluate_row(row)
        joined = " | ".join(res["hallucinations"])
        assert "slide" in joined
        assert "touch zone" in joined
        assert "star note" in joined
        assert "nonexistent button 9" in joined

    def test_evaluate_dataset_summary_metrics(self):
        good = _valid_single_window_row()
        bad = _valid_single_window_row()
        bad["messages"][2]["content"] += "\nWatch out for the slide."

        summary, _ = evaluate_dataset([good, bad])
        assert summary["total"] == 2
        assert summary["format_compliance_pct"] == 100.0
        assert summary["grounding_accuracy_pct"] == 100.0
        assert summary["hallucination_count"] == 1
        assert summary["hallucination_rows"] == 1
        assert summary["overall_pass_pct"] == 50.0


class TestOptionASplit:
    def test_split_keeps_song_ids_disjoint_and_seeds_in_train_only(self, tmp_path: Path):
        seed_path = tmp_path / "seed.jsonl"
        distilled_path = tmp_path / "distilled.jsonl"
        out_dir = tmp_path / "splits"

        seed_rows = [
            {**_valid_single_window_row(), "song_id": f"seed_song_{i}"}
            for i in range(3)
        ]
        # 10 distilled songs, 2 rows per song + 1 leaked seed song that must be excluded from val/test
        distilled_rows = [
            {**_valid_single_window_row(), "song_id": f"dist_song_{i}", "difficulty": d}
            for i in range(10)
            for d in (4, 5)
        ]
        distilled_rows.append({**_valid_single_window_row(), "song_id": "seed_song_0", "difficulty": 6})

        seed_path.write_text("\n".join(json.dumps(r) for r in seed_rows) + "\n", encoding="utf-8")
        distilled_path.write_text("\n".join(json.dumps(r) for r in distilled_rows) + "\n", encoding="utf-8")

        split_dataset_option_a(distilled_path, seed_path, out_dir, val_ratio=0.2, test_ratio=0.2, seed=7)

        train = [json.loads(l) for l in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        val = [json.loads(l) for l in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()]
        test = [json.loads(l) for l in (out_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()]

        tr_songs = {r["song_id"] for r in train}
        va_songs = {r["song_id"] for r in val}
        te_songs = {r["song_id"] for r in test}

        assert tr_songs.isdisjoint(va_songs)
        assert tr_songs.isdisjoint(te_songs)
        assert va_songs.isdisjoint(te_songs)
        assert {"seed_song_0", "seed_song_1", "seed_song_2"}.issubset(tr_songs)
        assert len(val) == 4  # 2 songs * 2 difficulties
        assert len(test) == 4  # 2 songs * 2 difficulties
