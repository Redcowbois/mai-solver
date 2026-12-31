from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
from typing import Any

DEFAULT_IN_JSONL = Path("data/processed/solved_all_dedup.jsonl")
DEFAULT_OUT_JSONL = Path("src/llm_training/seed_dataset/seed_charts.jsonl")
V_MAX = 0.035


def parse_numeric_level(level_str: Any) -> float | None:
    if level_str is None:
        return None
    s = str(level_str).strip()
    m = re.match(r"^(\d+(?:\.\d+)?)(\+)?$", s)
    if not m:
        return None
    val = float(m.group(1))
    if m.group(2) and "." not in m.group(1):
        val += 0.7
    return val


def bottleneck_types(rec: dict[str, Any]) -> set[str]:
    return {b["type"] for b in rec["kinematic_data"].get("bottlenecks", [])}


def select_seed_charts(
    in_jsonl: Path = DEFAULT_IN_JSONL,
    out_jsonl: Path = DEFAULT_OUT_JSONL,
    total: int = 50,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)

    all_records: list[dict[str, Any]] = []
    with in_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if not rec.get("is_feasible"):
                continue
            lvl = parse_numeric_level(rec.get("level"))
            if lvl is None:
                continue
            rec["_num_level"] = lvl
            all_records.append(rec)

    rng.shuffle(all_records)

    selected: list[dict[str, Any]] = []
    used_songs: set[str] = set()
    used_hashes: set[str] = set()

    def pick(predicate, count: int, tag: str) -> int:
        picked = 0
        for rec in all_records:
            if picked >= count:
                break
            if rec["song_id"] in used_songs or rec["chart_hash"] in used_hashes:
                continue
            if predicate(rec):
                used_songs.add(rec["song_id"])
                used_hashes.add(rec["chart_hash"])
                rec_out = {k: v for k, v in rec.items() if not k.startswith("_")}
                rec_out["seed_bucket"] = tag
                selected.append(rec_out)
                picked += 1
        return picked

    # 1. Easy tier (Lv 1.0 - 7.9): 10 charts
    #    - 5 ultra-clean (0 jacks, 0 crossover, low velocity)
    #    - 5 general easy (Lv 4.0 - 7.9)
    pick(
        lambda r: 1.0 <= r["_num_level"] <= 5.5
        and r["kinematic_data"]["jack_count"] == 0
        and r["kinematic_data"]["crossover_duration_pct"] == 0.0,
        5,
        "easy_clean",
    )
    pick(lambda r: 5.5 < r["_num_level"] < 8.0, 5, "easy_general")

    # 2. Mid tier (Lv 8.0 - 12.9): 18 charts
    #    - 4 with hold_overlap_count > 0
    #    - 4 with skewed hand_balance (<= 0.42 or >= 0.58)
    #    - 4 with CROSSOVER_WINDOW
    #    - 6 general mid spanning Lv 8 - 12.9
    pick(
        lambda r: 8.0 <= r["_num_level"] < 13.0 and r["kinematic_data"]["hold_overlap_count"] > 0,
        4,
        "mid_hold_overlap",
    )
    pick(
        lambda r: 8.0 <= r["_num_level"] < 13.0
        and (r["kinematic_data"]["hand_balance"] <= 0.42 or r["kinematic_data"]["hand_balance"] >= 0.58),
        4,
        "mid_skewed_balance",
    )
    pick(
        lambda r: 8.0 <= r["_num_level"] < 13.0 and "CROSSOVER_WINDOW" in bottleneck_types(r),
        4,
        "mid_crossover",
    )
    pick(lambda r: 8.0 <= r["_num_level"] < 13.0, 6, "mid_general")

    # 3. Hard tier (Lv 13.0 - 15.5): 22 charts
    #    - 6 overspeed bursts (peak_velocity > v_max)
    #    - 5 heavy jack clusters
    #    - 5 heavy crossover windows (crossover_duration_pct >= 5%)
    #    - 6 general hard (Lv 13.0 - 15.5)
    pick(
        lambda r: r["_num_level"] >= 13.0 and r["kinematic_data"]["peak_velocity"] > V_MAX,
        6,
        "hard_overspeed",
    )
    pick(
        lambda r: r["_num_level"] >= 13.0
        and "JACK_CLUSTER" in bottleneck_types(r)
        and r["kinematic_data"]["jack_count"] >= 20,
        5,
        "hard_jacks",
    )
    pick(
        lambda r: r["_num_level"] >= 13.0
        and "CROSSOVER_WINDOW" in bottleneck_types(r)
        and r["kinematic_data"]["crossover_duration_pct"] >= 5.0,
        5,
        "hard_crossover",
    )
    pick(lambda r: r["_num_level"] >= 13.0, max(0, total - len(selected)), "hard_general")

    # Backfill if any bucket came up short
    if len(selected) < total:
        pick(lambda r: True, total - len(selected), "backfill")

    # Sort selected charts cleanly by numeric level
    selected.sort(key=lambda r: (parse_numeric_level(r.get("level")) or 0.0, r["title"]))

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for rec in selected:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Print summary
    buckets: dict[str, int] = {}
    btypes: dict[str, int] = {}
    overspeed = 0
    for rec in selected:
        buckets[rec["seed_bucket"]] = buckets.get(rec["seed_bucket"], 0) + 1
        if rec["kinematic_data"]["peak_velocity"] > V_MAX:
            overspeed += 1
        for bt in bottleneck_types(rec):
            btypes[bt] = btypes.get(bt, 0) + 1

    print(f"Selected {len(selected)} unique-song seed charts -> {out_jsonl}")
    print(f"Unique song_ids : {len({r['song_id'] for r in selected})}")
    print(f"Overspeed (>v_max): {overspeed}")
    print("Buckets         :", buckets)
    print("Bottlenecks     :", btypes)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Select a stratified 50-chart gold seed set from solved_all_dedup.jsonl.")
    parser.add_argument("-i", "--in-jsonl", type=Path, default=DEFAULT_IN_JSONL)
    parser.add_argument("-o", "--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    parser.add_argument("-n", "--total", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    select_seed_charts(args.in_jsonl, args.out_jsonl, args.total, args.seed)


if __name__ == "__main__":
    main()
