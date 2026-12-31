from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

# Ensure sibling helpers in src/llm_training are importable regardless of cwd
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from build_seed_template import (  # noqa: E402
    BOTTLENECK_CYCLE,
    DEFAULT_V_MAX,
    build_full_chart_telemetry,
    build_single_window_telemetry,
)
from populate_seed_samples import (  # noqa: E402
    SYSTEM_PROMPT,
    _convert_telemetry,
    validate_row,
)

DEFAULT_SOLVED_JSONL = Path("data/processed/solved_all_dedup.jsonl")
DEFAULT_SEED_JSONL = Path("src/llm_training/seed_dataset/seed_template.jsonl")
DEFAULT_QUESTIONS_MD = Path("src/llm_training/user_questions.md")
DEFAULT_OUT_DIR = Path("data/llm")

COACHING_TONES = (
    "Encouraging and chill mentor: warm, reassuring, relaxed sentence rhythm.",
    "Structured sports coach: crisp, action-oriented drill plan and clear priorities.",
    "Casual arcade buddy: friendly, natural young-adult tone without slang overload.",
    "Biomechanics analyst: sharp focus on physical load, hand travel, and alternation mechanics.",
    "Direct and no-nonsense breakdown: punchy, concise, zero fluff.",
    "High-energy hype coach: motivating boss-chart energy while staying grounded and practical.",
)

_TIME_RE = re.compile(r"\b(\d+(?:\.\d+)?)s\b")
_NPS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s+notes per second\b", re.IGNORECASE)
_BTN_LIST_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def parse_level_float(level_raw: Any) -> float | None:
    """Parse level strings like '13.5', '14+', '7.0' into a sortable float; return None for '?'/utage."""
    if level_raw is None:
        return None
    s = str(level_raw).strip()
    if not s or "?" in s:
        return None
    if s.endswith("+"):
        try:
            return float(s[:-1]) + 0.6
        except ValueError:
            return None
    try:
        return float(s)
    except ValueError:
        return None


def difficulty_bucket(level_val: float) -> str:
    if level_val < 8.0:
        return "low_1_to_7"
    if level_val < 11.0:
        return "mid_8_to_10"
    if level_val < 13.0:
        return "high_11_to_12"
    if level_val < 14.0:
        return "expert_13"
    return "master_14_plus"


def load_questions(path: Path) -> tuple[list[str], list[str]]:
    """Parse quoted questions under ## Full Chart Questions and ## Single Window Questions."""
    full_qs: list[str] = []
    win_qs: list[str] = []
    section: str | None = None

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        lower = line.lower()
        if lower.startswith("##") and "full chart" in lower:
            section = "full"
            continue
        if lower.startswith("##") and "single window" in lower:
            section = "window"
            continue
        if line.startswith('"') and line.endswith('"') and len(line) > 2:
            q = line[1:-1]
            if section == "full":
                full_qs.append(q)
            elif section == "window":
                win_qs.append(q)

    if not full_qs or not win_qs:
        raise ValueError(f"Could not parse both question sections from {path}")
    return full_qs, win_qs


def load_seed_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_candidate_charts(
    solved_jsonl: Path,
    exclude_song_ids: set[str],
) -> list[dict[str, Any]]:
    """Load feasible charts from solved_all_dedup.jsonl excluding seed song_ids."""
    candidates: list[dict[str, Any]] = []
    with solved_jsonl.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            if not rec.get("is_feasible", False):
                continue
            if rec.get("song_id") in exclude_song_ids:
                continue
            lvl = parse_level_float(rec.get("level"))
            if lvl is None:
                continue
            rec["_level_float"] = lvl
            candidates.append(rec)
    return candidates


def sample_distillation_tasks(
    candidates: list[dict[str, Any]],
    total_samples: int,
    single_window_ratio: float,
    full_qs: list[str],
    win_qs: list[str],
    v_max: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Stratify charts across difficulty buckets and build normalized full_chart / single_window tasks."""
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in candidates:
        by_bucket[difficulty_bucket(rec["_level_float"])].append(rec)

    for bucket_list in by_bucket.values():
        rng.shuffle(bucket_list)

    bucket_names = sorted(by_bucket.keys())
    selected_charts: list[dict[str, Any]] = []
    bucket_ptrs = {b: 0 for b in bucket_names}

    # Round-robin across difficulty buckets for balanced level coverage
    while len(selected_charts) < total_samples:
        progressed = False
        for b in bucket_names:
            if len(selected_charts) >= total_samples:
                break
            ptr = bucket_ptrs[b]
            if ptr < len(by_bucket[b]):
                selected_charts.append(by_bucket[b][ptr])
                bucket_ptrs[b] = ptr + 1
                progressed = True
        if not progressed:
            break

    rng.shuffle(selected_charts)
    target_single = round(len(selected_charts) * single_window_ratio)

    tasks: list[dict[str, Any]] = []
    single_count = 0
    for idx, rec in enumerate(selected_charts):
        want_single = idx < target_single
        task_type = "full_chart"
        window_idx = 0

        if want_single:
            preferred = BOTTLENECK_CYCLE[single_count % len(BOTTLENECK_CYCLE)]
            raw_tel = build_single_window_telemetry(rec, preferred_type=preferred, v_max=v_max)
            if raw_tel is not None:
                task_type = "single_window"
                single_count += 1
                bns = rec["kinematic_data"].get("bottlenecks", [])
                chosen = raw_tel["bottleneck"]
                window_idx = next((i for i, b in enumerate(bns) if b == chosen), 0)
            else:
                raw_tel = build_full_chart_telemetry(rec, v_max=v_max)
        else:
            raw_tel = build_full_chart_telemetry(rec, v_max=v_max)

        telemetry = _convert_telemetry(raw_tel, task_type)
        q_pool = full_qs if task_type == "full_chart" else win_qs
        question = rng.choice(q_pool)
        tone = COACHING_TONES[idx % len(COACHING_TONES)]
        sample_id = f"{rec['song_id']}__d{rec['difficulty']}__{task_type}__w{window_idx}"

        tasks.append(
            {
                "sample_id": sample_id,
                "song_id": rec["song_id"],
                "difficulty": rec["difficulty"],
                "level": rec.get("level"),
                "task_type": task_type,
                "tone": tone,
                "question": question,
                "telemetry": telemetry,
            }
        )

    return tasks


def validate_strict_grounding(row: dict[str, Any]) -> list[str]:
    """Run format/style validation plus strict timestamp, button, and NPS grounding checks."""
    errors = validate_row(row)
    asst = row["messages"][2]["content"]
    tel = row["telemetry"]
    ttype = row["task_type"]

    if ttype == "full_chart":
        kin = tel["kinematic_data"]
        bns = kin.get("bottlenecks", [])
        allowed_nps: set[float] = {float(kin["peak_rolling_nps"])}
    else:
        bns = [tel["bottleneck"]]
        allowed_nps = set()

    allowed_times: set[float] = set()
    allowed_buttons: set[int] = set()
    for b in bns:
        allowed_times.add(float(b["start_time_s"]))
        allowed_times.add(float(b["end_time_s"]))
        # Also allow duration delta (e.g., 0.08s or crossover severity in seconds)
        allowed_times.add(round(float(b["end_time_s"]) - float(b["start_time_s"]), 2))
        if b["type"] == "CROSSOVER_WINDOW":
            allowed_times.add(float(b["severity"]))
        elif b["type"] == "NPS_BURST":
            allowed_nps.add(float(b["severity"]))
        for btn in b.get("buttons", []):
            allowed_buttons.add(int(btn))

    # Check cited timestamps (exact within 0.02s; whole-second approximations allowed if matching an integer second in JSON)
    for m in _TIME_RE.finditer(asst):
        raw_num = m.group(1)
        val = float(raw_num)
        exact_ok = any(abs(val - t) <= 0.02 for t in allowed_times)
        approx_ok = ("." not in raw_num) and any(int(t) == int(val) for t in allowed_times)
        if not (exact_ok or approx_ok):
            errors.append(f"ungrounded timestamp {raw_num}s")

    # Check cited notes-per-second values
    for m in _NPS_RE.finditer(asst):
        val = float(m.group(1))
        if allowed_nps and not any(abs(val - n) <= 0.05 for n in allowed_nps):
            errors.append(f"ungrounded notes-per-second value {val}")

    # Check cited button lists
    for m in _BTN_LIST_RE.finditer(asst):
        btns = [int(x.strip()) for x in m.group(1).split(",")]
        for btn in btns:
            if btn < 1 or btn > 8:
                errors.append(f"invalid button number {btn}")
            elif allowed_buttons and btn not in allowed_buttons:
                errors.append(f"ungrounded button {btn} in [{m.group(1)}]")

    return errors


def build_teacher_messages(
    task: dict[str, Any],
    seed_pool: list[dict[str, Any]],
    few_shot_k: int,
    rng: random.Random,
    repair_feedback: list[str] | None = None,
    previous_draft: str | None = None,
) -> list[dict[str, str]]:
    """Build system + rotating few-shot exemplars + target user prompt for the teacher API."""
    matching_seeds = [s for s in seed_pool if s["task_type"] == task["task_type"]]
    exemplars = rng.sample(matching_seeds, k=min(few_shot_k, len(matching_seeds)))

    teacher_system = (
        f"{SYSTEM_PROMPT}\n\n"
        "Additional formatting and style rules for your response:\n"
        "- Never use parentheses anywhere in your answer.\n"
        "- Always write 'notes per second' instead of the abbreviation 'NPS'.\n"
        "- Use natural human labels for bottlenecks (Speed Spike, Fast Burst, Arm Crossover, Jack Cluster) "
        "and hands (your left hand, your right hand, both hands).\n"
        "- If a button list has more than 8 items, show the first 8 in brackets and state the total hits.\n"
        "- Use Markdown headings: "
        + (
            "'### Difficulty Overview', '### Key Bottlenecks', and '### Practice Focus'."
            if task["task_type"] == "full_chart"
            else "'### Section Analysis' and '### Execution & Practice Tip'."
        )
        + f"\n- Adopt this coaching tone naturally without announcing it: {task['tone']}"
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": teacher_system}]
    for ex in exemplars:
        messages.append({"role": "user", "content": ex["messages"][1]["content"]})
        messages.append({"role": "assistant", "content": ex["messages"][2]["content"]})

    telemetry_json = json.dumps(task["telemetry"], indent=2, ensure_ascii=False)
    target_user = f"{task['question']}\n\n```json\n{telemetry_json}\n```"
    messages.append({"role": "user", "content": target_user})

    if repair_feedback and previous_draft:
        messages.append({"role": "assistant", "content": previous_draft})
        err_str = "; ".join(repair_feedback)
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Your previous draft failed these grounding/format checks: {err_str}. "
                    "Rewrite the response cleanly fixing every listed issue while keeping all numbers strictly grounded in the JSON."
                ),
            }
        )

    return messages


def call_openai_compatible_chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout_s: int = 60,
    max_retries: int = 4,
) -> tuple[str, dict[str, int]]:
    """Zero-dependency OpenAI-compatible /chat/completions HTTP call with exponential backoff."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib_request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib_request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage", {})
            return content, {
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
            }
        except urllib_error.HTTPError as e:
            last_err = e
            if e.code in {429, 500, 502, 503, 504} and attempt + 1 < max_retries:
                time.sleep(min(30.0, (2.0**attempt) + random.uniform(0.1, 0.8)))
                continue
            body = e.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"HTTP {e.code} from {url}: {body}") from e
        except (urllib_error.URLError, TimeoutError) as e:
            last_err = e
            if attempt + 1 < max_retries:
                time.sleep(min(30.0, (2.0**attempt) + random.uniform(0.1, 0.8)))
                continue
            raise RuntimeError(f"Network error calling {url}: {e}") from e

    raise RuntimeError(f"Teacher API call failed after {max_retries} retries: {last_err}")


def split_dataset_option_a(
    distilled_jsonl: Path,
    seed_jsonl: Path,
    out_dir: Path,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> None:
    """Option A split: group distilled rows strictly by song_id; merge seed rows into train only."""
    distilled = [json.loads(l) for l in distilled_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    seed_rows = load_seed_rows(seed_jsonl)
    seed_song_ids = {r["song_id"] for r in seed_rows}

    by_song: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in distilled:
        if row["song_id"] in seed_song_ids:
            continue  # Safety guard: never allow seed songs into val/test
        by_song[row["song_id"]].append(row)

    song_ids = sorted(by_song.keys())
    rng = random.Random(seed)
    rng.shuffle(song_ids)

    n_songs = len(song_ids)
    n_test = max(1, round(n_songs * test_ratio)) if n_songs >= 3 else 0
    n_val = max(1, round(n_songs * val_ratio)) if n_songs >= 3 else 0

    test_songs = set(song_ids[:n_test])
    val_songs = set(song_ids[n_test : n_test + n_val])
    train_songs = set(song_ids[n_test + n_val :])

    train_rows: list[dict[str, Any]] = list(seed_rows)
    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    for sid in train_songs:
        train_rows.extend(by_song[sid])
    for sid in val_songs:
        val_rows.extend(by_song[sid])
    for sid in test_songs:
        test_rows.extend(by_song[sid])

    # Verify zero song_id leakage across splits
    tr_s = {r["song_id"] for r in train_rows}
    va_s = {r["song_id"] for r in val_rows}
    te_s = {r["song_id"] for r in test_rows}
    assert tr_s.isdisjoint(va_s) and tr_s.isdisjoint(te_s) and va_s.isdisjoint(te_s), "Song leakage detected!"

    rng.shuffle(train_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in (("train.jsonl", train_rows), ("val.jsonl", val_rows), ("test.jsonl", test_rows)):
        p = out_dir / name
        with p.open("w", encoding="utf-8") as fout:
            for r in subset:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"Option A song-level split complete -> {out_dir}\n"
        f"  train.jsonl: {len(train_rows)} rows ({len(tr_s)} songs, includes {len(seed_rows)} seed rows)\n"
        f"  val.jsonl:   {len(val_rows)} rows ({len(va_s)} songs)\n"
        f"  test.jsonl:  {len(test_rows)} rows ({len(te_s)} songs)"
    )


def print_diversity_audit(distilled_jsonl: Path) -> None:
    if not distilled_jsonl.exists():
        return
    rows = [json.loads(l) for l in distilled_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return
    openings: list[str] = []
    for r in rows:
        lines = [ln.strip() for ln in r["messages"][2]["content"].splitlines() if ln.strip() and not ln.startswith("#")]
        if lines:
            first_sent = lines[0].split(".")[0][:80]
            openings.append(first_sent)
    unique_ratio = (len(set(openings)) / len(openings)) * 100.0 if openings else 0.0
    print(f"Diversity audit ({len(rows)} rows): {len(set(openings))}/{len(openings)} ({unique_ratio:.1f}%) unique openings.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Option A teacher-model distillation pipeline for mai-solver coaching data."
    )
    parser.add_argument("--solved-jsonl", type=Path, default=DEFAULT_SOLVED_JSONL)
    parser.add_argument("--seed-jsonl", type=Path, default=DEFAULT_SEED_JSONL)
    parser.add_argument("--questions-md", type=Path, default=DEFAULT_QUESTIONS_MD)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-samples", type=int, default=600, help="Number of distilled rows to generate.")
    parser.add_argument("--single-window-ratio", type=float, default=0.4)
    parser.add_argument("--few-shot", type=int, default=2, help="Rotating gold exemplars per teacher call.")
    parser.add_argument("--v-max", type=float, default=DEFAULT_V_MAX)
    parser.add_argument("--seed", type=int, default=42)

    # Teacher API settings (any OpenAI-compatible endpoint: OpenAI, Gemini, OpenRouter, Ollama, etc.)
    parser.add_argument("--base-url", type=str, default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="Sample tasks & preview prompts without calling the API.")

    # Option A post-distillation split controls
    parser.add_argument("--split-after", action="store_true", help="Run Option A song-level train/val/test split after distillation.")
    parser.add_argument("--split-only", action="store_true", help="Skip API calls and only run Option A split on existing distilled_raw.jsonl.")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    distilled_path = out_dir / "distilled_raw.jsonl"
    rejected_path = out_dir / "rejected.jsonl"

    if args.split_only:
        split_dataset_option_a(distilled_path, args.seed_jsonl, out_dir, args.val_ratio, args.test_ratio, args.seed)
        print_diversity_audit(distilled_path)
        return

    seed_rows = load_seed_rows(args.seed_jsonl)
    seed_song_ids = {r["song_id"] for r in seed_rows}
    full_qs, win_qs = load_questions(args.questions_md)
    candidates = load_candidate_charts(args.solved_jsonl, exclude_song_ids=seed_song_ids)

    tasks = sample_distillation_tasks(
        candidates=candidates,
        total_samples=args.num_samples,
        single_window_ratio=args.single_window_ratio,
        full_qs=full_qs,
        win_qs=win_qs,
        v_max=args.v_max,
        seed=args.seed,
    )

    # Resume support: skip sample_ids already written to distilled_raw.jsonl
    completed_ids: set[str] = set()
    if distilled_path.exists():
        for line in distilled_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if "sample_id" in rec:
                    completed_ids.add(rec["sample_id"])

    pending = [t for t in tasks if t["sample_id"] not in completed_ids]
    bucket_counts = Counter(difficulty_bucket(parse_level_float(t["level"]) or 0.0) for t in tasks)
    type_counts = Counter(t["task_type"] for t in tasks)
    print(
        f"Prepared {len(tasks)} tasks ({len(completed_ids)} already done, {len(pending)} pending) "
        f"from {len(candidates)} candidate charts (excluded {len(seed_song_ids)} seed songs)."
    )
    print(f"Task types: {dict(type_counts)} | Difficulty buckets: {dict(sorted(bucket_counts.items()))}")

    if args.dry_run:
        if pending:
            sample_msgs = build_teacher_messages(pending[0], seed_rows, args.few_shot, random.Random(args.seed))
            print(f"\n[DRY RUN] Sample prompt has {len(sample_msgs)} messages (system + {args.few_shot} few-shot pairs + target).")
            print("[DRY RUN] First target user prompt preview:\n" + sample_msgs[-1]["content"][:500] + "...")
        return

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key: set environment variable {args.api_key_env} (or pass --dry-run).")

    write_lock = threading.Lock()
    stats = {"accepted": 0, "rejected": 0, "prompt_tokens": 0, "completion_tokens": 0}
    reject_reasons: Counter[str] = Counter()

    def process_one(idx_task: tuple[int, dict[str, Any]]) -> None:
        i, task = idx_task
        local_rng = random.Random(args.seed + i * 7919)
        telemetry_json = json.dumps(task["telemetry"], indent=2, ensure_ascii=False)
        student_user = f"{task['question']}\n\n```json\n{telemetry_json}\n```"

        msgs = build_teacher_messages(task, seed_rows, args.few_shot, local_rng)
        answer, usage = call_openai_compatible_chat(
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            messages=msgs,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        p_tok = usage["prompt_tokens"]
        c_tok = usage["completion_tokens"]

        row = {
            "sample_id": task["sample_id"],
            "song_id": task["song_id"],
            "difficulty": task["difficulty"],
            "level": task["level"],
            "task_type": task["task_type"],
            "telemetry": task["telemetry"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": student_user},
                {"role": "assistant", "content": answer},
            ],
        }

        errs = validate_strict_grounding(row)
        if errs:
            # One repair retry with exact validation error feedback
            repair_msgs = build_teacher_messages(
                task, seed_rows, args.few_shot, local_rng, repair_feedback=errs, previous_draft=answer
            )
            answer, usage2 = call_openai_compatible_chat(
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                messages=repair_msgs,
                temperature=max(0.2, args.temperature - 0.3),
                max_tokens=args.max_tokens,
            )
            p_tok += usage2["prompt_tokens"]
            c_tok += usage2["completion_tokens"]
            row["messages"][2]["content"] = answer
            errs = validate_strict_grounding(row)

        with write_lock:
            stats["prompt_tokens"] += p_tok
            stats["completion_tokens"] += c_tok
            if not errs:
                with distilled_path.open("a", encoding="utf-8") as fout:
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                stats["accepted"] += 1
            else:
                with rejected_path.open("a", encoding="utf-8") as frej:
                    frej.write(json.dumps({"sample_id": task["sample_id"], "errors": errs, "row": row}, ensure_ascii=False) + "\n")
                stats["rejected"] += 1
                for e in errs:
                    reject_reasons[e.split(" ")[0]] += 1

            done = stats["accepted"] + stats["rejected"]
            if done % 10 == 0 or done == len(pending):
                print(
                    f"[{done}/{len(pending)}] accepted={stats['accepted']} rejected={stats['rejected']} "
                    f"tokens={stats['prompt_tokens']}+{stats['completion_tokens']}"
                )

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futures = [pool.submit(process_one, item) for item in enumerate(pending)]
        for fut in as_completed(futures):
            fut.result()

    print(
        f"\nDistillation finished: accepted={stats['accepted']}, rejected={stats['rejected']}, "
        f"prompt_tokens={stats['prompt_tokens']}, completion_tokens={stats['completion_tokens']}"
    )
    if reject_reasons:
        print(f"Top rejection categories: {dict(reject_reasons.most_common(5))}")

    print_diversity_audit(distilled_path)

    if args.split_after:
        split_dataset_option_a(distilled_path, args.seed_jsonl, out_dir, args.val_ratio, args.test_ratio, args.seed)


if __name__ == "__main__":
    main()
