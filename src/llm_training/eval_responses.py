from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from populate_seed_samples import SpeedTier  # noqa: E402

_TIME_RE = re.compile(r"\b(\d+(?:\.\d+)?)s\b")
_NPS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s+notes per second\b", re.IGNORECASE)
_BTN_LIST_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

HALLUCINATION_TERMS = ("slide", "touch sensor", "star note", "touch zone")
FORBIDDEN_UNIT_TERMS = (" ms", "units/ms")


def evaluate_row(row: dict[str, Any]) -> dict[str, list[str]]:
    """Evaluate one coaching row and return categorized errors: format, grounding, hallucinations."""
    format_errors: list[str] = []
    grounding_errors: list[str] = []
    hallucination_errors: list[str] = []

    msgs = row.get("messages", [])
    if len(msgs) != 3:
        return {
            "format": ["messages length != 3"],
            "grounding": [],
            "hallucinations": [],
        }

    if any(not m.get("content", "").strip() for m in msgs):
        format_errors.append("empty message content")

    asst = msgs[2].get("content", "")
    lower_asst = asst.lower()
    ttype = row.get("task_type", "full_chart")
    tel = row.get("telemetry", {})

    # 1. Format & schema compliance checks
    if "(" in asst or ")" in asst:
        format_errors.append("parenthesis found in assistant content")
    if "NPS" in asst:
        format_errors.append("raw NPS abbreviation found in assistant content")
    for unit_term in FORBIDDEN_UNIT_TERMS:
        if unit_term in lower_asst:
            format_errors.append(f"forbidden unit '{unit_term.strip()}'")

    if ttype == "full_chart":
        for h in ("### Difficulty Overview", "### Key Bottlenecks", "### Practice Focus"):
            if h not in asst:
                format_errors.append(f"missing heading {h}")
        ps = tel.get("kinematic_data", {}).get("peak_speed")
        mentions_overspeed = "overspeed" in lower_asst or "impossibly fast" in lower_asst
        if ps == SpeedTier.IMPOSSIBLY_FAST.value and not mentions_overspeed:
            format_errors.append("missed impossibly fast overspeed flag")
        if ps != SpeedTier.IMPOSSIBLY_FAST.value and mentions_overspeed:
            format_errors.append("false impossibly fast overspeed flag")
    else:
        for h in ("### Section Analysis", "### Execution & Practice Tip"):
            if h not in asst:
                format_errors.append(f"missing heading {h}")

    # 2. Hallucination checks (out-of-scope mechanics & impossible button IDs)
    for bad in HALLUCINATION_TERMS:
        if bad in lower_asst:
            hallucination_errors.append(f"mentioned out-of-scope mechanic '{bad}'")

    # 3. Strict timestamp / button / metric grounding checks
    if ttype == "full_chart":
        kin = tel.get("kinematic_data", {})
        bns = kin.get("bottlenecks", [])
        allowed_nps: set[float] = (
            {float(kin["peak_rolling_nps"])} if "peak_rolling_nps" in kin else set()
        )
    else:
        bn = tel.get("bottleneck")
        bns = [bn] if bn else []
        allowed_nps = set()

    allowed_times: set[float] = set()
    allowed_buttons: set[int] = set()
    for b in bns:
        allowed_times.add(float(b["start_time_s"]))
        allowed_times.add(float(b["end_time_s"]))
        allowed_times.add(round(float(b["end_time_s"]) - float(b["start_time_s"]), 2))
        if b["type"] == "CROSSOVER_WINDOW":
            allowed_times.add(float(b["severity"]))
        elif b["type"] == "NPS_BURST":
            allowed_nps.add(float(b["severity"]))
        for btn in b.get("buttons", []):
            allowed_buttons.add(int(btn))

    for m in _TIME_RE.finditer(asst):
        raw_num = m.group(1)
        val = float(raw_num)
        exact_ok = any(abs(val - t) <= 0.02 for t in allowed_times)
        approx_ok = ("." not in raw_num) and any(int(t) == int(val) for t in allowed_times)
        if not (exact_ok or approx_ok):
            grounding_errors.append(f"ungrounded timestamp {raw_num}s")

    for m in _NPS_RE.finditer(asst):
        val = float(m.group(1))
        if allowed_nps and not any(abs(val - n) <= 0.05 for n in allowed_nps):
            grounding_errors.append(f"ungrounded notes-per-second value {val}")

    for m in _BTN_LIST_RE.finditer(asst):
        btns = [int(x.strip()) for x in m.group(1).split(",")]
        for btn in btns:
            if btn < 1 or btn > 8:
                hallucination_errors.append(f"nonexistent button {btn}")
            elif allowed_buttons and btn not in allowed_buttons:
                grounding_errors.append(f"ungrounded button {btn} in [{m.group(1)}]")

    return {
        "format": format_errors,
        "grounding": grounding_errors,
        "hallucinations": hallucination_errors,
    }


def validate_strict_grounding(row: dict[str, Any]) -> list[str]:
    """Flat error list wrapper used by distill_teacher.py and quality gates."""
    res = evaluate_row(row)
    return res["format"] + res["grounding"] + res["hallucinations"]


def evaluate_dataset(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, list[str]]]]:
    """Score a full dataset and return aggregate metrics plus per-row error breakdowns."""
    per_row = [evaluate_row(r) for r in rows]
    n = len(rows)
    if n == 0:
        return {"total": 0}, per_row

    format_pass = sum(1 for e in per_row if not e["format"])
    grounding_pass = sum(1 for e in per_row if not e["grounding"])
    hallucination_rows = sum(1 for e in per_row if e["hallucinations"])
    hallucination_total = sum(len(e["hallucinations"]) for e in per_row)
    overall_pass = sum(
        1 for e in per_row if not (e["format"] or e["grounding"] or e["hallucinations"])
    )

    top_format = Counter(err for e in per_row for err in e["format"]).most_common(5)
    top_grounding = Counter(err for e in per_row for err in e["grounding"]).most_common(5)
    top_hallucinations = Counter(err for e in per_row for err in e["hallucinations"]).most_common(5)

    summary = {
        "total": n,
        "overall_pass_pct": round(100.0 * overall_pass / n, 2),
        "format_compliance_pct": round(100.0 * format_pass / n, 2),
        "grounding_accuracy_pct": round(100.0 * grounding_pass / n, 2),
        "hallucination_count": hallucination_total,
        "hallucination_rows": hallucination_rows,
        "top_format_errors": top_format,
        "top_grounding_errors": top_grounding,
        "top_hallucinations": top_hallucinations,
    }
    return summary, per_row


def print_eval_report(summary: dict[str, Any], label: str = "Evaluation") -> None:
    print(f"\n================ {label} ({summary['total']} rows) ================")
    if summary["total"] == 0:
        print("No rows to evaluate.")
        return
    print(f"  Format / schema compliance rate: {summary['format_compliance_pct']:.2f}%")
    print(f"  Timestamp/button/metric grounding: {summary['grounding_accuracy_pct']:.2f}%")
    print(
        f"  Hallucination count: {summary['hallucination_count']} "
        f"(across {summary['hallucination_rows']} rows)"
    )
    print(f"  Overall strict pass rate: {summary['overall_pass_pct']:.2f}%")
    if summary["top_format_errors"]:
        print(f"  Top format issues: {summary['top_format_errors']}")
    if summary["top_grounding_errors"]:
        print(f"  Top grounding issues: {summary['top_grounding_errors']}")
    if summary["top_hallucinations"]:
        print(f"  Top hallucinations: {summary['top_hallucinations']}")


def _call_chat_endpoint(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout_s: int = 90,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib_request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib_request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()
    except urllib_error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"HTTP {e.code} from {url}: {body}") from e


def run_endpoint_inference(
    test_rows: list[dict[str, Any]],
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    concurrency: int,
) -> list[dict[str, Any]]:
    """Run a candidate model (e.g. base Qwen or LoRA) on test_rows via OpenAI-compatible API."""
    predictions: list[dict[str, Any] | None] = [None] * len(test_rows)

    def _infer(idx_row: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
        i, row = idx_row
        prompt_msgs = [row["messages"][0], row["messages"][1]]
        reply = _call_chat_endpoint(base_url, api_key, model, prompt_msgs, temperature, max_tokens)
        pred_row = dict(row)
        pred_row["messages"] = [row["messages"][0], row["messages"][1], {"role": "assistant", "content": reply}]
        return i, pred_row

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [pool.submit(_infer, item) for item in enumerate(test_rows)]
        done = 0
        for fut in as_completed(futures):
            i, pred_row = fut.result()
            predictions[i] = pred_row
            done += 1
            if done % 10 == 0 or done == len(test_rows):
                print(f"Inference [{done}/{len(test_rows)}] complete.")

    return [p for p in predictions if p is not None]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen base/LoRA coaching outputs on format, grounding, and hallucinations."
    )
    parser.add_argument("-i", "--input", type=Path, required=True, help="Input JSONL (test.jsonl or predictions.jsonl).")
    parser.add_argument("--label", type=str, default="Base Eval", help="Label printed in the report header.")

    # Optional live inference mode (e.g. Ollama, vLLM, or OpenRouter Qwen endpoint)
    parser.add_argument("--run-model", type=str, default=None, help="If set, run this model on --input via OpenAI-compatible API.")
    parser.add_argument("--base-url", type=str, default=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"))
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out-predictions", type=Path, default=None, help="Save generated model predictions JSONL here.")
    args = parser.parse_args()

    input_rows = [json.loads(l) for l in args.input.read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.run_model:
        api_key = os.environ.get(args.api_key_env, "").strip()
        eval_rows = run_endpoint_inference(
            test_rows=input_rows,
            base_url=args.base_url,
            api_key=api_key,
            model=args.run_model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
        )
        if args.out_predictions:
            args.out_predictions.parent.mkdir(parents=True, exist_ok=True)
            with args.out_predictions.open("w", encoding="utf-8") as fout:
                for r in eval_rows:
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"Saved {len(eval_rows)} predictions -> {args.out_predictions}")
    else:
        eval_rows = input_rows

    summary, _ = evaluate_dataset(eval_rows)
    print_eval_report(summary, label=args.run_model or args.label)


if __name__ == "__main__":
    main()
