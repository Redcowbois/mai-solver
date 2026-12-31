from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eval_responses import evaluate_dataset, print_eval_report  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_INPUT = Path("src/llm_training/distilled_dataset/test.jsonl")
DEFAULT_OUT = Path("data/llm/base_qwen_preds.jsonl")


def _load_model_and_tokenizer(
    model_id: str,
    adapter_path: Path | None,
    load_in_4bit: bool,
) -> tuple[Any, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Missing ML dependencies. Install them in your GPU environment first:\n"
            "  pip install torch transformers accelerate bitsandbytes peft"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {"device_map": "auto"}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
    else:
        model_kwargs["torch_dtype"] = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))

    model.eval()
    return model, tokenizer


def _format_prompt(tokenizer: Any, messages: list[dict[str, str]], disable_thinking: bool) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if disable_thinking:
        kwargs["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        # Older tokenizers or Qwen2.5 don't accept enable_thinking
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def generate_predictions(
    rows: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    disable_thinking: bool,
) -> list[dict[str, Any]]:
    import torch

    prompts = [
        _format_prompt(tokenizer, [r["messages"][0], r["messages"][1]], disable_thinking)
        for r in rows
    ]

    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature

    predictions: list[dict[str, Any]] = []
    total = len(rows)

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_prompts = prompts[start:end]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
        ).to(model.device)

        input_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            outputs = model.generate(**inputs, **gen_kwargs)

        decoded = tokenizer.batch_decode(outputs[:, input_len:], skip_special_tokens=True)
        for row, reply in zip(rows[start:end], decoded):
            pred_row = dict(row)
            pred_row["messages"] = [
                row["messages"][0],
                row["messages"][1],
                {"role": "assistant", "content": reply.strip()},
            ]
            predictions.append(pred_row)

        print(f"Generated [{end}/{total}] responses.")

    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a local Hugging Face Qwen base (or LoRA-adapted) model on test.jsonl and score with eval_responses.py."
    )
    parser.add_argument("-i", "--input", type=Path, default=DEFAULT_INPUT, help="Input test JSONL.")
    parser.add_argument("-o", "--out-predictions", type=Path, default=DEFAULT_OUT, help="Output predictions JSONL.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Hugging Face model repo ID or local path.")
    parser.add_argument("--adapter-path", type=Path, default=None, help="Optional LoRA adapter directory to evaluate after training.")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load model in 4-bit NF4 via bitsandbytes.")
    parser.add_argument("--disable-thinking", action="store_true", help="Pass enable_thinking=False for Qwen3 chat templates.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=700)
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 for deterministic greedy eval.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of rows to evaluate.")
    parser.add_argument("--label", type=str, default=None, help="Report label (defaults to model name).")
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}")

    rows = [json.loads(l) for l in args.input.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"No rows found in {args.input}")

    model, tokenizer = _load_model_and_tokenizer(args.model, args.adapter_path, args.load_in_4bit)
    predictions = generate_predictions(
        rows=rows,
        model=model,
        tokenizer=tokenizer,
        batch_size=max(1, args.batch_size),
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        disable_thinking=args.disable_thinking,
    )

    args.out_predictions.parent.mkdir(parents=True, exist_ok=True)
    with args.out_predictions.open("w", encoding="utf-8") as fout:
        for r in predictions:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(predictions)} predictions -> {args.out_predictions}")

    label = args.label or (f"{args.model} + {args.adapter_path.name}" if args.adapter_path else args.model)
    summary, _ = evaluate_dataset(predictions)
    print_eval_report(summary, label=label)


if __name__ == "__main__":
    main()
