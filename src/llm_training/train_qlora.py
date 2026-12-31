from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_TRAIN = Path("src/llm_training/distilled_dataset/train.jsonl")
DEFAULT_VAL = Path("src/llm_training/distilled_dataset/val.jsonl")
DEFAULT_OUTPUT = Path("models/qwen-maimai-lora-mvp")

LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise SystemExit(f"File not found: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"No rows found in {path}")
    return rows


def _apply_chat_template(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool,
    disable_thinking: bool,
) -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if disable_thinking:
        kwargs["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def _tokenize_with_assistant_mask(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_length: int,
    disable_thinking: bool,
) -> list[dict[str, list[int]]]:
    """Build input_ids and labels where prompt tokens are masked with -100 (assistant-only loss)."""
    examples: list[dict[str, list[int]]] = []
    skipped_too_long = 0

    for row in rows:
        msgs = row.get("messages", [])
        if len(msgs) != 3 or msgs[2].get("role") != "assistant":
            continue

        prompt_text = _apply_chat_template(
            tokenizer,
            [msgs[0], msgs[1]],
            add_generation_prompt=True,
            disable_thinking=disable_thinking,
        )
        full_text = _apply_chat_template(
            tokenizer,
            msgs,
            add_generation_prompt=False,
            disable_thinking=disable_thinking,
        )

        # Ensure full_text starts cleanly with prompt_text; fall back to appending EOS if needed
        if full_text.startswith(prompt_text):
            completion_text = full_text[len(prompt_text) :]
        else:
            completion_text = msgs[2]["content"].strip() + (tokenizer.eos_token or "")

        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        completion_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
        if not completion_ids:
            continue

        input_ids = prompt_ids + completion_ids
        labels = [-100] * len(prompt_ids) + completion_ids

        if len(input_ids) > max_seq_length:
            # Drop overly long rows rather than silently cutting off the assistant completion
            skipped_too_long += 1
            continue

        examples.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            }
        )

    if skipped_too_long:
        print(f"Skipped {skipped_too_long} rows exceeding max_seq_length={max_seq_length}.")
    if not examples:
        raise SystemExit("No training examples remained after tokenization.")
    return examples


@dataclass
class PadCollator:
    pad_token_id: int

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids: list[list[int]] = []
        batch_attention: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def _check_imports() -> None:
    missing: list[str] = []
    for pkg in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        raise SystemExit(
            f"Missing required packages: {', '.join(missing)}\n"
            "Install them in your GPU environment first:\n"
            "  pip install torch transformers accelerate bitsandbytes peft"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="4-bit QLoRA fine-tuning script for mai-solver Qwen coaching model (assistant-only loss)."
    )
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--val-file", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--disable-thinking", action="store_true", help="Pass enable_thinking=False for Qwen3 models.")

    # LoRA config (defaults match TODO_MVP.md)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)

    # Training config (defaults match TODO_MVP.md)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4, help="Effective batch size = batch_size * grad_accum.")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-steps", type=int, default=50)
    args = parser.parse_args()

    _check_imports()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Loading {args.model} in 4-bit NF4 (compute_dtype={compute_dtype})...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = _load_jsonl(args.train_file)
    val_rows = _load_jsonl(args.val_file)
    train_data = _tokenize_with_assistant_mask(train_rows, tokenizer, args.max_seq_length, args.disable_thinking)
    val_data = _tokenize_with_assistant_mask(val_rows, tokenizer, args.max_seq_length, args.disable_thinking)
    print(f"Prepared {len(train_data)} train examples, {len(val_data)} val examples.")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    import inspect
    import math

    steps_per_epoch = math.ceil(len(train_data) / (args.batch_size * args.grad_accum))
    total_steps = max(1, math.ceil(steps_per_epoch * args.epochs))
    warmup_steps = max(1, int(round(total_steps * args.warmup_ratio)))

    # Handle transformers v4/v5 TrainingArguments parameter differences cleanly
    sig_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in sig_params else "evaluation_strategy"
    train_args_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir / "checkpoints"),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "optim": "paged_adamw_8bit",
        "weight_decay": 0.01,
        "logging_steps": 10,
        eval_key: "steps",
        "eval_steps": args.save_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "gradient_checkpointing": True,
        "report_to": "none",
        "seed": args.seed,
    }
    training_args = TrainingArguments(**train_args_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=PadCollator(pad_token_id=tokenizer.pad_token_id),
    )

    trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"\nSaved best LoRA adapter & tokenizer -> {args.output_dir}")


if __name__ == "__main__":
    main()
