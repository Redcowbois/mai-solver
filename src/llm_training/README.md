# `mai-solver` LLM Coaching Pipeline (Dataset → Fine-Tuned Qwen)

End-to-end pipeline for turning raw `.simai` charts into a fine-tuned **Qwen2.5-7B-Instruct QLoRA** coaching model grounded strictly in C++ biomechanical solver telemetry.

---

## Pipeline Overview

```text
Raw .simai charts (data/raw/)
  │
  ▼  1. src/extractor/batch_solve_dedup.py
Solved deduplicated corpus (data/processed/solved_all_dedup.jsonl)
  │
  ├──▶ 2. src/llm_training/select_seed_charts.py
  │       └─▶ 50 stratified seed charts (seed_charts.jsonl)
  │
  ├──▶ 3. src/llm_training/build_seed_template.py
  │       └─▶ Empty schema templates (seed_template.jsonl)
  │
  ├──▶ 4. src/llm_training/populate_seed_samples.py (+ manual tone rewrites)
  │       └─▶ 50 gold few-shot exemplars (seed_dataset/seed_template.jsonl)
  │
  ▼  5. src/llm_training/distill_teacher.py (Option A: distill → song-level split)
Distilled & validated dataset (train.jsonl / val.jsonl / test.jsonl)
  │
  ├──▶ 6. src/llm_training/run_qwen_eval.py (base Qwen baseline)
  │
  ├──▶ 7. src/llm_training/train_qlora.py (4-bit NF4 QLoRA, assistant-only loss)
  │       └─▶ Trained adapter (models/qwen-maimai-lora-mvp/)
  │
  └──▶ 8. src/llm_training/run_qwen_eval.py --adapter-path ... (post-LoRA eval)
```

---

## Prerequisites

- **Local solver & dataset prep (Windows / Linux):**
  - Built `mai_solver` C++17 extension (`uv sync` / `uv pip install -e .`).
  - Raw `.simai` / `maidata.txt` charts in `data/raw/` (download a starter corpus with `src/extractor/download_charts.py` or place your own chart packs under `data/raw/`).
  - OpenRouter (or any OpenAI-compatible) API key for teacher distillation.
- **GPU eval & QLoRA training (Google Colab `L4`/`T4` or local CUDA GPU):**
  ```bash
  pip install torch transformers accelerate bitsandbytes peft
  ```

---

## Step-by-Step Reproduction

### Step 1: Solve & Deduplicate Charts
Recursively parse and solve all `.simai` / `maidata.txt` files under `data/raw/` (deduplicating by `(song_id, difficulty, chart_hash)`):

```powershell
# Optional: download a starter corpus first
.venv\Scripts\python.exe src/extractor/download_charts.py

# Batch-solve everything under data/raw/
.venv\Scripts\python.exe src/extractor/batch_solve_dedup.py
```

**Output:** `data/processed/solved_all_dedup.jsonl` (`~5,100` unique charts, `99.3%` feasible).

---

### Step 2: Build the 50-Chart Gold Seed Set
Select `50` unique-song charts stratified across difficulty (`Lv 3.0–15.0`), overspeed spikes, jacks, crossovers, and hold overlaps, then format them into `full_chart` (`60%`) and `single_window` (`40%`) chat templates:

```powershell
.venv\Scripts\python.exe src/llm_training/select_seed_charts.py `
  -i data/processed/solved_all_dedup.jsonl `
  -o src/llm_training/seed_dataset/seed_charts.jsonl

.venv\Scripts\python.exe src/llm_training/build_seed_template.py `
  -i src/llm_training/seed_dataset/seed_charts.jsonl `
  -o src/llm_training/seed_dataset/seed_template.jsonl

.venv\Scripts\python.exe src/llm_training/populate_seed_samples.py `
  -f src/llm_training/seed_dataset/seed_template.jsonl
```

> **Important:** `populate_seed_samples.py` converts `ms → s`, buckets velocities into the `SpeedTier` enum (`very slow` → `impossibly fast`), and writes deterministic draft answers. The tracked [seed_dataset/seed_template.jsonl](./seed_dataset/seed_template.jsonl) already contains **36 tone-varied manual rewrites** across 6 coaching tones—do **not** overwrite it with `populate_seed_samples.py` unless you intend to rebuild from scratch.

---

### Step 3: Teacher Distillation + Option A Song-Level Split
[distill_teacher.py](./distill_teacher.py) excludes all `50` seed `song_id`s from the candidate pool, stratifies across 5 difficulty buckets, rotates `2` gold few-shot exemplars and `6` coaching tones per call, pulls questions from [user_questions.md](./user_questions.md), and validates every response via [eval_responses.py](./eval_responses.py) (with 1 automatic repair retry before logging failures to `rejected.jsonl`).

Dry-run first (no API spend):
```powershell
.venv\Scripts\python.exe src/llm_training/distill_teacher.py --dry-run --num-samples 600
```

Run multi-teacher distillation via OpenRouter (resumes automatically from `distilled_raw.jsonl`; safe to `Ctrl+C`):
```powershell
$env:OPENROUTER_API_KEY = "sk-or-v1-your-key"

# Batch 1: Claude
.venv\Scripts\python.exe src/llm_training/distill_teacher.py `
  --base-url "https://openrouter.ai/api/v1" `
  --api-key-env OPENROUTER_API_KEY `
  --model "anthropic/claude-haiku-4.5" `
  --num-samples 200

# Batch 2: OpenAI
.venv\Scripts\python.exe src/llm_training/distill_teacher.py `
  --base-url "https://openrouter.ai/api/v1" `
  --api-key-env OPENROUTER_API_KEY `
  --model "openai/gpt-4.1-mini" `
  --num-samples 400

# Batch 3: Gemini (use --max-tokens 2500 because thinking tokens count toward max_tokens) + Option A split
.venv\Scripts\python.exe src/llm_training/distill_teacher.py `
  --base-url "https://openrouter.ai/api/v1" `
  --api-key-env OPENROUTER_API_KEY `
  --model "google/gemini-3-flash-preview" `
  --max-tokens 2500 `
  --num-samples 600 `
  --split-after
```

**Option A Split Guarantee:** `--split-after` (or `--split-only`) groups all distilled rows strictly by `song_id` into `train.jsonl` (`80%`), `val.jsonl` (`10%`), and `test.jsonl` (`10%`), merges the `50` seed rows into `train.jsonl` only, and asserts zero `song_id` overlap across splits.

---

### Step 4: Base Qwen Baseline Evaluation (GPU / Colab)
Measure the untrained base model on `test.jsonl` before fine-tuning:

```bash
python src/llm_training/run_qwen_eval.py \
  -i src/llm_training/distilled_dataset/test.jsonl \
  -o data/llm/base_qwen_preds.jsonl \
  --model "Qwen/Qwen2.5-7B-Instruct" \
  --load-in-4bit \
  --batch-size 4 \
  --label "Base Qwen Eval"
```

---

### Step 5: 4-Bit QLoRA Fine-Tuning (GPU / Colab)
Train with 4-bit NF4 QLoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, all 7 linear projections, assistant-only `-100` loss masking, cosine schedule, `lr=2e-4`, `2` epochs), saving the best checkpoint by `eval_loss`:

```bash
python src/llm_training/train_qlora.py \
  --train-file src/llm_training/distilled_dataset/train.jsonl \
  --val-file src/llm_training/distilled_dataset/val.jsonl \
  --output-dir models/qwen-maimai-lora-mvp \
  --model "Qwen/Qwen2.5-7B-Instruct" \
  --epochs 2 \
  --lr 2e-4 \
  --batch-size 2 \
  --grad-accum 4
```

*(For Qwen3 models, add `--disable-thinking` to both `train_qlora.py` and `run_qwen_eval.py`.)*

---

### Step 6: Fine-Tuned LoRA Evaluation
Run the exact same eval script with `--adapter-path`:

```bash
python src/llm_training/run_qwen_eval.py \
  -i src/llm_training/distilled_dataset/test.jsonl \
  -o data/llm/lora_qwen_preds.jsonl \
  --model "Qwen/Qwen2.5-7B-Instruct" \
  --adapter-path models/qwen-maimai-lora-mvp \
  --load-in-4bit \
  --batch-size 4 \
  --label "Qwen LoRA Eval"
```

To re-score any saved predictions file locally without a GPU:
```powershell
.venv\Scripts\python.exe src/llm_training/eval_responses.py -i src/llm_training/lora_qwen_preds.jsonl --label "Qwen LoRA Eval"
```

---

## MVP Eval Results (`43` Held-Out Test Rows)

| Metric | Base `Qwen2.5-7B-Instruct` | Fine-Tuned `qwen-maimai-lora-mvp` |
| :--- | :---: | :---: |
| **Format / Schema Compliance** | `0.00%` | **`100.00%`** |
| **Timestamp / Button / Metric Grounding** | `100.00%` | **`97.67%`** |
| **Hallucination Count** | `0` | **`0`** |
| **Overall Strict Pass Rate** | `0.00%` | **`97.67%`** (`42/43`) |

---

## File Reference

| File | Purpose |
| :--- | :--- |
| `select_seed_charts.py` | Stratified 50-chart selector from `solved_all_dedup.jsonl`. |
| `build_seed_template.py` | Strips internal solver metadata into `full_chart` / `single_window` templates. |
| `populate_seed_samples.py` | Converts `ms → s`, defines `SpeedTier` + `SYSTEM_PROMPT`, populates draft seed answers. |
| `user_questions.md` | 52 varied user prompt templates (`28` full-chart, `24` single-window). |
| `distill_teacher.py` | Multi-teacher distillation with rotating few-shots, 6 tones, grounding gate, resume, and Option A split. |
| `eval_responses.py` | Standalone evaluator for format compliance, numerical grounding, and hallucinations. |
| `run_qwen_eval.py` | Batched Hugging Face inference + evaluation for base Qwen or LoRA adapters. |
| `train_qlora.py` | 4-bit NF4 QLoRA training script with explicit assistant-only loss masking. |
| `schema.md` | Active v2 dataset schema reference (`start_time_s`, `SpeedTier`, `SYSTEM_PROMPT`, and validation rules). |
