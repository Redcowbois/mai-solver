# Qwen LoRA Fine-Tuning TODO (Phase 4: Coaching & Difficulty Diagnostics)

End-to-end checklist for building the instruction dataset, fine-tuning Qwen with LoRA/QLoRA, evaluating against the base model, and serving behind FastAPI + `vLLM`.

---

## Step 1: Lock the Schema & Hand-Craft the Seed Dataset (`30–50` examples)

- [ ] **Define the exact chat message schema** (save to e.g. `data/llm/schema.md`):
  - `system`: Fixed role prompt telling the model to act as a *maimai* coach and **only** cite timestamps, buttons (`1–8`), and metrics present in the input telemetry JSON.
  - `user`: Short natural-language question + compact JSON payload (from `src/main.py` / `data/processed/solved_charts.jsonl`, omitting raw `hand_placements` unless needed for a tiny single-window example).
  - `assistant`: Consistent structured output format, e.g.:
    - **Difficulty Overview:** 1–2 sentences summarizing chart intensity and why it feels that way.
    - **Key Bottlenecks:** Bullet points tying each window (`start_time_ms–end_time_ms`, `buttons`, `hand`, `severity`) to a concrete mechanic.
    - **Practice Focus:** 1–3 actionable drills tailored to the chart's actual weaknesses.
- [ ] **Verify your corpus is ready** in `data/processed/solved_charts.jsonl`:
  - Confirm `src/extractor/batch_solve.py` has been run with the latest C++ binary (including soft `v_max`, `weight_side`, and `bottlenecks`).
  - Aim for at least `100–200` songs spanning Lv `2–15+` (re-run `src/extractor/run_pipeline.py` with higher `-n` if needed).
- [ ] **Hand-author / carefully edit `30–50` gold seed examples** (save to `data/llm/seed.jsonl`):
  - [ ] Include **easy charts** (Lv `2–7`) with zero crossovers, zero jacks, and low velocity.
  - [ ] Include **mid charts** (Lv `8–12`) with moderate NPS bursts and isolated holds/crossovers.
  - [ ] Include **hard charts** (Lv `13–15+`) with `peak_velocity > v_max` overspeed spikes.
  - [ ] Cover every `BottleneckType`: `VELOCITY_SPIKE`, `NPS_BURST`, `CROSSOVER_WINDOW`, `JACK_CLUSTER`.
  - [ ] Mix **full-chart overviews** (~60%) and **single-bottleneck deep dives** (~40%).
  - [ ] Include at least a few **edge cases** (e.g., `hold_overlap_count > 0`, `hand_balance` strongly skewed L or R, empty `bottlenecks`).
- [ ] **Exit criteria:** Every seed row is valid JSONL, manually reviewed for factual grounding, and accurately reflects the solver's output.

---

## Step 2: Expand via Teacher Distillation & Auto-Filtering (`1,000–3,000` examples)

- [ ] **Create a prompt-variation bank** (8–12 natural user phrasings per task type):
  - Full-chart: *"Why is this chart rated level X?"*, *"Break down the hardest parts of this chart."*, *"What should I practice to clear this?"*, etc.
  - Single-window: *"How do I execute the section from A to B ms?"*, *"Why is this bottleneck difficult?"*, *"Give me a drill for this pattern."*, etc.
- [ ] **Write a distillation script** (e.g. `src/llm/generate_dataset.py`):
  - Load records from `data/processed/solved_charts.jsonl`.
  - Sample 2–3 matching gold rows from `data/llm/seed.jsonl` as few-shot examples.
  - Prompt a strong teacher LLM with strict grounding rules: do **not** invent timestamps, buttons, BPMs, slide patterns, or metrics not supplied in the input JSON.
  - Generate:
    - 1 full-chart example per chart.
    - 1–2 single-window examples sampled from the chart's top bottlenecks.
  - Save raw generations to `data/llm/raw_distilled.jsonl` with a `song_id` field (derived from `source_file`) so splitting by song is trivial.
- [ ] **Build an automated grounding validator** (e.g. `src/llm/validate_dataset.py`):
  - [ ] Reject malformed JSONL or empty/truncated responses.
  - [ ] Verify required output sections/headings are present and length is within target bounds.
  - [ ] Extract all button numbers (`1–8`), timestamps, and decimal metrics referenced in the `assistant` text and verify they appear in the `user` JSON (within a small rounding tolerance).
  - [ ] Deduplicate near-identical prompt/chart pairs.
  - [ ] Save clean rows to `data/llm/clean_distilled.jsonl` and log rejection reasons (so you can tighten the teacher prompt if >15% fail).
- [ ] **Optional augmentation for low-representation tiers:**
  - If Lv `14+` or `JACK_CLUSTER` rows are scarce, oversample them slightly or re-solve those charts with mildly perturbed `SolverConfig` weights (`±10%`).
- [ ] **Exit criteria:** `1,000–3,000` validated rows in `data/llm/clean_distilled.jsonl`, with balanced representation across levels and all 4 bottleneck types.

---

## Step 3: Split by *Song* (Prevent Data Leakage)

- [ ] **Group all rows by `song_id`** (every difficulty and bottleneck window from the same song stays in the exact same split):
  - **Train (`~80–85%`):** `data/llm/train.jsonl`
  - **Validation (`~10%`):** `data/llm/val.jsonl` (used for early stopping & checkpoint selection)
  - **Frozen Test (`50–100` rows):** `data/llm/test_gold.jsonl` (never trained on; hand-review at least 30 of these)
- [ ] **Verify zero overlap:** Assert `train_songs & val_songs == set()`, `train_songs & test_songs == set()`, and `val_songs & test_songs == set()`.
- [ ] **Exit criteria:** Three reproducible split files created with a fixed random seed and verified zero song leakage.

---

## Step 4: Choose Base Model & Record the Baseline

- [ ] **Select base Qwen Instruct model** matching your VRAM and latency budget:
  - `3B–4B` Instruct: fast local training & cheap inference.
  - `7B–8B` Instruct: stronger nuanced coaching and better schema adherence.
- [ ] **Run the untrained base model** on `data/llm/test_gold.jsonl` using the exact same `system` prompt and decoding settings (e.g., `temperature=0.2`).
- [ ] **Score & save baseline results** (`data/llm/eval_base.jsonl`):
  - Format / schema compliance rate (%)
  - Timestamp / button / metric grounding accuracy (%)
  - Hallucination count (e.g., mentioning slides/touch notes or nonexistent buttons)
  - Manual qualitative score (read 20 outputs and note biggest weaknesses)
- [ ] **Exit criteria:** Concrete baseline numbers recorded so you can prove LoRA actually improves on prompting alone.

---

## Step 5: Run LoRA / QLoRA Supervised Fine-Tuning

- [ ] **Pick a training framework** (`Unsloth`, `TRL` `SFTTrainer`, or `LLaMA-Factory`).
- [ ] **Configure training properly:**
  - [ ] Use **chat template formatting** matching the exact base Qwen tokenizer (`apply_chat_template`).
  - [ ] Enable **assistant/completion-only loss masking** (compute loss *only* on `assistant` tokens, not `system`/`user` JSON).
  - [ ] Confirm `max_seq_length` fits the longest `train.jsonl` row without silent truncation (check token-length percentiles first).
- [ ] **Starting hyperparameters:**
  - Precision: `bf16` LoRA (or `4-bit` QLoRA if VRAM-constrained)
  - `lora_r = 8` or `16` (start at `16`), `lora_alpha = 2 * lora_r`, `lora_dropout = 0.05`–`0.1`
  - Target modules: all linear layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)
  - Learning rate: `1e-4` to `2e-4`, cosine schedule, `~5%` warmup
  - Epochs: `2–3` (stop early if val loss climbs)
  - Weight decay: `0.01`, gradient clipping: `1.0`
- [ ] **Save frequent checkpoints** (every `0.25–0.5` epoch) and log both train loss and val loss.
- [ ] **Watch for overfitting:** If train loss drops sharply while val loss flattens or rises, stop early, lower `r`/`epochs`, or add dropout/data diversity.
- [ ] **Exit criteria:** Best checkpoint selected by lowest validation loss, saved cleanly in `models/qwen-maimai-lora/`.

---

## Step 6: Evaluate, Compare & Do One Targeted Iteration

- [ ] **Run the best LoRA checkpoint** on `data/llm/test_gold.jsonl` with the same decoding settings used in Step 4.
- [ ] **Compare side-by-side against Step 4 baseline:**
  - Schema / format compliance rate
  - Grounding accuracy (buttons, timestamps, metrics)
  - Hallucination rate
  - Blind manual review of ~20–30 pairs (base vs. LoRA)
- [ ] **Catalog top failure modes:**
  - e.g., ignoring `peak_velocity > v_max`, confusing `LEFT`/`RIGHT`, giving overly generic drills on easy charts, repeating exact phrases.
- [ ] **One targeted data fix (if needed):**
  - Add `50–200` targeted examples addressing only the failure modes found above, re-validate, and retrain once.
- [ ] **Exit criteria:** Fine-tuned adapter beats base Qwen cleanly on both automated grounding metrics and qualitative coaching review.

---

## Step 7: Merge, Serve & Wire Into FastAPI (Phase 4 Completion)

- [ ] **Merge or attach adapter for serving:**
  - Either merge LoRA into the base model weights (`merge_and_unload`) or serve dynamically via `vLLM` `--enable-lora`.
  - Optionally quantize (AWQ/FP8) to fit deployment VRAM and hit latency targets.
- [ ] **Define the FastAPI response schema:**
  - Input: uploaded `.simai` text + difficulty + optional `SolverConfig` overrides.
  - Output: `{ metadata, config, kinematic_data (incl. bottlenecks), hand_placements, coaching_text }`.
- [ ] **Build FastAPI service** calling `solve_simai_file()` from `src/main.py` in-memory and forwarding the compact JSON telemetry + bottlenecks to `vLLM`.
- [ ] **Smoke-test end-to-end** on 5 unseen `.simai` charts spanning easy → expert → extreme levels, verifying latency and factual accuracy before moving to Phase 5 (Web UI).
