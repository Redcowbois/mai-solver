# Qwen LoRA Instruction Dataset Schema (`mai-solver`)

---

## 1. JSONL Row Envelope

Each line in a `.jsonl` file is one JSON object:

```json
{
  "song_id": "icecream",
  "difficulty": 6,
  "level": "13",
  "task_type": "full_chart",
  "messages": [
    { "role": "system", "content": "..." },
    { "role": "user", "content": "..." },
    { "role": "assistant", "content": "..." }
  ]
}
```

| Field | Type | Notes |
| :--- | :--- | :--- |
| `song_id` | `string` | Normalized stem of `source_file` (used for **song-level** train/val/test splitting). |
| `difficulty` | `int` | Chart difficulty slot from `.simai` (`2`–`7`). |
| `level` | `string \| null` | Official/reported level label (e.g., `"9"`, `"13"`, `"14+"`). |
| `task_type` | `"full_chart" \| "single_window"` | Controls whether the prompt covers the whole chart (~60%) or one bottleneck window (~40%). |
| `messages` | `list[dict]` | Standard OpenAI/Qwen chat array: `system`, `user`, `assistant`. |

*(Strip `song_id`, `difficulty`, `level`, and `task_type`—or keep only `messages`—when passing rows into `apply_chat_template` during SFT.)*

---

## 2. `system` Message (Fixed)

Use this exact string across seed data, distillation, training, baseline eval, and serving:

```text
You are an expert maimai rhythm-game coach and chart analyst. Analyze the provided biomechanical solver telemetry (tap and hold notes only; slides and touch zones are excluded by the parser) and give concise, actionable coaching. Ground every claim strictly in the provided JSON: only cite timestamps (in seconds), button numbers (1-8), hand labels (LEFT, RIGHT, BOTH), speed tiers (very slow, slow, medium, fast, very fast, impossibly fast), and metric values that appear in the input. Never invent patterns, lyrics, slides, touch notes, or numbers. If peak_speed or a VELOCITY_SPIKE is 'impossibly fast', flag it as an extreme overspeed burst rather than assuming the chart is unplayable.
```

---

## 3. `user` Message Schema

A short natural-language question followed by a compact telemetry JSON block (timestamps in seconds, velocities bucketed into the `SpeedTier` enum, no raw `hand_placements` array).

### `SpeedTier` Enum Mapping
- **Peak / `VELOCITY_SPIKE` speed (`v_max = 0.035`):** `> 0.035` → `impossibly fast`, `>= 0.025` → `very fast`, `>= 0.015` → `fast`, `>= 0.008` → `medium`, `>= 0.004` → `slow`, `< 0.004` → `very slow`.
- **Chart-wide `mean_speed`:** `>= 0.0040` → `impossibly fast`, `>= 0.0028` → `very fast`, `>= 0.0018` → `fast`, `>= 0.0010` → `medium`, `>= 0.0004` → `slow`, `< 0.0004` → `very slow`.

### Variant A: `full_chart` (~60% of dataset)

```text
<varied user question, e.g. "Break down the difficulty and hardest sections of this chart.">

```json
{
  "title": "愛♡スクリ～ム！",
  "level": "13",
  "wholebpm": "132",
  "note_group_count": 294,
  "tap_count": 357,
  "hold_count": 38,
  "is_feasible": true,
  "kinematic_data": {
    "mean_speed": "fast",
    "peak_speed": "very fast",
    "crossover_duration_pct": 1.83,
    "hand_balance": 0.51,
    "jack_count": 5,
    "hold_overlap_count": 4,
    "peak_rolling_nps": 16.0,
    "bottlenecks": [
      {
        "type": "VELOCITY_SPIKE",
        "start_time_s": 151.82,
        "end_time_s": 151.85,
        "severity": "very fast",
        "note_count": 1,
        "hand": "LEFT",
        "buttons": [6, 7]
      }
    ]
  }
}
```
```

### Variant B: `single_window` (~40% of dataset)

```text
<varied user question, e.g. "How should I execute and practice this bottleneck section?">

```json
{
  "title": "愛♡スクリ～ム！",
  "level": "13",
  "bottleneck": {
    "type": "NPS_BURST",
    "start_time_s": 121.82,
    "end_time_s": 122.73,
    "severity": 16.0,
    "note_count": 16,
    "hand": "BOTH",
    "buttons": [1, 2, 3, 4, 5, 6, 7, 8]
  }
}
```
```

### Metric Formatting Convention
- Timestamps (`start_time_s`, `end_time_s`) and `CROSSOVER_WINDOW` `severity`: seconds rounded to `2` decimal places.
- Speeds (`mean_speed`, `peak_speed`, `VELOCITY_SPIKE` `severity`): `SpeedTier` enum strings.
- Percentages, `hand_balance`, and `peak_rolling_nps` / `NPS_BURST` `severity`: rounded to `2` decimal places.

---

## 4. `assistant` Message Schema

Style rules across all responses:
- No parentheses anywhere in assistant prose.
- Always write `notes per second` instead of `NPS`.
- Use human-readable bottleneck labels (`Speed Spike`, `Fast Burst`, `Arm Crossover`, `Jack Cluster`) and hand phrasing (`your left hand`, `your right hand`, `both hands`).
- If a button list has more than 8 items, show the first 8 in brackets and state the total hits.

### For `full_chart`

```markdown
### Difficulty Overview
1–2 sentences summarizing why the chart plays at this level using the real metrics (mean/peak speed tier, peak notes per second, crossover %, jack count, hold overlaps, hand balance). Flag extreme overspeed if `peak_speed` is `impossibly fast`.

### Key Bottlenecks
- **Speed Spike / Fast Burst / Arm Crossover / Jack Cluster from `start_time_s`s to `end_time_s`s with your left hand / your right hand / both hands across buttons `[...]`:** 1 concise sentence explaining the physical demand and exact `severity`.
- *(Include 0–4 bullets matching the actual `bottlenecks` list; if empty, explicitly state no major bottlenecks were detected.)*

### Practice Focus
1. 1–3 concrete, chart-specific drills targeting the actual weaknesses (skip jack/crossover drills when those counts are `0`).
```

### For `single_window`

```markdown
### Section Analysis
1–2 sentences describing what happens from `start_time_s`s to `end_time_s`s (`type`, hand, `buttons`, `severity`, `note_count`).

### Execution & Practice Tip
- 1–2 concrete tips tailored to that specific mechanic (`VELOCITY_SPIKE` → hand economy / anticipation; `NPS_BURST` → rhythm lock / even alternation; `CROSSOVER_WINDOW` → keeping arms relaxed / smooth hand-off; `JACK_CLUSTER` → light wrist bounce or planned hand alternation).
```

---

## 5. Automated Grounding & Validation Rules (`eval_responses.py`)

Reject any generated row if any check fails:
1. **Valid structure & style:** `messages` has 3 non-empty items, required `###` headings match `task_type`, zero parentheses, no raw `NPS`, and no `ms`/`units/ms` units.
2. **Button grounding:** Every button in `[...]` is in `1–8` and present in the input telemetry's `buttons` list.
3. **Timestamp & metric grounding:** Every cited timestamp (`Xs`) matches an input `start_time_s`, `end_time_s`, or duration (`±0.02s`, or matching whole second), and every cited `notes per second` value matches the input JSON (`±0.05`).
4. **No forbidden hallucinations:** Reject mentions of `slide`, `touch sensor`, `star note`, `touch zone`, or button IDs outside `1–8`.
5. **Overspeed consistency:** If `peak_speed` is `impossibly fast`, verify `assistant` flags it; if not, reject false overspeed claims.
