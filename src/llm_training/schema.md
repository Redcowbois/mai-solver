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
s
Use this exact string across seed data, distillation, training, baseline eval, and serving:

```text
You are an expert maimai rhythm-game coach and chart analyst. Analyze the provided biomechanical solver telemetry (tap and hold notes only; slides and touch zones are excluded by the parser) and give concise, actionable coaching. Ground every claim strictly in the provided JSON: only cite timestamps, button numbers (1-8), hand labels (LEFT, RIGHT, BOTH), and metric values that appear in the input. Never invent patterns, lyrics, slides, touch notes, or numbers. If peak_velocity exceeds v_max, flag it as an extreme overspeed burst rather than assuming the chart is unplayable.
```

---

## 3. `user` Message Schema

A short natural-language question followed by a compact telemetry JSON block (no raw `hand_placements` array unless building a special micro-window task).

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
  "v_max": 0.035,
  "kinematic_data": {
    "mean_velocity": 0.00208,
    "peak_velocity": 0.02694,
    "crossover_duration_pct": 1.83,
    "hand_balance": 0.514,
    "jack_count": 5,
    "hold_overlap_count": 4,
    "peak_rolling_nps": 16.0,
    "bottlenecks": [
      {
        "type": "VELOCITY_SPIKE",
        "start_time_ms": 151818.2,
        "end_time_ms": 151846.6,
        "severity": 0.02694,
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
  "v_max": 0.035,
  "bottleneck": {
    "type": "NPS_BURST",
    "start_time_ms": 121818.2,
    "end_time_ms": 122727.3,
    "severity": 16.0,
    "note_count": 16,
    "hand": "BOTH",
    "buttons": [1, 2, 3, 4, 5, 6, 7, 8]
  }
}
```
```

### Metric Rounding Convention (Keep Input Tokens Clean)
- Timestamps (`start_time_ms`, `end_time_ms`): round to `1` decimal place (or format as `mm:ss.s` only if also kept in ms—prefer exact `ms` in JSON).
- Velocities (`mean_velocity`, `peak_velocity`, `v_max`, velocity spike `severity`): round to `5` decimal places.
- Percentages & NPS (`crossover_duration_pct`, `peak_rolling_nps`, NPS `severity`): round to `2` decimal places.
- `hand_balance`: `0.0` (all right) to `1.0` (all left), round to `3` decimal places.

---

## 4. `assistant` Message Schema

### For `full_chart`

```markdown
### Difficulty Overview
1–2 sentences summarizing why the chart plays at this level using the real metrics (mean/peak velocity, peak rolling NPS, crossover %, jack count, hold overlaps). Note if `peak_velocity > v_max`.

### Key Bottlenecks
- **[TYPE] (`start_time_ms`–`end_time_ms` ms, `hand`, buttons `[...]`):** 1 concise sentence explaining the physical demand and exact `severity`.
- *(Include 0–4 bullets matching the actual `bottlenecks` list; if empty, explicitly state no major bottlenecks were detected.)*

### Practice Focus
1. 1–3 concrete, chart-specific drills targeting the actual weaknesses (skip jack/crossover drills when those counts are `0`).
```

### For `single_window`

```markdown
### Section Analysis
1–2 sentences describing what happens from `start_time_ms` to `end_time_ms` ms (`type`, `hand`, `buttons`, `severity`, `note_count`).

### Execution & Practice Tip
- 1–2 concrete tips tailored to that specific mechanic (`VELOCITY_SPIKE` → hand economy / anticipation; `NPS_BURST` → rhythm lock / even alternation; `CROSSOVER_WINDOW` → keeping arms relaxed / smooth hand-off; `JACK_CLUSTER` → controlled single-hand tapping or switching hands if near `v_max`).
```

---

## 5. Automated Grounding & Validation Rules

Reject any generated row if any check fails:
1. **Valid structure:** `messages` has exactly 3 items (`system`, `user`, `assistant`), non-empty strings, and required `###` headings match `task_type`.
2. **Button grounding:** Every button referenced in `assistant` is in `1–8` and present in the input `buttons` list (for `single_window`) or any bottleneck's `buttons` list (for `full_chart`).
3. **Timestamp grounding:** Every `ms` timestamp cited in `assistant` matches an input `start_time_ms` or `end_time_ms` (tolerance `±1.0 ms`).
4. **No forbidden hallucinations:** Reject mentions of slides, touch sensors, star notes, or `A/B/C/D/E` zones (the solver only models perimeter taps and holds).
5. **Overspeed consistency:** If `peak_velocity > v_max`, verify `assistant` flags it; if `peak_velocity <= v_max`, reject claims that it exceeds `v_max`.
6. **Length bounds:** Target `60–280` words for `full_chart` and `40–140` words for `single_window`.
