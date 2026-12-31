# Repository Map: `mai-solver`

**Last Updated:** 2026-12-30
**Last Commit:** `c6557f0`

## High-Level Architecture

`mai-solver` is a hybrid Python and C++17 hand-placement solver for the arcade rhythm game *maimai*. The Python parser (`src/parser/`) ingests `.simai` chart files, maps perimeter buttons (`1–8`) to normalized unit-circle coordinates, and builds chronological `TimedNoteGroup` objects backed by C++ types. The C++17 solver engine (`src/hand_solver/`) runs a beam-pruned Viterbi search with normalized biomechanical cost terms, soft `v_max` overspeed penalties, and local bottleneck diagnostics, exposed to Python via `pybind11` (`mai_solver`). `src/main.py` provides a single-chart JSON CLI, `src/extractor/` downloads and batch-solves deduplicated corpora into JSONL/Parquet, `src/optimizer/` calibrates cost weights with `differential_evolution` and Group K-Fold CV, `src/llm_training/` builds seed datasets and runs Option A teacher-model distillation for Qwen LoRA coaching fine-tuning, and `tests/` covers all subsystems with `pytest`.

## Directory Tree

```text
mai-solver/
├── .clang-format
├── .clangd
├── .gitignore
├── CMakeLists.txt
├── pyproject.toml
├── pytest.ini
├── README.md
├── REPO_MAP.md
├── uv.lock
├── src/
│   ├── main.py
│   ├── extractor/
│   │   ├── __init__.py
│   │   ├── batch_solve.py
│   │   ├── batch_solve_dedup.py
│   │   ├── download_charts.py
│   │   └── run_pipeline.py
│   ├── hand_solver/
│   │   ├── bindings.cpp
│   │   ├── chart_objects.hpp
│   │   ├── solver.cpp
│   │   └── solver.hpp
│   ├── llm_training/
│   │   ├── build_seed_template.py
│   │   ├── distill_teacher.py
│   │   ├── populate_seed_samples.py
│   │   ├── schema.md
│   │   ├── select_seed_charts.py
│   │   ├── user_questions.md
│   │   └── seed_dataset/
│   │       ├── assistant_samples.txt
│   │       ├── seed_charts.jsonl
│   │       └── seed_template.jsonl
│   ├── optimizer/
│   │   ├── __init__.py
│   │   ├── cost_weights_optimize.py
│   │   ├── evaluate_patterns.py
│   │   └── temp_TODO.txt
│   └── parser/
│       ├── geometry_transformation.py
│       ├── simai_parser.py
│       ├── simar_format_explainer.txt
│       └── tokens.py
└── tests/
    ├── __init__.py
    ├── hand_solver/
        ├── __init__.py
        ├── test_penalties.py
        ├── test_solver.py
        └── test_trellis_expansion.py
    └── parser/
        ├── __init__.py
        ├── test_parser.py
        └── test_tokenizer.py
```

## File Index

### Root (Build, Config & Docs)

| Path | Role / Summary | Key Exports / Entry Points |
| :--- | :--- | :--- |
| `.clang-format` | Clang-Format style rules (Google-based, 120 cols, 2-space indent). | — |
| `.clangd` | Clangd language server configuration pointing to `build/compile_commands.json`. | — |
| `.gitignore` | Git ignore patterns for Python caches, virtualenvs, build artifacts, IDEs, temp files, `out/`, and `data/`. | — |
| `CMakeLists.txt` | CMake build script compiling C++17 `pybind11` extension `mai_solver` with `/W4` or `-Wall -Wextra`. | Target: `mai_solver` |
| `README.md` | One-line repository description. | — |
| `REPO_MAP.md` | Structured repository file index and architecture summary. | — |
| `pyproject.toml` | Project metadata (`requires-python = ">=3.12"`), runtime deps (`pybind11`, `scipy`), dev deps (`commitizen`, `pytest`), and build backend config. | Build backend: `scikit_build_core.build` |
| `pytest.ini` | Pytest configuration setting `pythonpath = src/parser src` and `testpaths`. | Test roots: `tests`, `tests/hand_solver`, `tests/parser` |
| `uv.lock` | Locked dependency graph for `uv`. | — |

### `src/` (Top-Level)

| Path | Role / Summary | Key Exports / Entry Points |
| :--- | :--- | :--- |
| `src/main.py` | CLI and Python helper that parses a `.simai` file, runs the solver, and outputs structured JSON (5-decimal velocities, 2-decimal metrics). | `solve_simai_file`, `serialize_config`, `serialize_bottleneck`, `serialize_kinematics`, `serialize_placement`, `build_arg_parser`, `main` |

### `src/extractor/` (Corpus Download & Batch Solving)

| Path | Role / Summary | Key Exports / Entry Points |
| :--- | :--- | :--- |
| `src/extractor/__init__.py` | Package marker for `src/extractor`. | — |
| `src/extractor/batch_solve.py` | Recursively solves a directory of `.simai`/`.txt` charts into JSONL and optional Parquet with a level summary table. | `discover_simai_files`, `batch_solve`, `main` |
| `src/extractor/batch_solve_dedup.py` | Recursively solves all charts under `data/raw` while deduplicating by `(song_id, difficulty, chart_hash)` into JSONL/Parquet. | `discover_simai_files`, `batch_solve_dedup`, `build_arg_parser`, `main` |
| `src/extractor/download_charts.py` | Concurrently downloads raw `maidata.txt`/`.simai` chart files from a GitHub repo via the Git Trees API. | `list_simai_paths`, `download_charts`, `main` |
| `src/extractor/run_pipeline.py` | One-command pipeline wrapper running `download_charts` followed by `batch_solve`. | `main` |

### `src/hand_solver/` (C++17 Kinematics Solver & Bindings)

| Path | Role / Summary | Key Exports / Entry Points |
| :--- | :--- | :--- |
| `src/hand_solver/bindings.cpp` | `pybind11` module definition exposing `chart_objects` and `hand_solver` submodules. | `PYBIND11_MODULE(mai_solver, m)` |
| `src/hand_solver/chart_objects.hpp` | C++ data structures representing chart notes and timestamped note groups. | `NoteType`, `NoteEvent`, `TimedNoteGroup` |
| `src/hand_solver/solver.cpp` | Normalized biomechanical costs (including soft `v_max` and `side_penalty`), trellis expansion, Viterbi beam search (`std::nth_element`), kinematics, and bottleneck extraction. | `transition_cost`, `crossover_penalty`, `jack_penalty`, `side_penalty`, `compute_total_cost`, `expand_trellis`, `extract_bottlenecks`, `compute_kinematics`, `solver` |
| `src/hand_solver/solver.hpp` | Declarations for solver config, left-first `HandPlacement`, bottleneck diagnostics, telemetry, trellis nodes, and solver API. | `SolverConfig`, `HandAction`, `HandPlacement`, `BottleneckType`, `BottleneckWindow`, `KinematicData`, `SolverOutput`, `TrellisNode` |

### `src/llm_training/` (Phase 4 Coaching Dataset & Teacher Distillation)

| Path | Role / Summary | Key Exports / Entry Points |
| :--- | :--- | :--- |
| `src/llm_training/build_seed_template.py` | Strips internal fields from `seed_charts.jsonl` and builds schema-compliant `full_chart`/`single_window` prompt templates. | `build_full_chart_telemetry`, `build_single_window_telemetry`, `build_seed_templates`, `main` |
| `src/llm_training/distill_teacher.py` | Option A teacher-model distillation pipeline (stratified sampling, rotating few-shot + 6 tones, strict grounding gate, resume, song-level split). | `sample_distillation_tasks`, `validate_strict_grounding`, `build_teacher_messages`, `call_openai_compatible_chat`, `split_dataset_option_a`, `main` |
| `src/llm_training/populate_seed_samples.py` | Converts telemetry `ms -> s`, buckets velocities into `SpeedTier` enum, populates seed Q&A rows, and validates format/grounding. | `SpeedTier`, `classify_peak_speed`, `classify_mean_speed`, `ms_to_s`, `generate_full_chart_answer`, `generate_single_window_answer`, `validate_row`, `populate_templates`, `main` |
| `src/llm_training/schema.md` | Instruction-tuning chat schema, fixed `system` prompt, task types, and grounding rules for Qwen LoRA. | — |
| `src/llm_training/select_seed_charts.py` | Selects 50 diverse unique-song charts across difficulty levels and bottleneck types from `solved_all_dedup.jsonl`. | `parse_numeric_level`, `bottleneck_types`, `select_seed_charts`, `main` |
| `src/llm_training/user_questions.md` | Varied user prompt templates grouped under `Full Chart Questions` and `Single Window Questions`. | — |
| `src/llm_training/seed_dataset/assistant_samples.txt` | Plain-text export of all 50 seed assistant coaching responses for quick review. | — |
| `src/llm_training/seed_dataset/seed_charts.jsonl` | 50 stratified solved seed charts spanning Lv 3.0–15.0. | — |
| `src/llm_training/seed_dataset/seed_template.jsonl` | 50 populated gold seed chat examples (36 tone-varied hand rewrites + 14 grounded drafts) used as few-shot exemplars and train rows. | — |

### `src/optimizer/` (Cost Weight Calibration)

| Path | Role / Summary | Key Exports / Entry Points |
| :--- | :--- | :--- |
| `src/optimizer/__init__.py` | Package marker for `src/optimizer`. | — |
| `src/optimizer/cost_weights_optimize.py` | `differential_evolution` weight optimizer with `float32` quantization and Leave-One-Family-Out Group K-Fold CV. | `PARAM_BOUNDS`, `OptimizationResult`, `make_config`, `objective_loss`, `fit_weights`, `group_kfold_cv`, `main` |
| `src/optimizer/evaluate_patterns.py` | Canonical pattern suite (jacks with short lead-ins, trills, spins, streams, jumps, anchored crossovers), mirroring, and accuracy scoring. | `BUTTON_POS`, `EvalCase`, `build_eval_suite`, `evaluate_config`, `__main__` |
| `src/optimizer/temp_TODO.txt` | Scratch list of canonical patterns for weight tuning. | — |

### `src/parser/` (Chart Ingestion & Geometry)

| Path | Role / Summary | Key Exports / Entry Points |
| :--- | :--- | :--- |
| `src/parser/geometry_transformation.py` | Unit-circle polar-to-Cartesian coordinate mapping for buttons (`1–8`) and touch sensor radii. | `NotePosition`, `RADII`, `BUTTON_ANGLES`, `_calculate_theta_pos`, `PRECOMPUTED_PERIMETER_CANDIDATES` |
| `src/parser/simai_parser.py` | Parses `maidata.txt` headers and `.simai` chart strings into chronological `TimedNoteGroup` lists with directive/EOF validation. | `parse_maidata_file`, `parse_chart`, `_NOTE_RE`, `_parse_hold_duration_ms`, `write_processed_chart` |
| `src/parser/simar_format_explainer.txt` | Reference grammar and format guide for `.simai` / `maidata.txt` files. | — |
| `src/parser/tokens.py` | Deprecated shim forwarding `NoteEvent`, `NoteType`, and `TimedNoteGroup` from `mai_solver.chart_objects`. | `NoteEvent`, `NoteType`, `TimedNoteGroup` |

### `tests/` (Pytest Suites)

| Path | Role / Summary | Key Exports / Entry Points |
| :--- | :--- | :--- |
| `tests/__init__.py` | Package marker for `tests`. | — |
| `tests/hand_solver/__init__.py` | Package marker for `tests/hand_solver`. | — |
| `tests/hand_solver/test_penalties.py` | Unit tests for `crossover_penalty`, `jack_penalty`, `side_penalty`, soft `v_max` in `transition_cost`, and `compute_total_cost`. | `TestCrossoverPenalty`, `TestJackPenalty`, `TestTransitionCost`, `TestSidePenalty`, `TestComputeTotalCost` |
| `tests/hand_solver/test_solver.py` | Integration tests for `solver()`, `compute_kinematics()`, `extract_bottlenecks()`, holds, chords, edge cases, and canonical patterns. | `TestSolverBasics`, `TestSolverSingleNotes`, `TestSolverChords`, `TestSolverHolds`, `TestSolverFeasibility`, `TestComputeKinematics`, `TestComplexPatterns`, `TestCanonicalPatterns`, `TestBottleneckDiagnostics` |
| `tests/hand_solver/test_trellis_expansion.py` | Unit tests for single-note, chord, hold, lock, and soft `v_max` behavior in `expand_trellis`. | `TestTrellisExpansionSingleNote`, `TestTrellisExpansionDoubleNote`, `TestTrellisExpansionPruning`, `TestTrellisExpansionEdgeCases` |
| `tests/parser/__init__.py` | Package marker for `tests/parser`. | — |
| `tests/parser/test_parser.py` | Unit tests for `parse_maidata_file`, `parse_chart` (including EOF/malformed directives), `write_processed_chart`, and geometry helpers. | `TestMaidataFileParsing`, `TestChartParsing`, `TestWriteProcessedChart`, `TestGeometryTransformation` |
| `tests/parser/test_tokenizer.py` | Parametrized tests for `_NOTE_RE` note fragment matching and hold duration math. | `TestNoteRegex`, `TestHoldDurationCalculation` |

## Ignored Patterns

Excluded via `.gitignore` and noise filtering:
- **Directories:** `.git/`, `.venv/`, `venv/`, `env/`, `build/`, `dist/`, `__pycache__/`, `.pytest_cache/`, `.cache/`, `.vscode/`, `.idea/`, `.gemini/`, `*.egg-info/`, `out/`, `data/`
- **Files / Extensions:** `*.py[cod]`, `*$py.class`, `*.pyd`, `*.so`, `*.o`, `*.exe`, `*.egg`, `.env`, `.DS_Store`, `Thumbs.db`, `compile_commands.json`, `temp.*`
