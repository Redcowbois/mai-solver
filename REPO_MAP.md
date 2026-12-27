# Repository Map: `mai-solver`

**Last Updated:** 2026-12-25

## High-Level Architecture

`mai-solver` is a hybrid Python and C++17 hand-placement solver for the arcade rhythm game *maimai*. The Python parser (`src/parser/`) ingests `.simai` chart files, maps perimeter buttons (`1–8`) to normalized unit-circle coordinates, and builds chronological `TimedNoteGroup` objects backed by C++ types. The C++17 solver engine (`src/hand_solver/`) runs a beam-pruned Viterbi search with normalized biomechanical cost terms and exposes its API to Python via `pybind11` (`mai_solver`). An optimizer module (`src/optimizer/`) houses synthetic pattern evaluation scaffolding for calibrating cost weights, backed by `pytest` suites under `tests/`.

## Directory Tree

```text
mai-solver/
├── .clang-format
├── .clangd
├── .gitignore
├── CMakeLists.txt
├── README.md
├── TODO
├── plan.md
├── pyproject.toml
├── pytest.ini
├── uv.lock
├── data/
│   ├── processed/
│   │   ├── icecream2-2.txt
│   │   ├── icecream3-6.txt
│   │   ├── icecream4-9.txt
│   │   ├── icecream5-11.txt
│   │   └── icecream6-13.txt
│   └── raw/
│       └── icecream.txt
├── src/
│   ├── main.py
│   ├── hand_solver/
│   │   ├── bindings.cpp
│   │   ├── chart_objects.hpp
│   │   ├── solver.cpp
│   │   └── solver.hpp
│   ├── optimizer/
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
    │   ├── __init__.py
    │   ├── test_penalties.py
    │   ├── test_solver.py
    │   └── test_trellis_expansion.py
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
| `.gitignore` | Git ignore patterns for Python caches, virtualenvs, build artifacts, IDEs, and temp files. | — |
| `CMakeLists.txt` | CMake build script compiling the C++17 `pybind11` extension `mai_solver`. | Target: `mai_solver` |
| `README.md` | One-line repository description. | — |
| `TODO` | Development checklist, C++ study note, and future feature backlog. | — |
| `plan.md` | Six-phase end-to-end roadmap (ingestion, C++ solver, calibration, LLM, web UI, expansion). | — |
| `pyproject.toml` | Project metadata, Python `>=3.15` dependencies, `scikit-build-core` and Commitizen config. | Build backend: `scikit_build_core.build` |
| `pytest.ini` | Pytest configuration setting `pythonpath` and `testpaths`. | Test roots: `tests`, `tests/hand_solver`, `tests/parser` |
| `uv.lock` | Locked dependency graph for `uv`. | — |

### `data/` (Sample Charts)

| Path | Role / Summary | Key Exports / Entry Points |
| :--- | :--- | :--- |
| `data/processed/icecream2-2.txt` | Processed `TimedNoteGroup` text dump for *AiScReam* difficulty 2 (level 2). | — |
| `data/processed/icecream3-6.txt` | Processed `TimedNoteGroup` text dump for *AiScReam* difficulty 3 (level 6). | — |
| `data/processed/icecream4-9.txt` | Processed `TimedNoteGroup` text dump for *AiScReam* difficulty 4 (level 9). | — |
| `data/processed/icecream5-11.txt` | Processed `TimedNoteGroup` text dump for *AiScReam* difficulty 5 (level 11). | — |
| `data/processed/icecream6-13.txt` | Processed `TimedNoteGroup` text dump for *AiScReam* difficulty 6 (level 13). | — |
| `data/raw/icecream.txt` | Raw `.simai` (`maidata.txt` format) sample chart file for *AiScReam*. | — |

### `src/` (Top-Level)

| Path | Role / Summary | Key Exports / Entry Points |
| :--- | :--- | :--- |
| `src/main.py` | Empty placeholder entry-point script. | — |

### `src/hand_solver/` (C++17 Kinematics Solver & Bindings)

| Path | Role / Summary | Key Exports / Entry Points |
| :--- | :--- | :--- |
| `src/hand_solver/bindings.cpp` | `pybind11` module definition exposing `chart_objects` and `hand_solver` submodules. | `PYBIND11_MODULE(mai_solver, m)` |
| `src/hand_solver/chart_objects.hpp` | C++ data structures representing chart notes and timestamped note groups. | `NoteType`, `NoteEvent`, `TimedNoteGroup` |
| `src/hand_solver/solver.cpp` | Normalized biomechanical cost functions, trellis expansion, beam-pruned Viterbi search, and kinematics telemetry. | `transition_cost`, `crossover_penalty`, `jack_penalty`, `compute_total_cost`, `expand_trellis`, `compute_kinematics`, `solver` |
| `src/hand_solver/solver.hpp` | Declarations for solver configuration, output telemetry, trellis nodes, and solver functions. | `SolverConfig`, `HandAction`, `HandPlacement`, `KinematicData`, `SolverOutput`, `TrellisNode` |

### `src/optimizer/` (Cost Weight Calibration)

| Path | Role / Summary | Key Exports / Entry Points |
| :--- | :--- | :--- |
| `src/optimizer/cost_weights_optimize.py` | Empty placeholder script for automated cost-weight optimization. | — |
| `src/optimizer/evaluate_patterns.py` | In-progress harness defining canonical patterns and BPM-sweep evaluation against expected hand placements. | `PATTERNS`, `PATTERN_GENERATOR`, `generate_timings`, `eval_patterns`, `__main__` |
| `src/optimizer/temp_TODO.txt` | Scratch list of canonical patterns to add for weight tuning (jacks, trills, spins, jumps, crossovers). | — |

### `src/parser/` (Chart Ingestion & Geometry)

| Path | Role / Summary | Key Exports / Entry Points |
| :--- | :--- | :--- |
| `src/parser/geometry_transformation.py` | Unit-circle polar-to-Cartesian coordinate mapping for buttons (`1–8`) and touch sensor radii. | `NotePosition`, `RADII`, `BUTTON_ANGLES`, `_calculate_theta_pos`, `PRECOMPUTED_PERIMETER_CANDIDATES` |
| `src/parser/simai_parser.py` | Parses `maidata.txt` headers and `.simai` chart strings into chronological `TimedNoteGroup` lists. | `parse_maidata_file`, `parse_chart`, `_NOTE_RE`, `_parse_hold_duration_ms`, `write_processed_chart` |
| `src/parser/simar_format_explainer.txt` | Reference grammar and format guide for `.simai` / `maidata.txt` files. | — |
| `src/parser/tokens.py` | Deprecated shim forwarding `NoteEvent`, `NoteType`, and `TimedNoteGroup` from C++ `chart_objects`. | `NoteEvent`, `NoteType`, `TimedNoteGroup` |

### `tests/` (Pytest Suites)

| Path | Role / Summary | Key Exports / Entry Points |
| :--- | :--- | :--- |
| `tests/__init__.py` | Package marker for `tests`. | — |
| `tests/hand_solver/__init__.py` | Package marker for `tests/hand_solver`. | — |
| `tests/hand_solver/test_penalties.py` | Unit tests for `crossover_penalty`, `jack_penalty`, and `transition_cost`. | `TestCrossoverPenalty`, `TestJackPenalty`, `TestTransitionCost` |
| `tests/hand_solver/test_solver.py` | Integration tests for `solver()`, `compute_kinematics()`, holds, chords, and canonical patterns. | `TestSolverBasics`, `TestSolverSingleNotes`, `TestSolverChords`, `TestSolverHolds`, `TestSolverFeasibility`, `TestComputeKinematics`, `TestComplexPatterns`, `TestCanonicalPatterns` |
| `tests/hand_solver/test_trellis_expansion.py` | Unit tests for single-note and chord candidate generation in `expand_trellis`. | `TestTrellisExpansionSingleNote` (and chord/hold expansion tests) |
| `tests/parser/__init__.py` | Package marker for `tests/parser`. | — |
| `tests/parser/test_parser.py` | Unit tests for `parse_maidata_file`, `parse_chart`, `write_processed_chart`, and geometry helpers. | `TestMaidataFileParsing` |
| `tests/parser/test_tokenizer.py` | Parametrized tests for `_NOTE_RE` note fragment matching and hold duration math. | `TestNoteRegex` |

## Ignored Patterns

Excluded via `.gitignore` and noise filtering:
- **Directories:** `.git/`, `.venv/`, `venv/`, `env/`, `build/`, `dist/`, `__pycache__/`, `.pytest_cache/`, `.cache/`, `.vscode/`, `.idea/`, `.gemini/`, `*.egg-info/`
- **Files / Extensions:** `*.py[cod]`, `*$py.class`, `*.pyd`, `*.so`, `*.o`, `*.exe`, `*.egg`, `.env`, `.DS_Store`, `Thumbs.db`, `compile_commands.json`, `temp.*`
