from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Callable

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR / "parser") not in sys.path:
    sys.path.insert(0, str(_SRC_DIR / "parser"))

from geometry_transformation import PRECOMPUTED_PERIMETER_CANDIDATES
from mai_solver.chart_objects import (
    NoteEvent,
    NoteType,
    TimedNoteGroup,
)
from mai_solver.hand_solver import (
    HandAction,
    SolverConfig,
    solve,
)

# Standard maimai perimeter button positions on the unit circle (R = 1.0),
# derived directly from geometry_transformation to keep a single source of truth.
BUTTON_POS: dict[int, tuple[float, float]] = {
    button: candidates[0] for button, candidates in PRECOMPUTED_PERIMETER_CANDIDATES.items()
}

# Left-right mirror mapping across the vertical axis (1<->8, 2<->7, 3<->6, 4<->5)
MIRROR_BUTTON: dict[int, int] = {
    1: 8,
    8: 1,
    2: 7,
    7: 2,
    3: 6,
    6: 3,
    4: 5,
    5: 4,
}

INIT_TIME_MS = 500.0

# Expected action pair for one timestamp: (left_action, right_action)
ActionPair = tuple[HandAction, HandAction]


@dataclass(frozen=True)
class EvalCase:
    """A single timed chart paired with its expected per-step (left, right) actions."""

    family: str
    name: str
    interval_ms: float
    mirrored: bool
    chart: list[TimedNoteGroup]
    expected_actions: list[ActionPair]


def default_config() -> SolverConfig:
    cfg = SolverConfig()
    cfg.left_hand_pos = BUTTON_POS[7]
    cfg.right_hand_pos = BUTTON_POS[2]
    return cfg


def make_tap(time_ms: float, button: int) -> NoteEvent:
    return NoteEvent(
        time_ms=time_ms,
        note_type=NoteType.TAP,
        button=button,
        circle_coord=[BUTTON_POS[button]],
    )


def make_hold(time_ms: float, button: int, duration_ms: float) -> NoteEvent:
    return NoteEvent(
        time_ms=time_ms,
        note_type=NoteType.HOLD,
        button=button,
        circle_coord=[BUTTON_POS[button]],
        hold_duration_ms=duration_ms,
    )


def build_tap_chart(buttons: list[int], interval_ms: float, init_time: float = INIT_TIME_MS) -> list[TimedNoteGroup]:
    """Convert a sequence of button indices into evenly spaced single-tap TimedNoteGroups."""
    return [
        TimedNoteGroup(init_time + i * interval_ms, [make_tap(init_time + i * interval_ms, btn)])
        for i, btn in enumerate(buttons)
    ]


def mirror_case(case: EvalCase) -> EvalCase:
    """Horizontally mirror a chart and swap expected left/right hand actions."""
    mirrored_chart: list[TimedNoteGroup] = []
    for group in case.chart:
        mirrored_notes = [
            NoteEvent(
                time_ms=note.time_ms,
                note_type=note.note_type,
                button=MIRROR_BUTTON[note.button],
                circle_coord=[BUTTON_POS[MIRROR_BUTTON[note.button]]],
                is_break=note.is_break,
                is_ex=note.is_ex,
                hold_duration_ms=note.hold_duration_ms,
            )
            for note in group.notes
        ]
        mirrored_chart.append(TimedNoteGroup(group.time_ms, mirrored_notes))

    mirrored_actions = [(r_act, l_act) for (l_act, r_act) in case.expected_actions]
    return EvalCase(
        family=case.family,
        name=f"{case.name}_mirrored",
        interval_ms=case.interval_ms,
        mirrored=True,
        chart=mirrored_chart,
        expected_actions=mirrored_actions,
    )


def gen_single_button_jack() -> list[EvalCase]:
    """Single button jack: stay on RH at slow speeds, alternate hands at fast speeds."""
    buttons = [2, 2, 2, 2, 2, 2]
    cases: list[EvalCase] = []

    # Slow speeds (comfortably above 150ms jack_window): single-hand RH
    for interval_ms in (260.0, 220.0, 185.0):
        expected = [(HandAction.IDLE, HandAction.TAP)] * len(buttons)
        cases.append(
            EvalCase(
                family="single_button_jack",
                name=f"jack_slow_{int(interval_ms)}ms",
                interval_ms=interval_ms,
                mirrored=False,
                chart=build_tap_chart(buttons, interval_ms),
                expected_actions=expected,
            )
        )

    # Fast speeds (well inside jack_window): pre-position LH during lead-in and alternate LH -> RH -> ...
    for interval_ms in (110.0, 95.0, 80.0):
        expected = [
            (HandAction.TAP, HandAction.IDLE) if i % 2 == 0 else (HandAction.IDLE, HandAction.TAP)
            for i in range(len(buttons))
        ]
        cases.append(
            EvalCase(
                family="single_button_jack",
                name=f"jack_fast_{int(interval_ms)}ms",
                interval_ms=interval_ms,
                mirrored=False,
                chart=build_tap_chart(buttons, interval_ms),
                expected_actions=expected,
            )
        )

    # Mid-chart / short lead-in (100ms approach) 4-note fast jacks on Button 1 and Button 2
    for btn in (1, 2):
        short_buttons = [btn, btn, btn, btn]
        for interval_ms in (95.0, 80.0):
            expected = [
                (HandAction.TAP, HandAction.IDLE) if i % 2 == 0 else (HandAction.IDLE, HandAction.TAP)
                for i in range(len(short_buttons))
            ]
            cases.append(
                EvalCase(
                    family="single_button_jack",
                    name=f"jack_short_lead_btn{btn}_{int(interval_ms)}ms",
                    interval_ms=interval_ms,
                    mirrored=False,
                    chart=build_tap_chart(short_buttons, interval_ms, init_time=100.0),
                    expected_actions=expected,
                )
            )

    return cases


def gen_same_side_2_button_trill() -> list[EvalCase]:
    """Same-side 2-button trill (2-3-2-3...): RH-only when slow, two-hand split when fast."""
    cases: list[EvalCase] = []

    # Slow 6-note trill: RH alone avoids dragging LH across the screen
    slow_buttons = [2, 3, 2, 3, 2, 3]
    for interval_ms in (300.0, 260.0):
        expected = [(HandAction.IDLE, HandAction.TAP)] * len(slow_buttons)
        cases.append(
            EvalCase(
                family="same_side_2_button_trill",
                name=f"trill_slow_{int(interval_ms)}ms",
                interval_ms=interval_ms,
                mirrored=False,
                chart=build_tap_chart(slow_buttons, interval_ms),
                expected_actions=expected,
            )
        )

    # Fast 8-note trill: bring LH over to share buttons 2 and 3 (alternating)
    fast_buttons = [2, 3, 2, 3, 2, 3, 2, 3]
    for interval_ms in (105.0, 90.0):
        expected = [
            (HandAction.IDLE, HandAction.TAP) if i % 2 == 0 else (HandAction.TAP, HandAction.IDLE)
            for i in range(len(fast_buttons))
        ]
        cases.append(
            EvalCase(
                family="same_side_2_button_trill",
                name=f"trill_fast_{int(interval_ms)}ms",
                interval_ms=interval_ms,
                mirrored=False,
                chart=build_tap_chart(fast_buttons, interval_ms),
                expected_actions=expected,
            )
        )

    return cases


def gen_spins() -> list[EvalCase]:
    """Clockwise (1->8) and counter-clockwise (8->1) spins using natural half-cabinet handoff."""
    cw_buttons = [1, 2, 3, 4, 5, 6, 7, 8]
    cw_expected: list[ActionPair] = [
        (HandAction.IDLE, HandAction.TAP),  # 1 (right half)
        (HandAction.IDLE, HandAction.TAP),  # 2
        (HandAction.IDLE, HandAction.TAP),  # 3
        (HandAction.IDLE, HandAction.TAP),  # 4
        (HandAction.TAP, HandAction.IDLE),  # 5 (left half)
        (HandAction.TAP, HandAction.IDLE),  # 6
        (HandAction.TAP, HandAction.IDLE),  # 7
        (HandAction.TAP, HandAction.IDLE),  # 8
    ]

    ccw_buttons = [8, 7, 6, 5, 4, 3, 2, 1]
    ccw_expected: list[ActionPair] = [
        (HandAction.TAP, HandAction.IDLE),  # 8 (left half)
        (HandAction.TAP, HandAction.IDLE),  # 7
        (HandAction.TAP, HandAction.IDLE),  # 6
        (HandAction.TAP, HandAction.IDLE),  # 5
        (HandAction.IDLE, HandAction.TAP),  # 4 (right half)
        (HandAction.IDLE, HandAction.TAP),  # 3
        (HandAction.IDLE, HandAction.TAP),  # 2
        (HandAction.IDLE, HandAction.TAP),  # 1
    ]

    cases: list[EvalCase] = []
    for interval_ms in (220.0, 175.0, 140.0):
        cases.append(
            EvalCase(
                family="spins",
                name=f"spin_cw_{int(interval_ms)}ms",
                interval_ms=interval_ms,
                mirrored=False,
                chart=build_tap_chart(cw_buttons, interval_ms),
                expected_actions=cw_expected,
            )
        )
        cases.append(
            EvalCase(
                family="spins",
                name=f"spin_ccw_{int(interval_ms)}ms",
                interval_ms=interval_ms,
                mirrored=False,
                chart=build_tap_chart(ccw_buttons, interval_ms),
                expected_actions=ccw_expected,
            )
        )

    return cases


def gen_single_side_stream() -> list[EvalCase]:
    """Single-side stream on the right half (2-3-4-3-2-1) stays entirely on RH."""
    buttons = [2, 3, 4, 3, 2, 1]
    expected = [(HandAction.IDLE, HandAction.TAP)] * len(buttons)

    return [
        EvalCase(
            family="single_side_stream",
            name=f"single_side_{int(interval_ms)}ms",
            interval_ms=interval_ms,
            mirrored=False,
            chart=build_tap_chart(buttons, interval_ms),
            expected_actions=expected,
        )
        for interval_ms in (260.0, 210.0, 170.0)
    ]


def gen_cross_screen_jumps() -> list[EvalCase]:
    """Wide alternating jumps across opposite halves (7-3-8-4-6-2)."""
    buttons = [7, 3, 8, 4, 6, 2]
    expected: list[ActionPair] = [
        (HandAction.TAP, HandAction.IDLE),  # 7 (left)
        (HandAction.IDLE, HandAction.TAP),  # 3 (right)
        (HandAction.TAP, HandAction.IDLE),  # 8 (left)
        (HandAction.IDLE, HandAction.TAP),  # 4 (right)
        (HandAction.TAP, HandAction.IDLE),  # 6 (left)
        (HandAction.IDLE, HandAction.TAP),  # 2 (right)
    ]

    return [
        EvalCase(
            family="cross_screen_jumps",
            name=f"jumps_{int(interval_ms)}ms",
            interval_ms=interval_ms,
            mirrored=False,
            chart=build_tap_chart(buttons, interval_ms),
            expected_actions=expected,
        )
        for interval_ms in (240.0, 180.0, 130.0)
    ]


def gen_anchored_crossover() -> list[EvalCase]:
    """Hold on button 8 followed by left-side taps (7-6-5): lookahead puts RH on 8 to avoid crossover."""
    cases: list[EvalCase] = []
    for interval_ms in (220.0, 175.0, 140.0):
        t0 = INIT_TIME_MS
        hold_dur = interval_ms * 4.0
        chart = [
            TimedNoteGroup(t0, [make_hold(t0, 8, hold_dur)]),
            TimedNoteGroup(t0 + interval_ms, [make_tap(t0 + interval_ms, 7)]),
            TimedNoteGroup(t0 + 2 * interval_ms, [make_tap(t0 + 2 * interval_ms, 6)]),
            TimedNoteGroup(t0 + 3 * interval_ms, [make_tap(t0 + 3 * interval_ms, 5)]),
        ]
        # Optimal non-crossing routing: RH anchors hold on 8 while LH taps 7 -> 6 -> 5
        expected: list[ActionPair] = [
            (HandAction.IDLE, HandAction.HOLD),
            (HandAction.TAP, HandAction.HOLD),
            (HandAction.TAP, HandAction.HOLD),
            (HandAction.TAP, HandAction.HOLD),
        ]
        cases.append(
            EvalCase(
                family="anchored_crossover",
                name=f"anchored_hold_{int(interval_ms)}ms",
                interval_ms=interval_ms,
                mirrored=False,
                chart=chart,
                expected_actions=expected,
            )
        )

    return cases


PATTERN_GENERATORS: list[Callable[[], list[EvalCase]]] = [
    gen_single_button_jack,
    gen_same_side_2_button_trill,
    gen_spins,
    gen_single_side_stream,
    gen_cross_screen_jumps,
    gen_anchored_crossover,
]


def build_eval_suite(include_mirrored: bool = True) -> list[EvalCase]:
    """Generate the full evaluation dataset across all canonical pattern families and speeds."""
    suite: list[EvalCase] = []
    for gen in PATTERN_GENERATORS:
        base_cases = gen()
        suite.extend(base_cases)
        if include_mirrored:
            # Spins already include both CW and CCW, so only mirror non-spin families
            # (or mirror everything for full symmetry—mirroring CW gives CCW and vice versa).
            for case in base_cases:
                if case.family != "spins":
                    suite.append(mirror_case(case))
    return suite


def evaluate_config(
    config: SolverConfig,
    suite: list[EvalCase] | None = None,
) -> tuple[float, dict[str, float]]:
    """Score a SolverConfig on the evaluation suite.

    Returns:
        (overall_accuracy, per_family_accuracy) where each accuracy is in [0.0, 1.0].
    """
    if suite is None:
        suite = build_eval_suite()

    total_correct = 0
    total_notes = 0
    family_counts: dict[str, list[int]] = {}

    for case in suite:
        res = solve(case.chart, config)
        n = len(case.expected_actions)
        fam_stats = family_counts.setdefault(case.family, [0, 0])
        fam_stats[1] += n
        total_notes += n

        if not res.is_feasible or len(res.hand_placements) != n:
            continue

        matched = sum(
            1
            for placement, (exp_l, exp_r) in zip(res.hand_placements, case.expected_actions)
            if placement.left_action == exp_l and placement.right_action == exp_r
        )
        fam_stats[0] += matched
        total_correct += matched

    overall = total_correct / total_notes if total_notes > 0 else 0.0
    per_family = {
        fam: (hits / count if count > 0 else 0.0) for fam, (hits, count) in family_counts.items()
    }
    return overall, per_family


if __name__ == "__main__":
    cfg = default_config()
    suite = build_eval_suite()
    overall, per_family = evaluate_config(cfg, suite)

    print(f"Evaluated {len(suite)} cases across {len(per_family)} pattern families:")
    for fam, acc in per_family.items():
        print(f"  {fam:<26s}: {acc * 100:5.1f}%")
    print(f"Overall hand-assignment accuracy: {overall * 100:.2f}%")
