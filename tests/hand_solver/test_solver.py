import pytest
from mai_solver.chart_objects import (
    NoteEvent,
    NoteType,
    TimedNoteGroup,
)
from mai_solver.hand_solver import (
    BottleneckType,
    BottleneckWindow,
    HandAction,
    HandPlacement,
    KinematicData,
    SolverConfig,
    SolverOutput,
    compute_kinematics,
    extract_bottlenecks,
    solve,
)

# Standard maimai button positions on the unit circle (R = 1.0)
# Button 2 (right): (0.9239, 0.3827), Button 7 (left): (-0.9239, 0.3827)
POS_BTN1 = (0.3827, 0.9239)
POS_BTN2 = (0.9239, 0.3827)
POS_BTN3 = (0.9239, -0.3827)
POS_BTN4 = (0.3827, -0.9239)
POS_BTN5 = (-0.3827, -0.9239)
POS_BTN6 = (-0.9239, -0.3827)
POS_BTN7 = (-0.9239, 0.3827)
POS_BTN8 = (-0.3827, 0.9239)


@pytest.fixture
def default_config():
    cfg = SolverConfig()
    cfg.left_hand_pos = POS_BTN7
    cfg.right_hand_pos = POS_BTN2
    return cfg


def make_tap(time_ms: float, button: int, pos: tuple[float, float]) -> NoteEvent:
    return NoteEvent(
        time_ms=time_ms,
        note_type=NoteType.TAP,
        button=button,
        circle_coord=[pos],
    )


def make_hold(time_ms: float, button: int, pos: tuple[float, float], duration_ms: float) -> NoteEvent:
    return NoteEvent(
        time_ms=time_ms,
        note_type=NoteType.HOLD,
        button=button,
        circle_coord=[pos],
        hold_duration_ms=duration_ms,
    )


# ==============================================================================
# 1. Basic Solver Invocations and Edge Cases
# ==============================================================================

class TestSolverBasics:
    def test_empty_chart_returns_empty_output(self, default_config):
        """Solving an empty chart should return non-crashing empty SolverOutput."""
        res = solve([], default_config)
        assert isinstance(res, SolverOutput)
        assert len(res.hand_placements) == 0

    def test_solve_argument_order_overloads(self, default_config):
        """Verify that solve(chart, config), solve(config, chart), and solve(chart) work."""
        group = TimedNoteGroup(100.0, [make_tap(100.0, 7, POS_BTN7)])
        chart = [group]

        res1 = solve(chart, default_config)
        res2 = solve(default_config, chart)
        res3 = solve(chart)  # default config

        assert isinstance(res1, SolverOutput)
        assert isinstance(res2, SolverOutput)
        assert isinstance(res3, SolverOutput)


# ==============================================================================
# 2. Single Note Routing and Natural Hand Placement
# ==============================================================================

class TestSolverSingleNotes:
    def test_single_tap_left_hand_preferred(self, default_config):
        """A single tap right next to the initial left hand position should be taken by LH."""
        group = TimedNoteGroup(300.0, [make_tap(300.0, 7, POS_BTN7)])
        res = solve([group], default_config)

        assert res.is_feasible is True
        assert len(res.hand_placements) == 1
        placement = res.hand_placements[0]
        assert placement.time == pytest.approx(300.0)
        assert placement.left_action == HandAction.TAP
        assert placement.right_action == HandAction.IDLE

    def test_single_tap_right_hand_preferred(self, default_config):
        """A single tap right next to the initial right hand position should be taken by RH."""
        group = TimedNoteGroup(300.0, [make_tap(300.0, 2, POS_BTN2)])
        res = solve([group], default_config)

        assert res.is_feasible is True
        assert len(res.hand_placements) == 1
        placement = res.hand_placements[0]
        assert placement.time == pytest.approx(300.0)
        assert placement.right_action == HandAction.TAP
        assert placement.left_action == HandAction.IDLE

    def test_chronological_hand_placement_order(self, default_config):
        """Backtracked placements must be ordered chronologically t_0 -> t_N."""
        chart = [
            TimedNoteGroup(100.0, [make_tap(100.0, 7, POS_BTN7)]),
            TimedNoteGroup(300.0, [make_tap(300.0, 2, POS_BTN2)]),
            TimedNoteGroup(500.0, [make_tap(500.0, 7, POS_BTN7)]),
        ]
        res = solve(chart, default_config)

        assert res.is_feasible is True
        times = [p.time for p in res.hand_placements]
        assert times == sorted(times)
        assert times == [100.0, 300.0, 500.0]

    def test_chart_starting_at_time_zero_is_feasible(self, default_config):
        """A chart whose first note occurs at t = 0.0ms must solve cleanly as a TAP (not HOLD or infeasible)."""
        chart = [
            TimedNoteGroup(0.0, [make_tap(0.0, 7, POS_BTN7)]),
            TimedNoteGroup(200.0, [make_tap(200.0, 2, POS_BTN2)]),
        ]
        res = solve(chart, default_config)
        assert res.is_feasible is True
        assert len(res.hand_placements) == 2
        assert res.hand_placements[0].time == pytest.approx(0.0)
        assert res.hand_placements[0].left_action == HandAction.TAP
        assert res.hand_placements[0].right_action == HandAction.IDLE


# ==============================================================================
# 3. Chords (Simultaneous Notes)
# ==============================================================================

class TestSolverChords:
    def test_two_note_chord_natural_distribution(self, default_config):
        """Simultaneous notes on button 7 (left) and button 2 (right) should assign LH to 7 and RH to 2."""
        chord = TimedNoteGroup(
            200.0,
            [
                make_tap(200.0, 7, POS_BTN7),
                make_tap(200.0, 2, POS_BTN2),
            ],
        )
        res = solve([chord], default_config)

        assert res.is_feasible is True
        assert len(res.hand_placements) == 1
        p = res.hand_placements[0]
        assert p.left_action == HandAction.TAP
        assert p.right_action == HandAction.TAP
        # Avoid crossover: LH x <= RH x
        assert p.left_hand_pos[0] <= p.right_hand_pos[0]


# ==============================================================================
# 4. Hold Notes and Lockout Constraints
# ==============================================================================

class TestSolverHolds:
    def test_hold_note_action(self, default_config):
        """A hold note should register HandAction.HOLD for the active hand."""
        hold_group = TimedNoteGroup(
            150.0,
            [make_hold(150.0, 7, POS_BTN7, duration_ms=400.0)],
        )
        res = solve([hold_group], default_config)

        assert res.is_feasible is True
        assert len(res.hand_placements) == 1
        p = res.hand_placements[0]
        assert p.left_action == HandAction.HOLD

    def test_hold_locks_hand_forcing_other_hand(self, default_config):
        """While LH is holding button 7, an incoming note must be taken by RH."""
        chart = [
            TimedNoteGroup(100.0, [make_hold(100.0, 7, POS_BTN7, duration_ms=500.0)]),
            TimedNoteGroup(200.0, [make_tap(200.0, 8, POS_BTN8)]),
        ]
        res = solve(chart, default_config)

        assert res.is_feasible is True
        assert len(res.hand_placements) == 2
        p2 = res.hand_placements[1]
        # Left hand is still locked in hold, so right hand must take button 8
        assert p2.right_action == HandAction.TAP


# ==============================================================================
# 5. Feasibility and Speed Limits
# ==============================================================================

class TestSolverFeasibility:
    def test_excessive_speed_jump_feasible_with_soft_vmax(self, default_config):
        """With soft v_max penalty, extreme jumps stay feasible and record peak_velocity > v_max."""
        strict_config = SolverConfig()
        strict_config.v_max = 0.00001
        strict_config.left_hand_pos = POS_BTN7
        strict_config.right_hand_pos = POS_BTN2

        # A jump across the screen in 1ms
        chart = [
            TimedNoteGroup(10.0, [make_tap(10.0, 7, POS_BTN7)]),
            TimedNoteGroup(11.0, [make_tap(11.0, 3, POS_BTN3)]),
        ]
        res = solve(chart, strict_config)
        assert res.is_feasible is True
        assert res.kinematic_data.peak_velocity > strict_config.v_max

    def test_non_positive_beam_width_returns_infeasible(self, default_config):
        """A non-positive beam_width must return infeasible cleanly instead of crashing."""
        default_config.beam_width = 0
        chart = [TimedNoteGroup(100.0, [make_tap(100.0, 7, POS_BTN7)])]
        res = solve(chart, default_config)
        assert res.is_feasible is False
        assert len(res.hand_placements) == 0

    def test_empty_circle_coord_returns_infeasible(self, default_config):
        """A NoteEvent with empty circle_coord must be rejected safely without crashing."""
        bad_note = NoteEvent(100.0, NoteType.TAP, 7, [])
        chart = [TimedNoteGroup(100.0, [bad_note])]
        res = solve(chart, default_config)
        assert res.is_feasible is False


# ==============================================================================
# 6. KinematicData Metric Computation
# ==============================================================================

class TestComputeKinematics:
    def test_empty_solution_kinematics(self, default_config):
        """Empty placements should yield default KinematicData with is_feasible=False."""
        data = compute_kinematics([], default_config)
        assert isinstance(data, KinematicData)
        assert data.is_feasible is False
        assert data.mean_velocity == 0.0
        assert data.peak_velocity == 0.0

    def test_hand_balance_calculation(self, default_config):
        """One LH tap and one RH tap should result in a 0.5 (50%) hand balance."""
        placements = [
            HandPlacement(100.0, POS_BTN7, POS_BTN2, HandAction.TAP, HandAction.IDLE),
            HandPlacement(200.0, POS_BTN7, POS_BTN2, HandAction.IDLE, HandAction.TAP),
        ]
        data = compute_kinematics(placements, default_config)
        assert data.is_feasible is True
        assert data.hand_balance == pytest.approx(0.5)

    def test_exact_mean_and_peak_velocity(self, default_config):
        """Verify exact Euclidean velocity calculation for mean_velocity and peak_velocity."""
        # Over dt = 100ms: LH moves 0.4 units (vel = 0.004), RH moves 0.0 units (vel = 0.0)
        # mean_velocity across 2 hands = 0.002, peak_velocity = 0.004
        placements = [
            HandPlacement(100.0, (-0.5, 0.0), (0.5, 0.0), HandAction.TAP, HandAction.IDLE),
            HandPlacement(200.0, (-0.1, 0.0), (0.5, 0.0), HandAction.TAP, HandAction.IDLE),
        ]
        data = compute_kinematics(placements, default_config)
        assert data.mean_velocity == pytest.approx(0.002, rel=1e-5)
        assert data.peak_velocity == pytest.approx(0.004, rel=1e-5)

    def test_crossover_duration_pct(self, default_config):
        """When LH is to the right of RH for the entire transition, crossover pct is 100%."""
        # Frame 1 at 100ms: LH at x=0.5, RH at x=-0.5 (crossover: x_L > x_R)
        # Frame 2 at 200ms: end of chart
        placements = [
            HandPlacement(100.0, (0.5, 0.0), (-0.5, 0.0), HandAction.TAP, HandAction.TAP),
            HandPlacement(200.0, (0.5, 0.0), (-0.5, 0.0), HandAction.TAP, HandAction.TAP),
        ]
        data = compute_kinematics(placements, default_config)
        assert data.crossover_duration_pct == pytest.approx(100.0)

    def test_jack_count_detection(self, default_config):
        """Rapid same-hand tap on the same button within jack_window should increment jack_count."""
        # RH taps at POS_BTN2 at 100ms and again at 180ms (dt = 80ms <= jack_window of 150ms)
        placements = [
            HandPlacement(100.0, POS_BTN7, POS_BTN2, HandAction.IDLE, HandAction.TAP),
            HandPlacement(180.0, POS_BTN7, POS_BTN2, HandAction.IDLE, HandAction.TAP),
        ]
        data = compute_kinematics(placements, default_config)
        assert data.jack_count == 1

    def test_hold_overlap_detection(self, default_config):
        """Frames where both hands sustain a HOLD simultaneously increment hold_overlap_count."""
        placements = [
            HandPlacement(100.0, POS_BTN7, POS_BTN2, HandAction.HOLD, HandAction.HOLD),
            HandPlacement(200.0, POS_BTN7, POS_BTN2, HandAction.IDLE, HandAction.TAP),
        ]
        data = compute_kinematics(placements, default_config)
        assert data.hold_overlap_count == 1

    def test_sustained_hold_not_counted_as_jack_or_extra_nps(self, default_config):
        """A sustained HOLD across frames within jack_window must not increment jack_count or inflate NPS."""
        # LH holds POS_BTN7 across 3 frames (100ms, 180ms, 260ms) while RH taps POS_BTN2 twice
        placements = [
            HandPlacement(100.0, POS_BTN7, POS_BTN2, HandAction.HOLD, HandAction.IDLE),
            HandPlacement(180.0, POS_BTN7, POS_BTN2, HandAction.HOLD, HandAction.TAP),
            HandPlacement(260.0, POS_BTN7, POS_BTN3, HandAction.HOLD, HandAction.TAP),
        ]
        data = compute_kinematics(placements, default_config)
        assert data.jack_count == 0
        # Only 3 actual note onsets (1 hold onset + 2 RH taps) inside a 1s window -> NPS == 3.0
        assert data.peak_rolling_nps == pytest.approx(3.0)


# ==============================================================================
# 7. Complex Patterns: Trills, Streams, and Rotations
# ==============================================================================

class TestComplexPatterns:
    def test_rapid_trill_alternates_hands(self, default_config):
        """A rapid 16th-note trill alternating between button 7 (LH) and button 2 (RH)."""
        # 125ms intervals (120 BPM 16th notes)
        chart = [
            TimedNoteGroup(100.0, [make_tap(100.0, 7, POS_BTN7)]),
            TimedNoteGroup(225.0, [make_tap(225.0, 2, POS_BTN2)]),
            TimedNoteGroup(350.0, [make_tap(350.0, 7, POS_BTN7)]),
            TimedNoteGroup(475.0, [make_tap(475.0, 2, POS_BTN2)]),
        ]
        res = solve(chart, default_config)
        assert res.is_feasible is True
        assert len(res.hand_placements) == 4

        # Check alternating actions
        expected_left = [HandAction.TAP, HandAction.IDLE, HandAction.TAP, HandAction.IDLE]
        expected_right = [HandAction.IDLE, HandAction.TAP, HandAction.IDLE, HandAction.TAP]
        actual_left = [p.left_action for p in res.hand_placements]
        actual_right = [p.right_action for p in res.hand_placements]

        assert actual_left == expected_left
        assert actual_right == expected_right

    def test_slow_single_side_stream_avoids_crossover(self, default_config):
        """Notes purely on the left side (button 7) spaced comfortably should stay on LH."""
        chart = [
            TimedNoteGroup(200.0, [make_tap(200.0, 7, POS_BTN7)]),
            TimedNoteGroup(600.0, [make_tap(600.0, 7, POS_BTN7)]),
            TimedNoteGroup(1000.0, [make_tap(1000.0, 7, POS_BTN7)]),
        ]
        res = solve(chart, default_config)
        assert res.is_feasible is True
        for p in res.hand_placements:
            assert p.left_action == HandAction.TAP
            assert p.right_action == HandAction.IDLE
            assert p.left_hand_pos[0] <= p.right_hand_pos[0]

    def test_hold_with_concurrent_stream(self, default_config):
        """LH sustains a hold on button 7 while RH streams buttons 1, 2, 3."""
        chart = [
            TimedNoteGroup(100.0, [make_hold(100.0, 7, POS_BTN7, duration_ms=700.0)]),
            TimedNoteGroup(250.0, [make_tap(250.0, 1, POS_BTN1)]),
            TimedNoteGroup(450.0, [make_tap(450.0, 2, POS_BTN2)]),
            TimedNoteGroup(650.0, [make_tap(650.0, 3, POS_BTN3)]),
        ]
        res = solve(chart, default_config)
        assert res.is_feasible is True
        assert len(res.hand_placements) == 4

        # LH must maintain HOLD across all frames
        for p in res.hand_placements:
            assert p.left_action == HandAction.HOLD

        # RH must execute TAP on the stream notes
        assert res.hand_placements[0].right_action == HandAction.IDLE
        for p in res.hand_placements[1:]:
            assert p.right_action == HandAction.TAP

    def test_overlapping_dual_holds(self, default_config):
        """LH holds button 7 (100-500ms), and RH starts a hold on button 2 at 300ms (300-700ms)."""
        chart = [
            TimedNoteGroup(100.0, [make_hold(100.0, 7, POS_BTN7, duration_ms=400.0)]),
            TimedNoteGroup(300.0, [make_hold(300.0, 2, POS_BTN2, duration_ms=400.0)]),
        ]
        res = solve(chart, default_config)
        assert res.is_feasible is True
        assert len(res.hand_placements) == 2

        # At 300ms, both LH and RH must be holding
        p2 = res.hand_placements[1]
        assert p2.left_action == HandAction.HOLD
        assert p2.right_action == HandAction.HOLD
        assert res.kinematic_data.hold_overlap_count == 1

    def test_chord_stream(self, default_config):
        """A series of simultaneous chords across the sides."""
        chart = [
            TimedNoteGroup(100.0, [make_tap(100.0, 7, POS_BTN7), make_tap(100.0, 2, POS_BTN2)]),
            TimedNoteGroup(300.0, [make_tap(300.0, 8, POS_BTN8), make_tap(300.0, 1, POS_BTN1)]),
            TimedNoteGroup(500.0, [make_tap(500.0, 6, POS_BTN6), make_tap(500.0, 3, POS_BTN3)]),
        ]
        res = solve(chart, default_config)
        assert res.is_feasible is True
        assert len(res.hand_placements) == 3

        for p in res.hand_placements:
            assert p.left_action == HandAction.TAP
            assert p.right_action == HandAction.TAP
            assert p.left_hand_pos[0] <= p.right_hand_pos[0]  # No crossover

    def test_solver_output_kinematic_data_populated(self, default_config):
        """Verify that solve() populates KinematicData inside SolverOutput."""
        chart = [
            TimedNoteGroup(100.0, [make_tap(100.0, 8, POS_BTN8)]),
            TimedNoteGroup(300.0, [make_tap(300.0, 3, POS_BTN3)]),
            TimedNoteGroup(500.0, [make_tap(500.0, 8, POS_BTN8)]),
        ]
        res = solve(chart, default_config)
        assert res.is_feasible is True
        assert res.kinematic_data.is_feasible is True
        assert res.kinematic_data.mean_velocity > 0.0
        assert res.kinematic_data.peak_velocity > 0.0
        assert res.kinematic_data.peak_rolling_nps > 0.0


# ==============================================================================
# 8. Canonical Patterns (from Phase 3 Roadmap)
# ==============================================================================

class TestCanonicalPatterns:
    def test_16th_note_trill(self, default_config):
        """16th-note trill alternating between button 7 and button 2 at high tempo."""
        chart = [
            TimedNoteGroup(100.0 + i * 125.0, [
                make_tap(100.0 + i * 125.0, 7 if i % 2 == 0 else 2, POS_BTN7 if i % 2 == 0 else POS_BTN2)
            ])
            for i in range(8)
        ]
        res = solve(chart, default_config)
        assert res.is_feasible is True
        assert len(res.hand_placements) == 8
        for i, p in enumerate(res.hand_placements):
            if i % 2 == 0:
                assert p.left_action == HandAction.TAP
                assert p.right_action == HandAction.IDLE
            else:
                assert p.left_action == HandAction.IDLE
                assert p.right_action == HandAction.TAP

    def test_slow_single_side_repeats(self, default_config):
        """Slow repeats on the same button with comfortable gaps stay on one hand."""
        chart = [
            TimedNoteGroup(float(200 + i * 500), [make_tap(float(200 + i * 500), 7, POS_BTN7)])
            for i in range(5)
        ]
        res = solve(chart, default_config)
        assert res.is_feasible is True
        assert len(res.hand_placements) == 5
        for p in res.hand_placements:
            assert p.left_action == HandAction.TAP
            assert p.right_action == HandAction.IDLE

    def test_clockwise_rotational_spin(self, default_config):
        """Clockwise rotational spin: full circular sweep across buttons 1 -> 2 -> ... -> 8."""
        buttons = [
            (1, POS_BTN1), (2, POS_BTN2), (3, POS_BTN3), (4, POS_BTN4),
            (5, POS_BTN5), (6, POS_BTN6), (7, POS_BTN7), (8, POS_BTN8),
        ]
        chart = [
            TimedNoteGroup(float(100 + i * 175), [make_tap(float(100 + i * 175), btn, pos)])
            for i, (btn, pos) in enumerate(buttons)
        ]
        res = solve(chart, default_config)
        assert res.is_feasible is True
        assert len(res.hand_placements) == 8
        # Each step exactly one hand hits the note
        for p in res.hand_placements:
            assert (p.left_action == HandAction.TAP) ^ (p.right_action == HandAction.TAP)

    def test_wide_jumps(self, default_config):
        """Wide jumps across the cabinet (buttons 7 -> 3 -> 8 -> 4)."""
        chart = [
            TimedNoteGroup(100.0, [make_tap(100.0, 7, POS_BTN7)]),
            TimedNoteGroup(400.0, [make_tap(400.0, 3, POS_BTN3)]),
            TimedNoteGroup(700.0, [make_tap(700.0, 8, POS_BTN8)]),
            TimedNoteGroup(1000.0, [make_tap(1000.0, 4, POS_BTN4)]),
        ]
        res = solve(chart, default_config)
        assert res.is_feasible is True
        assert len(res.hand_placements) == 4

    def test_hold_plus_stream_lockouts(self, default_config):
        """Hold-plus-stream lockout: LH locked holding button 7 while RH streams buttons 1..3."""
        chart = [
            TimedNoteGroup(100.0, [make_hold(100.0, 7, POS_BTN7, duration_ms=900.0)]),
            TimedNoteGroup(250.0, [make_tap(250.0, 1, POS_BTN1)]),
            TimedNoteGroup(400.0, [make_tap(400.0, 2, POS_BTN2)]),
            TimedNoteGroup(550.0, [make_tap(550.0, 3, POS_BTN3)]),
            TimedNoteGroup(700.0, [make_tap(700.0, 2, POS_BTN2)]),
            TimedNoteGroup(850.0, [make_tap(850.0, 1, POS_BTN1)]),
        ]
        res = solve(chart, default_config)
        assert res.is_feasible is True
        assert len(res.hand_placements) == 6
        for p in res.hand_placements:
            assert p.left_action == HandAction.HOLD
        for p in res.hand_placements[1:]:
            assert p.right_action == HandAction.TAP

    def test_fast_same_note_stream_forces_hand_alternation(self, default_config):
        """A fast stream on the exact same button (e.g. button 1 every 80ms) forces hands to alternate to avoid jack penalty."""
        # 4 consecutive taps on Button 1 spaced 80ms apart (well within jack_window of 150ms)
        chart = [
            TimedNoteGroup(100.0, [make_tap(100.0, 1, POS_BTN1)]),
            TimedNoteGroup(180.0, [make_tap(180.0, 1, POS_BTN1)]),
            TimedNoteGroup(260.0, [make_tap(260.0, 1, POS_BTN1)]),
            TimedNoteGroup(340.0, [make_tap(340.0, 1, POS_BTN1)]),
        ]
        res = solve(chart, default_config)
        assert res.is_feasible is True
        assert len(res.hand_placements) == 4

        # Verify strict hand alternation on the repeated note
        for i in range(len(res.hand_placements) - 1):
            p1 = res.hand_placements[i]
            p2 = res.hand_placements[i + 1]
            # Exactly one hand plays each note
            assert (p1.left_action == HandAction.TAP) ^ (p1.right_action == HandAction.TAP)
            assert (p2.left_action == HandAction.TAP) ^ (p2.right_action == HandAction.TAP)
            # Active hand alternates
            assert p1.left_action != p2.left_action
            assert p1.right_action != p2.right_action


# ==============================================================================
# 9. Local Bottleneck Diagnostics
# ==============================================================================

class TestBottleneckDiagnostics:
    def test_velocity_spike_reports_timestamps_hand_and_buttons(self, default_config):
        """Fastest hand transition is extracted with exact start/end times, hand, and button pair."""
        placements = [
            HandPlacement(100.0, POS_BTN7, POS_BTN2, HandAction.TAP, HandAction.IDLE),
            HandPlacement(200.0, POS_BTN8, POS_BTN2, HandAction.TAP, HandAction.IDLE),  # slow hop 7 -> 8
            HandPlacement(250.0, POS_BTN8, POS_BTN4, HandAction.IDLE, HandAction.TAP),  # fast jump 2 -> 4 in 50ms
        ]
        windows = extract_bottlenecks(placements, default_config, top_n=1)
        spikes = [w for w in windows if w.type == BottleneckType.VELOCITY_SPIKE]

        assert len(spikes) == 1
        assert spikes[0].start_time_ms == pytest.approx(200.0)
        assert spikes[0].end_time_ms == pytest.approx(250.0)
        assert spikes[0].hand == "RIGHT"
        assert spikes[0].buttons == [2, 4]
        assert spikes[0].severity > 0.0

    def test_nps_burst_detects_densest_non_overlapping_windows(self, default_config):
        """Two separated bursts yield two distinct non-overlapping NPS_BURST windows ranked by density."""
        # Burst A (100-300ms): 4 taps -> 4.0 NPS
        # Burst B (2000-2300ms): 6 taps -> 6.0 NPS (densest)
        placements = [
            HandPlacement(100.0, POS_BTN7, POS_BTN2, HandAction.TAP, HandAction.IDLE),
            HandPlacement(170.0, POS_BTN7, POS_BTN2, HandAction.IDLE, HandAction.TAP),
            HandPlacement(230.0, POS_BTN7, POS_BTN2, HandAction.TAP, HandAction.IDLE),
            HandPlacement(300.0, POS_BTN7, POS_BTN2, HandAction.IDLE, HandAction.TAP),
            HandPlacement(2000.0, POS_BTN7, POS_BTN2, HandAction.TAP, HandAction.IDLE),
            HandPlacement(2060.0, POS_BTN7, POS_BTN2, HandAction.IDLE, HandAction.TAP),
            HandPlacement(2120.0, POS_BTN7, POS_BTN2, HandAction.TAP, HandAction.IDLE),
            HandPlacement(2180.0, POS_BTN7, POS_BTN2, HandAction.IDLE, HandAction.TAP),
            HandPlacement(2240.0, POS_BTN7, POS_BTN2, HandAction.TAP, HandAction.IDLE),
            HandPlacement(2300.0, POS_BTN7, POS_BTN2, HandAction.IDLE, HandAction.TAP),
        ]
        windows = extract_bottlenecks(placements, default_config, top_n=2)
        bursts = [w for w in windows if w.type == BottleneckType.NPS_BURST]

        assert len(bursts) == 2
        assert bursts[0].severity == pytest.approx(6.0)
        assert bursts[0].start_time_ms == pytest.approx(2000.0)
        assert bursts[0].end_time_ms == pytest.approx(2300.0)
        assert bursts[1].severity == pytest.approx(4.0)
        # Non-overlapping check
        assert bursts[1].end_time_ms < bursts[0].start_time_ms

    def test_crossover_window_merges_contiguous_crossed_frames(self, default_config):
        """Contiguous crossed frames (x_L > x_R) merge into one CROSSOVER_WINDOW with duration severity."""
        placements = [
            HandPlacement(100.0, POS_BTN7, POS_BTN2, HandAction.TAP, HandAction.IDLE),  # uncrossed
            HandPlacement(200.0, POS_BTN2, POS_BTN7, HandAction.TAP, HandAction.TAP),   # crossed start
            HandPlacement(350.0, POS_BTN3, POS_BTN6, HandAction.TAP, HandAction.TAP),   # still crossed
            HandPlacement(500.0, POS_BTN7, POS_BTN2, HandAction.TAP, HandAction.IDLE),  # uncrossed
        ]
        windows = extract_bottlenecks(placements, default_config, top_n=2)
        crosses = [w for w in windows if w.type == BottleneckType.CROSSOVER_WINDOW]

        assert len(crosses) == 1
        assert crosses[0].start_time_ms == pytest.approx(200.0)
        assert crosses[0].end_time_ms == pytest.approx(500.0)
        assert crosses[0].severity == pytest.approx(300.0)

    def test_jack_cluster_groups_consecutive_jacks(self, default_config):
        """Consecutive rapid taps on the same button by the same hand form one JACK_CLUSTER."""
        # 4 consecutive RH taps on Button 2 spaced 80ms apart -> 3 jack transitions in one cluster
        placements = [
            HandPlacement(100.0, POS_BTN7, POS_BTN2, HandAction.IDLE, HandAction.TAP),
            HandPlacement(180.0, POS_BTN7, POS_BTN2, HandAction.IDLE, HandAction.TAP),
            HandPlacement(260.0, POS_BTN7, POS_BTN2, HandAction.IDLE, HandAction.TAP),
            HandPlacement(340.0, POS_BTN7, POS_BTN2, HandAction.IDLE, HandAction.TAP),
        ]
        windows = extract_bottlenecks(placements, default_config, top_n=2)
        jacks = [w for w in windows if w.type == BottleneckType.JACK_CLUSTER]

        assert len(jacks) == 1
        assert jacks[0].start_time_ms == pytest.approx(100.0)
        assert jacks[0].end_time_ms == pytest.approx(340.0)
        assert jacks[0].severity == pytest.approx(3.0)
        assert jacks[0].note_count == 4
        assert jacks[0].hand == "RIGHT"
        assert jacks[0].buttons == [2]

    def test_compute_kinematics_populates_bottlenecks(self, default_config):
        """solve() / compute_kinematics() automatically populates KinematicData.bottlenecks."""
        chart = [
            TimedNoteGroup(100.0, [make_tap(100.0, 8, POS_BTN8)]),
            TimedNoteGroup(200.0, [make_tap(200.0, 3, POS_BTN3)]),
            TimedNoteGroup(300.0, [make_tap(300.0, 7, POS_BTN7)]),
        ]
        res = solve(chart, default_config)
        assert res.is_feasible is True
        assert len(res.kinematic_data.bottlenecks) > 0
        assert all(isinstance(w, BottleneckWindow) for w in res.kinematic_data.bottlenecks)




