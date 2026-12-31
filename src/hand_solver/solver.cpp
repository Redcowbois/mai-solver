#include "solver.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <vector>

#include "chart_objects.hpp"

const float EPSILON = 0.5;

// Computes kinematic movement cost between two trellis states, enforcing speed ceiling (v_max) and hold lockout constraints.
float transition_cost(const TrellisNode& prev, const TrellisNode& curr, float prev_t, float curr_t,
                      const SolverConfig& config) noexcept {
  float dt = curr_t - prev_t;

  if (dt <= 0) {
    // guard against out of order
    return std::numeric_limits<float>::infinity();
  } else if (curr.left_used and prev.lock_until_left - EPSILON > curr_t) {
    // invalid state: using left hand while its still locked
    return std::numeric_limits<float>::infinity();
  } else if (curr.right_used and prev.lock_until_right - EPSILON > curr_t) {
    // invalid state: using right hand while its still locked
    return std::numeric_limits<float>::infinity();
  }

  float left_dx = curr.left_hand_pos.first - prev.left_hand_pos.first;
  float left_dy = curr.left_hand_pos.second - prev.left_hand_pos.second;
  float right_dx = curr.right_hand_pos.first - prev.right_hand_pos.first;
  float right_dy = curr.right_hand_pos.second - prev.right_hand_pos.second;
  float left_move_sq = left_dx * left_dx + left_dy * left_dy;
  float right_move_sq = right_dx * right_dx + right_dy * right_dy;
  float total_move_sq = left_move_sq + right_move_sq;

  if (config.v_max <= 0.0f) {
    return (total_move_sq == 0.0f) ? 0.0f : std::numeric_limits<float>::infinity();
  }

  float max_dist_sq = config.v_max * config.v_max * dt * dt;

  // Soft quadratic penalty when either hand exceeds v_max so extreme charts remain feasible
  // while still strongly discouraging unnecessary overspeed transitions.
  auto overspeed_penalty = [&config, max_dist_sq](float move_sq) noexcept -> float {
    if (move_sq <= max_dist_sq) {
      return 0.0f;
    }
    float excess = (move_sq / max_dist_sq) - 1.0f;
    return config.weight_vmax_penalty * excess * excess;
  };

  // calculate movement effort: normalized by physical speed ceiling (v / v_max)^2
  float effort = total_move_sq / max_dist_sq;
  float vmax_pen = overspeed_penalty(left_move_sq) + overspeed_penalty(right_move_sq);

  return config.weight_velocity * effort + vmax_pen;
}

// Penalizes biomechanically awkward arm crossover states where the left hand crosses to the right of the right hand (x_L > x_R).
float crossover_penalty(const TrellisNode& curr, const SolverConfig& config) noexcept {
  // no penalty if left hand is left of right hand
  if (curr.left_hand_pos.first <= curr.right_hand_pos.first) {
    return 0;
  }

  // normalize crossover depth by cabinet diameter (2.0)
  float x_diff = (curr.left_hand_pos.first - curr.right_hand_pos.first) / 2.0f;

  return config.weight_crossover * x_diff * x_diff;
}

// Penalizes rapid consecutive strikes on the same button with the same hand within the jack time window.
float jack_penalty(const TrellisNode& prev, const TrellisNode& curr, float prev_t, float curr_t,
                   const SolverConfig& config) noexcept {
  float dt = curr_t - prev_t;
  if (dt <= 0) {
    return 0;
  }
  int jack = 0;

  float l_dx = curr.left_hand_pos.first - prev.left_hand_pos.first;
  float l_dy = curr.left_hand_pos.second - prev.left_hand_pos.second;
  bool is_same_pos_left = (l_dx * l_dx + l_dy * l_dy) < 1e-4f;
  if (is_same_pos_left && prev.left_used && curr.left_used && dt <= config.jack_window) {
    jack += 1;
  }

  float r_dx = curr.right_hand_pos.first - prev.right_hand_pos.first;
  float r_dy = curr.right_hand_pos.second - prev.right_hand_pos.second;
  bool is_same_pos_right = (r_dx * r_dx + r_dy * r_dy) < 1e-4f;
  if (is_same_pos_right && prev.right_used && curr.right_used && dt <= config.jack_window) {
    jack += 1;
  }

  // normalize delta t against rapid-stream threshold (jack_window)
  float intensity = std::max(0.0f, 1.0f - dt / config.jack_window);

  return config.weight_jack * jack * intensity;
}

// Penalizes hands reaching across the cabinet midline into the opposite hemisphere (x_L > 0 or x_R < 0).
float side_penalty(const TrellisNode& curr, const SolverConfig& config) noexcept {
  float left_over = std::max(0.0f, curr.left_hand_pos.first);
  float right_over = std::max(0.0f, -curr.right_hand_pos.first);

  return config.weight_side * (left_over * left_over + right_over * right_over);
}

// Aggregates movement transition cost, crossover penalty, jack penalty, and side penalty into a total edge cost.
float compute_total_cost(const TrellisNode& prev, const TrellisNode& curr, float prev_t, float curr_t,
                         const SolverConfig& config) noexcept {
  float transition_c = transition_cost(prev, curr, prev_t, curr_t, config);
  float crossover_c = crossover_penalty(curr, config);
  float jack_c = jack_penalty(prev, curr, prev_t, curr_t, config);
  float side_c = side_penalty(curr, config);

  return transition_c + crossover_c + jack_c + side_c;
}

// Generates valid candidate TrellisNode states for the next chart event by branching notes across available hands.
void expand_trellis(const SolverConfig& config, const TrellisNode& prev, float prev_t, int16_t prev_idx,
                    const TimedNoteGroup& note_group, std::vector<TrellisNode>& nodes_next) {
  // assume that there are at most 2 objects in TimeNoteGroup
  // lambda to remove redundant code
  auto add_if_valid = [&nodes_next](float cost, TrellisNode& new_node) {
    if (cost < std::numeric_limits<float>::infinity()) {
      new_node.total_score += cost;
      nodes_next.push_back(new_node);
    }
  };

  if (note_group.notes.size() == 0) {
    return;
  } else if (note_group.notes.size() == 1) {
    const NoteEvent& note = note_group.notes[0];
    if (note.circle_coord.empty()) {
      return;
    }
    float lock = note.note_type == NoteType::HOLD ? note.time_ms + note.hold_duration_ms : 0.0f;

    // left hand node
    if (prev.lock_until_left - EPSILON <= note.time_ms) {
      TrellisNode left_node =
          TrellisNode(std::pair{note.circle_coord[0].first, note.circle_coord[0].second}, prev.right_hand_pos,
                      prev.total_score, lock, prev.lock_until_right, prev_idx, true, false);

      float cost = compute_total_cost(prev, left_node, prev_t, note.time_ms, config);
      add_if_valid(cost, left_node);
    }

    // right hand node
    if (prev.lock_until_right - EPSILON <= note.time_ms) {
      TrellisNode right_node =
          TrellisNode(prev.left_hand_pos, std::pair{note.circle_coord[0].first, note.circle_coord[0].second},
                      prev.total_score, prev.lock_until_left, lock, prev_idx, false, true);

      float cost = compute_total_cost(prev, right_node, prev_t, note.time_ms, config);
      add_if_valid(cost, right_node);
    }
  } else if (note_group.notes.size() == 2) {
    const NoteEvent& note1 = note_group.notes[0];
    const NoteEvent& note2 = note_group.notes[1];
    if (note1.circle_coord.empty() || note2.circle_coord.empty()) {
      return;
    }
    float lock1 = note1.note_type == NoteType::HOLD ? note1.time_ms + note1.hold_duration_ms : 0.0f;
    float lock2 = note2.note_type == NoteType::HOLD ? note2.time_ms + note2.hold_duration_ms : 0.0f;

    // if left and right aren't locked
    if (prev.lock_until_right - EPSILON <= note1.time_ms && prev.lock_until_left - EPSILON <= note1.time_ms) {
      TrellisNode left_note1_node = TrellisNode(std::pair{note1.circle_coord[0].first, note1.circle_coord[0].second},
                                                std::pair{note2.circle_coord[0].first, note2.circle_coord[0].second},
                                                prev.total_score, lock1, lock2, prev_idx, true, true);

      float cost = compute_total_cost(prev, left_note1_node, prev_t, note1.time_ms, config);
      add_if_valid(cost, left_note1_node);

      TrellisNode right_note1_node = TrellisNode(std::pair{note2.circle_coord[0].first, note2.circle_coord[0].second},
                                                 std::pair{note1.circle_coord[0].first, note1.circle_coord[0].second},
                                                 prev.total_score, lock2, lock1, prev_idx, true, true);
      float cost1 = compute_total_cost(prev, right_note1_node, prev_t, note1.time_ms, config);
      add_if_valid(cost1, right_note1_node);
    }

  } else {
    // 3+ simultaneous notes are not yet supported; produce no valid candidates.
    return;
  }
}

// Solves optimal hand placements for a chart using a beam-pruned Viterbi search and backwards-pass path reconstruction.
SolverOutput solver(const SolverConfig& config, const std::vector<TimedNoteGroup>& chart) {
  if (chart.empty() || config.beam_width <= 0) {
    return SolverOutput{};  // return empty output
  }

  const size_t max_beam =
      std::min<size_t>(static_cast<size_t>(config.beam_width), static_cast<size_t>(std::numeric_limits<int16_t>::max()));

  std::vector<std::pair<float, std::vector<TrellisNode>>> history = {};
  TrellisNode root = TrellisNode(config.left_hand_pos, config.right_hand_pos);
  float prev_t = chart[0].time_ms <= 0.0f ? chart[0].time_ms - 1000.0f : 0.0f;
  history.push_back({prev_t, {root}});

  // forward pass
  for (size_t i = 0; i < chart.size(); i++) {
    std::vector<TrellisNode> beam = {};

    // expand step
    for (size_t j = 0; j < history[i].second.size(); j++) {
      expand_trellis(config, history[i].second[j], prev_t, static_cast<int16_t>(j), chart[i], beam);
    }

    // exit if invalid
    if (beam.empty()) {
      return SolverOutput{false, {}, {}};
    }

    // prune step (O(n) selection of top max_beam lowest-cost nodes)
    if (beam.size() > max_beam) {
      std::nth_element(beam.begin(), beam.begin() + max_beam, beam.end());
      beam.resize(max_beam);
    }

    prev_t = chart[i].time_ms;
    history.push_back({chart[i].time_ms, std::move(beam)});
  }

  // backwards pass
  std::deque<HandPlacement> solution = {};
  const auto& last_beam = history.back().second;
  int prev_idx = std::distance(last_beam.begin(), std::min_element(last_beam.begin(), last_beam.end()));

  for (int i = history.size() - 1; i > 0; i--) {
    float time = history[i].first;
    const auto& beam = history[i].second;
    const TrellisNode& optimal_path = beam[prev_idx];
    prev_idx = optimal_path.prev_node;

    auto assign_action = [time](float lock_until, bool used) {
      if (lock_until > time) {
        return HandAction::HOLD;
      } else if (used) {
        return HandAction::TAP;
      } else {
        return HandAction::IDLE;
      }
    };

    HandAction left_action = assign_action(optimal_path.lock_until_left, optimal_path.left_used);
    HandAction right_action = assign_action(optimal_path.lock_until_right, optimal_path.right_used);
    HandPlacement cur_pos =
        HandPlacement(time, optimal_path.left_hand_pos, optimal_path.right_hand_pos, left_action, right_action);
    solution.push_front(cur_pos);
  }

  KinematicData data = compute_kinematics(solution, config);

  return SolverOutput{true, solution, data};
}

// Performs a linear pass over the solved hand placement trajectory to compute summary physical and ergonomic telemetry.
KinematicData compute_kinematics(const std::deque<HandPlacement>& solution, const SolverConfig& config) {
  if (solution.empty()) {
    return KinematicData{};
  }

  KinematicData data;
  data.is_feasible = true;

  double total_velocity = 0.0;
  int velocity_samples = 0;
  double peak_vel = 0.0;
  double crossover_duration = 0.0;
  int left_actions = 0;
  int right_actions = 0;
  int jack_count = 0;
  int hold_overlap = 0;

  for (size_t i = 0; i < solution.size(); ++i) {
    const auto& cur = solution[i];

    // hand actions
    if (cur.left_action == HandAction::TAP || cur.left_action == HandAction::HOLD) {
      left_actions++;
    }
    if (cur.right_action == HandAction::TAP || cur.right_action == HandAction::HOLD) {
      right_actions++;
    }

    // simultaneous hold overlap
    if (cur.left_action == HandAction::HOLD && cur.right_action == HandAction::HOLD) {
      hold_overlap++;
    }

    // transition metrics to next placement
    if (i + 1 < solution.size()) {
      const auto& next = solution[i + 1];
      double dt = next.time - cur.time;

      if (dt > 0.0) {
        // crossover duration
        if (cur.left_hand_pos.first > cur.right_hand_pos.first) {
          crossover_duration += dt;
        }

        // velocity
        double l_dx = next.left_hand_pos.first - cur.left_hand_pos.first;
        double l_dy = next.left_hand_pos.second - cur.left_hand_pos.second;
        double l_dist = std::sqrt(l_dx * l_dx + l_dy * l_dy);
        double l_vel = l_dist / dt;

        double r_dx = next.right_hand_pos.first - cur.right_hand_pos.first;
        double r_dy = next.right_hand_pos.second - cur.right_hand_pos.second;
        double r_dist = std::sqrt(r_dx * r_dx + r_dy * r_dy);
        double r_vel = r_dist / dt;

        total_velocity += l_vel + r_vel;
        velocity_samples += 2;
        peak_vel = std::max(peak_vel, std::max(l_vel, r_vel));

        // jack detection (exclude sustained HOLD -> HOLD continuations on the same position)
        if (dt <= config.jack_window) {
          if (cur.left_action != HandAction::IDLE && next.left_action != HandAction::IDLE &&
              !(cur.left_action == HandAction::HOLD && next.left_action == HandAction::HOLD)) {
            if ((l_dx * l_dx + l_dy * l_dy) < 1e-4) {
              jack_count++;
            }
          }
          if (cur.right_action != HandAction::IDLE && next.right_action != HandAction::IDLE &&
              !(cur.right_action == HandAction::HOLD && next.right_action == HandAction::HOLD)) {
            if ((r_dx * r_dx + r_dy * r_dy) < 1e-4) {
              jack_count++;
            }
          }
        }
      }
    }
  }

  // mean and peak velocity
  data.mean_velocity = velocity_samples > 0 ? (total_velocity / velocity_samples) : 0.0;
  data.peak_velocity = peak_vel;

  // crossover duration percentage
  double total_duration = solution.back().time - solution.front().time;
  data.crossover_duration_pct = (total_duration > 0.0) ? (crossover_duration / total_duration) * 100.0 : 0.0;

  // hand balance
  int total_actions = left_actions + right_actions;
  data.hand_balance = total_actions > 0 ? (static_cast<double>(left_actions) / total_actions) : 0.5;

  data.jack_count = jack_count;
  data.hold_overlap_count = hold_overlap;

  // Helper to count newly struck notes at a frame (excludes sustained HOLD continuations)
  auto new_notes_at = [&solution](size_t idx) -> int {
    const auto& cur = solution[idx];
    auto is_new = [&](HandAction act, const std::pair<double, double>& pos, HandAction prev_act,
                      const std::pair<double, double>& prev_pos) {
      if (act == HandAction::IDLE) return false;
      if (act == HandAction::TAP) return true;
      if (idx == 0 || prev_act != HandAction::HOLD) return true;
      double dx = pos.first - prev_pos.first;
      double dy = pos.second - prev_pos.second;
      return (dx * dx + dy * dy) >= 1e-4;
    };

    const auto& prev = idx > 0 ? solution[idx - 1] : cur;
    int count = 0;
    if (is_new(cur.left_action, cur.left_hand_pos, prev.left_action, prev.left_hand_pos)) {
      count++;
    }
    if (is_new(cur.right_action, cur.right_hand_pos, prev.right_action, prev.right_hand_pos)) {
      count++;
    }
    return count;
  };

  // peak rolling NPS (1000ms sliding window)
  double peak_nps = 0.0;
  size_t left_win = 0;
  int current_window_notes = 0;
  for (size_t right_win = 0; right_win < solution.size(); ++right_win) {
    current_window_notes += new_notes_at(right_win);

    while (left_win < right_win && solution[right_win].time - solution[left_win].time > 1000.0) {
      current_window_notes -= new_notes_at(left_win);
      left_win++;
    }

    double window_duration = std::max(1.0, (solution[right_win].time - solution[left_win].time) / 1000.0);
    double cur_nps = current_window_notes / window_duration;
    peak_nps = std::max(peak_nps, cur_nps);
  }
  data.peak_rolling_nps = peak_nps;
  data.bottlenecks = extract_bottlenecks(solution, config, config.top_n_bottlenecks);

  return data;
}

namespace {

constexpr double kPi = 3.14159265358979323846;

// Maps a unit-circle (or inner-glass) coordinate to its nearest perimeter button (1-8), or 0 if near origin.
int nearest_button(const std::pair<double, double>& pos) noexcept {
  double r_sq = pos.first * pos.first + pos.second * pos.second;
  if (r_sq < 1e-2) {
    return 0;
  }
  double angle = std::atan2(pos.second, pos.first);
  double cw = (3.0 * kPi / 8.0) - angle;
  cw = std::fmod(cw, 2.0 * kPi);
  if (cw < 0.0) {
    cw += 2.0 * kPi;
  }
  int idx = static_cast<int>(std::round(cw / (kPi / 4.0))) % 8;
  return idx + 1;
}

// Appends a valid button (1-8) to a vector if it is not already the last entry.
void push_button_dedup(std::vector<int>& btns, int btn) {
  if (btn > 0 && (btns.empty() || btns.back() != btn)) {
    btns.push_back(btn);
  }
}

bool is_new_hand_onset(const std::deque<HandPlacement>& solution, size_t idx, bool is_left) noexcept {
  const auto& cur = solution[idx];
  HandAction act = is_left ? cur.left_action : cur.right_action;
  if (act == HandAction::IDLE) return false;
  if (act == HandAction::TAP) return true;
  if (idx == 0) return true;

  const auto& prev = solution[idx - 1];
  HandAction prev_act = is_left ? prev.left_action : prev.right_action;
  if (prev_act != HandAction::HOLD) return true;

  const auto& pos = is_left ? cur.left_hand_pos : cur.right_hand_pos;
  const auto& prev_pos = is_left ? prev.left_hand_pos : prev.right_hand_pos;
  double dx = pos.first - prev_pos.first;
  double dy = pos.second - prev_pos.second;
  return (dx * dx + dy * dy) >= 1e-4;
}

}  // namespace

// Extracts the top-N hardest local bottleneck windows per category (velocity spikes, 1s NPS bursts,
// crossover intervals, and jack clusters) from a solved hand placement trajectory.
std::vector<BottleneckWindow> extract_bottlenecks(const std::deque<HandPlacement>& solution,
                                                  const SolverConfig& config, int top_n) {
  std::vector<BottleneckWindow> result;
  if (solution.empty() || top_n <= 0) {
    return result;
  }
  const size_t limit = static_cast<size_t>(top_n);

  // 1. Velocity spikes: top-N fastest single-step hand transitions
  std::vector<BottleneckWindow> vel_spikes;
  for (size_t i = 0; i + 1 < solution.size(); ++i) {
    const auto& cur = solution[i];
    const auto& next = solution[i + 1];
    double dt = next.time - cur.time;
    if (dt <= 0.0) continue;

    double l_dist = std::hypot(next.left_hand_pos.first - cur.left_hand_pos.first,
                               next.left_hand_pos.second - cur.left_hand_pos.second);
    double r_dist = std::hypot(next.right_hand_pos.first - cur.right_hand_pos.first,
                               next.right_hand_pos.second - cur.right_hand_pos.second);
    double l_vel = l_dist / dt;
    double r_vel = r_dist / dt;

    if (l_vel > 0.0 || r_vel > 0.0) {
      if (l_vel >= r_vel) {
        std::vector<int> btns;
        push_button_dedup(btns, nearest_button(cur.left_hand_pos));
        push_button_dedup(btns, nearest_button(next.left_hand_pos));
        vel_spikes.emplace_back(BottleneckType::VELOCITY_SPIKE, cur.time, next.time, l_vel, 1, "LEFT", btns);
      } else {
        std::vector<int> btns;
        push_button_dedup(btns, nearest_button(cur.right_hand_pos));
        push_button_dedup(btns, nearest_button(next.right_hand_pos));
        vel_spikes.emplace_back(BottleneckType::VELOCITY_SPIKE, cur.time, next.time, r_vel, 1, "RIGHT", btns);
      }
    }
  }
  std::sort(vel_spikes.begin(), vel_spikes.end(),
            [](const BottleneckWindow& a, const BottleneckWindow& b) { return a.severity > b.severity; });
  for (size_t i = 0; i < std::min(limit, vel_spikes.size()); ++i) {
    result.push_back(std::move(vel_spikes[i]));
  }

  // 2. Densest 1s NPS bursts: top-N non-overlapping 1000ms sliding windows
  struct NpsCandidate {
    size_t left_idx;
    size_t right_idx;
    double nps;
    int notes;
  };
  std::vector<NpsCandidate> nps_candidates;
  size_t left_win = 0;
  int window_notes = 0;
  for (size_t right_win = 0; right_win < solution.size(); ++right_win) {
    window_notes += (is_new_hand_onset(solution, right_win, true) ? 1 : 0) +
                    (is_new_hand_onset(solution, right_win, false) ? 1 : 0);

    while (left_win < right_win && solution[right_win].time - solution[left_win].time > 1000.0) {
      window_notes -= (is_new_hand_onset(solution, left_win, true) ? 1 : 0) +
                      (is_new_hand_onset(solution, left_win, false) ? 1 : 0);
      left_win++;
    }

    if (window_notes > 0) {
      double dur_s = std::max(1.0, (solution[right_win].time - solution[left_win].time) / 1000.0);
      nps_candidates.push_back({left_win, right_win, window_notes / dur_s, window_notes});
    }
  }
  std::sort(nps_candidates.begin(), nps_candidates.end(),
            [](const NpsCandidate& a, const NpsCandidate& b) { return a.nps > b.nps; });

  std::vector<BottleneckWindow> selected_nps;
  for (const auto& cand : nps_candidates) {
    if (selected_nps.size() >= limit) break;
    double start_t = solution[cand.left_idx].time;
    double end_t = solution[cand.right_idx].time;

    bool overlaps = false;
    for (const auto& existing : selected_nps) {
      if (start_t <= existing.end_time_ms && end_t >= existing.start_time_ms) {
        overlaps = true;
        break;
      }
    }
    if (overlaps) continue;

    std::vector<int> btns;
    for (size_t k = cand.left_idx; k <= cand.right_idx; ++k) {
      if (is_new_hand_onset(solution, k, true)) push_button_dedup(btns, nearest_button(solution[k].left_hand_pos));
      if (is_new_hand_onset(solution, k, false)) push_button_dedup(btns, nearest_button(solution[k].right_hand_pos));
    }
    selected_nps.emplace_back(BottleneckType::NPS_BURST, start_t, end_t, cand.nps, cand.notes, "BOTH", btns);
  }
  for (auto& w : selected_nps) {
    result.push_back(std::move(w));
  }

  // 3. Longest contiguous crossover intervals (x_L > x_R)
  std::vector<BottleneckWindow> crossover_windows;
  bool in_cross = false;
  double cross_start = 0.0;
  double cross_end = 0.0;
  int cross_notes = 0;
  std::vector<int> cross_btns;

  for (size_t i = 0; i + 1 < solution.size(); ++i) {
    const auto& cur = solution[i];
    const auto& next = solution[i + 1];
    double dt = next.time - cur.time;
    bool crossed = dt > 0.0 && (cur.left_hand_pos.first > cur.right_hand_pos.first);

    if (crossed) {
      if (!in_cross) {
        in_cross = true;
        cross_start = cur.time;
        cross_notes = 0;
        cross_btns.clear();
      }
      cross_end = next.time;
      if (is_new_hand_onset(solution, i, true)) {
        cross_notes++;
        push_button_dedup(cross_btns, nearest_button(cur.left_hand_pos));
      }
      if (is_new_hand_onset(solution, i, false)) {
        cross_notes++;
        push_button_dedup(cross_btns, nearest_button(cur.right_hand_pos));
      }
    } else if (in_cross) {
      crossover_windows.emplace_back(BottleneckType::CROSSOVER_WINDOW, cross_start, cross_end,
                                     cross_end - cross_start, cross_notes, "BOTH", cross_btns);
      in_cross = false;
    }
  }
  if (in_cross) {
    crossover_windows.emplace_back(BottleneckType::CROSSOVER_WINDOW, cross_start, cross_end,
                                   cross_end - cross_start, cross_notes, "BOTH", cross_btns);
  }
  std::sort(crossover_windows.begin(), crossover_windows.end(),
            [](const BottleneckWindow& a, const BottleneckWindow& b) { return a.severity > b.severity; });
  for (size_t i = 0; i < std::min(limit, crossover_windows.size()); ++i) {
    result.push_back(std::move(crossover_windows[i]));
  }

  // 4. Jack clusters: contiguous same-hand repeated strikes within jack_window
  std::vector<BottleneckWindow> jack_clusters;
  auto collect_hand_jacks = [&](bool is_left) {
    const std::string hand_label = is_left ? "LEFT" : "RIGHT";
    bool in_cluster = false;
    double cluster_start = 0.0;
    double cluster_end = 0.0;
    int cluster_jacks = 0;
    std::vector<int> cluster_btns;

    for (size_t i = 0; i + 1 < solution.size(); ++i) {
      const auto& cur = solution[i];
      const auto& next = solution[i + 1];
      double dt = next.time - cur.time;
      HandAction cur_act = is_left ? cur.left_action : cur.right_action;
      HandAction next_act = is_left ? next.left_action : next.right_action;
      const auto& cur_pos = is_left ? cur.left_hand_pos : cur.right_hand_pos;
      const auto& next_pos = is_left ? next.left_hand_pos : next.right_hand_pos;

      double dx = next_pos.first - cur_pos.first;
      double dy = next_pos.second - cur_pos.second;
      bool is_jack = dt > 0.0 && dt <= config.jack_window && cur_act != HandAction::IDLE &&
                     next_act != HandAction::IDLE &&
                     !(cur_act == HandAction::HOLD && next_act == HandAction::HOLD) &&
                     (dx * dx + dy * dy) < 1e-4;

      if (is_jack) {
        if (!in_cluster) {
          in_cluster = true;
          cluster_start = cur.time;
          cluster_jacks = 0;
          cluster_btns.clear();
        }
        cluster_end = next.time;
        cluster_jacks++;
        push_button_dedup(cluster_btns, nearest_button(next_pos));
      } else if (in_cluster) {
        jack_clusters.emplace_back(BottleneckType::JACK_CLUSTER, cluster_start, cluster_end,
                                   static_cast<double>(cluster_jacks), cluster_jacks + 1, hand_label, cluster_btns);
        in_cluster = false;
      }
    }
    if (in_cluster) {
      jack_clusters.emplace_back(BottleneckType::JACK_CLUSTER, cluster_start, cluster_end,
                                 static_cast<double>(cluster_jacks), cluster_jacks + 1, hand_label, cluster_btns);
    }
  };

  collect_hand_jacks(true);
  collect_hand_jacks(false);

  std::sort(jack_clusters.begin(), jack_clusters.end(),
            [](const BottleneckWindow& a, const BottleneckWindow& b) {
              if (a.severity != b.severity) return a.severity > b.severity;
              return (a.end_time_ms - a.start_time_ms) < (b.end_time_ms - b.start_time_ms);
            });
  for (size_t i = 0; i < std::min(limit, jack_clusters.size()); ++i) {
    result.push_back(std::move(jack_clusters[i]));
  }

  return result;
}
