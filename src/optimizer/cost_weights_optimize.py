from collections import defaultdict
from dataclasses import dataclass
import ctypes

from scipy.optimize import differential_evolution

try:
    from optimizer.evaluate_patterns import (
        EvalCase,
        build_eval_suite,
        default_config,
        evaluate_config,
    )
except ImportError:
    from evaluate_patterns import (
        EvalCase,
        build_eval_suite,
        default_config,
        evaluate_config,
    )
from mai_solver.hand_solver import SolverConfig

# Anchor weight_velocity = 1.0 to remove scale invariance.
# Bounds for [weight_crossover, weight_jack, weight_side, jack_window_ms]
PARAM_BOUNDS: list[tuple[float, float]] = [
    (0.0, 5.0),     # weight_crossover
    (0.0, 5.0),     # weight_jack
    (0.0, 2.0),     # weight_side
    (115.0, 180.0), # jack_window (ms)
]


def _quantize_f32(val: float, decimals: int) -> float:
    """Round and cast to C float32 so printed config values reproduce exact solver scores."""
    return float(ctypes.c_float(round(float(val), decimals)).value)


@dataclass(frozen=True)
class OptimizationResult:
    weight_crossover: float
    weight_jack: float
    weight_side: float
    jack_window: float
    train_overall_acc: float
    train_macro_acc: float


def make_config(
    weight_crossover: float,
    weight_jack: float,
    weight_side: float,
    jack_window: float,
) -> SolverConfig:
    """Create a SolverConfig with weight_velocity anchored at 1.0 and float32-quantized weights."""
    cfg = default_config()
    cfg.weight_velocity = 1.0
    cfg.weight_crossover = _quantize_f32(weight_crossover, 4)
    cfg.weight_jack = _quantize_f32(weight_jack, 4)
    cfg.weight_side = _quantize_f32(weight_side, 4)
    cfg.jack_window = _quantize_f32(jack_window, 2)
    return cfg


def objective_loss(params: list[float], suite: list[EvalCase]) -> float:
    """Loss function for derivative-free optimization (macro-averaged error across families)."""
    w_cross, w_jack, w_side, jack_win = params
    cfg = make_config(w_cross, w_jack, w_side, jack_win)
    _, per_family = evaluate_config(cfg, suite)

    if not per_family:
        return 1.0

    macro_acc = sum(per_family.values()) / len(per_family)
    # Tiny regularization prefers moderate weights when accuracy ties on a plateau.
    tie_breaker = 1e-5 * (w_cross**2 + w_jack**2 + w_side**2)
    return (1.0 - macro_acc) + tie_breaker


def fit_weights(
    train_suite: list[EvalCase],
    maxiter: int = 30,
    popsize: int = 10,
    seed: int = 42,
) -> OptimizationResult:
    """Run differential evolution to find optimal cost weights on a training suite."""
    res = differential_evolution(
        objective_loss,
        bounds=PARAM_BOUNDS,
        args=(train_suite,),
        maxiter=maxiter,
        popsize=popsize,
        seed=seed,
        polish=False,
        tol=1e-4,
    )
    w_cross, w_jack, w_side, jack_win = res.x
    cfg = make_config(w_cross, w_jack, w_side, jack_win)
    overall_acc, per_family = evaluate_config(cfg, train_suite)
    macro_acc = sum(per_family.values()) / len(per_family) if per_family else 0.0

    return OptimizationResult(
        weight_crossover=float(w_cross),
        weight_jack=float(w_jack),
        weight_side=float(w_side),
        jack_window=float(jack_win),
        train_overall_acc=overall_acc,
        train_macro_acc=macro_acc,
    )


def group_kfold_cv(
    suite: list[EvalCase],
    maxiter: int = 25,
    popsize: int = 8,
    seed: int = 42,
) -> None:
    """Leave-one-family-out Group K-Fold CV to check generalization across pattern families."""
    by_family: dict[str, list[EvalCase]] = defaultdict(list)
    for case in suite:
        by_family[case.family].append(case)

    families = sorted(by_family.keys())
    val_scores: list[float] = []

    print("=== Group K-Fold Cross-Validation (Leave-One-Family-Out) ===")
    for idx, held_out in enumerate(families):
        train_cases = [c for fam, cases in by_family.items() if fam != held_out for c in cases]
        val_cases = by_family[held_out]

        opt = fit_weights(train_cases, maxiter=maxiter, popsize=popsize, seed=seed + idx)
        val_cfg = make_config(opt.weight_crossover, opt.weight_jack, opt.weight_side, opt.jack_window)
        val_acc, _ = evaluate_config(val_cfg, val_cases)
        val_scores.append(val_acc)

        print(
            f"  Fold {idx + 1} (val={held_out:<24s}): "
            f"train_macro={opt.train_macro_acc * 100:5.1f}% | "
            f"val={val_acc * 100:5.1f}% | "
            f"w_cross={opt.weight_crossover:5.2f}, w_jack={opt.weight_jack:5.2f}, "
            f"w_side={opt.weight_side:5.2f}, jack_win={opt.jack_window:5.1f}ms"
        )

    mean_val = sum(val_scores) / len(val_scores) if val_scores else 0.0
    print(f"Mean held-out family accuracy: {mean_val * 100:.2f}%\n")


def main() -> None:
    suite = build_eval_suite(include_mirrored=True)

    # 1. Baseline evaluation
    base_cfg = default_config()
    base_overall, base_per_fam = evaluate_config(base_cfg, suite)
    base_macro = sum(base_per_fam.values()) / len(base_per_fam)
    print(
        f"Baseline (w_vel=1.0, w_cross={base_cfg.weight_crossover}, "
        f"w_jack={base_cfg.weight_jack}, w_side={base_cfg.weight_side}, "
        f"jack_win={base_cfg.jack_window}ms):"
    )
    print(f"  Overall: {base_overall * 100:.2f}% | Macro: {base_macro * 100:.2f}%\n")

    # 2. Group K-Fold CV across pattern families
    group_kfold_cv(suite)

    # 3. Final fit on the full suite
    print("=== Final Optimization on Full Suite ===")
    best = fit_weights(suite, maxiter=40, popsize=12, seed=42)
    best_cfg = make_config(best.weight_crossover, best.weight_jack, best.weight_side, best.jack_window)
    best_overall, best_per_fam = evaluate_config(best_cfg, suite)

    print(
        f"Recommended SolverConfig:\n"
        f"  weight_velocity  = 1.0\n"
        f"  weight_crossover = {best.weight_crossover:.4f}\n"
        f"  weight_jack      = {best.weight_jack:.4f}\n"
        f"  weight_side      = {best.weight_side:.4f}\n"
        f"  jack_window      = {best.jack_window:.2f} ms\n"
    )
    print("Per-family accuracy (Baseline -> Optimized):")
    for fam in sorted(best_per_fam.keys()):
        print(f"  {fam:<26s}: {base_per_fam[fam] * 100:5.1f}% -> {best_per_fam[fam] * 100:5.1f}%")
    print(f"Overall accuracy: {base_overall * 100:.2f}% -> {best_overall * 100:.2f}%")
    print(f"Macro accuracy  : {base_macro * 100:.2f}% -> {best.train_macro_acc * 100:.2f}%")


if __name__ == "__main__":
    main()
