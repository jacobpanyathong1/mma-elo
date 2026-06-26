"""Walk-forward backtesting and parameter tuning for the MMA Elo model.

This is the "finetune MMA" engine. It replays history in date order and, for
every fight, scores the prediction the model WOULD have made using only
prior fights -- never peeking at the result before predicting. Then it
updates ratings and moves on.

Metrics:
  * accuracy   -- how often the higher-rated fighter actually won
  * log_loss   -- penalises confident wrong picks (lower is better)
  * brier      -- mean squared probability error (lower is better)

Tuning does a grid search over the MMAParams knobs and ranks configurations
by log_loss, the metric most aligned with making good probability estimates
(which is what value betting needs).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace

from app.elo import Ledger
from app.sports.mma import Fight, MMAParams, apply_fight, normalize_method, NO_RATING_CHANGE

EPS = 1e-12


@dataclass
class BacktestResult:
    params: MMAParams
    n_scored: int
    accuracy: float
    log_loss: float
    brier: float

    def summary(self) -> dict:
        return {
            "n_scored": self.n_scored,
            "accuracy": round(self.accuracy, 4),
            "log_loss": round(self.log_loss, 4),
            "brier": round(self.brier, 4),
            "k_factor": self.params.k_factor,
            "scale": self.params.scale,
            "provisional_fights": self.params.provisional_fights,
            "provisional_k_mult": self.params.provisional_k_mult,
            "inactivity_regression_per_year": self.params.inactivity_regression_per_year,
            "method_multipliers": self.params.method_multipliers,
        }


def evaluate(
    fights: list[Fight],
    params: MMAParams | None = None,
    *,
    warmup: int = 50,
) -> BacktestResult:
    """Score the model on chronological data, skipping the first `warmup`
    rating-changing fights so ratings have time to stabilise."""
    params = params or MMAParams()
    ledger = Ledger(config=params.elo_config())

    ordered = sorted(fights, key=lambda f: (f.date or ""))
    n = correct = 0
    log_loss_sum = brier_sum = 0.0
    seen = 0

    for f in ordered:
        method = normalize_method(f.method)
        if method in NO_RATING_CHANGE:
            continue
        seen += 1

        pre_prob_a = apply_fight(ledger, f, params)
        if pre_prob_a is None or seen <= warmup:
            continue
        if method == "DRAW":
            continue  # scoring win/loss accuracy only

        # fighter_a is always the winner in our Fight records.
        p = min(1.0 - EPS, max(EPS, pre_prob_a))
        n += 1
        if p >= 0.5:
            correct += 1
        log_loss_sum += -math.log(p)          # actual outcome for A == 1
        brier_sum += (1.0 - p) ** 2

    if n == 0:
        return BacktestResult(params, 0, 0.0, float("inf"), 1.0)
    return BacktestResult(
        params=params,
        n_scored=n,
        accuracy=correct / n,
        log_loss=log_loss_sum / n,
        brier=brier_sum / n,
    )


# Default search space. Keep it modest so a grid search stays fast.
DEFAULT_GRID = {
    "k_factor": [16, 24, 32, 40, 48],
    "scale": [350, 400, 450],
    "provisional_k_mult": [1.0, 1.5, 2.0],
    "inactivity_regression_per_year": [0.0, 0.05, 0.10],
    "finish_bonus": [1.0, 1.15, 1.3],  # multiplier applied to KO/TKO & SUB
}


def _params_from_combo(base: MMAParams, combo: dict) -> MMAParams:
    methods = dict(base.method_multipliers)
    fb = combo.get("finish_bonus")
    if fb is not None:
        methods["KO/TKO"] = fb
        methods["SUB"] = fb
    return replace(
        base,
        k_factor=combo.get("k_factor", base.k_factor),
        scale=combo.get("scale", base.scale),
        provisional_k_mult=combo.get("provisional_k_mult", base.provisional_k_mult),
        inactivity_regression_per_year=combo.get(
            "inactivity_regression_per_year", base.inactivity_regression_per_year
        ),
        method_multipliers=methods,
    )


def grid_search(
    fights: list[Fight],
    grid: dict | None = None,
    *,
    warmup: int = 50,
    base: MMAParams | None = None,
    top_n: int = 10,
) -> list[BacktestResult]:
    """Search the grid and return the best configs ranked by log_loss."""
    grid = grid or DEFAULT_GRID
    base = base or MMAParams()
    keys = list(grid.keys())
    results: list[BacktestResult] = []
    for values in itertools.product(*(grid[k] for k in keys)):
        combo = dict(zip(keys, values))
        params = _params_from_combo(base, combo)
        results.append(evaluate(fights, params, warmup=warmup))

    results.sort(key=lambda r: (r.log_loss, r.brier))
    return results[:top_n]


if __name__ == "__main__":
    # CLI: python -m app.backtest [path_to_fights.csv]
    import sys
    from app.data.history import load_fights_csv

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_fights.csv"
    fights = load_fights_csv(path)
    warmup = min(15, max(0, len(fights) // 3))

    base = evaluate(fights, MMAParams(), warmup=warmup)
    print(f"Loaded {len(fights)} fights from {path}\n")
    print("Baseline (default params):")
    for k, v in base.summary().items():
        print(f"  {k}: {v}")

    print("\nGrid search (top 5 by log_loss):")
    for i, r in enumerate(grid_search(fights, warmup=warmup, top_n=5), 1):
        s = r.summary()
        print(
            f"  {i}. log_loss={s['log_loss']} acc={s['accuracy']} "
            f"k={s['k_factor']} scale={s['scale']} "
            f"prov_k={s['provisional_k_mult']} "
            f"inact={s['inactivity_regression_per_year']} "
            f"finish={s['method_multipliers']['KO/TKO']}"
        )
