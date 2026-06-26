"""Tuning experiments -> report-ready numbers.

Runs descriptive data stats, parameter sweeps, and the two proposed fixes
(debutant entry rating, probability sharpening) measured before/after on the
full real dataset. Pure walk-forward; no leakage.

Run:  python -m app.experiments
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace

from app.analyze import collect
from app.backtest import evaluate
from app.data.history import load_fights_csv
from app.sports.mma import MMAParams, normalize_method

EPS = 1e-12
CSV = "data/ufc_fights.csv"
WARMUP = 500


def _metrics(recs) -> tuple[float, float, float]:
    n = len(recs)
    acc = sum(1 for r in recs if r.prob_a >= 0.5) / n
    ll = sum(-math.log(min(1 - EPS, max(EPS, r.prob_a))) for r in recs) / n
    brier = sum((1 - r.prob_a) ** 2 for r in recs) / n
    return acc, ll, brier


def _debut_gap(recs) -> tuple[float, float, int]:
    one = [r for r in recs if (r.exp_a == 0) ^ (r.exp_b == 0)]
    actual = sum(1 for r in one if r.exp_a == 0) / len(one)
    model = sum((r.prob_a if r.exp_a == 0 else 1 - r.prob_a) for r in one) / len(one)
    return actual, model, len(one)


def _max_cal_gap(recs) -> float:
    """Largest predicted-vs-actual gap across favourite-prob bins."""
    bins = [(0.50, 0.55), (0.55, 0.60), (0.60, 0.65), (0.65, 0.70), (0.70, 1.01)]
    worst = 0.0
    for lo, hi in bins:
        sel = [(max(r.prob_a, 1 - r.prob_a), r.prob_a >= 0.5) for r in recs
               if lo <= max(r.prob_a, 1 - r.prob_a) < hi]
        if len(sel) < 30:
            continue
        pred = sum(p for p, _ in sel) / len(sel)
        act = sum(1 for _, w in sel if w) / len(sel)
        worst = max(worst, abs(act - pred))
    return worst


def describe(fights) -> None:
    print("## DATASET\n")
    methods = Counter(normalize_method(f.method) for f in fights)
    years = Counter((f.date or "----")[:4] for f in fights)
    fighters = Counter()
    for f in fights:
        fighters[f.fighter_a] += 1
        fighters[f.fighter_b] += 1
    careers = sorted(fighters.values())
    med = careers[len(careers) // 2]
    print(f"fights={len(fights)}  fighters={len(fighters)}  "
          f"median career={med} fights  one-and-done={sum(1 for v in careers if v == 1)}")
    total = sum(methods.values())
    print("method mix: " + "  ".join(
        f"{k}={v} ({v / total:.0%})" for k, v in methods.most_common()))
    decade = Counter()
    for y, c in years.items():
        if y.isdigit():
            decade[f"{y[:3]}0s"] += c
    print("by era: " + "  ".join(f"{k}={v}" for k, v in sorted(decade.items())))


def sweep(fights, label, variants: dict[str, MMAParams]) -> None:
    print(f"\n## {label}\n")
    print(f"{'config':<22}{'acc':>7}{'log_loss':>10}{'brier':>8}{'debut_gap':>11}{'cal_gap':>9}")
    for name, params in variants.items():
        recs = collect(fights, params)
        acc, ll, brier = _metrics(recs)
        actual, model, _ = _debut_gap(recs)
        cal = _max_cal_gap(recs)
        print(f"{name:<22}{acc:>6.1%}{ll:>10.4f}{brier:>8.4f}"
              f"{model - actual:>+10.1%}{cal:>9.1%}")


def main() -> None:
    fights = load_fights_csv(CSV)
    describe(fights)

    base = MMAParams()

    sweep(fights, "SCALE SWEEP (sharpening probabilities)", {
        f"scale={s}": replace(base, scale=s) for s in [280, 320, 360, 400]
    })

    sweep(fights, "K-FACTOR SWEEP", {
        f"k={k}": replace(base, k_factor=k) for k in [16, 24, 32, 40, 48]
    })

    sweep(fights, "DEBUT RATING SWEEP (newcomer fix)", {
        f"debut={d}": replace(base, debut_rating=d) for d in [1500, 1450, 1400, 1350]
    })

    sweep(fights, "BASELINE vs FIXES", {
        "baseline": base,
        "sharpen (recommended)": replace(base, k_factor=48, scale=280),
        "sharpen + debut=1400": replace(base, k_factor=48, scale=280, debut_rating=1400),
    })

    # Confirm the headline backtest metric with the same harness used elsewhere.
    print("\n## BACKTEST (evaluate(), warmup=500)\n")
    for name, p in {"baseline": base,
                    "sharpen": replace(base, k_factor=48, scale=280)}.items():
        r = evaluate(fights, p, warmup=WARMUP)
        print(f"{name:<10} n={r.n_scored} acc={r.accuracy:.3f} "
              f"log_loss={r.log_loss:.4f} brier={r.brier:.4f}")


if __name__ == "__main__":
    main()
