"""Research: is MISSED WEIGHT a significant predictor of losing?

Joins an external weigh-in dataset (actual scale weights, MMAFighting via the
Renaissanc3Man/MMA-Data repo, ~2010-2017) to our fight results, computes each
fighter's weigh-in weight vs. their division limit, and tests whether coming
in over / missing weight predicts the outcome -- controlling for Elo.

This is an exploration gate: if significant, it's worth sourcing current
weigh-in data and adding it as a real feature.

Run:  python -m app.research_weighins
"""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from app.data.history import load_fights_csv
from app.elo import Ledger
from app.features import TUNED, weight_limit
from app.sports.mma import apply_fight, normalize_method, NO_RATING_CHANGE

ROOT = Path(__file__).resolve().parent.parent
WEIGHINS = ROOT / "data" / "weighins_mmafighting.csv"
FIGHTS = ROOT / "data" / "ufc_fights.csv"
MISS_ALLOWANCE = 1.0  # UFC non-title fights allow 1 lb over the limit


def load_weighins() -> dict[str, list[tuple[date, float]]]:
    """fighter(lower) -> [(weigh_in_date, weight_lbs), ...]"""
    out: dict[str, list[tuple[date, float]]] = defaultdict(list)
    with WEIGHINS.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                d = date.fromisoformat((r.get("Date") or "").strip())
                w = float(r.get("Weight"))
            except (ValueError, TypeError):
                continue
            name = (r.get("Fighter") or "").strip().lower()
            if name:
                out[name].append((d, w))
    return out


def lookup(weigh, name: str, fight_date: str) -> float | None:
    """Weigh-in weight for `name` near `fight_date` (weigh-ins are ~1 day prior)."""
    try:
        fd = date.fromisoformat(fight_date)
    except ValueError:
        return None
    for d, w in weigh.get(name.lower(), []):
        if abs((d - fd).days) <= 2:
            return w
    return None


def wald(X: np.ndarray, y: np.ndarray, names: list[str]) -> None:
    Xs = (X - X.mean(0)) / X.std(0)
    clf = LogisticRegression(penalty=None, max_iter=20000).fit(Xs, y)
    beta = np.concatenate([clf.intercept_, clf.coef_[0]])
    Xd = np.column_stack([np.ones(len(Xs)), Xs])
    p = clf.predict_proba(Xs)[:, 1]
    cov = np.linalg.pinv(Xd.T * (p * (1 - p)) @ Xd)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    pv = 2 * norm.sf(np.abs(z))
    print(f"\n  {'feature':<16}{'coef':>9}{'z':>8}{'p-value':>11}  sig")
    for i, nm in enumerate(names):
        pp = pv[i + 1]
        stars = "***" if pp < 1e-3 else "**" if pp < 1e-2 else "*" if pp < 5e-2 else ""
        print(f"  {nm:<16}{clf.coef_[0][i]:>+9.3f}{z[i + 1]:>+8.2f}{pp:>11.2e}  {stars}")


def main() -> None:
    weigh = load_weighins()
    fights = load_fights_csv(FIGHTS)
    ledger = Ledger(config=TUNED.elo_config())

    rows = []            # (elo_prob_a, over_a, over_b, missed_a, missed_b)
    miss_outcomes = []   # (missed: bool, won: bool) per fighter-fight
    attempted = 0

    for f in sorted(fights, key=lambda x: (x.date or "")):
        method = normalize_method(f.method)
        pre = apply_fight(ledger, f, TUNED)
        if pre is None or method == "DRAW" or method in NO_RATING_CHANGE:
            continue
        limit = weight_limit(f.weight_class)
        if limit is None or not f.date:
            continue
        # Only count fights inside the weigh-in dataset's era as "attempted".
        if not ("2010" <= f.date[:4] <= "2017"):
            continue
        attempted += 1
        wa = lookup(weigh, f.fighter_a, f.date)
        wb = lookup(weigh, f.fighter_b, f.date)
        if wa is None or wb is None:
            continue
        over_a, over_b = wa - limit, wb - limit
        missed_a, missed_b = over_a > MISS_ALLOWANCE, over_b > MISS_ALLOWANCE
        rows.append((pre, over_a, over_b, missed_a, missed_b))
        miss_outcomes.append((missed_a, True))    # fighter_a won
        miss_outcomes.append((missed_b, False))   # fighter_b lost

    print(f"Weigh-in records: {sum(len(v) for v in weigh.values())} "
          f"for {len(weigh)} fighters")
    print(f"Fights in 2010-2017 with a known limit: {attempted}")
    print(f"Matched (both fighters' weigh-ins found): {len(rows)} "
          f"({len(rows) / attempted:.0%} coverage)")

    # --- Diagnostic: is the weigh-in data even capturing overages? ---
    overs = [o for _, oa, ob, _, _ in rows for o in (oa, ob)]
    overs_arr = np.array(overs)
    print("\nOVER-LIMIT DISTRIBUTION (weigh-in weight minus class limit, lbs)")
    print(f"  fighters at/under limit (<=0): {(overs_arr <= 0).mean():.0%}  "
          f"| >0: {(overs_arr > 0).mean():.0%}  >0.5: {(overs_arr > 0.5).mean():.0%}  "
          f">1: {(overs_arr > 1).mean():.0%}  >2: {(overs_arr > 2).mean():.0%}")
    print(f"  max over: {overs_arr.max():.1f} lbs  | "
          f"95th pct: {np.percentile(overs_arr, 95):.1f}  median: {np.median(overs_arr):.1f}")

    print("\nMISS-RATE SENSITIVITY (win rate of missers at each threshold)")
    for thr in (0.5, 1.0, 2.0):
        miss = [(o > thr, won) for (_, oa, ob, _, _), (a_won) in
                zip(rows, [True] * len(rows))
                for o, won in ((oa, True), (ob, False))]
        m = [w for over, w in miss if over]
        if m:
            print(f"  >{thr} lb: {len(m)} missers, win rate {sum(m) / len(m):.1%}")

    # --- Univariate: win rate of fighters who missed weight ---
    missers = [w for m, w in miss_outcomes if m]
    makers = [w for m, w in miss_outcomes if not m]
    n_miss = len(missers)
    print(f"\nFighter-fights: {len(miss_outcomes)} | missed weight: {n_miss} "
          f"({n_miss / len(miss_outcomes):.1%})")
    if missers:
        print(f"  win rate WHEN MISSING weight: {sum(missers) / len(missers):.1%}")
    print(f"  win rate when making weight:  {sum(makers) / len(makers):.1%}")

    # --- Multivariate: significant controlling for Elo? ---
    rng = random.Random(42)
    X, y = [], []
    for pre, oa, ob, ma, mb in rows:
        flip = rng.random() < 0.5
        X.append([
            (1 - pre) if flip else pre,
            (ob - oa) if flip else (oa - ob),       # over-limit diff
            (int(mb) - int(ma)) if flip else (int(ma) - int(mb)),  # missed diff
        ])
        y.append(0 if flip else 1)
    X, y = np.array(X, float), np.array(y, int)
    print("\nLOGISTIC REGRESSION (does over/missed predict winning, given Elo?)")
    wald(X, y, ["elo_prob", "over_limit", "missed_weight"])


if __name__ == "__main__":
    main()
