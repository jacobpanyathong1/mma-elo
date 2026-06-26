"""Diagnostic: how accurate is the model by fighter EXPERIENCE?

The worry: a debuting fighter has no history, so Elo parks them at the base
rating (1500 = average). This script walk-forwards through all fights and
breaks accuracy / log-loss out by how experienced the fighters were AT THE
TIME of each fight, plus a calibration check (does "70%" actually win 70%?).

Run:  python -m app.analyze [path_to_fights.csv]
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from app.elo import Ledger
from app.sports.mma import Fight, MMAParams, apply_fight, normalize_method, NO_RATING_CHANGE

EPS = 1e-12


@dataclass
class Record:
    exp_a: int          # winner's prior fights (in dataset) before this bout
    exp_b: int          # loser's prior fights before this bout
    prob_a: float       # model's pre-fight win prob for the winner


def collect(fights: list[Fight], params: MMAParams | None = None) -> list[Record]:
    """Walk forward, recording pre-fight experience + predicted prob.
    fighter_a is always the actual winner (draws/NC excluded)."""
    params = params or MMAParams()
    ledger = Ledger(config=params.elo_config())
    recs: list[Record] = []
    for f in sorted(fights, key=lambda f: (f.date or "")):
        method = normalize_method(f.method)
        if method in NO_RATING_CHANGE:
            continue
        exp_a = ledger.get(f.fighter_a).matches
        exp_b = ledger.get(f.fighter_b).matches
        pre_prob_a = apply_fight(ledger, f, params)
        if pre_prob_a is None or method == "DRAW":
            continue
        recs.append(Record(exp_a, exp_b, pre_prob_a))
    return recs


def _bucket(n: int) -> str:
    if n == 0:
        return "0 (debut)"
    if n <= 2:
        return "1-2"
    if n <= 5:
        return "3-5"
    if n <= 10:
        return "6-10"
    return "11+"


def _stats(recs: list[Record]) -> tuple[int, float, float]:
    if not recs:
        return 0, 0.0, 0.0
    n = len(recs)
    acc = sum(1 for r in recs if r.prob_a >= 0.5) / n
    ll = sum(-math.log(min(1 - EPS, max(EPS, r.prob_a))) for r in recs) / n
    return n, acc, ll


def by_experience(recs: list[Record]) -> None:
    """Bucket by the LESS experienced fighter in each bout."""
    order = ["0 (debut)", "1-2", "3-5", "6-10", "11+"]
    groups: dict[str, list[Record]] = {k: [] for k in order}
    for r in recs:
        groups[_bucket(min(r.exp_a, r.exp_b))].append(r)

    print("ACCURACY BY EXPERIENCE (of the less-experienced fighter)")
    print(f"  {'bucket':<12}{'fights':>8}{'fav_acc':>10}{'log_loss':>10}")
    for k in order:
        n, acc, ll = _stats(groups[k])
        if n:
            print(f"  {k:<12}{n:>8}{acc:>9.1%}{ll:>10.3f}")
    n, acc, ll = _stats(recs)
    print(f"  {'ALL':<12}{n:>8}{acc:>9.1%}{ll:>10.3f}")


def debutants(recs: list[Record]) -> None:
    """Fights where exactly one fighter is debuting (0 prior bouts)."""
    one_deb = [r for r in recs if (r.exp_a == 0) ^ (r.exp_b == 0)]
    if not one_deb:
        print("\nNo debut-vs-experienced fights found.")
        return
    # The debutant is the winner iff exp_a == 0 (winner is fighter_a).
    deb_wins = sum(1 for r in one_deb if r.exp_a == 0)
    actual = deb_wins / len(one_deb)
    # Model's predicted prob for the debutant in each such fight.
    model_prob = sum(
        (r.prob_a if r.exp_a == 0 else 1 - r.prob_a) for r in one_deb
    ) / len(one_deb)
    print("\nDEBUTANT vs EXPERIENCED  (one fighter making their dataset debut)")
    print(f"  fights:                       {len(one_deb)}")
    print(f"  debutant ACTUAL win rate:     {actual:.1%}")
    print(f"  model's AVG predicted prob:   {model_prob:.1%}")
    gap = model_prob - actual
    verdict = "OVER-rates" if gap > 0.02 else ("UNDER-rates" if gap < -0.02 else "well-calibrated for")
    print(f"  => model {verdict} debutants by {gap:+.1%}")


def calibration(recs: list[Record]) -> None:
    """Reliability: among picks the model gave ~X%, did ~X% actually win?"""
    bins = [(0.50, 0.55), (0.55, 0.60), (0.60, 0.65), (0.65, 0.70),
            (0.70, 0.75), (0.75, 0.80), (0.80, 0.90), (0.90, 1.01)]
    print("\nCALIBRATION (favourite side)")
    print(f"  {'predicted':<14}{'fights':>8}{'predicted':>11}{'actual':>9}")
    for lo, hi in bins:
        sel = []
        for r in recs:
            p_fav = r.prob_a if r.prob_a >= 0.5 else 1 - r.prob_a
            if lo <= p_fav < hi:
                sel.append((p_fav, r.prob_a >= 0.5))
        if not sel:
            continue
        n = len(sel)
        pred = sum(p for p, _ in sel) / n
        actual = sum(1 for _, w in sel if w) / n
        flag = "" if abs(pred - actual) < 0.04 else "  <-- off"
        print(f"  {f'{lo:.0%}-{hi:.0%}':<14}{n:>8}{pred:>10.1%}{actual:>9.1%}{flag}")


if __name__ == "__main__":
    import sys
    from app.data.history import load_fights_csv

    path = sys.argv[1] if len(sys.argv) > 1 else "data/ufc_fights.csv"
    fights = load_fights_csv(path)
    recs = collect(fights)
    print(f"Analyzed {len(recs)} decided fights from {path}\n")
    by_experience(recs)
    debutants(recs)
    calibration(recs)
