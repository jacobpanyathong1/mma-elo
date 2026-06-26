"""F + G: does the model beat the market, and does it make money?

Joins historical closing odds (cleaned_odds.csv, Nov 2014-Dec 2023) to our
fights and runs a strictly out-of-sample rolling-origin test:

  F. MARKET BENCHMARK -- model probability vs the devigged closing-line
     probability on the SAME fights (log loss / Brier), plus a Diebold-Mariano
     test of whether the difference is significant. Beating the closing line
     is the hard benchmark; the line is sharp.

  G. ROI / STAKING -- bet only when model edge >= threshold, settle at the
     closing price. Flat-stake ROI + quarter-Kelly bankroll simulation with
     drawdown. (True CLV needs opening vs closing lines; we only have closing,
     so this is ROI *at the closing line* -- the toughest bar to clear.)

Run:  python -m app.roi_backtest
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from app.blender import to_matrix
from app.data.history import load_fights_csv
from app.features import FEATURE_NAMES, build_feature_rows
from app.value import devig_two_way, kelly_fraction

EPS = 1e-12
ROOT = Path(__file__).resolve().parent.parent
ODDS_CSV = ROOT / "data" / "odds_history.csv"
FIGHTS_CSV = ROOT / "data" / "ufc_fights.csv"
FIRST_TEST, LAST_TEST = 2015, 2023   # years with both odds and trained model
KELLY_FRACTION = 0.25
START_BANKROLL = 100.0


def load_odds() -> dict[frozenset, list[tuple[date, dict]]]:
    """frozenset({fighter_lower}) -> [(date, {name_lower: decimal_odds}), ...]"""
    out: dict[frozenset, list[tuple[date, dict]]] = defaultdict(list)
    with ODDS_CSV.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            fav, dog = r["favourite"].strip(), r["underdog"].strip()
            try:
                d = date.fromisoformat(r["date"][:10])
                odds = {fav.lower(): float(r["favourite_odds"]),
                        dog.lower(): float(r["underdog_odds"])}
            except (ValueError, KeyError, TypeError):
                continue
            out[frozenset({fav.lower(), dog.lower()})].append((d, odds))
    return out


def match_odds(odds, a: str, b: str, fight_date: str):
    """Return (dec_a, dec_b) closing odds for this bout, or None."""
    try:
        fd = date.fromisoformat(fight_date)
    except ValueError:
        return None
    for d, o in odds.get(frozenset({a.lower(), b.lower()}), []):
        if abs((d - fd).days) <= 2:
            da, db = o.get(a.lower()), o.get(b.lower())
            if da and db and 1.0 < da < 100 and 1.0 < db < 100:
                return da, db
    return None


def winner_matrix(rows):
    """One winner-perspective vector per fight (no symmetrisation, impute 0)."""
    X = []
    for r in rows:
        v = []
        for n in FEATURE_NAMES:
            if n == "elo_prob":
                v.append(r.elo_prob)
            else:
                d = r.diffs.get(n)
                v.append(0.0 if d is None else d)
        X.append(v)
    return np.array(X, float)


def main():
    odds = load_odds()
    rows = build_feature_rows(load_fights_csv(FIGHTS_CSV))
    Xs, ys, dss = to_matrix(rows)              # symmetrised, for TRAINING
    Xw = winner_matrix(rows)                   # winner-perspective, for PREDICT
    yr = np.array([int(r.date[:4]) if r.date else 0 for r in rows])
    dss_yr = np.array([int(d[:4]) if d else 0 for d in dss])

    # Per matched fight: model prob (winner), market prob (winner), winner odds,
    # loser odds. Outcome is always "winner won" = 1.
    m_p, mkt_p, dec_w, dec_l = [], [], [], []
    for test_year in range(FIRST_TEST, LAST_TEST + 1):
        tr = dss_yr < test_year
        if tr.sum() < 500:
            continue
        clf = LogisticRegression(max_iter=5000, C=1.0).fit(Xs[tr], ys[tr])
        idx = np.where(yr == test_year)[0]
        for i in idx:
            r = rows[i]
            mo = match_odds(odds, r.a, r.b, r.date)
            if not mo:
                continue
            da, db = mo                         # a = winner, b = loser
            p = float(clf.predict_proba(Xw[i:i + 1])[:, 1][0])  # P(winner)
            fair_w, _ = devig_two_way(da, db)
            m_p.append(p); mkt_p.append(fair_w); dec_w.append(da); dec_l.append(db)

    m_p = np.array(m_p); mkt_p = np.array(mkt_p)
    dec_w = np.array(dec_w); dec_l = np.array(dec_l)
    n = len(m_p)
    print(f"Matched {n} fights with closing odds ({FIRST_TEST}-{LAST_TEST}, "
          f"out-of-sample).\n")

    # ---------- F. MARKET BENCHMARK ----------
    mc, kc = np.clip(m_p, EPS, 1 - EPS), np.clip(mkt_p, EPS, 1 - EPS)
    model_ll = -np.log(mc)                       # outcome = winner won = 1
    market_ll = -np.log(kc)
    print("F. MARKET BENCHMARK (outcome = winner; lower log loss better)")
    print(f"  model  log loss = {model_ll.mean():.4f}  brier = {np.mean((1-mc)**2):.4f}")
    print(f"  market log loss = {market_ll.mean():.4f}  brier = {np.mean((1-kc)**2):.4f}")
    print(f"  model accuracy = {(m_p>=.5).mean():.3f}  | "
          f"market accuracy = {(mkt_p>=.5).mean():.3f}")
    d = model_ll - market_ll                     # <0 means model beats market
    dm = d.mean() / (d.std(ddof=1) / math.sqrt(n))
    verdict = "model BEATS market" if d.mean() < 0 else "market beats model"
    print(f"  Diebold-Mariano: mean diff {d.mean():+.4f}, t={dm:+.2f}, "
          f"p={2*norm.sf(abs(dm)):.3f}  -> {verdict}"
          f"{' (significant)' if 2*norm.sf(abs(dm))<.05 else ' (not significant)'}")

    # ---------- G. ROI / STAKING ----------
    print("\nG. BETTING AT THE CLOSING LINE")
    print(f"  {'edge>=':>7}{'bets':>7}{'win%':>7}{'flatROI':>9}{'ROI t':>7}"
          f"{'p':>7}{'qK final':>10}{'qK maxDD':>9}")
    for thr in (0.00, 0.05, 0.10, 0.20):
        bankroll, peak, maxdd, wins = START_BANKROLL, START_BANKROLL, 0.0, 0
        pnl = []  # per-bet flat profit, for ROI significance
        for p, dw, dl in zip(m_p, dec_w, dec_l):
            cands = [(p * dw - 1, dw, True, p), ((1 - p) * dl - 1, dl, False, 1 - p)]
            edge, dec, won, prob = max(cands, key=lambda c: c[0])
            if edge < thr:
                continue
            wins += 1 if won else 0
            pnl.append((dec - 1) if won else -1.0)
            stake = bankroll * KELLY_FRACTION * kelly_fraction(prob, dec)
            bankroll += stake * (dec - 1) if won else -stake
            peak = max(peak, bankroll)
            maxdd = max(maxdd, (peak - bankroll) / peak)
        nb = len(pnl)
        if nb:
            a = np.array(pnl); roi = a.mean()
            t = roi / (a.std(ddof=1) / math.sqrt(nb))
            print(f"  {thr:>6.0%}{nb:>7}{wins/nb:>6.1%}{roi:>8.1%}{t:>+7.2f}"
                  f"{2*norm.sf(abs(t)):>7.2f}{bankroll:>10.1f}{maxdd:>8.0%}")
        else:
            print(f"  {thr:>6.0%}{0:>7}{'-':>7}{'-':>9}{'-':>7}{'-':>7}{'-':>10}{'-':>9}")
    print(f"\n  flat ROI = profit per 1u staked (ROI t/p test if it differs from 0); "
          f"qK = quarter-Kelly from {START_BANKROLL:.0f}u. A real edge needs ROI>0 "
          f"AND a significant t AND survivable drawdown.")


if __name__ == "__main__":
    main()
