"""Validation suite: accuracy & precision tests for the Elo+features model.

All predictions are genuinely out-of-sample: an expanding-window (rolling
origin) scheme trains on every year before a test year and predicts that
year, pooling the held-out predictions for calibration/discrimination.

Covers:
  A. Calibration  -- ECE/MCE, Brier (Murphy) decomposition, Spiegelhalter Z,
                     Hosmer-Lemeshow goodness-of-fit, reliability table
  B. Precision    -- bootstrap CIs on log loss/acc/AUC; per-fold CV variance
  C. Discrimination -- AUC, confusion matrix -> precision/recall/F1
  E. Trust        -- in-sample vs OOS gap (overfit), label-shuffle permutation
                     test (leakage), coefficient stability across windows

Not here (needs historical closing odds): F. market benchmark, G. ROI.

Run:  python -m app.validate
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score, log_loss, precision_score, recall_score, roc_auc_score,
)

from app.blender import to_matrix
from app.data.history import load_fights_csv
from app.features import FEATURE_NAMES, build_feature_rows

EPS = 1e-12
ROOT_CSV = "data/ufc_fights.csv"


def _fit(Xtr, ytr):
    return LogisticRegression(max_iter=5000, C=1.0).fit(Xtr, ytr)


def rolling_origin(X, y, dates, first_test=2019, last_test=2026):
    """Expanding window: train < yr, test == yr. Returns pooled OOS preds +
    per-fold metrics (incl. train log loss for the overfit gap)."""
    yr = np.array([int(d[:4]) if d else 0 for d in dates])
    p_pool, y_pool, folds = [], [], []
    for test_year in range(first_test, last_test + 1):
        tr, te = yr < test_year, yr == test_year
        if tr.sum() < 500 or te.sum() < 50:
            continue
        clf = _fit(X[tr], y[tr])
        ptr = np.clip(clf.predict_proba(X[tr])[:, 1], EPS, 1 - EPS)
        pte = np.clip(clf.predict_proba(X[te])[:, 1], EPS, 1 - EPS)
        p_pool.append(pte)
        y_pool.append(y[te])
        folds.append({
            "year": test_year, "n": int(te.sum()),
            "train_ll": log_loss(y[tr], ptr), "test_ll": log_loss(y[te], pte),
            "acc": float(((pte >= .5) == y[te]).mean()),
            "auc": roc_auc_score(y[te], pte),
        })
    return np.concatenate(p_pool), np.concatenate(y_pool), folds


# ----------------------------- A. calibration -----------------------------

def calibration(p, y):
    N, obar = len(y), y.mean()
    edges = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
    ece = mce = rel = res = 0.0
    print("\nA. CALIBRATION")
    print(f"  {'bucket':<12}{'n':>6}{'pred':>8}{'actual':>8}{'gap':>7}")
    for k in range(10):
        m = idx == k
        if not m.any():
            continue
        nk, pbar, obark = m.sum(), p[m].mean(), y[m].mean()
        gap = abs(pbar - obark)
        ece += nk * gap
        if nk >= 20:  # ignore tiny bins so MCE isn't a single-sample artifact
            mce = max(mce, gap)
        rel += nk * (pbar - obark) ** 2; res += nk * (obark - obar) ** 2
        print(f"  {f'{edges[k]:.1f}-{edges[k+1]:.1f}':<12}{nk:>6}"
              f"{pbar:>8.3f}{obark:>8.3f}{gap:>7.3f}")
    ece /= N; rel /= N; res /= N; unc = obar * (1 - obar)
    # Spiegelhalter Z
    z = np.sum((y - p) * (1 - 2 * p)) / np.sqrt(np.sum((1 - 2 * p) ** 2 * p * (1 - p)))
    # Hosmer-Lemeshow (deciles of risk, equal-count)
    order = np.argsort(p); hl = 0.0
    for grp in np.array_split(order, 10):
        E, n = p[grp].sum(), len(grp)
        if 0 < E < n:
            hl += (y[grp].sum() - E) ** 2 / (E * (1 - E / n))
    print(f"\n  ECE={ece:.4f}  MCE={mce:.4f}   (lower = better calibrated)")
    print(f"  Brier decomp: reliability={rel:.4f} (low good) "
          f"resolution={res:.4f} (high good) uncertainty={unc:.4f}")
    print(f"  Spiegelhalter Z={z:+.2f} (p={2*norm.sf(abs(z)):.3f}; >.05 = calibrated)")
    print(f"  Hosmer-Lemeshow X2={hl:.1f} (p={chi2.sf(hl, 8):.3f}; >.05 = good fit)")


# ----------------------------- B. precision -----------------------------

def bootstrap(p, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ll, acc, auc = [], [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        ll.append(log_loss(y[i], p[i]))
        acc.append(((p[i] >= .5) == y[i]).mean())
        auc.append(roc_auc_score(y[i], p[i]))
    def ci(a):
        return np.percentile(a, 2.5), np.mean(a), np.percentile(a, 97.5)
    print(f"\nB1. BOOTSTRAP 95% CIs (pooled OOS, n={len(y)}, {n} resamples)")
    for name, a in [("log_loss", ll), ("accuracy", acc), ("auc", auc)]:
        lo, mid, hi = ci(a)
        print(f"  {name:<10} {mid:.4f}  [{lo:.4f}, {hi:.4f}]")


def cv_variance(folds):
    print("\nB2. ROLLING-ORIGIN CV (per-year out-of-sample)")
    print(f"  {'year':>6}{'n':>6}{'log_loss':>10}{'acc':>8}{'auc':>8}")
    for f in folds:
        print(f"  {f['year']:>6}{f['n']:>6}{f['test_ll']:>10.4f}"
              f"{f['acc']:>8.3f}{f['auc']:>8.3f}")
    ll = np.array([f["test_ll"] for f in folds])
    auc = np.array([f["auc"] for f in folds])
    print(f"  mean log_loss {ll.mean():.4f} ± {ll.std():.4f} | "
          f"mean auc {auc.mean():.3f} ± {auc.std():.3f}")


# ----------------------------- C. discrimination -----------------------------

def discrimination(p, y):
    pred = (p >= .5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    print("\nC. DISCRIMINATION (threshold 0.5, pooled OOS)")
    print(f"  AUC={roc_auc_score(y, p):.3f}  acc={(pred == y).mean():.3f}")
    print(f"  confusion: TP={tp} FP={fp} TN={tn} FN={fn}")
    print(f"  precision={precision_score(y, pred):.3f}  "
          f"recall={recall_score(y, pred):.3f}  F1={f1_score(y, pred):.3f}")


# ----------------------------- E. trust -----------------------------

def overfit_gap(folds):
    g = np.array([f["test_ll"] - f["train_ll"] for f in folds])
    print("\nE1. OVERFIT GAP (test log loss - train log loss, per fold)")
    print(f"  mean gap {g.mean():+.4f}  (near 0 = not overfit; large + = overfit)")


def permutation_test(X, y, dates, split=2022, shuffles=5, seed=0):
    yr = np.array([int(d[:4]) if d else 0 for d in dates])
    tr, te = yr < split, yr >= split
    real = log_loss(y[te], np.clip(_fit(X[tr], y[tr]).predict_proba(X[te])[:, 1], EPS, 1 - EPS))
    rng = np.random.default_rng(seed)
    perm = []
    for _ in range(shuffles):
        ysh = y[tr].copy(); rng.shuffle(ysh)
        perm.append(log_loss(y[te], np.clip(_fit(X[tr], ysh).predict_proba(X[te])[:, 1], EPS, 1 - EPS)))
    print("\nE2. PERMUTATION / LEAKAGE TEST (train<2022 -> test>=2022)")
    print(f"  real model log_loss     {real:.4f}")
    print(f"  shuffled-label log_loss {np.mean(perm):.4f}  (must be ~0.693; "
          f"lower would signal leakage)")


def coef_stability(X, y, dates):
    yr = np.array([int(d[:4]) if d else 0 for d in dates])
    watch = ["elo_prob", "age", "sig_absorbed_pf", "td_landed_pf", "avg_opp_elo"]
    cols = [FEATURE_NAMES.index(w) for w in watch]
    windows = [2020, 2022, 2024, 2026]
    coefs = {w: [] for w in watch}
    for end in windows:
        tr = yr < end
        Xs = (X[tr] - X[tr].mean(0)) / X[tr].std(0)
        clf = _fit(Xs, y[tr])
        for w, c in zip(watch, cols):
            coefs[w].append(clf.coef_[0][c])
    print("\nE3. COEFFICIENT STABILITY (standardised, across training windows)")
    print(f"  {'feature':<16}" + "".join(f"<{e}".rjust(9) for e in windows) + "    sign-stable")
    for w in watch:
        vals = coefs[w]
        stable = "yes" if len({v > 0 for v in vals}) == 1 else "NO"
        print(f"  {w:<16}" + "".join(f"{v:>+9.2f}" for v in vals) + f"    {stable}")


def main():
    rows = build_feature_rows(load_fights_csv(ROOT_CSV))
    X, y, dates = to_matrix(rows)
    p, yo, folds = rolling_origin(X, y, dates)
    print(f"Validation on {len(yo)} pooled out-of-sample bouts "
          f"({len(folds)} yearly folds, 2019+).")
    calibration(p, yo)
    bootstrap(p, yo)
    cv_variance(folds)
    discrimination(p, yo)
    overfit_gap(folds)
    permutation_test(X, y, dates)
    coef_stability(X, y, dates)


if __name__ == "__main__":
    main()
