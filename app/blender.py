"""Feature significance study + Elo-plus-features blender.

Answers two questions with numbers:
  1. Are the features correlated with / significant predictors of winning?
     -> univariate correlation, plus a multivariate logistic regression with
        Wald p-values (standardised coefficients = comparable effect sizes).
  2. Do they improve prediction beyond Elo alone?
     -> walk-forward ablation: Elo-only vs features-only vs Elo+features,
        scored on a held-out future split (log loss / Brier / accuracy / AUC).

The fitted blender (raw-feature logistic model) is saved to data/blender.json
for the server to produce calibrated probabilities.

Run:  python -m app.blender
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score

from app.data.history import load_fights_csv
from app.features import FEATURE_NAMES, Row, build_feature_rows

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "ufc_fights.csv"
MODEL_OUT = ROOT / "data" / "blender.json"
SPLIT_DATE = "2022-01-01"   # train < split, test >= split (walk-forward)
SEED = 42


def to_matrix(rows: list[Row]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Symmetrise (random perspective) + impute missing diffs with 0
    (= 'no known edge'). Returns X, y, dates."""
    rng = random.Random(SEED)
    X, y, dates = [], [], []
    for r in rows:
        flip = rng.random() < 0.5
        vec = []
        for name in FEATURE_NAMES:
            if name == "elo_prob":
                v = (1.0 - r.elo_prob) if flip else r.elo_prob
            else:
                d = r.diffs.get(name)
                d = 0.0 if d is None else d
                v = -d if flip else d
            vec.append(v)
        X.append(vec)
        y.append(0 if flip else 1)
        dates.append(r.date)
    return np.array(X, float), np.array(y, int), dates


def significance(X: np.ndarray, y: np.ndarray) -> None:
    """Univariate correlation + multivariate logistic coefs with p-values."""
    Xs = (X - X.mean(0)) / X.std(0)  # standardise -> comparable coefficients
    clf = LogisticRegression(penalty=None, max_iter=20000).fit(Xs, y)
    beta = np.concatenate([clf.intercept_, clf.coef_[0]])

    # Wald p-values from the logistic information matrix.
    Xd = np.column_stack([np.ones(len(Xs)), Xs])
    p = clf.predict_proba(Xs)[:, 1]
    W = p * (1 - p)
    cov = np.linalg.pinv(Xd.T * W @ Xd)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    pvals = 2 * norm.sf(np.abs(z))

    print(f"\nFEATURE SIGNIFICANCE  (n={len(y)}, standardised logistic regression)")
    print(f"  {'feature':<18}{'corr':>8}{'coef':>9}{'z':>8}{'p-value':>11}  sig")
    order = sorted(range(len(FEATURE_NAMES)), key=lambda i: -abs(z[i + 1]))
    for i in order:
        corr = np.corrcoef(X[:, i], y)[0, 1]
        pv = pvals[i + 1]
        stars = "***" if pv < 1e-3 else "**" if pv < 1e-2 else "*" if pv < 5e-2 else ""
        print(f"  {FEATURE_NAMES[i]:<18}{corr:>+8.3f}{clf.coef_[0][i]:>+9.3f}"
              f"{z[i + 1]:>+8.2f}{pv:>11.2e}  {stars}")
    print("  sig: *** p<.001  ** p<.01  * p<.05   (corr = univariate corr with win)")


def _score(name: str, y, p) -> None:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    print(f"  {name:<20} log_loss={log_loss(y, p):.4f}  "
          f"brier={brier_score_loss(y, p):.4f}  "
          f"acc={((p >= .5) == y).mean():.3f}  auc={roc_auc_score(y, p):.3f}")


def ablation(X, y, dates) -> None:
    dates = np.array(dates)
    tr, te = dates < SPLIT_DATE, dates >= SPLIT_DATE
    elo_i = FEATURE_NAMES.index("elo_prob")
    feat_i = [i for i in range(len(FEATURE_NAMES)) if i != elo_i]

    print(f"\nWALK-FORWARD ABLATION  (train<{SPLIT_DATE}: {tr.sum()} | "
          f"test: {te.sum()})")

    # Elo-only: use the Elo probability directly (no fitting).
    _score("elo-only", y[te], X[te, elo_i])

    # Features-only (no elo) and Elo+features, fit on train.
    for label, cols in [("features-only", feat_i), ("elo + features", list(range(len(FEATURE_NAMES))))]:
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(X[tr][:, cols], y[tr])
        _score(label, y[te], clf.predict_proba(X[te][:, cols])[:, 1])


def fit_and_save(X, y) -> None:
    """Train production blender on ALL data (raw features) and save."""
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(X, y)
    MODEL_OUT.write_text(json.dumps({
        "_note": "Elo+features logistic blender. logit = intercept + sum(coef*feature_diff); prob = sigmoid(logit). elo_prob is a probability; other features are A-minus-B diffs. Missing diffs imputed as 0.",
        "feature_names": FEATURE_NAMES,
        "intercept": float(clf.intercept_[0]),
        "coef": [float(c) for c in clf.coef_[0]],
    }, indent=2))
    print(f"\nSaved blender -> {MODEL_OUT}")


def main() -> None:
    rows = build_feature_rows(load_fights_csv(CSV))
    X, y, dates = to_matrix(rows)
    print(f"Built {len(y)} symmetrised training rows from {len(rows)} bouts.")
    significance(X, y)
    ablation(X, y, dates)
    fit_and_save(X, y)


if __name__ == "__main__":
    main()
