# MMA Elo — Findings (Executive Summary)

**What this is:** a fight-outcome **predictor and analysis model**.
**What it is *not*:** a tool that beats the betting moneyline. We tested that directly and it doesn't — see §4.

*(Full technical detail in [MODEL_REPORT.md](MODEL_REPORT.md). Interactive version at `/dashboard.html`.)*

---

## 1. Does it predict better than chance? Yes.

Out-of-sample (3,503 fights, 2015–2023, never trained on):

| Forecast | Accuracy | Log loss |
|---|---|---|
| Coin flip | 50.0% | 0.693 |
| **Our model** | **62.5%** | **0.645** |
| Closing line (market) | 65.6% | 0.616 |

A label-shuffle permutation test collapses the model back to 0.693 — proving the 62.5% is **real signal, not noise**. It also beats gut-feel on *consistency* and *calibration*, which humans are bad at.

## 2. Are the probabilities honest? Yes — well calibrated.

ECE **0.017**, Brier reliability 0.0007; **Spiegelhalter (p=0.48)** and **Hosmer–Lemeshow (p=0.42)** goodness-of-fit tests both pass. A stated 65% really wins ~65%. No overfitting (train≈test) and no leakage.

## 3. What actually predicts winning

**Significant** (beyond the Elo rating itself): younger **age**, fewer **strikes absorbed** (defense), more **strikes landed** (volume), more **takedowns** (grappling), higher **average opponent quality** (strength of schedule — *who* you fought, not how many), **southpaw vs orthodox**, **distance striking**, **reach**.

**Tested but NOT predictive:** KO power, height, raw fight count, win streak/momentum, control time, takedown accuracy, prime-age & age×winrate interactions, natural weight class, and **weight cut / missed weight** (directional but too rare — 1.3% — to reach significance).

## 4. Does it make money? No.

Against historical **closing odds** (3,503 fights): the market is **significantly sharper** (log loss 0.616 vs 0.645; Diebold–Mariano p<0.001). Simulated ROI is ~+1.5% but **statistically indistinguishable from zero** (p≈0.5) with ruinous (~100%) drawdown. **No demonstrable betting edge at the closing line.** Expected — the closing line aggregates all public info, sharp money, and late news; one model can't out-aggregate it.

## 5. Live test — UFC White House card (UFC Freedom 250, June 14 2026)

The model never saw this card. **Result: 5/7 correct**, including correctly leaning Ciryl Gane over Alex Pereira; misses were the Topuria upset and a coin-flip.

## 6. The ceiling, and where an edge *might* still hide

MMA is extremely high-variance — one punch ends a fight — so even the sharpest signal (the closing line) caps at ~65.6%. No model or eye-test breaks that. We have no fight-video/technique data; it would mainly help on gross mismatches (already captured numerically), less on the close elite fights that decide bets.

Untested avenues for a genuine edge: **opening/early lines** (before sharp money corrects), **method/finish prop markets**, and **smaller promotions** with softer lines.

---

**Bottom line:** a rigorously validated *prediction and analysis* tool — accurate, calibrated, honest about its limits. Treat it as a lens for understanding fights, not a betting system.
