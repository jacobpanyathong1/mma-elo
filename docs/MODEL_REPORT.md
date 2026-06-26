# MMA Elo Prediction Model — Build Report & Analysis

**Project:** `~/sports-elo` · **Status:** validated predictor; market-tested

> **Positioning:** this is a **fight-outcome predictor & analysis model — NOT a beat-the-moneyline tool.** It is accurate (62.5% OOS), calibrated, and leak-free, but it does **not** beat the closing line (§10). Executive summary: [FINDINGS.md](FINDINGS.md) · interactive: `/dashboard.html`.

Goal: rate fighters with Elo, predict winners, and **understand what drives fight outcomes**. All metrics below are **walk-forward** on real data (train past → test future); log loss is the primary metric (coin flip = 0.693).

---

## 1. Build steps

| # | Step | Files |
|---|------|-------|
| 1 | Sport-agnostic Elo core | `app/elo.py` |
| 2 | MMA module (method weighting, inactivity, provisional K, debut rating) | `app/sports/mma.py` |
| 3 | Value engine (devig, EV, Kelly) | `app/value.py` |
| 4 | Live odds (The Odds API) + sample fallback | `app/data/odds_api.py` |
| 5 | Backtest + grid search | `app/backtest.py` |
| 6 | Server + PWA (`:8005`) | `app/server.py`, `static/` |
| 7 | Real-history importer (ufcstats mirror) | `app/data/import_ufcstats.py` |
| 8 | Diagnostics (accuracy-by-experience, calibration) | `app/analyze.py` |
| 9 | Tuning experiments | `app/experiments.py` |

---

## 2. Dataset

8,701 fights · 2,695 fighters · 1994–2026 · median career **4 fights** · 407 one-and-done fighters.

| Method | Share | | Era | Fights |
|---|---|---|---|---|
| Unanimous dec | 36% | | 1990s | 224 |
| KO/TKO | 33% | | 2000s | 1,041 |
| Submission | 19% | | 2010s | 4,196 |
| Split dec | 9% | | 2020s | 3,240 |
| Maj dec / Draw / NC / DQ | ~3% | | | |

**Decisiveness:** 52% of fights end in a finish (KO/TKO + SUB) — high-information results, which is why method-of-victory weighting matters. **Short careers** (median 4) mean per-fighter estimates are inherently noisy.

Sources: `ufc_fight_results.csv`, `ufc_event_details.csv` (used); `ufc_fighter_tott.csv` (height/reach/stance/DOB), `ufc_fight_stats.csv` (KD/sig-str/TD/control) — available, not yet used. Weight-cut & video data → not in dataset (see §6–7). Public ufcstats mirror; strip before any public push.

---

## 3. Model

Start 1500. Winner +Δ, loser −Δ, where Δ = K·(actual − expected); K is boosted for KO/SUB, cut for split decisions, boosted for new fighters (provisional), and ratings regress toward 1500 after layoffs. Rating gap → win prob via the logistic Elo curve (`scale` controls steepness). Replay all fights in date order → current ratings → predictions.

---

## 4. Baseline results & diagnostics

**Backtest (8,031 scored, warmup 500):** accuracy **60.5%**, log loss **0.6779**, Brier **0.2424**.

**4a. Accuracy by experience** (of the less-experienced fighter):

| Experience | Fights | Fav. accuracy |
|---|---|---|
| 0 (debut) | 2,179 | **69.3%** |
| 1–2 | 2,565 | 56.3% |
| 3–5 | 1,869 | 59.6% |
| 6–10 | 1,400 | 58.0% |
| 11+ | 511 | 58.9% |

Debuts are *most* predictable (veteran vs. a 1500 unknown). Hardest bucket: 1–2 fights.

**4b. Newcomer bias** (1,690 debutant-vs-established fights): debutants **win 40.1%**, model **predicts 48.4%** → **over-rated +8.3%**.

**4c. Calibration** — systematically **under-confident**:

| Model says | Actually wins | Gap |
|---|---|---|
| 52% | 59% | +7 |
| 57% | 62% | +5 |
| 62% | 68% | +6 |
| 67% | 74% | +7 |

Probabilities squeezed toward 50/50 → misses favorites and fabricates fake underdog "value" (the +500% edges).

---

## 5. Tuning experiments

Each row = full walk-forward. `debut_gap` = newcomer over-rating; `cal_gap` = worst calibration bin gap.

**5a. Sharpening (scale ↓ / K ↑)** — both lower log loss:

| Config | Acc | Log loss | debut_gap | cal_gap |
|---|---|---|---|---|
| scale=400 (base) | 60.8% | 0.6778 | +8.3% | 7.3% |
| scale=280 | 61.0% | **0.6747** | +7.6% | 7.5% |
| K=32 (base) | 60.8% | 0.6778 | +8.3% | 7.3% |
| K=48 | 61.0% | **0.6744** | +7.5% | 7.4% |

**K × scale grid** → best **K=48, scale=280 → log loss 0.6728, acc 61.1%**.

**5b. Debut-rating penalty** — fixes the bias but *costs* accuracy:

| Entry rating | Acc | Log loss | debut_gap |
|---|---|---|---|
| 1500 (base) | 60.8% | **0.6778** | +8.3% |
| 1450 | 59.8% | 0.6794 | +7.1% |
| 1400 | 58.8% | 0.6817 | +6.0% |
| 1350 | 58.0% | 0.6846 | +4.9% |

A flat penalty pushes *all* newcomers down — but some debutants are elite prospects, so net log loss worsens. **Rejected as a blunt fix.**

**5c. Baseline vs fixes:**

| Config | Acc | Log loss | debut_gap | cal_gap |
|---|---|---|---|---|
| baseline | 60.5% | 0.6778 | +8.3% | 7.3% |
| **sharpen (K48/s280)** | **61.1%** | **0.6728** | +7.5% | 5–7% |
| sharpen + debut=1400 | 59.2% | 0.6788 | +4.6% | 5.3% |

---

## 6. Decisions

1. **Adopt K=48, scale=280** (sharpening). Log loss 0.6778 → **0.6728**; saved to `data/params.json`, live in the app.
2. **Reject the flat debut penalty.** It fixes bias at the cost of accuracy → the newcomer correction moves to the **feature layer** (age, pre-UFC record, reach, market price), not a constant.
3. **Calibration is the binding constraint**, not accuracy. The blender in §7 will recalibrate directly.

---

## 7. Feature roadmap

Add only signal **beyond rating**; each feature must lower walk-forward log loss in a one-at-a-time ablation. **Integration: Elo rating stays the backbone; a logistic blender combines `[elo_prob, age_gap, reach_gap, grappling_diff, …]` → final calibrated prob** (fixes calibration + absorbs features).

| Feature | Source | Have? | Hypothesis |
|---|---|---|---|
| Experience / pre-UFC record | results / external | UFC ✅ / pre ❌ | reliability + debutant fix |
| Age | `tott` DOB | ✅ | decline past ~33 |
| Stance / style | `tott` + strike-position mix | ✅ | southpaw edge; striker vs grappler |
| KO power | `KD`, method | ✅ | variance → live underdog value |
| Takedowns / control | `TD`, `TD %`, CTRL | ✅ | wrestling controls outcomes |
| Sig. strike % / volume | `SIG.STR. %` | ✅ | predicts decisions |
| Reach / size | `tott` | ✅ | striking edge |
| **Weight cut** | weigh-in data | ❌ need source | missed weight → perf. drop |
| **Video technique labels** | footage + CV | ❌ future | technique signal stats miss |

**No-leakage rule:** a fight's own stats are *outcomes* — use **pre-fight rolling/career averages** only (age at fight date, experience before bout).

---

## 8. Feature significance & blender (MEASURED)

Built pre-fight, no-leakage features (`app/features.py`) and a logistic blender (`app/blender.py`) over 8,524 bouts. **Are the features significant / correlated with winning?** Yes — standardised multivariate logistic regression with Wald p-values:

| Feature (A−B diff) | corr w/ win | coef | z | p | sig |
|---|---|---|---|---|---|
| elo_prob | +0.20 | +0.41 | +13.7 | 7e-43 | *** |
| age | −0.16 | −0.30 | −11.9 | 1e-32 | *** |
| sig. strikes absorbed/fight | −0.07 | −0.28 | −7.7 | 1e-14 | *** |
| sig. strikes landed/fight | +0.05 | +0.24 | +6.8 | 1e-11 | *** |
| takedowns landed/fight | +0.10 | +0.23 | +6.2 | 5e-10 | *** |
| win_rate | +0.11 | −0.16 | −5.1 | 3e-07 | *** |
| **avg opponent Elo** (strength of schedule) | +0.03 | +0.12 | +4.5 | 7e-06 | *** |
| **southpaw_edge** (stance matchup) | +0.04 | +0.07 | +3.1 | .002 | ** |
| **bmi** (build for height) | −0.01 | +0.09 | +2.9 | .004 | ** suppressor |
| **distance_share** (striker style) | −0.03 | +0.10 | +2.7 | .007 | ** |
| sig_acc | +0.07 | +0.07 | +2.6 | .010 | * |
| reach | +0.06 | +0.07 | +2.4 | .018 | * |
| height | +0.05 | +0.08 | +2.3 | .025 | * |
| prime_proximity · kd · ground_share · age_x_winrate · control · experience · total_rounds · natural_weight · td_acc · rounds_vs_elite · win_streak · win_rate | small | — | \|z\|<2 | n.s. | |

Read: **age, strike defense (absorbed), striking volume, takedowns, opponent quality, southpaw edge, and distance striking each independently predict winning beyond Elo.** `win_rate` flips sign once Elo is in (collinear — Elo already encodes wins). KO power, height, accuracy, and control are not independently significant.

**Strength of schedule:** *quality* of opposition matters — **`avg_opp_elo` is significant (p=7e-6)** even after Elo and experience. But the raw count versions — `rounds_vs_elite` and `total_rounds` — are **not** independently significant (collinear with avg opponent quality + experience). So the signal is "*who* you fought," not "*how many* elite rounds." And raw `experience` (fight count) is **not** a positive signal once quality is accounted for — padding a record doesn't help.

**"Rising prime prospect" hypothesis (8-0 vs 17-3):** tested `win_streak` (momentum), `prime_proximity` (non-linear age peak ~29), and an `age_x_winrate` interaction. All three **correlate** with winning univariately (corr +0.10 / +0.11 / +0.06) — the intuition is directionally right. But **none is independently significant** in the multivariate model (p = 0.57 / 0.06 / 0.11): the effect is already absorbed by **Elo** (encodes the win streak), **age** (linear), and **avg_opp_elo** (whether the 8-0 came against anyone good). Ablation barely moves (0.6425 → 0.6419). Conclusion: **don't add extra weight — it would double-count.** Practical read on 8-0 vs 17-3: favour the prospect only if their `avg_opp_elo` is high; an undefeated record against weak opposition is *not* itself predictive, and the step-up is where padded prospects get exposed.

**Weight cut (tested, with a big caveat):** the dataset has **no weigh-in / hydration / missed-weight data**, so the *actual* cut cannot be measured here. Also, both fighters share a weight class, so any "size-for-division" measure cancels in a head-to-head diff. We tested the two proxies that *don't* cancel: `bmi` (height+weight) and `natural_weight` (career-typical class = moving up/down). `natural_weight` is **not significant** (p=0.34). `bmi` *is* significant in the multivariate model (p=0.004) but with **~zero univariate correlation** — a suppressor effect that, together with `height`, captures **body build (density-for-height), not weight cutting**. Net: the in-house data measures build, not cutting.

**Follow-up with real weigh-in data (`app/research_weighins.py`):** joined an external weigh-in dataset (MMAFighting scale weights, 2010–2017, 86% coverage of that era) and computed weigh-in vs. limit + missed-weight flags. Result: missing weight is **directional but not significant** — fighters who missed by >1 lb won **43.7%** vs **50.1%** for those who made weight, but with only **71 genuine misses** the effect is ~1 SE (missed_weight p=0.31, over_limit p=0.60, controlling for Elo). **Power note:** detecting a ~6 pp effect needs ~500 misses ≈ 19,000 bouts — more than all UFC history — so at a ~1.3% miss rate this feature likely *can't* reach significance from UFC data alone. Recommendation: don't build a weigh-in pipeline for prediction lift; if used, treat missed weight as a manual prior/override, or pool multiple orgs for power.

**Do features beat Elo? Walk-forward ablation (train <2022 · test 2,236 future bouts):**

| Model | Log loss | Brier | Acc | AUC |
|---|---|---|---|---|
| Elo only | 0.6664 | 0.237 | 59.1% | 0.628 |
| Features only (no Elo) | 0.6525 | 0.230 | 61.2% | 0.663 |
| **Elo + features** | **0.6413** | **0.225** | **62.6%** | **0.681** |

Adding features cuts log loss **0.6664 → 0.6413** and lifts accuracy **59% → 63%** on unseen fights — a real, material gain. Saved to `data/blender.json`; now serves probabilities in the app (predict + value). The negative `age` coefficient is also the *principled* newcomer fix (§6.2): young debutants aren't penalised, old ones are — unlike the rejected flat penalty.

---

## 9. Validation — accuracy & precision (`app/validate.py`)

Out-of-sample via **rolling-origin CV** (train < year, test == year, 2019–2026; **3,678 pooled held-out bouts**).

- **Calibration (A):** ECE **0.017**, MCE 0.055; Brier reliability **0.0007** (near-perfect), resolution 0.021. **Spiegelhalter Z = −0.70 (p=0.48)** and **Hosmer–Lemeshow X² = 8.1 (p=0.42)** both *fail to reject* calibration → probabilities are trustworthy. (The earlier Elo under-confidence is fixed by the logistic blend.)
- **Precision (B):** bootstrap 95% CIs — log loss 0.649 [0.641, 0.658], acc 0.616 [0.601, 0.631], AUC 0.664 [0.647, 0.681]. Rolling CV log loss **0.650 ± 0.014** (stable); performance *improves* recently (2025 AUC 0.709).
- **Discrimination (C):** AUC 0.664, precision 0.614, recall 0.627, F1 0.620.
- **Trust (E):** overfit gap ≈ 0 (−0.002); **label-shuffle permutation → log loss 0.692 ≈ ln 2**, confirming **no leakage**; key coefficients sign-stable and near-constant across 2020→2026 windows.

**Verdict:** accurate (calibrated, passes both goodness-of-fit tests), precise (tight CIs, low CV variance), not overfit or leaky. The only untested gap is **F (beat the market) + G (ROI)** — both need historical closing odds.

---

## 10. Market benchmark & ROI (F + G) — `app/roi_backtest.py`

Joined historical **closing odds** (cleaned_odds.csv, 4,464 fights Nov 2014–Dec 2023, jansen88/ufc-data) to our fights; **3,503 matched, strictly out-of-sample** (rolling origin, 2015–2023).

**F. Does the model beat the closing line? No.**

| | log loss | accuracy |
|---|---|---|
| our model | 0.6450 | 62.5% |
| devigged market | **0.6157** | **65.6%** |

Diebold–Mariano t = **+6.08, p<0.001** → the **closing line is significantly sharper** than the model.

**G. ROI at the closing line:** flat ROI +1.2%…+1.7% across edge thresholds, but **not statistically significant** (ROI t = 0.3–0.7, p ≈ 0.5–0.7) and quarter-Kelly max drawdown ≈ 100% (ruin). The small positive ROI is **noise, not edge**.

**Headline conclusion:** the model is an excellent *probability estimator* — calibrated, stable, leak-free (§9) — but has **no demonstrable betting edge at the closing line**. Sharp MMA markets are hard to beat, exactly as flagged at the start. Don't stake real money expecting profit at closing prices.

Where a soft edge *might* still live (untested, needs more data): **opening / early lines** before they sharpen (CLV vs opening odds), prop/method markets, or smaller promotions. Current real value = analysis, prediction, and flagging genuine model-vs-market disagreements to investigate.

---

## 11. Video tier (high ceiling, high cost)

Video captures *how* a fighter wins (footwork, defense, fatigue) — signal stats can't. Costs: UFC footage is copyrighted (private research OK, **no redistribution**); manual labeling is the bottleneck; full CV pipeline (pose + action recognition). **Efficient path:** (1) bootstrap labels by aligning existing per-round stats to clips (weak supervision); (2) prove structured features add lift first; (3) pilot ~20–50 fights, keep only if log loss drops.

---

## 12. Methodology

Walk-forward only · no outcome leakage (pre-fight aggregates) · one-feature-at-a-time ablation on **log loss/Brier** · recalibrate + re-check reliability after each change (`app/analyze.py`) · full validation suite (`app/validate.py`) · final gate = **ROI vs historical closing odds** (`app/roi_backtest.py`) — the only metric that pays.

---

## 13. Reproduce / next

```bash
python -m app.data.import_ufcstats   # refresh history
python -m app.experiments            # dataset stats + tuning sweeps
python -m app.analyze                # experience + calibration
python -m app.backtest               # baseline + grid
python -m app.blender                # feature significance + ablation + train blender
python -m app.validate               # calibration / CV / bootstrap / leakage suite
python -m app.research_weighins      # weigh-in / missed-weight significance probe
python -m app.roi_backtest           # market benchmark + ROI vs closing odds
uvicorn app.server:app --port 8005   # app (uses params.json + blender.json)
```

**Done:** ✅ tuned Elo (§5–6) · ✅ feature layer + blender (§8) · ✅ validation: calibrated, precise, no leakage (§9) · ✅ market benchmark + ROI backtest (§10).
**Verdict:** strong probability model, **no edge at the closing line.**
**Next (if pursuing an edge):** [ ] test vs **opening lines** (CLV) — needs opening-odds data · [ ] prop/method markets · [ ] smaller promotions. Otherwise the model stands as an analysis/prediction tool.
