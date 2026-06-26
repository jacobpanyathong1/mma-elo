# Can a Model Predict MMA Fights — and Beat the Odds?

### A data-science case study: building, validating, and stress-testing an Elo + machine-learning fight predictor

*MMA Elo project · `~/sports-elo` · Quick view: [`/dashboard.html`](static/dashboard.html) · Technical detail: [docs/MODEL_REPORT.md](docs/MODEL_REPORT.md)*

---

## TL;DR

I set out to build a sports-betting model that picks MMA winners and finds value against bookmaker odds. I ended up with something more honest and, I'd argue, more interesting: **a rigorously validated *predictor* that beats chance and human intuition, is well-calibrated — but does *not* beat the betting market.**

- **62.5%** accuracy on fights it never trained on (vs. 50% coin flip), proven to be real signal (not luck).
- **Well-calibrated**: a stated 65% really wins ~65%; passes two formal goodness-of-fit tests.
- **What drives wins:** age, striking defense & volume, takedowns, *quality* of past opponents, southpaw stance, reach. **What doesn't:** KO power, height, raw experience, momentum, and — surprisingly — weight cutting.
- **The market is sharper than the model** (p < 0.001), and a simulated betting ROI is statistically indistinguishable from zero. **No edge at the closing line.**
- Live-tested on the **UFC White House card (June 14, 2026)**: 5/7 correct, on fights it had never seen.

**Conclusion: this is a prediction & analysis tool, not a money printer — and that distinction is the whole point.**

---

## 1. The question

"Can you predict who wins a fight?" splits into two very different questions:

1. **Can a model predict winners better than chance / gut feel?**
2. **Can it predict them well enough to beat the betting market and make money?**

Most "sports betting AI" projects quietly conflate these. I wanted to answer both, separately and rigorously — and to *know* the answer rather than assume it. Mixed martial arts is a brutal test case: it's one of the highest-variance sports in the world. A single punch ends a fight. If prediction has a ceiling anywhere, it's here.

---

## 2. The data

The model is built on four real datasets plus a live feed:

| Dataset | What it provides | Size / span |
|---|---|---|
| **Fight results** (ufcstats.com mirror) | every UFC bout: fighters, winner, method, round, weight class | **8,701 fights**, 2,695 fighters, 1994–2026 |
| **Fighter "tale of the tape"** | height, **reach, stance, date of birth, weight** | 4,496 fighters |
| **Per-round fight stats** | knockdowns, **significant strikes (landed/attempted), takedowns, control time**, strike position (distance/clinch/ground) | 40,998 round-rows |
| **Historical closing odds** | decimal moneyline odds + outcome | **4,464 fights**, Nov 2014 – Dec 2023 |
| **Weigh-in weights** (probe only) | actual scale weight per fighter | 9,530 records, 2010–2017 |
| **Live odds** (The Odds API) | current moneyline by bookmaker | real-time |

The dependent variable (what we predict) is simply **who won**. Everything else is a candidate predictor.

---

## 3. How the data was acquired

A core principle: **automate acquisition so the whole pipeline is reproducible**, and stay on the right side of the law.

- **Fight results, tale-of-the-tape, per-round stats** come from a maintained public mirror of ufcstats.com. A small importer ([`app/data/import_ufcstats.py`](app/data/import_ufcstats.py)) downloads the raw CSVs and joins fight results to event dates. *Facts* (who won, strikes landed) aren't copyrightable, so this is clean to use.
- **Historical closing odds** come from a public GitHub dataset (jansen88/ufc-data) — 9 years of decimal moneyline closing lines with outcomes.
- **Live odds** come from [The Odds API](https://the-odds-api.com) (free tier, 500 requests/month) via [`app/data/odds_api.py`](app/data/odds_api.py).
- **Weigh-in data** (for a one-off significance probe) came from a 2018 community scrape of MMAFighting weigh-ins.

A note on legality, since this is a betting-adjacent project: **"publicly available" ≠ "free to use."** Factual sports data (results, stats, weights, odds) is generally usable; **video footage is copyrighted** and was deliberately excluded. Sites that block scraping (their terms forbid it) were not scraped — when one returned `403 Forbidden`, that was treated as a stop sign, not a challenge.

---

## 4. Data cleaning & feature engineering

This is where most of the real work lives — and where the most important discipline is enforced: **no data leakage.**

### Parsing & joining
- Fight methods were normalized to canonical codes (`KO/TKO`, `SUB`, `U-DEC`, `S-DEC`, `DRAW`, `NC`…).
- Bouts (`"Fighter A vs. Fighter B"`) were split into fighters; results joined to event **dates**; per-round stats aggregated to per-fight totals.
- Physicals parsed from messy strings: `5' 11"` → 71 inches, `66"` → 66, `Jul 13, 1978` → a date, `1:44` control time → 104 seconds.
- Datasets were joined across sources by **fighter + date proximity** and **fighter-pair sets**, which is robust to event-name mismatches.
- Malformed odds (negative or absurd decimal values) were bounded out to prevent garbage math.

### The no-leakage rule
A fight's own stats are *outcomes* of that fight — using them to predict it is cheating. So every feature is computed from **pre-fight information only**: a fighter's career averages *up to but excluding* the bout, their age *on the fight date*, their record *before* stepping in. The entire history is replayed in chronological order, snapshotting each fighter's state *before* applying each result.

### Features engineered (all as fighter-A-minus-fighter-B differences)
- **Physicals:** age, reach, height, BMI
- **Stance matchup:** southpaw-vs-orthodox edge
- **Striking:** significant strikes landed/fight, accuracy, **strikes absorbed/fight** (defense), distance vs. ground share (striker vs. grappler)
- **Grappling:** takedowns/fight, takedown accuracy, control time
- **Power:** knockdowns/fight
- **Strength of schedule:** average Elo of past opponents, career rounds, rounds vs. elite (≥1600) opponents
- **Form:** win rate, current win streak
- **Interactions:** non-linear "prime age," age × win-rate

---

## 5. The model

The model is a **hybrid**: an interpretable rating backbone plus a machine-learning layer that adds context.

### 5.1 Elo rating engine
Every fighter starts at 1500. After each bout the winner gains and the loser loses points, scaled by:
- a **K-factor** (how fast ratings move),
- a **method multiplier** (a knockout is stronger evidence than a split decision),
- a **provisional boost** for new fighters,
- **inactivity regression** toward the mean after long layoffs.

A rating gap maps to a win probability via the logistic Elo curve. This alone is a respectable predictor — and fully interpretable.

### 5.2 The feature blender
Elo only knows *results*. To add *context* (age, reach, fighting style, opponent quality), the Elo probability and all the engineered features are fed into a **logistic-regression "blender"** that outputs the final calibrated probability. Elo stays the backbone; the blender adjusts for everything the rating can't see.

This two-stage design buys two things at once: it **absorbs new features cleanly** and it **calibrates the probabilities** (logistic regression is fit directly to outcomes).

---

## 6. The analysis — what we learned

Every claim below is **walk-forward**: train on the past, test on the future. No peeking.

### 6.1 Tuning the rating
Grid-searching the Elo parameters showed the original settings were too timid — probabilities were squeezed toward 50/50. Sharpening them (higher K, narrower scale) cut log loss from **0.678 → 0.673**. A tempting "fix" — starting newcomers below 1500 to reflect their lower win rate — *was tested and rejected*: it cut the newcomer bias but hurt overall accuracy, because some debutants are elite prospects. The data overruled the intuition.

### 6.2 What actually predicts winning
A multivariate logistic regression with significance tests gave a clear verdict:

**Significant predictors** (beyond the rating itself):
- **Age** (younger wins) — the strongest non-rating signal
- **Strikes absorbed** (good defense wins)
- **Strikes landed** (volume)
- **Takedowns** (grappling control)
- **Average opponent quality** — *strength of schedule*: **who** you fought matters, not how many
- **Southpaw vs. orthodox** stance edge
- **Distance striking** (striker style), **reach**

**Tested but NOT predictive:** knockout power, height, raw fight count, win streak / momentum, control time, takedown accuracy, "prime age" and age×win-rate interactions, and **weight cutting**.

Several of these "negatives" are genuinely interesting:
- **Momentum is a myth, statistically.** A win streak doesn't predict the next win *once you account for rating* — the streak is already baked into the rating.
- **"Experience" means *who*, not *how many*.** Padding a record against weak opposition doesn't help; the average quality of your past opponents does.
- **Knockout power predicts *variance*, not *wins*.** Punchers create upsets; they don't win more often.
- **Weight cutting** is directional (fighters who miss weight win ~44% vs. 50%) but too **rare** (1.3% of fights) to ever reach statistical significance — a power calculation showed you'd need more missed-weight cases than exist in all of UFC history.

### 6.3 Does the feature layer help?
Yes, materially. On unseen fights:

| Model | Log loss | Accuracy | AUC |
|---|---|---|---|
| Elo only | 0.666 | 59.1% | 0.628 |
| Elo + features | **0.642** | **62.6%** | **0.681** |

### 6.4 Is it trustworthy? (validation)
A full validation suite ([`app/validate.py`](app/validate.py)) on 3,678 out-of-sample fights:
- **Calibration:** ECE 0.017; **Spiegelhalter (p=0.48)** and **Hosmer–Lemeshow (p=0.42)** goodness-of-fit tests *both pass*. The probabilities are honest.
- **Precision:** bootstrap 95% CIs are tight; rolling-origin cross-validation gives log loss **0.650 ± 0.014** — stable across years.
- **No overfitting:** train and test performance are essentially identical.
- **No leakage:** shuffling the outcome labels collapses performance to exactly chance (log loss 0.692 ≈ ln 2) — the proof that the model's signal is real.

---

## 7. The results

### 7.1 Better than chance — decisively
62.5% accuracy vs. a 50% coin flip, with the permutation test confirming it's real signal. The model also beats human gut-feel on the two things people are worst at: **consistency** and **calibration**.

### 7.2 Better than the market? **No.**
The decisive test. Against 3,503 fights with real **closing odds**:

| Forecast | Log loss | Accuracy |
|---|---|---|
| Our model | 0.645 | 62.5% |
| Devigged closing line | **0.616** | **65.6%** |

A Diebold–Mariano test puts the gap at **t = 6.08, p < 0.001** — the market is significantly sharper. A betting simulation produced a flat ROI of ~+1.5%, but it was **statistically indistinguishable from zero** (p ≈ 0.5) with near-total drawdown. **There is no demonstrable edge at the closing line.**

Why? The closing line isn't sharp because bookmakers run secret models — it's sharp because it **aggregates everyone**: every sharp bettor, injury report, camp rumor, and the flow of money itself. A single model can be good without out-aggregating that crowd.

### 7.3 The live test — UFC White House card
The model was deployed on **UFC Freedom 250 at the White House (June 14, 2026)** — a card that occurred *after* the training data cutoff, so genuinely unseen. **Result: 5 of 7 correct.** It correctly leaned Ciryl Gane over Alex Pereira (a coin-flip it called right), and nailed O'Malley, Nickal, Ruffy, and Hokit. Its misses were the Topuria main-event upset and a true 50/50.

---

## 8. Conclusions

1. **A model can predict MMA meaningfully better than chance** — and this one does, provably, with honest (calibrated) probabilities.
2. **It cannot beat the closing line.** Rigorously tested, the market wins. Anyone selling an MMA "beat the books" model should be met with this skepticism.
3. **There is a hard ceiling.** Even the sharpest signal in the sport — the closing line — only hits ~65.6%. MMA's variance is irreducible; no model or eye-test breaks it.
4. **The interesting output isn't picks, it's *understanding*:** what drives wins (age, defense, grappling, opponent quality) and what's folklore (momentum, KO power, raw experience, weight cuts).

This is a **prediction and analysis tool**, and framing it honestly as such — rather than as a betting system — is the most important result of the project.

---

## 9. Recommendations

**If the goal is understanding fights:** use it as-is. The feature significance and calibrated probabilities are genuinely informative.

**If the goal is a betting edge**, the closing line is the wrong battlefield. Three untested avenues are where soft edges actually live:
1. **Opening / early lines** — bet before sharp money corrects the price. (Needs opening-odds data; we only tested *closing*, the hardest bar.)
2. **Prop / method markets** — "does this fighter get finished?" Technique and defense matter there, markets are thinner, and we found defensive stats *are* predictive.
3. **Smaller promotions** with less efficient lines.

**For modeling improvements:** prune the non-significant features, add isotonic calibration, and (the real frontier) acquire **fight-video / technique data** — though with realistic expectations: vision helps most on gross mismatches (already captured) and least on the close elite fights that decide bets.

---

## 10. Limitations

- **High variance:** ~65% is the practical ceiling; single-fight outcomes are partly luck.
- **No video/technique data** (copyright + cost); no weigh-in/hydration data at scale.
- **Closing-line ROI only** — true closing-line value vs. *opening* lines is untested.
- **Name/date joins** across sources lose a few fights to mismatches.
- Built on **public factual data**; not for redistribution of third-party datasets.

---

## 11. Reproduce it

```bash
python -m app.data.import_ufcstats   # acquire + clean fight history
python -m app.experiments            # tuning sweeps
python -m app.blender                # feature significance + train blender
python -m app.validate               # calibration / CV / leakage suite
python -m app.roi_backtest           # market benchmark + ROI vs closing odds
uvicorn app.server:app --port 8005   # live app + dashboard
```

*Full technical write-up: [docs/MODEL_REPORT.md](docs/MODEL_REPORT.md) · Interactive findings: [`/dashboard.html`](static/dashboard.html)*

---

*Built as a learning project. Not financial advice. Bet responsibly and legally.*
