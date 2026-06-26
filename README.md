# 🥊 MMA Elo — Fight-Outcome Predictor & Analysis

![python](https://img.shields.io/badge/python-3.11-blue)
![model](https://img.shields.io/badge/model-Elo%20%2B%20logistic%20blender-orange)
![verdict](https://img.shields.io/badge/verdict-validated%20predictor%2C%20no%20market%20edge-red)

A hybrid **Elo + machine-learning** model that predicts MMA fights and analyzes *what actually drives wins*. A full, honest data-science case study: I set out to beat the betting market, built a genuinely strong predictor — and proved rigorously that it **doesn't** beat the closing line.

> ⚠️ A **fight predictor & analysis tool — not a beat-the-moneyline system.** Model estimates only. Not financial advice. Bet responsibly and legally.

## Key results at a glance

| Question | Answer |
|---|---|
| Predicts better than chance? | ✅ **62.5%** out-of-sample (vs 50% coin flip), proven real signal |
| Probabilities honest? | ✅ **Well calibrated** (ECE 0.017; passes 2 goodness-of-fit tests) |
| Beats the betting market? | ❌ **No** — closing line is sharper (65.6%, *p* < 0.001) |
| Live test (unseen White House card) | ✅ **5/7 correct**, incl. Gane over Pereira |

📖 **Read the full story (case study):** [REPORT.md](REPORT.md)
📊 **Findings summary:** [docs/FINDINGS.md](docs/FINDINGS.md) · 📄 **Technical report:** [docs/MODEL_REPORT.md](docs/MODEL_REPORT.md) · 🖥️ **Interactive dashboard:** run the app → `/dashboard.html`

## How it works

1. **Elo engine** (`app/elo.py`) — rates each fighter; a rating gap maps to a
   win probability.
2. **MMA tuning** (`app/sports/mma.py`) — adjusts for method of victory
   (a KO is stronger evidence than a split decision), inactivity/rust, and
   provisional ratings for new fighters.
3. **Value engine** (`app/value.py`) — converts odds to probability, removes
   the bookmaker's vig, computes edge (EV) and a Kelly stake.
4. **Data** (`app/data/`) — live odds from [The Odds API](https://the-odds-api.com),
   historical results from CSV. Falls back to sample data with no API key.
5. **Backtest/tuning** (`app/backtest.py`) — walk-forward test + grid search to
   finetune the MMA parameters (the "finetuning" part).
6. **Server + PWA** (`app/server.py`, `static/`) — phone-friendly UI on `:8005`.

## Setup

```bash
cd ~/sports-elo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your ODDS_API_KEY for live odds (optional)
```

## Run

```bash
source .venv/bin/activate
uvicorn app.server:app --reload --port 8005
# open http://localhost:8005
```

## Tune from the command line

```bash
python -m app.backtest data/sample_fights.csv
```

Save the winning config to `data/params.json` and the server will use it:

```json
{ "k_factor": 40, "scale": 400, "provisional_k_mult": 1.5,
  "inactivity_regression_per_year": 0.05,
  "method_multipliers": {"KO/TKO": 1.3, "SUB": 1.3, "U-DEC": 1.0,
                         "M-DEC": 0.9, "S-DEC": 0.8, "DRAW": 1.0} }
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/status` | data + live-odds status |
| `GET /api/rankings?min_matches=1` | Elo leaderboard |
| `GET /api/predict?a=NameA&b=NameB` | matchup win probabilities |
| `GET /api/value?min_edge=0.05&kelly=0.25` | upcoming markets + value bets |
| `GET /api/backtest?grid=true` | walk-forward metrics + grid search |
| `POST /api/reload` | reload fights/params from disk |

## Adding real data

- **History**: replace `data/sample_fights.csv` with full results
  (columns: `date,winner,loser,method,weight_class,event`). Public UFC
  datasets exist on Kaggle; `winner` must be the actual winner per row.
- **Live odds**: add `ODDS_API_KEY` to `.env`. Confirm the MMA sport key with
  `python -c "from app.data.odds_api import list_sports; print(list_sports())"`.

## Roadmap ideas

- ROI backtest against historical closing odds
- Method/round prediction (not just winner)
- Weight-class–aware ratings
- Closing-line-value tracking for placed bets
