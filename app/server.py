"""FastAPI server: rankings, matchup predictions, and value bets.

Serves a small PWA from /static and a JSON API under /api. Falls back to
sample data when ODDS_API_KEY is missing so it always runs.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.backtest import evaluate, grid_search
from app.data.history import load_fights_csv
from app.data.odds_api import OddsAPIError, get_matchups
from app.data.sample_mma import sample_matchups
from app.features import build_final_careers, load_attributes, matchup_diffs
from app.sports.mma import MMAParams, build_ledger, predict
from app.value import evaluate_matchup

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
# Prefer the real imported UFC history; fall back to the bundled sample.
REAL_CSV = DATA_DIR / "ufc_fights.csv"
SAMPLE_CSV = DATA_DIR / "sample_fights.csv"
FIGHTS_CSV = REAL_CSV if REAL_CSV.exists() else SAMPLE_CSV
PARAMS_JSON = DATA_DIR / "params.json"      # tuned Elo params, optional
BLENDER_JSON = DATA_DIR / "blender.json"    # Elo+features model, optional
TOTT_CSV = DATA_DIR / "ufc_fighter_tott.csv"
STATS_CSV = DATA_DIR / "ufc_fight_stats.csv"

app = FastAPI(title="Sports Elo — MMA value betting")


class State:
    """Loads fights, tuned params, and builds the current rating ledger."""

    def __init__(self) -> None:
        self.reload()

    def reload(self) -> None:
        self.params = self._load_params()
        self.fights = load_fights_csv(FIGHTS_CSV) if FIGHTS_CSV.exists() else []
        self.ledger = build_ledger(self.fights, self.params)
        # lowercase name -> canonical name, for matching odds-feed names
        self.name_index = {c.name.lower(): c.name for c in self.ledger.competitors.values()}
        # Feature layer (optional): attributes, career stats, trained blender.
        self.attrs = load_attributes(TOTT_CSV) if TOTT_CSV.exists() else {}
        self.careers = (
            build_final_careers(self.fights) if STATS_CSV.exists() else {}
        )
        self.blender = (
            json.loads(BLENDER_JSON.read_text()) if BLENDER_JSON.exists() else None
        )

    def blend(self, a: str, b: str, on_date: str | None = None) -> tuple[float, bool]:
        """Blended win prob for A. Falls back to raw Elo if no model/features.
        Returns (prob_a, used_blender)."""
        elo_p = self.ledger.win_probability(a, b)
        if not self.blender or not self.careers:
            return elo_p, False
        diffs = matchup_diffs(a, b, self.careers, self.attrs, on_date)
        logit = self.blender["intercept"]
        for coef, name in zip(self.blender["coef"], self.blender["feature_names"]):
            if name == "elo_prob":
                x = elo_p
            else:
                v = diffs.get(name)
                x = 0.0 if v is None else v
            logit += coef * x
        return 1.0 / (1.0 + math.exp(-logit)), True

    def _load_params(self) -> MMAParams:
        if PARAMS_JSON.exists():
            data = json.loads(PARAMS_JSON.read_text())
            base = MMAParams()
            mm = data.get("method_multipliers") or base.method_multipliers
            return MMAParams(
                base_rating=data.get("base_rating", base.base_rating),
                k_factor=data.get("k_factor", base.k_factor),
                scale=data.get("scale", base.scale),
                debut_rating=data.get("debut_rating", base.debut_rating),
                method_multipliers=mm,
                provisional_fights=data.get("provisional_fights", base.provisional_fights),
                provisional_k_mult=data.get("provisional_k_mult", base.provisional_k_mult),
                inactivity_regression_per_year=data.get(
                    "inactivity_regression_per_year", base.inactivity_regression_per_year
                ),
            )
        return MMAParams()

    def resolve(self, name: str) -> tuple[str, bool]:
        """Map an odds-feed fighter name to a known fighter. Returns
        (name_to_use, is_known)."""
        hit = self.name_index.get(name.strip().lower())
        return (hit, True) if hit else (name, False)


state = State()


@app.get("/api/status")
def status() -> dict:
    return {
        "live_odds": bool(os.environ.get("ODDS_API_KEY", "").strip()),
        "region": os.environ.get("ODDS_REGION", "us"),
        "fighters_rated": len(state.ledger.competitors),
        "fights_loaded": len(state.fights),
        "tuned_params_loaded": PARAMS_JSON.exists(),
        "blender_loaded": state.blender is not None,
    }


@app.get("/api/rankings")
def rankings(min_matches: int = 1, limit: int = 100) -> dict:
    board = state.ledger.leaderboard(min_matches=min_matches)[:limit]
    return {
        "count": len(board),
        "rankings": [
            {
                "rank": i + 1,
                "name": c.name,
                "rating": round(c.rating, 1),
                "matches": c.matches,
                "last_date": c.last_date,
            }
            for i, c in enumerate(board)
        ],
    }


@app.get("/api/predict")
def predict_matchup(a: str = Query(...), b: str = Query(...)) -> dict:
    name_a, known_a = state.resolve(a)
    name_b, known_b = state.resolve(b)
    out = predict(state.ledger, name_a, name_b)
    # Keep the raw Elo prob for reference, then overlay the blended prob.
    out["elo_prob_a"] = out["prob_a"]
    out["elo_prob_b"] = out["prob_b"]
    prob_a, blended = state.blend(name_a, name_b)
    out["prob_a"] = round(prob_a, 4)
    out["prob_b"] = round(1.0 - prob_a, 4)
    out["favorite"] = name_a if prob_a >= 0.5 else name_b
    out["blended"] = blended
    out["known_a"] = known_a
    out["known_b"] = known_b
    return out


@app.get("/api/value")
def value_bets(
    sport: str = "mma",
    min_edge: float = Query(0.0, description="minimum EV per unit, e.g. 0.05 = 5%"),
    kelly: float = Query(0.25, description="fraction of Kelly to recommend"),
) -> dict:
    try:
        matchups, remaining = get_matchups(sport=sport)
        source = "live"
    except OddsAPIError as e:
        matchups, remaining = sample_matchups(), None
        source = f"sample ({e})"

    results = []
    all_bets = []
    for m in matchups:
        if not (m.best_a and m.best_b):
            continue
        name_a, known_a = state.resolve(m.name_a)
        name_b, known_b = state.resolve(m.name_b)
        on_date = (m.commence_time or "")[:10] or None
        prob_a, blended = state.blend(name_a, name_b, on_date=on_date)
        bets = evaluate_matchup(
            m.name_a,
            m.name_b,
            prob_a,
            m.best_a.decimal_odds,
            m.best_b.decimal_odds,
            bookmaker=m.best_a.bookmaker,
            min_edge=min_edge,
            kelly_fraction_used=kelly,
        )
        all_bets.extend(b.to_dict() for b in bets)
        results.append(
            {
                "name_a": m.name_a,
                "name_b": m.name_b,
                "commence_time": m.commence_time,
                "model_prob_a": round(prob_a, 4),
                "elo_prob_a": round(state.ledger.win_probability(name_a, name_b), 4),
                "blended": blended,
                "odds_a": m.best_a.decimal_odds,
                "odds_b": m.best_b.decimal_odds,
                "known_a": known_a,
                "known_b": known_b,
                "value_bets": [b.to_dict() for b in bets],
            }
        )

    all_bets.sort(key=lambda b: b["edge_pct"], reverse=True)
    return {
        "source": source,
        "requests_remaining": remaining,
        "matchups": results,
        "best_value_bets": all_bets,
    }


@app.get("/api/backtest")
def backtest(grid: bool = False, warmup: int = 10) -> dict:
    if not state.fights:
        return JSONResponse({"error": "no fights loaded"}, status_code=400)
    base = evaluate(state.fights, state.params, warmup=warmup)
    out = {"baseline": base.summary()}
    if grid:
        out["top"] = [r.summary() for r in grid_search(state.fights, warmup=warmup, top_n=5)]
    return out


@app.post("/api/reload")
def reload_state() -> dict:
    state.reload()
    return {"reloaded": True, "fighters_rated": len(state.ledger.competitors)}


@app.get("/REPORT.md")
def report() -> FileResponse:
    """Serve the full storytelling report (renders natively on GitHub)."""
    return FileResponse(ROOT / "REPORT.md", media_type="text/markdown")


# Static PWA (mounted last so /api routes win).
app.mount("/", StaticFiles(directory=str(ROOT / "static"), html=True), name="static")
