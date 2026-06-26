"""Offline sample data so the app runs with no ODDS_API_KEY.

Mirrors the shape returned by odds_api.get_matchups() so the rest of the
pipeline doesn't care whether data is live or sampled. Odds are illustrative
and deliberately include a few spots where the Elo model disagrees with the
market (i.e. value bets) so the UI has something to show.
"""
from __future__ import annotations

from app.data.odds_api import Matchup, Outcome


def sample_matchups() -> list[Matchup]:
    raw = [
        # (a, b, decimal_odds_a, decimal_odds_b)
        ("Dricus du Plessis", "Israel Adesanya", 1.80, 2.05),
        ("Islam Makhachev", "Justin Gaethje", 1.30, 3.70),
        ("Ilia Topuria", "Alexander Volkanovski", 1.45, 2.85),
        ("Sean Strickland", "Robert Whittaker", 2.20, 1.70),
        ("Alex Pereira", "Jared Cannonier", 1.25, 4.10),
    ]
    out = []
    for i, (a, b, da, db) in enumerate(raw):
        m = Matchup(
            event_id=f"sample-{i}",
            commence_time="2026-07-04T22:00:00Z",
            name_a=a,
            name_b=b,
            best_a=Outcome(a, da, "sample_book"),
            best_b=Outcome(b, db, "sample_book"),
        )
        m.all_outcomes = [m.best_a, m.best_b]
        out.append(m)
    return out
