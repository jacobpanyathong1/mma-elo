"""Client for The Odds API (https://the-odds-api.com), v4.

Free tier = 500 requests/month, so we keep calls cheap and report how many
requests remain (the API returns it in a response header).

Set ODDS_API_KEY in .env. Without a key, the server falls back to sample
data so you can develop offline -- see app/data/sample_mma.py.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import requests

BASE_URL = "https://api.the-odds-api.com/v4"

# The Odds API sport keys. MMA is the focus; the others are here so the same
# pipeline works for any sport later. Confirm/extend via list_sports().
SPORT_KEYS = {
    "mma": "mma_mixed_martial_arts",
    "boxing": "boxing_boxing",
    "soccer_epl": "soccer_epl",
    "nba": "basketball_nba",
    "nfl": "americanfootball_nfl",
}


class OddsAPIError(RuntimeError):
    pass


@dataclass
class Outcome:
    name: str
    decimal_odds: float
    bookmaker: str


@dataclass
class Matchup:
    """A two-way market with the BEST available price for each side."""
    event_id: str
    commence_time: str
    name_a: str
    name_b: str
    best_a: Outcome | None = None
    best_b: Outcome | None = None
    all_outcomes: list[Outcome] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "commence_time": self.commence_time,
            "name_a": self.name_a,
            "name_b": self.name_b,
            "best_a": vars(self.best_a) if self.best_a else None,
            "best_b": vars(self.best_b) if self.best_b else None,
        }


def _api_key() -> str:
    key = os.environ.get("ODDS_API_KEY", "").strip()
    if not key:
        raise OddsAPIError("ODDS_API_KEY not set")
    return key


def list_sports() -> list[dict]:
    """Return all in-season sports (handy to confirm the MMA sport key)."""
    r = requests.get(f"{BASE_URL}/sports", params={"apiKey": _api_key()}, timeout=20)
    if r.status_code != 200:
        raise OddsAPIError(f"{r.status_code}: {r.text[:200]}")
    return r.json()


def get_matchups(
    sport: str = "mma",
    region: str | None = None,
    markets: str = "h2h",
) -> tuple[list[Matchup], int | None]:
    """Fetch upcoming moneyline markets, collapsed to best price per side.

    Returns (matchups, requests_remaining). Raises OddsAPIError on failure.
    """
    sport_key = SPORT_KEYS.get(sport, sport)
    region = region or os.environ.get("ODDS_REGION", "us")
    params = {
        "apiKey": _api_key(),
        "regions": region,
        "markets": markets,
        "oddsFormat": "decimal",
    }
    r = requests.get(f"{BASE_URL}/sports/{sport_key}/odds", params=params, timeout=30)
    if r.status_code != 200:
        raise OddsAPIError(f"{r.status_code}: {r.text[:200]}")

    remaining = r.headers.get("x-requests-remaining")
    remaining = int(remaining) if remaining and remaining.isdigit() else None
    return _parse_events(r.json()), remaining


def _parse_events(events: list[dict]) -> list[Matchup]:
    matchups: list[Matchup] = []
    for ev in events:
        name_a = ev.get("home_team") or ""
        name_b = ev.get("away_team") or ""
        m = Matchup(
            event_id=ev.get("id", ""),
            commence_time=ev.get("commence_time", ""),
            name_a=name_a,
            name_b=name_b,
        )
        for book in ev.get("bookmakers", []):
            book_key = book.get("key", "?")
            for market in book.get("markets", []):
                if market.get("key") != "h2h":
                    continue
                for o in market.get("outcomes", []):
                    out = Outcome(
                        name=o.get("name", ""),
                        decimal_odds=float(o.get("price", 0) or 0),
                        bookmaker=book_key,
                    )
                    if out.decimal_odds <= 1.0:
                        continue
                    m.all_outcomes.append(out)
                    if out.name == name_a and (m.best_a is None or out.decimal_odds > m.best_a.decimal_odds):
                        m.best_a = out
                    elif out.name == name_b and (m.best_b is None or out.decimal_odds > m.best_b.decimal_odds):
                        m.best_b = out
        matchups.append(m)
    return matchups
