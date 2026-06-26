"""Turn Elo probabilities + bookmaker odds into betting decisions.

Key ideas:
  * Bookmaker odds imply a probability, but they're inflated by the 'vig'
    (the book's margin) so the two sides sum to >100%. We strip that out to
    get the market's true probability estimate.
  * A bet has positive expected value (+EV) when YOUR probability is higher
    than the price implies. Edge = your_prob * decimal_odds - 1.
  * Kelly tells you how much to stake to maximise long-run growth. Most
    bettors use a fraction of Kelly (e.g. 1/4) because Elo probs are noisy.
"""
from __future__ import annotations

from dataclasses import dataclass


def american_to_decimal(american: float) -> float:
    """+150 -> 2.50, -200 -> 1.50."""
    if american > 0:
        return 1.0 + american / 100.0
    return 1.0 + 100.0 / abs(american)


def decimal_to_american(dec: float) -> int:
    if dec >= 2.0:
        return round((dec - 1.0) * 100)
    return round(-100.0 / (dec - 1.0))


def implied_prob(decimal_odds: float) -> float:
    """Raw implied probability from decimal odds (still includes vig)."""
    return 1.0 / decimal_odds


def devig_two_way(dec_a: float, dec_b: float) -> tuple[float, float]:
    """Remove the book's margin from a two-outcome market (proportional).

    Returns the (fair_prob_a, fair_prob_b) that sum to 1.0.
    """
    raw_a, raw_b = implied_prob(dec_a), implied_prob(dec_b)
    total = raw_a + raw_b
    return raw_a / total, raw_b / total


def expected_value(prob: float, decimal_odds: float) -> float:
    """EV per 1 unit staked. 0.05 means +5% expected return per bet."""
    return prob * decimal_odds - 1.0


def kelly_fraction(prob: float, decimal_odds: float) -> float:
    """Full-Kelly stake as a fraction of bankroll. Clamped at 0 (no bet)."""
    b = decimal_odds - 1.0
    if b <= 0:
        return 0.0
    q = 1.0 - prob
    f = (b * prob - q) / b
    return max(0.0, f)


@dataclass
class ValueBet:
    selection: str
    opponent: str
    model_prob: float       # our Elo probability for `selection`
    decimal_odds: float     # best price available
    fair_prob: float        # market's devigged probability
    edge: float             # EV per unit staked
    kelly: float            # full-Kelly fraction of bankroll
    bookmaker: str | None = None

    @property
    def american_odds(self) -> int:
        return decimal_to_american(self.decimal_odds)

    def to_dict(self) -> dict:
        return {
            "selection": self.selection,
            "opponent": self.opponent,
            "model_prob": round(self.model_prob, 4),
            "fair_prob": round(self.fair_prob, 4),
            "decimal_odds": round(self.decimal_odds, 3),
            "american_odds": self.american_odds,
            "edge_pct": round(self.edge * 100, 2),
            "kelly_pct": round(self.kelly * 100, 2),
            "bookmaker": self.bookmaker,
        }


def evaluate_matchup(
    name_a: str,
    name_b: str,
    model_prob_a: float,
    dec_a: float,
    dec_b: float,
    *,
    bookmaker: str | None = None,
    min_edge: float = 0.0,
    kelly_fraction_used: float = 0.25,
) -> list[ValueBet]:
    """Compare our model to a two-way market and return any +EV side(s).

    `kelly_fraction_used` scales the recommended stake (default quarter-Kelly).
    Only sides with edge >= min_edge are returned.
    """
    fair_a, fair_b = devig_two_way(dec_a, dec_b)
    bets: list[ValueBet] = []
    for name, opp, mp, dec, fair in (
        (name_a, name_b, model_prob_a, dec_a, fair_a),
        (name_b, name_a, 1.0 - model_prob_a, dec_b, fair_b),
    ):
        edge = expected_value(mp, dec)
        if edge >= min_edge and edge > 0:
            bets.append(
                ValueBet(
                    selection=name,
                    opponent=opp,
                    model_prob=mp,
                    decimal_odds=dec,
                    fair_prob=fair,
                    edge=edge,
                    kelly=kelly_fraction(mp, dec) * kelly_fraction_used,
                    bookmaker=bookmaker,
                )
            )
    return sorted(bets, key=lambda v: v.edge, reverse=True)
