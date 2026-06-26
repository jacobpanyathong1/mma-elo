"""Sport-agnostic Elo engine.

The math here knows nothing about MMA, soccer, or tennis. Sport-specific
behaviour (method-of-victory bonuses, inactivity decay, home advantage, ...)
lives in app/sports/*.py and feeds adjusted inputs into these functions.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def expected_score(rating_a: float, rating_b: float, scale: float = 400.0) -> float:
    """Probability that A beats B given their ratings.

    A 'scale' of 400 means: a 400-point lead implies ~10:1 expected odds.
    Returns a value in (0, 1); E(A) + E(B) == 1.
    """
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / scale))


@dataclass
class EloConfig:
    base_rating: float = 1500.0  # pool mean; inactivity regresses toward this
    k_factor: float = 32.0       # how fast ratings move per match
    scale: float = 400.0         # rating gap -> probability mapping
    debut_rating: float | None = None  # entry rating for new competitors
                                       # (defaults to base_rating if None)

    @property
    def entry_rating(self) -> float:
        return self.base_rating if self.debut_rating is None else self.debut_rating


@dataclass
class Competitor:
    name: str
    rating: float
    matches: int = 0
    last_date: str | None = None  # ISO date of most recent match (for decay)


@dataclass
class Ledger:
    """Holds current ratings for every competitor and applies updates."""
    config: EloConfig = field(default_factory=EloConfig)
    competitors: dict[str, Competitor] = field(default_factory=dict)

    def get(self, name: str) -> Competitor:
        c = self.competitors.get(name)
        if c is None:
            c = Competitor(name=name, rating=self.config.entry_rating)
            self.competitors[name] = c
        return c

    def rating(self, name: str) -> float:
        return self.get(name).rating

    def win_probability(self, a: str, b: str) -> float:
        return expected_score(self.rating(a), self.rating(b), self.config.scale)

    def apply(
        self,
        a: str,
        b: str,
        score_a: float,
        *,
        k: float | None = None,
        date: str | None = None,
    ) -> tuple[float, float]:
        """Update ratings after a match.

        score_a: 1.0 = A won, 0.0 = A lost, 0.5 = draw.
        k:       optional per-match K override (sport modules use this for
                 method-of-victory weighting).
        Returns the (delta_a, delta_b) rating changes that were applied.
        """
        ca, cb = self.get(a), self.get(b)
        k = self.config.k_factor if k is None else k

        exp_a = expected_score(ca.rating, cb.rating, self.config.scale)
        delta_a = k * (score_a - exp_a)

        ca.rating += delta_a
        cb.rating -= delta_a  # zero-sum: B's expected score is (1 - exp_a)
        ca.matches += 1
        cb.matches += 1
        if date:
            ca.last_date = cb.last_date = date
        return delta_a, -delta_a

    def leaderboard(self, min_matches: int = 1) -> list[Competitor]:
        ranked = [c for c in self.competitors.values() if c.matches >= min_matches]
        return sorted(ranked, key=lambda c: c.rating, reverse=True)
