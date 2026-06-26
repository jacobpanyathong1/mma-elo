"""MMA-specific Elo configuration and adjustments.

These are the parameters you tune with the backtester. MMA's quirks vs. a
plain Elo system:

  * Method of victory matters. A first-round KO is stronger evidence than a
    split decision, so we scale the K-factor by how decisive the finish was.
  * Fighters fight rarely and take long layoffs. We optionally regress a
    rating toward the mean after inactivity (rust / lost form).
  * Provisional ratings: a fighter's first few bouts move their rating faster
    because we know little about them.
  * Draws and no-contests are rare but real.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.elo import EloConfig, Ledger

# Canonical method codes -> how decisive the result is, as a K multiplier.
# 1.0 is a "normal" win. >1 means stronger evidence, <1 means weaker.
DEFAULT_METHOD_MULTIPLIERS: dict[str, float] = {
    "KO/TKO": 1.20,   # clean finish by strikes
    "SUB": 1.20,      # submission finish
    "U-DEC": 1.00,    # unanimous decision
    "M-DEC": 0.90,    # majority decision
    "S-DEC": 0.80,    # split decision -- could've gone either way
    "DRAW": 1.00,     # scored 0.5 / 0.5, multiplier applies symmetrically
}

# Methods that should NOT move ratings at all.
NO_RATING_CHANGE = {"NC", "DQ", "OVERTURNED"}


@dataclass
class MMAParams:
    base_rating: float = 1500.0
    k_factor: float = 32.0
    scale: float = 400.0
    debut_rating: float | None = None  # entry rating for newcomers (below
                                       # base_rating to reflect debutant bias)
    method_multipliers: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_METHOD_MULTIPLIERS)
    )
    # Provisional period: first N fights use a boosted K so new fighters
    # settle quickly toward their true level.
    provisional_fights: int = 5
    provisional_k_mult: float = 1.5
    # Inactivity: each FULL year since last fight regresses rating toward
    # base by this fraction (0 disables). 0.10 == lose 10% of your edge/yr.
    inactivity_regression_per_year: float = 0.08

    def elo_config(self) -> EloConfig:
        return EloConfig(
            base_rating=self.base_rating,
            k_factor=self.k_factor,
            scale=self.scale,
            debut_rating=self.debut_rating,
        )


@dataclass
class Fight:
    """One bout. fighter_a is the winner unless method == DRAW.

    For draws, score is split; order of a/b doesn't matter.
    `date` is an ISO 'YYYY-MM-DD' string used for inactivity regression.
    """
    fighter_a: str
    fighter_b: str
    method: str = "U-DEC"
    date: str | None = None
    event: str | None = None
    weight_class: str | None = None


def normalize_method(raw: str | None) -> str:
    """Map messy source strings to our canonical codes."""
    if not raw:
        return "U-DEC"
    s = raw.strip().upper()
    if "NC" in s or "NO CONTEST" in s:
        return "NC"
    if s.startswith("DQ") or "DISQUALIF" in s:
        return "DQ"
    if "KO" in s or "TKO" in s:
        return "KO/TKO"
    if "SUB" in s:
        return "SUB"
    if "DRAW" in s:
        return "DRAW"
    if "SPLIT" in s or s == "S-DEC":
        return "S-DEC"
    if "MAJORITY" in s or s == "M-DEC":
        return "M-DEC"
    if "DEC" in s or "DECISION" in s:
        return "U-DEC"
    return "U-DEC"


def _years_between(a: str | None, b: str | None) -> float:
    if not a or not b:
        return 0.0
    from datetime import date

    try:
        d1 = date.fromisoformat(a)
        d2 = date.fromisoformat(b)
    except ValueError:
        return 0.0
    return max(0.0, (d2 - d1).days / 365.25)


def apply_fight(
    ledger: Ledger, f: Fight, params: MMAParams
) -> float | None:
    """Apply a single fight to the ledger, with MMA adjustments.

    Returns the pre-fight win probability for fighter_a (before the update),
    or None if the fight doesn't move ratings (NC/DQ). Used by both the
    ledger builder and the walk-forward backtester so the logic stays in one
    place.
    """
    method = normalize_method(f.method)
    if method in NO_RATING_CHANGE:
        return None

    ca, cb = ledger.get(f.fighter_a), ledger.get(f.fighter_b)

    # Inactivity regression toward base for each fighter (rust / lost form).
    if params.inactivity_regression_per_year and f.date:
        for c in (ca, cb):
            yrs = _years_between(c.last_date, f.date)
            if yrs > 0:
                frac = min(1.0, params.inactivity_regression_per_year * yrs)
                c.rating += (params.base_rating - c.rating) * frac

    pre_prob_a = ledger.win_probability(f.fighter_a, f.fighter_b)

    # Per-fight K: method weighting * provisional boost for new fighters.
    method_mult = params.method_multipliers.get(method, 1.0)
    prov_mult = 1.0
    if ca.matches < params.provisional_fights or cb.matches < params.provisional_fights:
        prov_mult = params.provisional_k_mult
    k = params.k_factor * method_mult * prov_mult

    score_a = 0.5 if method == "DRAW" else 1.0
    ledger.apply(f.fighter_a, f.fighter_b, score_a, k=k, date=f.date)
    return pre_prob_a


def build_ledger(fights: list[Fight], params: MMAParams | None = None) -> Ledger:
    """Replay fights in chronological order to produce current ratings."""
    params = params or MMAParams()
    ledger = Ledger(config=params.elo_config())
    for f in sorted(fights, key=lambda f: (f.date or "")):
        apply_fight(ledger, f, params)
    return ledger


def predict(ledger: Ledger, fighter_a: str, fighter_b: str) -> dict:
    """Return win probabilities and ratings for a hypothetical matchup."""
    p_a = ledger.win_probability(fighter_a, fighter_b)
    return {
        "fighter_a": fighter_a,
        "fighter_b": fighter_b,
        "rating_a": round(ledger.rating(fighter_a), 1),
        "rating_b": round(ledger.rating(fighter_b), 1),
        "prob_a": round(p_a, 4),
        "prob_b": round(1.0 - p_a, 4),
        "favorite": fighter_a if p_a >= 0.5 else fighter_b,
    }
