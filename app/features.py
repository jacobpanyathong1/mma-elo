"""Pre-fight feature extraction (NO LEAKAGE).

Every feature for a bout is computed from information available *before* that
bout only: a fighter's career averages up to (but excluding) the fight, their
age on the fight date, and static physicals (reach/height/stance). A fight's
own stats are outcomes of that fight and are never used to predict it.

Feature groups
  * physicals:        age, reach, height (A-minus-B)
  * stance matchup:   southpaw_edge (+1 if A southpaw vs orthodox B, -1 rev.)
  * career rates:     striking volume/accuracy, strikes absorbed, takedowns,
                      knockdowns, control time, distance/ground strike share
  * strength of sched: avg opponent Elo, career rounds, rounds vs elite (>=1600)

Output: one A-minus-B feature row per decided bout, plus the Elo model's
pre-fight win probability, with the actual winner as fighter_a. blender.py
symmetrises and imputes these.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from app.elo import Ledger
from app.sports.mma import Fight, MMAParams, apply_fight, normalize_method, NO_RATING_CHANGE

ROOT = Path(__file__).resolve().parent.parent
TOTT_CSV = ROOT / "data" / "ufc_fighter_tott.csv"
STATS_CSV = ROOT / "data" / "ufc_fight_stats.csv"

# Tuned Elo config (see data/params.json / MODEL_REPORT.md §6).
TUNED = MMAParams(k_factor=48.0, scale=280.0)
ELITE_ELO = 1600.0  # opponent rating that counts as "elite" for strength-of-schedule

STATIC_FEATURES = ["age", "reach", "height", "bmi"]
STANCE_FEATURES = ["southpaw_edge"]
# Non-linear / interaction terms ("rising prime prospect" hypothesis).
INTERACTION_FEATURES = ["prime_proximity", "age_x_winrate"]
STAT_FEATURES = [
    "experience", "win_rate", "win_streak", "sig_landed_pf", "sig_acc",
    "sig_absorbed_pf", "td_landed_pf", "td_acc", "kd_pf", "ctrl_sec_pf",
    "distance_share", "ground_share",            # strike position / style
    "avg_opp_elo", "rounds_vs_elite", "total_rounds",  # strength of schedule
    "natural_weight",                            # career-typical class (size / moving up-down)
]

# Standard UFC weight-class limits (lbs). Catch/open weight -> unknown.
def weight_limit(name: str | None) -> float | None:
    n = (name or "").lower()
    if "open" in n or "catch" in n:
        return None
    if "straw" in n:
        return 115.0
    if "fly" in n:
        return 125.0
    if "bantam" in n:
        return 135.0
    if "feather" in n:
        return 145.0
    if "light heavyweight" in n:
        return 205.0
    if "welter" in n:
        return 170.0
    if "middle" in n:
        return 185.0
    if "heavy" in n:
        return 265.0
    if "light" in n:
        return 155.0
    return None
FEATURE_NAMES = (
    ["elo_prob"] + STATIC_FEATURES + STANCE_FEATURES
    + INTERACTION_FEATURES + STAT_FEATURES
)


# ----------------------------- parsing helpers -----------------------------

def _parse_height(raw: str) -> float | None:
    m = re.match(r"(\d+)'\s*(\d+)", raw or "")
    return int(m.group(1)) * 12 + int(m.group(2)) if m else None


def _parse_reach(raw: str) -> float | None:
    m = re.match(r"(\d+)", (raw or "").replace('"', "").strip())
    return float(m.group(1)) if m else None


def _parse_weight(raw: str) -> float | None:
    m = re.match(r"(\d+)", (raw or "").strip())
    return float(m.group(1)) if m else None


def _parse_dob(raw: str) -> date | None:
    try:
        return datetime.strptime((raw or "").strip().strip('"'), "%b %d, %Y").date()
    except ValueError:
        return None


def _parse_of(raw: str) -> tuple[int, int]:
    """'9 of 20' -> (9, 20). Missing -> (0, 0)."""
    m = re.match(r"(\d+)\s+of\s+(\d+)", (raw or "").strip())
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def _parse_ctrl(raw: str) -> int:
    m = re.match(r"(\d+):(\d+)", (raw or "").strip())
    return int(m.group(1)) * 60 + int(m.group(2)) if m else 0


def stance_edge(sa: str | None, sb: str | None) -> float:
    """+1 if A southpaw vs orthodox B, -1 if reversed, else 0."""
    a, b = (sa or "").upper(), (sb or "").upper()
    if "SOUTHPAW" in a and "ORTHODOX" in b:
        return 1.0
    if "ORTHODOX" in a and "SOUTHPAW" in b:
        return -1.0
    return 0.0


# ----------------------------- loaders -----------------------------

@dataclass
class Attr:
    reach: float | None = None
    height: float | None = None
    weight: float | None = None
    stance: str | None = None
    dob: date | None = None


def load_attributes(path: Path = TOTT_CSV) -> dict[str, Attr]:
    out: dict[str, Attr] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("FIGHTER") or "").strip()
            if name:
                out[name] = Attr(
                    reach=_parse_reach(row.get("REACH", "")),
                    height=_parse_height(row.get("HEIGHT", "")),
                    weight=_parse_weight(row.get("WEIGHT", "")),
                    stance=(row.get("STANCE") or "").strip() or None,
                    dob=_parse_dob(row.get("DOB", "")),
                )
    return out


@dataclass
class FightStat:
    kd: int = 0
    sig_l: int = 0
    sig_a: int = 0
    td_l: int = 0
    td_a: int = 0
    ctrl: int = 0
    distance_l: int = 0
    ground_l: int = 0
    rounds: int = 0


def load_fight_stats(path: Path = STATS_CSV) -> dict[tuple[str, frozenset], dict[str, FightStat]]:
    """Aggregate per-round rows -> per (event, {fighters}) -> per fighter."""
    table: dict[tuple[str, frozenset], dict[str, FightStat]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            event = (row.get("EVENT") or "").strip()
            names = [p.strip() for p in (row.get("BOUT") or "").split(" vs. ")]
            fighter = (row.get("FIGHTER") or "").strip()
            if len(names) != 2 or not fighter:
                continue
            key = (event, frozenset(names))
            sl, sa = _parse_of(row.get("SIG.STR.", ""))
            tl, ta = _parse_of(row.get("TD", ""))
            dist_l, _ = _parse_of(row.get("DISTANCE", ""))
            grd_l, _ = _parse_of(row.get("GROUND", ""))
            fs = table.setdefault(key, {}).setdefault(fighter, FightStat())
            fs.kd += int(float(row.get("KD") or 0))
            fs.sig_l += sl
            fs.sig_a += sa
            fs.td_l += tl
            fs.td_a += ta
            fs.ctrl += _parse_ctrl(row.get("CTRL", ""))
            fs.distance_l += dist_l
            fs.ground_l += grd_l
            fs.rounds += 1
    return table


# ----------------------------- career accumulators -----------------------------

@dataclass
class Career:
    n: int = 0
    wins: int = 0
    streak: int = 0  # current consecutive wins entering the next fight
    sig_l: int = 0
    sig_a: int = 0
    sig_absorbed: int = 0
    td_l: int = 0
    td_a: int = 0
    kd: int = 0
    ctrl: int = 0
    distance_l: int = 0
    ground_l: int = 0
    total_rounds: int = 0
    opp_elo_sum: float = 0.0
    rounds_vs_elite: int = 0
    class_counts: dict[float, int] = field(default_factory=dict)

    def averages(self) -> dict[str, float | None] | None:
        if self.n == 0:
            return None
        natural = (
            max(self.class_counts, key=self.class_counts.get)
            if self.class_counts else None
        )
        return {
            "experience": float(self.n),
            "win_rate": self.wins / self.n,
            "win_streak": float(self.streak),
            "natural_weight": natural,
            "sig_landed_pf": self.sig_l / self.n,
            "sig_acc": self.sig_l / self.sig_a if self.sig_a else 0.0,
            "sig_absorbed_pf": self.sig_absorbed / self.n,
            "td_landed_pf": self.td_l / self.n,
            "td_acc": self.td_l / self.td_a if self.td_a else 0.0,
            "kd_pf": self.kd / self.n,
            "ctrl_sec_pf": self.ctrl / self.n,
            "distance_share": self.distance_l / self.sig_l if self.sig_l else 0.0,
            "ground_share": self.ground_l / self.sig_l if self.sig_l else 0.0,
            "avg_opp_elo": self.opp_elo_sum / self.n,
            "rounds_vs_elite": float(self.rounds_vs_elite),
            "total_rounds": float(self.total_rounds),
        }


def _update(c: Career, s: FightStat, opp_sig: int, won: bool, opp_elo: float,
            class_limit: float | None = None) -> None:
    c.n += 1
    c.wins += 1 if won else 0
    c.streak = c.streak + 1 if won else 0
    if class_limit is not None:
        c.class_counts[class_limit] = c.class_counts.get(class_limit, 0) + 1
    c.sig_l += s.sig_l
    c.sig_a += s.sig_a
    c.sig_absorbed += opp_sig
    c.td_l += s.td_l
    c.td_a += s.td_a
    c.kd += s.kd
    c.ctrl += s.ctrl
    c.distance_l += s.distance_l
    c.ground_l += s.ground_l
    c.total_rounds += s.rounds
    c.opp_elo_sum += opp_elo
    if opp_elo >= ELITE_ELO:
        c.rounds_vs_elite += s.rounds


def _age(dob: date | None, on: str | None) -> float | None:
    if not dob or not on:
        return None
    try:
        return (date.fromisoformat(on) - dob).days / 365.25
    except ValueError:
        return None


def _sub(x: float | None, y: float | None) -> float | None:
    return None if x is None or y is None else x - y


def _prime(age: float | None) -> float | None:
    """Closeness to prime age (~29); 0 at prime, negative away from it."""
    return None if age is None else -((age - 29.0) ** 2) / 100.0


def _bmi(at: "Attr") -> float | None:
    if not at.weight or not at.height:
        return None
    return 703.0 * at.weight / (at.height ** 2)


def _build_diffs(at_a, at_b, avg_a, avg_b, on_date) -> dict[str, float | None]:
    age_a, age_b = _age(at_a.dob, on_date), _age(at_b.dob, on_date)
    wr_a = avg_a["win_rate"] if avg_a else None
    wr_b = avg_b["win_rate"] if avg_b else None
    awr_a = None if age_a is None or wr_a is None else age_a * wr_a
    awr_b = None if age_b is None or wr_b is None else age_b * wr_b

    diffs: dict[str, float | None] = {
        "age": _sub(age_a, age_b),
        "reach": _sub(at_a.reach, at_b.reach),
        "height": _sub(at_a.height, at_b.height),
        "bmi": _sub(_bmi(at_a), _bmi(at_b)),
        "southpaw_edge": stance_edge(at_a.stance, at_b.stance),
        "prime_proximity": _sub(_prime(age_a), _prime(age_b)),
        "age_x_winrate": _sub(awr_a, awr_b),
    }
    for k in STAT_FEATURES:
        diffs[k] = _sub(avg_a[k] if avg_a else None, avg_b[k] if avg_b else None)
    return diffs


@dataclass
class Row:
    date: str
    elo_prob: float                 # pre-fight prob for the winner (fighter_a)
    diffs: dict[str, float | None]  # A-minus-B per feature (None if unknown)
    a: str = ""                     # winner name (for joining odds)
    b: str = ""                     # loser name


def _walk(fights, params, attrs, stats, collect_rows):
    """Single chronological pass: maintains an Elo ledger + per-fighter career
    accumulators (incl. opponent quality), optionally emitting training rows."""
    ledger = Ledger(config=params.elo_config())
    careers: dict[str, Career] = {}
    rows: list[Row] = []

    for f in sorted(fights, key=lambda x: (x.date or "")):
        a, b = f.fighter_a, f.fighter_b
        ca = careers.setdefault(a, Career())
        cb = careers.setdefault(b, Career())
        elo_a, elo_b = ledger.rating(a), ledger.rating(b)   # pre-fight ratings
        avg_a, avg_b = ca.averages(), cb.averages()
        at_a, at_b = attrs.get(a, Attr()), attrs.get(b, Attr())

        method = normalize_method(f.method)
        pre_prob = apply_fight(ledger, f, params)            # pre-fight prob for a

        if collect_rows and pre_prob is not None and method != "DRAW" \
                and method not in NO_RATING_CHANGE:
            rows.append(Row(f.date or "", pre_prob,
                            _build_diffs(at_a, at_b, avg_a, avg_b, f.date),
                            a, b))

        key = (f.event or "", frozenset({a, b}))
        pair = stats.get(key, {})
        sa, sb = pair.get(a, FightStat()), pair.get(b, FightStat())
        cl = weight_limit(f.weight_class)
        _update(ca, sa, opp_sig=sb.sig_l, won=method != "DRAW", opp_elo=elo_b, class_limit=cl)
        _update(cb, sb, opp_sig=sa.sig_l, won=False, opp_elo=elo_a, class_limit=cl)

    return rows, careers


def build_feature_rows(fights, params=TUNED, attrs=None, stats=None) -> list[Row]:
    attrs = attrs if attrs is not None else load_attributes()
    stats = stats if stats is not None else load_fight_stats()
    rows, _ = _walk(fights, params, attrs, stats, collect_rows=True)
    return rows


def build_final_careers(fights, stats=None, params=TUNED, attrs=None) -> dict[str, Career]:
    """Full-history career accumulators (for predicting UPCOMING fights)."""
    attrs = attrs if attrs is not None else load_attributes()
    stats = stats if stats is not None else load_fight_stats()
    _, careers = _walk(fights, params, attrs, stats, collect_rows=False)
    return careers


def matchup_diffs(a, b, careers, attrs, on_date=None) -> dict[str, float | None]:
    """A-minus-B feature diffs for an upcoming bout (excludes elo_prob, which
    the caller adds from the live ledger)."""
    avg_a = careers.get(a, Career()).averages()
    avg_b = careers.get(b, Career()).averages()
    return _build_diffs(attrs.get(a, Attr()), attrs.get(b, Attr()), avg_a, avg_b, on_date)
