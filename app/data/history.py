"""Load historical fight results to seed Elo ratings.

CSV format (header row required), one fight per row:

    date,winner,loser,method,weight_class,event
    2024-06-01,Fighter A,Fighter B,KO/TKO,Lightweight,UFC 300

For draws/no-contests set method to DRAW / NC; winner/loser order then
doesn't matter. `date` should be ISO (YYYY-MM-DD) for inactivity handling.
"""
from __future__ import annotations

import csv
from pathlib import Path

from app.sports.mma import Fight


def load_fights_csv(path: str | Path) -> list[Fight]:
    path = Path(path)
    fights: list[Fight] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            winner = (row.get("winner") or "").strip()
            loser = (row.get("loser") or "").strip()
            if not winner or not loser:
                continue
            fights.append(
                Fight(
                    fighter_a=winner,
                    fighter_b=loser,
                    method=(row.get("method") or "U-DEC").strip(),
                    date=(row.get("date") or "").strip() or None,
                    event=(row.get("event") or "").strip() or None,
                    weight_class=(row.get("weight_class") or "").strip() or None,
                )
            )
    return fights
