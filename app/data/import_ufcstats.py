"""Import real UFC fight history from the public ufcstats.com scrape.

Source: https://github.com/Greco1899/scrape_ufc_stats (CSV mirror of
ufcstats.com, refreshed regularly). We pull two files and join them:

  * ufc_fight_results.csv  -- one row per bout (EVENT, BOUT, OUTCOME, METHOD...)
  * ufc_event_details.csv  -- EVENT -> DATE (the bout file has no date)

Output: data/ufc_fights.csv in our schema:
    date,winner,loser,method,weight_class,event

Run:  python -m app.data.import_ufcstats
"""
from __future__ import annotations

import csv
import io
from datetime import datetime
from pathlib import Path

import requests

REPO = "https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats/main"
RESULTS_URL = f"{REPO}/ufc_fight_results.csv"
EVENTS_URL = f"{REPO}/ufc_event_details.csv"

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "data" / "ufc_fights.csv"


def _fetch_csv(url: str) -> list[dict]:
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return list(csv.DictReader(io.StringIO(r.text)))


def _parse_date(raw: str) -> str | None:
    raw = (raw or "").strip().strip('"')
    if not raw:
        return None
    try:
        return datetime.strptime(raw, "%B %d, %Y").date().isoformat()
    except ValueError:
        return None


def _split_bout(bout: str) -> tuple[str, str] | None:
    # Names are joined by " vs. ".
    parts = bout.split(" vs. ")
    if len(parts) != 2:
        return None
    a, b = parts[0].strip(), parts[1].strip()
    return (a, b) if a and b else None


def _clean_weightclass(wc: str) -> str:
    return (wc or "").replace(" Bout", "").strip()


def build(limit: int | None = None) -> int:
    print(f"Downloading fight results …")
    results = _fetch_csv(RESULTS_URL)
    print(f"Downloading event dates …")
    events = _fetch_csv(EVENTS_URL)

    # EVENT name -> ISO date. Names sometimes carry trailing spaces; normalise.
    date_by_event = {
        (e.get("EVENT") or "").strip(): _parse_date(e.get("DATE", ""))
        for e in events
    }

    rows: list[dict] = []
    skipped_no_date = skipped_bad = nc = draws = 0

    for row in results:
        event = (row.get("EVENT") or "").strip()
        date = date_by_event.get(event)
        if not date:
            skipped_no_date += 1
            continue

        fighters = _split_bout(row.get("BOUT") or "")
        if not fighters:
            skipped_bad += 1
            continue
        fa, fb = fighters

        # OUTCOME is fighter_a's result first, e.g. "W/L", "L/W", "D/D", "NC/NC".
        outcome = (row.get("OUTCOME") or "").strip().upper()
        first = outcome.split("/")[0] if "/" in outcome else outcome
        method = (row.get("METHOD") or "").strip()
        wc = _clean_weightclass(row.get("WEIGHTCLASS") or "")

        if first == "W":
            winner, loser = fa, fb
        elif first == "L":
            winner, loser = fb, fa
        elif first == "D":
            winner, loser, method, draws = fa, fb, "DRAW", draws + 1
        else:  # NC, blank, or anything unexpected -> no rating change
            nc += 1
            winner, loser, method = fa, fb, "NC"

        rows.append(
            {
                "date": date,
                "winner": winner,
                "loser": loser,
                "method": method,
                "weight_class": wc,
                "event": event,
            }
        )

    rows.sort(key=lambda r: r["date"])
    if limit:
        rows = rows[-limit:]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh, fieldnames=["date", "winner", "loser", "method", "weight_class", "event"]
        )
        w.writeheader()
        w.writerows(rows)

    print(
        f"\nWrote {len(rows)} fights -> {OUT}\n"
        f"  draws: {draws}  no-contest: {nc}\n"
        f"  skipped (no date): {skipped_no_date}  skipped (bad bout): {skipped_bad}\n"
        f"  date range: {rows[0]['date']} … {rows[-1]['date']}"
    )
    return len(rows)


if __name__ == "__main__":
    build()
