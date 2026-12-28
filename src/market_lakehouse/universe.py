"""Point-in-time S&P 500 membership: who was in the index on a given day, dead or alive.

The live watchlist was picked today, so a backtest on it knows the winners in advance.
This module rebuilds the index as it stood on each day instead, including companies that
were later acquired, dropped or went bankrupt.

Source: github.com/fja05680/sp500 (MIT), pinned to one commit so a rerun sees the same
history. Its change list says when each ticker joined or left, and which changes are only
a new symbol for the same company (FB -> META), so one company stays one `Member`.
"""

from __future__ import annotations

import csv
import io
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from .http import Client

COMMIT = "f4ded53582bf937f7c002fb0f27640603f8c841e"
BASE = "https://raw.githubusercontent.com/fja05680/sp500/{ref}/inputs"
LATEST = "HEAD"             # today's members, for live picks; studies stay on COMMIT


@dataclass(frozen=True)
class Member:
    """One unbroken stay in the index. A company that returns later is a new Member."""
    id: str                 # "META", or "SIVB@202303" for one that left in March 2023
    ticker: str             # the last symbol it had while in the index
    start: date
    end: date | None        # first day it was no longer in the index
    reason: str = ""        # why it left

    def active(self, d: date) -> bool:
        return self.start <= d and (self.end is None or d < self.end)


def build_members(start_rows: list[dict], changes: list[dict]) -> list[Member]:
    open_: dict[str, date] = {r["ticker"]: date.fromisoformat(r["date"]) for r in start_rows}
    done: list[Member] = []
    by_day: dict[str, list[dict]] = defaultdict(list)
    for row in changes:
        by_day[row["date"]].append(row)
    for day in sorted(by_day):
        d = date.fromisoformat(day)
        renamed: dict[str, date] = {}
        # Removals first: on one day a symbol can be given up and taken over (UA, UAA).
        for row in by_day[day]:
            if row["action"] != "remove":
                continue
            began = open_.pop(row["ticker"])
            if row["reason"] == "rename":
                renamed[row["ticker"]] = began
            else:
                done.append(Member(f"{row['ticker']}@{d:%Y%m}", row["ticker"], began, d,
                                   row["reason"]))
        for row in by_day[day]:
            if row["action"] == "add":
                old = row["related"] if row["reason"] == "rename" else None
                open_[row["ticker"]] = renamed.pop(old, d) if old else d
        for ticker, began in renamed.items():
            # A member that took over another member's symbol (1996: CHL became CMB) has no
            # row for the new name; its own stay ends here.
            done.append(Member(f"{ticker}@{d:%Y%m}", ticker, began, d, "rename"))
    members = done + [Member(t, t, s, None) for t, s in open_.items()]
    if len({m.id for m in members}) != len(members):
        raise ValueError("two index stays share an id")
    return sorted(members, key=lambda m: m.id)


def fetch_members(http: Client | None = None, ref: str = COMMIT) -> list[Member]:
    http = http or Client()

    def rows(name: str) -> list[dict]:
        return list(csv.DictReader(io.StringIO(http.get(f"{BASE.format(ref=ref)}/{name}").text)))

    return build_members(rows("sp500_start.csv"), rows("sp500_changes.csv"))
