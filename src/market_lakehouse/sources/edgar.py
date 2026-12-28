"""SEC EDGAR XBRL facts: annual revenue, earnings, EPS and equity straight from 10-K filings.

SEC asks automated clients to send a User-Agent naming the app and a contact email and to
stay under 10 requests a second. This client sends SEC_USER_AGENT and waits 0.2 s per call.
"""

from __future__ import annotations

from datetime import date, datetime

import requests

from ..http import Client, SourceError

SOURCE = "edgar"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
CONCEPT_URL = "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{concept}.json"
FRAME_URL = "https://data.sec.gov/api/xbrl/frames/us-gaap/{concept}/USD/CY{year}.json"
COMPANY_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ANNUAL_FORMS = {"10-K", "10-K/A"}


def client(user_agent: str) -> Client:
    if not user_agent.strip():
        raise SourceError("SEC_USER_AGENT is empty: SEC requires '<app> <contact email>'")
    return Client(min_interval=0.2, headers={"User-Agent": user_agent})


def ticker_to_cik(http: Client) -> dict[str, int]:
    payload = http.get(TICKERS_URL).json()
    return {row["ticker"].upper(): int(row["cik_str"]) for row in payload.values()}


def fetch_concept(http: Client, cik: int, concept: str) -> dict | None:
    """The company's history for one concept, or None if it never reported it."""
    try:
        return http.get(CONCEPT_URL.format(cik=cik, concept=concept)).json()
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return None
        raise


def fetch_frame(http: Client, concept: str, year: int) -> list[dict]:
    """One concept for every company that reported a fiscal year ending around `year`."""
    try:
        return http.get(FRAME_URL.format(concept=concept, year=year)).json()["data"]
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return []            # nobody has filed for that year yet
        raise


def fetch_sic(http: Client, cik: int) -> str:
    """The company's industry code (SIC), "" when the SEC lists none."""
    return str(http.get(COMPANY_URL.format(cik=cik)).json().get("sic") or "")


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def parse(payload: dict, entity: str, fetched_at: datetime) -> list[dict]:
    """Full-year values from annual filings, one row per period (latest filing wins).

    A 10-K also repeats prior years and sometimes quarters; flow concepts (revenue) keep
    only ~1-year periods, point-in-time concepts (equity) have no start date.
    """
    ticker, _, concept = entity.partition(":")
    best: dict[tuple[str, str], dict] = {}
    for unit, facts in (payload.get("units") or {}).items():
        for f in facts:
            if f.get("form") not in ANNUAL_FORMS:
                continue
            start = f.get("start")
            if start and not 350 <= _days(start, f["end"]) <= 380:
                continue
            key = (unit, f["end"])
            if key not in best or f["filed"] > best[key]["filed"]:
                best[key] = f
    rows = []
    for (unit, end), f in sorted(best.items()):
        rows.append({
            "ticker": ticker.upper(),
            "cik": int(payload.get("cik", 0)),
            "concept": concept or payload.get("tag", ""),
            "unit": unit,
            "period_start": date.fromisoformat(f["start"]) if f.get("start") else None,
            "period_end": date.fromisoformat(end),
            "value": float(f["val"]),
            "form": f["form"],
            "filed": date.fromisoformat(f["filed"]),
            "accession": f.get("accn", ""),
            "fetched_at": fetched_at,
        })
    return rows
