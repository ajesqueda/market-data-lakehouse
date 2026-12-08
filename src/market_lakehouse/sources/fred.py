"""FRED (St. Louis Fed) macro series: rates, Treasury yields, inflation, jobs, VIX."""

from __future__ import annotations

from datetime import date, datetime

from ..http import Client, SourceError

SOURCE = "fred"
URL = "https://api.stlouisfed.org/fred/series/observations"


def client() -> Client:
    return Client(min_interval=0.6)  # FRED allows 120 requests a minute


def fetch_series(http: Client, series_id: str, start: date, api_key: str) -> tuple[dict, dict]:
    params = {
        "series_id": series_id,
        "observation_start": start.isoformat(),
        "file_type": "json",
        "api_key": api_key,
    }
    payload = http.get(URL, params).json()
    if "observations" not in payload:
        raise SourceError(f"fred {series_id}: {payload!r:.200}")
    return payload, params


def parse(payload: dict, entity: str, fetched_at: datetime) -> list[dict]:
    rows = []
    for obs in payload.get("observations", []):
        if obs.get("value") in (None, "", "."):  # FRED marks missing days with "."
            continue
        rows.append({
            "series_id": entity,
            "obs_date": date.fromisoformat(obs["date"]),
            "value": float(obs["value"]),
            "fetched_at": fetched_at,
        })
    return rows
