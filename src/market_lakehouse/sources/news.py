"""Headlines from free public RSS/Atom feeds (Fed, SEC, BLS, BEA press releases).

Only what the publisher puts in the feed is kept: title, link, date and the feed's short
summary. Article pages are never downloaded, and paywalled sites are not scraped.
"""

from __future__ import annotations

import hashlib
import html
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

from defusedxml import ElementTree

from ..http import Client

SOURCE = "news"
ATOM = "{http://www.w3.org/2005/Atom}"
TAG_RE = re.compile(r"<[^>]+>")


def client(user_agent: str = "") -> Client:
    return Client(min_interval=1.0, headers={"User-Agent": user_agent or "market-data-lakehouse"})


def fetch_feed(http: Client, url: str) -> tuple[str, dict]:
    return http.get(url).text, {"url": url}


def _clean(text: str | None, limit: int = 500) -> str:
    text = html.unescape(TAG_RE.sub(" ", text or ""))
    return " ".join(text.split())[:limit]


def _when(text: str | None) -> datetime | None:
    if not text:
        return None
    text = text.strip()
    try:
        ts = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        try:
            ts = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)


def _row(feed: str, title, link, published, summary, guid, fetched_at) -> dict:
    link = (link or "").strip()
    ident = (guid or link or title or "").strip()
    return {
        "headline_id": hashlib.sha256(f"{feed}|{ident}".encode()).hexdigest()[:32],
        "feed": feed,
        "title": _clean(title, 300),
        "link": link,
        "published_at": _when(published),
        "summary": _clean(summary),
        "fetched_at": fetched_at,
    }


def parse(payload: str, entity: str, fetched_at: datetime) -> list[dict]:
    root = ElementTree.fromstring(payload.encode("utf-8"))
    rows = []
    for item in root.iter("item"):  # RSS 2.0
        rows.append(_row(
            entity, item.findtext("title"), item.findtext("link"), item.findtext("pubDate"),
            item.findtext("description"), item.findtext("guid"), fetched_at,
        ))
    for entry in root.iter(f"{ATOM}entry"):  # Atom
        link = entry.find(f"{ATOM}link")
        rows.append(_row(
            entity, entry.findtext(f"{ATOM}title"),
            link.get("href") if link is not None else None,
            entry.findtext(f"{ATOM}updated") or entry.findtext(f"{ATOM}published"),
            entry.findtext(f"{ATOM}summary"), entry.findtext(f"{ATOM}id"), fetched_at,
        ))
    return [r for r in rows if r["title"]]
