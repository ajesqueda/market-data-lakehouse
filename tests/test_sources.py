from datetime import UTC, date, datetime

import pytest
from defusedxml import EntitiesForbidden

from market_lakehouse.sources import alphavantage, edgar, fred, news, tiingo

NOW = datetime(2026, 12, 8, 1, 0, tzinfo=UTC)


def test_tiingo_parse_keeps_adjusted_close_and_types():
    payload = [{"date": "2026-12-04T00:00:00.000Z", "open": 1, "high": 2, "low": 0.5,
                "close": 1.5, "volume": 100, "adjClose": 1.4, "divCash": 0.0,
                "splitFactor": 1.0}]
    [row] = tiingo.parse(payload, "spy", NOW)
    assert row["ticker"] == "SPY" and row["trade_date"] == date(2026, 12, 4)
    assert row["adj_close"] == 1.4 and row["volume"] == 100 and row["source_rank"] == 1


def test_alphavantage_parse_is_unadjusted_backup():
    payload = {"Time Series (Daily)": {"2026-12-04": {
        "1. open": "10", "2. high": "11", "3. low": "9", "4. close": "10.5",
        "5. volume": "1000"}}}
    [row] = alphavantage.parse(payload, "AAPL", NOW)
    assert row["close"] == 10.5 and row["adj_close"] is None and row["source_rank"] == 2


@pytest.mark.parametrize("key", alphavantage.ERROR_KEYS)
def test_alphavantage_quota_message_is_an_error(key):
    from market_lakehouse.http import Client, SourceError
    from tests.conftest import FakeResponse, FakeSession

    http = Client(session=FakeSession([("alphavantage", FakeResponse(200, {key: "limit"}))]))
    with pytest.raises(SourceError):
        alphavantage.fetch_prices(http, "AAPL", "k")


def test_fred_parse_drops_missing_dot_values():
    payload = {"observations": [{"date": "2026-11-01", "value": "4.1"},
                                {"date": "2026-11-02", "value": "."}]}
    rows = fred.parse(payload, "DGS10", NOW)
    assert [(r["obs_date"], r["value"]) for r in rows] == [(date(2026, 11, 1), 4.1)]


def _fact(start, end, val, form="10-K", filed="2025-02-01"):
    f = {"end": end, "val": val, "form": form, "filed": filed, "fp": "FY", "accn": "x"}
    if start:
        f["start"] = start
    return f


def test_edgar_parse_keeps_full_years_from_annual_filings_latest_filing_wins():
    payload = {"cik": 320193, "units": {"USD": [
        _fact("2024-01-01", "2024-12-31", 100.0),
        _fact("2024-10-01", "2024-12-31", 30.0),                    # a quarter: dropped
        _fact("2024-01-01", "2024-12-31", 105.0, filed="2025-06-01", form="10-K/A"),
        _fact("2025-01-01", "2025-06-30", 50.0, form="10-Q"),       # quarterly report
    ]}}
    rows = edgar.parse(payload, "AAPL:Revenues", NOW)
    assert len(rows) == 1
    assert rows[0]["value"] == 105.0 and rows[0]["concept"] == "Revenues"
    assert rows[0]["ticker"] == "AAPL" and rows[0]["cik"] == 320193


def test_edgar_point_in_time_concepts_have_no_start():
    payload = {"units": {"USD": [_fact(None, "2024-12-31", 7.0)]}}
    [row] = edgar.parse(payload, "AAPL:StockholdersEquity", NOW)
    assert row["period_start"] is None and row["value"] == 7.0


def test_edgar_client_requires_a_user_agent():
    from market_lakehouse.http import SourceError

    with pytest.raises(SourceError):
        edgar.client("  ")


RSS = """<?xml version="1.0"?><rss version="2.0"><channel>
<item><title>Fed holds rates</title><link>https://fed.example/1</link>
<description>&lt;p&gt;The &lt;b&gt;FOMC&lt;/b&gt; decided &amp;amp; said&lt;/p&gt;</description>
<pubDate>Wed, 10 Dec 2025 19:00:00 GMT</pubDate><guid>fed-1</guid></item>
<item><title></title><link>https://fed.example/empty</link></item>
<item><title>No date</title><link>https://fed.example/2</link><pubDate>soon</pubDate></item>
</channel></rss>"""

ATOM = """<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">
<entry><title>Atom item</title><link href="https://a.example/1"/><id>tag:a,1</id>
<updated>2025-12-10T12:00:00Z</updated><summary>short</summary></entry></feed>"""


def test_news_parse_rss_strips_html_and_skips_untitled():
    rows = news.parse(RSS, "fed_press", NOW)
    assert [r["title"] for r in rows] == ["Fed holds rates", "No date"]
    first = rows[0]
    assert first["summary"] == "The FOMC decided & said"
    assert first["published_at"] == datetime(2025, 12, 10, 19, 0, tzinfo=UTC)
    assert rows[1]["published_at"] is None
    assert len(first["headline_id"]) == 32


def test_news_parse_atom():
    [row] = news.parse(ATOM, "atom", NOW)
    assert row["link"] == "https://a.example/1"
    assert row["published_at"] == datetime(2025, 12, 10, 12, 0, tzinfo=UTC)


def test_news_headline_id_is_stable_across_fetches():
    a = news.parse(RSS, "fed_press", NOW)[0]["headline_id"]
    b = news.parse(RSS, "fed_press", datetime(2027, 1, 1, tzinfo=UTC))[0]["headline_id"]
    assert a == b


def test_news_parser_refuses_entity_expansion():
    bomb = ('<?xml version="1.0"?><!DOCTYPE r [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]>'
            "<rss><channel><item><title>&b;</title></item></channel></rss>")
    with pytest.raises(EntitiesForbidden):
        news.parse(bomb, "evil", NOW)
