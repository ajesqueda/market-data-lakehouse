<p align="center">
  <img src="docs/assets/pipeline.svg" width="100%" alt="Five free sources (Tiingo, Alpha Vantage, FRED, SEC EDGAR, RSS feeds) land as JSON, append to the bronze Delta table raw_events, merge into four silver tables, and dbt builds five gold tables">
</p>

# market-data-lakehouse

A bronze → silver → gold lakehouse for **stock prices, the economy, company financials and
official headlines**, running on a 2015 MacBook Air I turned into a home server. Every
weekday evening it pulls the day's data from free APIs, upserts it into Delta tables,
and dbt builds the gold tables I use to learn investing: returns, trends, drawdowns, the
yield curve, inflation and 10-K growth.

<p align="center">
  <a href="https://github.com/ajesqueda/market-data-lakehouse/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/ajesqueda/market-data-lakehouse/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="Delta Lake" src="https://img.shields.io/badge/Delta%20Lake-delta--rs-00ADD4">
  <img alt="dbt-duckdb" src="https://img.shields.io/badge/dbt-duckdb-FF694B?logo=dbt&logoColor=white">
  <img alt="Dagster" src="https://img.shields.io/badge/orchestration-Dagster-4F43DD">
  <img alt="Docker Compose" src="https://img.shields.io/badge/Docker%20Compose-8%20GB%20laptop-2496ED?logo=docker&logoColor=white">
</p>

<p align="center">
  Delta Lake (delta-rs) · DuckDB · dbt data tests · Dagster schedules · S3 object storage ·
  Postgres · runs with <b>no API keys</b> on synthetic data · no keys or personal data in git
</p>

<p align="center">
  <a href="#what-it-answers">What it answers</a> ·
  <a href="#how-it-runs">How it runs</a> ·
  <a href="#signals-and-backtest">Signals</a> ·
  <a href="#the-medallion">The medallion</a> ·
  <a href="#data-sources">Data sources</a> ·
  <a href="#try-it-in-2-minutes">Try it</a> ·
  <a href="#run-it-on-the-server">Server</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

## What it answers

The gold layer is built for the questions a new investor actually asks:

| Question | Gold table |
|----------|-----------|
| Is this fund in an uptrend, and how far is it below its high? | `gold_ticker_snapshot` |
| Did it beat the S&P 500 over the last year? | `gold_ticker_snapshot.excess_return_1y` |
| How bumpy is it right now? | `gold_price_features.volatility_20d` |
| Is the yield curve inverted? Is inflation cooling? | `gold_macro_monthly` |
| Is the company growing revenue, and how profitable is it? | `gold_fundamentals_annual` |
| What did the Fed, SEC, BLS and BEA announce this month? | `gold_news_recent` |
| Do simple trend rules say Buy, Hold or Trim today, and why? | `gold_signals_daily` |
| Would following those rules have beaten just holding SPY? | `gold_backtest_summary` |
| What would the rules hold right now? | `gold_strategy_targets` |
| Can a model tell which tickers will beat SPY next month, out of sample? | `gold_ml_metrics` |
| What are the model's latest odds per ticker? | `gold_ml_latest` |

<details>
<summary><b>Example output</b> (synthetic demo data, not real prices)</summary>

```sql
select ticker, close, return_1y, excess_return_1y, drawdown, trend
from gold.gold_ticker_snapshot order by excess_return_1y desc;
```

```
┌────────┬────────┬───────────┬──────────────────┬──────────┬───────────┐
│ ticker │ close  │ return_1y │ excess_return_1y │ drawdown │   trend   │
├────────┼────────┼───────────┼──────────────────┼──────────┼───────────┤
│ MSFT   │ 655.70 │     0.456 │            0.470 │   -0.039 │ uptrend   │
│ COST   │  71.69 │     0.226 │            0.240 │   -0.145 │ mixed     │
│ VTI    │ 171.83 │     0.170 │            0.184 │   -0.096 │ uptrend   │
│ AAPL   │ 293.74 │     0.109 │            0.123 │   -0.058 │ uptrend   │
│ SPY    │ 153.83 │    -0.014 │            0.000 │   -0.334 │ downtrend │
│ VXUS   │  89.18 │    -0.390 │           -0.376 │   -0.413 │ downtrend │
└────────┴────────┴───────────┴──────────────────┴──────────┴───────────┘
```

`trend` is **uptrend** when the price and the 50-day average are both above the 200-day
average, **downtrend** when both are below, otherwise **mixed**. These are descriptions
of the past, not predictions.

</details>

## Signals and backtest

`gold_signals_daily` gives every ticker a signal each day, from rules simple enough to
check by hand:

| Signal | Rule |
|--------|------|
| **Trim** | price below its 200-day average, or more than 20% below its 1-year high |
| **Buy** | 50-day average above the 200-day (uptrend) and a positive 3-month return |
| **Hold** | anything else: keep what you have, add nothing |

The `signals_backtest` asset (`market-lakehouse backtest`) replays those signals:

- decide on the last trading day of each month, trade at the **next** day's close, so it
  never acts on a price it couldn't have seen;
- Buy adds a ticker, Trim drops it, Hold keeps it; held tickers get equal weights,
  **capped at 25% each**, and the rest sits in BND;
- every trade pays 5 bps.

It compares three curves from the same start date: the rules (`signals`), buying SPY once
and holding it (`benchmark`), and an equal-weight basket of the whole watchlist rebalanced
monthly (`equal_weight`). The last one matters: if the rules only beat SPY because the
watchlist holds NVDA, `equal_weight` beats it too. Settings live in `config/watchlist.yml`
under `backtest:` and in `dbt/dbt_project.yml` (`trim_drawdown`).

Honest limits: the watchlist was chosen today, so every backtest on it carries hindsight
(survivorship) bias; there are no taxes, dividends are only in the adjusted prices, and the
Sharpe ratio uses a 0% risk-free rate. Treat the numbers as a sanity check, not proof.

### Walk-forward ML

`gold_ml_features` holds, per ticker and day, only what was knowable that evening: log
returns over 1 week to 1 year, return relative to SPY, distance from the 50/200-day
averages, volatility, fall from the 1-year high, and last month's yield curve, VIX and
fed funds rate. The label is whether the ticker **beat SPY over the next 21 trading days**.

The `ml_walk_forward` asset (`market-lakehouse ml`) trains once per test year on rows whose
label was already known before that year started, minus a 5-day embargo, then scores the
whole year. So every score is out of sample. Three models, all CPU and small:

- `logistic`: standardized, strongly regularized logistic regression (the baseline)
- `gbm`: shallow histogram gradient boosting
- `ensemble`: the average of the two

`gold_ml_metrics` reports AUC (0.5 = coin flip), accuracy and the forward excess return of
the top third of scores minus the bottom third, per year. The backtest adds `ml_logistic`,
`ml_gbm` and `ml_ensemble` strategies: each month hold the top 4 tickers with better-than-
even odds (25% cap, rest in BND, same costs). When ML scores exist, every strategy starts on
the first out-of-sample day so all curves cover the same years.

Skipped on purpose: an LSTM or transformer (a dozen tickers and ~11 years is far too little
data; they mostly memorize noise) and headline sentiment (only the last 30 days of news are
kept, so there is no history to test it on yet). Honest direction models land around
52-55%; a claim of 90% on stock direction almost always means the test set leaked.

### Fair test: no hindsight stock picks

`market-lakehouse fair-test --out DIR` reruns the same rules and the same ML on lists that
could have been chosen at the time, and writes `DIR/result.json`:

- **S&P 500 as it was**: every member on each decision day since late 2016, including
  companies later acquired, dropped or failed. Compared with equal weight, SPY and RSP.
- **Random watchlists**: the watchlist's funds plus random day-one members instead of the
  hand-picked stocks, 500 times.
- **Sector funds since 1999**: covers the 2000-02 and 2008 crashes.

Membership comes from [fja05680/sp500](https://github.com/fja05680/sp500) (MIT, pinned
commit), stock prices from Alpaca's free market data, sector funds from Tiingo. It is a
side study: it never touches the live tables, the watchlist or the paper portfolio. When a
company fails, exchange prices stop at the last trade, so the test books the rest as a loss.

## The whole market, and five stocks from it

The `market_wide` job (weekdays 7:30 PM CT, or `market-lakehouse market`) covers every US
listed common stock and exchange-traded fund, separate from the watchlist pipeline:

| Table | What |
|-------|------|
| `silver/market_symbols` | today's listings, stock or fund (Nasdaq Trader symbol directory) |
| `silver/market_prices` | adjusted daily bars since 2016 (Alpaca free data) |
| `silver/market_fundamentals` | yearly revenue and net income of every filer (SEC frames) |
| `gold_market_snapshot` | latest returns, volatility, distance from the high, dollars traded |
| `gold_stock_picks` | S&P 500 members scored, with the five picks marked |

Adjusted prices change a symbol's whole past at every split or dividend. Each run compares
a short window with what is stored, reloads split symbols at once and dividend payers weekly.

The picking rule is fixed in `picks.py`: S&P 500 members, without money-losing companies and
the most volatile fifth; score = half momentum, a quarter profit margin, a quarter sales
growth; best five, one per industry. `market-lakehouse picks-test` replays it on the index
as it was, against SPY and random picks. `market-lakehouse picks --open-pr` proposes the
five as a new `mix.yml` in the private paper repo; merging that sends no order.

**Result: the rule showed no skill.** Replayed from 2017 to December 2026, averaged over
twelve yearly start months, before taxes:

| | Rule | Five random stocks | SPY |
|---|---|---|---|
| 60% SPY, 20% QQQ, 20% picks | 14.2% a year | 14.3% | 13.9% |
| The five picks alone | 8.9% a year | 9.8% | 13.9% |

Across 118 months the score had no link to the next month's return (rank correlation 0.004).
The picks are a paper experiment, not a reason to expect more than the index.

## Paper portfolio

A weekly loop with a person in charge of every trade, on an **Alpaca paper** account
(pretend money; `alpaca.py` refuses any endpoint but `https://paper-api.alpaca.markets`):

1. **Sunday 6 PM CT**, the `paper_weekly_proposal` job reads the latest signals and the
   paper account. On the first proposal of a month it writes `proposals/<date>.yml` and
   opens a pull request in a private `paper-portfolio` repo: the orders, the reason for
   each, the targets, and the ML picks as a shadow (listed, never traded). Other weeks it
   only commits a short report. With `strategy: mix` (the current setting) it holds the
   fixed weights in that repo's `mix.yml` instead, rebalanced yearly or when they change.
2. **The owner reviews**: merge to accept (editing the orders first is fine), or close.
3. **Every 10 minutes** the `merged_proposals` sensor looks for a merged proposal, and
   `paper_apply` checks it again (watchlist or mix tickers only, no margin, a cap per
   ticker, at most 30 orders, not older than 7 days) before sending the orders and
   recording their ids in `applied/<date>.yml`. Buys wait until the sells have filled.
4. **Each daily run**, `paper_snapshot` writes `gold_paper_account` and
   `gold_paper_positions`, which go to Databricks with the other gold tables.

Keys (`ALPACA_*`, `PAPER_GITHUB_TOKEN`) live only in `.env`; see `.env.example`.

## How it runs

<p align="center">
  <img src="docs/assets/server.svg" width="100%" alt="Four containers on the MacBook Air with memory caps: postgres 384 MB, SeaweedFS S3 512 MB, Dagster webserver 768 MB, Dagster daemon 1536 MB, 3.1 GB in total out of 8 GB">
</p>

```mermaid
flowchart LR
  subgraph air["MacBook Air · Ubuntu Server · docker compose"]
    direction LR
    sched{{"Dagster schedule<br/>weekdays 6:30 PM CT"}}
    subgraph run["one run"]
      direction LR
      land["<b>landing</b><br/>JSON per API call"]
      br["<b>bronze</b><br/>raw_events (Delta)"]
      sv["<b>silver</b><br/>4 Delta tables, MERGE"]
      gd["<b>gold</b><br/>dbt build → DuckDB<br/>+ data tests"]
      land --> br --> sv --> gd
    end
    sched --> land
    s3[("S3 bucket<br/>SeaweedFS")]
    pg[("Postgres<br/>run history")]
    br -.-> s3
    sv -.-> s3
    sched -.-> pg
  end
  apis["Tiingo · Alpha Vantage · FRED<br/>SEC EDGAR · RSS"] --> land
  gd --> next["notebooks · Databricks Free Edition<br/>FastAPI app (later)"]
```

Each Dagster asset calls the same plain Python function the CLI uses, so the pipeline
also runs without Dagster: `market-lakehouse run`.

## The medallion

| Layer | Where | What it does |
|-------|-------|--------------|
| **Landing** | `data/landing/<source>/<entity>/<time>.json` | every API response saved as-is with what was asked (keys removed); written atomically |
| 🥉 **Bronze** | Delta `bronze/raw_events`, partitioned by source | one row per landing file, payload kept as raw JSON text, append-only |
| 🥈 **Silver** | Delta `silver/prices_daily`, `macro_observations`, `fundamentals`, `news_headlines` | typed and de-duplicated, upserted with Delta **MERGE** |
| 🥇 **Gold** | DuckDB `gold.*`, built by dbt | features, snapshot, macro, fundamentals and headlines, each with data tests |

<details>
<summary><b>Silver keys and who wins a conflict</b></summary>

| Table | Key | When two rows collide |
|-------|-----|-----------------------|
| `prices_daily` | ticker, trade_date | Tiingo (rank 1) beats Alpha Vantage (rank 2); same source → newer fetch |
| `macro_observations` | series_id, obs_date | newer fetch wins, so FRED revisions land |
| `fundamentals` | ticker, concept, unit, period_end | the latest filing wins (a 10-K/A replaces the 10-K) |
| `news_headlines` | headline_id (hash of feed + guid) | newer fetch wins |

The rule is written once per table (`SilverTable.update_when` in `silver.py`) and used
both to de-duplicate a batch and as the MERGE condition, so a late backup fetch can
never overwrite a primary row.

</details>

<details>
<summary><b>Gold columns</b></summary>

| Table | Columns |
|-------|---------|
| `gold_price_features` | `daily_return`, `sma_50`, `sma_200`, `volatility_20d` (annualized), `peak_adj_close`, `drawdown` |
| `gold_ticker_snapshot` | `return_1m/3m/1y`, `excess_return_1y` vs SPY, `volatility_20d`, `drawdown`, `max_drawdown_1y`, `trend` |
| `gold_macro_monthly` | `fed_funds_rate`, `cpi_index`, `cpi_yoy`, `unemployment_rate`, `treasury_3m/2y/10y`, `spread_10y_2y`, `curve_inverted_10y_3m`, `vix`, `consumer_sentiment` |
| `gold_fundamentals_annual` | `revenue`, `net_income`, `eps_diluted`, `stockholders_equity`, `revenue_growth`, `net_margin`, `return_on_equity` |
| `gold_news_recent` | `feed`, `published_at`, `title`, `link`, `summary` |

Windows count trading days, and a feature stays `null` until it has a full window
(no 200-day average from 30 days of data). `fiscal_year` is the calendar year the
fiscal year ends in.

</details>

<details>
<summary><b>Design decisions</b></summary>

- **Bronze never parses.** Vendors rename fields. Keeping raw payloads means a change
  can't break ingestion; only the silver parser changes, and silver can be rebuilt from
  bronze (`market-lakehouse silver --full-refresh`) without calling an API.
- **Idempotent at every layer.** Landing files have unique names, bronze skips files it
  has seen, silver MERGEs on keys, dbt rebuilds gold. Running a day twice changes
  nothing; a test proves it.
- **Incremental, with a safety margin.** Prices re-pull the last 5 days and FRED the last
  ~13 months on every run, so vendor corrections and data revisions land. The watermark
  in `data/state/` only saves work; losing it is harmless.
- **One failure doesn't stop the run.** A bad ticker or a feed that's down is logged and
  reported in Dagster's metadata; the run fails only if every request failed.
- **No DuckDB extension downloads.** dbt-duckdb's `delta` plugin reads silver through
  the `deltalake` package, so the same project works offline, in CI and on the server.
- **Sized for 8 GB.** Dagster instead of Airflow, DuckDB instead of a Spark cluster,
  one run at a time, a memory cap on every container and on DuckDB.
- **SeaweedFS instead of MinIO.** MinIO's community edition stopped publishing images
  and binaries, so the S3 bucket is SeaweedFS (~100 MB idle). The code only speaks S3,
  so any S3-compatible store works.
- **Secrets stay out.** Keys live in `.env` (git-ignored); Tiingo's goes in a header,
  and every other key is stripped before a request is written to landing. A test checks
  landing files for leaked keys.

</details>

## Data sources

Everything is free. Get the keys, put them in `.env`, and leave any of them blank to
skip that source.

| Source | What | Key | Free limits (check your account) |
|--------|------|-----|------------------|
| [Tiingo](https://www.tiingo.com) | daily OHLCV, split- and dividend-adjusted, back to 2015 | `TIINGO_API_KEY` | hourly and daily request caps; the daily run uses one request per ticker |
| [Alpha Vantage](https://www.alphavantage.co) | backup daily prices (last 100 days, unadjusted) | `ALPHAVANTAGE_API_KEY` | about 25 requests a day: used only when Tiingo fails |
| [FRED](https://fred.stlouisfed.org) | fed funds, CPI, unemployment, VIX, sentiment, **Treasury yields** | `FRED_API_KEY` | 120 requests a minute |
| [SEC EDGAR](https://www.sec.gov/os/accessing-edgar-data) | revenue, net income, EPS, equity from 10-K filings | none, but `SEC_USER_AGENT` = `app-name you@email` | 10 requests a second; refreshed weekly |
| RSS feeds | Federal Reserve, SEC, BLS and BEA press releases | none | one request per feed per run |

<details>
<summary><b>Why no Wall Street Journal (or other news sites)?</b></summary>

WSJ and most financial papers are paywalled, and their terms forbid scraping. Scraping
them could get an IP blocked and isn't something to publish in a portfolio. The
pipeline uses the **primary sources** those articles are written from instead: the Fed's
decisions, BLS jobs and CPI releases, BEA GDP releases, SEC filings and FRED's data.
Only what each publisher puts in its own RSS feed is stored (headline, link, date,
summary). To add a feed, add a line under `news_feeds` in
[`config/watchlist.yml`](config/watchlist.yml).

</details>

## Try it in 2 minutes

No API keys, no Docker. Synthetic data in the real payload shapes runs the whole
pipeline on any laptop:

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt -e .
.venv/bin/market-lakehouse run --demo
.venv/bin/python -c "import duckdb; print(duckdb.connect('data/warehouse.duckdb').sql('from gold.gold_ticker_snapshot'))"
```

Everything it writes goes to `data/` (git-ignored, a few MB). Delete the folder to start
over. Tests and lint:

```bash
.venv/bin/ruff check . && .venv/bin/pytest
```

The tests run every parser on saved payload shapes, the retry and redaction logic,
bronze and silver twice to prove idempotency, and a full `dbt build` whose gold numbers
are checked against hand-computed values.

## Run it on the server

<details>
<summary><b>On the MacBook Air (Ubuntu Server + Docker)</b></summary>

```bash
git clone https://github.com/ajesqueda/market-data-lakehouse.git && cd market-data-lakehouse
cp .env.example .env && nano .env      # keys, SEC_USER_AGENT, and change both passwords
docker compose up -d --build           # Postgres, S3 bucket, Dagster UI + daemon
```

Open `http://<air-ip>:3000`, turn on the `market_daily` schedule, or click
**Materialize all** for a first backfill (12 tickers back to 2015 takes a few minutes,
mostly Tiingo's polite 1-second gap between calls).

One-off commands run in the daemon container:

```bash
docker compose exec dagster-daemon market-lakehouse ingest --only prices
docker compose exec dagster-daemon market-lakehouse silver --full-refresh
```

Disk use is small: about 2,500 rows per ticker for ten years and a few MB of silver
Delta files. Landing JSON and bronze each grow by roughly 1 MB a day (mostly the RSS
feeds), well under 1 GB a year on the Air's 500 GB SSD.

</details>

<details>
<summary><b>Change what it tracks</b></summary>

Everything lives in [`config/watchlist.yml`](config/watchlist.yml): tickers, the
benchmark, FRED series, EDGAR concepts and news feeds. A new ticker backfills from
`backfill_start` on the next run.

</details>

## Layout

```
config/watchlist.yml          tickers, FRED series, EDGAR concepts, RSS feeds
src/market_lakehouse/
  sources/                    one module per API: fetch (API -> payload), parse (payload -> rows)
  http.py                     throttled client, retries 429/5xx, honors Retry-After
  landing.py                  atomic JSON envelopes, one per API call
  ingest.py                   pulls every source; one failure never stops the rest
  bronze.py                   landing -> raw_events (Delta, append-only)
  silver.py                   bronze -> typed tables with MERGE and conflict rules
  gold.py                     runs dbt
  ml.py                       walk-forward scikit-learn models -> gold_ml_* tables
  backtest.py                 replays signals and ML picks monthly vs SPY -> gold backtest tables
  paper.py                    weekly proposal PR -> guardrails -> Alpaca paper orders
  alpaca.py, github_repo.py   paper-only broker client, minimal GitHub client
  demo.py                     synthetic payloads for keyless runs and CI
  cli.py                      market-lakehouse run | ingest | bronze | silver | gold | ml | backtest | demo-data
dbt/models/                   staging (silver views) and gold models, with data tests
orchestration/definitions.py  Dagster assets, job and the weekday schedule
docker-compose.yml            Postgres, SeaweedFS S3, Dagster webserver + daemon
scripts/make_readme_assets.py draws the animated SVGs in this README
tests/                        pytest on synthetic data, including a full dbt build
```

## Roadmap

- [x] **Phase 1, server:** Ubuntu Server 26.04 on the MacBook Air, Wi-Fi, SSH, Docker
- [x] **Phase 2, this pipeline:** sources → landing → bronze → silver → gold, tested on synthetic data
- [x] **Phase 2b, live:** first real backfill on the Air and the weekday schedule turned on
- [x] **Phase 3, Databricks Free Edition:** the `databricks_gold` asset uploads every gold
  table as Parquet to a Unity Catalog volume after each run (set `DATABRICKS_HOST` and
  `DATABRICKS_TOKEN` in `.env`)
- [x] **Phase 3b, signals:** rule-based Buy/Hold/Trim signals and a monthly backtest against SPY
- [x] **Phase 3c, ML:** walk-forward models that have to beat the rules and equal weight
  out of sample
- [ ] **Phase 4, paper portfolio:** weekly proposal PR, merged proposals sent to Alpaca
  paper, account tracked against SPY (in progress)
- [ ] **Phase 5, CI/CD:** Forgejo + Forgejo Actions on the Air deploying a FastAPI dashboard
- [ ] **Phase 6, AI brief:** an AI-written summary of the week (signals, ML shadow, macro,
  headlines) added to each proposal. It never places a real trade.

## Disclaimer

This is a learning project, not investment advice. The signals describe past prices.
No brokerage credentials or account data are ever stored in this repository.
