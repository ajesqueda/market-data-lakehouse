"""Walk-forward ML: will a ticker beat the benchmark over the next month?

Reads gold_ml_features (point-in-time features + forward label) and, for every test
year, trains only on rows whose label was already known before that year began, with an
extra embargo gap. So every prediction is out of sample, the way it would have been
made at the time.

Models (scikit-learn, CPU, seconds on the server):
  logistic   standardized logistic regression: the simple baseline
  gbm        histogram gradient boosting, kept small (shallow trees, early stopping off)
  ensemble   the average of the two probabilities

Writes:
  gold_ml_predictions   ticker, trade_date, model, prob_beat, train_end
  gold_ml_metrics       per model and test year: AUC, accuracy, base rate, and the
                        average forward excess return of the top third minus the bottom
                        third of predictions (the number that matters for picking)
  gold_ml_latest        the newest probability per ticker and model, ranked

Scores are research output for a person to weigh, never orders.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date

import duckdb
import numpy as np
import pyarrow as pa
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import Settings

log = logging.getLogger(__name__)

FEATURES = [
    "log_ret_5d", "log_ret_21d", "log_ret_63d", "log_ret_252d", "rel_log_ret_63d",
    "dist_sma_50", "dist_sma_200", "volatility_20d", "drawdown_1y",
    "spread_10y_2y", "vix", "fed_funds_rate",
]
MODELS = ("logistic", "gbm", "ensemble")


@dataclass(frozen=True)
class MLConfig:
    horizon: int = 21          # must match the dbt var ml_horizon
    embargo: int = 5           # extra trading days dropped between train and test
    min_train_years: int = 3   # first test year needs this much history
    seed: int = 7


@dataclass
class Dataset:
    tickers: np.ndarray
    dates: np.ndarray          # datetime.date objects
    X: np.ndarray              # float, NaN where a feature isn't available yet
    y: np.ndarray              # float: 1.0 beat, 0.0 didn't, NaN unknown (recent days)
    excess: np.ndarray         # forward excess log return, NaN when unknown


def _strong_l2() -> dict:
    # scikit-learn 1.10 renamed C (inverse strength) to alpha; both mean the same penalty.
    if "alpha" in LogisticRegression().get_params():
        return {"alpha": 10.0}
    return {"C": 0.1}


def make_model(name: str, seed: int):
    if name == "logistic":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=1000, **_strong_l2()))
    if name == "gbm":
        return HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05,
                                              min_samples_leaf=100, l2_regularization=1.0,
                                              early_stopping=False, random_state=seed)
    raise ValueError(name)


def load(con: duckdb.DuckDBPyConnection) -> Dataset:
    cols = ", ".join(FEATURES)
    rows = con.execute(f"""
        select ticker, trade_date, {cols}, beat_benchmark, fwd_excess_log_ret
        from gold.gold_ml_features order by trade_date, ticker""").fetchall()
    n = len(FEATURES)
    def num(v):
        return math.nan if v is None else float(v)
    return Dataset(
        tickers=np.array([r[0] for r in rows], dtype=object),
        dates=np.array([r[1] for r in rows], dtype=object),
        X=np.array([[num(v) for v in r[2:2 + n]] for r in rows], dtype=float).reshape(-1, n),
        y=np.array([num(r[2 + n]) for r in rows], dtype=float),
        excess=np.array([num(r[3 + n]) for r in rows], dtype=float),
    )


def train_cutoff(calendar: list[date], test_start: date, cfg: MLConfig) -> date | None:
    """Last training date whose label was known before test_start, minus the embargo."""
    k = next((i for i, d in enumerate(calendar) if d >= test_start), len(calendar))
    i = k - cfg.horizon - 1 - cfg.embargo
    return calendar[i] if i >= 0 else None


def walk_forward(ds: Dataset, cfg: MLConfig) -> tuple[list[dict], list[dict]]:
    calendar = sorted(set(ds.dates))
    years = sorted({d.year for d in calendar})
    predictions, metrics = [], []
    for year in years[cfg.min_train_years:]:
        test = np.array([d.year == year for d in ds.dates])
        cutoff = train_cutoff(calendar, date(year, 1, 1), cfg)
        if cutoff is None:
            continue
        train = np.array([d <= cutoff for d in ds.dates]) & ~np.isnan(ds.y)
        if train.sum() < 500 or len(set(ds.y[train])) < 2:
            continue
        probs = {}
        for name in ("logistic", "gbm"):
            model = make_model(name, cfg.seed).fit(ds.X[train], ds.y[train].astype(int))
            probs[name] = model.predict_proba(ds.X[test])[:, 1]
        probs["ensemble"] = (probs["logistic"] + probs["gbm"]) / 2
        for name, p in probs.items():
            for t, d, pr in zip(ds.tickers[test], ds.dates[test], p, strict=True):
                predictions.append({"ticker": t, "trade_date": d, "model": name,
                                    "prob_beat": float(pr), "train_end": cutoff})
            metrics.append({"model": name, "test_year": year, "train_end": cutoff,
                            **score(p, ds.y[test], ds.excess[test])})
        log.info("walk-forward %s: trained to %s on %d rows", year, cutoff, int(train.sum()))
    return predictions, metrics


def score(prob: np.ndarray, y: np.ndarray, excess: np.ndarray) -> dict:
    known = ~np.isnan(y)
    p, yk, ex = prob[known], y[known], excess[known]
    out = {"n": int(known.sum()), "auc": None, "accuracy": None, "base_rate": None,
           "top_minus_bottom": None}
    if len(yk) == 0:
        return out
    out["accuracy"] = float(((p > 0.5) == (yk == 1)).mean())
    out["base_rate"] = float(yk.mean())
    if len(set(yk)) == 2:
        out["auc"] = float(roc_auc_score(yk, p))
    lo, hi = np.quantile(p, [1 / 3, 2 / 3])
    if (p >= hi).any() and (p <= lo).any():
        out["top_minus_bottom"] = float(ex[p >= hi].mean() - ex[p <= lo].mean())
    return out


def latest(predictions: list[dict], exclude: frozenset[str] = frozenset()) -> list[dict]:
    """Newest score per ticker and model, ranked; `exclude` drops non-candidates (BND)."""
    if not predictions:
        return []
    last = max(r["trade_date"] for r in predictions)
    rows = [r for r in predictions if r["trade_date"] == last and r["ticker"] not in exclude]
    out = []
    for name in MODELS:
        ranked = sorted((r for r in rows if r["model"] == name),
                        key=lambda r: r["prob_beat"], reverse=True)
        out += [{"model": name, "rank": i + 1, "ticker": r["ticker"],
                 "prob_beat": r["prob_beat"], "as_of": last} for i, r in enumerate(ranked)]
    return out


def _write(con, name: str, rows: list[dict], schema: pa.Schema) -> None:
    con.register("_rows", pa.Table.from_pylist(rows, schema=schema))
    con.execute(f"create or replace table gold.{name} as select * from _rows")
    con.unregister("_rows")


PRED_SCHEMA = pa.schema([("ticker", pa.string()), ("trade_date", pa.date32()),
                         ("model", pa.string()), ("prob_beat", pa.float64()),
                         ("train_end", pa.date32())])
METRIC_SCHEMA = pa.schema([("model", pa.string()), ("test_year", pa.int32()),
                           ("train_end", pa.date32()), ("n", pa.int64()),
                           ("auc", pa.float64()), ("accuracy", pa.float64()),
                           ("base_rate", pa.float64()), ("top_minus_bottom", pa.float64())])
LATEST_SCHEMA = pa.schema([("model", pa.string()), ("rank", pa.int32()),
                           ("ticker", pa.string()), ("prob_beat", pa.float64()),
                           ("as_of", pa.date32())])


def run(settings: Settings, cfg: MLConfig | None = None, safe_asset: str | None = None) -> dict:
    cfg = cfg or MLConfig()
    if safe_asset is None:
        from .backtest import BacktestConfig
        safe_asset = BacktestConfig.load().safe_asset
    con = duckdb.connect(str(settings.warehouse_path))
    try:
        ds = load(con)
        predictions, metrics = walk_forward(ds, cfg)
        _write(con, "gold_ml_predictions", predictions, PRED_SCHEMA)
        _write(con, "gold_ml_metrics", metrics, METRIC_SCHEMA)
        _write(con, "gold_ml_latest", latest(predictions, frozenset({safe_asset})),
               LATEST_SCHEMA)
    finally:
        con.close()
    out: dict = {"predictions": len(predictions), "test_years": len(metrics) // len(MODELS)}
    for name in MODELS:
        aucs = [m["auc"] for m in metrics if m["model"] == name and m["auc"] is not None]
        if aucs:
            out[f"{name}_mean_auc"] = round(sum(aucs) / len(aucs), 4)
    return out
