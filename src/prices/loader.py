"""Daily OHLCV loading.

Mock mode reads the cached CSVs shipped in ``data/sample/prices``.
Live mode pulls from Yahoo Finance via yfinance and caches the result, so a
second run is offline and reproducible. yfinance is imported lazily: mock
mode never needs it.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from ..utils import get_logger, naive_date, repo_path

log = get_logger("prices")

REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


class PriceError(RuntimeError):
    pass


def _sample_path(ticker: str) -> Path:
    return repo_path("data", "sample", "prices", f"{ticker}.csv")


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    rename = {"adj_close": "close", "adjclose": "close", "datetime": "date", "index": "date"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise PriceError(f"price frame missing columns {missing}")
    df = df[REQUIRED_COLUMNS]
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert(None).dt.normalize()
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["close"]).reset_index(drop=True)


def load_prices(tickers: list[str], mode: str = "mock", start: datetime | None = None,
                end: datetime | None = None) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        if mode == "mock":
            path = _sample_path(ticker)
            if not path.exists():
                raise PriceError(f"No cached price file for {ticker} at {path}")
            df = _normalise(pd.read_csv(path))
        else:
            df = _load_live(ticker, start, end)
        if start is not None:
            df = df[df["date"] >= naive_date(start)]
        if end is not None:
            df = df[df["date"] <= naive_date(end)]
        if df.empty:
            raise PriceError(f"no price rows for {ticker} in the requested window")
        frames[ticker] = df.reset_index(drop=True)
        log.info("prices %-10s %-5s rows=%-4d %s..%s", ticker, mode, len(df),
                 df["date"].iloc[0].date(), df["date"].iloc[-1].date())
    return frames


def _load_live(ticker: str, start: datetime | None, end: datetime | None) -> pd.DataFrame:
    cache = repo_path("data", "cache", f"{ticker}.csv")
    if cache.exists():
        cached = _normalise(pd.read_csv(cache))
        if start is None or cached["date"].iloc[-1] >= naive_date(end or datetime.utcnow()) - pd.Timedelta(days=4):
            log.info("prices %s served from cache %s", ticker, cache)
            return cached
    try:
        import yfinance as yf  # lazy: only live mode needs it
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise PriceError("yfinance is not installed; run `pip install -r requirements.txt`") from exc
    raw = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d") if start else None,
        end=end.strftime("%Y-%m-%d") if end else None,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if raw is None or raw.empty:
        raise PriceError(f"yfinance returned no rows for {ticker}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]
    raw = raw.reset_index().rename(columns={"Date": "date", "Open": "open", "High": "high",
                                            "Low": "low", "Close": "close", "Volume": "volume"})
    df = _normalise(raw)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df
