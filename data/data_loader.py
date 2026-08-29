"""
Data loading utilities for rough-volatility research.

Provides OHLC loading via Massive REST API and Oxford-Man realized-volatility
library ingestion.
"""

import io
import os
import pathlib
import sys
import warnings
import zipfile
from typing import Optional

import numpy as np
import pandas as pd
import requests

try:
    from massive import RESTClient
except ImportError:
    RESTClient = None  # type: ignore


# ---------------------------------------------------------------------------
# Massive OHLC loader
# ---------------------------------------------------------------------------

def load_ohlc_massive(
    ticker: str,
    from_date: str,
    to_date: str,
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    """Load daily OHLC data from Massive REST API.

    Parameters
    ----------
    ticker:    Massive-compatible ticker symbol.
    from_date: Start date string, e.g. '2000-01-01'.
    to_date:   End date string, e.g. '2015-04-30'.
    api_key:   Massive API key; defaults to MASSIVE_TOKEN env var.

    Returns
    -------
    DataFrame indexed by date with columns [open, high, low, close].
    """
    if RESTClient is None:
        raise ImportError("massive package is not installed.")

    key = api_key or os.getenv("MASSIVE_API_KEY") or os.getenv("MASSIVE_TOKEN") or ""
    client = RESTClient(api_key=key)

    aggs = []
    try:
        for bar in client.list_aggs(
            ticker=ticker,
            multiplier=1,
            timespan="day",
            from_=from_date,
            to=to_date,
            limit=50000,
            adjusted=True,
        ):
            aggs.append(bar)
    except Exception as exc:
        warnings.warn(f"[data_loader] Massive API error for {ticker}: {exc}")
        return pd.DataFrame(columns=["open", "high", "low", "close"])

    if not aggs:
        warnings.warn(f"[data_loader] No data returned for {ticker}.")
        return pd.DataFrame(columns=["open", "high", "low", "close"])

    rows = []
    for bar in aggs:
        rows.append(
            {
                "date": pd.Timestamp(bar.timestamp, unit="ms"),
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
            }
        )

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").drop_duplicates("date").dropna()
    df = df.set_index("date")
    # Basic OHLC sanity: high >= low
    mask = df["high"] >= df["low"]
    n_bad = (~mask).sum()
    if n_bad > 0:
        warnings.warn(f"[data_loader] {n_bad} rows with high < low dropped for {ticker}.")
        df = df[mask]
    return df[["open", "high", "low", "close"]]


# ---------------------------------------------------------------------------
# Oxford-Man RV loader
# ---------------------------------------------------------------------------

_OXFORD_URLS = [
    "https://realized.oxford-man.ox.ac.uk/images/oxfordmanrealizedvolatilityindices.zip",
    "https://raw.githubusercontent.com/oxford-man-institute/oxfordmanrealizedvolatilityindices/main/oxfordmanrealizedvolatilityindices.csv",
]


def load_oxford_man_rv(
    symbol: str = ".SPX",
    cache_path: str = "data/oxford_man_rv.csv",
) -> pd.DataFrame:
    """Download and parse the Oxford-Man Realized Library.

    Tries multiple known URLs for the Oxford-Man realized volatility index zip.
    The field used is ``rv5`` (5-minute realized variance, daily units, not
    annualized). Realized volatility is returned as ``rv = sqrt(rv5)``.

    Returns an **empty** DataFrame if all remote sources fail; the caller must
    decide whether to fall back to a synthetic proxy.

    Parameters
    ----------
    symbol:     Oxford-Man index symbol, e.g. '.SPX' for S&P 500.
    cache_path: Local CSV cache path.

    Returns
    -------
    DataFrame indexed by date with columns [rv5, rv], or empty if unavailable.
    """
    # Try loading from cache first
    raw: pd.DataFrame | None = None
    if os.path.exists(cache_path):
        try:
            raw = pd.read_csv(cache_path, index_col=0, parse_dates=True, low_memory=False)
        except Exception:
            raw = None

    if raw is None:
        for url in _OXFORD_URLS:
            print(f"[data_loader] Trying Oxford-Man source: {url}")
            try:
                resp = requests.get(url, timeout=30)
                resp.raise_for_status()
                content_type = resp.headers.get("Content-Type", "")
                if "zip" in content_type or url.endswith(".zip"):
                    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                        if not csv_names:
                            continue
                        with zf.open(csv_names[0]) as f:
                            raw = pd.read_csv(f, index_col=0, parse_dates=True, low_memory=False)
                else:
                    raw = pd.read_csv(io.StringIO(resp.text), index_col=0, parse_dates=True, low_memory=False)
                os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
                raw.to_csv(cache_path)
                print(f"[data_loader] Cached Oxford-Man data to {cache_path}.")
                break
            except Exception as exc:
                warnings.warn(f"[data_loader] Failed source {url}: {exc}")
                continue

    if raw is None or raw.empty:
        warnings.warn(
            "[data_loader] All Oxford-Man sources unavailable. "
            "Caller should use a synthetic RV proxy (e.g. Yang-Zhang)."
        )
        return pd.DataFrame(columns=["rv5", "rv"])

    # Filter to the requested symbol
    if "Symbol" in raw.columns:
        df_sym = raw[raw["Symbol"] == symbol].copy()
    else:
        df_sym = raw.copy()

    if df_sym.empty:
        warnings.warn(f"[data_loader] Symbol '{symbol}' not found in Oxford-Man data.")
        return pd.DataFrame(columns=["rv5", "rv"])

    df_sym.index = pd.to_datetime(df_sym.index, errors="coerce")
    df_sym = df_sym[df_sym.index.notna()].sort_index()

    if "rv5" not in df_sym.columns:
        candidates = [c for c in df_sym.columns if "rv5" in c.lower()]
        if candidates:
            df_sym["rv5"] = df_sym[candidates[0]]
        else:
            num_cols = df_sym.select_dtypes(include=[np.number]).columns.tolist()
            if not num_cols:
                warnings.warn("[data_loader] No numeric columns in Oxford-Man data.")
                return pd.DataFrame(columns=["rv5", "rv"])
            warnings.warn(f"[data_loader] 'rv5' column missing; using '{num_cols[0]}' as proxy.")
            df_sym["rv5"] = df_sym[num_cols[0]]

    df_sym["rv5"] = pd.to_numeric(df_sym["rv5"], errors="coerce")
    df_sym = df_sym.dropna(subset=["rv5"])
    df_sym["rv"] = np.sqrt(df_sym["rv5"].clip(lower=0))

    df_out = df_sym[["rv5", "rv"]].copy()
    df_out.index.name = "date"
    return df_out


def build_synthetic_rv_proxy(ohlc_df: pd.DataFrame) -> pd.DataFrame:
    """Build a synthetic RV proxy from OHLC when Oxford-Man data is unavailable.

    Uses the Yang-Zhang (2000) estimator as the benchmark.  YZ is the
    minimum-variance unbiased daily OHLC estimator and serves as a reasonable
    realized-volatility proxy when intraday RV is not accessible.

    Method documented as "Yang-Zhang synthetic proxy" in all outputs.

    Parameters
    ----------
    ohlc_df: DataFrame with columns [open, high, low, close].

    Returns
    -------
    DataFrame indexed by date with columns [rv5, rv] matching the Oxford-Man schema.
    """
    _root = str(pathlib.Path(__file__).parent.parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from src.estimators import yang_zhang_variance  # noqa: PLC0415

    o = ohlc_df["open"]
    h = ohlc_df["high"]
    l = ohlc_df["low"]
    c = ohlc_df["close"]

    rv5 = yang_zhang_variance(o, h, l, c)  # YZ variance (daily units)
    rv = np.sqrt(rv5.clip(lower=0))

    out = pd.DataFrame({"rv5": rv5, "rv": rv}, index=ohlc_df.index)
    out.index.name = "date"
    return out


# ---------------------------------------------------------------------------
# Asset ticker mapping
# ---------------------------------------------------------------------------

def get_asset_ticker_map() -> dict:
    """Return mapping from paper asset names to Massive/ETF tickers.

    International indices are approximated by US-listed ETFs because
    Massive covers US equities. This is documented as a proxy choice.
    """
    return {
        "SP100": "SPY",     # S&P 500 ETF proxy for S&P 100
        "IBEX35": "EWP",    # iShares MSCI Spain ETF
        "HSI": "EWH",       # iShares MSCI Hong Kong ETF
        "MEXBOL": "EWW",    # iShares MSCI Mexico ETF
        "FTSE100": "EWU",   # iShares MSCI United Kingdom ETF
        "ASX200": "EWA",    # iShares MSCI Australia ETF
        "TOTAL": "TOT",     # TotalEnergies SE ADR (2005-2015 ticker)
        "XIN9I": "FXI",     # iShares China Large-Cap ETF
        "SHSZ300": "MCHI",  # iShares MSCI China ETF
        "BCOM": "GSG",      # iShares S&P GSCI Commodity ETF
        "INDU": "DIA",      # SPDR Dow Jones Industrial Average ETF
        "USDEUR": "FXE",    # Invesco CurrencyShares Euro Trust
        "IBOV": "EWZ",      # iShares MSCI Brazil ETF
        "MICROSOFT": "MSFT",
        "GOOGLE": "GOOG",
        "SP400": "MDY",     # SPDR S&P MidCap 400 ETF
    }


def load_all_assets(
    from_date: str,
    to_date: str,
    api_key: Optional[str] = None,
) -> dict:
    """Load daily OHLC for all 16 paper assets.

    Parameters
    ----------
    from_date: Start date string.
    to_date:   End date string.
    api_key:   Massive API key.

    Returns
    -------
    Dict mapping asset_name -> DataFrame with OHLC.
    """
    ticker_map = get_asset_ticker_map()
    asset_data: dict = {}

    for asset, ticker in ticker_map.items():
        print(f"[data_loader] Loading {asset} ({ticker}) ...")
        try:
            df = load_ohlc_massive(ticker, from_date, to_date, api_key=api_key)
            if df.empty:
                warnings.warn(f"[data_loader] Empty data for {asset} ({ticker}); skipping.")
                continue
            asset_data[asset] = df
            print(f"  -> {len(df)} trading days loaded.")
        except Exception as exc:
            warnings.warn(f"[data_loader] Failed loading {asset} ({ticker}): {exc}")

    return asset_data
