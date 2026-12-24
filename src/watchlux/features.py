"""From raw series to the model-ready panel.

Timing convention (one row = one stock at the end of month t):
    target  y        = log return of the stock over month t+1
    controls         = information known at the end of month t
    export features  = exports of month t - PUBLICATION_LAG - lag, because the
                       customs figures for a month are published during the next month.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg

CONTROL_COLS = ["ret_1m", "mom_12m", "mkt_1m", "fx_usd", "fx_cny", "fx_chf"]


def month_end(df: pd.DataFrame) -> pd.DataFrame:
    """Last available daily price of each calendar month, indexed by month end."""
    out = df.resample("ME").last()
    out.index.name = "date"
    return out


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices).diff()


def market_return(monthly_prices: pd.DataFrame) -> pd.Series:
    """STOXX Europe 600 return; Euro Stoxx 50 only where the first is unavailable."""
    rets = log_returns(monthly_prices[cfg.MARKET_TICKERS])
    mkt = rets[cfg.MARKET_TICKERS[0]]
    for alt in cfg.MARKET_TICKERS[1:]:
        mkt = mkt.fillna(rets[alt])
    return mkt.rename("mkt_1m")


def export_growth(exports: pd.DataFrame, window: int = cfg.GROWTH_WINDOW) -> pd.DataFrame:
    """Year-on-year log growth of rolling `window`-month export sums, per market.

    Comparing each 3-month sum with the same 3 months a year earlier removes
    seasonality (Christmas, Chinese New Year moving between January and February).
    """
    s = exports.rolling(window, min_periods=window).sum()
    g = np.log(s.where(s > 0)) - np.log(s.shift(12).where(s.shift(12) > 0))
    return g.replace([np.inf, -np.inf], np.nan)


def export_features(exports: pd.DataFrame) -> pd.DataFrame:
    """Lagged export growth, named like ``exp_US_l1`` (l = months between export month and t)."""
    g = export_growth(exports)
    cols = {}
    for lag in cfg.EXPORT_LAGS:
        total_lag = cfg.PUBLICATION_LAG + lag
        for market in g.columns:
            cols[f"exp_{market}_l{total_lag}"] = g[market].shift(total_lag)
    return pd.DataFrame(cols)


def build_dataset(daily_prices: pd.DataFrame, exports: pd.DataFrame) -> pd.DataFrame:
    """Long panel: one row per (date, stock) with target, controls and export features."""
    daily_prices = daily_prices.copy()
    for ticker, listed in cfg.LISTING_DATES.items():   # drop quotes before the IPO
        daily_prices.loc[daily_prices.index < pd.Timestamp(listed), ticker] = np.nan
    monthly = month_end(daily_prices)
    # The current month is not over yet: drop it, so that no partial-month
    # return is used as a target.
    last_day = daily_prices.dropna(how="all").index.max()
    if last_day < last_day + pd.offsets.BMonthEnd(0):
        monthly = monthly.iloc[:-1]
    rets = log_returns(monthly)
    mkt = market_return(monthly)
    fx = log_returns(monthly[list(cfg.FX_TICKERS)]).rename(columns=cfg.FX_TICKERS)
    exp = export_features(exports.reindex(columns=list(cfg.MARKETS) + ["TOTAL"]))

    rows = []
    for ticker, name in cfg.STOCK_NAMES.items():
        r = rets[ticker]
        df = pd.DataFrame({
            "y": r.shift(-1),                                   # return over month t+1
            "ret_1m": r,                                        # own return over month t
            "mom_12m": r.rolling(12, min_periods=12).sum(),     # own return over months t-11..t
        })
        df = df.join(mkt).join(fx).join(exp, how="left")
        df.insert(0, "stock", name)
        df.insert(1, "exposure", cfg.EXPOSURE[name])
        # keep months where the stock was listed (no price -> no return)
        df = df[r.notna()]
        rows.append(df)

    panel = pd.concat(rows).reset_index().rename(columns={"index": "date"})
    panel = panel[panel["date"] >= pd.Timestamp(cfg.SAMPLE_START)]
    return panel.sort_values(["stock", "date"]).reset_index(drop=True)


def add_horizon_target(panel: pd.DataFrame, h: int) -> pd.DataFrame:
    """Add `y_{h}m`: the log return over months t+1 .. t+h (sum of h monthly returns)."""
    g = panel.groupby("stock")["y"]
    out = panel.copy()
    out[f"y_{h}m"] = sum(g.shift(-k) for k in range(h))
    return out


def export_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("exp_")]


def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    """The two information sets compared throughout the paper."""
    return {"controls": CONTROL_COLS, "full": CONTROL_COLS + export_cols(df)}


def stock_frame(panel: pd.DataFrame, stock: str,
                target: str = "y") -> tuple[pd.DataFrame, pd.Series]:
    """All features and the target of one stock.

    Rows with a missing value in ANY feature are removed, so that the
    'controls' and 'full' models of a stock are always compared on exactly
    the same months.
    """
    cols = feature_sets(panel)["full"]
    d = panel[panel["stock"] == stock].set_index("date")
    d = d[cols + [target]].dropna()
    return d[cols], d[target]
