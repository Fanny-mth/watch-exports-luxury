"""Walk-forward (expanding window) evaluation and out-of-sample statistics.

The model is estimated on months 1..T, predicts months T+1..T+12, is
re-estimated on months 1..T+12, and so on. It therefore never sees the
future, exactly as an investor would not have.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, roc_auc_score

from . import config as cfg


def walk_forward(X: pd.DataFrame, y: pd.Series, make_model: Callable, cols: list[str] | None = None,
                 initial: int = cfg.INITIAL_TRAIN, step: int = cfg.REFIT_EVERY,
                 proba: bool = False, on_fit: Callable | None = None, gap: int = 0) -> pd.Series:
    """Out-of-sample predictions of `make_model()` with an expanding window.

    Row t of X holds information known at the end of month t and y[t] is the
    outcome of month t+1, so the last training target (month T) is already
    known when the prediction for month T+1 is made.

    proba=True returns the predicted probability of class 1 (classifiers).
    on_fit(model, first_test_date, cols) is called after each estimation,
    e.g. to record which variables the Lasso kept.
    gap drops the last `gap` training rows. It is needed when the target spans
    several months (e.g. a 3-month return, gap = 2): the targets of the last
    training rows would otherwise end after the forecast date.
    """
    cols = list(X.columns) if cols is None else cols
    preds = pd.Series(np.nan, index=y.index, dtype=float)
    n = len(y)
    for start in range(initial, n, step):
        stop = min(start + step, n)
        model = make_model()
        model.fit(X.iloc[:start - gap][cols], y.iloc[:start - gap])
        X_test = X.iloc[start:stop][cols]
        if proba:
            classes = list(model.classes_)
            p = model.predict_proba(X_test)
            preds.iloc[start:stop] = p[:, classes.index(1)] if 1 in classes else 0.0
        else:
            preds.iloc[start:stop] = model.predict(X_test)
        if on_fit is not None:
            on_fit(model, y.index[start], cols)
    return preds.dropna()


# --------------------------------------------------------------------------
# Regression statistics
# --------------------------------------------------------------------------
def r2_oos(y: pd.Series, pred: pd.Series, bench: pd.Series) -> float:
    """Out-of-sample R^2 relative to a benchmark (Campbell & Thompson, 2008).

    > 0: the model's squared errors are smaller than the benchmark's.
    """
    idx = pred.index.intersection(bench.index)
    e_m = (y[idx] - pred[idx]) ** 2
    e_b = (y[idx] - bench[idx]) ** 2
    return float(1 - e_m.sum() / e_b.sum())


def newey_west_tstat(f: np.ndarray, lags: int = 3) -> float:
    """t-statistic of the mean of f with Newey-West (HAC) standard errors."""
    f = np.asarray(f, dtype=float)
    n = len(f)
    u = f - f.mean()
    var = u @ u / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        var += 2 * w * (u[k:] @ u[:-k]) / n
    if var <= 0:          # identical forecasts (e.g. the Lasso kept no variable): no difference
        return 0.0
    return float(f.mean() / np.sqrt(var / n))


def clark_west(y: pd.Series, pred_small: pd.Series, pred_big: pd.Series,
               lags: int = 3) -> tuple[float, float]:
    """Clark & West (2007) test: does the bigger (nested) model predict better?

    H0: equal predictive accuracy. One-sided: a small p-value means the
    bigger model's forecasts are significantly better.
    Returns (t-statistic, p-value).
    """
    idx = pred_small.index.intersection(pred_big.index)
    ys, ps, pb = y[idx].values, pred_small[idx].values, pred_big[idx].values
    f = (ys - ps) ** 2 - ((ys - pb) ** 2 - (ps - pb) ** 2)
    t = newey_west_tstat(f, lags)
    return t, float(1 - stats.norm.cdf(t))


def cumulative_sse_difference(y: pd.Series, bench: pd.Series, pred: pd.Series) -> pd.Series:
    """Cumulative (benchmark SSE - model SSE) over time (Goyal & Welch, 2008).

    Rising: the model is doing better than the benchmark in that period.
    """
    idx = pred.index.intersection(bench.index)
    return ((y[idx] - bench[idx]) ** 2 - (y[idx] - pred[idx]) ** 2).cumsum()


# --------------------------------------------------------------------------
# Classification statistics
# --------------------------------------------------------------------------
def classification_scores(y_true: pd.Series, proba: pd.Series) -> dict[str, float]:
    """Accuracy (threshold 0.5) and AUC of predicted probabilities of 'up'."""
    idx = proba.index
    yt = y_true[idx].astype(int)
    out = {"accuracy": accuracy_score(yt, (proba >= 0.5).astype(int)), "n": len(idx)}
    out["auc"] = roc_auc_score(yt, proba) if yt.nunique() == 2 else np.nan
    return out


def binomial_pvalue(correct_model: np.ndarray, correct_bench: np.ndarray) -> float:
    """One-sided sign test on months where exactly one of the two is right.

    Small p-value: the model is right significantly more often than the benchmark.
    """
    a = int(np.sum(correct_model & ~correct_bench))
    b = int(np.sum(~correct_model & correct_bench))
    if a + b == 0:
        return np.nan
    return float(stats.binomtest(a, a + b, 0.5, alternative="greater").pvalue)


def stars(p: float) -> str:
    if p is None or np.isnan(p):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
