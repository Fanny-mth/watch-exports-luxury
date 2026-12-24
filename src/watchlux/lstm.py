"""LSTM forecasts of next-month returns, pooled across the eight stocks.

Each observation is the sequence of the last SEQ_LEN months of features of
one stock (plus a one-hot code saying which stock it is). One network is
trained on all stocks together, because a single stock has only ~250 months,
far too few for a recurrent network.

The walk-forward scheme is the same as for the other models: train on all
months before a cut-off date, predict the next 12 months, move the cut-off
forward by a year.
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # see notebook 06, first cell
import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config as cfg
from .features import stock_frame

SEQ_LEN = 12
HIDDEN = 16
EPOCHS = 150
PATIENCE = 15
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH = 64
VAL_SHARE = 0.15
SEEDS = (0, 1, 2)


class LSTMRegressor(nn.Module):
    def __init__(self, n_features: int, hidden: int = HIDDEN):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)            # out: (batch, time, hidden)
        return self.head(self.drop(out[:, -1, :])).squeeze(-1)


def make_sequences(panel: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Stack sequences of all stocks.

    Returns X (n, SEQ_LEN, n_features + n_stocks), y (n,), and an index frame
    with the date and stock of each sequence's last month.
    """
    stocks = sorted(panel["stock"].unique())
    X_list, y_list, idx = [], [], []
    for k, stock in enumerate(stocks):
        Xf, y = stock_frame(panel, stock)
        Xs = Xf[cols].to_numpy(dtype=np.float32)
        onehot = np.zeros((len(Xs), len(stocks)), dtype=np.float32)
        onehot[:, k] = 1.0
        Xs = np.hstack([Xs, onehot])
        for t in range(SEQ_LEN - 1, len(Xs)):
            X_list.append(Xs[t - SEQ_LEN + 1: t + 1])
            y_list.append(y.iloc[t])
            idx.append((y.index[t], stock))
    index = pd.DataFrame(idx, columns=["date", "stock"])
    return np.stack(X_list), np.asarray(y_list, dtype=np.float32), index


def _fit_one(X_tr, y_tr, X_val, y_val, seed: int) -> LSTMRegressor:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = LSTMRegressor(X_tr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()
    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    Xv, yv = torch.from_numpy(X_val), torch.from_numpy(y_val)
    best, best_state, wait = np.inf, None, 0
    gen = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), BATCH):
            b = order[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(Xv), yv).item()
        if val < best - 1e-6:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def walk_forward_lstm(panel: pd.DataFrame, cols: list[str],
                      first_cutoff: pd.Timestamp, verbose: bool = True) -> pd.DataFrame:
    """Out-of-sample LSTM predictions for every (date, stock) from `first_cutoff` on.

    Features and the target are standardised with the training window's mean
    and standard deviation only. The last VAL_SHARE of training months (in time
    order) is used for early stopping. Predictions are averaged over SEEDS.
    """
    torch.set_num_threads(1)
    X, y, index = make_sequences(panel, cols)
    n_feat = len(cols)
    dates = index["date"]
    out = []
    cutoff = pd.Timestamp(first_cutoff)
    last = dates.max()
    while cutoff <= last:
        nxt = cutoff + pd.DateOffset(months=cfg.REFIT_EVERY)
        tr = (dates < cutoff).to_numpy()
        te = ((dates >= cutoff) & (dates < nxt)).to_numpy()
        if te.sum() == 0:
            cutoff = nxt
            continue
        # time-ordered validation split inside the training window
        tr_dates = np.sort(dates[tr].unique())
        val_start = tr_dates[int(len(tr_dates) * (1 - VAL_SHARE))]
        fit = tr & (dates < val_start).to_numpy()
        val = tr & (dates >= val_start).to_numpy()

        mu = X[fit][:, :, :n_feat].reshape(-1, n_feat).mean(0)
        sd = X[fit][:, :, :n_feat].reshape(-1, n_feat).std(0) + 1e-8
        y_mu, y_sd = y[fit].mean(), y[fit].std() + 1e-8

        def scale(a):
            a = a.copy()
            a[:, :, :n_feat] = (a[:, :, :n_feat] - mu) / sd
            return a.astype(np.float32)

        preds = []
        for seed in SEEDS:
            m = _fit_one(scale(X[fit]), ((y[fit] - y_mu) / y_sd).astype(np.float32),
                         scale(X[val]), ((y[val] - y_mu) / y_sd).astype(np.float32), seed)
            with torch.no_grad():
                preds.append(m(torch.from_numpy(scale(X[te]))).numpy() * y_sd + y_mu)
        block = index[te].copy()
        block["y"] = y[te]
        block["pred"] = np.mean(preds, axis=0)
        # benchmark on the same months: each stock's mean return before the cut-off
        train_means = pd.Series(y[tr]).groupby(index["stock"][tr].values).mean()
        block["bench"] = block["stock"].map(train_means)
        out.append(block)
        if verbose:
            print(f"  trained on months before {cutoff:%Y-%m} -> predicted {te.sum()} stock-months")
        cutoff = nxt
    return pd.concat(out, ignore_index=True)
