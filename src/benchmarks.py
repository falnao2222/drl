"""
BENCHMARKS.PY
--------------
Stratégies de référence (Equal Weight dynamique, Buy & Hold, Markowitz-CVaR approx.)
pour comparer les performances du SAC.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import GlobalConfig
from src.environment import _prepare_close_matrix

__all__ = [
    "StrategyResult",
    "run_equal_weight",
    "run_buy_and_hold",
    "run_markowitz",
    "_load_topk",
]


@dataclass
class StrategyResult:
    dates: List[pd.Timestamp]
    equity: List[float]
    weights: List[Dict[str, float]]
    turnover: List[float]
    turnover_dates: List[pd.Timestamp]


def _load_prices(cfg: GlobalConfig) -> pd.DataFrame:
    path = os.path.join(cfg.data.processed_path, cfg.data.all_data_file)
    with open(path, "rb") as f:
        prices = pd.read_pickle(f)
    return _prepare_close_matrix(prices)


def _load_topk(cfg: GlobalConfig, mode: str) -> Dict[pd.Timestamp, List[str]]:
    path = os.path.join(cfg.data.processed_path, f"topk_{mode}.pkl")
    with open(path, "rb") as f:
        raw = pd.read_pickle(f)
    if isinstance(raw, dict):
        return {pd.Timestamp(k): list(v) for k, v in raw.items()}
    df = pd.DataFrame(raw)
    df["Date"] = pd.to_datetime(df["Date"])
    return {row["Date"]: list(row["Tickers"]) for _, row in df.iterrows()}


def _simulate(close: pd.DataFrame, schedule: Dict[pd.Timestamp, List[str]], weight_fn, initial_cash: float) -> StrategyResult:
    returns = close.pct_change().fillna(0.0)
    dates_sorted = sorted(schedule.keys())
    equity = []
    weights_hist = []
    turnover_hist = []
    turnover_dates = []
    current_weights = pd.Series(0.0, index=close.columns)
    wealth = initial_cash

    for i in range(len(dates_sorted) - 1):
        start, end = dates_sorted[i], dates_sorted[i + 1]
        tickers = [t for t in schedule[start] if t in close.columns]
        if not tickers:
            continue
        target_weights = weight_fn(tickers, returns.loc[:start])
        ser = pd.Series(0.0, index=close.columns)
        ser.loc[target_weights.index] = target_weights.values
        turnover = np.abs(ser - current_weights).sum() / 2
        current_weights = ser
        period_returns = returns.loc[start:end, current_weights.index]
        for date, row in period_returns.iterrows():
            portfolio_ret = float(np.dot(current_weights.values, row.values))
            wealth *= (1 + portfolio_ret)
            equity.append((date, wealth))
        weights_hist.append(
            {"date": end, **{k: float(v) for k, v in current_weights[current_weights > 0].items()}}
        )
        turnover_hist.append(turnover)
        turnover_dates.append(end)

    if not equity:
        return StrategyResult(dates=[], equity=[], weights=[], turnover=[], turnover_dates=[])

    dates, values = zip(*equity)
    return StrategyResult(list(dates), list(values), weights_hist, turnover_hist, turnover_dates)


def equal_weight_strategy(tickers: List[str], _history: pd.DataFrame) -> pd.Series:
    n = len(tickers)
    if n == 0:
        return pd.Series(dtype=float)
    weight = 1.0 / n
    return pd.Series(weight, index=tickers)


def buy_hold_strategy(initial_tickers: List[str]):
    weights = equal_weight_strategy(initial_tickers, None)

    def _fn(tickers: List[str], _history: pd.DataFrame):
        return weights

    return _fn


def markowitz_approx_strategy(tickers: List[str], history: pd.DataFrame) -> pd.Series:
    sub = history[tickers].tail(252)
    cov = sub.cov().values + np.eye(len(tickers)) * 1e-6
    inv = np.linalg.pinv(cov)
    ones = np.ones(len(tickers))
    weights = inv @ ones
    weights = np.maximum(weights, 0)
    if weights.sum() == 0:
        weights = np.ones(len(tickers))
    weights /= weights.sum()
    return pd.Series(weights, index=tickers)


def run_equal_weight(cfg: GlobalConfig, mode: str, topk: Dict[pd.Timestamp, List[str]]) -> StrategyResult:
    close = _load_prices(cfg)
    return _simulate(close, topk, equal_weight_strategy, cfg.environment.initial_cash)


def run_buy_and_hold(cfg: GlobalConfig, mode: str, topk: Dict[pd.Timestamp, List[str]]) -> StrategyResult:
    close = _load_prices(cfg)
    first_date = sorted(topk.keys())[0]
    initial = [t for t in topk[first_date] if t in close.columns]
    strategy = buy_hold_strategy(initial)
    return _simulate(close, topk, strategy, cfg.environment.initial_cash)


def run_markowitz(cfg: GlobalConfig, mode: str, topk: Dict[pd.Timestamp, List[str]]) -> StrategyResult:
    close = _load_prices(cfg)
    def weight_fn(tickers, history):
        return markowitz_approx_strategy(tickers, history)
    return _simulate(close, topk, weight_fn, cfg.environment.initial_cash)
