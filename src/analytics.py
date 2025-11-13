"""
ANALYTICS.PY
------------
Calcul et agrégation des métriques de performance pour les runs SAC/benchmarks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class Metrics:
    total_return: float
    annualized_return: float
    volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    cvar_95: float
    turnover: float


def compute_metrics(equity: List[float], returns: List[float], turnover: List[float], freq: str) -> Metrics:
    if not equity:
        return Metrics(0, 0, 0, 0, 0, 0)
    total_return = equity[-1] / equity[0] - 1 if equity[0] != 0 else 0
    ann_factor = {"daily": 252, "weekly": 52, "monthly": 12}.get(freq, 252)
    ret_array = np.array(returns)
    mean = ret_array.mean()
    vol = ret_array.std() * np.sqrt(ann_factor)
    sharpe = mean / (ret_array.std() + 1e-8) * np.sqrt(ann_factor)
    downside = ret_array[ret_array < 0]
    sortino = (
        mean / (downside.std() + 1e-8) * np.sqrt(ann_factor) if downside.size > 0 else sharpe
    )
    annualized_return = (1 + ret_array).prod() ** (ann_factor / max(1, len(ret_array))) - 1
    equity_arr = np.array(equity)
    cummax = np.maximum.accumulate(equity_arr)
    drawdown = (equity_arr - cummax) / (cummax + 1e-8)
    max_dd = drawdown.min()
    losses = np.sort(-ret_array)
    cut = max(1, int(0.05 * len(losses)))
    cvar = losses[:cut].mean() if len(losses) >= cut else losses.mean()
    avg_turnover = float(np.mean(turnover)) if turnover else 0.0
    return Metrics(
        total_return=float(total_return),
        annualized_return=float(annualized_return),
        volatility=float(vol),
        sharpe=float(sharpe),
        sortino=float(sortino),
        max_drawdown=float(max_dd),
        cvar_95=float(cvar),
        turnover=avg_turnover,
    )


def summarize_runs(run_dir: str) -> pd.DataFrame:
    rows = []
    for variant in os.listdir(run_dir):
        variant_path = os.path.join(run_dir, variant)
        if not os.path.isdir(variant_path):
            continue
        for mode in os.listdir(variant_path):
            logs_path = os.path.join(variant_path, mode, "train_logs.json")
            equity_path = os.path.join(variant_path, mode, "equity_curve.csv")
            if not os.path.exists(equity_path):
                continue
            equity_df = pd.read_csv(equity_path)
            metrics = compute_metrics(
                equity_df["equity"].tolist(),
                equity_df["return"].tolist(),
                equity_df.get("turnover", pd.Series(dtype=float)).tolist(),
                mode,
            )
            rows.append(
                {
                    "variant": variant,
                    "mode": mode,
                    "total_return": metrics.total_return,
                    "annualized_return": metrics.annualized_return,
                    "volatility": metrics.volatility,
                    "sharpe": metrics.sharpe,
                    "sortino": metrics.sortino,
                    "max_drawdown": metrics.max_drawdown,
                    "cvar_95": metrics.cvar_95,
                    "turnover": metrics.turnover,
                }
            )
    return pd.DataFrame(rows)


def save_summary(run_dir: str, out_path: str):
    df = summarize_runs(run_dir)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
