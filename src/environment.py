"""
ENVIRONMENT.PY
--------------
Environnement Gym-like pour entraîner un agent SAC à gérer un portefeuille
sur la BRVM avec contraintes de CVaR et coûts de transaction.

L'environnement consomme :
    - les prix (DataFrame multi-index Date/Ticker)
    - les indicateurs techniques (DataFrame Date/Ticker -> features)
    - les sélections top-k (dict ou Series Date -> tickers)
et expose un espace d'action continu représentant les poids cibles du portefeuille.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover - fallback pour gym classique
    import gym

from src.config import GlobalConfig, get_config


@dataclass
class EnvironmentData:
    """Paquet de données nécessaires à l'environnement."""

    prices: pd.DataFrame          # DataFrame index Date, colonnes multi ou simples
    indicators: pd.DataFrame      # MultiIndex (Date, Ticker) -> features
    topk: Dict[pd.Timestamp, List[str]]
    mode: str = "daily"


def _prepare_close_matrix(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Convertit le DataFrame de prix preprocessé en matrice Date x Ticker (Close).
    """
    if isinstance(prices.columns, pd.MultiIndex):
        # Format preprocessé : colonnes (Ticker, PriceType)
        close = prices.xs("Close", axis=1, level=-1, drop_level=False)
        close = close.droplevel(-1, axis=1)
    elif isinstance(prices.index, pd.MultiIndex):
        close = prices["Close"].unstack("Ticker")
    else:
        close = prices.copy()
        if "Close" in close.columns and "Ticker" in close.columns:
            close = close.pivot(index="Date", columns="Ticker", values="Close")
    close.columns = [str(col) for col in close.columns]
    close.index = pd.to_datetime(close.index)
    return close.sort_index()


def _prepare_indicator_panel(indicators: pd.DataFrame) -> pd.DataFrame:
    if isinstance(indicators.index, pd.MultiIndex):
        return indicators.sort_index()
    if {"Date", "Ticker"}.issubset(indicators.columns):
        ind = indicators.set_index(["Date", "Ticker"]).sort_index()
        ind.index = pd.MultiIndex.from_arrays(
            [pd.to_datetime(ind.index.get_level_values(0)), ind.index.get_level_values(1)]
        )
        return ind
    raise ValueError("Indicators doivent fournir Date/Ticker.")


class ExecutionEngine:
    """Gère les achats/ventes en parts entières et trace les ordres."""

    def __init__(self, log_dir: str, mode: str):
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, f"trades_{mode}.csv")
        self.records = []

    def execute(self, date, tickers, target_weights, close_prices, cash, transaction_cost):
        """
        Convertit des poids cibles en quantités entières.
        Retourne (quantités, cash restant, turnover, frais totaux).
        """
        capital = cash + np.sum(close_prices * target_weights)
        qty = np.zeros(len(tickers), dtype=np.float32)
        spent = 0.0
        for i, ticker in enumerate(tickers):
            price = close_prices[i]
            if price <= 0 or ticker == "__CASH_PLACEHOLDER__":
                continue
            target_value = max(0.0, target_weights[i]) * capital
            units = int(target_value // price)
            qty[i] = units
            cost = units * price
            spent += cost
            if units > 0:
                self.records.append(
                    {"date": date, "ticker": ticker, "units": units, "price": price, "side": "buy"}
                )
        fees = spent * transaction_cost
        remaining_cash = max(0.0, cash - spent - fees)
        turnover = spent / (capital + 1e-8)
        return qty, remaining_cash, turnover, fees

    def flush(self):
        if not self.records:
            return
        import csv

        write_header = not os.path.exists(self.log_path)
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["date", "ticker", "units", "price", "side"])
            if write_header:
                writer.writeheader()
            writer.writerows(self.records)
        self.records.clear()


class PortfolioEnv(gym.Env):
    """
    Environnement de gestion de portefeuille avec récompense CVaR.

    Observation = concat(features/top-k, poids courants, trésorerie restante).
    Action = vecteur R^k converti en poids via softmax.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        data: EnvironmentData,
        config: Optional[GlobalConfig] = None,
        cvar_alpha: float = 0.1,
    ):
        super().__init__()
        self.cfg = config or get_config(data.mode)
        self.market = data
        self.mode = data.mode
        self.cvar_alpha = cvar_alpha
        self.env_cfg = self.cfg.environment
        self.transaction_cost = self.env_cfg.transaction_cost
        self.top_k = self.cfg.stock_picking.top_k

        self.close_prices = _prepare_close_matrix(data.prices)
        self.indicators = _prepare_indicator_panel(data.indicators)
        self.feature_names = self.indicators.columns.tolist()

        self.rebalancing_dates = sorted(data.topk.keys())
        self.max_steps = len(self.rebalancing_dates) - 1

        self.observation_dim = self.top_k * (len(self.feature_names) + 1) + self.top_k + 1
        self.action_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(self.top_k,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.observation_dim,), dtype=np.float32
        )

        self.current_step = 0
        self.current_weights = np.zeros(self.top_k, dtype=np.float32)
        self.position_units = np.zeros(self.top_k, dtype=np.float32)
        self.cash = self.env_cfg.initial_cash
        self.execution = ExecutionEngine(log_dir=self.cfg.paths.log_dir, mode=self.mode)
        self._rng = np.random.default_rng(self.cfg.seed)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _get_universe(self, date: pd.Timestamp) -> List[str]:
        tickers = self.market.topk.get(date, [])
        if len(tickers) >= self.top_k:
            return tickers[: self.top_k]
        # pad avec actifs fictifs
        padded = tickers + ["__CASH_PLACEHOLDER__"] * (self.top_k - len(tickers))
        return padded

    def _extract_features(self, date: pd.Timestamp, tickers: Sequence[str]) -> np.ndarray:
        feats = []
        for ticker in tickers:
            if ticker == "__CASH_PLACEHOLDER__":
                feats.append(np.zeros(len(self.feature_names)))
                continue
            idx = (date, ticker)
            if idx in self.indicators.index:
                feats.append(self.indicators.loc[idx].values)
            else:
                feats.append(np.zeros(len(self.feature_names)))
        return np.array(feats, dtype=np.float32)

    def _compute_returns(
        self, start: pd.Timestamp, end: pd.Timestamp, tickers: Sequence[str]
    ) -> Tuple[np.ndarray, List[pd.Timestamp]]:
        placeholders = [t for t in tickers if t == "__CASH_PLACEHOLDER__"]
        real_tickers = [t for t in tickers if t != "__CASH_PLACEHOLDER__" and t in self.close_prices.columns]
        closes = self.close_prices.loc[start:end, real_tickers].copy() if real_tickers else pd.DataFrame(
            index=self.close_prices.loc[start:end].index
        )
        if closes.empty or closes.shape[0] < 2:
            daily_pct = pd.DataFrame(0.0, index=self.close_prices.loc[start:end].index, columns=tickers)
        else:
            daily_pct = closes.pct_change().dropna(how="all").fillna(0.0)
        for placeholder in placeholders:
            daily_pct[placeholder] = 0.0
        missing = [t for t in tickers if t not in daily_pct.columns]
        for miss in missing:
            daily_pct[miss] = 0.0
        daily_pct = daily_pct[tickers]
        return daily_pct.values.astype(np.float32), list(daily_pct.index)

    def _portfolio_stats(self, daily_returns: np.ndarray, weights: np.ndarray) -> Tuple[float, float]:
        if daily_returns.size == 0:
            return 0.0, 0.0
        portfolio_ret = daily_returns @ weights
        mean_ret = float(np.mean(portfolio_ret))
        sorted_ret = np.sort(portfolio_ret)
        cut = int(len(sorted_ret) * self.cvar_alpha)
        cut = max(cut, 1)
        cvar = -float(np.mean(sorted_ret[:cut]))
        return mean_ret, cvar

    def _build_observation(
        self,
        features: np.ndarray,
        weights: np.ndarray,
        cash: float,
        recent_returns: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if recent_returns is None or recent_returns.size == 0:
            recent_returns = np.zeros(self.top_k)
        norm_cash = cash / (self.env_cfg.initial_cash + 1e-8)
        state = np.concatenate([features.flatten(), recent_returns.flatten(), weights.flatten(), [norm_cash]])
        return state.astype(np.float32)

    # ------------------------------------------------------------------ #
    # Gym API
    # ------------------------------------------------------------------ #
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.current_step = 0
        self.current_weights = np.zeros(self.top_k, dtype=np.float32)
        self.position_units = np.zeros(self.top_k, dtype=np.float32)
        self.cash = float(self.env_cfg.initial_cash)
        self.equity_history = [(self.rebalancing_dates[0], self.cash)]
        self.turnover_history = []
        self.weights_history = []
        obs = self._observe_current_state()
        return obs, {}

    def _observe_current_state(self):
        date = self.rebalancing_dates[self.current_step]
        tickers = self._get_universe(date)
        feats = self._extract_features(date, tickers)
        obs = self._build_observation(feats, self.current_weights, self.cash)
        return obs

    def step(self, action: np.ndarray):
        assert self.current_step < self.max_steps, "Episode terminé. Appelez reset()."
        date = self.rebalancing_dates[self.current_step]
        next_date = self.rebalancing_dates[self.current_step + 1]
        tickers = self._get_universe(date)

        logits = np.asarray(action, dtype=np.float32)
        exp = np.exp(logits - logits.max())
        target_ratio = exp / (exp.sum() + 1e-8)

        # prix actuels
        close_today = np.array(
            [self.close_prices.loc[date, t] if t in self.close_prices.columns else 0.0 for t in tickers],
            dtype=np.float32,
        )

        qty, remaining_cash, turnover, fees = self.execution.execute(
            date,
            tickers,
            target_ratio,
            close_today,
            self.cash,
            self.transaction_cost,
        )

        portfolio_value = np.dot(qty, close_today) + remaining_cash
        weights = np.divide(qty * close_today, portfolio_value + 1e-8, out=np.zeros_like(qty), where=close_today > 0)

        daily_returns, _ = self._compute_returns(date, next_date, tickers)
        mean_ret, cvar = self._portfolio_stats(daily_returns, weights)
        reward = mean_ret - self.env_cfg.cvar_lambda * cvar - fees / (portfolio_value + 1e-8)

        self.current_weights = weights
        self.position_units = qty
        self.cash = remaining_cash
        self.current_step += 1
        self.equity_history.append((next_date, portfolio_value))
        self.turnover_history.append((next_date, turnover))
        for ticker, weight in zip(tickers, weights):
            self.weights_history.append(
                {"date": next_date, "ticker": ticker, "weight": float(weight)}
            )
        done = self.current_step >= self.max_steps
        next_obs = self._observe_current_state() if not done else np.zeros_like(self.observation_space.low)
        info = {
            "date": date,
            "next_date": next_date,
            "mean_return": mean_ret,
            "cvar": cvar,
            "turnover": turnover,
            "fees": fees,
        }
        return next_obs, float(reward), done, False, info

    def render(self, mode="human"):
        date = self.rebalancing_dates[min(self.current_step, self.max_steps)]
        msg = f"[{date.date()}] Weights: {self.current_weights} Cash: {self.cash:.3f}"
        if mode == "human":
            print(msg)
        return msg

    def close(self):
        if hasattr(self, "execution"):
            self.execution.flush()
        self._export_weights = getattr(self, "weights_history", [])

    def get_weights_history(self):
        return self.weights_history

    def get_turnover_history(self):
        return self.turnover_history

    # ------------------------------------------------------------------ #
    # Construction utilitaire
    # ------------------------------------------------------------------ #
    @staticmethod
    def from_processed_data(config: GlobalConfig, mode: str) -> "PortfolioEnv":
        """Construit l'environnement à partir des fichiers pickle générés."""
        data_dir = config.data.processed_path
        with open(os.path.join(data_dir, config.data.all_data_file), "rb") as f:
            prices = pickle.load(f)
        indicators_path = os.path.join(data_dir, f"indicators_{mode}.pkl")
        topk_path = os.path.join(data_dir, f"topk_{mode}.pkl")
        if not os.path.exists(indicators_path) or not os.path.exists(topk_path):
            raise FileNotFoundError(f"Indicateurs ou top-k manquants pour {mode}.")
        with open(indicators_path, "rb") as f:
            indicators = pickle.load(f)
        with open(topk_path, "rb") as f:
            topk_raw = pickle.load(f)
        if isinstance(topk_raw, dict):
            topk = {pd.Timestamp(k): list(v) for k, v in topk_raw.items()}
        else:
            topk_df = pd.DataFrame(topk_raw)
            topk = {
                pd.Timestamp(idx): list(row["Tickers"])
                for idx, row in topk_df.iterrows()
            }
        env_data = EnvironmentData(prices=prices, indicators=indicators, topk=topk, mode=mode)
        return PortfolioEnv(env_data, config=config)
