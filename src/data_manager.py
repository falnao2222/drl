"""
Gestionnaire de données BRVM pour le stock picking dynamique et les indicateurs.

Ce module charge les données prétraitées, génère les dates de rééquilibrage
par fréquence (daily/weekly/monthly), calcule les Top-K actions retenues et
les indicateurs techniques associés, tout en journalisant l'exécution.
"""

import os
import sys
import pickle
from contextlib import contextmanager
from datetime import timedelta, datetime
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import ta
from tqdm.auto import tqdm

from src.config import get_config, GlobalConfig

# -----------------------------------------------------------------------------
# CONSTANTES GLOBALES
# -----------------------------------------------------------------------------
INDICATOR_COLS = [
    "MACD", "RSI", "CCI", "STOCH_K", "WILLR",
    "BB_Upper", "BB_Middle", "BB_Lower",
    "EMA", "ATR", "SAR",
    "Close_Lag1", "Close_Lag3", "Close_Lag5",
    "SMA_50", "SMA_20", "OBV", "MFI", "ADX", "Volume"
]


# -----------------------------------------------------------------------------
# LOGGING UTILITIES
# -----------------------------------------------------------------------------
class Tee:
    """Duplique stdout/stderr vers un fichier tout en conservant l'affichage console."""

    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


@contextmanager
def tee_stdout(log_path: str):
    """Redirige stdout/stderr vers un fichier le temps d'un bloc."""
    log_stream = open(log_path, "a", encoding="utf-8")
    tee = Tee(sys.stdout, log_stream)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = tee, tee
    try:
        yield
    finally:
        sys.stdout, sys.stderr = original_stdout, original_stderr
        log_stream.close()


# -----------------------------------------------------------------------------
# 1️⃣ CALCUL DU TOP-K
# -----------------------------------------------------------------------------
def _calculate_topk_for_date(
    date: pd.Timestamp,
    prices_dict: Dict[str, pd.DataFrame],
    dividendes_by_year: Dict[int, pd.Series],
    k: int,
    window_size_weeks: int,
    weights: Dict[str, float],
) -> List[str]:
    """Calcule le Top-K d’actions selon le score composite."""
    week_start = date - timedelta(weeks=window_size_weeks)
    all_tickers = list(prices_dict.keys())
    features, valid_mask = [], []
    prev_year_dividends = dividendes_by_year.get(date.year - 1, pd.Series(dtype=float))

    for ticker in all_tickers:
        df = prices_dict[ticker]
        df_window = df[(df["Date"] >= week_start) & (df["Date"] < date)]
        if len(df_window) < 2:
            features.append([np.nan] * 4)
            valid_mask.append(0)
            continue

        valid_mask.append(1)
        mu = (df_window["Close"].iloc[-1] / df_window["Close"].iloc[0]) - 1 if df_window["Close"].iloc[0] > 0 else 0
        sigma = df_window["Close"].pct_change(fill_method=None).std()
        liquidity = df_window["Volume"].mean()
        last_price = df_window["Close"].iloc[-1]
        dividend_value = prev_year_dividends.get(ticker, 0) if not prev_year_dividends.empty else 0
        dividend_yield = (dividend_value / last_price) if last_price > 0 else 0
        features.append([mu, sigma, liquidity, dividend_yield])

    features = np.nan_to_num(np.array(features))
    valid_mask = np.array(valid_mask, dtype=bool)
    ranks = np.full_like(features, 0.0)
    for j in range(features.shape[1]):
        col = features[:, j]
        valid_feature_mask = valid_mask & (col != 0)
        if valid_feature_mask.sum() > 0:
            ranks[valid_feature_mask, j] = pd.Series(col[valid_feature_mask]).rank(pct=True)

    scores = (
        weights["mu"] * ranks[:, 0]
        - weights["sigma"] * ranks[:, 1]
        + weights["L"] * ranks[:, 2]
        + weights["D"] * ranks[:, 3]
    )
    scores[~valid_mask] = -np.inf
    top_indices = np.argsort(scores)[::-1][:k]
    return [all_tickers[i] for i in top_indices]


# -----------------------------------------------------------------------------
# 2️⃣ CALCUL DES INDICATEURS TECHNIQUES
# -----------------------------------------------------------------------------
def calculate_indicators(stock_data: pd.DataFrame) -> pd.DataFrame:
    """Calcule les indicateurs techniques pour un actif."""
    if stock_data is None or stock_data.empty or len(stock_data) < 20:
        return pd.DataFrame([{col: 0.0 for col in INDICATOR_COLS}])

    df = stock_data.copy()
    df = df[["High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(df) < 20:
        return pd.DataFrame([{col: 0.0 for col in INDICATOR_COLS}])

    high, low, close, volume = df["High"], df["Low"], df["Close"], df["Volume"]
    data = {col: 0.0 for col in INDICATOR_COLS}

    try:
        data["MACD"] = ta.trend.MACD(close).macd_diff().iloc[-1]
    except Exception:
        pass
    try:
        data["RSI"] = ta.momentum.RSIIndicator(close).rsi().iloc[-1]
    except Exception:
        pass
    try:
        data["CCI"] = ta.trend.CCIIndicator(high, low, close).cci().iloc[-1]
    except Exception:
        pass
    try:
        data["STOCH_K"] = ta.momentum.StochasticOscillator(high, low, close).stoch().iloc[-1]
    except Exception:
        pass
    try:
        data["WILLR"] = ta.momentum.WilliamsRIndicator(high, low, close).williams_r().iloc[-1]
    except Exception:
        pass
    try:
        bb = ta.volatility.BollingerBands(close)
        data["BB_Upper"] = bb.bollinger_hband().iloc[-1]
        data["BB_Middle"] = bb.bollinger_mavg().iloc[-1]
        data["BB_Lower"] = bb.bollinger_lband().iloc[-1]
    except Exception:
        pass
    try:
        data["EMA"] = ta.trend.EMAIndicator(close).ema_indicator().iloc[-1]
    except Exception:
        pass
    try:
        data["ATR"] = ta.volatility.AverageTrueRange(high, low, close).average_true_range().iloc[-1]
    except Exception:
        pass
    try:
        data["SAR"] = ta.trend.PSARIndicator(high, low, close).psar().iloc[-1]
    except Exception:
        pass
    try:
        data["Close_Lag1"] = close.shift(1).iloc[-1]
        data["Close_Lag3"] = close.shift(3).iloc[-1]
        data["Close_Lag5"] = close.shift(5).iloc[-1]
    except Exception:
        pass
    try:
        data["SMA_50"] = close.rolling(50).mean().iloc[-1]
        data["SMA_20"] = close.rolling(20).mean().iloc[-1]
    except Exception:
        pass
    try:
        data["OBV"] = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume().iloc[-1]
    except Exception:
        pass
    try:
        data["MFI"] = ta.volume.MFIIndicator(high, low, close, volume).money_flow_index().iloc[-1]
    except Exception:
        pass
    try:
        data["ADX"] = ta.trend.ADXIndicator(high, low, close).adx().iloc[-1]
    except Exception:
        pass
    try:
        data["Volume"] = volume.iloc[-1]
    except Exception:
        pass

    for key, value in data.items():
        if not np.isfinite(value):
            data[key] = 0.0
    return pd.DataFrame([data])


# -----------------------------------------------------------------------------
# 3️⃣ CLASSE PRINCIPALE DE GESTION
# -----------------------------------------------------------------------------
class BRVMTrainingManager:
    """Orchestre la génération des dates et du scoring pour une fréquence donnée."""

    def __init__(
        self,
        cfg: GlobalConfig,
        all_data: pd.DataFrame,
        dividendes: pd.DataFrame,
        fundamentals_panel: pd.DataFrame,
        mode: str,
        log_dir: str,
    ):
        self.cfg = cfg
        self.mode = mode
        self.all_data = all_data
        self.dividendes = dividendes
        self.fundamentals_panel = fundamentals_panel
        self.log_dir = log_dir
        self.rebalancing_freq = cfg.stock_picking.rebalancing_modes[mode]
        self.periods = cfg.experiment.periods
        self.available_dates = sorted(all_data.index.get_level_values(0).unique())

        print(
            f"🏛️ BRVMTrainingManager initialisé ({mode}) — "
            f"rééquilibrage toutes les {self.rebalancing_freq} sessions."
        )
        self._summary_log()

    def _find_nearest_available_date(self, target_date: pd.Timestamp) -> pd.Timestamp:
        available = np.array(self.available_dates)
        future = available[available >= np.datetime64(target_date)]
        return pd.Timestamp(future[0]) if len(future) > 0 else pd.Timestamp(available[-1])

    def generate_rebalancing_dates_for_period(self, period_name: str) -> List[pd.Timestamp]:
        if period_name not in self.periods:
            raise ValueError(f"Période '{period_name}' invalide.")
        p = self.periods[period_name]
        start, end = pd.Timestamp(p["start"]), pd.Timestamp(p["end"])

        current = self._find_nearest_available_date(start)
        rebalancing_dates = []
        while current <= end:
            rebalancing_dates.append(current)
            current = self._find_nearest_available_date(
                current + pd.Timedelta(days=self.rebalancing_freq)
            )
        return rebalancing_dates

    def _summary_log(self):
        summary_lines = ["\n📊 --- RÉSUMÉ DU MODE DE RÉÉQUILIBRAGE ---"]
        for name, info in self.periods.items():
            dates = self.generate_rebalancing_dates_for_period(name)
            summary_lines.append(
                f"   → {name.capitalize():<10}: {len(dates):>4} dates ({info['start']} → {info['end']})"
            )
        summary = "\n".join(summary_lines)
        print(summary)
        os.makedirs(self.log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(os.path.join(self.log_dir, "rebalancing_summary.txt"), "a", encoding="utf-8") as f:
            f.write(f"\n\n===== MODE {self.mode.upper()} ({timestamp}) =====\n")
            f.write(summary)
        print("📄 Résumé sauvegardé dans logs/rebalancing_summary.txt")


# -----------------------------------------------------------------------------
# 4️⃣ PIPELINE COMPLET + SAUVEGARDE PICKLE
# -----------------------------------------------------------------------------
def run_full_stock_picking(
    manager: BRVMTrainingManager,
    output_dir: str,
    log_dir: str,
    top_k: Optional[int] = None,
    window_size_weeks: Optional[int] = None,
    window_size_indic: int = 70,
):
    """Exécute le stock picking pour toutes les périodes d'un manager."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_topk_path = os.path.join(log_dir, "topk_summary.txt")

    with open(log_topk_path, "a", encoding="utf-8") as f:
        f.write(f"\n\n===== STOCK PICKING {manager.mode.upper()} ({timestamp}) =====\n")
        f.write("=" * 80 + "\n")

    cfg_stock = manager.cfg.stock_picking
    k = top_k or cfg_stock.top_k
    window_size = window_size_weeks or cfg_stock.window_size_weeks

    topk_records: List[Dict[str, object]] = []
    indicators_all: List[pd.DataFrame] = []

    dividendes = manager.dividendes
    all_data = manager.all_data
    weights = cfg_stock.weights
    prices_dict = {
        ticker: all_data[ticker].reset_index()
        for ticker in all_data.columns.get_level_values(0).unique()
    }

    div_long = dividendes.melt(id_vars=["Year"], var_name="Ticker", value_name="Dividende").dropna(
        subset=["Year"]
    )
    div_long["Year"] = div_long["Year"].astype(int)
    div_pivot = div_long.pivot_table(index="Ticker", columns="Year", values="Dividende", aggfunc="sum")
    dividendes_by_year = {int(year): div_pivot[year] for year in div_pivot.columns}

    for period_name in manager.periods.keys():
        print(f"\n🧮 Période : {period_name.upper()}")
        rebalancing_dates = manager.generate_rebalancing_dates_for_period(period_name)
        print(f"   → {len(rebalancing_dates)} dates de rééquilibrage")

        for date in tqdm(rebalancing_dates, desc=f"TOP-K {manager.mode.upper()} {period_name.upper()}"):
            tickers = _calculate_topk_for_date(
                date, prices_dict, dividendes_by_year, k, window_size, weights
            )
            topk_records.append(
                {
                    "Date": date,
                    "Mode": manager.mode,
                    "Period": period_name,
                    "Tickers": tickers,
                }
            )

            for ticker in tickers:
                df_ticker = prices_dict[ticker]
                window_df = df_ticker[df_ticker["Date"] < date].tail(window_size_indic)
                if window_df.empty:
                    continue
                ind = calculate_indicators(window_df)
                ind.insert(0, "Ticker", ticker)
                ind.insert(0, "Date", date)
                ind.insert(0, "Mode", manager.mode)
                ind.insert(0, "Period", period_name)
                indicators_all.append(ind)

    topk_df = pd.DataFrame(topk_records)
    indicators_final = (
        pd.concat(indicators_all, ignore_index=True).set_index(["Date", "Ticker"])
        if indicators_all
        else pd.DataFrame()
    )

    with open(os.path.join(output_dir, f"topk_{manager.mode}.pkl"), "wb") as f:
        pickle.dump(topk_df, f)
    with open(os.path.join(output_dir, f"indicators_{manager.mode}.pkl"), "wb") as f:
        pickle.dump(indicators_final, f)

    print(f"💾 Top-K sauvegardés dans processed_data/topk_{manager.mode}.pkl")
    print(f"💾 Indicateurs sauvegardés dans processed_data/indicators_{manager.mode}.pkl")


# -----------------------------------------------------------------------------
# 5️⃣ UTILITAIRES / CHARGEMENT
# -----------------------------------------------------------------------------
def load_processed_data(data_cfg) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Charge les fichiers nécessaires au pipeline de stock picking."""
    required_files = [
        data_cfg.all_data_file,
        data_cfg.dividends_file,
        data_cfg.fundamentals_file,
    ]
    outputs = []
    for fname in required_files:
        path = os.path.join(data_cfg.processed_path, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Fichier requis introuvable : {path}")
        with open(path, "rb") as f:
            outputs.append(pickle.load(f))
    return tuple(outputs)  # type: ignore[return-value]


def run_data_manager(
    modes: Optional[Sequence[str]] = None,
    window_size_weeks: Optional[int] = None,
    window_size_indic: int = 70,
):
    """Point d'entrée programmatique pour générer Top-K et indicateurs."""
    if not modes:
        modes = ["daily", "weekly", "monthly"]

    base_cfg = GlobalConfig()
    paths_cfg = base_cfg.paths
    data_cfg = base_cfg.data

    os.makedirs(paths_cfg.log_dir, exist_ok=True)
    log_file = os.path.join(paths_cfg.log_dir, "data_manager_log.txt")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"\n\n===== LANCEMENT DU DATA MANAGER ({timestamp}) =====\n")
        f.write("===============================================\n")

    all_data, dividendes, fundamentals = load_processed_data(data_cfg)

    with tee_stdout(log_file):
        print(f"\n📦 Données chargées depuis {data_cfg.processed_path}")
        for mode in modes:
            try:
                cfg = get_config(mode)
                print(f"\n🚀 === DÉMARRAGE DU MODE {mode.upper()} ===")
                manager = BRVMTrainingManager(
                    cfg=cfg,
                    all_data=all_data,
                    dividendes=dividendes,
                    fundamentals_panel=fundamentals,
                    mode=mode,
                    log_dir=paths_cfg.log_dir,
                )
                run_full_stock_picking(
                    manager,
                    output_dir=data_cfg.processed_path,
                    log_dir=paths_cfg.log_dir,
                    top_k=cfg.stock_picking.top_k,
                    window_size_weeks=window_size_weeks or cfg.stock_picking.window_size_weeks,
                    window_size_indic=window_size_indic,
                )
                print(f"✅ FIN DU MODE {mode.upper()}\n")
            except Exception as exc:
                print(f"❌ ERREUR pendant le mode {mode.upper()} : {exc}")
        print("\n🎯 Exécution du data manager terminée.")


if __name__ == "__main__":
    run_data_manager()
