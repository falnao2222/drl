# =============================================================================
# MODULE DE GESTION DES DONNÉES BRVM (STOCK PICKING + INDICATEURS TECHNIQUES)
# =============================================================================
# Objectif :
#   - Charger les données traitées (.pkl)
#   - Générer les dates de rééquilibrage (daily / weekly / monthly)
#   - Sélectionner dynamiquement les Top-K actions
#   - Calculer les indicateurs techniques
#   - Sauvegarder les résultats et logs complets
# =============================================================================

import os
import sys
import pickle
import pandas as pd
import numpy as np
from datetime import timedelta, datetime
from tqdm.auto import tqdm
import ta
from src.config import get_config

# -----------------------------------------------------------------------------
# INITIALISATION DES LOGS
# -----------------------------------------------------------------------------
base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
log_dir = os.path.join(base_path, "logs")
os.makedirs(log_dir, exist_ok=True)

log_file = os.path.join(log_dir, "data_manager_log.txt")
timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

class Tee:
    """Duplique stdout vers terminal + fichier log."""
    def __init__(self, *files):
        self.files = files
    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()

sys.stdout = Tee(sys.stdout, open(log_file, "a", encoding="utf-8"))
sys.stderr = sys.stdout
print(f"\n\n===== LANCEMENT DU SCRIPT ({timestamp}) =====")
print("=============================================\n")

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
# 1️⃣ CALCUL DU TOP-K
# -----------------------------------------------------------------------------
def _calculate_topk_for_date(date, prices_dict, dividendes_by_year, K, window_size, weights):
    """Calcule le Top-K d’actions selon le score composite."""
    week_start = date - timedelta(weeks=window_size)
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
        L = df_window["Volume"].mean()
        last_price = df_window["Close"].iloc[-1]
        dividend_value = prev_year_dividends.get(ticker, 0) if not prev_year_dividends.empty else 0
        D = (dividend_value / last_price) if last_price > 0 else 0
        features.append([mu, sigma, L, D])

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
    top_indices = np.argsort(scores)[::-1][:K]
    return [all_tickers[i] for i in top_indices]

# -----------------------------------------------------------------------------
# 2️⃣ CALCUL DES INDICATEURS TECHNIQUES
# -----------------------------------------------------------------------------
def calculate_indicators(stock_data):
    """Calcule les indicateurs techniques pour un actif."""
    if stock_data is None or stock_data.empty or len(stock_data) < 20:
        return pd.DataFrame([{col: 0.0 for col in INDICATOR_COLS}])

    df = stock_data.copy()
    df = df[['High', 'Low', 'Close', 'Volume']].apply(pd.to_numeric, errors="coerce").dropna()
    if len(df) < 20:
        return pd.DataFrame([{col: 0.0 for col in INDICATOR_COLS}])

    high, low, close, volume = df["High"], df["Low"], df["Close"], df["Volume"]
    data = {col: 0.0 for col in INDICATOR_COLS}

    try: data["MACD"] = ta.trend.MACD(close).macd_diff().iloc[-1]
    except: pass
    try: data["RSI"] = ta.momentum.RSIIndicator(close).rsi().iloc[-1]
    except: pass
    try: data["CCI"] = ta.trend.CCIIndicator(high, low, close).cci().iloc[-1]
    except: pass
    try: data["STOCH_K"] = ta.momentum.StochasticOscillator(high, low, close).stoch().iloc[-1]
    except: pass
    try: data["WILLR"] = ta.momentum.WilliamsRIndicator(high, low, close).williams_r().iloc[-1]
    except: pass
    try:
        bb = ta.volatility.BollingerBands(close)
        data["BB_Upper"], data["BB_Middle"], data["BB_Lower"] = (
            bb.bollinger_hband().iloc[-1],
            bb.bollinger_mavg().iloc[-1],
            bb.bollinger_lband().iloc[-1],
        )
    except: pass
    try: data["EMA"] = ta.trend.EMAIndicator(close).ema_indicator().iloc[-1]
    except: pass
    try: data["ATR"] = ta.volatility.AverageTrueRange(high, low, close).average_true_range().iloc[-1]
    except: pass
    try: data["SAR"] = ta.trend.PSARIndicator(high, low, close).psar().iloc[-1]
    except: pass
    try:
        data["Close_Lag1"], data["Close_Lag3"], data["Close_Lag5"] = (
            close.shift(1).iloc[-1],
            close.shift(3).iloc[-1],
            close.shift(5).iloc[-1],
        )
    except: pass
    try: data["SMA_50"], data["SMA_20"] = close.rolling(50).mean().iloc[-1], close.rolling(20).mean().iloc[-1]
    except: pass
    try: data["OBV"] = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume().iloc[-1]
    except: pass
    try: data["MFI"] = ta.volume.MFIIndicator(high, low, close, volume).money_flow_index().iloc[-1]
    except: pass
    try: data["ADX"] = ta.trend.ADXIndicator(high, low, close).adx().iloc[-1]
    except: pass
    try: data["Volume"] = volume.iloc[-1]
    except: pass

    for k, v in data.items():
        if not np.isfinite(v):
            data[k] = 0.0
    return pd.DataFrame([data])

# -----------------------------------------------------------------------------
# 3️⃣ CLASSE PRINCIPALE DE GESTION
# -----------------------------------------------------------------------------
class BRVMTrainingManager:
    def __init__(self, all_data, dividendes, fundamentals_panel, mode="weekly"):
        cfg = get_config(mode)
        self.cfg = cfg
        self.mode = mode
        self.all_data = all_data
        self.dividendes = dividendes
        self.fundamentals_panel = fundamentals_panel
        self.rebalancing_freq = cfg.stock_picking.rebalancing_modes[mode]
        self.periods = cfg.experiment.periods
        self.available_dates = sorted(all_data.index.get_level_values(0).unique())

        print(f"🏛️ BRVMTrainingManager initialisé ({mode}) — rééquilibrage toutes les {self.rebalancing_freq} sessions.")
        self._summary_log()

    def _find_nearest_available_date(self, target_date):
        available = np.array(self.available_dates)
        future = available[available >= np.datetime64(target_date)]
        return pd.Timestamp(future[0]) if len(future) > 0 else pd.Timestamp(available[-1])

    def generate_rebalancing_dates_for_period(self, period_name):
        if period_name not in self.periods:
            raise ValueError(f"Période '{period_name}' invalide.")
        p = self.periods[period_name]
        start, end = pd.Timestamp(p["start"]), pd.Timestamp(p["end"])

        current = self._find_nearest_available_date(start)
        rebalancing_dates = []
        while current <= end:
            rebalancing_dates.append(current)
            current = self._find_nearest_available_date(current + pd.Timedelta(days=self.rebalancing_freq))
        return rebalancing_dates

    def _summary_log(self):
        summary_lines = ["\n📊 --- RÉSUMÉ DU MODE DE RÉÉQUILIBRAGE ---"]
        for name, info in self.periods.items():
            dates = self.generate_rebalancing_dates_for_period(name)
            summary_lines.append(f"   → {name.capitalize():<10}: {len(dates):>4} dates ({info['start']} → {info['end']})")
        summary = "\n".join(summary_lines)
        print(summary)
        with open(os.path.join(log_dir, "rebalancing_summary.txt"), "a", encoding="utf-8") as f:
            f.write(f"\n\n===== MODE {self.mode.upper()} ({timestamp}) =====\n")
            f.write(summary)
        print(f"📄 Résumé sauvegardé dans logs/rebalancing_summary.txt")

# -----------------------------------------------------------------------------
# 4️⃣ PIPELINE COMPLET + SAUVEGARDE PICKLE
# -----------------------------------------------------------------------------
def run_full_stock_picking(manager, K=10, window_size=12, window_size_indic=70):
    log_topk_path = os.path.join(log_dir, "topk_summary.txt")
    output_dir = os.path.join(base_path, "processed_data")
    os.makedirs(output_dir, exist_ok=True)

    with open(log_topk_path, "a", encoding="utf-8") as f:
        f.write(f"\n\n===== STOCK PICKING {manager.mode.upper()} ({timestamp}) =====\n")
        f.write("=" * 80 + "\n")

    topk_dates, indicators_all = [], []

    for period_name in manager.periods.keys():
        print(f"\n🧮 Période : {period_name.upper()}")
        rebalancing_dates = manager.generate_rebalancing_dates_for_period(period_name)
        print(f"   → {len(rebalancing_dates)} dates de rééquilibrage")

        dividendes = manager.dividendes
        all_data = manager.all_data
        weights = manager.cfg.stock_picking.weights
        prices_dict = {t: all_data[t].reset_index() for t in all_data.columns.get_level_values(0).unique()}

        div_long = dividendes.melt(id_vars=["Year"], var_name="Ticker", value_name="Dividende").dropna(subset=["Year"])
        div_pivot = div_long.pivot_table(index="Ticker", columns="Year", values="Dividende")
        dividendes_by_year = {int(y): div_pivot[y] for y in div_pivot.columns}

        for date in tqdm(rebalancing_dates, desc=f"TOP-K {manager.mode.upper()} {period_name.upper()}"):
            top_k = _calculate_topk_for_date(date, prices_dict, dividendes_by_year, K, window_size, weights)
            topk_dates.append((date, top_k))

            for ticker in top_k:
                df_ticker = prices_dict[ticker]
                window_df = df_ticker[df_ticker["Date"] < date].tail(window_size_indic)
                if not window_df.empty:
                    ind = calculate_indicators(window_df)
                    ind.insert(0, "Ticker", ticker)
                    ind.insert(0, "Date", date)
                    indicators_all.append(ind)

    # Création DataFrames finaux
    topk_dict = {date: tickers for date, tickers in topk_dates}
    indicators_final = pd.concat(indicators_all, ignore_index=True).set_index(["Date", "Ticker"]) if indicators_all else pd.DataFrame()

    # Sauvegarde pickle
    with open(os.path.join(output_dir, f"topk_{manager.mode}.pkl"), "wb") as f:
        pickle.dump(topk_dict, f)
    with open(os.path.join(output_dir, f"indicators_{manager.mode}.pkl"), "wb") as f:
        pickle.dump(indicators_final, f)

    print(f"💾 Top-K sauvegardés dans processed_data/topk_{manager.mode}.pkl")
    print(f"💾 Indicateurs sauvegardés dans processed_data/indicators_{manager.mode}.pkl")

# -----------------------------------------------------------------------------
# 5️⃣ LANCEMENT AUTOMATIQUE DES 3 MODES
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n📦 Chargement des données pré-traitées...")
    cfg = get_config("weekly")
    all_data = pickle.load(open(os.path.join(cfg.data.processed_path, "all_data.pkl"), "rb"))
    dividendes = pickle.load(open(os.path.join(cfg.data.processed_path, "dividendes.pkl"), "rb"))
    fundamentals = pickle.load(open(os.path.join(cfg.data.processed_path, "fundamentals_panel.pkl"), "rb"))

    print("\n=== LANCEMENT DES 3 MODES DE RÉÉQUILIBRAGE ===")
    for mode in ["daily", "weekly", "monthly"]:
        print(f"\n🚀 === DÉMARRAGE DU MODE {mode.upper()} ===")
        try:
            manager = BRVMTrainingManager(all_data, dividendes, fundamentals, mode=mode)
            run_full_stock_picking(manager)
            print(f"✅ FIN DU MODE {mode.upper()}\n")
        except Exception as e:
            print(f"❌ ERREUR pendant le mode {mode.upper()} : {e}")
            continue
    print("\n🎯 Tous les modes exécutés avec succès !")
