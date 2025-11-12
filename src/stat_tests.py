# =============================================================================
# MODULE : Tests statistiques et validation des séries / résidus
# =============================================================================

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, acf, ljungbox
from statsmodels.stats.diagnostic import het_arch
from scipy.stats import jarque_bera

class StatisticalTester:
    """Classe pour exécuter des tests statistiques standards sur séries temporelles."""

    def __init__(self, series: pd.Series, name: str = "Serie"):
        self.series = series.dropna()
        self.name = name

    def adf_test(self):
        """Test de stationnarité (ADF)"""
        result = adfuller(self.series)
        return {
            "ADF Statistic": result[0],
            "p-value": result[1],
            "Stationary": result[1] < 0.05
        }

    def ljung_box_test(self, lags: int = 10):
        """Test d'indépendance des résidus (Ljung-Box)"""
        lb_stat, lb_p = ljungbox(self.series, lags=[lags], return_df=False)
        return {
            "Ljung-Box Q": lb_stat[0],
            "p-value": lb_p[0],
            "Independent": lb_p[0] > 0.05
        }

    def arch_test(self, lags: int = 10):
        """Test d'hétéroscédasticité (ARCH test)"""
        stat, p_value, _, _ = het_arch(self.series)
        return {
            "ARCH Stat": stat,
            "p-value": p_value,
            "Homoscedastic": p_value > 0.05
        }

    def jarque_bera_test(self):
        """Test de normalité (Jarque-Bera)"""
        stat, p_value = jarque_bera(self.series)
        return {
            "JB Stat": stat,
            "p-value": p_value,
            "Normal": p_value > 0.05
        }

    def full_report(self):
        """Combine tous les tests et produit un rapport complet."""
        mean_val, std_val = np.mean(self.series), np.std(self.series)
        return {
            "Mean": round(mean_val, 4),
            "Std": round(std_val, 4),
            "ADF": self.adf_test(),
            "Ljung-Box": self.ljung_box_test(),
            "ARCH": self.arch_test(),
            "Jarque-Bera": self.jarque_bera_test(),
            "Valid": (
                abs(mean_val) <= 0.01 and
                0.95 <= std_val <= 1.05 and
                self.ljung_box_test()["Independent"] and
                self.arch_test()["Homoscedastic"]
            )
        }

# Exemple d'utilisation :
# tester = StatisticalTester(residuals, "BOA")
# report = tester.full_report()
# print(report)
