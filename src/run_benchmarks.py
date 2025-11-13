"""
RUN_BENCHMARKS.PY
-----------------
Exécute les stratégies de référence sur chaque mode et stocke l'équity curve + métriques.
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from src.analytics import compute_metrics
from src.benchmarks import _load_topk, run_buy_and_hold, run_equal_weight, run_markowitz
from src.config import get_config


STRATEGIES = {
    "equal_weight": run_equal_weight,
    "buy_hold": run_buy_and_hold,
    "markowitz": run_markowitz,
}


def main():
    parser = argparse.ArgumentParser(description="Benchmarks BRVM")
    parser.add_argument("--modes", nargs="*", default=["daily", "weekly", "monthly"])
    args = parser.parse_args()

    for mode in args.modes:
        cfg = get_config(mode)
        topk = _load_topk(cfg, mode)
        for name, fn in STRATEGIES.items():
            print(f"\n=== Benchmark {name} — {mode} ===")
            result = fn(cfg, mode, topk)
            if not result.dates:
                print("⚠️ Aucun résultat (données insuffisantes)")
                continue
            df = pd.DataFrame({"date": result.dates, "equity": result.equity})
            df["return"] = df["equity"].pct_change().fillna(0.0)
            run_dir = os.path.join(cfg.paths.output_dir, "runs", name, mode)
            os.makedirs(run_dir, exist_ok=True)
            df.to_csv(os.path.join(run_dir, "equity_curve.csv"), index=False)
            if result.weights:
                weights_records = []
                for entry in result.weights:
                    date = entry.get("date")
                    for ticker, weight in entry.items():
                        if ticker == "date":
                            continue
                        weights_records.append({"date": date, "ticker": ticker, "weight": weight})
                if weights_records:
                    pd.DataFrame(weights_records).to_csv(os.path.join(run_dir, "weights_history.csv"), index=False)
            if result.turnover:
                pd.DataFrame({"date": result.turnover_dates, "turnover": result.turnover}).to_csv(
                    os.path.join(run_dir, "turnover.csv"), index=False
                )
            metrics = compute_metrics(df["equity"].tolist(), df["return"].tolist(), result.turnover, mode)
            with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
                json.dump(metrics.__dict__, f, indent=2)


if __name__ == "__main__":
    main()
