"""Corre el pipeline completo: carga, estacionariedad, split, SARIMA vs baseline,
walk-forward validation, y guarda métricas/figuras en results/."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from data_processing import load_series, check_stationarity, chronological_split
from models import (
    train_sarima, forecast, naive_seasonal_forecast, walk_forward_validation,
    train_prophet, forecast_prophet, HAS_PROPHET,
)
from evaluate import compute_metrics, plot_forecast_vs_actual, plot_error_by_horizon

RESULTS = Path(__file__).parent.parent / "results"
FIGURAS = RESULTS / "figuras"
FIGURAS.mkdir(parents=True, exist_ok=True)


def main():
    series = load_series()
    print(f"Serie cargada: {len(series)} observaciones, {series.index.min()} a {series.index.max()}")

    print("\n--- Test de estacionariedad (serie original) ---")
    check_stationarity(series)

    print("\n--- Test de estacionariedad (diferenciada, orden 1) ---")
    check_stationarity(series.diff().dropna())

    train, test = chronological_split(series, test_fraction=0.2)
    print(f"\nSplit cronológico: train={len(train)}, test={len(test)} (últimas fechas)")

    print("\n--- Entrenando SARIMA ---")
    sarima_model = train_sarima(train)
    print(f"Orden usado: {sarima_model._order_used}, estacional: {sarima_model._seasonal_order_used}")
    sarima_pred = forecast(sarima_model, steps=len(test))
    sarima_pred.index = test.index
    sarima_metrics = compute_metrics(test.values, sarima_pred.values)
    print("Métricas SARIMA:", sarima_metrics)

    print("\n--- Baseline naive-estacional ---")
    naive_pred = naive_seasonal_forecast(train, steps=len(test))
    naive_pred.index = test.index
    naive_metrics = compute_metrics(test.values, naive_pred.values)
    print("Métricas baseline naive:", naive_metrics)

    plot_forecast_vs_actual(test, sarima_pred, "SARIMA vs. real (holdout cronológico)",
                             str(FIGURAS / "sarima_vs_actual.png"))
    plot_forecast_vs_actual(test, naive_pred, "Baseline naive-estacional vs. real",
                             str(FIGURAS / "naive_vs_actual.png"))

    prophet_metrics = None
    if HAS_PROPHET:
        print("\n--- Entrenando Prophet ---")
        prophet_model = train_prophet(train)
        prophet_pred = forecast_prophet(prophet_model, steps=len(test))
        prophet_pred.index = test.index
        prophet_metrics = compute_metrics(test.values, prophet_pred.values)
        print("Métricas Prophet:", prophet_metrics)
        plot_forecast_vs_actual(test, prophet_pred, "Prophet vs. real (holdout cronológico)",
                                 str(FIGURAS / "prophet_vs_actual.png"))

    print("\n--- Walk-forward validation (SARIMA) ---")
    initial_train_size = int(len(series) * 0.6)
    wf_results = walk_forward_validation(
        series, initial_train_size=initial_train_size, horizon=6, step=6,
        order=sarima_model._order_used, seasonal_order=sarima_model._seasonal_order_used,
    )
    wf_results.to_csv(RESULTS / "walk_forward_results.csv", index=False)
    plot_error_by_horizon(wf_results, str(FIGURAS / "error_by_horizon.png"))
    wf_mae_by_horizon = wf_results.groupby("horizon")["abs_error"].mean().to_dict()
    print("MAE por horizonte (walk-forward):", wf_mae_by_horizon)

    prophet_status = "disponible y usado" if HAS_PROPHET else "NO disponible en este entorno (se comparó contra baseline naive-estacional en su lugar)"

    summary = {
        "sarima_order": list(sarima_model._order_used),
        "sarima_seasonal_order": list(sarima_model._seasonal_order_used),
        "sarima_metrics": sarima_metrics,
        "naive_baseline_metrics": naive_metrics,
        "prophet_metrics": prophet_metrics,
        "walk_forward_mae_by_horizon": {str(k): v for k, v in wf_mae_by_horizon.items()},
        "prophet_status": prophet_status,
    }
    with open(RESULTS / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== RESUMEN ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
