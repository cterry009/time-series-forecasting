# time-series-forecasting

[![CI](https://github.com/cterry009/time-series-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/cterry009/time-series-forecasting/actions/workflows/ci.yml)

Forecasting de series de tiempo con **validación temporal correcta** (sin data
leakage): split cronológico, walk-forward validation con ventana deslizante, y
comparación real entre un modelo estadístico clásico (SARIMA) y Prophet.

## Dataset

Air Passengers (1949-1960, mensual). Ver `data/README.md`.

## Estructura

```
src/
  data_processing.py   # load_series, check_stationarity, chronological_split
  models.py             # train_sarima, forecast, train_prophet, forecast_prophet,
                         # naive_seasonal_forecast, walk_forward_validation
  evaluate.py            # compute_metrics, plot_forecast_vs_actual, plot_error_by_horizon
  run_pipeline.py        # corre todo el pipeline end-to-end
results/
  figuras/                # gráficas generadas
  summary_metrics.json    # métricas finales
  walk_forward_results.csv
```

## Uso

```bash
python -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python src\run_pipeline.py
```

## Metodología

- **Split cronológico**: últimas 29 observaciones (≈20%) como test, nunca aleatorio.
- **SARIMA**: orden elegido con `pmdarima.auto_arima` sobre el set de entrenamiento.
- **Prophet**: entrenado con la misma serie de entrenamiento, estacionalidad anual.
- **Walk-forward validation**: ventana expansiva (entrenamiento inicial del 60% de
  los datos), reentrena en cada paso y pronostica 6 pasos adelante, acumulando el
  error por horizonte a lo largo de todas las iteraciones.

## Resultados

Test de estacionariedad (ADF) sobre la serie original: p-value = 0.99 → **no
estacionaria** (tendencia + estacionalidad claras, como se espera de Air Passengers).

Orden SARIMA elegido automáticamente (`auto_arima`): **(1,1,0)(0,1,0,12)**.

| Modelo | MAE | RMSE | MAPE |
|---|---|---|---|
| **SARIMA** | **28.57** | **35.10** | **6.13%** |
| Prophet | 33.90 | 41.33 | 7.72% |
| Baseline naive-estacional | 64.76 | 75.23 | 14.04% |

SARIMA superó a Prophet y al baseline en las tres métricas sobre el holdout
cronológico de 29 meses. Ambos modelos entrenados superan ampliamente al baseline
naive, confirmando que capturan la tendencia además de la estacionalidad.

**Walk-forward validation** (MAE promedio por horizonte, SARIMA):

| Horizonte (meses adelante) | MAE promedio |
|---|---|
| 1 | 17.15 |
| 2 | 15.75 |
| 3 | 15.92 |
| 4 | 19.58 |
| 5 | 19.46 |
| 6 | 21.94 |

El error crece con la distancia de predicción (con una ligera no-monotonía entre
horizontes 1-3, esperable con solo 5 ventanas de validación), confirmando que
pronósticos más lejanos son menos confiables — visible en
`results/figuras/error_by_horizon.png`.

Ver `results/summary_metrics.json` para las métricas completas y
`results/figuras/` para las gráficas (`sarima_vs_actual.png`,
`prophet_vs_actual.png`, `naive_vs_actual.png`, `error_by_horizon.png`).

## Documentación

- [docs/index.html](docs/index.html): página de presentación con el diagrama interactivo del pipeline.
- [docs/ARQUITECTURA.md](docs/ARQUITECTURA.md): módulos, flujo de datos y decisiones de diseño.
- [CHANGELOG.md](CHANGELOG.md): historial de versiones.

## Pruebas

```bash
pip install pytest
python -m pytest tests
```

GitHub Actions las corre en cada push.

## Licencia

[MIT](LICENSE)
