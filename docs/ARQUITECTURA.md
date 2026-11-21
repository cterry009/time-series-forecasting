# Arquitectura

```mermaid
flowchart LR
    S[Air Passengers<br>embebida en el código] --> D[data_processing.py<br>carga, ADF, split]
    D --> M[models.py<br>SARIMA, Prophet, naive, walk-forward]
    M --> E[evaluate.py<br>métricas y gráficas]
    E --> R[(results/<br>JSON, CSV, PNG)]
    P[run_pipeline.py] -. orquesta .-> D & M & E
```

| Módulo | Funciones | Qué hace |
|---|---|---|
| `src/data_processing.py` | `load_series`, `check_stationarity`, `chronological_split` | Serie mensual (1949-1960), test ADF y split cronológico (último 20 % a test) |
| `src/models.py` | `train_sarima`, `forecast`, `train_prophet`, `forecast_prophet`, `naive_seasonal_forecast`, `walk_forward_validation` | Los tres modelos y la validación con ventana expansiva |
| `src/evaluate.py` | `compute_metrics`, `plot_forecast_vs_actual`, `plot_error_by_horizon` | MAE, RMSE, MAPE y gráficas |
| `src/run_pipeline.py` | `main` | Corre todo y guarda en `results/` |

## Decisiones

- **Split cronológico, nunca aleatorio:** con series de tiempo, mezclar el orden filtra información del futuro al entrenamiento.
- **Baseline naive-estacional:** sin él no se sabe si un modelo aporta algo; aquí SARIMA lo mejora más de 2 veces en MAE.
- **pmdarima y Prophet opcionales:** `models.py` funciona sin ellos (SARIMA con orden fijo), así el núcleo se prueba con dependencias livianas.
- **Walk-forward:** mide la degradación real del error con el horizonte, que un solo holdout no muestra.

## Pruebas

`tests/` cubre el split cronológico, el baseline y las métricas con series sintéticas pequeñas (no necesitan pmdarima ni Prophet).
