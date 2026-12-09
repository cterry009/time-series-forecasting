# time-series-forecasting — Planteamiento del proyecto

**Repositorio:** `personal/time-series-forecasting` (`cterry009`) · **Versión:** 1.0 · **Fecha:** 2026-12-09

## 1. Motivación y problema
Evaluar modelos de pronóstico de series temporales con divisiones aleatorias produce fuga temporal (*data leakage*) y sobreestima el desempeño real. Este proyecto implementa un pipeline estricto con partición cronológica, prueba de estacionariedad ADF y validación *walk-forward* multi-horizonte sobre la serie mensual clásica **Air Passengers (1949–1960)**.

## 2. Objetivos específicos
- **OE1:** Aplicar split cronológico estricto (últimos `29` meses ≈ 20% como holdout) y diagnóstico ADF (`src/data_processing.py`).
- **OE2:** Comparar **SARIMA** seleccionado automáticamente por `pmdarima.auto_arima`, **Prophet** (con estacionalidad anual) y un baseline **naive estacional** (`src/models.py`).
- **OE3:** Medir MAE, RMSE y MAPE en `results/summary_metrics.json` y estudiar la degradación del error a horizontes `1..6` meses mediante *walk-forward validation* con ventana expansiva (`60%` inicial) en `results/walk_forward_results.csv`.
- **OE4:** Reproducir figuras comparativas y pasar `pytest` en cada push mediante GitHub Actions.

## 3. Alcance y reproducibilidad
- **Comandos:**
  ```bash
  venv\Scripts\python src\run_pipeline.py
  python -m pytest tests
  ```
