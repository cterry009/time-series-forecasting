"""Métricas y gráficas de evaluación para forecasting."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error


def _mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def compute_metrics(y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = _mape(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def plot_forecast_vs_actual(actual, predicted, title: str, save_path: str, conf_int=None):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(actual.index, actual.values, label="Real", color="#1f77b4")
    ax.plot(predicted.index, predicted.values, label="Predicción", color="#d62728", linestyle="--")
    if conf_int is not None:
        ax.fill_between(predicted.index, conf_int.iloc[:, 0], conf_int.iloc[:, 1],
                         color="#d62728", alpha=0.15, label="Intervalo de confianza")
    ax.set_title(title)
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Pasajeros")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_error_by_horizon(wf_results, save_path: str):
    """wf_results: DataFrame de walk_forward_validation con columnas horizon, abs_error."""
    by_horizon = wf_results.groupby("horizon")["abs_error"].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(by_horizon.index, by_horizon.values, marker="o", color="#2ca02c")
    ax.set_title("Error promedio (MAE) por horizonte de predicción")
    ax.set_xlabel("Pasos hacia adelante")
    ax.set_ylabel("Error absoluto promedio")
    ax.set_xticks(by_horizon.index)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
