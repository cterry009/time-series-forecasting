"""Carga, chequeo de estacionariedad y split cronológico de la serie Air Passengers."""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

# Air Passengers: pasajeros mensuales de aerolíneas internacionales, 1949-1960
# (dataset clásico de Box & Jenkins). Embebido para no depender de red.
_AIR_PASSENGERS = [
    112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118,
    115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
    145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166,
    171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
    196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201,
    204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
    242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278,
    284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
    315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336,
    340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
    360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405,
    417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432,
]


def load_series() -> pd.Series:
    """Devuelve la serie Air Passengers indexada por fecha mensual (1949-01 a 1960-12)."""
    dates = pd.date_range(start="1949-01-01", periods=len(_AIR_PASSENGERS), freq="MS")
    series = pd.Series(_AIR_PASSENGERS, index=dates, name="Passengers", dtype=float)
    return series


def check_stationarity(series: pd.Series) -> dict:
    """Corre el test de Dickey-Fuller aumentado e imprime el resultado."""
    result = adfuller(series.dropna())
    p_value = result[1]
    is_stationary = p_value < 0.05
    print(f"ADF Statistic: {result[0]:.4f}")
    print(f"p-value: {p_value:.4f}")
    print("Interpretación:", "serie estacionaria" if is_stationary else "serie NO estacionaria")
    return {"adf_statistic": result[0], "p_value": p_value, "is_stationary": is_stationary}


def chronological_split(series: pd.Series, test_fraction: float = 0.2):
    """Split cronológico: el último `test_fraction` de las fechas va a test. Nunca aleatorio."""
    n_test = int(np.ceil(len(series) * test_fraction))
    n_train = len(series) - n_test
    train = series.iloc[:n_train]
    test = series.iloc[n_train:]
    return train, test
