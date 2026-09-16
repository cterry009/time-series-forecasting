"""Modelos de forecasting: SARIMA, baseline naive-estacional, y Prophet (si está disponible)."""

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    import pmdarima as pm
    HAS_PMDARIMA = True
except ImportError:
    HAS_PMDARIMA = False

try:
    from prophet import Prophet
    HAS_PROPHET = True
except ImportError:
    HAS_PROPHET = False


def train_sarima(train: pd.Series, order=None, seasonal_order=None):
    """Entrena un SARIMAX. Si pmdarima está disponible y no se dan órdenes, las
    busca automáticamente con auto_arima; si no, usa (1,1,1)(1,1,1,12) — razonable
    para una serie mensual con tendencia y estacionalidad anual como Air Passengers."""
    if order is None or seasonal_order is None:
        if HAS_PMDARIMA:
            auto_model = pm.auto_arima(
                train, seasonal=True, m=12, suppress_warnings=True,
                error_action="ignore", stepwise=True,
            )
            order = auto_model.order
            seasonal_order = auto_model.seasonal_order
        else:
            order = order or (1, 1, 1)
            seasonal_order = seasonal_order or (1, 1, 1, 12)

    model = SARIMAX(
        train, order=order, seasonal_order=seasonal_order,
        enforce_stationarity=False, enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)
    fitted._order_used = order
    fitted._seasonal_order_used = seasonal_order
    return fitted


def forecast(model, steps: int) -> pd.Series:
    """Pronostica `steps` pasos adelante con un modelo SARIMAX ya entrenado."""
    return model.forecast(steps=steps)


def train_prophet(train: pd.Series):
    """Entrena Prophet. Requiere que la librería esté instalada (best-effort)."""
    if not HAS_PROPHET:
        raise ImportError(
            "prophet no está instalado en este entorno. "
            "Instálalo con `pip install prophet` (requiere compilar cmdstan)."
        )
    df = pd.DataFrame({"ds": train.index, "y": train.values})
    model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    model.fit(df)
    return model


def forecast_prophet(model, steps: int, freq: str = "MS") -> pd.Series:
    future = model.make_future_dataframe(periods=steps, freq=freq)
    pred = model.predict(future)
    return pred.set_index("ds")["yhat"].iloc[-steps:]


def naive_seasonal_forecast(train: pd.Series, steps: int, season_length: int = 12) -> pd.Series:
    """Baseline simple: repite el valor de la misma temporada del ciclo anterior."""
    last_season = train.iloc[-season_length:]
    reps = int(np.ceil(steps / season_length))
    values = np.tile(last_season.values, reps)[:steps]
    last_date = train.index[-1]
    freq = train.index.freq or pd.infer_freq(train.index)
    idx = pd.date_range(start=last_date, periods=steps + 1, freq=freq)[1:]
    return pd.Series(values, index=idx)


def walk_forward_validation(series: pd.Series, initial_train_size: int,
                             horizon: int = 6, step: int = 6,
                             order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)):
    """Ventana deslizante (expanding window): reentrena SARIMA en cada paso usando
    solo datos pasados, pronostica `horizon` pasos adelante, y acumula el error
    por paso-adelante (1..horizon) a lo largo de todos los reentrenamientos."""
    records = []
    train_end = initial_train_size
    while train_end + horizon <= len(series):
        train = series.iloc[:train_end]
        actual = series.iloc[train_end:train_end + horizon]

        model = SARIMAX(
            train, order=order, seasonal_order=seasonal_order,
            enforce_stationarity=False, enforce_invertibility=False,
        ).fit(disp=False)
        pred = model.forecast(steps=horizon)

        for h in range(horizon):
            records.append({
                "horizon": h + 1,
                "actual": actual.iloc[h],
                "predicted": pred.iloc[h],
                "abs_error": abs(actual.iloc[h] - pred.iloc[h]),
            })
        train_end += step

    return pd.DataFrame(records)
