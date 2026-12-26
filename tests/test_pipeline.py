"""Pruebas del núcleo del pipeline. No necesitan pmdarima ni Prophet."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_processing import chronological_split, load_series  # noqa: E402
from evaluate import compute_metrics  # noqa: E402
from models import naive_seasonal_forecast  # noqa: E402


def serie(n=48):
    idx = pd.date_range("2020-01-01", periods=n, freq="MS")
    return pd.Series(np.arange(n, dtype=float), index=idx)


def test_load_series_air_passengers():
    s = load_series()
    assert len(s) == 144
    assert s.index[0] == pd.Timestamp("1949-01-01")
    assert s.index[-1] == pd.Timestamp("1960-12-01")
    assert s.iloc[0] == 112


def test_split_cronologico_no_mezcla_el_orden():
    s = serie(50)
    train, test = chronological_split(s, test_fraction=0.2)
    assert len(test) == 10 and len(train) == 40
    assert train.index.max() < test.index.min()
    assert pd.concat([train, test]).equals(s)


def test_naive_estacional_repite_la_ultima_temporada():
    s = serie(24)
    pred = naive_seasonal_forecast(s, steps=15, season_length=12)
    assert len(pred) == 15
    assert list(pred.values[:12]) == list(s.values[-12:])
    assert list(pred.values[12:]) == list(s.values[-12:-9])
    assert pred.index[0] == s.index[-1] + pd.offsets.MonthBegin(1)


def test_metricas_pronostico_perfecto():
    m = compute_metrics([10, 20, 30], [10, 20, 30])
    assert m == {"MAE": 0.0, "RMSE": 0.0, "MAPE": 0.0}


def test_metricas_valores_conocidos():
    m = compute_metrics([100, 200], [110, 180])
    assert m["MAE"] == pytest.approx(15.0)
    assert m["RMSE"] == pytest.approx(np.sqrt((100 + 400) / 2))
    assert m["MAPE"] == pytest.approx(10.0)

def test_split_no_overlap():
    s = serie(60)
    for frac in (0.1, 0.2, 0.33):
        train, test = chronological_split(s, test_fraction=frac)
        assert len(train) > 0 and len(test) > 0
        assert set(train.index).isdisjoint(test.index)
        assert train.index.max() < test.index.min()


def test_walk_forward_no_future_data(monkeypatch):
    import models

    entrenamientos = []

    class SarimaxDoble:
        def __init__(self, endog, *args, **kwargs):
            entrenamientos.append(endog)

        def fit(self, *args, **kwargs):
            return self

        def forecast(self, steps):
            return pd.Series(np.zeros(steps))

    monkeypatch.setattr(models, "SARIMAX", SarimaxDoble)

    s = serie(48)
    horizon, paso = 6, 6
    df = models.walk_forward_validation(s, initial_train_size=24, horizon=horizon, step=paso)

    assert len(entrenamientos) == (48 - 24 - horizon) // paso + 1
    for i, train in enumerate(entrenamientos):
        primero_pronosticado = s.index[len(train)]
        assert train.index.max() < primero_pronosticado
        assert train.equals(s.iloc[: len(train)])
        # lo que se compara contra el pronóstico es justo lo que viene después del train
        assert df["actual"].iloc[i * horizon] == s.iloc[len(train)]
    assert [len(t) for t in entrenamientos] == sorted(len(t) for t in entrenamientos)
