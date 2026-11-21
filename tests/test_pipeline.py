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
