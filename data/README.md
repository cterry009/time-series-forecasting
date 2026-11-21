# Dataset

**Air Passengers** — serie mensual clásica (1949-1960) de número de pasajeros de
aerolíneas internacionales. Tiene tendencia creciente clara y estacionalidad anual
marcada, lo que la hace ideal para comparar modelos de forecasting clásicos.

No requiere descarga ni API key: los 144 valores vienen embebidos en
`src/data_processing.py` (`_AIR_PASSENGERS`), los mismos del dataset clásico
`AirPassengers` de R y `statsmodels`.

Columnas: `Month` (fecha, mensual), `Passengers` (número de pasajeros, miles).
