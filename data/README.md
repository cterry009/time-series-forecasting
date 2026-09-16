# Dataset

**Air Passengers** — serie mensual clásica (1949-1960) de número de pasajeros de
aerolíneas internacionales. Tiene tendencia creciente clara y estacionalidad anual
marcada, lo que la hace ideal para comparar modelos de forecasting clásicos.

No requiere API key ni descarga manual: `src/data_processing.py` la carga
directamente desde la URL pública del dataset (mismo CSV usado por R
`AirPassengers` / `statsmodels`), con un respaldo embebido en caso de no haber
conexión a internet.

Columnas: `Month` (fecha, mensual), `Passengers` (número de pasajeros, miles).
