# Historial de cambios

Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/).

## [Sin publicar]

### Agregado
- Página de presentación `docs/index.html` con diagrama interactivo y `docs/ARQUITECTURA.md`.
- Pruebas (`tests/`) y CI en GitHub Actions.
- Licencia MIT.

### Corregido
- `data/README.md` decía que la serie se descarga de una URL; en realidad viene embebida en `data_processing.py`.

## [0.1.0] - 2026-09-16

### Agregado
- Pipeline SARIMA vs. Prophet vs. baseline naive-estacional, con split cronológico y walk-forward.
