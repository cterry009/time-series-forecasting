# Próximo hito (aprobado por Cristo 2026-12-10; tareas afinadas 2026-12-12)

**Hito:** Cerrar el hito de portafolio: repo pulido, versionado y visible (fijado en perfil + enlazado en CV)
**Avance estimado del proyecto:** 75 %

> Las tareas marcadas **(manual)** tocan la cuenta de GitHub o el CV y las hace Cristo (o un agente con su permiso explícito); las demás son locales y las puede hacer un agente.

## Tareas
- [ ] (manual) Completar la metadata del repo en GitHub: descripción corta, topics (time-series, forecasting, sarima, prophet, machine-learning) y website apuntando a la página de GitHub Pages (docs/index.html)
      Criterio: `gh repo view --json description,repositoryTopics,homepageUrl` (desde la raíz del repo) devuelve descripción no vacía, ≥4 topics y homepageUrl no vacío; esa URL responde 200
- [ ] (manual) Fijar el repo como pinned en el perfil de GitHub (máximo 6 pines, incluir time-series-forecasting)
      Criterio: `gh api graphql -f query='{viewer{pinnedItems(first:6){nodes{... on Repository{name}}}}}'` lista `time-series-forecasting`
- [ ] Añadir a `tests/test_pipeline.py` dos tests de ausencia de data leakage: `test_split_no_overlap` (índices de train y test de `chronological_split` disjuntos y `train.index.max() < test.index.min()` para test_fraction 0.1, 0.2 y 0.33) y `test_walk_forward_no_future_data` (con `monkeypatch` sobre `models.SARIMAX` por un doble que registra la serie de entrenamiento y devuelve un forecast constante: en cada reentrenamiento el último índice de train es estrictamente anterior al primer índice pronosticado). Sin tocar `src/`.
      Criterio: `python -m pytest tests -q` pasa (7 tests o más) y `python -m pytest tests -q -k "split_no_overlap or walk_forward_no_future_data"` reporta exactamente 2 passed en menos de 10 s
- [ ] Escribir la sección `## [1.0.0] - <fecha>` en CHANGELOG.md moviendo lo de "[Sin publicar]" y añadiendo los tests de leakage y los resultados (SARIMA MAE 28.57 vs baseline 64.76)
      Criterio: `grep -n "## \[1.0.0\]" CHANGELOG.md` devuelve una línea y la sección "[Sin publicar]" queda vacía o eliminada
- [ ] (manual) Publicar release con tag v1.0.0 incluyendo results/summary_metrics.json y las figuras de results/figuras/
      Criterio: `gh release view v1.0.0 --json tagName,assets` devuelve tagName v1.0.0 y ≥2 assets
- [ ] (manual) Enlazar el proyecto en el CV: sección Proyectos con nombre, una línea de resultado (SARIMA MAE 28.57 vs baseline 64.76) y enlaces a repo y docs
      Criterio: el archivo fuente del CV contiene los dos enlaces y el PDF compilado muestra la entrada; ambos enlaces responden 200
