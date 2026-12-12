# Próximo hito (aprobado por Cristo 2026-12-10)

**Hito:** Cerrar el hito de portafolio: repo pulido, versionado y visible (fijado en perfil + enlazado en CV)
**Avance estimado del proyecto:** 75 %

## Tareas
- [ ] Completar la metadata del repo en GitHub: descripción corta, topics (time-series, forecasting, sarima, prophet, machine-learning) y website apuntando a docs/index.html de GitHub Pages
      Criterio: `gh repo view cterry009/time-series-forecasting --json description,repositoryTopics,homepageUrl` devuelve descripción no vacía, ≥4 topics y homepageUrl con la URL de Pages; la página carga en navegador
- [ ] Fijar el repo como pinned en el perfil de GitHub (máximo 6 pines, incluir time-series-forecasting)
      Criterio: `gh api graphql -f query='{user(login:"cterry009"){pinnedItems(first:10){nodes{... on Repository{name}}{{{name}}}}}}'` (o consulta equivalente) lista `time-series-forecasting`; visible en github.com/cterry009
- [ ] Añadir tests que verifiquen la ausencia de data leakage: `chronological_split` no solapa train/test y `walk_forward_validation` nunca entrena con datos posteriores al punto de pronóstico
      Criterio: `python -m pytest tests -q` pasa con ≥2 tests nuevos (`test_split_no_overlap`, `test_walk_forward_no_future_data`) y CI en verde
- [ ] Escribir CHANGELOG.md v1.0.0 y publicar release con tag v1.0.0 incluyendo summary_metrics.json y figuras clave
      Criterio: `git tag -l` muestra v1.0.0 y `gh release view v1.0.0` existe en GitHub con las notas del CHANGELOG
- [ ] Enlazar el proyecto en el CV: sección Proyectos con nombre, una línea de resultado (SARIMA MAE 28.57 vs baseline 64.76) y enlaces a repo y docs
      Criterio: El archivo fuente del CV (cv/*.tex o *.md) contiene los dos enlaces y el PDF compilado muestra la entrada; enlace al repo responde 200
