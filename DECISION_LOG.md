# Bitácora de Decisiones Técnicas

## Registro de Decisiones

---

### 2026-06-12 | FASE 1: Setup del Proyecto

**Estado:** Completado

**Decisiones tomadas:**
- **Estructura:** Se adoptó la estructura Cookiecutter Data Science v2 con adaptaciones para series temporales
- **Gestión de dependencias:** `pyproject.toml` (PEP 621) como fuente principal + `requirements.txt` para reproducibilidad
- **Versiones Python:** Requiere Python >=3.11 (compatibilidad con numpy 2.x y pandas 2.2+)
- **Git branching:** main → develop → feature/* con conventional commits
- **Modularidad:** src/ organizado en data/, modeling/, visualization/, utils/

**Librerías seleccionadas:**
| Categoría | Librerías | Justificación |
|-----------|-----------|---------------|
| Data manipulation | pandas, numpy, pyarrow | Estándar de la industria, pyarrow para I/O rápido |
| Visualization | matplotlib, seaborn, plotly, folium | Estática + interactiva + geoespacial |
| ML básico | scikit-learn, statsmodels | Modelos clásicos y series temporales |
| ML avanzado | xgboost, lightgbm, shap | Gradient boosting + interpretabilidad |
| Forecasting | prophet | Captura estacionalidad automáticamente |
| Geoespacial | geopandas, folium | Análisis y visualización de patrones espaciales |
| Optimización | optuna | Hyperparameter tuning eficiente |
| Logging | loguru | Logging más legible que logging estándar |

**Hallazgos del dataset:**
- 146,955 filas, 39+ columnas
- `last_updated` en hora local (formato YYYY-MM-DD HH:MM), requiere conversión a UTC usando `timezone`
- `last_updated_epoch` disponible como referencia UTC directa
- 6 columnas de calidad del aire: CO, O₃, NO₂, SO₂, PM2.5, PM10
- Anomalía detectada: temperatura máxima de 79.3°C (físicamente imposible)
- No hay valores nulos reportados, pero se validará

**Próximos pasos:**
- FASE 2: Data Cleaning - Validación de datos, corrección de anomalías, conversión temporal

---
