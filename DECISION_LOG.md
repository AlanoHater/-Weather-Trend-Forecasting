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

### 2026-06-12 | FASE 2: Data Cleaning & Validation

**Estado:** Completado

**Decisiones tomadas:**
- **Pipeline de limpieza en 2 pasadas:** Primera pasada para límites físicos, segunda para validación de calidad del aire
- **Sentinel values:** Valores -9999 en columnas de calidad del aire reemplazados con mediana (no eliminados)
- **Outliers de calidad del aire:** Corregidos con mediana en lugar de eliminar filas (preservar datos)
- **Deduplicación:** Basada en (location_name, last_updated_epoch), mantener primera ocurrencia
- **Features temporales:** 15 variables derivadas (year, month, day, hour, season, sin/cos transforms)
- **Columnas redundantes:** Eliminadas 7 columnas imperiales duplicadas (F→C, mph→kph, etc.)

**Hallazgos clave:**
- Dataset muy limpio: solo 7 filas removidas de 146,955 (0.005%)
- Anomalías físicas: 1 temp=79.3°C, 2 presiones fuera de rango, 2 UV index >16, 1 viento >400 kph
- Sentinel values: CO y SO₂ tenían -9999 (dato faltante disfrazado)
- Air quality outliers: 169 filas PM10 negativo, 10 filas PM2.5 >1000
- 1 par duplicado (location, time)
- Sin valores nulos en dataset original
- 55 condiciones climáticas únicas (condition_text)

**Dataset limpio final:**
- Shape: 146,948 filas x 51 columnas
- Rango temporal: 2024-05-16 a 2026-06-12 (756 días)
- Cobertura: 211 países, 268 ubicaciones
- Zonas climáticas: 49.7% tropical, 34.6% templado, 14.7% subtropical, 1.0% subártico
- Sin cobertura polar (latitud máx: ±65.3°)
- Air quality: 98-100% cobertura en todas las métricas

**Próximos pasos:**
- FASE 3: EDA Básico - Análisis exploratorio y visualizaciones

---
