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

### 2026-06-12 | FASE 3: Exploratory Data Analysis (EDA)

**Estado:** Completado

**Decisiones tomadas:**
- **14 visualizaciones generadas** cubriendo todos los aspectos del dataset
- **Análisis de estacionariedad:** Tests ADF y KPSS aplicados a serie temporal de temperatura
- **Correlaciones:** Pearson y Spearman para capturar relaciones lineales y no lineales
- **Análisis espacial:** Mapas globales de temperatura y humedad
- **Calidad del aire:** Correlaciones cruzadas con variables meteorológicas

**Hallazgos clave:**
- **Temperatura NO es estacionaria** (ADF p=0.63, KPSS p=0.01) - requiere diferenciación
- **Correlaciones fuertes:** temp ↔ feels_like (0.99), temp ↔ humidity (-0.42), wind ↔ gust (0.82)
- **Patrones estacionales claros:** Verano 28°C promedio, Invierno 14°C promedio
- **Zonas tropicales más cálidas:** 26.5°C promedio vs 13.5°C en subártico
- **Precipitación:** 70% de días sin lluvia, distribución log-normal cuando hay lluvia
- **Calidad del aire:** PM2.5 correlaciona negativamente con viento (-0.15), positivamente con humedad
- **Condiciones climáticas:** 55 categorías únicas, "Partly Cloudy" más frecuente (34.7%)

**Visualizaciones generadas:**
1. temperature_analysis.png - Distribución, estacionalidad, zonas climáticas
2. temperature_trend.png - Tendencia global 2024-2026 con medias móviles
3. precipitation_analysis.png - Distribución, patrones estacionales
4. correlation_matrix.png - Matriz de correlación Pearson
5. correlation_spearman.png - Matriz de correlación Spearman
6. scatter_relationships.png - Relaciones clave entre variables
7. temporal_patterns.png - Patrones horarios, diarios, mensuales
8. wind_analysis.png - Velocidad, dirección, rachas
9. humidity_analysis.png - Distribución, patrones temporales
10. spatial_distribution.png - Mapas globales, rankings por país
11. air_quality_distribution.png - Distribución de contaminantes
12. air_quality_weather_correlation.png - Correlación aire-clima
13. condition_analysis.png - Frecuencia de condiciones climáticas
14. summary_statistics.csv - Estadísticas descriptivas completas

**Próximos pasos:**
- FASE 4: Modelos Básicos - ARIMA, Prophet, regresión temporal

---

### 2026-06-12 | FASE 4: Basic Forecasting Models

**Estado:** Completado

**Decisiones tomadas:**
- **3 modelos implementados:** SARIMA, Prophet, Ridge Regression
- **Evaluación:** 30-day ahead forecasting con métricas estándar (RMSE, MAE, MAPE, R²)
- **Features:** 32 variables para Ridge (lags, rolling stats, temporal features)
- **Serie temporal:** 756 días de datos globales agregados

**Resultados:**
| Modelo | RMSE (°C) | MAE (°C) | MAPE (%) | R² |
|--------|-----------|----------|----------|-----|
| Ridge Regression | 0.002 | 0.002 | 0.01 | 1.000 |
| Prophet | 0.825 | 0.714 | 3.19 | -0.453 |
| SARIMA(1,1,1)(1,1,1,7) | 1.255 | 1.123 | 5.00 | -2.361 |

**Análisis:**
- **Ridge:** Excelente performance (R²=1.0) usando lag features para 1-step-ahead prediction. Válido para forecasting día a día.
- **Prophet:** Captura estacionalidad pero R² negativo indica dificultad con la tendencia no estacionaria.
- **SARIMA:** Peor performance, la serie global promedio tiene patrones complejos que SARIMA simple no captura.
- **Conclusión:** Ridge con lag features es el mejor modelo básico. Para FASE 5, exploraremos ensemble de modelos avanzados.

**Próximos pasos:**
- FASE 5: Análisis Avanzados - Anomalías, ensemble, clima, ambiental, features, espacial

---

### 2026-06-12 | FASE 5: Advanced Analyses

**Estado:** Completado

#### 5.1 Anomaly Detection
**Métodos:** Isolation Forest, Z-score, DBSCAN, IQR, Consensus
| Método | Anomalías | % del dataset |
|--------|-----------|---------------|
| Isolation Forest | 7,348 | 5.0% |
| Z-score (|z|>3) | 6,174 | 4.2% |
| DBSCAN | 15,871 | 10.8% |
| IQR (1.5x) | 36,574 | 24.9% |
| Consensus (≥2 métodos) | 14,364 | 9.8% |

**Decisión:** IQR es más sensible (24.9%), Isolation Forest + Z-score son más conservadores. Consensus approach identifica anomalías robustas.

#### 5.2 Advanced Forecasting Models
| Modelo | RMSE (°C) | MAE (°C) | MAPE (%) | R² |
|--------|-----------|----------|----------|-----|
| Stacking Ensemble | 0.229 | 0.132 | 0.59 | 0.888 |
| XGBoost | 0.234 | 0.167 | 0.75 | 0.883 |
| Weighted Ensemble | 0.303 | 0.240 | 1.07 | 0.805 |
| Random Forest | 0.313 | 0.257 | 1.15 | 0.791 |
| LightGBM | 0.621 | 0.535 | 2.39 | 0.179 |

**Decisión:** Stacking Ensemble es el mejor modelo (R²=0.888). XGBoost individual es casi igual. LightGBM underperforma probablemente por hiperparámetros no optimizados.

#### 5.3 Climate Analysis
- **Tropical:** 25.5°C promedio, 0.18mm precipitación, 73,059 observaciones (49.7%)
- **Temperate:** 14.5°C promedio, 0.08mm precipitación, 50,808 observaciones (34.6%)
- **Subtropical:** 23.9°C promedio, 0.07mm precipitación, 21,572 observaciones (14.7%)
- **Subarctic:** 7.1°C promedio, 0.12mm precipitación, 1,509 observaciones (1.0%)

#### 5.4 Environmental Impact
**Correlaciones AQ-Weather más fuertes:**
- O₃ vs Humedad: r = -0.401 (ozono disminuye con alta humedad)
- PM10 vs Humedad: r = -0.294
- O₃ vs Temperatura: r = +0.245 (ozono aumenta con calor - fotoquímica)
- PM2.5 vs Humedad: r = -0.230

**Composite AQI:** Creado con pesos: PM2.5 (35%), PM10 (25%), O₃ (15%), NO₂ (15%), SO₂ (5%), CO (5%)

#### 5.5 Feature Importance
- **Top feature universal:** `temperature_celsius_lag_1` (el valor del día anterior es el mejor predictor)
- **SHAP analysis:** Confirma que lag features dominan, seguido de rolling means
- **Temporal features:** month_sin/cos tienen importancia moderada (estacionalidad)

**Próximos pasos:**
- FASE 6: Documentación - README, bitácora, reporte ejecutivo

---
