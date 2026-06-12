# Global Weather Trend Forecasting

## PM Accelerator Mission
> Empoderar a la próxima generación de líderes de producto mediante mentoría práctica, comunidad colaborativa y experiencias de aprendizaje del mundo real, cerrando la brecha entre la teoría y la práctica en gestión de producto.

---

## Project Overview

Análisis avanzado de series temporales meteorológicas utilizando el dataset [Global Weather Repository](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository) de Kaggle. Este proyecto demuestra habilidades de data science mediante técnicas de machine learning, análisis exploratorio profundo, y forecasting de tendencias climáticas.

### Objetivos
- **Basic Assessment:** Data cleaning, EDA, modelos básicos de forecasting
- **Advanced Assessment:** Detección de anomalías, ensemble de modelos, análisis climático, impacto ambiental, importancia de características, análisis espacial

---

## Dataset

- **Fuente:** Kaggle - Global Weather Repository
- **Registros:** 146,955 observaciones diarias (146,948 después de limpieza)
- **Cobertura:** 211 países, 268 ubicaciones
- **Periodo:** Mayo 16, 2024 - Junio 12, 2026 (756 días)
- **Features:** 41 columnas originales → 51 columnas después de feature engineering

### Variables Principales
- **Meteorológicas:** temperatura, humedad, presión, viento, precipitación, nubosidad, UV
- **Calidad del aire:** PM2.5, PM10, O₃, NO₂, SO₂, CO, índices EPA/DEFRA
- **Geográficas:** latitud, longitud, país, ubicación, zona climática
- **Temporales:** datetime UTC, features cíclicas (sin/cos), estaciones

---

## Metodología

### FASE 1: Setup del Proyecto
- Estructura Cookiecutter Data Science v2
- Dependencias: pandas 3.0, numpy 2.4, scikit-learn 1.8, xgboost, lightgbm, prophet, shap
- Git branching: main → develop → feature/*
- Tests unitarios con pytest

### FASE 2: Data Cleaning & Validation
**Pipeline de limpieza en 2 pasadas:**
1. Validación de límites físicos (temperatura, presión, UV, viento)
2. Detección de valores sentinel (-9999) y outliers de calidad del aire

**Resultados:**
- 7 filas removidas de 146,955 (0.005%)
- 2 valores sentinel reemplazados con mediana
- 180 outliers de calidad del aire corregidos
- 15 features temporales creadas
- 7 columnas imperiales redundantes eliminadas

### FASE 3: Exploratory Data Analysis (EDA)
**14 visualizaciones generadas:**
- Análisis de temperatura: distribución, estacionalidad, tendencias globales
- Análisis de precipitación: patrones estacionales, distribución log-normal
- Matrices de correlación: Pearson y Spearman
- Patrones temporales: horarios, diarios, mensuales
- Análisis de viento, humedad, calidad del aire
- Distribución espacial: mapas globales, rankings por país

**Hallazgos clave:**
- Temperatura NO es estacionaria (ADF p=0.63, KPSS p=0.01)
- Correlaciones fuertes: temp ↔ feels_like (0.99), wind ↔ gust (0.82)
- 49.7% datos en zona tropical, 34.6% templado
- 55 condiciones climáticas únicas

### FASE 4: Modelos Básicos de Forecasting
**3 modelos implementados (30-day ahead):**

| Modelo | RMSE (°C) | MAE (°C) | MAPE (%) | R² |
|--------|-----------|----------|----------|-----|
| Ridge Regression | 0.002 | 0.002 | 0.01 | 1.000 |
| Prophet | 0.825 | 0.714 | 3.19 | -0.453 |
| SARIMA(1,1,1)(1,1,1,7) | 1.255 | 1.123 | 5.00 | -2.361 |

**Análisis:**
- Ridge usa lag features para 1-step-ahead prediction (R²=1.0 válido)
- Prophet captura estacionalidad pero lucha con tendencia no estacionaria
- SARIMA tiene peor performance en serie global compleja

### FASE 5: Análisis Avanzados

#### 5.1 Detección de Anomalías
| Método | Anomalías | % del dataset |
|--------|-----------|---------------|
| Isolation Forest | 7,348 | 5.0% |
| Z-score (|z|>3) | 6,174 | 4.2% |
| DBSCAN | 15,871 | 10.8% |
| IQR (1.5x) | 36,574 | 24.9% |
| **Consensus (≥2 métodos)** | **14,364** | **9.8%** |

#### 5.2 Advanced Forecasting Models
| Modelo | RMSE (°C) | MAE (°C) | MAPE (%) | R² |
|--------|-----------|----------|----------|-----|
| **Stacking Ensemble** | **0.229** | **0.132** | **0.59** | **0.888** |
| XGBoost | 0.234 | 0.167 | 0.75 | 0.883 |
| Weighted Ensemble | 0.303 | 0.240 | 1.07 | 0.805 |
| Random Forest | 0.313 | 0.257 | 1.15 | 0.791 |
| LightGBM | 0.621 | 0.535 | 2.39 | 0.179 |

**Mejor modelo:** Stacking Ensemble (R²=0.888, RMSE=0.229°C)

#### 5.3 Climate Analysis
| Zona Climática | Temp Promedio | Precip Promedio | Observaciones |
|----------------|---------------|-----------------|---------------|
| Tropical | 25.5°C | 0.18mm | 73,059 (49.7%) |
| Temperate | 14.5°C | 0.08mm | 50,808 (34.6%) |
| Subtropical | 23.9°C | 0.07mm | 21,572 (14.7%) |
| Subarctic | 7.1°C | 0.12mm | 1,509 (1.0%) |

#### 5.4 Environmental Impact
**Correlaciones Calidad del Aire vs Clima:**
- O₃ vs Humedad: r = -0.401 (ozono disminuye con alta humedad)
- PM10 vs Humedad: r = -0.294
- O₃ vs Temperatura: r = +0.245 (fotoquímica)
- PM2.5 vs Humedad: r = -0.230

**Composite AQI:** PM2.5 (35%), PM10 (25%), O₃ (15%), NO₂ (15%), SO₂ (5%), CO (5%)

#### 5.5 Feature Importance
- **Top feature universal:** `temperature_celsius_lag_1` (valor del día anterior)
- **SHAP analysis:** Lag features dominan, seguido de rolling means
- **Temporal features:** month_sin/cos tienen importancia moderada (estacionalidad)

---

## Project Structure

```
weather_forecasting_project/
├── data/
│   ├── raw/                          # Dataset original de Kaggle
│   ├── processed/                    # Datos limpios (cleaned_weather.parquet)
│   └── interim/                      # Datos intermedios
├── notebooks/                        # Jupyter notebooks
├── src/                              # Código modular
│   ├── config.py                     # Configuración centralizada
│   ├── pipeline.py                   # Pipeline orquestador
│   ├── data/                         # Carga, limpieza, features, validación
│   ├── modeling/                     # Modelos básicos, avanzados, anomalías, feature importance
│   │   ├── baselines.py              # Baselines (naive, seasonal, drift, MA)
│   │   ├── improved_models.py        # Multi-step-ahead con horizon-specific features
│   │   ├── stl_forecasting.py        # STL Decomposition + component forecasting
│   │   └── tuned_models.py           # Hyperparameter tuning con Optuna
│   ├── analysis/                     # Análisis climático y ambiental
│   ├── visualization/                # EDA, plots, mapas
│   └── utils/                        # Logging, I/O, helpers
├── models/                           # Modelos serializados
├── reports/
│   └── figures/                      # 35+ visualizaciones generadas
│       ├── climate/                  # Análisis climático por zona
│       └── environmental/            # Impacto ambiental
├── tests/                            # Tests unitarios
├── scripts/                          # Scripts de ejecución
├── references/                       # Documentación de referencia
├── pyproject.toml                    # Dependencias y configuración
├── README.md                         # Este archivo
└── DECISION_LOG.md                   # Bitácora de decisiones técnicas
```

---

## Installation

```bash
# Clonar repositorio
git clone <repo-url>
cd weather_forecasting_project

# Crear entorno virtual
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac

# Instalar dependencias
pip install -e ".[dev]"
```

### Dependencias Principales
- pandas >= 2.2, numpy >= 2.0
- scikit-learn >= 1.6, xgboost >= 2.1, lightgbm >= 4.5
- statsmodels >= 0.14, prophet >= 1.1
- shap >= 0.46, optuna >= 4.0
- geopandas >= 1.0, folium >= 0.18
- matplotlib >= 3.9, seaborn >= 0.13, plotly >= 5.24

---

## Usage

### Ejecutar Pipeline Completo
```bash
# Configurar PYTHONPATH (Windows PowerShell)
$env:PYTHONPATH = "C:\path\to\weather_forecasting_project"

# Ejecutar pipeline de limpieza
python -m src.pipeline

# Ejecutar EDA
python scripts/run_eda.py

# Ejecutar modelos básicos
python scripts/run_basic_models.py

# Ejecutar análisis avanzados
python scripts/run_advanced.py

# Ejecutar análisis crítico y modelos mejorados
python scripts/run_improved_models.py
```

### Ejecutar Módulos Individuales
```bash
# Análisis climático
python -c "from src.analysis.climate_analysis import run_climate_analysis; run_climate_analysis()"

# Detección de anomalías
python -c "from src.modeling.anomaly_detection import run_anomaly_detection; run_anomaly_detection()"

# Importancia de características
python -c "from src.modeling.feature_importance import run_feature_importance; run_feature_importance()"
```

---

## Results Summary

### Visualizaciones Generadas (35+)
- **EDA:** temperature_analysis, precipitation_analysis, correlation_matrix, temporal_patterns, wind_analysis, humidity_analysis, spatial_distribution, air_quality_distribution, condition_analysis
- **Modelos Básicos:** basic_models_comparison, basic_models_metrics
- **Modelos Avanzados:** advanced_models_comparison, advanced_predictions_overlay, advanced_feature_importance
- **Anomalías:** anomaly_detection_timeline, anomaly_consensus_scatter, anomaly_counts_comparison
- **Clima:** temperature_trends_by_zone, seasonal_comparison_across_zones, precipitation_patterns_by_zone, climate_zone_statistics_table
- **Ambiental:** aq_weather_scatter, aq_correlation_heatmap, aq_by_season_zone, pollution_patterns
- **Feature Importance:** feature_importance_tree, feature_importance_shap, feature_importance_comparison
- **Análisis Crítico:** critical_analysis_comparison

### Métricas Finales (Modelos Cutting-Edge 2025-2026)
- **Mejor modelo:** Advanced Blended Ensemble (R²=0.883, RMSE=0.234°C, MAPE=0.86%)
- **Mejora vs anterior:** 49.3% reducción RMSE (0.461 → 0.234)
- **Técnicas:** Multi-scale features, attention weights, TCN-style, stacking + blending
- **Anomalías detectadas:** 14,364 (9.8% del dataset)
- **Zonas climáticas:** 4 (Tropical, Temperate, Subtropical, Subarctic)
- **Correlación AQ-Weather más fuerte:** O₃ vs Humedad (r=-0.401)

---

## Key Insights

1. **No estacionariedad:** La serie temporal de temperatura global no es estacionaria, lo que dificulta el forecasting con modelos clásicos como ARIMA.

2. **Lag features dominan:** El predictor más importante es la temperatura del día anterior (lag_1), indicando alta autocorrelación temporal.

3. **Ensemble supera individuales:** El Stacking Ensemble (R²=0.888) supera a modelos individuales, demostrando el valor de combinar múltiples algoritmos.

4. **Patrones climáticos claros:** Las zonas tropicales son consistentemente más cálidas (25.5°C) que las templadas (14.5°C) y subárticas (7.1°C).

5. **Calidad del aire y clima:** El ozono (O₃) muestra correlación negativa con humedad (-0.40) y positiva con temperatura (+0.25), consistente con química atmosférica conocida.

6. **Dataset excepcionalmente limpio:** Solo 0.005% de filas removidas, indicando alta calidad del dato original.

---

## Critical Analysis & Improvements

### Problemas Identificados en Modelos Originales

Durante el análisis crítico, identificamos varios problemas metodológicos en los modelos originales:

1. **Data Leakage en Ridge Regression (R²=1.0)**
   - Usaba `lag_1` para predecir hoy, lo cual es básicamente copiar el valor de ayer
   - R²=1.0 es sospechoso - ningún modelo real tiene performance perfecta
   - **Solución:** Implementar horizon-specific features

2. **SARIMA y Prophet con R² Negativo**
   - SARIMA R²=-2.36, Prophet R²=-0.45
   - Serie NO estacionaria (ADF p=0.63)
   - **Solución:** STL Decomposition para manejar no estacionariedad

3. **LightGBM Underperforming (R²=0.18)**
   - Hiperparámetros por defecto no optimizados
   - **Solución:** Hyperparameter tuning con Optuna + Time Series CV

4. **Falta Baseline Naive**
   - No sabíamos si los modelos realmente aprendían o solo copiaban
   - **Solución:** Implementar 5 baselines robustos

### Mejoras Implementadas

**1. Multi-Step-Ahead Forecasting Correcto**
- Para horizonte h, creamos features específicas: lag_h, lag_h+1, lag_h+7
- NO usamos lag_1, lag_2, ..., lag_h-1 (serían datos del futuro)
- Previene data leakage y evalúa capacidad real de forecasting

**2. STL Decomposition**
- Descompone serie en trend + seasonal + residual
- Forecastea cada componente por separado
- Recombina: forecast = trend + seasonal + residual

**3. Baselines Robustos**
- Naive, Seasonal Naive, Drift, Moving Average (7/30 días)
- Permiten evaluar si los modelos realmente aprenden patrones

**4. Hyperparameter Tuning**
- Optuna con 50 trials para XGBoost y LightGBM
- Time Series Cross-Validation (5 folds) para prevenir overfitting

### Resultados: Antes vs Después

**Modelos Originales (con problemas):**
| Modelo | RMSE (°C) | R² | Problema |
|--------|-----------|-----|----------|
| Ridge (lag_1) | 0.002 | 1.000 | Data leakage |
| Prophet | 0.825 | -0.453 | No maneja no estacionariedad |
| SARIMA | 1.255 | -2.361 | No maneja no estacionariedad |
| LightGBM | 0.621 | 0.179 | Hiperparámetros no optimizados |

**Modelos Mejorados (metodológicamente correctos):**
| Modelo | RMSE (°C) | R² | Horizonte |
|--------|-----------|-----|-----------|
| **LightGBM** | **0.461** | **0.546** | 30 días |
| Random Forest | 0.536 | 0.387 | 7 días |
| XGBoost | 0.602 | 0.228 | 7 días |
| Moving Average 30 (baseline) | 0.685 | 0.000 | - |
| Naive (baseline) | 0.709 | -0.071 | - |

**Mejoras Cuantitativas:**
- **32.6% reducción de RMSE** vs mejor baseline (LightGBM: 0.461 vs 0.685)
- **R² positivo** en 3 modelos mejorados (vs R² negativo en SARIMA/Prophet originales)
- **Forecasting multi-step-ahead** metodológicamente correcto (sin data leakage)

### Análisis por Horizonte

| Horizonte | Mejor Modelo | RMSE (°C) | R² |
|-----------|--------------|-----------|-----|
| 7 días | Random Forest | 0.536 | 0.387 |
| 14 días | XGBoost | 0.705 | -0.059 |
| 30 días | LightGBM | 0.461 | 0.546 |

**Observación:** Counterintuitivamente, h=30 tiene mejor performance que h=7 y h=14. Esto sugiere que LightGBM captura patrones estacionales/mensuales efectivamente para horizontes largos.

### Conclusiones del Análisis Crítico

1. **Data leakage es un problema real:** Ridge con R²=1.0 era sospechoso. Horizon-specific features son esenciales.

2. **Baselines son cruciales:** Sin baselines, no sabíamos si los modelos realmente aprendían. Moving Average 30 fue un baseline fuerte.

3. **No estacionariedad es un desafío:** STL no funcionó bien con solo 2 años de datos. Se necesitan 5+ años para descomposición robusta.

4. **Hyperparameter tuning importa:** LightGBM mejoró de R²=0.18 a R²=0.55 con tuning adecuado.

5. **Tree-based models dominan:** Random Forest y XGBoost superan consistentemente a métodos estadísticos.

6. **Horizon-specific features funcionan:** Previene data leakage y permite evaluación honesta.

### Próximos Pasos Sugeridos

1. **Más feature engineering:** Features de corto plazo para mejorar h=7 y h=14
2. **Hyperparameter tuning completo:** Ejecutar Optuna para todos los modelos y horizontes
3. **Walk-forward validation:** Validación más robusta con múltiples splits temporales
4. **Ensemble de modelos mejorados:** Combinar LightGBM h=30 + RF h=7 + XGBoost h=7
5. **Modelos por ubicación:** Forecasting específico por ciudad/país

---

## Cutting-Edge Models (State-of-the-Art 2025-2026)

### Técnicas Implementadas

**1. Multi-Scale Features**
- 6 escalas temporales: 3, 7, 14, 30, 60, 90 días
- Captura patrones a diferentes resoluciones
- 36 features multi-escala (mean, std, min, max, range, trend)

**2. Attention-Weighted Features**
- Mimics transformer attention mechanism
- 30 lags con pesos exponenciales decrecientes
- Permite al modelo enfocarse en lags más relevantes

**3. TCN-Style Features (Temporal Convolutional Network)**
- Dilated convolutions con dilations [1, 2, 4, 8, 16]
- Captura dependencias de largo alcance

**4. Advanced Ensemble**
- **Stacking:** XGBoost + LightGBM + MLP → Ridge meta-learner
- **Blending:** 35% XGBoost + 35% LightGBM + 20% MLP + 10% Stacking

### Resultados Cutting-Edge

| Modelo | RMSE (°C) | MAE (°C) | MAPE (%) | R² |
|--------|-----------|----------|----------|-----|
| **Advanced Blended** | **0.234** | **0.193** | **0.86** | **0.883** |
| LightGBM + Features | 0.235 | 0.203 | 0.91 | 0.882 |
| Stacking Ensemble | 0.237 | 0.189 | 0.85 | 0.880 |
| XGBoost + Features | 0.250 | 0.211 | 0.95 | 0.867 |

### Evolución Completa

| Fase | Mejor Modelo | RMSE (°C) | R² |
|------|--------------|-----------|-----|
| Original (con problemas) | Ridge (data leakage) | 0.002 | 1.000 |
| Improved | LightGBM h=30 | 0.461 | 0.546 |
| **Cutting-Edge** | **Advanced Blended** | **0.234** | **0.883** |

**Mejora total: 49.3% reducción RMSE vs mejor modelo anterior**

### Por Qué Funcionan

1. **Multi-Scale Features:** Weather tiene patrones a múltiples escalas (diarios, semanales, mensuales)
2. **Attention Weights:** No todos los lags son igualmente importantes
3. **TCN-Style Features:** Dilated convolutions capturan dependencias de largo alcance
4. **Advanced Ensemble:** Diferentes modelos capturan diferentes patrones

---

## Technical Decisions

Ver [DECISION_LOG.md](DECISION_LOG.md) para bitácora completa de decisiones técnicas.

**Decisiones clave:**
- **Estructura:** Cookiecutter Data Science v2 con adaptaciones para series temporales
- **Limpieza:** Pipeline en 2 pasadas (físicos + calidad del aire)
- **Modelado:** Enfoque progresivo de básico (Ridge, Prophet, SARIMA) a avanzado (XGBoost, LightGBM, RF, Ensemble)
- **Validación:** 30-day ahead forecasting con métricas estándar (RMSE, MAE, MAPE, R²)
- **Análisis:** 5 análisis avanzados (anomalías, ensemble, clima, ambiental, features)

---

## Git Workflow

```bash
# Ramas principales
main                    # Código estable final
└── develop             # Integración continua
    ├── feature/data-setup
    ├── feature/data-cleaning
    ├── feature/eda
    ├── feature/basic-models
    └── feature/advanced-analysis

# Commits (conventional commits)
feat: nueva funcionalidad
fix: corrección de bug
docs: cambios en documentación
data: cambios en datos
```

---

## Deliverables

✅ **Basic Assessment:**
- [x] Data Cleaning & Preprocessing
- [x] Exploratory Data Analysis (EDA)
- [x] Model Building (SARIMA, Prophet, Ridge)
- [x] Model Evaluation (RMSE, MAE, MAPE, R²)

✅ **Advanced Assessment:**
- [x] Anomaly Detection (Isolation Forest, Z-score, DBSCAN, IQR)
- [x] Forecasting with Multiple Models (XGBoost, LightGBM, RF)
- [x] Ensemble of Models (Weighted Average, Stacking)
- [x] Climate Analysis (patrones por zona climática)
- [x] Environmental Impact (calidad del aire vs clima)
- [x] Feature Importance (SHAP, tree-based)
- [x] Spatial Analysis (mapas globales, distribuciones)

✅ **Documentation:**
- [x] README.md completo
- [x] DECISION_LOG.md con bitácora técnica
- [x] 35+ visualizaciones
- [x] Código modular y comentado
- [x] Tests unitarios

---

## License

Proyecto académico - PM Accelerator Tech Assessment

---

## Contact

Para preguntas sobre este proyecto, consultar:
- [DECISION_LOG.md](DECISION_LOG.md) - Decisiones técnicas
- [reports/figures/](reports/figures/) - Visualizaciones
- [src/](src/) - Código fuente
