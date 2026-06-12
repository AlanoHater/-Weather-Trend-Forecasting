# Global Weather Trend Forecasting

## Mission
> PM Accelerator - Tech Assessment: Weather Trend Forecasting

Análisis avanzado de series temporales meteorológicas utilizando el dataset [Global Weather Repository](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository) de Kaggle.

## Objetivo

Predecir tendencias meteorológicas futuras mediante técnicas de machine learning y análisis de series temporales, implementando tanto el assessment básico como el avanzado.

## Estructura del Proyecto

```
weather_forecasting_project/
├── data/
│   ├── raw/                    # Dataset original de Kaggle
│   ├── processed/              # Datos limpios y transformados
│   └── interim/                # Datos intermedios
├── notebooks/                  # Notebooks de exploración
├── src/                        # Código modular
│   ├── data/                   # Carga, limpieza, features
│   ├── modeling/               # Modelos de forecasting
│   ├── visualization/          # Gráficos y mapas
│   └── utils/                  # Utilidades
├── models/                     # Modelos serializados
├── reports/                    # Documentación y figuras
├── tests/                      # Tests unitarios
└── references/                 # Documentación de referencia
```

## Metodología

### Fases

1. **Data Cleaning & Preprocessing** - Limpieza, normalización, manejo de anomalías
2. **EDA Básico** - Análisis exploratorio, tendencias, correlaciones
3. **Modelos Básicos** - ARIMA, Prophet, regresión temporal
4. **Análisis Avanzado**:
   - Detección de anomalías
   - Ensemble de modelos (XGBoost, LightGBM, RF)
   - Análisis climático por regiones
   - Impacto ambiental (calidad del aire)
   - Importancia de características (SHAP)
   - Análisis espacial y patrones geográficos

## Instalación

```bash
# Crear entorno virtual
python -m venv .venv
.venv\Scripts\activate        # Windows

# Instalar dependencias
pip install -e ".[dev]"
```

## Dataset

- **Fuente:** Kaggle - Global Weather Repository
- **Registros:** ~147,000 observaciones diarias
- **Cobertura:** 211 países
- **Features:** 39+ variables (temperatura, humedad, viento, calidad del aire, etc.)
- **Periodo:** Mayo 2024 - Junio 2026

## Uso

```bash
# Ejecutar pipeline completo
python -m src.pipeline

# O por módulos individuales
python -m src.data.load
python -m src.data.clean
python -m src.modeling.train
```

## Bitácora de Decisiones

Ver [DECISION_LOG.md](DECISION_LOG.md) para el registro detallado de decisiones técnicas.

## Licencia

Proyecto académico - PM Accelerator Tech Assessment
