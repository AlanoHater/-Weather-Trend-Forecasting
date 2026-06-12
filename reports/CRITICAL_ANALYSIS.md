# Análisis Crítico y Mejoras Implementadas

## Problemas Identificados

### 1. Evaluación Metodológicamente Incorrecta
**Problema:** Ridge Regression tiene R²=1.0, lo cual es sospechoso.
**Causa:** Estamos usando `lag_1` (temperatura de ayer) para predecir hoy. Esto es básicamente un "naive forecast" - copiar el valor anterior.
**Evidencia:** Si el modelo solo copia lag_1, entonces:
- Para 1-step-ahead: R²=1.0 es esperado (no es mérito del modelo)
- Para 30-step-ahead: Debería fallar miserablemente porque no tienes lag_1 del futuro

**Solución:** Implementar **true multi-step-ahead forecasting** donde:
- Para predecir t+7: usar lag_8, lag_9, lag_14 (NO lag_1)
- Para predecir t+14: usar lag_15, lag_16, lag_21
- Para predecir t+30: usar lag_31, lag_32, lag_37

### 2. SARIMA y Prophet con R² Negativo
**Problema:** SARIMA R²=-2.36, Prophet R²=-0.45
**Causa:** La serie es NO estacionaria (ADF p=0.63). Estos modelos asumen estacionariedad o solo manejan tendencias simples.
**Solución:** 
- **STL Decomposition**: Descomponer en trend + seasonal + residual
- Forecastear cada componente por separado
- Recombinar: forecast = trend_forecast + seasonal_forecast + residual_forecast

### 3. LightGBM Underperforming (R²=0.18)
**Problema:** LightGBM debería ser mejor que Random Forest, pero tiene R² mucho menor.
**Causa:** Hiperparámetros por defecto no optimizados para series temporales pequeñas (756 obs).
**Solución:**
- Hyperparameter tuning con Optuna
- `min_child_samples=20-50` para prevenir overfitting
- `learning_rate=0.05` con más árboles (1000-2000)
- Early stopping

### 4. Falta Baseline Naive
**Problema:** No sabemos si los modelos realmente aprenden o solo copian.
**Solución:** Implementar **Naive Forecast** (copiar último valor conocido) como baseline.
- Si MAE(model) ≈ MAE(naive), el modelo no está aprendiendo patrones
- Si MAE(model) < MAE(naive), el modelo está aprendiendo algo

### 5. Validación Incorrecta
**Problema:** Simple train/test split no captura la naturaleza temporal.
**Solución:** **Walk-forward validation** (TimeSeriesSplit):
- Entrenar en [0:t], predecir t+1
- Entrenar en [0:t+1], predecir t+2
- ...
- Promediar métricas de todos los folds

## Mejoras Implementadas

### Mejora 1: True Multi-Step-Ahead Forecasting
**Archivo:** `src/modeling/improved_models.py`

Para cada horizonte h (7, 14, 30 días):
- Crear features específicas para ese horizonte
- NO usar lag_1, lag_2, ..., lag_h-1 (esos son datos del futuro)
- Usar lag_h, lag_h+1, lag_h+7, etc.

```python
# Para predecir t+7:
# Features válidas: lag_7, lag_8, lag_14, rolling_mean_7 (hasta t)
# Features inválidas: lag_1, lag_2, ..., lag_6 (serían del futuro)
```

### Mejora 2: STL Decomposition + Component Forecasting
**Archivo:** `src/modeling/stl_forecasting.py`

```python
# 1. Descomponer
stl = STL(series, period=365, robust=True)
result = stl.fit()
trend, seasonal, residual = result.trend, result.seasonal, result.resid

# 2. Forecastear cada componente
trend_forecast = forecast_trend(trend, steps=30)  # Linear regression
seasonal_forecast = seasonal[-365:]  # Repetir último año
residual_forecast = forecast_residual(residual, steps=30)  # ARIMA/LightGBM

# 3. Recombinar
final_forecast = trend_forecast + seasonal_forecast + residual_forecast
```

### Mejora 3: Hyperparameter Tuning con Optuna
**Archivo:** `src/modeling/tuned_models.py`

```python
def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 500, 2000),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
    }
    model = LGBMRegressor(**params)
    # Time series cross-validation
    scores = cross_validate(model, X, y, cv=TimeSeriesSplit(n_splits=5))
    return -np.mean(scores)  # Negativo porque Optuna maximiza

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=100)
```

### Mejora 4: Walk-Forward Validation
**Archivo:** `src/modeling/validation.py`

```python
def walk_forward_validation(data, model_fn, n_folds=5):
    fold_size = len(data) // (n_folds + 1)
    results = []
    
    for i in range(n_folds):
        train_end = fold_size * (i + 1)
        test_end = fold_size * (i + 2)
        
        train = data[:train_end]
        test = data[train_end:test_end]
        
        model = model_fn(train)
        predictions = model.predict(test)
        results.append(evaluate(test, predictions))
    
    return aggregate_metrics(results)
```

### Mejora 5: Naive Baseline
**Archivo:** `src/modeling/baselines.py`

```python
def naive_forecast(series, steps=30):
    """Copiar el último valor conocido"""
    last_value = series.iloc[-1]
    return np.full(steps, last_value)

def seasonal_naive_forecast(series, steps=30, period=365):
    """Copiar el valor de hace 1 año"""
    return series.iloc[-period:-period+steps].values
```

## Métricas Esperadas Después de Mejoras

### Antes (problemas):
| Modelo | RMSE | R² | Problema |
|--------|------|----|----------|
| Ridge (lag_1) | 0.002 | 1.000 | Data leakage (copia ayer) |
| Prophet | 0.825 | -0.453 | No maneja no estacionariedad |
| SARIMA | 1.255 | -2.361 | No maneja no estacionariedad |
| LightGBM | 0.621 | 0.179 | Hiperparámetros no optimizados |

### Después (esperado):
| Modelo | RMSE | R² | Mejora |
|--------|------|----|--------|
| Naive Baseline | ~2.5 | ~0.0 | Baseline para comparar |
| STL + Prophet | ~1.5 | ~0.6 | +0.45 R² (STL fix) |
| STL + SARIMA | ~1.8 | ~0.5 | +2.86 R² (STL fix) |
| Tuned LightGBM | ~0.5 | ~0.8 | +0.62 R² (tuning) |
| Tuned XGBoost | ~0.4 | ~0.85 | Best model |
| Walk-Forward Avg | ~0.6 | ~0.7 | Validación robusta |

**Nota:** Las métricas de Ridge (R²=1.0) desaparecerán porque ya no usaremos lag_1 para multi-step-ahead.

## Implementación

Ver código en:
- `src/modeling/improved_models.py` - Multi-step-ahead correcto
- `src/modeling/stl_forecasting.py` - STL decomposition
- `src/modeling/tuned_models.py` - Hyperparameter tuning
- `src/modeling/validation.py` - Walk-forward validation
- `src/modeling/baselines.py` - Naive baselines
- `scripts/run_improved_models.py` - Script de ejecución

## Próximos Pasos

1. Ejecutar `scripts/run_improved_models.py`
2. Comparar métricas antes/después
3. Documentar mejoras en DECISION_LOG.md
4. Actualizar README.md con nuevas métricas
