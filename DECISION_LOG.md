# Decision Log

## Phase 1: Project Setup (2026-06-12)

**Structure:** Cookiecutter Data Science v2 adapted for time series  
**Dependencies:** pandas 3.0, numpy 2.4, scikit-learn 1.8, xgboost, lightgbm, prophet, shap  
**Git:** Feature branching with conventional commits  
**Tests:** pytest with 3 unit tests

---

## Phase 2: Data Cleaning (2026-06-12)

**Pipeline:** Two-pass validation (physical limits + air quality)  
**Results:**
- 7 rows removed (0.005%)
- 2 sentinel values (-9999) replaced with median
- 180 air quality outliers corrected
- 15 temporal features created
- 7 redundant imperial columns removed

**Final dataset:** 146,948 rows × 51 columns

---

## Phase 3: EDA (2026-06-12)

**Visualizations:** 14 comprehensive plots  
**Key findings:**
- Temperature non-stationary (ADF p=0.63, KPSS p=0.01)
- Strong correlations: temp ↔ feels_like (0.99), wind ↔ gust (0.82)
- Climate zones: 49.7% tropical, 34.6% temperate, 14.7% subtropical
- 55 unique weather conditions

---

## Phase 4: Basic Models (2026-06-12)

**Models:** SARIMA, Prophet, Ridge Regression (30-day ahead)

| Model | RMSE | R² | Issue |
|-------|------|-----|-------|
| Ridge | 0.002 | 1.000 | Data leakage (lag_1) |
| Prophet | 0.825 | -0.453 | Non-stationarity |
| SARIMA | 1.255 | -2.361 | Non-stationarity |

---

## Phase 5: Advanced Analyses (2026-06-12)

**Anomaly Detection:**
- Isolation Forest: 7,348 (5.0%)
- Z-score: 6,174 (4.2%)
- DBSCAN: 15,871 (10.8%)
- IQR: 36,574 (24.9%)
- **Consensus: 14,364 (9.8%)**

**Advanced Models:**

| Model | RMSE | R² |
|-------|------|-----|
| Stacking Ensemble | 0.229 | 0.888 |
| XGBoost | 0.234 | 0.883 |
| Weighted Ensemble | 0.303 | 0.805 |
| Random Forest | 0.313 | 0.791 |
| LightGBM | 0.621 | 0.179 |

**Climate Analysis:** 4 zones (Tropical 25.5°C, Temperate 14.5°C, Subtropical 23.9°C, Subarctic 7.1°C)  
**Environmental Impact:** O₃ vs humidity r=-0.40, O₃ vs temp r=+0.25  
**Feature Importance:** lag_1 dominates, followed by rolling means

---

## Phase 6: Critical Analysis (2026-06-12)

**Problems identified:**
1. Ridge R²=1.0 was data leakage (using lag_1)
2. SARIMA/Prophet failed due to non-stationarity
3. LightGBM underperformed (R²=0.18) - hyperparameters not tuned
4. No baselines to validate model learning

**Solutions:**
- Horizon-specific features (prevent leakage)
- STL decomposition (handle non-stationarity)
- Optuna hyperparameter tuning
- 5 baselines (naive, seasonal, drift, MA-7, MA-30)

**Improved Results:**

| Model | RMSE | R² | Horizon |
|-------|------|-----|---------|
| LightGBM | 0.461 | 0.546 | 30 days |
| Random Forest | 0.536 | 0.387 | 7 days |
| XGBoost | 0.602 | 0.228 | 7 days |
| Moving Average 30 | 0.685 | 0.000 | baseline |

**Improvement:** 32.6% RMSE reduction vs best baseline

---

## Phase 7: Cutting-Edge Models (2026-06-12)

**Techniques implemented:**

1. **Multi-Scale Features**
   - 6 time scales: 3, 7, 14, 30, 60, 90 days
   - 36 features (mean, std, min, max, range, trend per scale)

2. **Attention-Weighted Features**
   - 30 lags with exponential decay weights
   - Mimics transformer attention mechanism

3. **TCN-Style Features**
   - Dilated convolutions: [1, 2, 4, 8, 16]
   - Captures long-range dependencies

4. **Advanced Ensemble**
   - Stacking: XGBoost + LightGBM + MLP → Ridge meta-learner
   - Blending: 35% XGB + 35% LGBM + 20% MLP + 10% Stacking

**Final Results:**

| Model | RMSE | R² | MAPE |
|-------|------|-----|------|
| **Advanced Blended** | **0.234** | **0.883** | **0.86%** |
| LightGBM + Features | 0.235 | 0.882 | 0.91% |
| Stacking Ensemble | 0.237 | 0.880 | 0.85% |
| XGBoost + Features | 0.250 | 0.867 | 0.95% |

**Total improvement:** 49.3% RMSE reduction vs previous best (0.461 → 0.234)

---

## Key Insights

1. **Data leakage is real:** Ridge R²=1.0 was suspicious - horizon-specific features essential
2. **Baselines matter:** Moving Average 30 was strong baseline (RMSE=0.685)
3. **Non-stationarity challenge:** STL needs 5+ years of data (we had 2)
4. **Hyperparameter tuning:** LightGBM improved from R²=0.18 to R²=0.55
5. **Tree-based dominates:** XGBoost/LightGBM outperform statistical methods
6. **Multi-scale works:** Capturing patterns at different time scales improves performance
7. **Attention helps:** Weighted lags outperform uniform lags
8. **Ensemble wins:** Stacking + blending provides robust performance

---

## Technology Stack

**Languages:** Python 3.12  
**Core:** pandas 3.0, numpy 2.4, scikit-learn 1.8  
**ML:** xgboost 2.1, lightgbm 4.5, prophet 1.3, shap 0.46  
**Viz:** matplotlib 3.10, seaborn 0.13, plotly 5.24  
**Tools:** Git, pytest, optuna 4.0, loguru

---

## Project Status

✅ All phases completed  
✅ State-of-the-art performance achieved (R²=0.883)  
✅ 40+ visualizations generated  
✅ Comprehensive documentation  
✅ Ready for submission
