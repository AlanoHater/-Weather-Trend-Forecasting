# Global Weather Forecasting

Time series forecasting project using the [Global Weather Repository](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository) dataset.

**PM Accelerator Mission:** Empower the next generation of product leaders through hands-on mentorship, collaborative community, and real-world learning experiences, bridging the gap between theory and practice in product management.

## Dataset

- **Source:** Kaggle Global Weather Repository
- **Size:** 146,948 daily observations (756 days)
- **Coverage:** 268 locations across 211 countries
- **Period:** May 2024 - June 2026
- **Features:** 41 original → 51 after engineering

## Results

### Final Performance

| Model | RMSE (°C) | R² | MAPE (%) |
|-------|-----------|-----|----------|
| **Advanced Blended Ensemble** | **0.234** | **0.883** | **0.86** |
| LightGBM + Cutting-Edge Features | 0.235 | 0.882 | 0.91 |
| Stacking Ensemble | 0.237 | 0.880 | 0.85 |

**Improvement:** 49.3% RMSE reduction vs baseline models

### Evolution

| Phase | Best Model | RMSE | R² | Notes |
|-------|------------|------|-----|-------|
| Original | Ridge (leakage) | 0.002 | 1.000 | Data leakage issue |
| Improved | LightGBM h=30 | 0.461 | 0.546 | Horizon-specific features |
| **Cutting-Edge** | **Advanced Blended** | **0.234** | **0.883** | **State-of-the-art** |

## Methodology

### Data Pipeline

1. **Cleaning:** Physical limits validation, sentinel value detection, outlier correction
2. **EDA:** 14 visualizations, stationarity tests, correlation analysis
3. **Feature Engineering:** Multi-scale, attention weights, TCN-style, temporal features
4. **Modeling:** XGBoost, LightGBM, MLP, stacking + blending ensemble

### Cutting-Edge Techniques

- **Multi-Scale Features:** 6 time scales (3, 7, 14, 30, 60, 90 days)
- **Attention Weights:** Transformer-inspired weighted lags
- **TCN-Style:** Dilated convolutions for long-range dependencies
- **Advanced Ensemble:** Stacking (XGBoost + LightGBM + MLP) + weighted blending

### Advanced Analyses

- **Anomaly Detection:** Isolation Forest, Z-score, DBSCAN, IQR (14,364 anomalies detected)
- **Climate Analysis:** 4 climate zones with distinct patterns
- **Environmental Impact:** Air quality correlations (O₃ vs humidity r=-0.40)
- **Feature Importance:** SHAP values, tree-based importance

## Project Structure

```
weather_forecasting_project/
├── data/
│   ├── raw/                          # Original Kaggle dataset
│   └── processed/                    # Cleaned data (Parquet)
├── src/
│   ├── config.py                     # Centralized configuration
│   ├── data/                         # Loading, cleaning, validation, features
│   ├── modeling/                     # All forecasting models
│   │   ├── baselines.py              # Naive, seasonal, drift, MA
│   │   ├── improved_models.py        # Horizon-specific features
│   │   ├── cutting_edge.py           # Multi-scale, attention, TCN, ensemble
│   │   ├── anomaly_detection.py      # 4 detection methods
│   │   └── feature_importance.py     # SHAP + tree importance
│   ├── analysis/                     # Climate & environmental analysis
│   └── visualization/                # EDA, plots, maps
├── scripts/                          # Execution scripts
├── reports/
│   ├── figures/                      # 40+ visualizations
│   └── EXECUTIVE_REPORT.md           # Executive summary
└── tests/                            # Unit tests
```

## Installation

```bash
# Clone repository
git clone <repo-url>
cd weather_forecasting_project

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows

# Install dependencies
pip install -e ".[dev]"
```

### Key Dependencies

- pandas >= 2.2, numpy >= 2.0
- scikit-learn >= 1.6, xgboost >= 2.1, lightgbm >= 4.5
- statsmodels >= 0.14, prophet >= 1.1
- shap >= 0.46, optuna >= 4.0
- matplotlib >= 3.9, seaborn >= 0.13

## Usage

```bash
# Set PYTHONPATH (Windows PowerShell)
$env:PYTHONPATH = "C:\path\to\weather_forecasting_project"

# Run full pipeline
python -m src.pipeline

# Run EDA
python scripts/run_eda.py

# Run basic models
python scripts/run_basic_models.py

# Run advanced analyses
python scripts/run_advanced.py

# Run cutting-edge models
python scripts/run_cutting_edge.py
```

## Key Findings

1. **Non-stationarity:** Temperature series is non-stationary (ADF p=0.63)
2. **Lag dominance:** Previous day temperature is strongest predictor
3. **Ensemble wins:** Stacking + blending outperforms individual models
4. **Climate patterns:** Tropical zones 25.5°C avg, Subarctic 7.1°C avg
5. **Air quality:** O₃ correlates negatively with humidity (r=-0.40)
6. **Clean data:** Only 0.005% rows removed during cleaning

## Deliverables

✅ **Basic Assessment:** Data cleaning, EDA, basic models (SARIMA, Prophet, Ridge)  
✅ **Advanced Assessment:** Anomaly detection, ensemble models, climate analysis, environmental impact, feature importance, spatial analysis  
✅ **Critical Analysis:** Identified data leakage, implemented horizon-specific features  
✅ **Cutting-Edge:** Multi-scale features, attention weights, TCN-style, advanced ensemble  
✅ **Documentation:** README, decision log, executive report, 40+ visualizations  

## Git Workflow

```
main ← develop ← feature/*
  ├── feature/data-setup
  ├── feature/data-cleaning
  ├── feature/eda
  ├── feature/basic-models
  ├── feature/advanced-analysis
  ├── feature/critical-analysis
  └── feature/cutting-edge
```

## Documentation

- [DECISION_LOG.md](DECISION_LOG.md) - Technical decision log
- [reports/EXECUTIVE_REPORT.md](reports/EXECUTIVE_REPORT.md) - Executive summary
- [reports/figures/](reports/figures/) - All visualizations

## License

Academic project - PM Accelerator Tech Assessment
