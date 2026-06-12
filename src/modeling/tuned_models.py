"""
Hyperparameter tuning with Optuna for time series forecasting.
Uses time series cross-validation to prevent overfitting.
"""

import numpy as np
import pandas as pd
from loguru import logger
import optuna
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error

from src.modeling.prepare import prepare_daily_series, create_forecasting_features
from src.config import TARGET_COL, RANDOM_STATE


def tune_xgboost(X: pd.DataFrame, y: pd.Series, n_trials: int = 50, cv_splits: int = 5) -> dict:
    """
    Tune XGBoost hyperparameters using Optuna with time series CV.
    """
    logger.info(f"Tuning XGBoost with {n_trials} trials, {cv_splits}-fold CV")
    
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 500, 2000),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
            'gamma': trial.suggest_float('gamma', 0, 5),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'random_state': RANDOM_STATE,
            'tree_method': 'hist',
            'verbosity': 0,
        }
        
        tscv = TimeSeriesSplit(n_splits=cv_splits)
        scores = []
        
        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            model = XGBRegressor(**params)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            scores.append(rmse)
        
        return np.mean(scores)
    
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    
    best_params = study.best_params
    best_params['random_state'] = RANDOM_STATE
    best_params['tree_method'] = 'hist'
    best_params['verbosity'] = 0
    best_score = study.best_value
    
    logger.info(f"XGBoost tuning complete. Best RMSE: {best_score:.4f}")
    logger.info(f"Best params: {best_params}")
    
    return {'params': best_params, 'best_rmse': best_score, 'study': study}


def tune_lightgbm(X: pd.DataFrame, y: pd.Series, n_trials: int = 50, cv_splits: int = 5) -> dict:
    """
    Tune LightGBM hyperparameters using Optuna with time series CV.
    """
    logger.info(f"Tuning LightGBM with {n_trials} trials, {cv_splits}-fold CV")
    
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 500, 2000),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'random_state': RANDOM_STATE,
            'verbose': -1,
        }
        
        tscv = TimeSeriesSplit(n_splits=cv_splits)
        scores = []
        
        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            model = LGBMRegressor(**params)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            scores.append(rmse)
        
        return np.mean(scores)
    
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    
    best_params = study.best_params
    best_params['random_state'] = RANDOM_STATE
    best_params['verbose'] = -1
    best_score = study.best_value
    
    logger.info(f"LightGBM tuning complete. Best RMSE: {best_score:.4f}")
    logger.info(f"Best params: {best_params}")
    
    return {'params': best_params, 'best_rmse': best_score, 'study': study}


def run_tuned_models(location: str = None, test_days: int = 30, n_trials: int = 50) -> dict:
    """
    Run forecasting with tuned hyperparameters.
    """
    logger.info(f"Running tuned models (location={location or 'Global'}, test_days={test_days})")
    
    daily = prepare_daily_series(location=location)
    featured = create_forecasting_features(daily)
    
    feature_cols = [c for c in featured.columns if c not in ['date', TARGET_COL]]
    split_idx = len(featured) - test_days
    
    train = featured.iloc[:split_idx]
    test = featured.iloc[split_idx:]
    
    X_train = train[feature_cols]
    y_train = train[TARGET_COL]
    X_test = test[feature_cols]
    y_test = test[TARGET_COL]
    
    results = {}
    
    xgb_tuning = tune_xgboost(X_train, y_train, n_trials=n_trials)
    xgb_tuned = XGBRegressor(**xgb_tuning['params'])
    xgb_tuned.fit(X_train, y_train)
    xgb_pred = xgb_tuned.predict(X_test)
    
    from src.modeling.improved_models import evaluate_forecast
    results['xgboost_tuned'] = {
        'predictions': xgb_pred,
        'metrics': evaluate_forecast(y_test.values, xgb_pred),
        'params': xgb_tuning['params'],
    }
    
    lgbm_tuning = tune_lightgbm(X_train, y_train, n_trials=n_trials)
    lgbm_tuned = LGBMRegressor(**lgbm_tuning['params'])
    lgbm_tuned.fit(X_train, y_train)
    lgbm_pred = lgbm_tuned.predict(X_test)
    
    results['lightgbm_tuned'] = {
        'predictions': lgbm_pred,
        'metrics': evaluate_forecast(y_test.values, lgbm_pred),
        'params': lgbm_tuning['params'],
    }
    
    results['actual'] = y_test.values
    results['dates'] = test['date'].values
    
    comparison = pd.DataFrame({
        'model': ['XGBoost (tuned)', 'LightGBM (tuned)'],
        'rmse': [results['xgboost_tuned']['metrics']['rmse'],
                 results['lightgbm_tuned']['metrics']['rmse']],
        'mae': [results['xgboost_tuned']['metrics']['mae'],
                results['lightgbm_tuned']['metrics']['mae']],
        'r2': [results['xgboost_tuned']['metrics']['r2'],
               results['lightgbm_tuned']['metrics']['r2']],
    })
    
    logger.info("\nTuned Models Comparison:")
    logger.info("\n" + comparison.to_string(index=False))
    
    return {
        'results': results,
        'comparison': comparison,
        'xgb_tuning': xgb_tuning,
        'lgbm_tuning': lgbm_tuning,
    }


if __name__ == "__main__":
    from src.utils.logging import setup_logging
    setup_logging()
    
    results = run_tuned_models(test_days=30, n_trials=50)
    print("\n" + "=" * 60)
    print("TUNED MODELS COMPLETE")
    print("=" * 60)
    print(results['comparison'])
