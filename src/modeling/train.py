"""
Model training module.
Handles training of individual models and ensemble creation.
"""

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from src.modeling.base import BaseForecaster
from src.config import RANDOM_STATE


class SklearnForecaster(BaseForecaster):
    def __init__(self, name: str, model_class, **kwargs):
        super().__init__(name, **kwargs)
        self.model = model_class(**kwargs)

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs) -> None:
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        logger.info(f"Model '{self.name}' fitted on {len(X_train)} samples")

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"Model '{self.name}' is not fitted yet")
        return self.model.predict(X_test)


class XGBForecaster(BaseForecaster):
    def __init__(self, **kwargs):
        default_params = {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": RANDOM_STATE,
            "tree_method": "hist",
        }
        default_params.update(kwargs)
        super().__init__("XGBoost", **default_params)
        self.model = XGBRegressor(**default_params)

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs) -> None:
        eval_set = kwargs.pop("eval_set", None)
        self.model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
        self.is_fitted = True
        logger.info(f"XGBoost fitted on {len(X_train)} samples")

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("XGBoost model is not fitted yet")
        return self.model.predict(X_test)


class LGBMForecaster(BaseForecaster):
    def __init__(self, **kwargs):
        default_params = {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": RANDOM_STATE,
            "verbose": -1,
        }
        default_params.update(kwargs)
        super().__init__("LightGBM", **default_params)
        self.model = LGBMRegressor(**default_params)

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs) -> None:
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        logger.info(f"LightGBM fitted on {len(X_train)} samples")

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("LightGBM model is not fitted yet")
        return self.model.predict(X_test)


class RFForecaster(BaseForecaster):
    def __init__(self, **kwargs):
        default_params = {
            "n_estimators": 300,
            "max_depth": 15,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        default_params.update(kwargs)
        super().__init__("RandomForest", **default_params)
        self.model = RandomForestRegressor(**default_params)

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs) -> None:
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        logger.info(f"RandomForest fitted on {len(X_train)} samples")

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("RandomForest model is not fitted yet")
        return self.model.predict(X_test)


class EnsembleForecaster(BaseForecaster):
    def __init__(self, models: list, weights: list = None, method: str = "weighted_avg"):
        super().__init__("Ensemble")
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        self.method = method
        self.is_fitted = all(m.is_fitted for m in models)

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs) -> None:
        for model in self.models:
            model.fit(X_train, y_train)
        self.is_fitted = True
        logger.info(f"Ensemble of {len(self.models)} models fitted")

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Ensemble models are not fitted yet")

        predictions = np.array([model.predict(X_test) for model in self.models])

        if self.method == "weighted_avg":
            weights = np.array(self.weights).reshape(-1, 1)
            ensemble_pred = np.average(predictions, axis=0, weights=weights.flatten())
        elif self.method == "median":
            ensemble_pred = np.median(predictions, axis=0)
        else:
            ensemble_pred = np.mean(predictions, axis=0)

        return ensemble_pred


def get_all_models() -> list:
    return [
        SklearnForecaster("Ridge", Ridge, alpha=1.0),
        SklearnForecaster("Lasso", Lasso, alpha=0.1),
        RFForecaster(),
        XGBForecaster(),
        LGBMForecaster(),
    ]


def train_all_models(X_train: pd.DataFrame, y_train: pd.Series,
                     X_test: pd.DataFrame) -> dict:
    models = get_all_models()
    results = {}

    for model in models:
        logger.info(f"Training {model.name}...")
        try:
            preds = model.fit_predict(X_train, y_train, X_test)
            results[model.name] = {
                "model": model,
                "predictions": preds,
            }
            logger.info(f"{model.name} training complete")
        except Exception as e:
            logger.error(f"Error training {model.name}: {e}")

    return results
