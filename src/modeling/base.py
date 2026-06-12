"""
Base model class for consistent model interface.
"""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Any


class BaseForecaster(ABC):
    def __init__(self, name: str, **kwargs):
        self.name = name
        self.model = None
        self.is_fitted = False
        self.params = kwargs

    @abstractmethod
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs) -> None:
        pass

    @abstractmethod
    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        pass

    def fit_predict(self, X_train: pd.DataFrame, y_train: pd.Series,
                    X_test: pd.DataFrame) -> np.ndarray:
        self.fit(X_train, y_train)
        return self.predict(X_test)

    def get_params(self) -> dict:
        return self.params

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
