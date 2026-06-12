"""
Advanced forecasting models: XGBoost, LightGBM, Random Forest, and Ensemble.
"""

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_predict
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR, TARGET_COL, RANDOM_STATE
from src.utils.io import load_dataframe
from src.modeling.prepare import prepare_daily_series, create_forecasting_features, create_train_test_split


def evaluate_forecast(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) == 0:
        return {"rmse": np.nan, "mae": np.nan, "mape": np.nan, "r2": np.nan}
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    nonzero = y_true != 0
    mape = np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100 if nonzero.sum() > 0 else np.nan
    r2 = r2_score(y_true, y_pred)
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "mape": round(mape, 2), "r2": round(r2, 4)}


def run_xgboost_forecast(daily_df: pd.DataFrame,
                         target_col: str = TARGET_COL,
                         test_days: int = 30,
                         params: dict = None) -> dict:
    default_params = dict(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    if params:
        default_params.update(params)

    logger.info(f"Fitting XGBoost (n_estimators={default_params['n_estimators']}, "
                f"max_depth={default_params['max_depth']}, lr={default_params['learning_rate']})...")

    featured = create_forecasting_features(daily_df, target_col)
    feature_cols = [c for c in featured.columns if c not in ["date", target_col]]
    split_idx = len(featured) - test_days

    train = featured.iloc[:split_idx]
    test = featured.iloc[split_idx:]

    X_train, y_train = train[feature_cols], train[target_col]
    X_test, y_test = test[feature_cols], test[target_col]

    model = XGBRegressor(**default_params)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    pred = model.predict(X_test)
    actual = y_test.values

    metrics = evaluate_forecast(actual, pred)
    logger.info(f"XGBoost metrics: {metrics}")

    importance = dict(zip(feature_cols, model.feature_importances_))

    return {
        "model_name": "XGBoost",
        "predictions": pred,
        "actual": actual,
        "dates": test["date"].values,
        "metrics": metrics,
        "model": model,
        "feature_cols": feature_cols,
        "feature_importance": importance,
    }


def run_lightgbm_forecast(daily_df: pd.DataFrame,
                          target_col: str = TARGET_COL,
                          test_days: int = 30,
                          params: dict = None) -> dict:
    default_params = dict(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    if params:
        default_params.update(params)

    logger.info(f"Fitting LightGBM (n_estimators={default_params['n_estimators']}, "
                f"max_depth={default_params['max_depth']}, lr={default_params['learning_rate']})...")

    featured = create_forecasting_features(daily_df, target_col)
    feature_cols = [c for c in featured.columns if c not in ["date", target_col]]
    split_idx = len(featured) - test_days

    train = featured.iloc[:split_idx]
    test = featured.iloc[split_idx:]

    X_train, y_train = train[feature_cols], train[target_col]
    X_test, y_test = test[feature_cols], test[target_col]

    model = LGBMRegressor(**default_params)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)])

    pred = model.predict(X_test)
    actual = y_test.values

    metrics = evaluate_forecast(actual, pred)
    logger.info(f"LightGBM metrics: {metrics}")

    importance = dict(zip(feature_cols, model.feature_importances_))

    return {
        "model_name": "LightGBM",
        "predictions": pred,
        "actual": actual,
        "dates": test["date"].values,
        "metrics": metrics,
        "model": model,
        "feature_cols": feature_cols,
        "feature_importance": importance,
    }


def run_random_forest_forecast(daily_df: pd.DataFrame,
                               target_col: str = TARGET_COL,
                               test_days: int = 30,
                               n_estimators: int = 500,
                               max_depth: int = 15,
                               min_samples_split: int = 5,
                               min_samples_leaf: int = 2) -> dict:
    logger.info(f"Fitting Random Forest (n_estimators={n_estimators}, max_depth={max_depth})...")

    featured = create_forecasting_features(daily_df, target_col)
    feature_cols = [c for c in featured.columns if c not in ["date", target_col]]
    split_idx = len(featured) - test_days

    train = featured.iloc[:split_idx]
    test = featured.iloc[split_idx:]

    X_train, y_train = train[feature_cols], train[target_col]
    X_test, y_test = test[feature_cols], test[target_col]

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    actual = y_test.values

    metrics = evaluate_forecast(actual, pred)
    logger.info(f"Random Forest metrics: {metrics}")

    importance = dict(zip(feature_cols, model.feature_importances_))

    return {
        "model_name": "Random Forest",
        "predictions": pred,
        "actual": actual,
        "dates": test["date"].values,
        "metrics": metrics,
        "model": model,
        "feature_cols": feature_cols,
        "feature_importance": importance,
    }


def run_weighted_ensemble(results: dict,
                          y_true: np.ndarray,
                          weight_key: str = "rmse") -> dict:
    logger.info("Building weighted average ensemble...")

    model_names = list(results.keys())
    predictions = np.column_stack([results[k]["predictions"] for k in model_names])

    metrics_arr = np.array([results[k]["metrics"][weight_key] for k in model_names])
    inv_metrics = 1.0 / (metrics_arr + 1e-8)
    weights = inv_metrics / inv_metrics.sum()

    logger.info(f"Ensemble weights: {dict(zip(model_names, np.round(weights, 4)))}")

    pred = predictions @ weights

    metrics = evaluate_forecast(y_true, pred)
    logger.info(f"Weighted Ensemble metrics: {metrics}")

    return {
        "model_name": "Weighted Ensemble",
        "predictions": pred,
        "actual": y_true,
        "metrics": metrics,
        "weights": dict(zip(model_names, weights.tolist())),
    }


def run_stacking_ensemble(daily_df: pd.DataFrame,
                          target_col: str = TARGET_COL,
                          test_days: int = 30) -> dict:
    logger.info("Building stacking ensemble...")

    featured = create_forecasting_features(daily_df, target_col)
    feature_cols = [c for c in featured.columns if c not in ["date", target_col]]
    split_idx = len(featured) - test_days

    train = featured.iloc[:split_idx]
    test = featured.iloc[split_idx:]

    X_train, y_train = train[feature_cols], train[target_col]
    X_test, y_test = test[feature_cols], test[target_col]

    base_estimators = [
        ("xgb", XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8,
                              random_state=RANDOM_STATE, n_jobs=-1)),
        ("lgbm", LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.8,
                                random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)),
        ("rf", RandomForestRegressor(n_estimators=300, max_depth=15,
                                     min_samples_split=5, min_samples_leaf=2,
                                     random_state=RANDOM_STATE, n_jobs=-1)),
    ]

    stacker = StackingRegressor(
        estimators=base_estimators,
        final_estimator=Ridge(alpha=1.0),
        cv=5,
        n_jobs=-1,
    )
    stacker.fit(X_train, y_train)

    pred = stacker.predict(X_test)
    actual = y_test.values

    metrics = evaluate_forecast(actual, pred)
    logger.info(f"Stacking Ensemble metrics: {metrics}")

    return {
        "model_name": "Stacking Ensemble",
        "predictions": pred,
        "actual": actual,
        "dates": test["date"].values,
        "metrics": metrics,
        "model": stacker,
        "feature_cols": feature_cols,
    }


def plot_advanced_comparison(comparison: pd.DataFrame,
                             results: dict,
                             save: bool = True) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    metrics = ["rmse", "mae", "mape", "r2"]
    titles = ["RMSE (Lower is Better)", "MAE (Lower is Better)",
              "MAPE % (Lower is Better)", "R\u00b2 Score (Higher is Better)"]
    palette = ["#F44336", "#FF9800", "#4CAF50", "#2196F3", "#9C27B0", "#00BCD4"]

    for ax, metric, title in zip(axes.flat, metrics, titles):
        data = comparison.sort_values(metric, ascending=(metric != "r2"))
        bars = ax.barh(data.index, data[metric],
                       color=palette[:len(data)], alpha=0.75, edgecolor="white")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel(metric.upper())
        for bar, val in zip(bars, data[metric]):
            ax.text(bar.get_width() + bar.get_width() * 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=9)

    plt.suptitle("Advanced Models Comparison", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save:
        fig.savefig(FIGURES_DIR / "advanced_models_comparison.png", bbox_inches="tight", dpi=150)
        logger.info(f"Saved figure: {FIGURES_DIR / 'advanced_models_comparison.png'}")

    plt.close(fig)
    return fig


def plot_predictions_overlay(results: dict, save: bool = True) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(16, 6))

    colors = ["#F44336", "#FF9800", "#4CAF50", "#2196F3", "#9C27B0", "#00BCD4"]

    first_key = list(results.keys())[0]
    dates = results[first_key].get("dates", np.arange(len(results[first_key]["actual"])))
    actual = results[first_key]["actual"]

    ax.plot(dates, actual, "k-", linewidth=2, label="Actual", alpha=0.9)

    for (name, res), color in zip(results.items(), colors):
        d = res.get("dates", dates)
        ax.plot(d, res["predictions"], "--", color=color, linewidth=1.2,
                label=f"{name} (RMSE={res['metrics']['rmse']:.2f})", alpha=0.8)

    ax.set_title("Advanced Models - Predictions vs Actual", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Temperature (\u00b0C)")
    ax.legend(fontsize=9, loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save:
        fig.savefig(FIGURES_DIR / "advanced_predictions_overlay.png", bbox_inches="tight", dpi=150)
        logger.info(f"Saved figure: {FIGURES_DIR / 'advanced_predictions_overlay.png'}")

    plt.close(fig)
    return fig


def plot_feature_importance(results: dict, save: bool = True) -> plt.Figure:
    tree_models = {k: v for k, v in results.items() if "feature_importance" in v}
    if not tree_models:
        logger.warning("No tree-based models found for feature importance plot")
        return None

    n_models = len(tree_models)
    fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 8))
    if n_models == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, tree_models.items()):
        imp = pd.Series(res["feature_importance"]).sort_values(ascending=True)
        imp = imp.tail(15)
        imp.plot(kind="barh", ax=ax, color="#2196F3", alpha=0.75)
        ax.set_title(f"{name} - Top 15 Features", fontsize=12, fontweight="bold")
        ax.set_xlabel("Importance")

    plt.suptitle("Feature Importance Comparison", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save:
        fig.savefig(FIGURES_DIR / "advanced_feature_importance.png", bbox_inches="tight", dpi=150)
        logger.info(f"Saved figure: {FIGURES_DIR / 'advanced_feature_importance.png'}")

    plt.close(fig)
    return fig


def run_advanced_models(location: str = None, test_days: int = 30) -> dict:
    logger.info(f"Running advanced models for location: {location or 'Global Average'}, test_days={test_days}")

    daily = prepare_daily_series(location=location)

    results = {}

    try:
        results["xgboost"] = run_xgboost_forecast(daily, test_days=test_days)
    except Exception as e:
        logger.error(f"XGBoost failed: {e}")

    try:
        results["lightgbm"] = run_lightgbm_forecast(daily, test_days=test_days)
    except Exception as e:
        logger.error(f"LightGBM failed: {e}")

    try:
        results["random_forest"] = run_random_forest_forecast(daily, test_days=test_days)
    except Exception as e:
        logger.error(f"Random Forest failed: {e}")

    if results:
        first_key = list(results.keys())[0]
        y_true = results[first_key]["actual"]

        try:
            results["weighted_ensemble"] = run_weighted_ensemble(results, y_true)
        except Exception as e:
            logger.error(f"Weighted Ensemble failed: {e}")

        try:
            results["stacking_ensemble"] = run_stacking_ensemble(daily, test_days=test_days)
        except Exception as e:
            logger.error(f"Stacking Ensemble failed: {e}")

    comparison = pd.DataFrame({name: r["metrics"] for name, r in results.items()}).T
    comparison = comparison.sort_values("rmse")
    logger.info("\nAdvanced Model Comparison:\n" + comparison.to_string())

    plot_advanced_comparison(comparison, results)
    plot_predictions_overlay(results)
    plot_feature_importance(results)

    feature_importance_agg = {}
    for name, res in results.items():
        if "feature_importance" in res:
            feature_importance_agg[name] = res["feature_importance"]

    return {
        "results": results,
        "comparison": comparison,
        "feature_importance": feature_importance_agg,
        "daily": daily,
    }


if __name__ == "__main__":
    from src.utils.logging import setup_logging
    setup_logging()

    output = run_advanced_models(test_days=30)
    print("\n" + "=" * 60)
    print("ADVANCED MODELS COMPARISON")
    print("=" * 60)
    print(output["comparison"])
    if output["feature_importance"]:
        print("\n" + "=" * 60)
        print("TOP FEATURES (by model)")
        print("=" * 60)
        for model_name, imp in output["feature_importance"].items():
            top = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:10]
            print(f"\n{model_name}:")
            for feat, score in top:
                print(f"  {feat}: {score:.4f}")
