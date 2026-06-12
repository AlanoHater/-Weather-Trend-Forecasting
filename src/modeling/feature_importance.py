"""
Feature importance analysis module.
Computes and compares feature importance from XGBoost, LightGBM,
Random Forest, and SHAP values for model interpretability.
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

from src.config import FIGURES_DIR, TARGET_COL, RANDOM_STATE
from src.modeling.prepare import prepare_daily_series, create_forecasting_features


def _get_feature_columns(df: pd.DataFrame) -> list:
    exclude = {"date", TARGET_COL}
    return [c for c in df.columns if c not in exclude]


def _split_xy(df: pd.DataFrame, test_days: int = 30):
    feature_cols = _get_feature_columns(df)
    split_idx = len(df) - test_days
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]
    return X_train, X_test, y_train, y_test, feature_cols


def _xgboost_importance(X_train, y_train, X_test, feature_cols):
    import xgboost as xgb
    model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    importance = model.feature_importances_
    logger.info(f"XGBoost trained — R² on test: {model.score(X_test, y_train.iloc[:len(X_test)]):.4f}")
    return model, dict(zip(feature_cols, importance))


def _lightgbm_importance(X_train, y_train, X_test, feature_cols):
    import lightgbm as lgb
    model = lgb.LGBMRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    importance = model.feature_importances_
    importance_norm = importance / importance.sum() if importance.sum() > 0 else importance
    logger.info(f"LightGBM trained — R² on test: {model.score(X_test, y_train.iloc[:len(X_test)]):.4f}")
    return model, dict(zip(feature_cols, importance_norm))


def _random_forest_importance(X_train, y_train, feature_cols):
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    importance = model.feature_importances_
    logger.info("Random Forest trained")
    return model, dict(zip(feature_cols, importance))


def _shap_values(xgb_model, X_test):
    import shap
    explainer = shap.TreeExplainer(xgb_model)
    shap_vals = explainer.shap_values(X_test)
    logger.info(f"SHAP values computed — shape: {shap_vals.shape}")
    return explainer, shap_vals


def _plot_tree_importance(importance_dict: dict, save_path):
    sorted_imp = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    top_n = min(20, len(sorted_imp))
    names = [item[0] for item in sorted_imp[:top_n]][::-1]
    values = [item[1] for item in sorted_imp[:top_n]][::-1]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(names)), values, color="steelblue")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Importance (gain)")
    ax.set_title("XGBoost Feature Importance (Top 20)")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved tree importance plot → {save_path}")


def _plot_shap_summary(shap_vals, X_test, save_path):
    import shap
    fig, ax = plt.subplots(figsize=(10, 8))
    plt.sca(ax)
    shap.summary_plot(shap_vals, X_test, show=False)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved SHAP summary plot → {save_path}")


def _plot_comparison(importance_dicts: dict, save_path):
    all_features = set()
    for d in importance_dicts.values():
        all_features.update(d.keys())
    all_features = sorted(all_features)

    top_features_union = set()
    for d in importance_dicts.values():
        sorted_f = sorted(d.items(), key=lambda x: x[1], reverse=True)
        top_features_union.update([f[0] for f in sorted_f[:10]])
    top_features_union = sorted(top_features_union)

    if not top_features_union:
        logger.warning("No features to compare")
        return

    methods = list(importance_dicts.keys())
    n_methods = len(methods)
    n_feats = len(top_features_union)

    fig, axes = plt.subplots(1, n_methods, figsize=(6 * n_methods, 8), sharey=True)
    if n_methods == 1:
        axes = [axes]

    colors = ["#2196F3", "#4CAF50", "#FF9800"]
    for idx, (method, ax) in enumerate(zip(methods, axes)):
        imp = importance_dicts[method]
        vals = [imp.get(f, 0.0) for f in top_features_union]
        order = np.argsort(vals)
        sorted_names = [top_features_union[i] for i in order]
        sorted_vals = [vals[i] for i in order]
        ax.barh(range(len(sorted_names)), sorted_vals, color=colors[idx % len(colors)])
        ax.set_yticks(range(len(sorted_names)))
        ax.set_yticklabels(sorted_names, fontsize=7)
        ax.set_xlabel("Importance")
        ax.set_title(method)

    fig.suptitle("Feature Importance Comparison Across Methods", fontsize=13, y=1.01)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved comparison plot → {save_path}")


def _rank_features(importance_dict: dict, top_n: int = 10) -> list:
    sorted_imp = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    return [name for name, _ in sorted_imp[:top_n]]


def run_feature_importance(location=None, test_days=30):
    logger.info(f"Running feature importance analysis (location={location}, test_days={test_days})")

    daily = prepare_daily_series(location=location)
    featured = create_forecasting_features(daily)
    X_train, X_test, y_train, y_test, feature_cols = _split_xy(featured, test_days=test_days)

    logger.info(f"Feature matrix: {X_train.shape[0]} train, {X_test.shape[0]} test, {len(feature_cols)} features")

    xgb_model, xgb_imp = _xgboost_importance(X_train, y_train, X_test, feature_cols)
    lgb_model, lgb_imp = _lightgbm_importance(X_train, y_train, X_test, feature_cols)
    rf_model, rf_imp = _random_forest_importance(X_train, y_train, feature_cols)

    explainer, shap_vals = _shap_values(xgb_model, X_test)

    importance_dicts = {
        "XGBoost": xgb_imp,
        "LightGBM": lgb_imp,
        "Random Forest": rf_imp,
    }

    _plot_tree_importance(xgb_imp, FIGURES_DIR / "feature_importance_tree.png")
    _plot_shap_summary(shap_vals, X_test, FIGURES_DIR / "feature_importance_shap.png")
    _plot_comparison(importance_dicts, FIGURES_DIR / "feature_importance_comparison.png")

    rankings = {method: _rank_features(imp) for method, imp in importance_dicts.items()}

    top_sets = {method: set(r[:5]) for method, r in rankings.items()}
    common_top5 = set.intersection(*top_sets.values()) if top_sets else set()
    logger.info(f"Common top-5 features across all methods: {common_top5}")

    results = {
        "rankings": rankings,
        "importance_dicts": importance_dicts,
        "shap_values": shap_vals,
        "shap_explainer": explainer,
        "X_test": X_test,
        "feature_columns": feature_cols,
        "common_top5": common_top5,
    }

    logger.info("Feature importance analysis complete")
    return results


if __name__ == "__main__":
    from src.utils.logging import setup_logging
    setup_logging()
    results = run_feature_importance()
    print("\n--- Top 10 Features per Method ---")
    for method, ranking in results["rankings"].items():
        print(f"\n{method}:")
        for i, feat in enumerate(ranking, 1):
            print(f"  {i:2d}. {feat}")
    print(f"\nCommon top-5: {results['common_top5']}")
