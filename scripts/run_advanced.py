"""Execute all advanced analyses for Phase 5."""

import matplotlib
matplotlib.use("Agg")

import warnings
warnings.filterwarnings("ignore")

from src.utils.logging import setup_logging

setup_logging()

print("=" * 60)
print("FASE 5: ADVANCED ANALYSES")
print("=" * 60)

results = {}

# 1. Anomaly Detection
print("\n[1/5] Running Anomaly Detection...")
try:
    from src.modeling.anomaly_detection import run_anomaly_detection
    results["anomaly"] = run_anomaly_detection()
    print("  Anomaly Detection: OK")
    if "anomaly_counts" in results["anomaly"]:
        for method, count in results["anomaly"]["anomaly_counts"].items():
            print(f"    {method}: {count} anomalies")
except Exception as e:
    print(f"  Anomaly Detection: FAILED - {e}")

# 2. Advanced Models (XGBoost, LightGBM, RF + Ensemble)
print("\n[2/5] Running Advanced Models...")
try:
    from src.modeling.advanced_models import run_advanced_models
    adv_results = run_advanced_models(test_days=30)
    results["advanced_models"] = adv_results
    print("  Advanced Models: OK")
    if "comparison" in adv_results:
        print(adv_results["comparison"].to_string())
except Exception as e:
    print(f"  Advanced Models: FAILED - {e}")
    import traceback
    traceback.print_exc()

# 3. Climate Analysis
print("\n[3/5] Running Climate Analysis...")
try:
    from src.analysis.climate_analysis import run_climate_analysis
    results["climate"] = run_climate_analysis()
    print("  Climate Analysis: OK")
except Exception as e:
    print(f"  Climate Analysis: FAILED - {e}")
    import traceback
    traceback.print_exc()

# 4. Environmental Impact
print("\n[4/5] Running Environmental Impact Analysis...")
try:
    from src.analysis.environmental_impact import run_environmental_impact_analysis
    results["environmental"] = run_environmental_impact_analysis()
    print("  Environmental Impact: OK")
except Exception as e:
    print(f"  Environmental Impact: FAILED - {e}")
    import traceback
    traceback.print_exc()

# 5. Feature Importance
print("\n[5/5] Running Feature Importance Analysis...")
try:
    from src.modeling.feature_importance import run_feature_importance
    results["feature_importance"] = run_feature_importance(test_days=30)
    print("  Feature Importance: OK")
    if "top_features" in results["feature_importance"]:
        print(f"  Top 5 features: {results['feature_importance']['top_features']}")
except Exception as e:
    print(f"  Feature Importance: FAILED - {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("PHASE 5 COMPLETE")
print("=" * 60)
for key, val in results.items():
    status = "OK" if val else "EMPTY"
    print(f"  {key}: {status}")
