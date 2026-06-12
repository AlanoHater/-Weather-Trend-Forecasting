"""Execute full EDA analysis."""

from src.utils.logging import setup_logging
from src.visualization.eda import run_full_eda
import warnings
warnings.filterwarnings('ignore')

setup_logging()

print('=' * 60)
print('FASE 3: EXPLORATORY DATA ANALYSIS')
print('=' * 60)

results = run_full_eda(save_all=True)

print('\n' + '=' * 60)
print('EDA COMPLETE - Generated Visualizations:')
print('=' * 60)
for key in results.keys():
    print(f'  - {key}')

print('\nStationarity test results:')
for var, test in results['stationarity'].items():
    print(f'  {var}:')
    adf_stat = test["adf_stat"]
    adf_p = test["adf_pvalue"]
    adf_stat_val = test["is_stationary_adf"]
    kpss_stat = test["kpss_stat"]
    kpss_p = test["kpss_pvalue"]
    kpss_stat_val = test["is_stationary_kpss"]
    print(f'    ADF: stat={adf_stat:.4f}, p={adf_p:.4f}, stationary={adf_stat_val}')
    print(f'    KPSS: stat={kpss_stat:.4f}, p={kpss_p:.4f}, stationary={kpss_stat_val}')
