#%%
"""
Plot observed NSE vs fitted NSE for the 2-D response-surface fitting results.

Optimized pooled scatter version:
1. Different timescales use different markers.
2. Timescale colors are sampled from the viridis colormap.
3. The upper-left diagnostic annotation is arranged as a table:
   - Median basin-wise R2
   - Bias and N for each timescale

Each scatter point represents one basin × timescale × lead NSE value.

Expected input files:
1. 81-2-01_NSE_response_surface_fitted_points(no_Interaction)_AllYears.csv
2. 81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv  [optional, for basin-level R2 annotation and flag filtering]
3. 81-2-01_NSE_response_surface_global_diagnostics(no_Interaction)_AllYears.csv  [optional]
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ============================================================
# 1. User settings
# ============================================================

# Directory containing the output CSV files from the fitted-NSE script
RESULT_DIR = (
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/"
    "81_Attribution_Analysis/81-2_Skill_Regression_Against_Horizon_Accumulation/"
)

# Input files
FITTED_POINTS_CSV = os.path.join(
    RESULT_DIR,
    "81-2-01_NSE_response_surface_fitted_points(no_Interaction)_AllYears.csv"
)

# Output directory for figures
FIG_DIR = os.path.join(RESULT_DIR, "81-2-01-02_ObservedNSE_FittedNSE_Residual_7tscale_boxplot")
os.makedirs(FIG_DIR, exist_ok=True)

# Whether to keep only basins with flag == 0 in the coefficient file
FILTER_NORMAL_BASINS = True







tscale = ['daily', '3days', '5days', 'weekly', 'biweekly', '3weeks', '4weeks']
lead_name = ['30lead', '10lead', '6lead', '4lead', '2lead', '1lead', '1lead']
nlead = [30, 10, 6, 4, 2, 1, 1]


# 生成画布
fig = plt.figure(figsize=(35, 20))
gs = GridSpec(nrows=3, ncols=5, figure=fig)

# 第1行：横跨5列
ax1 = fig.add_subplot(gs[0, :])

# 第2行：横跨3列、横跨2列
ax2 = fig.add_subplot(gs[1, :3])
ax3 = fig.add_subplot(gs[1, 3:])

# 第3行：横跨2列、1列、1列
ax4 = fig.add_subplot(gs[2, :2])
ax5 = fig.add_subplot(gs[2, 2])
ax6 = fig.add_subplot(gs[2, 3])
ax7 = fig.add_subplot(gs[2, 4])

ax_list = [ax1, ax2, ax3, ax4, ax5, ax6, ax7]


colors = ['#8D2F25']


xlabel = [
    [f'Day {i}' for i in range(1, 31)],
    ['Day 1-3', 'Day 4-6', 'Day 7-9', 'Day 10-12', 'Day 13-15', 'Day 16-18', 'Day 19-21', 'Day 22-24', 'Day 25-27', 'Day 28-30'],
    ['Day 1-5', 'Day 6-10', 'Day 11-15', 'Day 16-20', 'Day 21-25', 'Day 26-30'],
    ['Day 1-7', 'Day 8-14', 'Day 15-21', 'Day 22-28'],
    ['Day 1-14', 'Day 15-28'],
    ['Day 1-21'],
    ['Day 1-28']
]
xticks = [
    np.arange(30),
    np.arange(10),
    np.arange(6),
    np.arange(4),
    np.arange(2),
    np.arange(1),
    np.arange(1)
]
title = ['Timescale: Daily', 'Timescale: 3 days', 'Timescale: 5 days', 'Timescale: Weekly',
         'Timescale: Biweekly', 'Timescale: 3 weeks', 'Timescale: 4 weeks']



# 读取数据
data = pd.read_csv(FITTED_POINTS_CSV)
data['basin_id'] = data['basin_id'].astype(str).str.zfill(8)



for t in range(7):
    # 读取当前时间尺度的数据
    _t = tscale[t]
    _l = lead_name[t]

    # 挑选出当前时间尺度的数据
    data_t = data[data['tscale'] == _t].copy()

    error_data = data_t['error']
    error_data_arr = np.array(error_data).reshape(-1, nlead[t])   # (nbasin, nlead)

    # 绘制箱线图
    w = 0.1
    ax_list[t].boxplot(error_data_arr, positions=xticks[t], widths=w, patch_artist=True, flierprops={'markersize': 2}, showfliers=False, label='ECMWF runoff', 
                        medianprops={"color": "white", "linewidth": 1.5},
                        boxprops={"facecolor": colors[0], "edgecolor": colors[0], "linewidth": 0.5},
                        whiskerprops={"color": colors[0], "linewidth": 1.5},
                        capprops={"color": colors[0], "linewidth": 1.5}, zorder=2)


    








    


# %%
