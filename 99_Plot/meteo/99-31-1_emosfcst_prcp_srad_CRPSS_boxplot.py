#%%import os
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec



tscale = ['daily', '3days', '5days', 'weekly', 'biweekly', '3weeks', '4weeks']
ntscale = len(tscale)
lead_name = ['30lead', '10lead', '6lead', '4lead', '2lead', '1lead', '1lead']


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


colors = plt.cm.plasma(np.linspace(0.2, 0.8, 4))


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
title = [
    'Accumulation scale: daily', 
    'Accumulation scale: 3 days', 
    'Accumulation scale: 5 days', 
    'Accumulation scale: weekly',
    'Accumulation scale: biweekly', 
    'Accumulation scale: 3 weeks', 
    'Accumulation scale: 4 weeks'
]



for t in range(7):
    # 读取当前时间尺度的数据
    _t = tscale[t]
    _l = lead_name[t]

    # 读取当前时间尺度的CRPSS数据
    datadir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-2_Verification_forcing/'
    emos_prcp_crpss = xr.open_dataarray(datadir + f'91-2-21_ECMWF_EMOSfcst_prcp_verif_Seasonal_BasinType/ECMWFemosfcst_CAMELS_crpss_{_t}_{_l}_totalPrcp_Seasonal_BasinType_2010-2013.nc')  # (basin_id, lead)
    emos_srad_crpss = xr.open_dataarray(datadir + f'91-2-24_ECMWF_EMOSfcst_srad_verif_Seasonal_BasinType/ECMWFemosfcst_CAMELS_crpss_{_t}_{_l}_totalSrad_Seasonal_BasinType_2010-2013.nc')

    prcp_cold_data = emos_prcp_crpss.sel(season='cold').mean(dim='basin_type', skipna=True).values.T
    prcp_warm_data = emos_prcp_crpss.sel(season='warm').mean(dim='basin_type', skipna=True).values.T
    srad_cold_data = emos_srad_crpss.sel(season='cold').mean(dim='basin_type', skipna=True).values.T
    srad_warm_data = emos_srad_crpss.sel(season='warm').mean(dim='basin_type', skipna=True).values.T

    w = 0.15
    d = 0.015

    # 绘制boxplot
    ax_list[t].boxplot(prcp_cold_data, positions=xticks[t]-1.5*w-2*d, widths=w, patch_artist=True, flierprops={'markersize': 2}, showfliers=False, label='EMOS Prcp (cold)', 
                        medianprops={"color": "white", "linewidth": 1.5},
                        boxprops={"facecolor": colors[0], "edgecolor": "black", "linewidth": 0.5, "alpha": 0.8, "hatch": '///'},
                        whiskerprops={"color": colors[0], "linewidth": 1.5},
                        capprops={"color": colors[0], "linewidth": 1.5}, zorder=2)
    ax_list[t].boxplot(prcp_warm_data, positions=xticks[t]-0.5*w-d, widths=w, patch_artist=True, flierprops={'markersize': 2}, showfliers=False, label='EMOS Prcp (warm)', 
                        medianprops={"color": "white", "linewidth": 1.5},
                        boxprops={"facecolor": colors[1], "edgecolor": "black", "linewidth": 0.5, "alpha": 0.8},
                        whiskerprops={"color": colors[1], "linewidth": 1.5},
                        capprops={"color": colors[1], "linewidth": 1.5}, zorder=2)
    ax_list[t].boxplot(srad_cold_data, positions=xticks[t]+0.5*w+d, widths=w, patch_artist=True, flierprops={'markersize': 2}, showfliers=False, label='EMOS Srad (cold)', 
                        medianprops={"color": "white", "linewidth": 1.5},
                        boxprops={"facecolor": colors[2], "edgecolor": "black", "linewidth": 0.5, "alpha": 0.8, "hatch": '///'},
                        whiskerprops={"color": colors[2], "linewidth": 1.5},
                        capprops={"color": colors[2], "linewidth": 1.5}, zorder=2)
    ax_list[t].boxplot(srad_warm_data, positions=xticks[t]+1.5*w+2*d, widths=w, patch_artist=True, flierprops={'markersize': 2}, showfliers=False, label='EMOS Srad (warm)', 
                        medianprops={"color": "white", "linewidth": 1.5},
                        boxprops={"facecolor": colors[3], "edgecolor": "black", "linewidth": 0.5, "alpha": 0.8},
                        whiskerprops={"color": colors[3], "linewidth": 1.5},
                        capprops={"color": colors[3], "linewidth": 1.5}, zorder=2)
    ax_list[t].axhline(0, color='black', linestyle='--', linewidth=1.5, zorder=1)

    ax_list[t].set_xticks(xticks[t])
    ax_list[t].set_xticklabels(xlabel[t], fontsize=20)
    ax_list[t].set_xlabel('Forecast day', fontsize=20)
    ax_list[t].set_ylabel('CRPSS (%)', fontsize=20)
    ax_list[t].tick_params(labelsize=18)
    ax_list[t].set_title(title[t], fontsize=24, pad=15)
    ax_list[t].legend(loc='upper right', fontsize=20) if t == 0 else None

    if t < 4:
        ax_list[t].text(
            0.01, 1.065, 
            f'({chr(97+t)})',
            transform=ax_list[t].transAxes,
            fontsize=24,
            fontweight='bold',
            va='center', ha='left'
        )
    else:
        ax_list[t].text(
            -0.15, 1.065, 
            f'({chr(97+t)})',
            transform=ax_list[t].transAxes,
            fontsize=24,
            fontweight='bold',
            va='center', ha='left'
        )

    

fig.subplots_adjust(left=0.05, right=0.98, bottom=0.05, top=0.95, wspace=0.3, hspace=0.3)

savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/99_Plot/meteo/'
os.makedirs(savedir, exist_ok=True)
fig.savefig(savedir + f'99-31-1_emosfcst_prcp_srad_CRPSS_boxplot.jpg', dpi=300)






# %%
