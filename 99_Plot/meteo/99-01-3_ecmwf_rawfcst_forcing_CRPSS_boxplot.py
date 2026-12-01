#%%
import os
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


tscale = ['daily', '3days', '5days', 'weekly', 'biweekly', '3weeks', '4weeks']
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


colors = ['#B42B22', '#315A89', '#0E8585', '#996E2E']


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


for t in range(7):
    # 读取当前时间尺度的数据
    _t = tscale[t]
    _l = lead_name[t]

    datadir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-2_Verification_forcing/'
    prcp = xr.open_dataarray(datadir + f'91-2-1_ECMWF_rawfcst_prcp_verif/crpss_{_t}.nc')  # basin_id, lead
    tmin = xr.open_dataarray(datadir + f'91-2-2_ECMWF_rawfcst_tmin_verif/crpss_{_t}.nc')
    tmax = xr.open_dataarray(datadir + f'91-2-3_ECMWF_rawfcst_tmax_verif/crpss_{_t}.nc')
    srad = xr.open_dataarray(datadir + f'91-2-4_ECMWF_rawfcst_srad_verif/crpss_{_t}.nc')

    prcp_arr = prcp.values
    tmin_arr = tmin.values
    tmax_arr = tmax.values
    srad_arr = srad.values

    w = 0.15
    d = 0.02

    # 绘制boxplot
    ax_list[t].boxplot(prcp_arr, positions=xticks[t]-1.5*w-1.5*d, widths=w, patch_artist=True, flierprops={'markersize': 2}, showfliers=False, label='Prcp', 
                        medianprops={"color": "white", "linewidth": 1.5},
                        boxprops={"facecolor": colors[0], "edgecolor": colors[0], "linewidth": 0.5},
                        whiskerprops={"color": colors[0], "linewidth": 1.5},
                        capprops={"color": colors[0], "linewidth": 1.5}, zorder=2)
    ax_list[t].boxplot(tmin_arr, positions=xticks[t]-0.5*w-0.5*d, widths=w, patch_artist=True, flierprops={'markersize': 2}, showfliers=False, label='Tmin', 
                        medianprops={"color": "white", "linewidth": 1.5},
                        boxprops={"facecolor": colors[1], "edgecolor": colors[1], "linewidth": 0.5},
                        whiskerprops={"color": colors[1], "linewidth": 1.5},
                        capprops={"color": colors[1], "linewidth": 1.5}, zorder=2)
    ax_list[t].boxplot(tmax_arr, positions=xticks[t]+0.5*w+0.5*d, widths=w, patch_artist=True, flierprops={'markersize': 2}, showfliers=False, label='Tmax', 
                        medianprops={"color": "white", "linewidth": 1.5},
                        boxprops={"facecolor": colors[2], "edgecolor": colors[2], "linewidth": 0.5},
                        whiskerprops={"color": colors[2], "linewidth": 1.5},
                        capprops={"color": colors[2], "linewidth": 1.5}, zorder=2)
    ax_list[t].boxplot(srad_arr, positions=xticks[t]+1.5*w+1.5*d, widths=w, patch_artist=True, flierprops={'markersize': 2}, showfliers=False, label='Srad', 
                        medianprops={"color": "white", "linewidth": 1.5},
                        boxprops={"facecolor": colors[3], "edgecolor": colors[3], "linewidth": 0.5},
                        whiskerprops={"color": colors[3], "linewidth": 1.5},
                        capprops={"color": colors[3], "linewidth": 1.5}, zorder=2)
    ax_list[t].axhline(0, color='black', linewidth=1.5, linestyle='--', zorder=1)

    ax_list[t].set_xticks(xticks[t])
    ax_list[t].set_xticklabels(xlabel[t], fontsize=20)
    ax_list[t].set_xlabel('Lead Time', fontsize=20)
    ax_list[t].set_ylabel('CRPSS (%)', fontsize=20)
    ax_list[t].tick_params(labelsize=18)
    ax_list[t].set_title(title[t], fontsize=24, fontweight='bold', pad=10)
    ax_list[t].legend(loc='upper right', fontsize=20, ncol=2) if t == 0 else None
    ax_list[t].set_ylim(-100, 100)


fig.subplots_adjust(left=0.05, right=0.98, bottom=0.05, top=0.95, wspace=0.3, hspace=0.3)

savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/99_Plot/meteo/'
os.makedirs(savedir, exist_ok=True)
# fig.savefig(savedir + f'99-01-3_ecmwf_rawfcst_forcing(4variables)_CRPSS_boxplot.jpg', dpi=600)




    





# %%
