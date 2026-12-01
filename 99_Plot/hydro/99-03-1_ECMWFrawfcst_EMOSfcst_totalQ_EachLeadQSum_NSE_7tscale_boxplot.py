#%%
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

def bad_basin_filter(da):
    """
    将NSE小于-10的流域删除
    """
    bad_basin_mask = (da < -10).any(dim=['lead'])
    filtered_da = da.sel(
        basin_id=da.basin_id[~bad_basin_mask]
    )
    return filtered_da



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


colors = ['#8D2F25', '#3E608D', '#8D2F25', '#3E608D']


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

    # ECMWFrawfcst Q pred NSE (totalQ)
    raw1_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/ECMWF_S2S_rawfcst_CAMELS/'
    raw1_data = xr.open_dataarray(raw1_dir + f'ECMWFrawfcst_CAMELS_nse_{_t}_{_l}_totalQ(mm)_2010-2013.nc')  # basin_id, lead
    raw1_data = raw1_data.sel(year='AllYears')  # dims: (lead, basin_id)

    # EMOSfcst Q pred NSE (totalQ)
    emos1_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/ECMWF_S2S_emosfcst_CAMELS/'
    emos1_data = xr.open_dataarray(emos1_dir + f'ECMWFemosfcst_CAMELS_nse_{_t}_{_l}_totalQ(mm)_2010-2013.nc')  # basin_id, lead
    emos1_data = emos1_data.sel(year='AllYears')  # dims: (lead, basin_id)

    raw1_arr = raw1_data.values.T
    emos1_arr = emos1_data.values.T

    # ECMWFrawfcst Q pred NSE (EachLeadQSum)
    raw2_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/ECMWF_S2S_rawfcst_CAMELS_EachLeadQSum/'
    raw2_data = xr.open_dataarray(raw2_dir + f'ECMWFrawfcst_CAMELS_nse_{_t}_{_l}_EachLeadQSum(mm)_2010-2013.nc')  # basin_id, lead
    raw2_data = raw2_data.sel(year='AllYears')  # dims: (lead, basin_id)

    # EMOSfcst Q pred NSE (EachLeadQSum)
    emos2_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/ECMWF_S2S_emosfcst_CAMELS_EachLeadQSum/'
    emos2_data = xr.open_dataarray(emos2_dir + f'ECMWFemosfcst_CAMELS_nse_{_t}_{_l}_EachLeadQSum(mm)_2010-2013.nc')  # basin_id, lead
    emos2_data = emos2_data.sel(year='AllYears')  # dims: (lead, basin_id)

    raw2_arr = raw2_data.values.T
    emos2_arr = emos2_data.values.T

    w = 0.1
    d = 0.02

    # 绘制boxplot
    ax_list[t].boxplot(raw1_arr, positions=xticks[t]-1.5*w-1.5*d, widths=w, patch_artist=True, flierprops={'markersize': 2}, showfliers=False, label='ECMWF direct Q', 
                        medianprops={"color": "white", "linewidth": 1.5},
                        boxprops={"facecolor": colors[0], "edgecolor": colors[0], "linewidth": 0.5, "alpha": 0.5},
                        whiskerprops={"color": colors[0], "linewidth": 1.5, "alpha": 0.5},
                        capprops={"color": colors[0], "linewidth": 1.5, "alpha": 0.5}, zorder=2)
    ax_list[t].boxplot(emos1_arr, positions=xticks[t]-0.5*w-0.5*d, widths=w, patch_artist=True, flierprops={'markersize': 2}, showfliers=False, label='EMOS direct Q', 
                        medianprops={"color": "white", "linewidth": 1.5},
                        boxprops={"facecolor": colors[1], "edgecolor": colors[1], "linewidth": 0.5, "alpha": 0.5},
                        whiskerprops={"color": colors[1], "linewidth": 1.5, "alpha": 0.5},
                        capprops={"color": colors[1], "linewidth": 1.5, "alpha": 0.5}, zorder=2)
    ax_list[t].boxplot(raw2_arr, positions=xticks[t]+0.5*w+0.5*d, widths=w, patch_artist=True, flierprops={'markersize': 2}, showfliers=False, label='ECMWF sum Q', 
                        medianprops={"color": "white", "linewidth": 1.5},
                        boxprops={"facecolor": colors[2], "edgecolor": colors[2], "linewidth": 0.5},
                        whiskerprops={"color": colors[2], "linewidth": 1.5},
                        capprops={"color": colors[2], "linewidth": 1.5}, zorder=2)
    ax_list[t].boxplot(emos2_arr, positions=xticks[t]+1.5*w+1.5*d, widths=w, patch_artist=True, flierprops={'markersize': 2}, showfliers=False, label='EMOS sum Q', 
                        medianprops={"color": "white", "linewidth": 1.5},
                        boxprops={"facecolor": colors[3], "edgecolor": colors[3], "linewidth": 0.5},
                        whiskerprops={"color": colors[3], "linewidth": 1.5},
                        capprops={"color": colors[3], "linewidth": 1.5}, zorder=2)
    ax_list[t].axhline(0, color='black', linewidth=1, linestyle='--', zorder=1)

    ax_list[t].set_xticks(xticks[t])
    ax_list[t].set_xticklabels(xlabel[t], fontsize=20)
    ax_list[t].set_xlabel('Lead Time', fontsize=20)
    ax_list[t].set_ylabel('NSE', fontsize=20)
    ax_list[t].tick_params(labelsize=18)
    ax_list[t].set_title(title[t], fontsize=24, fontweight='bold', pad=10)
    ax_list[t].legend(loc='upper right', fontsize=20, ncol=2) if t == 0 else None


fig.subplots_adjust(left=0.05, right=0.98, bottom=0.05, top=0.95, wspace=0.3, hspace=0.3)

savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/99_Plot/hydro/'
fig.savefig(savedir + f'99-03-1_ECMWFrawfcst_EMOSfcst_totalQ_EachLeadQSum_NSE_7tscale_boxplot.jpg', dpi=600)



# %%
