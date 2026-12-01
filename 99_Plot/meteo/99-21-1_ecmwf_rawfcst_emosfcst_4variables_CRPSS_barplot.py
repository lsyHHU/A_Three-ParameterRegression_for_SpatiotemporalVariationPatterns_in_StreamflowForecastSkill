#%%
import os
import pandas as pd
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib as mpl
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


tscale = ['daily', '3days', '5days', 'weekly', 'biweekly', '3weeks', '4weeks']
ntscale = len(tscale)

lead_name = ['30lead', '10lead', '6lead', '4lead', '2lead', '1lead', '1lead']
lead_ranges = {
    "daily":   [(i, i) for i in range(1, 31)],
    "3days":   [(1, 3), (4, 6), (7, 9), (10, 12), (13, 15),
                (16, 18), (19, 21), (22, 24), (25, 27), (28, 30)],
    "5days":   [(1, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30)],
    "weekly":  [(1, 7), (8, 14), (15, 21), (22, 28)],
    "biweekly":[(1, 14), (15, 28)],
    "3weeks":  [(1, 21)],
    "4weeks":  [(1, 28)]
}

display_labels = {
    "daily": "Daily",
    "3days": "3-day",
    "5days": "5-day",
    "weekly": "Weekly",
    "biweekly": "Biweekly",
    "3weeks": "3-week",
    "4weeks": "4-week"
}


def load_metric(datadir):
    """
    输入datadir
    返回7个时间尺度的评价指标组成的字典
    """
    metric_dict = {}
    for t in range(ntscale):
        _t = tscale[t]
        metric = xr.open_dataarray(datadir + f'crpss_{_t}.nc')
        # 求所有流域的平均值
        metric_mean = metric.mean(dim='basin_id', skipna=True)
        metric_dict[_t] = np.asarray(metric_mean.values)
        metric.close()
    
    return metric_dict

    
# =========================
# ------ 数据读取
# =========================

# 读取rawfcst, EMOSfcst 4个预报变量的CRPSS评价指标
rootdir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-2_Verification_forcing/'

raw_prcp_dict = load_metric(rootdir + '91-2-1_ECMWF_rawfcst_prcp_verif/')
raw_tmin_dict = load_metric(rootdir + '91-2-2_ECMWF_rawfcst_tmin_verif/')
raw_tmax_dict = load_metric(rootdir + '91-2-3_ECMWF_rawfcst_tmax_verif/')  
raw_srad_dict = load_metric(rootdir + '91-2-4_ECMWF_rawfcst_srad_verif/')

emos_prcp_dict = load_metric(rootdir + '91-2-11_ECMWF_EMOSfcst_prcp_verif/')
emos_tmin_dict = load_metric(rootdir + '91-2-12_ECMWF_EMOSfcst_tmin_verif/')
emos_tmax_dict = load_metric(rootdir + '91-2-13_ECMWF_EMOSfcst_tmax_verif/')  
emos_srad_dict = load_metric(rootdir + '91-2-14_ECMWF_EMOSfcst_srad_verif/')

metric_list = [
    raw_prcp_dict, emos_prcp_dict,
    raw_tmin_dict, emos_tmin_dict,
    raw_tmax_dict, emos_tmax_dict,
    raw_srad_dict, emos_srad_dict
]



# =========================
# ------ 创建8个子图：4行2列
# =========================
fig, axes = plt.subplots(4, 2, figsize=(30, 25))
axes = axes.flatten()

bar_height = 0.72
y_positions = np.arange(len(tscale))[::-1]
y_map = dict(zip(tscale, y_positions))

title_list = [
    'Raw ECMWF precipitation CRPSS', 'EMOS precipitation CRPSS',
    'Raw ECMWF minimum air temperature CRPSS', 'EMOS minimum air temperature CRPSS',
    'Raw ECMWF maximum air temperature CRPSS', 'EMOS maximum air temperature CRPSS',
    'Raw ECMWF shortwave radiation CRPSS', 'EMOS shortwave radiation CRPSS'
]


# 统一每个变量的vmin, vmax
vmin_list = [-40, -40, -60, -60, -60, -60, -60, -60]
vmax_list = [40, 40, 60, 60, 60, 60, 60, 60]

# =========================
# ------ 循环绘制每个区域子图
# =========================

for i, ax in enumerate(axes):

    metric_dict = metric_list[i]

    # ---------- 该子图的颜色范围 ----------
    vmin = vmin_list[i]
    vmax = vmax_list[i]

    cmap = plt.cm.RdBu
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

    # ---------- 画区间条带 ----------
    for ts in tscale:

        y = y_map[ts]
        ranges = lead_ranges[ts]
        values = np.asarray(metric_dict[ts]).ravel()

        for (start_day, end_day), val in zip(ranges, values):

            width = end_day - start_day + 1

            if np.isfinite(val):
                color = cmap(norm(val))
                label = f"{val:.1f}"
            else:
                color = 'lightgray'
                label = ""

            rect = patches.Rectangle(
                (start_day - 0.5, y - bar_height/2),
                width,
                bar_height,
                facecolor=color,
                edgecolor='black',
                linewidth=0.6,
                alpha=0.8
            )

            ax.add_patch(rect)

            x_center = (start_day + end_day) / 2

            ax.text(
                x_center, y,
                label,
                ha='center',
                va='center',
                fontsize=10
            )

    # ---------- 子图标题 ----------
    ax.set_title(f"{title_list[i]}", fontsize=22, pad=8.0)

    ax.text(
        0.015, 1.07, f'({chr(97+i)})',
        transform=ax.transAxes,
        ha='left',
        va='top',
        fontsize=22,
        fontweight='bold'
    )

    # ---------- 坐标范围 ----------
    ax.set_xlim(0.5, 30.5)
    ax.set_ylim(-0.8, len(tscale)-0.2)

    # ---------- 参考线 ----------
    for day in [7, 14, 21, 28]:
        ax.axvline(day+0.5, color='gray', linestyle='--', linewidth=0.6, alpha=0.5)

    # ---------- y轴 ----------
    ax.set_yticks([y_map[ts] for ts in tscale])
    ax.set_yticklabels([display_labels[ts] for ts in tscale], fontsize=16)
    if i % 2 == 0:
        ax.set_ylabel("Accumulation scale", fontsize=18)

    # ---------- x轴 ----------
    ax.set_xticks([1,7,14,21,28])
    ax.set_xticklabels([1,7,14,21,28], fontsize=16)
    if i == 6 or i == 7:
        ax.set_xlabel("Forecast day", fontsize=18)

    # ---------- 每个子图单独 colorbar ----------
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    cax = inset_axes(
        ax,
        width="2%",
        height="80%",
        loc='right',
        borderpad=-3.0
    )

    cbar = plt.colorbar(sm, cax=cax, extend='both')
    cbar.set_label('CRPSS (%)', fontsize=16)
    cbar.ax.tick_params(labelsize=16)
    


fig.subplots_adjust(left=0.06, right=0.94, bottom=0.05, top=0.97, wspace=0.25, hspace=0.2)
savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/99_Plot/meteo/'
fig.savefig(savedir + '99-21-1_ecmwf_rawfcst_emosfcst_4variables_CRPSS_barplot.jpg', dpi=300)





# %%
