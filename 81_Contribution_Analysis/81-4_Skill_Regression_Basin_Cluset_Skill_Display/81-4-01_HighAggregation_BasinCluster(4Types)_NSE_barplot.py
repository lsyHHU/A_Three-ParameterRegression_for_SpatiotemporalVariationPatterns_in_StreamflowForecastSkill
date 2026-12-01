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
    "daily": "1-day",
    "3days": "3-day",
    "5days": "5-day",
    "weekly": "1-week",
    "biweekly": "2-week",
    "3weeks": "3-week",
    "4weeks": "4-week"
}



# 读取Skill Regression Coefficient csv文件
coef_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-2_Skill_Regression_Against_Horizon_Accumulation/81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv')
coef_csv['basin_id'] = coef_csv['basin_id'].astype(str).str.zfill(8)
# 只保留正常流域
coef_csv = coef_csv[coef_csv['flag'] == 0].copy()
# 只保留三个系数列
coef_df = coef_csv[
    ['basin_id', 'alpha', 'DecayRate', 'AggregationEffect']
].copy()


# 计算中位数阈值
alpha_q50 = coef_df['alpha'].quantile(0.5)
decay_q50 = coef_df['DecayRate'].quantile(0.5)
agg_q50 = coef_df['AggregationEffect'].quantile(0.5)


# 挑选规则
cond = [
    # 第一种：High Alpha + High Decay + High Aggregation
    (coef_df['alpha'] > alpha_q50) &
    (coef_df['DecayRate'] > decay_q50) &
    (coef_df['AggregationEffect'] > agg_q50),

    # 第二种：High Alpha + Low Decay + High Aggregation
    (coef_df['alpha'] > alpha_q50) &
    (coef_df['DecayRate'] <= decay_q50) &
    (coef_df['AggregationEffect'] > agg_q50),

    # 第三种: Low Alpha + High Decay + High Aggregation
    (coef_df['alpha'] <= alpha_q50) &
    (coef_df['DecayRate'] > decay_q50) &
    (coef_df['AggregationEffect'] > agg_q50),

    # 第四种：Low Alpha + Low Decay + High Aggregation
    (coef_df['alpha'] <= alpha_q50) &
    (coef_df['DecayRate'] <= decay_q50) &
    (coef_df['AggregationEffect'] > agg_q50),
]

class_name_list = [
    'High Alpha + High Decay + High Aggregation',
    'High Alpha + Low Decay + High Aggregation',
    'Low Alpha + High Decay + High Aggregation',
    'Low Alpha + Low Decay + High Aggregation',
]


samples = []  # 空列表，存储每个分类的流域样本数
metric_metric_dict_list = []  # 空列表，存储每个分类的NSE评价指标
# 规则循环
for i in range(4):
    # 挑选符合当前规则的流域代码
    selected_basin_id = coef_df[cond[i]].copy()['basin_id'].values
    basin_samples = len(selected_basin_id)
    samples.append(basin_samples)

    metric_dict = {}  # 存放每个时间尺度对应的评价指标

    # 时间尺度循环
    # 读取EMOSfcst径流预报的NSE评价指标
    nse_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/ECMWF_S2S_emosfcst_CAMELS/'
    for t in range(ntscale):
        _t = tscale[t]
        _l = lead_name[t]
        nse_da = xr.open_dataarray(nse_dir + f'ECMWFemosfcst_CAMELS_nse_{_t}_{_l}_totalQ(mm)_2010-2013.nc')
        nse_da = nse_da.sel(year='AllYears', basin_id=selected_basin_id)   # dims: (lead, basin_id)
        # 对basin_id维度进行平均
        nse_mean_da = nse_da.mean(dim='basin_id', skipna=True)
        metric_dict[_t] = np.asarray(nse_mean_da.values)
        nse_da.close()

    metric_metric_dict_list.append(metric_dict)


# =========================
# -- 创建4个子图：2行2列
# =========================
fig, axes = plt.subplots(2, 2, figsize=(26, 12))
axes = axes.flatten()

# 固定颜色范围
cmap = plt.cm.RdYlBu
norm = mpl.colors.Normalize(vmin=0, vmax=0.7)

bar_height = 0.72
y_positions = np.arange(len(tscale))[::-1]
y_map = dict(zip(tscale, y_positions))


# =========================
# -- 循环绘制每个分类子图
# =========================
for i, ax in enumerate(axes):

    class_name = class_name_list[i]
    samples_num = samples[i]
    metric_dict = metric_metric_dict_list[i]

    # ---------- 画区间条带 ----------
    for ts in tscale:

        y = y_map[ts]
        ranges = lead_ranges[ts]
        nse_values = np.asarray(metric_dict[ts]).ravel()

        for (start_day, end_day), nse in zip(ranges, nse_values):

            width = end_day - start_day + 1

            if np.isfinite(nse):
                color = cmap(norm(nse))
                label = f"{nse:.2f}"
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
                fontsize=9
            )

    # ---------- 子图标题 ----------
    ax.set_title(f"{class_name}\n(n={samples_num})", fontsize=18, fontweight='bold')

    # ---------- 坐标范围 ----------
    ax.set_xlim(0.5, 30.5)
    ax.set_ylim(-0.8, len(tscale)-0.2)

    # ---------- 参考线 ----------
    for day in [7, 14, 21, 28]:
        ax.axvline(day+0.5, color='gray', linestyle='--', linewidth=0.6, alpha=0.5)

    # ---------- y轴 ----------
    ax.set_yticks([y_map[ts] for ts in tscale])
    ax.set_yticklabels([display_labels[ts] for ts in tscale], fontsize=14)
    ax.set_ylabel("Timescale", fontsize=16)

    # ---------- x轴 ----------
    ax.set_xticks([1,7,14,21,28])
    ax.set_xlabel("Forecast day", fontsize=16)

    # ---------- ticklabel大小 ----------
    ax.tick_params(axis='both', which='major', labelsize=16)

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
    cbar.set_label('NSE', fontsize=16)
    cbar.ax.tick_params(labelsize=14)



fig.subplots_adjust(left=0.06, right=0.94, bottom=0.05, top=0.95, wspace=0.25, hspace=0.3)
savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-4_Skill_Regression_Basin_Cluset_Skill_Display/'
os.makedirs(savedir, exist_ok=True)
fig.savefig(savedir + '81-4-01_HighAggregation_BasinCluster(4Types)_NSE_barplot.jpg', dpi=600)



# %%
