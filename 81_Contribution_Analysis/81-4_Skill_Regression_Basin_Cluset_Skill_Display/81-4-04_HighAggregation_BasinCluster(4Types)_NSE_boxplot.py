#%%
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

class_titles = [
    r"Class: high $\alpha$, high $D$, high $G$",
    r"Class: high $\alpha$, low $D$, high $G$",
    r"Class: low $\alpha$, high $D$, high $G$",
    r"Class: low $\alpha$, low $D$, high $G$",
]


w_off = [-1.5, -0.5, 0.5, 1.5]
d_off = [-2, -1, 1, 2]


# 时间尺度循环
for t in range(7):
    # 读取当前时间尺度的数据
    _t = tscale[t]
    _l = lead_name[t]

    # 读取EMOSfcst径流预报的NSE评价指标
    nse_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/ECMWF_S2S_emosfcst_CAMELS/'
    nse_da = xr.open_dataarray(nse_dir + f'ECMWFemosfcst_CAMELS_nse_{_t}_{_l}_totalQ(mm)_2010-2013.nc')
    nse_da = nse_da.sel(year='AllYears')   # dims: (lead, basin_id)

    # 类别循环，分别选出每个类别的流域数据
    for i in range(4):
        # 挑选符合当前规则的流域代码
        selected_basin_id = coef_df[cond[i]].copy()['basin_id'].values
        basin_samples = len(selected_basin_id)

        nse_da_class = nse_da.sel(basin_id=selected_basin_id).copy()  # dims: (lead, basin_id)
        nse_da_class_data = nse_da_class.values.T

        # 绘制箱线图
        w = 0.15
        d = 0.015
        ax_list[t].boxplot(nse_da_class_data, positions=xticks[t]+w_off[i]*w+d_off[i]*d, widths=w, patch_artist=True, flierprops={'markersize': 2}, 
                        showfliers=False, label=class_titles[i] + f' (n={basin_samples})', 
                        medianprops={"color": "white", "linewidth": 1.5},
                        boxprops={"facecolor": colors[i], "edgecolor": "black", "linewidth": 0.5, "alpha": 0.8},
                        whiskerprops={"color": colors[i], "linewidth": 1.5},
                        capprops={"color": colors[i], "linewidth": 1.5}, zorder=2)

    ax_list[t].axhline(0, color='black', linestyle='--', linewidth=1.5, zorder=1)

    ax_list[t].set_xticks(xticks[t])
    ax_list[t].set_xticklabels(xlabel[t], fontsize=20)
    ax_list[t].set_xlabel('Forecast day', fontsize=20)
    ax_list[t].set_ylabel('NSE', fontsize=20)
    ax_list[t].tick_params(labelsize=18)
    ax_list[t].set_title(title[t], fontsize=24, pad=15)
    ax_list[t].legend(loc='upper right', fontsize=20, ncol=2) if t == 0 else None
        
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

savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-4_Skill_Regression_Basin_Cluset_Skill_Display/'
os.makedirs(savedir, exist_ok=True)
fig.savefig(savedir + f'81-4-04_HighAggregation_BasinCluster(4Types)_NSE_boxplot.jpg', dpi=300)






# %%
