# -*- coding: utf-8 -*-
# ============================================================
# Fig. S1  二维参数敏感性响应面图
# 3行 × 3列：
#   第1行：改变 alpha
#   第2行：改变 D (DecayRate)
#   第3行：改变 G (AggregationEffect)
# 其余两个参数固定为中位数
# ============================================================

#%%
import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib as mpl
from pathlib import Path

# ============================================================
# 1. 基本设置
# ============================================================

coef_csv = Path(
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "99_Results/81_Attribution_Analysis/"
    "81-2_Skill_Regression_Against_Horizon_Accumulation/"
    "81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv"
)
savedir = Path(
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "99_Results/81_Attribution_Analysis/"
    "81-2_Skill_Regression_Against_Horizon_Accumulation/"
)
os.makedirs(savedir, exist_ok=True)

save_path = os.path.join(savedir, '81-2-06-01_Regression_Coefficients_Example_ResponseSurface_plot.jpg')

# 是否在每个色块中标注预测NSE数值
ANNOTATE_CELL_VALUE = True

# 分位数设置：low / median / high
q_low, q_mid, q_high = 0.10, 0.50, 0.90
q_levels = [q_low, q_mid, q_high]
q_labels = ['Low', 'Median', 'High']

# 条带高度
bar_height = 0.72

# 字体大小
title_fs = 15
axis_fs = 13
tick_fs = 13
text_fs = 7


# ============================================================
# 2. skill-point 元数据（与原模型一致）
# ============================================================

tscale_order = ['daily', '3days', '5days', 'weekly', 'biweekly', '3weeks', '4weeks']

display_labels = {
    'daily': 'Daily',
    '3days': '3-day',
    '5days': '5-day',
    'weekly': 'Weekly',
    'biweekly': 'Biweekly',
    '3weeks': '3-week',
    '4weeks': '4-week',
}

lead_ranges = {
    'daily':    [(i, i) for i in range(1, 31)],
    '3days':    [(1, 3), (4, 6), (7, 9), (10, 12), (13, 15),
                 (16, 18), (19, 21), (22, 24), (25, 27), (28, 30)],
    '5days':    [(1, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30)],
    'weekly':   [(1, 7), (8, 14), (15, 21), (22, 28)],
    'biweekly': [(1, 14), (15, 28)],
    '3weeks':   [(1, 21)],
    '4weeks':   [(1, 28)],
}


def weighted_mean_std(x, w):
    """加权均值和加权标准差"""
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    w = w / np.sum(w)
    mean = np.sum(w * x)
    var = np.sum(w * (x - mean) ** 2)
    std = np.sqrt(var)
    return mean, std


def build_skill_point_metadata():
    """
    只基于 verification target 结构构造 skill-point 元数据。
    与原回归中保持一致：
      - Horizon = target window midpoint
      - 每个时间尺度的每个点权重 = 1 / 该时间尺度的target个数
    """
    records = []

    for ts in tscale_order:
        ranges = lead_ranges[ts]
        acc = ranges[0][1] - ranges[0][0] + 1
        n_targets = len(ranges)
        weight = 1.0 / n_targets

        for i, (start_day, end_day) in enumerate(ranges, start=1):
            horizon = (start_day + end_day) / 2.0
            records.append({
                'tscale': ts,
                'lead_index': i,
                'start_day': start_day,
                'end_day': end_day,
                'Accumulation': acc,
                'Horizon': horizon,
                'weight': weight
            })

    meta = pd.DataFrame(records)

    # 与原模型一致：对 log(H), log(A) 做加权标准化
    meta['logH'] = np.log(meta['Horizon'])
    meta['logA'] = np.log(meta['Accumulation'])

    mean_logH, std_logH = weighted_mean_std(meta['logH'], meta['weight'])
    mean_logA, std_logA = weighted_mean_std(meta['logA'], meta['weight'])

    meta['xH'] = (meta['logH'] - mean_logH) / std_logH
    meta['xA'] = (meta['logA'] - mean_logA) / std_logA

    return meta, mean_logH, std_logH, mean_logA, std_logA


def predict_nse(meta_df, alpha, D, G):
    """
    模型形式：
        NSE_hat = alpha - D * xH + G * xA
    注意：
        D = DecayRate = -beta_H
        G = AggregationEffect = beta_A
    """
    out = meta_df.copy()
    out['pred_nse'] = alpha - D * out['xH'] + G * out['xA']
    return out


# ============================================================
# 3. 读取参数结果，并提取 low / median / high
# ============================================================

coef_df = pd.read_csv(coef_csv)

# 只保留正常流域（与已有分析保持一致）
if 'flag' in coef_df.columns:
    coef_df = coef_df[coef_df['flag'] == 0].copy()

# 保证存在 DecayRate / AggregationEffect
if 'DecayRate' not in coef_df.columns:
    coef_df['DecayRate'] = -coef_df['beta_H']
if 'AggregationEffect' not in coef_df.columns:
    coef_df['AggregationEffect'] = coef_df['beta_A']

# 只取需要的参数列
param_df = coef_df[['alpha', 'DecayRate', 'AggregationEffect']].copy()

# 分位数
param_quantiles = {
    'alpha': param_df['alpha'].quantile(q_levels).values,
    'DecayRate': param_df['DecayRate'].quantile(q_levels).values,
    'AggregationEffect': param_df['AggregationEffect'].quantile(q_levels).values,
}

# 中位数
alpha_med = param_df['alpha'].quantile(q_mid)
D_med = param_df['DecayRate'].quantile(q_mid)
G_med = param_df['AggregationEffect'].quantile(q_mid)

# ============================================================
# 4. 构造 skill-point 元数据，并计算全部面板的预测结果
# ============================================================

meta_df, mean_logH, std_logH, mean_logA, std_logA = build_skill_point_metadata()

panel_specs = []
all_pred_values = []

# 3行分别对应 alpha / D / G
row_params = ['alpha', 'DecayRate', 'AggregationEffect']

for row_param in row_params:
    row_panels = []
    for q, qlab in zip(q_levels, q_labels):
        alpha_use = alpha_med
        D_use = D_med
        G_use = G_med

        if row_param == 'alpha':
            alpha_use = param_df['alpha'].quantile(q)
        elif row_param == 'DecayRate':
            D_use = param_df['DecayRate'].quantile(q)
        elif row_param == 'AggregationEffect':
            G_use = param_df['AggregationEffect'].quantile(q)

        pred_df = predict_nse(meta_df, alpha_use, D_use, G_use)
        all_pred_values.extend(pred_df['pred_nse'].values.tolist())

        row_panels.append({
            'row_param': row_param,
            'level_label': qlab,
            'alpha': alpha_use,
            'D': D_use,
            'G': G_use,
            'pred_df': pred_df
        })

    panel_specs.append(row_panels)

# 统一色标范围
all_pred_values = np.asarray(all_pred_values, dtype=float)
vmin = math.floor(np.nanmin(all_pred_values) * 10) / 10
vmax = math.ceil(np.nanmax(all_pred_values) * 10) / 10

# 如果你想固定色标，也可以手动写成：
vmin, vmax = -0.1, 0.85

cmap = plt.cm.RdYlBu
norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

# y轴位置（与参考脚本一致：daily在上）
y_positions = np.arange(len(tscale_order))[::-1]
y_map = dict(zip(tscale_order, y_positions))

# ============================================================
# 5. 开始绘图
# ============================================================

fig, axes = plt.subplots(3, 3, figsize=(25, 15))
axes = np.asarray(axes)

for i in range(3):          # 行
    for j in range(3):      # 列
        ax = axes[i, j]
        spec = panel_specs[i][j]
        pred_df = spec['pred_df']

        # 逐时间尺度画条带
        for ts in tscale_order:
            y = y_map[ts]
            sub = pred_df[pred_df['tscale'] == ts].copy()

            for _, row in sub.iterrows():
                start_day = row['start_day']
                end_day = row['end_day']
                nse = row['pred_nse']

                width = end_day - start_day + 1
                color = cmap(norm(nse))

                rect = patches.Rectangle(
                    (start_day - 0.5, y - bar_height / 2.0),
                    width,
                    bar_height,
                    facecolor=color,
                    edgecolor='black',
                    linewidth=0.6,
                    alpha=0.85
                )
                ax.add_patch(rect)

                if ANNOTATE_CELL_VALUE:
                    x_center = (start_day + end_day) / 2.0
                    ax.text(
                        x_center, y,
                        f'{nse:.2f}',
                        ha='center', va='center',
                        fontsize=text_fs
                    )

        # 坐标范围
        ax.set_xlim(0.5, 30.5)
        ax.set_ylim(-0.8, len(tscale_order) - 0.2)

        # 周边参考线
        for day in [7, 14, 21, 28]:
            ax.axvline(day + 0.5, color='gray', linestyle='--', linewidth=0.6, alpha=0.6)

        # y轴
        ax.set_yticks([y_map[ts] for ts in tscale_order])
        if j == 0:
            ax.set_yticklabels([display_labels[ts] for ts in tscale_order], fontsize=tick_fs)
            ax.set_ylabel('Timescale', fontsize=axis_fs)
        else:
            ax.set_yticklabels([])

        # x轴
        ax.set_xticks([1, 7, 14, 21, 28])
        if i == 2:
            ax.set_xlabel('Forecast day', fontsize=axis_fs)
        ax.tick_params(axis='x', labelsize=tick_fs)

        # panel title
        if spec['row_param'] == 'alpha':
            title_main = rf"{spec['level_label']} $\alpha$"
        elif spec['row_param'] == 'DecayRate':
            title_main = rf"{spec['level_label']} $D$"
        else:
            title_main = rf"{spec['level_label']} $G$"

        title_sub = (
            rf"$\alpha$={spec['alpha']:.3f}, "
            rf"$D$={spec['D']:.3f}, "
            rf"$G$={spec['G']:.3f}"
        )
        ax.set_title(f"{title_main}\n{title_sub}", fontsize=title_fs)

        # panel 标注
        panel_letter = chr(ord('a') + i * 3 + j)
        ax.text(
            0.02, 1.08, f'({panel_letter})',
            transform=ax.transAxes,
            ha='left', va='top',
            fontsize=title_fs, fontweight='bold'
        )



# 统一 colorbar
sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])

cax = fig.add_axes([0.15, 0.05, 0.7, 0.01])
cbar = fig.colorbar(sm, cax=cax, ax=axes.ravel().tolist(), orientation='horizontal', extend='both')
cbar.set_label('Predicted NSE', fontsize=14)
cbar.ax.tick_params(labelsize=14)

fig.subplots_adjust(left=0.08, right=0.92, bottom=0.11, top=0.93, wspace=0.05, hspace=0.28)

fig.savefig(save_path, dpi=600, bbox_inches='tight')
# plt.close(fig)

print('Figure saved to:')
print(save_path)
print('\nWeighted-standardization constants used in this script:')
print(f'mean_logH = {mean_logH:.6f}, std_logH = {std_logH:.6f}')
print(f'mean_logA = {mean_logA:.6f}, std_logA = {std_logA:.6f}')





# %%
