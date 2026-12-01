# -*- coding: utf-8 -*-
# ============================================================
# Fig. S2  参数作用剖面图
# 1行 × 3列：
#   (a) alpha 剖面：固定 daily 尺度，展示整体平移
#   (b) D 剖面：固定 daily 尺度，展示 lead-time decay
#   (c) G 剖面：固定目标 horizon（默认14.5天附近），展示 aggregation effect
# ============================================================

#%%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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

save_path = os.path.join(savedir, '81-2-06-02_Regression_Coefficients_Example_Line_plot.jpg')

# Quantile levels for low / median / high
q_low, q_mid, q_high = 0.10, 0.50, 0.90
q_levels = [q_low, q_mid, q_high]
q_labels = ['Low', 'Median', 'High']

# Profile settings
PROFILE_TSCALE_FOR_ALPHA = 'daily'
PROFILE_TSCALE_FOR_D = 'daily'

# Strictly fixed forecast-window midpoint for panel (c)
FIXED_MIDPOINT_FOR_G = 14

# Display order of aggregation scales
tscale_order = ['daily', '3days', '5days', 'weekly', 'biweekly', '3weeks', '4weeks']

display_labels = {
    'daily': 'daily',
    '3days': '3-day',
    '5days': '5-day',
    'weekly': 'weekly',
    'biweekly': 'biweekly',
    '3weeks': '3-week',
    '4weeks': '4-week',
}

# Accumulation days corresponding to each timescale
accumulation_map = {
    'daily': 1,
    '3days': 3,
    '5days': 5,
    'weekly': 7,
    'biweekly': 14,
    '3weeks': 21,
    '4weeks': 28,
}

# Colors
line_colors = {
    'Low': '#1f77b4',
    'Median': '#4d4d4d',
    'High': '#d62728'
}

# Hollow marker styles
marker_styles = {
    'Low': 'o',
    'Median': 's',
    'High': '^'
}

marker_size = 8
marker_edge_width = 1.5
line_width = 1.8

# Font sizes
title_fs = 16
subtitle_fs = 13
axis_fs = 13
tick_fs = 11
legend_fs = 12
panel_label_fs = 18

# ============================================================
# 2. Construct full skill-point metadata for weighted standardization
# ============================================================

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
    """Weighted mean and weighted std."""
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    w = w / np.sum(w)
    mean = np.sum(w * x)
    var = np.sum(w * (x - mean) ** 2)
    std = np.sqrt(var)
    return mean, std


def build_skill_point_metadata():
    """
    Build skill-point metadata from the original verification structure.
    This is used only to obtain weighted standardization constants.
    """
    records = []

    for ts in tscale_order:
        ranges = lead_ranges[ts]
        acc = accumulation_map[ts]
        n_targets = len(ranges)
        weight = 1.0 / n_targets

        for i, (start_day, end_day) in enumerate(ranges, start=1):
            midpoint = (start_day + end_day) / 2.0
            records.append({
                'tscale': ts,
                'lead_index': i,
                'start_day': start_day,
                'end_day': end_day,
                'Accumulation': acc,
                'Midpoint': midpoint,
                'weight': weight
            })

    meta = pd.DataFrame(records)

    meta['logH'] = np.log(meta['Midpoint'])
    meta['logA'] = np.log(meta['Accumulation'])

    mean_logH, std_logH = weighted_mean_std(meta['logH'], meta['weight'])
    mean_logA, std_logA = weighted_mean_std(meta['logA'], meta['weight'])

    meta['xH'] = (meta['logH'] - mean_logH) / std_logH
    meta['xA'] = (meta['logA'] - mean_logA) / std_logA

    return meta, mean_logH, std_logH, mean_logA, std_logA


def predict_nse_from_x(alpha, D, G, xH, xA):
    """
    Fitted model:
        NSE_hat = alpha - D * xH + G * xA
    where:
        D = DecayRate
        G = AggregationEffect
    """
    return alpha - D * xH + G * xA


# ============================================================
# 3. Read parameter file
# ============================================================

coef_df = pd.read_csv(coef_csv)

# Keep only normal basins
if 'flag' in coef_df.columns:
    coef_df = coef_df[coef_df['flag'] == 0].copy()

# Ensure DecayRate and AggregationEffect exist
if 'DecayRate' not in coef_df.columns:
    coef_df['DecayRate'] = -coef_df['beta_H']
if 'AggregationEffect' not in coef_df.columns:
    coef_df['AggregationEffect'] = coef_df['beta_A']

param_df = coef_df[['alpha', 'DecayRate', 'AggregationEffect']].copy()

# Quantile values
alpha_vals = param_df['alpha'].quantile(q_levels).values
D_vals = param_df['DecayRate'].quantile(q_levels).values
G_vals = param_df['AggregationEffect'].quantile(q_levels).values

# Median values
alpha_med = param_df['alpha'].quantile(q_mid)
D_med = param_df['DecayRate'].quantile(q_mid)
G_med = param_df['AggregationEffect'].quantile(q_mid)

# ============================================================
# 4. Build standardization constants
# ============================================================

meta_df, mean_logH, std_logH, mean_logA, std_logA = build_skill_point_metadata()

# ============================================================
# 5. Prepare panel (a): effect of α
#     Daily profile across forecast-window midpoints = 1 ... 30
# ============================================================

midpoints_daily = np.arange(1, 31, dtype=float)
acc_daily = 1.0

xH_daily = (np.log(midpoints_daily) - mean_logH) / std_logH
xA_daily = (np.log(acc_daily) - mean_logA) / std_logA

alpha_profiles = {}
for label, alpha_use in zip(q_labels, alpha_vals):
    pred = predict_nse_from_x(alpha_use, D_med, G_med, xH_daily, xA_daily)
    alpha_profiles[label] = pd.DataFrame({
        'Midpoint': midpoints_daily,
        'pred_nse': pred
    })

# ============================================================
# 6. Prepare panel (b): effect of D
#     Daily profile across forecast-window midpoints = 1 ... 30
# ============================================================

D_profiles = {}
for label, D_use in zip(q_labels, D_vals):
    pred = predict_nse_from_x(alpha_med, D_use, G_med, xH_daily, xA_daily)
    D_profiles[label] = pd.DataFrame({
        'Midpoint': midpoints_daily,
        'pred_nse': pred
    })

# ============================================================
# 7. Prepare panel (c): effect of G
#     STRICTLY fix forecast-window midpoint = 14.5 day
#     Vary only aggregation scale
# ============================================================

acc_values = np.array([accumulation_map[ts] for ts in tscale_order], dtype=float)
xA_g = (np.log(acc_values) - mean_logA) / std_logA

xH_fixed = (np.log(FIXED_MIDPOINT_FOR_G) - mean_logH) / std_logH
xH_fixed_array = np.full_like(xA_g, xH_fixed, dtype=float)

G_profiles = {}
for label, G_use in zip(q_labels, G_vals):
    pred = predict_nse_from_x(alpha_med, D_med, G_use, xH_fixed_array, xA_g)
    G_profiles[label] = pd.DataFrame({
        'tscale': tscale_order,
        'Accumulation': acc_values,
        'pred_nse': pred
    })

# ============================================================
# 8. Plot
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(20, 5.8))

# -----------------------------
# Panel (a): Effect of α
# -----------------------------
ax = axes[0]

for label in q_labels:
    dfp = alpha_profiles[label]
    ax.plot(
        dfp['Midpoint'],
        dfp['pred_nse'],
        color=line_colors[label],
        linewidth=line_width,
        marker=marker_styles[label],
        markersize=marker_size,
        markerfacecolor='none',
        markeredgecolor=line_colors[label],
        markeredgewidth=marker_edge_width,
        label=rf'{label} $\alpha$'
    )

ax.axhline(0, color='gray', linestyle='--', linewidth=0.9, alpha=0.8)
for day in [7, 14, 21, 28]:
    ax.axvline(day, color='lightgray', linestyle='--', linewidth=0.8, alpha=0.8)

ax.set_title(
    r'Effect of $\alpha$' '\n'
    r'[$D$ and $G$ fixed at medians; daily profile]',
    fontsize=title_fs
)
ax.set_xlabel('Forecast day', fontsize=axis_fs)
ax.set_ylabel('Predicted NSE', fontsize=axis_fs)
ax.tick_params(axis='both', labelsize=tick_fs)
ax.legend(frameon=False, fontsize=legend_fs, loc='upper right')

ax.text(
    -0.10, 1.09, '(a)',
    transform=ax.transAxes,
    fontsize=panel_label_fs,
    fontweight='bold'
)

# -----------------------------
# Panel (b): Effect of D
# -----------------------------
ax = axes[1]

for label in q_labels:
    dfp = D_profiles[label]
    ax.plot(
        dfp['Midpoint'],
        dfp['pred_nse'],
        color=line_colors[label],
        linewidth=line_width,
        marker=marker_styles[label],
        markersize=marker_size,
        markerfacecolor='none',
        markeredgecolor=line_colors[label],
        markeredgewidth=marker_edge_width,
        label=rf'{label} $D$'
    )

ax.axhline(0, color='gray', linestyle='--', linewidth=0.9, alpha=0.8)
for day in [7, 14, 21, 28]:
    ax.axvline(day, color='lightgray', linestyle='--', linewidth=0.8, alpha=0.8)

ax.set_title(
    r'Effect of $D$' '\n'
    r'[$\alpha$ and $G$ fixed at medians; daily profile]',
    fontsize=title_fs
)
ax.set_xlabel('Forecast day', fontsize=axis_fs)
ax.set_ylabel('Predicted NSE', fontsize=axis_fs)
ax.tick_params(axis='both', labelsize=tick_fs)
ax.legend(frameon=False, fontsize=legend_fs, loc='upper right')

ax.text(
    -0.10, 1.09, '(b)',
    transform=ax.transAxes,
    fontsize=panel_label_fs,
    fontweight='bold'
)

# -----------------------------
# Panel (c): Effect of G
# -----------------------------
ax = axes[2]

for label in q_labels:
    dfp = G_profiles[label]
    ax.plot(
        np.arange(len(dfp)),
        dfp['pred_nse'],
        color=line_colors[label],
        linewidth=line_width,
        marker=marker_styles[label],
        markersize=marker_size,
        markerfacecolor='none',
        markeredgecolor=line_colors[label],
        markeredgewidth=marker_edge_width,
        label=rf'{label} $G$'
    )

ax.axhline(0, color='gray', linestyle='--', linewidth=0.9, alpha=0.8)

ax.set_xticks(np.arange(len(tscale_order)))
ax.set_xticklabels([display_labels[ts] for ts in tscale_order])

ax.set_title(
    r'Effect of $G$' '\n'
    r'[$\alpha$ and $D$ fixed at medians; window midpoint = day 14]',
    fontsize=title_fs
)
ax.set_xlabel('Aggregation scale', fontsize=axis_fs)
ax.set_ylabel('Predicted NSE', fontsize=axis_fs)
ax.tick_params(axis='both', labelsize=tick_fs)
ax.legend(frameon=False, fontsize=legend_fs, loc='upper left')

ax.text(
    -0.10, 1.09, '(c)',
    transform=ax.transAxes,
    fontsize=panel_label_fs,
    fontweight='bold'
)

# ============================================================
# 9. Final layout and save
# ============================================================

fig.tight_layout()
fig.savefig(save_path, dpi=600, bbox_inches='tight')
# plt.close(fig)

print('Figure saved to:')
print(save_path)

print('\nWeighted standardization constants used:')
print(f'mean_logH = {mean_logH:.6f}, std_logH = {std_logH:.6f}')
print(f'mean_logA = {mean_logA:.6f}, std_logA = {std_logA:.6f}')

# %%
