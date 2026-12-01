#%%
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


tscale = ['daily', '3days', '5days', 'weekly', 'biweekly', '3weeks', '4weeks']
lead_name = ['30lead', '10lead', '6lead', '4lead', '2lead', '1lead', '1lead']

# 每个时间尺度对应的累积窗口长度
acc_window = {
    'daily': 1,
    '3days': 3,
    '5days': 5,
    'weekly': 7,
    'biweekly': 14,
    '3weeks': 21,
    '4weeks': 28,
}

# 颜色和 marker 可以按自己的论文配色继续调整
style_dict = {
    'daily': {
        'color': '#1B4F72',   # deep blue
        'marker': 'o'
    },
    '3days': {
        'color': '#2E86AB',   # muted cyan-blue
        'marker': 's'
    },
    '5days': {
        'color': '#5A8F29',   # olive green
        'marker': '^'
    },
    'weekly': {
        'color': '#C49A00',   # muted golden
        'marker': 'D'
    },
    'biweekly': {
        'color': '#B56576',   # muted rose
        'marker': 'v'
    },
    '3weeks': {
        'color': '#7B2CBF',   # muted purple
        'marker': 'P'
    },
    '4weeks': {
        'color': '#8C564B',   # brown
        'marker': 'X'
    },
}

label_dict = {
    'daily': 'Daily',
    '3days': '3-day',
    '5days': '5-day',
    'weekly': 'Weekly',
    'biweekly': 'Biweekly',
    '3weeks': '3-week',
    '4weeks': '4-week',
}

def expand_lead_to_daily_axis(y_lead, window, max_day=30):
    """
    将不同时间尺度下的 lead-wise 值展开到 daily forecast-day 轴上。

    Parameters
    ----------
    y_lead : array-like
        每个 lead 对应的值，例如 frac 的 basin-median。
    window : int
        当前时间尺度的累积窗口长度，例如 daily=1, 3days=3, weekly=7。
    max_day : int
        daily forecast-day 轴长度，默认为 30。

    Returns
    -------
    x_daily : np.ndarray
        1 到 max_day 的横轴。
    y_daily : np.ndarray
        展开后的 y 值，不适用的位置为 NaN。
    marker_idx : list
        每个 lead 对应区间中心位置的 index，用于控制 marker 位置。
    """
    x_daily = np.arange(1, max_day + 1)
    y_daily = np.full(max_day, np.nan, dtype=float)
    marker_idx = []

    for i, val in enumerate(y_lead):
        start = i * window
        end = min((i + 1) * window, max_day)

        if start >= max_day:
            break

        y_daily[start:end] = val

        # marker 放在每个 lead 覆盖区间的中间位置
        marker_idx.append(start + (end - start - 1) // 2)

    return x_daily, y_daily, marker_idx




datadir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/'


# 生成图纸
fig, ax = plt.subplots(figsize=(12, 8))




for t in range(len(tscale)):
    _t = tscale[t]
    _l = lead_name[t]
    _w = acc_window[_t]

    # 读取EMOSfcst NSE
    emosfcst_nse_da = xr.open_dataarray(datadir + f'ECMWF_S2S_emosfcst_CAMELS/ECMWFemosfcst_CAMELS_nse_{_t}_{_l}_totalQ(mm)_2010-2013.nc').\
                        sel(year='AllYears')  # dims: (lead, basin_id)
    
    # 读取Perfectfcst NSE
    perfectfcst_nse_da = xr.open_dataarray(datadir + f'CAMELS_OBS_perfectfcst_CAMELS/CAMELSperfectfcst_CAMELS_nse_{_t}_{_l}_totalQ(mm)_2010-2013.nc').\
                        sel(year='AllYears')  
    
    # 只保留 Perfectfcst NSE > 0.05 的样本
    valid_mask = perfectfcst_nse_da > 0.05
    
    # 计算 Frac = EMOSfcst NSE / Perfectfcst NSE
    # 不满足条件的位置会变成 NaN
    frac_da = (emosfcst_nse_da / perfectfcst_nse_da).where(valid_mask)
    frac_da = frac_da.clip(max=1.0)

    # 对 512 个流域取中位数，得到每个 lead 的 median frac
    frac_median_lead = frac_da.median(dim='basin_id', skipna=True).values

    # 将 lead-wise median frac 展开到 daily forecast-day 轴
    x_daily, y_daily, marker_idx = expand_lead_to_daily_axis(
        frac_median_lead,
        window=_w,
        max_day=30
    )

    # 绘图
    ax.plot(
        x_daily,
        y_daily,
        label=label_dict[_t],
        color=style_dict[_t]['color'],
        marker=style_dict[_t]['marker'],
        markevery=marker_idx,
        linewidth=2.4,
        markersize=9,
        markerfacecolor='white',      # 中间镂空/白色填充
        markeredgecolor=style_dict[_t]['color'],
        markeredgewidth=1.8,
        alpha=0.95
    )


# 参考线
ax.axvline(x=7, linestyle='--', color='gray', linewidth=1.0, alpha=0.7)
ax.axvline(x=14, linestyle='--', color='gray', linewidth=1.0, alpha=0.7)
ax.axvline(x=21, linestyle='--', color='gray', linewidth=1.0, alpha=0.7)
ax.axvline(x=28, linestyle='--', color='gray', linewidth=1.0, alpha=0.7)


# 坐标轴设置
ax.set_xlim(0.5, 30.5)
ax.set_xticks(np.arange(1, 31, 2))
ax.set_xlabel('Forecast day', fontsize=14)
ax.set_ylabel('Fraction of attainable runoff forecast skill', fontsize=14)
ax.tick_params(axis='both', labelsize=12)


# 图例
leg = ax.legend(
    frameon=True,
    fontsize=15,
    loc='best',
    handlelength=2.4,
    columnspacing=1.2,
    handletextpad=0.5
)

for h in leg.legend_handles:
    h.set_markerfacecolor('white')
    h.set_markersize(8.5)
    h.set_markeredgewidth(1.8)



# %%
