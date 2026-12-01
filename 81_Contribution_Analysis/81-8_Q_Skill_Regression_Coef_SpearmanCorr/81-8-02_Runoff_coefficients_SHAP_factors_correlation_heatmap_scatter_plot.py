#%%
# ============================================================
# Spearman correlation heatmap + selected scatter plots
# Runoff response-surface coefficients vs SHAP-selected factors
# ============================================================

import os
from functools import reduce

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import rankdata
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import Normalize


# ============================================================
# 0. 路径设置：请根据你的实际文件修改这里
# ============================================================

# 径流 NSE 二维响应曲面系数
runoff_coef_file = (
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "99_Results/81_Attribution_Analysis/81-2_Skill_Regression_Against_Horizon_Accumulation/"
    "81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv"
)

# 降水预报技能二维响应曲面系数
# 这里只需要 prcp，因为根据 SHAP 结果，进入主图的 meteo fcst 因子主要是降水系数
prcp_coef_file = (
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "99_Results/81_Attribution_Analysis/81-3_Skill_Regression_Coefficient_SHAP_Analysis/"
    "81-3-01_EMOSforcing_Prcp_CRPSS_response_surface_coefficients.csv"
)

# CAMELS 属性文件所在路径
camels_attr_dir = (
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "00_CAMELS_dataset_precessing/camels_attributes_v2.0/"
)

camels_files = {
    "clim": os.path.join(camels_attr_dir, "camels_clim.txt"),
    "topo": os.path.join(camels_attr_dir, "camels_topo.txt"),
    "vege": os.path.join(camels_attr_dir, "camels_vege.txt"),
    "hydro": os.path.join(camels_attr_dir, "camels_hydro.txt"),
    "soil": os.path.join(camels_attr_dir, "camels_soil.txt"),
}

out_fig = "81-8-02_Runoff_coefficients_SHAP_factors_correlation_heatmap_scatter.jpg"


# ============================================================
# 1. 数据读取与整理函数
# ============================================================

def standardize_basin_id(df, id_candidates=("basin_id", "gauge_id", "hru_id")):
    """
    统一 basin_id 为 8 位字符串。
    """
    df = df.copy()

    id_col = None
    for col in id_candidates:
        if col in df.columns:
            id_col = col
            break

    if id_col is None:
        raise ValueError(
            "Cannot find basin id column. Existing columns are:\n"
            f"{df.columns.tolist()}"
        )

    df["basin_id"] = (
        df[id_col]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(8)
    )

    return df


def read_table_auto(filepath):
    """
    自动读取 CAMELS txt/csv 文件。
    优先尝试分号分隔，其次空白分隔。
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(filepath)

    df = pd.read_csv(filepath, sep=";", dtype=str)

    if df.shape[1] <= 1:
        df = pd.read_csv(filepath, sep=r"\s+", dtype=str)

    return df


def read_response_surface_coef(filepath, prefix, use_flag=True):
    """
    读取二维响应曲面系数文件，并统一重命名。

    输出列：
    basin_id
    {prefix}_alpha
    {prefix}_decay
    {prefix}_aggregation
    """

    if not os.path.exists(filepath):
        raise FileNotFoundError(filepath)

    df_in = pd.read_csv(filepath)
    df_in = standardize_basin_id(df_in)

    if use_flag and "flag" in df_in.columns:
        flag_num = pd.to_numeric(df_in["flag"], errors="coerce")
        df_in = df_in[flag_num == 0].copy()

    coef_candidates = {
        "alpha": [
            "alpha", "Alpha", "intercept", "Intercept",
            f"{prefix}_alpha", f"{prefix}_Alpha"
        ],
        "decay": [
            "DecayRate", "decay", "decay_rate", "Decay",
            "beta_horizon",
            f"{prefix}_decay", f"{prefix}_DecayRate"
        ],
        "aggregation": [
            "AggregationEffect", "aggregation", "aggregation_effect",
            "Aggregation", "beta_accumulation",
            f"{prefix}_aggregation", f"{prefix}_AggregationEffect"
        ],
    }

    selected_cols = {"basin_id": "basin_id"}

    for std_name, candidates in coef_candidates.items():
        matched_col = None

        for col in candidates:
            if col in df_in.columns:
                matched_col = col
                break

        if matched_col is None:
            raise ValueError(
                f"Cannot find coefficient column for '{std_name}' in {filepath}.\n"
                f"Existing columns are:\n{df_in.columns.tolist()}"
            )

        selected_cols[matched_col] = f"{prefix}_{std_name}"

    df_out = df_in[list(selected_cols.keys())].rename(columns=selected_cols)

    for col in df_out.columns:
        if col != "basin_id":
            df_out[col] = pd.to_numeric(df_out[col], errors="coerce")

    return df_out


def read_camels_selected_attributes(camels_files):
    """
    读取本图需要的 CAMELS 属性变量。
    """

    wanted_cols = {
        "clim": [
            "frac_snow",
            "aridity",
            "p_mean",
            "p_seasonality",
        ],
        "topo": [
            "elev_mean",
        ],
        "vege": [
            "lai_max",
            "frac_forest",
        ],
        "hydro": [
            "slope_fdc",
            "runoff_ratio",
            "baseflow_index",
        ],
        "soil": [
            "soil_depth_pelletier",
        ],
    }

    attr_dfs = []

    for group, cols in wanted_cols.items():

        if group not in camels_files:
            raise ValueError(f"Missing CAMELS file path for group: {group}")

        filepath = camels_files[group]
        df_group = read_table_auto(filepath)
        df_group = standardize_basin_id(df_group)

        missing = [col for col in cols if col not in df_group.columns]
        if len(missing) > 0:
            raise ValueError(
                f"Missing columns in {filepath}:\n{missing}\n"
                f"Existing columns are:\n{df_group.columns.tolist()}"
            )

        tmp = df_group[["basin_id"] + cols].copy()

        for col in cols:
            tmp[col] = pd.to_numeric(tmp[col], errors="coerce")

        attr_dfs.append(tmp)

    attr_df = reduce(
        lambda left, right: pd.merge(left, right, on="basin_id", how="outer"),
        attr_dfs
    )

    return attr_df


# ============================================================
# 2. 读取并合并数据
# ============================================================

q_df = read_response_surface_coef(
    runoff_coef_file,
    prefix="q",
    use_flag=True
)

prcp_df = read_response_surface_coef(
    prcp_coef_file,
    prefix="prcp",
    use_flag=True
)

attr_df = read_camels_selected_attributes(camels_files)

df = q_df.merge(prcp_df, on="basin_id", how="inner")
df = df.merge(attr_df, on="basin_id", how="inner")

# 本图需要的全部变量
target_cols = {
    "Alpha": "q_alpha",
    "Decay rate": "q_decay",
    "Aggregation effect": "q_aggregation",
}

factor_cols = [
    "frac_snow",
    "aridity",
    "p_mean",
    "p_seasonality",

    "elev_mean",
    "lai_max",
    "frac_forest",
    "slope_fdc",
    "runoff_ratio",
    "baseflow_index",
    "soil_depth_pelletier",

    "prcp_alpha",
    "prcp_decay",
    "prcp_aggregation",
]

required_cols = list(target_cols.values()) + factor_cols + ["frac_snow"]

# 去除关键变量缺失的流域
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=required_cols).copy()

# frac_snow 一般为 0-1，这里做一个保护
df["frac_snow"] = df["frac_snow"].clip(0, 1)

print("Merged dataframe:")
print(df.head())
print(df.shape)

print("\nColumns used in this figure:")
for col in required_cols:
    print(col)


# ============================================================
# 3. 统计函数
# ============================================================

def spearman_perm_test(x, y, n_perm=5000, random_state=42):
    """
    Spearman rank correlation with two-sided permutation test.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    n = len(x)

    if n < 3:
        return np.nan, np.nan, n

    if np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan, np.nan, n

    xr = rankdata(x)
    yr = rankdata(y)

    xr = xr - xr.mean()
    yr = yr - yr.mean()

    denom = np.sqrt(np.sum(xr ** 2) * np.sum(yr ** 2))

    if denom == 0:
        return np.nan, np.nan, n

    rho_obs = np.sum(xr * yr) / denom

    rng = np.random.default_rng(random_state)
    perm_rhos = np.empty(n_perm)

    for i in range(n_perm):
        yr_perm = rng.permutation(yr)
        perm_rhos[i] = np.sum(xr * yr_perm) / denom

    p_perm = (np.sum(np.abs(perm_rhos) >= np.abs(rho_obs)) + 1) / (n_perm + 1)

    return rho_obs, p_perm, n


def fdr_bh(p_values):
    """
    Benjamini-Hochberg FDR correction.
    """

    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan, dtype=float)

    valid = np.isfinite(p)
    p_valid = p[valid]

    if len(p_valid) == 0:
        return q

    order = np.argsort(p_valid)
    ranked_p = p_valid[order]

    m = len(ranked_p)
    ranked_q = ranked_p * m / np.arange(1, m + 1)
    ranked_q = np.minimum.accumulate(ranked_q[::-1])[::-1]
    ranked_q = np.clip(ranked_q, 0, 1)

    q_valid = np.empty_like(ranked_q)
    q_valid[order] = ranked_q

    q[valid] = q_valid

    return q


def sig_to_stars(p_or_q):
    """
    Convert p-value or q-value to significance stars.
    """
    if not np.isfinite(p_or_q):
        return ""
    elif p_or_q < 0.001:
        return "***"
    elif p_or_q < 0.01:
        return "**"
    elif p_or_q < 0.05:
        return "*"
    else:
        return ""


def robust_standardize(series, clip_value=None):
    """
    Robust standardization using median and IQR.
    """

    s = pd.to_numeric(series, errors="coerce")
    med = s.median()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1

    if pd.isna(iqr) or iqr == 0:
        std = s.std()
        if pd.isna(std) or std == 0:
            out = s * np.nan
        else:
            out = (s - s.mean()) / std
    else:
        out = (s - med) / iqr

    if clip_value is not None:
        out = out.clip(-clip_value, clip_value)

    return out


# ============================================================
# 4. 图形变量配置
# ============================================================

factor_labels = {
    "frac_snow": "frac_snow",
    "aridity": "aridity",
    "p_mean": "p_mean",
    "p_seasonality": "p_seasonality",

    "elev_mean": "elev_mean",
    "lai_max": "lai_max",
    "frac_forest": "frac_forest",
    "slope_fdc": "slope_fdc",
    "runoff_ratio": "runoff_ratio",
    "baseflow_index": "baseflow_index",
    "soil_depth_pelletier": "soil_depth",

    "prcp_alpha": "prcp_alpha",
    "prcp_decay": "prcp_decay",
    "prcp_aggregation": "prcp_aggregation",
}

scatter_pairs = [
    ("q_alpha", "frac_snow", "Alpha", "frac_snow"),
    ("q_alpha", "prcp_aggregation", "Alpha", "prcp_aggregation"),

    ("q_decay", "lai_max", "Decay rate", "lai_max"),
    ("q_decay", "prcp_decay", "Decay rate", "prcp_decay"),

    ("q_aggregation", "frac_snow", "Aggregation effect", "frac_snow"),
    ("q_aggregation", "prcp_aggregation", "Aggregation effect", "prcp_aggregation"),
]


# ============================================================
# 5. 计算 heatmap 相关性和显著性
# ============================================================

n_perm = 5000
random_state = 42

target_names = list(target_cols.keys())
target_values = list(target_cols.values())

rho_mat = np.full((len(target_values), len(factor_cols)), np.nan)
p_mat = np.full((len(target_values), len(factor_cols)), np.nan)
n_mat = np.full((len(target_values), len(factor_cols)), np.nan)

for i, y_col in enumerate(target_values):
    for j, x_col in enumerate(factor_cols):

        rho, p, n = spearman_perm_test(
            df[x_col].values,
            df[y_col].values,
            n_perm=n_perm,
            random_state=random_state + i * 100 + j
        )

        rho_mat[i, j] = rho
        p_mat[i, j] = p
        n_mat[i, j] = n

# 对 heatmap 中全部检验做 FDR correction
q_mat = fdr_bh(p_mat)


# ============================================================
# 6. 为散点图准备标准化坐标
# ============================================================

std_cols = set()

for y_col, x_col, _, _ in scatter_pairs:
    std_cols.add(y_col)
    std_cols.add(x_col)

for col in std_cols:
    df[col + "_std"] = robust_standardize(df[col], clip_value=5)


# ============================================================
# 7. 绘图
# ============================================================

fig = plt.figure(figsize=(16, 14))

gs = fig.add_gridspec(
    nrows=4,
    ncols=6,
    height_ratios=[1.15, 0.15, 1.5, 1.5],
    hspace=0.3,
    wspace=0.42,
    left=0.07,
    right=0.90,
    bottom=0.08,
    top=0.91
)


# ------------------------------------------------------------
# 7.1 上方 heatmap
# ------------------------------------------------------------

ax_hm = fig.add_subplot(gs[0, :])

norm = TwoSlopeNorm(vmin=-0.6, vcenter=0.0, vmax=0.6)

im = ax_hm.imshow(
    rho_mat,
    cmap="RdBu_r",
    norm=norm,
    aspect="auto",
    alpha=0.8,
)

ax_hm.set_yticks(np.arange(len(target_names)))
ax_hm.set_yticklabels(target_names, fontsize=11)

ax_hm.set_xticks(np.arange(len(factor_cols)))
ax_hm.set_xticklabels(
    [factor_labels.get(col, col) for col in factor_cols],
    rotation=45,
    ha="right",
    fontsize=10
)

# 标注 rho + FDR 显著性
for i in range(len(target_values)):
    for j in range(len(factor_cols)):

        rho = rho_mat[i, j]
        q = q_mat[i, j]

        if np.isfinite(rho):
            stars = sig_to_stars(q)
            label = f"{rho:.2f}{stars}"
        else:
            label = "NA"

        text_color = "white" if np.isfinite(rho) and abs(rho) >= 0.35 else "black"

        ax_hm.text(
            j,
            i,
            label,
            ha="center",
            va="center",
            fontsize=13,
            color=text_color
        )

# 分组竖线
for xb in [3.5, 10.5]:
    ax_hm.axvline(xb, color="black", linewidth=1.0)

# 分组标签
ax_hm.text(
    1.5, 1.1, "Climate",
    ha="center", va="center",
    fontsize=13, fontweight="bold",
    transform=ax_hm.get_xaxis_transform(),
    clip_on=False
)

ax_hm.text(
    7.0, 1.1, "Basin attributes",
    ha="center", va="center",
    fontsize=13, fontweight="bold",
    transform=ax_hm.get_xaxis_transform(),
    clip_on=False
)

ax_hm.text(
    12.0, 1.1, "Meteorological skill",
    ha="center", va="center",
    fontsize=13, fontweight="bold",
    transform=ax_hm.get_xaxis_transform(),
    clip_on=False
)

# heatmap colorbar
cbar_ax_hm = fig.add_axes([0.915, 0.705, 0.014, 0.20])
cbar_hm = fig.colorbar(im, cax=cbar_ax_hm, extend='both')
cbar_hm.set_label("Spearman $\\rho$", fontsize=10)
cbar_hm.ax.tick_params(labelsize=9)


# ------------------------------------------------------------
# 7.2 下方 2 × 3 selected scatter plots
#     color is associated with each independent variable
# ------------------------------------------------------------

cmap_scatter = "viridis"

for k, (y_col, x_col, y_label, x_label) in enumerate(scatter_pairs):

    row = 2 + k // 3
    col_start = (k % 3) * 2

    ax = fig.add_subplot(gs[row, col_start:col_start + 2])

    # 标准化后的坐标用于绘图
    x_plot = df[x_col + "_std"].values
    y_plot = df[y_col + "_std"].values

    # 散点颜色与自变量关联（使用标准化后自变量值）
    c_std = df[x_col + "_std"].values

    valid = (
        np.isfinite(x_plot)
        & np.isfinite(y_plot)
        & np.isfinite(c_std)
    )

    x_valid = x_plot[valid]
    y_valid = y_plot[valid]
    c_valid = c_std[valid]

    # 使用标准化后自变量的实际分布范围（2%~98%分位数）
    cmin = np.nanpercentile(c_valid, 2)
    cmax = np.nanpercentile(c_valid, 98)

    if (not np.isfinite(cmin)) or (not np.isfinite(cmax)) or (cmin == cmax):
        cmin = np.nanmin(c_valid)
        cmax = np.nanmax(c_valid)

    if (not np.isfinite(cmin)) or (not np.isfinite(cmax)) or (cmin == cmax):
        cmin, cmax = -1.0, 1.0

    norm_scatter = Normalize(vmin=cmin, vmax=cmax)

    sc = ax.scatter(
        x_valid,
        y_valid,
        c=c_valid,
        cmap=cmap_scatter,
        norm=norm_scatter,
        s=24,
        alpha=0.85,
        edgecolors="none"
    )

    ax.axhline(0, color="0.75", linestyle="--", linewidth=0.8, zorder=0)
    ax.axvline(0, color="0.75", linestyle="--", linewidth=0.8, zorder=0)

    # 散点图的 rho 和星号与 heatmap 保持一致：使用 FDR q-value
    target_idx = target_values.index(y_col)
    factor_idx = factor_cols.index(x_col)

    rho = rho_mat[target_idx, factor_idx]
    q = q_mat[target_idx, factor_idx]
    stars = sig_to_stars(q)

    ax.text(
        0.65,
        0.2,
        rf"$\rho$ = {rho:.2f}{stars}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=14,
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            alpha=0.75,
            boxstyle="round,pad=0.25"
        )
    )

    ax.set_xlabel(f"{x_label} (standardized)", fontsize=10)
    ax.set_ylabel(f"Runoff {y_label}\n(standardized)", fontsize=10)

    ax.tick_params(axis="both", labelsize=9)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 每个 scatter 下方放独立的 horizontal colorbar
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("bottom", size="5%", pad=0.45)

    cbar = fig.colorbar(
        sc,
        cax=cax,
        orientation="horizontal",
        extend='both'
    )

    cbar.ax.tick_params(labelsize=8, pad=1)
    cbar.set_label(
        f"{x_label} (standardized)",
        fontsize=8,
        labelpad=2
    )


# ============================================================
# 8. 保存
# ============================================================






# %%
