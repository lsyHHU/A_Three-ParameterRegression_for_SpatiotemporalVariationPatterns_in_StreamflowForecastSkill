#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata


# ============================================================
# 1. 显著性检验函数：Spearman + permutation test
# ============================================================

def spearman_perm_test(x, y, n_perm=5000, random_state=42):
    """
    Spearman rank correlation with two-sided permutation test.

    Parameters
    ----------
    x, y : array-like
        Basin-level paired samples.
    n_perm : int
        Number of permutations.
    random_state : int
        Random seed.

    Returns
    -------
    rho : float
        Spearman correlation coefficient.
    p_perm : float
        Two-sided permutation p-value.
    n : int
        Number of valid samples.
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

    # Spearman = Pearson correlation of ranks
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

    # two-sided permutation p-value
    p_perm = (np.sum(np.abs(perm_rhos) >= np.abs(rho_obs)) + 1) / (n_perm + 1)

    return rho_obs, p_perm, n


def p_to_stars(p):
    """Convert p-value to significance stars."""
    if not np.isfinite(p):
        return ""
    elif p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return ""


# ============================================================
# 2. 读取并整理数据
# ============================================================

# ------------------------------------------------------------
# 2.1 文件路径设置
# ------------------------------------------------------------

# 径流 NSE 二维曲面系数
runoff_coef_file = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/'
    '81-2_Skill_Regression_Against_Horizon_Accumulation/'
    '81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv'
)

# 四个气象变量预报技能二维曲面系数
meteo_coef_files = {
    "prcp": (
        "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
        "99_Results/81_Attribution_Analysis/81-3_Skill_Regression_Coefficient_SHAP_Analysis/"
        "81-3-01_EMOSforcing_Prcp_CRPSS_response_surface_coefficients.csv"
    ),
    "tmin": (
        "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
        "99_Results/81_Attribution_Analysis/81-3_Skill_Regression_Coefficient_SHAP_Analysis/"
        "81-3-02_EMOSforcing_Tmin_CRPSS_response_surface_coefficients.csv"
    ),
    "tmax": (
        "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
        "99_Results/81_Attribution_Analysis/81-3_Skill_Regression_Coefficient_SHAP_Analysis/"
        "81-3-03_EMOSforcing_Tmax_CRPSS_response_surface_coefficients.csv"
    ),
    "srad": (
        "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
        "99_Results/81_Attribution_Analysis/81-3_Skill_Regression_Coefficient_SHAP_Analysis/"
        "81-3-04_EMOSforcing_Srad_CRPSS_response_surface_coefficients.csv"
    ),
}

# CAMELS 气候属性文件，用于读取 frac_snow
camels_clim_file = (
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "00_CAMELS_dataset_precessing/camels_attributes_v2.0/camels_clim.txt"
)

# ------------------------------------------------------------
# 2.2 通用工具函数
# ------------------------------------------------------------

def standardize_basin_id(df, id_candidates=("basin_id", "gauge_id", "hru_id")):
    """
    统一 basin_id 格式为 8 位字符串。
    """
    df = df.copy()

    id_col = None
    for col in id_candidates:
        if col in df.columns:
            id_col = col
            break

    if id_col is None:
        raise ValueError(
            f"Cannot find basin id column. Existing columns are:\n{df.columns.tolist()}"
        )

    df["basin_id"] = df[id_col].astype(str).str.zfill(8)

    return df


def read_response_surface_coef(filepath, prefix, use_flag=True):
    """
    读取一个二维响应曲面系数文件，并重命名为统一格式。

    Parameters
    ----------
    filepath : str
        系数 csv 文件路径。
    prefix : str
        变量前缀，例如 'q', 'prcp', 'tmin', 'tmax', 'srad'。
    use_flag : bool
        是否只保留 flag == 0 的流域。

    Returns
    -------
    df_out : pandas.DataFrame
        包含 basin_id 和重命名后的三个系数。
    """

    if not os.path.exists(filepath):
        raise FileNotFoundError(filepath)

    df_in = pd.read_csv(filepath)
    df_in = standardize_basin_id(df_in)

    if use_flag and "flag" in df_in.columns:
        df_in = df_in[df_in["flag"] == 0].copy()

    coef_candidates = {
        "alpha": ["alpha", "Alpha", "intercept", "Intercept"],
        "decay": ["DecayRate", "decay", "decay_rate", "Decay", "beta_horizon"],
        "aggregation": [
            "AggregationEffect",
            "aggregation",
            "aggregation_effect",
            "Aggregation",
            "beta_accumulation",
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

    return df_out


def read_camels_frac_snow(filepath):
    """
    读取 CAMELS clim 文件中的 frac_snow。
    兼容常见的 ; 分隔和空白分隔格式。
    """

    if not os.path.exists(filepath):
        raise FileNotFoundError(filepath)

    try:
        clim_df = pd.read_csv(filepath, sep=";", dtype=str)
        if clim_df.shape[1] <= 1:
            clim_df = pd.read_csv(filepath, sep=r"\s+", dtype=str)
    except Exception:
        clim_df = pd.read_csv(filepath, sep=r"\s+", dtype=str)

    clim_df = standardize_basin_id(clim_df)

    if "frac_snow" not in clim_df.columns:
        raise ValueError(
            f"Cannot find 'frac_snow' in CAMELS clim file.\n"
            f"Existing columns are:\n{clim_df.columns.tolist()}"
        )

    clim_df["frac_snow"] = pd.to_numeric(clim_df["frac_snow"], errors="coerce")

    clim_df = clim_df[["basin_id", "frac_snow"]].copy()

    return clim_df


# ------------------------------------------------------------
# 2.3 读取径流系数
# ------------------------------------------------------------

q_df = read_response_surface_coef(
    runoff_coef_file,
    prefix="q",
    use_flag=True
)

print("Runoff coefficient data:")
print(q_df.head())
print(q_df.shape)


# ------------------------------------------------------------
# 2.4 读取四个气象变量系数
# ------------------------------------------------------------

meteo_df_list = []

for met_name, met_file in meteo_coef_files.items():
    tmp_df = read_response_surface_coef(
        met_file,
        prefix=met_name,
        use_flag=True
    )

    meteo_df_list.append(tmp_df)

    print(f"{met_name} coefficient data:")
    print(tmp_df.head())
    print(tmp_df.shape)


# ------------------------------------------------------------
# 2.5 读取 frac_snow
# ------------------------------------------------------------

frac_snow_df = read_camels_frac_snow(camels_clim_file)

print("frac_snow data:")
print(frac_snow_df.head())
print(frac_snow_df.shape)


# ------------------------------------------------------------
# 2.6 合并为最终绘图 dataframe
# ------------------------------------------------------------

df = q_df.copy()

for tmp_df in meteo_df_list:
    df = df.merge(tmp_df, on="basin_id", how="inner")

df = df.merge(frac_snow_df, on="basin_id", how="inner")

# 去除 frac_snow 缺失的流域
df = df[np.isfinite(df["frac_snow"])].copy()

# 可选：把 frac_snow 限制到 0-1
df["frac_snow"] = df["frac_snow"].clip(0, 1)

print("Final merged dataframe:")
print(df.head())
print(df.shape)

print("Columns:")
print(df.columns.tolist())


# ============================================================
# 2.7. 数据标准化
# ============================================================

def robust_standardize(series):
    """
    Robust standardization using median and IQR.
    Returns a pandas Series.
    """
    s = pd.to_numeric(series, errors="coerce")
    med = s.median()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1

    if pd.isna(iqr) or iqr == 0:
        # fallback: standard z-score
        std = s.std()
        if pd.isna(std) or std == 0:
            return s * np.nan
        return (s - s.mean()) / std

    return (s - med) / iqr


# 需要标准化的所有列
coef_cols_to_standardize = [
    "q_alpha", "q_decay", "q_aggregation",
    "prcp_alpha", "prcp_decay", "prcp_aggregation",
    "tmin_alpha", "tmin_decay", "tmin_aggregation",
    "tmax_alpha", "tmax_decay", "tmax_aggregation",
    "srad_alpha", "srad_decay", "srad_aggregation",
]

for col in coef_cols_to_standardize:
    df[col + "_std"] = robust_standardize(df[col])


# ============================================================
# 3. 绘图列名配置
# ============================================================

# 径流预报技能二维曲面的三个系数列名
q_cols = {
    "alpha": "q_alpha_std",
    "decay": "q_decay_std",
    "aggregation": "q_aggregation_std",
}

# 四个气象变量预报技能二维曲面的三个系数列名
meteo_cols = {
    "prcp": {
        "alpha": "prcp_alpha_std",
        "decay": "prcp_decay_std",
        "aggregation": "prcp_aggregation_std",
    },
    "tmin": {
        "alpha": "tmin_alpha_std",
        "decay": "tmin_decay_std",
        "aggregation": "tmin_aggregation_std",
    },
    "tmax": {
        "alpha": "tmax_alpha_std",
        "decay": "tmax_decay_std",
        "aggregation": "tmax_aggregation_std",
    },
    "srad": {
        "alpha": "srad_alpha_std",
        "decay": "srad_decay_std",
        "aggregation": "srad_aggregation_std",
    },
}

row_info = [
    ("alpha", "Alpha"),
    ("decay", "Decay rate"),
    ("aggregation", "Aggregation effect"),
]

col_info = [
    ("prcp", "Prcp"),
    ("tmin", "Tmin"),
    ("tmax", "Tmax"),
    ("srad", "Srad"),
]


# ============================================================
# 4. 绘图参数
# ============================================================

n_perm = 5000
random_state = 42

frac_snow_col = "frac_snow"

fig, axes = plt.subplots(
    nrows=3,
    ncols=4,
    figsize=(13.5, 9.0),
    constrained_layout=False
)

plt.subplots_adjust(
    left=0.075,
    right=0.88,
    bottom=0.08,
    top=0.93,
    wspace=0.28,
    hspace=0.32
)

cmap = "viridis"
vmin = 0.0
vmax = 1.0

scatter_handle = None


# ============================================================
# 5. 绘制 3 × 4 散点图矩阵
# ============================================================

for i, (coef_key, coef_label) in enumerate(row_info):
    for j, (met_key, met_label) in enumerate(col_info):

        ax = axes[i, j]

        x_col = meteo_cols[met_key][coef_key]
        y_col = q_cols[coef_key]

        # 标准化后的绘图坐标
        x_plot = df[x_col].values
        y_plot = df[y_col].values

        # 原始值用于 Spearman 相关
        x_raw_col = x_col.replace("_std", "")
        y_raw_col = y_col.replace("_std", "")

        x_raw = df[x_raw_col].values
        y_raw = df[y_raw_col].values
        c = df[frac_snow_col].values

        valid = np.isfinite(x_plot) & np.isfinite(y_plot) & np.isfinite(c)
        x_valid = x_plot[valid]
        y_valid = y_plot[valid]
        c_valid = c[valid]

        scatter_handle = ax.scatter(
            x_valid,
            y_valid,
            c=c_valid,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            s=12,
            marker="o",
            alpha=0.85,
            linewidths=0.2,
            edgecolors="none"
        )

        # zero reference lines
        ax.axhline(0, color="0.75", linewidth=0.8, linestyle="--", zorder=0)
        ax.axvline(0, color="0.75", linewidth=0.8, linestyle="--", zorder=0)

        # Spearman + permutation test
        valid_corr = np.isfinite(x_raw) & np.isfinite(y_raw)
        rho, p_perm, n_valid = spearman_perm_test(
            x_raw[valid_corr],
            y_raw[valid_corr],
            n_perm=n_perm,
            random_state=random_state + i * 10 + j
        )

        stars = p_to_stars(p_perm)

        if np.isfinite(rho):
            text = rf"$\rho$ = {rho:.2f}{stars}"
        else:
            text = r"$\rho$ = NA"

        ax.text(
            0.6,
            0.2,
            text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.75,
                boxstyle="round,pad=0.25"
            )
        )

        # column titles
        if i == 0:
            ax.set_title(met_label, fontsize=12, pad=8)

        # row labels
        if j == 0:
            ax.set_ylabel(f"Runoff\n{coef_label} (standardized)", fontsize=11)

        # x labels only for bottom row
        if i == 2:
            ax.set_xlabel(f"Meteorological\n{coef_label} (standardized)", fontsize=11)

        ax.tick_params(axis="both", labelsize=9)

        # optional: make axes box cleaner
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


# ============================================================
# 6. 统一 colorbar
# ============================================================

cbar_ax = fig.add_axes([0.905, 0.18, 0.018, 0.64])

cbar = fig.colorbar(
    scatter_handle,
    cax=cbar_ax
)

cbar.set_label("Fraction of snow precipitation", fontsize=11)
cbar.ax.tick_params(labelsize=9)


# ============================================================
# 7. 显著性说明
# ============================================================

# fig.text(
#     0.075,
#     0.025,
#     r"Spearman correlation; permutation test: * $p<0.05$, ** $p<0.01$, *** $p<0.001$.",
#     fontsize=10
# )


# ============================================================
# 8. 保存图片
# ============================================================

# out_fig = "Runoff_vs_Meteorological_ResponseSurface_Coefficients_scatter_matrix.png"

# plt.savefig(out_fig, dpi=300, bbox_inches="tight")
# plt.show()





# %%
