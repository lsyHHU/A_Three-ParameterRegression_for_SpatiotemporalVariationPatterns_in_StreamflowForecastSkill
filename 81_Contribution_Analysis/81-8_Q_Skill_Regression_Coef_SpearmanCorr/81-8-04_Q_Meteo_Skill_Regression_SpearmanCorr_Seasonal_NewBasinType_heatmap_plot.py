#%%
# ============================================================
# Target-specific Spearman heatmaps
# 1 row × 3 columns:
# q_alpha, q_decay, q_aggregation
#
# Each panel:
#   rows = four subgroups: Cold|Rain, Cold|Snow, Warm|Rain, Warm|Snow
#   columns = target-specific union of top factors across four subgroups
#   cell text = Spearman rho + FDR-corrected significance stars
# ============================================================

import os
from functools import reduce

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import rankdata
from matplotlib.colors import TwoSlopeNorm


# ============================================================
# 0. 路径设置
# ============================================================

# 注意：
# 这里的 runoff_coef_file 和 meteo_coef_files 应该是
# 已经按 season 和 climate_type 分类拟合出来的响应曲面系数文件。
#
# 文件中包含：
# basin_id, season, climate_type, alpha/DecayRate/AggregationEffect, flag


runoff_coef_file = (
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "99_Results/81_Attribution_Analysis/81-7_Seasonal_Skill_Regression_Against_Horizon_Accumulation_(NewBasinType)/"
    "81-7-01_NSE_response_surface_coefficients(no_Interaction)_warm_cold.csv"
)

meteo_coef_files = {
    "prcp": (
        "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
        "99_Results/81_Attribution_Analysis/81-7_Seasonal_Skill_Regression_Against_Horizon_Accumulation_(NewBasinType)/"
        "81-7-03_EMOSforcing_Prcp_CRPSS_response_surface_coefficients(no_Interaction)_warm_cold.csv"
    ),
    "tmin": (
        "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
        "99_Results/81_Attribution_Analysis/81-7_Seasonal_Skill_Regression_Against_Horizon_Accumulation_(NewBasinType)/"
        "81-7-04_EMOSforcing_Tmin_CRPSS_response_surface_coefficients(no_Interaction)_warm_cold.csv"
    ),
    "tmax": (
        "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
        "99_Results/81_Attribution_Analysis/81-7_Seasonal_Skill_Regression_Against_Horizon_Accumulation_(NewBasinType)/"
        "81-7-05_EMOSforcing_Tmax_CRPSS_response_surface_coefficients(no_Interaction)_warm_cold.csv"
    ),
    "srad": (
        "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
        "99_Results/81_Attribution_Analysis/81-7_Seasonal_Skill_Regression_Against_Horizon_Accumulation_(NewBasinType)/"
        "81-7-06_EMOSforcing_Srad_CRPSS_response_surface_coefficients(no_Interaction)_warm_cold.csv"
    ),
}

camels_attr_dir = (
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "00_CAMELS_dataset_precessing/camels_attributes_v2.0/"
)

camels_files = {
    "clim": os.path.join(camels_attr_dir, "camels_clim.txt"),
    "geol": os.path.join(camels_attr_dir, "camels_geol.txt"),
    "hydro": os.path.join(camels_attr_dir, "camels_hydro.txt"),
    "soil": os.path.join(camels_attr_dir, "camels_soil.txt"),
    "topo": os.path.join(camels_attr_dir, "camels_topo.txt"),
    "vege": os.path.join(camels_attr_dir, "camels_vege.txt"),
}

outdir = (
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "99_Results/81_Attribution_Analysis/81-8_Q_Skill_Regression_Coef_SpearmanCorr"
)

os.makedirs(outdir, exist_ok=True)

out_fig = os.path.join(
    outdir,
    "81-8-04_Target_specific_correlation_heatmaps_1x3.jpg"
)

out_corr_csv = os.path.join(
    outdir,
    "81-8-04_Target_specific_correlation_table.csv"
)

out_selected_csv = os.path.join(
    outdir,
    "81-8-04_Target_specific_selected_factors.csv"
)


# ============================================================
# 1. 主要参数
# ============================================================

N_PERM = 5000
RANDOM_STATE = 42

# 每个子组为每个系数选多少个 top 因子
TOP_K_PER_GROUP = 6

# 每个 heatmap 最多展示多少个因子
MAX_FACTORS_PER_PANEL = 12

# 候选 top 因子的最小相关强度。
# 如果某个 subgroup 满足阈值的因子不足 TOP_K_PER_GROUP，
# 代码会自动回退到该 subgroup 的 top-K。
MIN_ABS_RHO_FOR_CANDIDATE = 0.20

# 星号使用 FDR 校正后的 q-value。
# 可选值：
#   "fdr_within_target": 每个目标系数内部做 FDR
#   "fdr_global": 三个目标系数的所有检验一起做 FDR
#   "raw_p": 使用 permutation p-value，不做 FDR
STAR_MODE = "fdr_within_target"

# 是否在 heatmap 中显示 n
SHOW_N_IN_YLABEL = True

# 6个子组的顺序
GROUP_ORDER = [
    ("cold", "snow", "Cold | Snow"),
    ("cold", "dry",  "Cold | Dry"),
    ("cold", "wet",  "Cold | Wet"),
    ("warm", "snow", "Warm | Snow"),
    ("warm", "dry",  "Warm | Dry"),
    ("warm", "wet",  "Warm | Wet"),
]


# ============================================================
# 2. 待读取的 CAMELS 属性与因子列表
# ============================================================

camels_attr_selected = {
    "clim": [
        "p_seasonality",
        "frac_snow",
        "aridity",
    ],

    "geol": [
        "carbonate_rocks_frac",
        "geol_permeability",
    ],

    "hydro": [
        "runoff_ratio",
        "baseflow_index",
        "stream_elas",
    ],

    "soil": [
        "soil_depth_pelletier",
        "soil_conductivity",
        "max_water_content",
        "clay_frac",
    ],

    "topo": [
        "slope_mean",
        "area_gages2",
    ],

    "vege": [
        "frac_forest",
        "lai_max",
    ],
}

target_cols = {
    "q_alpha": "Alpha",
    "q_decay": "Decay rate",
    "q_aggregation": "Aggregation effect",
}

meteo_vars = ["prcp", "tmin", "tmax", "srad"]
coef_names = ["alpha", "decay", "aggregation"]

camels_factor_cols = [
    col
    for group, cols in camels_attr_selected.items()
    for col in cols
]

meteo_factor_cols = [
    f"{var}_{coef}"
    for var in meteo_vars
    for coef in coef_names
]

factor_cols = camels_factor_cols + meteo_factor_cols


# ============================================================
# 3. 标签设置
# ============================================================

factor_labels = {
    # climate
    "p_seasonality": "p_seasonality",
    "frac_snow": "frac_snow",
    "aridity": "aridity",

    # geology
    "carbonate_rocks_frac": "carbonate_rocks",
    "geol_permeability": "geol_perm",

    # hydrology
    "runoff_ratio": "runoff_ratio",
    "baseflow_index": "baseflow_index",
    "stream_elas": "stream_elas",

    # soil
    "soil_depth_pelletier": "soil_depth",
    "soil_conductivity": "soil_conduct",
    "max_water_content": "max_water_cont",
    "clay_frac": "clay_frac",

    # topography
    "slope_mean": "slope_mean",
    "area_gages2": "area",

    # vegetation
    "frac_forest": "frac_forest",
    "lai_max": "lai_max",
}

for var in meteo_vars:
    factor_labels[f"{var}_alpha"] = f"{var}_alpha"
    factor_labels[f"{var}_decay"] = f"{var}_decay"
    factor_labels[f"{var}_aggregation"] = f"{var}_aggregation"


# ============================================================
# 4. 数据读取函数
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
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(filepath)

    df = pd.read_csv(filepath, sep=";", dtype=str)

    if df.shape[1] <= 1:
        df = pd.read_csv(filepath, sep=r"\s+", dtype=str)

    return df


def normalize_season_value(x):
    """
    将 season 统一为 cold/warm。
    """
    if pd.isna(x):
        return np.nan

    s = str(x).strip().lower()

    if s in ["cold", "coldseason", "cold_season", "winter"]:
        return "cold"

    if s in ["warm", "warmseason", "warm_season", "summer"]:
        return "warm"

    if "cold" in s:
        return "cold"

    if "warm" in s:
        return "warm"

    return s


def normalize_climate_type_value(x):
    """
    将 climate_type 统一为 snow/dry/wet。
    """
    if pd.isna(x):
        return np.nan

    s = str(x).strip().lower()

    if "dry" in s:
        return "dry"

    if "snow" in s:
        return "snow"

    if "wet" in s:
        return "wet"

    return s


def find_first_existing_column(columns, candidates):
    """
    在 columns 中寻找第一个匹配的候选列名。
    """
    for col in candidates:
        if col in columns:
            return col
    return None


def read_response_surface_coef(filepath, prefix, use_flag=True):
    """
    读取响应曲面系数，并保留 season 和 climate_type。

    输出列：
        basin_id
        season
        climate_type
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

    # season 和 climate_type 列名兼容
    season_col = find_first_existing_column(
        df_in.columns,
        ["season", "Season", "season_name", "SeasonName"]
    )

    climate_type_col = find_first_existing_column(
        df_in.columns,
        ["climate_type", "ClimateType", "type", "dominant_type"]
    )

    if season_col is None:
        raise ValueError(
            f"Cannot find season column in {filepath}.\n"
            f"Existing columns:\n{df_in.columns.tolist()}"
        )

    if climate_type_col is None:
        raise ValueError(
            f"Cannot find climate_type column in {filepath}.\n"
            f"Existing columns:\n{df_in.columns.tolist()}"
        )

    df_in["season"] = df_in[season_col].map(normalize_season_value)
    df_in["climate_type"] = df_in[climate_type_col].map(normalize_climate_type_value)

    coef_candidates = {
        "alpha": [
            "alpha",
            "Alpha",
            "intercept",
            "Intercept",
            f"{prefix}_alpha",
            f"{prefix}_Alpha",
        ],
        "decay": [
            "DecayRate",
            "decay",
            "decay_rate",
            "Decay",
            "beta_horizon",
            f"{prefix}_decay",
            f"{prefix}_DecayRate",
        ],
        "aggregation": [
            "AggregationEffect",
            "aggregation",
            "aggregation_effect",
            "Aggregation",
            "beta_accumulation",
            f"{prefix}_aggregation",
            f"{prefix}_AggregationEffect",
        ],
    }

    selected_cols = {
        "basin_id": "basin_id",
        "season": "season",
        "climate_type": "climate_type",
    }

    for std_name, candidates in coef_candidates.items():
        matched_col = find_first_existing_column(df_in.columns, candidates)

        if matched_col is None:
            raise ValueError(
                f"Cannot find coefficient column for '{std_name}' in {filepath}.\n"
                f"Existing columns:\n{df_in.columns.tolist()}"
            )

        selected_cols[matched_col] = f"{prefix}_{std_name}"

    df_out = df_in[list(selected_cols.keys())].rename(columns=selected_cols)

    for col in df_out.columns:
        if col not in ["basin_id", "season", "climate_type"]:
            df_out[col] = pd.to_numeric(df_out[col], errors="coerce")

    df_out = df_out.drop_duplicates(
        subset=["basin_id", "season", "climate_type"],
        keep="first"
    )

    return df_out


def read_camels_selected_attributes(camels_files, camels_attr_selected):
    """
    读取 SHAP 筛选后的 CAMELS 属性。
    """

    attr_dfs = []

    for group, cols in camels_attr_selected.items():

        if group not in camels_files:
            raise ValueError(f"Missing CAMELS file path for group: {group}")

        filepath = camels_files[group]
        df_group = read_table_auto(filepath)
        df_group = standardize_basin_id(df_group)

        missing = [col for col in cols if col not in df_group.columns]
        if len(missing) > 0:
            raise ValueError(
                f"Missing columns in {filepath}:\n{missing}\n"
                f"Existing columns:\n{df_group.columns.tolist()}"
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
# 5. 统计函数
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

    if n < 4:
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
    perm_rhos = np.empty(n_perm, dtype=float)

    for i in range(n_perm):
        yr_perm = rng.permutation(yr)
        perm_rhos[i] = np.sum(xr * yr_perm) / denom

    p_perm = (
        np.sum(np.abs(perm_rhos) >= np.abs(rho_obs)) + 1
    ) / (n_perm + 1)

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

    q_valid_ordered_back = np.empty_like(ranked_q)
    q_valid_ordered_back[order] = ranked_q

    q[valid] = q_valid_ordered_back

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


# ============================================================
# 6. 读取并合并数据
# ============================================================

q_df = read_response_surface_coef(
    runoff_coef_file,
    prefix='q',
    use_flag=True
)

meteo_dfs = []

for var, filepath in meteo_coef_files.items():

    tmp = read_response_surface_coef(
        filepath,
        prefix=var,
        use_flag=True
    )

    meteo_dfs.append(tmp)

meteo_df = reduce(
    lambda left, right: pd.merge(
        left,
        right,
        on=["basin_id", "season", "climate_type"],
        how="inner"
    ),
    meteo_dfs
)

attr_df = read_camels_selected_attributes(
    camels_files=camels_files,
    camels_attr_selected=camels_attr_selected
)

qm_df = q_df.merge(
    meteo_df,
    on=["basin_id", "season", "climate_type"],
    how="inner"
)

df = qm_df.merge(
    attr_df,
    on="basin_id",
    how="left",
    validate="many_to_one"
)

df = df.replace([np.inf, -np.inf], np.nan)

required_cols = (
    ["basin_id", "season", "climate_type"]
    + list(target_cols.keys())
    + factor_cols
)

missing_required = [col for col in required_cols if col not in df.columns]
if len(missing_required) > 0:
    raise ValueError(
        "The following required columns are missing after merging:\n"
        f"{missing_required}\n\n"
        "Please check coefficient file paths and CAMELS attribute names."
    )

# 不在全局 dropna。
# 后面每一对变量相关分析时单独处理缺失值，避免因为某个因子缺失导致整行样本被删除。
print("Merged dataframe shape:", df.shape)
print(df[["season", "climate_type"]].value_counts().sort_index())


# ============================================================
# 7. 计算所有 target × subgroup × factor 的 Spearman 相关
# ============================================================

records = []

for target_idx, (target_col, target_label) in enumerate(target_cols.items()):

    for group_idx, (season, climate_type, group_label) in enumerate(GROUP_ORDER):

        sub = df[
            (df["season"] == season)
            & (df["climate_type"] == climate_type)
        ].copy()

        for factor_idx, factor_col in enumerate(factor_cols):

            rho, p_perm, n = spearman_perm_test(
                sub[factor_col].values,
                sub[target_col].values,
                n_perm=N_PERM,
                random_state=(
                    RANDOM_STATE
                    + target_idx * 10000
                    + group_idx * 1000
                    + factor_idx
                )
            )

            records.append({
                "target_col": target_col,
                "target_label": target_label,
                "season": season,
                "climate_type": climate_type,
                "subgroup": f"{season}_{climate_type}",
                "subgroup_label": group_label,
                "factor_col": factor_col,
                "factor_label": factor_labels.get(factor_col, factor_col),
                "rho": rho,
                "p_perm": p_perm,
                "n": n,
            })

corr_df = pd.DataFrame(records)


# ============================================================
# 8. FDR 校正
# ============================================================

corr_df["q_fdr_within_target"] = np.nan
corr_df["q_fdr_global"] = np.nan

# 每个目标系数内部做 FDR
for target_col in target_cols.keys():
    idx = corr_df["target_col"] == target_col
    corr_df.loc[idx, "q_fdr_within_target"] = fdr_bh(
        corr_df.loc[idx, "p_perm"].values
    )

# 全局 FDR
corr_df["q_fdr_global"] = fdr_bh(corr_df["p_perm"].values)

if STAR_MODE == "fdr_within_target":
    corr_df["p_for_stars"] = corr_df["q_fdr_within_target"]
elif STAR_MODE == "fdr_global":
    corr_df["p_for_stars"] = corr_df["q_fdr_global"]
elif STAR_MODE == "raw_p":
    corr_df["p_for_stars"] = corr_df["p_perm"]
else:
    raise ValueError(f"Unknown STAR_MODE: {STAR_MODE}")

corr_df["stars"] = corr_df["p_for_stars"].map(sig_to_stars)

corr_df.to_csv(out_corr_csv, index=False)
print("Saved correlation table to:", out_corr_csv)


# ============================================================
# 9. 为每个目标系数筛选专属 top 因子并集
# ============================================================

def select_target_specific_factors(
    corr_df,
    target_col,
    group_order,
    top_k_per_group=6,
    max_factors=12,
    min_abs_rho=0.20,
):
    """
    对某个目标系数：
    1. 每个 subgroup 内按 |rho| 选 top-k；
    2. 取 subgroup 的并集；
    3. 如果并集过长，则按 subgroup 中的 max(|rho|) 排序截断。
    """

    target_df = corr_df[corr_df["target_col"] == target_col].copy()
    selected = []

    for season, climate_type, _ in group_order:

        subgroup = f"{season}_{climate_type}"

        sub_corr = target_df[
            target_df["subgroup"] == subgroup
        ].copy()

        sub_corr = sub_corr[np.isfinite(sub_corr["rho"])].copy()
        sub_corr["abs_rho"] = sub_corr["rho"].abs()

        # 先尝试使用相关强度阈值
        cand = sub_corr[
            sub_corr["abs_rho"] >= min_abs_rho
        ].copy()

        # 如果不足 top_k，则回退到该 subgroup 全部因子的 top-k
        if cand.shape[0] < top_k_per_group:
            cand = sub_corr.copy()

        cand = cand.sort_values(
            "abs_rho",
            ascending=False
        ).head(top_k_per_group)

        selected.extend(cand["factor_col"].tolist())

    selected_unique = list(dict.fromkeys(selected))

    # 用四个 subgroup 中的 max(|rho|) 排序
    strength = (
        target_df[target_df["factor_col"].isin(selected_unique)]
        .assign(abs_rho=lambda x: x["rho"].abs())
        .groupby("factor_col")["abs_rho"]
        .max()
        .sort_values(ascending=False)
    )

    selected_sorted = strength.index.tolist()

    if len(selected_sorted) > max_factors:
        selected_sorted = selected_sorted[:max_factors]

    return selected_sorted


selected_factor_dict = {}

selected_records = []

for target_col in target_cols.keys():

    selected_factors = select_target_specific_factors(
        corr_df=corr_df,
        target_col=target_col,
        group_order=GROUP_ORDER,
        top_k_per_group=TOP_K_PER_GROUP,
        max_factors=MAX_FACTORS_PER_PANEL,
        min_abs_rho=MIN_ABS_RHO_FOR_CANDIDATE,
    )

    selected_factor_dict[target_col] = selected_factors

    for order, factor_col in enumerate(selected_factors):
        selected_records.append({
            "target_col": target_col,
            "target_label": target_cols[target_col],
            "order": order + 1,
            "factor_col": factor_col,
            "factor_label": factor_labels.get(factor_col, factor_col),
        })

selected_df = pd.DataFrame(selected_records)
selected_df.to_csv(out_selected_csv, index=False)
print("Saved selected factors to:", out_selected_csv)

for target_col, selected_factors in selected_factor_dict.items():
    print("\n", target_col, "selected factors:")
    for f in selected_factors:
        print("  ", f)


# ============================================================
# 10. 绘图函数
# ============================================================

def make_target_matrix(corr_df, target_col, selected_factors, group_order):
    """
    构造某个目标系数的 heatmap 矩阵。
    rows = subgroups
    columns = selected factors
    """

    n_group = len(group_order)
    n_factor = len(selected_factors)

    rho_mat = np.full((n_group, n_factor), np.nan)
    star_mat = np.full((n_group, n_factor), "", dtype=object)
    n_mat = np.full((n_group, n_factor), np.nan)

    target_df = corr_df[corr_df["target_col"] == target_col].copy()

    for i, (season, climate_type, _) in enumerate(group_order):

        subgroup = f"{season}_{climate_type}"

        for j, factor_col in enumerate(selected_factors):

            row = target_df[
                (target_df["subgroup"] == subgroup)
                & (target_df["factor_col"] == factor_col)
            ]

            if row.shape[0] == 0:
                continue

            rho_mat[i, j] = row["rho"].iloc[0]
            star_mat[i, j] = row["stars"].iloc[0]
            n_mat[i, j] = row["n"].iloc[0]

    return rho_mat, star_mat, n_mat


def add_heatmap_text(ax, rho_mat, star_mat, fontsize=10):
    """
    在 heatmap 单元格中添加 rho + stars。
    """
    nrow, ncol = rho_mat.shape

    for i in range(nrow):
        for j in range(ncol):

            rho = rho_mat[i, j]
            stars = star_mat[i, j]

            if np.isfinite(rho):
                label = f"{rho:.2f}{stars}"
            else:
                label = "NA"

            text_color = "white" if np.isfinite(rho) and abs(rho) >= 0.55 else "black"

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=fontsize,
                color=text_color
            )


# ============================================================
# 11. 绘制 1 × 3 heatmaps
# ============================================================

fig, axes = plt.subplots(
    nrows=3,
    ncols=1,
    figsize=(15, 15),
    constrained_layout=False
)

plt.subplots_adjust(
    left=0.055,
    right=0.91,
    bottom=0.30,
    top=0.84,
    wspace=0.26
)

norm = TwoSlopeNorm(
    vmin=-1.0,
    vcenter=0.0,
    vmax=1.0
)

cmap = "RdBu_r"

panel_letters = ["(a)", "(b)", "(c)"]

last_im = None

for ax_idx, (ax, target_col) in enumerate(zip(axes, target_cols.keys())):

    target_label = target_cols[target_col]
    selected_factors = selected_factor_dict[target_col]

    rho_mat, star_mat, n_mat = make_target_matrix(
        corr_df=corr_df,
        target_col=target_col,
        selected_factors=selected_factors,
        group_order=GROUP_ORDER
    )

    last_im = ax.imshow(
        rho_mat,
        cmap=cmap,
        norm=norm,
        aspect="auto",
        alpha=0.88
    )

    # x labels
    ax.set_xticks(np.arange(len(selected_factors)))
    ax.set_xticklabels(
        [factor_labels.get(f, f) for f in selected_factors],
        rotation=45,
        ha="right",
        rotation_mode="anchor",
        fontsize=9
    )

    # y labels
    y_labels = []

    for row_idx, (_, _, group_label) in enumerate(GROUP_ORDER):
        if SHOW_N_IN_YLABEL:
            n_vals = n_mat[row_idx, :]
            if np.isfinite(n_vals).any():
                n_show = int(np.nanmedian(n_vals))
                y_labels.append(f"{group_label}\n(n = {n_show})")
            else:
                y_labels.append(group_label)
        else:
            y_labels.append(group_label)

    ax.set_yticks(np.arange(len(GROUP_ORDER)))
    ax.set_yticklabels(y_labels, fontsize=10)

    # cell text
    add_heatmap_text(
        ax=ax,
        rho_mat=rho_mat,
        star_mat=star_mat,
        fontsize=10
    )

    # grid lines
    ax.set_xticks(
        np.arange(-0.5, len(selected_factors), 1),
        minor=True
    )
    ax.set_yticks(
        np.arange(-0.5, len(GROUP_ORDER), 1),
        minor=True
    )

    ax.grid(
        which="minor",
        color="white",
        linestyle="-",
        linewidth=0.8
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        left=False
    )

    ax.tick_params(
        axis="both",
        length=0
    )

    ax.set_title(
        f"{panel_letters[ax_idx]} {target_label}",
        loc="left",
        fontsize=14,
        fontweight="bold",
        pad=8
    )

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)


# common colorbar
cbar_ax = fig.add_axes([0.925, 0.31, 0.014, 0.50])
cbar = fig.colorbar(
    last_im,
    cax=cbar_ax,
    extend="both"
)

cbar.set_label(
    "Spearman correlation coefficient",
    fontsize=11
)

cbar.ax.tick_params(labelsize=10)

# figure-level note
# fig.text(
#     0.055,
#     0.055,
#     (
#         "Stars indicate significance after "
#         + (
#             "within-target BH-FDR correction"
#             if STAR_MODE == "fdr_within_target"
#             else "global BH-FDR correction"
#             if STAR_MODE == "fdr_global"
#             else "permutation test without FDR correction"
#         )
#         + ": * q < 0.05, ** q < 0.01, *** q < 0.001."
#     ),
#     ha="left",
#     va="bottom",
#     fontsize=9
# )

# plt.savefig(
#     out_fig,
#     dpi=600,
#     bbox_inches="tight"
# )

# plt.close(fig)

# print("Saved figure to:", out_fig)





# %%
