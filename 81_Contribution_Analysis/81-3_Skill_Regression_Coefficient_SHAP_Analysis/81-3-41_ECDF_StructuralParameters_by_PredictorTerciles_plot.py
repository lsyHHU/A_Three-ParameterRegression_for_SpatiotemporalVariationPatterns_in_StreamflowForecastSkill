"""
ECDF plot for structural parameters (alpha, D, G)
conditioned on predictor terciles, with optional bootstrap CI bands.

Input files:
1) 81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv
2) 81-3-11_Contribution_Factors_Collect(2).csv

Output:
- ECDF_StructuralParameters_by_PredictorTerciles.png
- ECDF_StructuralParameters_by_PredictorTerciles.pdf
- ECDF_StructuralParameters_summary.csv
"""
#%%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from pathlib import Path

# ============================================================
# 0. Basic settings
# ============================================================
COEF_CSV = Path(
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "99_Results/81_Attribution_Analysis/"
    "81-2_Skill_Regression_Against_Horizon_Accumulation/"
    "81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv"
)

FACTOR_CSV = Path(
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "99_Results/81_Attribution_Analysis/"
    "81-3_Skill_Regression_Coefficient_SHAP_Analysis/"
    "81-3-11_Contribution_Factors_Collect.csv"
)

OUT_DIR = Path(
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "99_Results/81_Attribution_Analysis/"
    "81-3_Skill_Regression_Coefficient_SHAP_Analysis/"
)
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------
# Figure / bootstrap switches
# -----------------------------
USE_BOOTSTRAP_CI = True
N_BOOT = 500              # 可改成 1000；如果想提速可降到 200
CI_LOW = 2.5
CI_HIGH = 97.5
RANDOM_SEED = 42

# -----------------------------
# Data filtering
# -----------------------------
USE_ONLY_NORMAL_FLAG = True   # 若 True，则仅保留 flag==0 的流域
DROP_MISSING = True

# -----------------------------
# Panel configuration
# 默认是“每个结构参数各用一个代表性 predictor”
# 若想三幅图都用同一个 predictor，只需把 predictor_col 改成同一列
# -----------------------------
PANEL_CONFIG = [
    {
        "param_col": "alpha",
        "param_label": r"$\alpha$",
        "predictor_col": "frac_snow",
        "predictor_label": "Snow fraction",
        "panel_tag": "(a)",
    },
    {
        "param_col": "DecayRate",
        "param_label": r"$D$",
        "predictor_col": "lai_max",
        "predictor_label": "Maximum LAI",
        "panel_tag": "(b)",
    },
    {
        "param_col": "AggregationEffect",
        "param_label": r"$G$",
        "predictor_col": "prcp_aggregation",
        "predictor_label": "Precipitation aggregation effect",
        "panel_tag": "(c)",
    },
]

# -----------------------------
# Appearance
# -----------------------------
GROUP_ORDER = ["Low", "Medium", "High"]
GROUP_COLORS = {
    "Low": "#4C78A8",
    "Medium": "#72B7B2",
    "High": "#F58518",
}
OVERALL_COLOR = "0.45"

FIGSIZE = (15.5, 4.8)
DPI = 600


# ============================================================
# 1. Helper functions
# ============================================================
def standardize_basin_id(s):
    """Convert basin_id to zero-padded 8-char string."""
    return s.astype(str).str.replace(".0", "", regex=False).str.zfill(8)

def assign_tercile_groups(x):
    """
    Split predictor into Low / Medium / High by terciles.
    Prefer actual quantile thresholds; if duplicated thresholds occur,
    fallback to qcut on rank to guarantee 3 groups.
    """
    x = pd.Series(x).copy()
    q1 = x.quantile(1/3)
    q2 = x.quantile(2/3)

    # try direct thresholding first
    groups = pd.Series(index=x.index, dtype="object")
    groups.loc[x <= q1] = "Low"
    groups.loc[(x > q1) & (x <= q2)] = "Medium"
    groups.loc[x > q2] = "High"

    valid_counts = groups.value_counts(dropna=True)
    ok = len(valid_counts) == 3 and (valid_counts.min() > 0)

    if not ok:
        # fallback: qcut on ranks to guarantee 3 bins
        ranks = x.rank(method="first")
        groups = pd.qcut(ranks, q=3, labels=["Low", "Medium", "High"])
        q1 = x[groups == "Low"].max()
        q2 = x[groups.isin(["Low", "Medium"])].max()

    return groups.astype(str), q1, q2

def compute_ecdf(sample, x_grid):
    """Empirical CDF evaluated on a common x-grid."""
    sample = np.asarray(sample)
    sample = sample[~np.isnan(sample)]
    sample_sorted = np.sort(sample)
    y = np.searchsorted(sample_sorted, x_grid, side="right") / len(sample_sorted)
    return y

def bootstrap_ecdf_ci(sample, x_grid, n_boot=500, ci_low=2.5, ci_high=97.5, seed=42):
    """
    Pointwise bootstrap CI for ECDF.
    Returns lower and upper percentile bands.
    """
    rng = np.random.default_rng(seed)
    sample = np.asarray(sample)
    sample = sample[~np.isnan(sample)]
    n = len(sample)

    boot_mat = np.empty((n_boot, len(x_grid)), dtype=float)

    for i in range(n_boot):
        boot_sample = rng.choice(sample, size=n, replace=True)
        boot_mat[i, :] = compute_ecdf(boot_sample, x_grid)

    lower = np.percentile(boot_mat, ci_low, axis=0)
    upper = np.percentile(boot_mat, ci_high, axis=0)
    return lower, upper

def pretty_range_text(q1, q2, fmt=".3f"):
    return f"Low ≤ {q1:{fmt}}, Medium ({q1:{fmt}}, {q2:{fmt}}], High > {q2:{fmt}}"

# ============================================================
# 2. Load and merge data
# ============================================================
coef_df = pd.read_csv(COEF_CSV)
factor_df = pd.read_csv(FACTOR_CSV)

coef_df["basin_id"] = standardize_basin_id(coef_df["basin_id"])
factor_df["basin_id"] = standardize_basin_id(factor_df["basin_id"])

# 仅保留所需列
needed_param_cols = [cfg["param_col"] for cfg in PANEL_CONFIG]
needed_predictor_cols = [cfg["predictor_col"] for cfg in PANEL_CONFIG]
coef_keep = ["basin_id", "flag"] + needed_param_cols
factor_keep = ["basin_id"] + needed_predictor_cols

coef_df = coef_df[coef_keep].copy()
factor_df = factor_df[factor_keep].copy()

df = pd.merge(coef_df, factor_df, on="basin_id", how="inner")

if USE_ONLY_NORMAL_FLAG:
    df = df[df["flag"] == 0].copy()

# 去掉重复 basin_id（理论上不应重复；若有则保留第一条）
df = df.drop_duplicates(subset="basin_id").copy()


# ============================================================
# 3. Plot
# ============================================================
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.linewidth"] = 1.0

fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, constrained_layout=True)

summary_records = []
rng_master = np.random.default_rng(RANDOM_SEED)

for ax, cfg in zip(axes, PANEL_CONFIG):
    param_col = cfg["param_col"]
    param_label = cfg["param_label"]
    predictor_col = cfg["predictor_col"]
    predictor_label = cfg["predictor_label"]
    panel_tag = cfg["panel_tag"]

    sub = df[["basin_id", param_col, predictor_col]].copy()

    if DROP_MISSING:
        sub = sub.dropna(subset=[param_col, predictor_col]).copy()

    # 分组
    sub["group"], q1, q2 = assign_tercile_groups(sub[predictor_col])

    # x-grid based on parameter range
    x_min = sub[param_col].min()
    x_max = sub[param_col].max()
    x_pad = 0.04 * (x_max - x_min if x_max > x_min else 1.0)
    x_grid = np.linspace(x_min - x_pad, x_max + x_pad, 400)

    # overall ECDF
    y_all = compute_ecdf(sub[param_col].values, x_grid)
    ax.plot(
        x_grid, y_all,
        color=OVERALL_COLOR, lw=1.6, ls="--",
        label="All basins"
    )

    # group-wise ECDF
    group_medians = {}
    group_ns = {}

    for i, grp in enumerate(GROUP_ORDER):
        grp_sub = sub[sub["group"] == grp].copy()
        arr = grp_sub[param_col].values

        if len(arr) == 0:
            continue

        group_medians[grp] = np.nanmedian(arr)
        group_ns[grp] = len(arr)

        y = compute_ecdf(arr, x_grid)

        # bootstrap CI
        if USE_BOOTSTRAP_CI:
            low_band, high_band = bootstrap_ecdf_ci(
                arr, x_grid,
                n_boot=N_BOOT,
                ci_low=CI_LOW,
                ci_high=CI_HIGH,
                seed=int(rng_master.integers(0, 1_000_000_000))
            )
            ax.fill_between(
                x_grid, low_band, high_band,
                color=GROUP_COLORS[grp], alpha=0.16, lw=0
            )

        ax.plot(
            x_grid, y,
            color=GROUP_COLORS[grp], lw=2.0,
            label=f"{grp} (n={len(arr)})"
        )

    # KS test: Low vs High
    low_arr = sub.loc[sub["group"] == "Low", param_col].dropna().values
    high_arr = sub.loc[sub["group"] == "High", param_col].dropna().values
    if len(low_arr) > 1 and len(high_arr) > 1:
        ks_stat, ks_p = ks_2samp(low_arr, high_arr)
    else:
        ks_stat, ks_p = np.nan, np.nan

    # titles / labels
    ax.set_title(
        f"{panel_tag} {param_label} conditioned on {predictor_label}",
        fontsize=11, pad=10
    )
    ax.set_xlabel(param_label, fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(axis="y", alpha=0.25, linewidth=0.8)

    # small annotation
    ann_lines = [
        pretty_range_text(q1, q2, fmt=".3f"),
        f"KS (Low vs High): D = {ks_stat:.3f}, p = {ks_p:.2e}" if np.isfinite(ks_stat) else "KS: NA"
    ]
    ax.text(
        0.03, 0.97,
        "\n".join(ann_lines),
        transform=ax.transAxes,
        va="top", ha="left",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.8", alpha=0.95)
    )

    # summary records
    for grp in GROUP_ORDER:
        grp_sub = sub[sub["group"] == grp].copy()
        summary_records.append({
            "param_col": param_col,
            "param_label": param_label,
            "predictor_col": predictor_col,
            "predictor_label": predictor_label,
            "group": grp,
            "n": len(grp_sub),
            "predictor_q1": q1,
            "predictor_q2": q2,
            "param_median": grp_sub[param_col].median() if len(grp_sub) > 0 else np.nan,
            "param_mean": grp_sub[param_col].mean() if len(grp_sub) > 0 else np.nan,
            "param_std": grp_sub[param_col].std(ddof=1) if len(grp_sub) > 1 else np.nan,
            "param_min": grp_sub[param_col].min() if len(grp_sub) > 0 else np.nan,
            "param_max": grp_sub[param_col].max() if len(grp_sub) > 0 else np.nan,
            "ks_low_vs_high_D": ks_stat,
            "ks_low_vs_high_p": ks_p,
        })

# y label only on first panel
axes[0].set_ylabel("Empirical cumulative probability", fontsize=11)

# shared legend
handles, labels = axes[0].get_legend_handles_labels()
# 去重，保持顺序
seen = set()
new_handles, new_labels = [], []
for h, l in zip(handles, labels):
    if l not in seen:
        new_handles.append(h)
        new_labels.append(l)
        seen.add(l)

fig.legend(
    new_handles, new_labels,
    loc="lower center", ncol=4, frameon=False,
    bbox_to_anchor=(0.5, -0.03), fontsize=10
)

# super title
fig.suptitle(
    "ECDF of structural parameters under predictor terciles",
    fontsize=13, y=1.02
)

# save
# jpg_path = os.path.join(OUT_DIR, "81-3-41_ECDF_StructuralParameters_by_PredictorTerciles.jpg")
# fig.savefig(jpg_path, dpi=DPI, bbox_inches="tight")

# # ============================================================
# # 4. Save summary table
# # ============================================================
# summary_df = pd.DataFrame(summary_records)
# summary_csv = os.path.join(OUT_DIR, "81-3-41_ECDF_StructuralParameters_summary.csv")
# summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

# print("Done.")
# print("Figure saved to:")
# print("  ", jpg_path)
# print("Summary saved to:")
# print("  ", summary_csv)





# %%
