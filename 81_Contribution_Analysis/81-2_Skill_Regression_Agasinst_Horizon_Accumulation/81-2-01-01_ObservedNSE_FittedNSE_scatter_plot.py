#%%
"""
Plot observed NSE vs fitted NSE for the 2-D response-surface fitting results.

Optimized pooled scatter version:
1. Different timescales use different markers.
2. Timescale colors are sampled from the viridis colormap.
3. The upper-left diagnostic annotation is arranged as a table:
   - Median basin-wise R2
   - Bias and N for each timescale

Each scatter point represents one basin × timescale × lead NSE value.

Expected input files:
1. 81-2-01_NSE_response_surface_fitted_points(no_Interaction)_AllYears.csv
2. 81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv  [optional, for basin-level R2 annotation and flag filtering]
3. 81-2-01_NSE_response_surface_global_diagnostics(no_Interaction)_AllYears.csv  [optional]
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex


# ============================================================
# 1. User settings
# ============================================================

# Directory containing the output CSV files from the fitted-NSE script
RESULT_DIR = (
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/"
    "81_Attribution_Analysis/81-2_Skill_Regression_Against_Horizon_Accumulation/"
)

# Input files
FITTED_POINTS_CSV = os.path.join(
    RESULT_DIR,
    "81-2-01_NSE_response_surface_fitted_points(no_Interaction)_AllYears.csv"
)

COEF_CSV = os.path.join(
    RESULT_DIR,
    "81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv"
)

GLOBAL_DIAG_CSV = os.path.join(
    RESULT_DIR,
    "81-2-01_NSE_response_surface_global_diagnostics(no_Interaction)_AllYears.csv"
)

# Output directory for figures
FIG_DIR = os.path.join(RESULT_DIR, "81-2-01-01_figures_observed_vs_fitted")
os.makedirs(FIG_DIR, exist_ok=True)

# Whether to keep only basins with flag == 0 in the coefficient file
FILTER_NORMAL_BASINS = True

# Whether to color pooled scatter points by timescale
COLOR_BY_TSCALE = True

# Use robust axis limits to avoid a few extreme NSE values dominating the figure
# Set this to False if you want the full data range.
USE_ROBUST_AXIS_LIMIT = True
AXIS_Q_LOW = 0.005
AXIS_Q_HIGH = 0.995

# Scatter settings.
SCATTER_SIZE = 12
SCATTER_ALPHA = 0.28

# Figure export settings
DPI = 600
SAVE_PDF = False
SAVE_JPG = True


# ============================================================
# 2. Plot style
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.linewidth": 0.9,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

TSCALE_ORDER = [
    "daily", "3days", "5days", "weekly", "biweekly", "3weeks", "4weeks"
]

TSCALE_LABELS = {
    "daily": "Daily",
    "3days": "3-day",
    "5days": "5-day",
    "weekly": "Weekly",
    "biweekly": "Biweekly",
    "3weeks": "3-week",
    "4weeks": "4-week",
}

# Discrete colors sampled from viridis.
# The endpoints are slightly trimmed to avoid overly dark/pale extremes.
viridis = plt.get_cmap("viridis")
viridis_positions = np.linspace(0.08, 0.92, len(TSCALE_ORDER))
TSCALE_COLORS = {
    tscale: to_hex(viridis(pos))
    for tscale, pos in zip(TSCALE_ORDER, viridis_positions)
}

# Distinct marker for each timescale.
TSCALE_MARKERS = {
    "daily": "o",
    "3days": "o",
    "5days": "o",
    "weekly": "o",
    "biweekly": "o",
    "3weeks": "o",
    "4weeks": "o",
}


# ============================================================
# 3. Helper functions
# ============================================================

def normalize_basin_id(s):
    """Convert basin IDs to 8-character strings."""
    return (
        pd.Series(s)
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(8)
    )


def r2_score_np(y_true, y_pred):
    """Numpy implementation of R2, avoiding an sklearn dependency."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) < 2:
        return np.nan

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:
        return np.nan

    return 1.0 - ss_res / ss_tot


def calc_metrics(df, obs_col="observed_NSE", fit_col="fitted_NSE"):
    """Calculate pooled error metrics."""
    sub = df[[obs_col, fit_col]].replace([np.inf, -np.inf], np.nan).dropna()

    y = sub[obs_col].to_numpy(dtype=float)
    yhat = sub[fit_col].to_numpy(dtype=float)

    err = yhat - y

    return {
        "r2": r2_score_np(y, yhat),
        "mse": np.mean(err ** 2),
        "rmse": np.sqrt(np.mean(err ** 2)),
        "mae": np.mean(np.abs(err)),
        "bias": np.mean(err),
        "n_points": len(sub),
    }


def get_axis_limits(df, obs_col="observed_NSE", fit_col="fitted_NSE"):
    """Get common x/y limits for observed and fitted NSE."""
    values = pd.concat([df[obs_col], df[fit_col]], axis=0)
    values = values.replace([np.inf, -np.inf], np.nan).dropna()

    if USE_ROBUST_AXIS_LIMIT:
        vmin = values.quantile(AXIS_Q_LOW)
        vmax = values.quantile(AXIS_Q_HIGH)
    else:
        vmin = values.min()
        vmax = values.max()

    span = vmax - vmin
    if span <= 0:
        span = 1.0

    margin = 0.05 * span
    return vmin - margin, vmax + margin


def save_figure(fig, basename):
    """Save figure as JPG and/or PDF."""
    if SAVE_JPG:
        jpg_path = os.path.join(FIG_DIR, f"{basename}.jpg")
        fig.savefig(jpg_path, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {jpg_path}")

    if SAVE_PDF:
        pdf_path = os.path.join(FIG_DIR, f"{basename}.pdf")
        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"Saved: {pdf_path}")


def load_inputs():
    """Load fitted points, coefficients, and global diagnostics."""
    if not os.path.exists(FITTED_POINTS_CSV):
        raise FileNotFoundError(f"Fitted-point CSV not found: {FITTED_POINTS_CSV}")

    df = pd.read_csv(FITTED_POINTS_CSV)

    required_cols = {"basin_id", "tscale", "observed_NSE", "fitted_NSE"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in fitted-point CSV: {missing}")

    df["basin_id"] = normalize_basin_id(df["basin_id"])
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["observed_NSE", "fitted_NSE", "tscale", "basin_id"]).copy()

    coef_df = None
    if os.path.exists(COEF_CSV):
        coef_df = pd.read_csv(COEF_CSV)
        if "basin_id" in coef_df.columns:
            coef_df["basin_id"] = normalize_basin_id(coef_df["basin_id"])

        if FILTER_NORMAL_BASINS and "flag" in coef_df.columns:
            normal_basins = coef_df.loc[coef_df["flag"] == 0, "basin_id"].unique()
            df = df[df["basin_id"].isin(normal_basins)].copy()
            coef_df = coef_df[coef_df["basin_id"].isin(normal_basins)].copy()
            print(f"Keep flag == 0 basins: {len(normal_basins)}")
    else:
        print(f"Warning: coefficient CSV not found: {COEF_CSV}")

    global_diag = None
    if os.path.exists(GLOBAL_DIAG_CSV):
        global_diag = pd.read_csv(GLOBAL_DIAG_CSV)
    else:
        print(f"Warning: global diagnostic CSV not found: {GLOBAL_DIAG_CSV}")

    print(f"Loaded fitted points: {df.shape}")
    print(f"Number of basins: {df['basin_id'].nunique()}")

    return df, coef_df, global_diag


def build_timescale_diagnostics(df):
    """Calculate Bias and N for each timescale."""
    rows = []
    for tscale in TSCALE_ORDER:
        sub = df[df["tscale"] == tscale]
        if len(sub) == 0:
            rows.append({"tscale": tscale, "label": TSCALE_LABELS.get(tscale, tscale), "bias": np.nan, "n": 0})
            continue

        met = calc_metrics(sub)
        rows.append({
            "tscale": tscale,
            "label": TSCALE_LABELS.get(tscale, tscale),
            "bias": met["bias"],
            "n": met["n_points"],
        })

    return pd.DataFrame(rows)


def add_diagnostic_table(ax, df, coef_df=None):
    """
    Add an upper-left minimalist, no-grid diagnostic table.

    Layout:
    - First line: Median basin-wise R² = value.
    - Then three aligned columns: Timescale, Bias, N.
    - Timescale labels are centered.
    """
    if coef_df is not None and "r2" in coef_df.columns:
        median_basin_r2 = coef_df["r2"].replace([np.inf, -np.inf], np.nan).median()
    else:
        median_basin_r2 = np.nan

    ts_diag = build_timescale_diagnostics(df)
    r2_value = f"{median_basin_r2:.2f}" if np.isfinite(median_basin_r2) else "NA"

    # Box position in axes coordinates.
    # Adjust these four values if you want to move or resize the inset.
    x0, y0 = 0.015, 0.62
    width, height = 0.42, 0.365

    # Background patch without internal grid lines.
    bg = plt.Rectangle(
        (x0, y0), width, height,
        transform=ax.transAxes,
        facecolor=(1, 1, 1, 0.88),
        edgecolor="0.78",
        linewidth=0.65,
        zorder=25,
    )
    ax.add_patch(bg)

    # Column centers within the box.
    x_timescale = x0 + width * 0.23
    x_bias = x0 + width * 0.64
    x_n = x0 + width * 0.88

    # Top summary row.
    y_top = y0 + height * 0.90
    ax.text(
        x0 + width * 0.05 - 0.02, y_top,
        f"Median catchment-wise $R^2$ = {r2_value}",
        transform=ax.transAxes,
        ha="left", va="center",
        fontsize=7.8,
        linespacing=0.90,
        zorder=30,
    )

    # Thin horizontal rule below the summary row.
    y_rule1 = y0 + height * 0.81
    ax.plot(
        [x0 + width * 0.04, x0 + width * 0.96],
        [y_rule1, y_rule1],
        transform=ax.transAxes,
        color="0.78",
        lw=0.6,
        zorder=30,
        clip_on=False,
    )

    # Header.
    y_header = y0 + height * 0.715
    ax.text(x_timescale, y_header, "Timescale", transform=ax.transAxes,
            ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=30)
    ax.text(x_bias, y_header, "Bias", transform=ax.transAxes,
            ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=30)
    ax.text(x_n, y_header, "N", transform=ax.transAxes,
            ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=30)

    # Thin horizontal rule below the header.
    y_rule2 = y0 + height * 0.65
    ax.plot(
        [x0 + width * 0.04, x0 + width * 0.96],
        [y_rule2, y_rule2],
        transform=ax.transAxes,
        color="0.86",
        lw=0.5,
        zorder=30,
        clip_on=False,
    )

    # Body rows.
    y_start = y0 + height * 0.575
    row_gap = height * 0.083

    for i, row in ts_diag.iterrows():
        y = y_start - i * row_gap
        bias_txt = "NA" if not np.isfinite(row["bias"]) else f"{row['bias']:+.3f}"
        n_txt = f"{int(row['n']):,}"

        ax.text(x_timescale, y, row["label"], transform=ax.transAxes,
                ha="center", va="center", fontsize=7.45, zorder=30)
        ax.text(x_bias, y, bias_txt, transform=ax.transAxes,
                ha="center", va="center", fontsize=7.45, zorder=30)
        ax.text(x_n, y, n_txt, transform=ax.transAxes,
                ha="center", va="center", fontsize=7.45, zorder=30)

    return bg


# ============================================================
# 4. Main pooled scatter plot
# ============================================================

def plot_pooled_scatter(df, coef_df=None, global_diag=None):
    """Plot observed NSE vs fitted NSE using all basin-timescale-lead points."""

    vmin, vmax = get_axis_limits(df)

    # Slightly wider figure to accommodate marker legend and table cleanly.
    fig, ax = plt.subplots(figsize=(5.8, 5.4))

    for tscale in TSCALE_ORDER:
        sub = df[df["tscale"] == tscale]
        if len(sub) == 0:
            continue

        ax.scatter(
            sub["observed_NSE"],
            sub["fitted_NSE"],
            s=SCATTER_SIZE,
            alpha=SCATTER_ALPHA,
            marker=TSCALE_MARKERS.get(tscale, "o"),
            linewidths=0,
            color=TSCALE_COLORS.get(tscale, "0.5"),
            label=TSCALE_LABELS.get(tscale, tscale),
            rasterized=True,
            zorder=3,
        )

    # 1:1 reference line.
    ax.plot([vmin, vmax], [vmin, vmax], ls="--", lw=1.0, color="k", zorder=10)

    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel("Direct calculated NSE")
    ax.set_ylabel("Fitted NSE")
    ax.set_title("Direct calculated vs fitted NSE")

    # Table-form diagnostics in the upper-left corner.
    add_diagnostic_table(ax, df, coef_df=coef_df)

    # Legend for timescale markers and colors.
    leg = ax.legend(
        frameon=True,
        fancybox=False,
        edgecolor="0.75",
        facecolor="white",
        framealpha=0.92,
        loc="lower right",
        handletextpad=0.45,
        borderpad=0.35,
        labelspacing=0.35,
        scatterpoints=1,
    )
    for lh in leg.legend_handles:
        # Keep legend markers visible even when scatter alpha is low.
        try:
            lh.set_alpha(0.95)
            lh.set_sizes([32])
        except Exception:
            pass

    ax.tick_params(direction="out", length=3.5, width=0.8)

    plt.tight_layout()
    save_figure(fig, "Observed_vs_Fitted_NSE_pooled_scatter")
    plt.close(fig)


# ============================================================
# 5. Optional: seven-panel scatter by timescale
# ============================================================

def plot_timescale_panels(df):
    """Plot observed vs fitted NSE separately for each timescale."""

    vmin, vmax = get_axis_limits(df)

    fig, axes = plt.subplots(2, 4, figsize=(12.0, 6.0), sharex=True, sharey=True)
    axes = axes.ravel()

    for i, tscale in enumerate(TSCALE_ORDER):
        ax = axes[i]
        sub = df[df["tscale"] == tscale].copy()

        if len(sub) == 0:
            ax.set_visible(False)
            continue

        met = calc_metrics(sub)

        ax.scatter(
            sub["observed_NSE"],
            sub["fitted_NSE"],
            s=8,
            alpha=0.30,
            linewidths=0,
            color=TSCALE_COLORS.get(tscale, "0.5"),
            rasterized=True,
        )
        ax.plot([vmin, vmax], [vmin, vmax], ls="--", lw=0.9, color="k")

        ax.set_title(TSCALE_LABELS.get(tscale, tscale))
        ax.set_xlim(vmin, vmax)
        ax.set_ylim(vmin, vmax)
        ax.set_aspect("equal", adjustable="box")

        ax.text(
            0.05,
            0.95,
            rf"$R^2$ = {met['r2']:.2f}\nRMSE = {met['rmse']:.3f}",
            transform=ax.transAxes,
            ha="left", 
            va="top",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.85),
        )

        ax.tick_params(direction="out", length=3.0, width=0.8)

    # Hide the unused 8th panel
    axes[-1].set_visible(False)

    for ax in axes[:4]:
        ax.set_xlabel("")
    for ax in axes[4:]:
        if ax.get_visible():
            ax.set_xlabel("Observed NSE")
    for ax in [axes[0], axes[4]]:
        if ax.get_visible():
            ax.set_ylabel("Fitted NSE")

    plt.tight_layout(w_pad=1.2, h_pad=1.4)
    save_figure(fig, "Observed_vs_Fitted_NSE_by_timescale_panels")
    plt.close(fig)


# ============================================================
# 6. Run
# ============================================================

if __name__ == "__main__":
    fitted_df, coef_df, global_diag = load_inputs()

    plot_pooled_scatter(fitted_df, coef_df=coef_df, global_diag=global_diag)

    # This panel figure is optional but useful for diagnosing whether the response
    # surface performs differently across accumulation scales.
    # plot_timescale_panels(fitted_df)

    print("Done.")



    


# %%
