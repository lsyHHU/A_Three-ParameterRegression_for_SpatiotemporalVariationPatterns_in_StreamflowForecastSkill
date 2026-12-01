#%%
"""
Combine the four mean-NSE matrices and the corresponding CONUS basin maps
into one 4-row x 2-column figure.

Layout
------
Rows: four high-aggregation basin classes
Left column: mean NSE matrix across forecast day and accumulation timescale
Right column: spatial distribution of basins in the corresponding class

The function ``align_map_axes_to_matrix_axes`` explicitly matches the top and
bottom boundaries of every Cartopy GeoAxes to its paired matrix Axes while
preserving the map's undistorted Lambert Conformal aspect ratio.
"""

import os
import warnings

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter


# =============================================================================
# 1. Paths and plotting configuration
# =============================================================================
COEF_FILE = (
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "99_Results/81_Attribution_Analysis/"
    "81-2_Skill_Regression_Against_Horizon_Accumulation/"
    "81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv"
)

BASIN_COORD_FILE = (
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "00_CAMELS_dataset_precessing/guage_coords.csv"
)

NSE_DIR = (
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "99_Results/91-1_Verification_runoff/"
    "ECMWF_S2S_emosfcst_CAMELS"
)

SAVE_DIR = (
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/"
    "99_Results/81_Attribution_Analysis/"
    "81-4_Skill_Regression_Basin_Cluset_Skill_Display"
)

SAVE_NAME = "81-4-03_HighAggregation_BasinCluster_4Types_NSE_CONUS_4x2_v2.jpg"

FIGSIZE = (22.0, 18.0)
GRID_WIDTH_RATIOS = (1.62, 1.00)

# CONUS map extent
LON_MIN, LON_MAX = -125, -66
LAT_MIN, LAT_MAX = 24, 50
MAP_PROJECTION = ccrs.LambertConformal(
    central_longitude=-96,
    central_latitude=39,
)

# Mean-NSE color mapping
NSE_CMAP = plt.cm.RdYlBu
NSE_NORM = mpl.colors.Normalize(vmin=0.0, vmax=0.7)

# Colors used only for basin locations on the maps
# CLASS_COLORS = ["#B42B22", "#315A89", "#0E8585", "#996E2E"]
CLASS_COLORS = plt.cm.viridis(np.linspace(0.15, 0.85, 4))


# =============================================================================
# 2. Lead/accumulation definitions
# =============================================================================
TSCALES = [
    "daily",
    "3days",
    "5days",
    "weekly",
    "biweekly",
    "3weeks",
    "4weeks",
]

LEAD_NAMES = {
    "daily": "30lead",
    "3days": "10lead",
    "5days": "6lead",
    "weekly": "4lead",
    "biweekly": "2lead",
    "3weeks": "1lead",
    "4weeks": "1lead",
}

LEAD_RANGES = {
    "daily": [(i, i) for i in range(1, 31)],
    "3days": [
        (1, 3), (4, 6), (7, 9), (10, 12), (13, 15),
        (16, 18), (19, 21), (22, 24), (25, 27), (28, 30),
    ],
    "5days": [(1, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30)],
    "weekly": [(1, 7), (8, 14), (15, 21), (22, 28)],
    "biweekly": [(1, 14), (15, 28)],
    "3weeks": [(1, 21)],
    "4weeks": [(1, 28)],
}

DISPLAY_LABELS = {
    "daily": "Daily",
    "3days": "3-day",
    "5days": "5-day",
    "weekly": "Weekly",
    "biweekly": "Biweekly",
    "3weeks": "3-week",
    "4weeks": "4-week",
}

CLASS_NAMES = [
    "High Alpha + High Decay + High Aggregation",
    "High Alpha + Low Decay + High Aggregation",
    "Low Alpha + High Decay + High Aggregation",
    "Low Alpha + Low Decay + High Aggregation",
]

CLASS_TITLES = [
    r"Class: high $\alpha$, high $D$, high $G$",
    r"Class: high $\alpha$, low $D$, high $G$",
    r"Class: low $\alpha$, high $D$, high $G$",
    r"Class: low $\alpha$, low $D$, high $G$",
]


# =============================================================================
# 3. Data preparation
# =============================================================================
def normalize_basin_ids(values) -> np.ndarray:
    """Convert basin identifiers to zero-padded 8-character strings."""
    return np.asarray([str(value).zfill(8) for value in values], dtype=object)


def load_base_data():
    """Read coefficients and basin coordinates, then define four classes."""
    coef_csv = pd.read_csv(COEF_FILE)
    coef_csv["basin_id"] = normalize_basin_ids(coef_csv["basin_id"].values)
    coef_csv = coef_csv.loc[coef_csv["flag"] == 0].copy()

    coef_df = coef_csv[
        ["basin_id", "alpha", "DecayRate", "AggregationEffect"]
    ].copy()

    coord_df = pd.read_csv(BASIN_COORD_FILE)
    coord_df["gauge_id"] = normalize_basin_ids(coord_df["gauge_id"].values)
    coord_df = coord_df.rename(columns={"gauge_id": "basin_id"})

    required_coord_cols = {"basin_id", "gauge_lon", "gauge_lat"}
    missing_cols = required_coord_cols.difference(coord_df.columns)
    if missing_cols:
        raise KeyError(
            "The basin-coordinate file is missing required columns: "
            f"{sorted(missing_cols)}"
        )

    alpha_q50 = coef_df["alpha"].median()
    decay_q50 = coef_df["DecayRate"].median()
    agg_q50 = coef_df["AggregationEffect"].median()

    class_masks = [
        (
            (coef_df["alpha"] > alpha_q50)
            & (coef_df["DecayRate"] > decay_q50)
            & (coef_df["AggregationEffect"] > agg_q50)
        ),
        (
            (coef_df["alpha"] > alpha_q50)
            & (coef_df["DecayRate"] <= decay_q50)
            & (coef_df["AggregationEffect"] > agg_q50)
        ),
        (
            (coef_df["alpha"] <= alpha_q50)
            & (coef_df["DecayRate"] > decay_q50)
            & (coef_df["AggregationEffect"] > agg_q50)
        ),
        (
            (coef_df["alpha"] <= alpha_q50)
            & (coef_df["DecayRate"] <= decay_q50)
            & (coef_df["AggregationEffect"] > agg_q50)
        ),
    ]

    plot_df = coef_df.merge(coord_df, on="basin_id", how="left")

    class_records = []
    for class_name, class_title, mask, class_color in zip(
        CLASS_NAMES, CLASS_TITLES, class_masks, CLASS_COLORS
    ):
        selected_ids = coef_df.loc[mask, "basin_id"].to_numpy()
        selected_map_df = plot_df.loc[
            plot_df["basin_id"].isin(selected_ids)
        ].copy()

        missing_coords = selected_map_df[["gauge_lon", "gauge_lat"]].isna().any(axis=1)
        if missing_coords.any():
            warnings.warn(
                f"{missing_coords.sum()} basin(s) in '{class_name}' have missing "
                "coordinates and will not be plotted on the map.",
                RuntimeWarning,
            )
            selected_map_df = selected_map_df.loc[~missing_coords].copy()

        class_records.append(
            {
                "name": class_name,
                "title": class_title,
                "color": class_color,
                "basin_ids": selected_ids,
                "n": len(selected_ids),
                "map_df": selected_map_df,
                "nse": {},
            }
        )

    return class_records


def load_class_mean_nse(class_records):
    """
    Read each timescale file only once and calculate class-mean NSE.
    """
    for timescale in TSCALES:
        lead_name = LEAD_NAMES[timescale]
        filename = (
            f"ECMWFemosfcst_CAMELS_nse_{timescale}_{lead_name}_"
            "totalQ(mm)_2010-2013.nc"
        )
        filepath = os.path.join(NSE_DIR, filename)

        nse_da = xr.open_dataarray(filepath)
        try:
            if "year" in nse_da.dims or "year" in nse_da.coords:
                nse_da = nse_da.sel(year="AllYears")

            nse_da = nse_da.assign_coords(
                basin_id=normalize_basin_ids(nse_da["basin_id"].values)
            )
            available_ids = set(nse_da["basin_id"].values.tolist())

            for record in class_records:
                valid_ids = [
                    basin_id
                    for basin_id in record["basin_ids"]
                    if basin_id in available_ids
                ]

                if not valid_ids:
                    n_expected = len(LEAD_RANGES[timescale])
                    record["nse"][timescale] = np.full(n_expected, np.nan)
                    continue

                class_mean = (
                    nse_da.sel(basin_id=valid_ids)
                    .mean(dim="basin_id", skipna=True)
                    .squeeze(drop=True)
                )
                values = np.asarray(class_mean.values, dtype=float).ravel()

                n_expected = len(LEAD_RANGES[timescale])
                if values.size != n_expected:
                    raise ValueError(
                        f"Unexpected number of leads for {timescale}: "
                        f"expected {n_expected}, got {values.size}."
                    )

                record["nse"][timescale] = values
        finally:
            nse_da.close()


# =============================================================================
# 4. Plotting functions
# =============================================================================
def plot_nse_matrix(ax, metric_dict):
    """Plot one lead-timescale mean-NSE matrix."""
    bar_height = 0.72
    y_positions = np.arange(len(TSCALES))[::-1]
    y_map = dict(zip(TSCALES, y_positions))

    for timescale in TSCALES:
        y = y_map[timescale]
        ranges = LEAD_RANGES[timescale]
        nse_values = np.asarray(metric_dict[timescale], dtype=float).ravel()

        for (start_day, end_day), nse in zip(ranges, nse_values):
            width = end_day - start_day + 1

            if np.isfinite(nse):
                facecolor = NSE_CMAP(NSE_NORM(nse))
                text = f"{nse:.2f}"
            else:
                facecolor = "lightgray"
                text = ""

            rect = patches.Rectangle(
                (start_day - 0.5, y - bar_height / 2),
                width,
                bar_height,
                facecolor=facecolor,
                edgecolor="black",
                linewidth=0.55,
                alpha=0.82,
            )
            ax.add_patch(rect)

            ax.text(
                (start_day + end_day) / 2,
                y,
                text,
                ha="center",
                va="center",
                fontsize=7.7,
                clip_on=True,
            )

    ax.set_xlim(0.5, 30.5)
    ax.set_ylim(-0.8, len(TSCALES) - 0.2)

    for day in [7, 14, 21, 28]:
        ax.axvline(
            day + 0.5,
            color="0.55",
            linestyle="--",
            linewidth=0.55,
            alpha=0.55,
            zorder=0,
        )

    ax.set_yticks([y_map[timescale] for timescale in TSCALES])
    ax.set_yticklabels(
        [DISPLAY_LABELS[timescale] for timescale in TSCALES],
        fontsize=11,
    )
    ax.set_xticks([1, 7, 14, 21, 28])
    ax.tick_params(axis="x", labelsize=11)
    ax.tick_params(axis="y", pad=2)

    ax.set_xlabel("Forecast day", fontsize=12)
    ax.set_ylabel("Aggregation scale", fontsize=12)

    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("0.25")


def setup_conus_map(ax):
    """Configure one Lambert Conformal CONUS map."""
    ax.set_extent(
        [LON_MIN, LON_MAX, LAT_MIN, LAT_MAX],
        crs=ccrs.PlateCarree(),
    )
    
    # USGS HUC02 Boundary
    # HUC-2 shp 文件路径
    HUC2_SHP = "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Plot/HUC2/USGS_WBD_HUC2_CONUS.shp"
    huc2_gdf = gpd.read_file(HUC2_SHP)
    # 如果没有 CRS，但你确定它是经纬度坐标，则手动指定
    if huc2_gdf.crs is None:
        huc2_gdf = huc2_gdf.set_crs("EPSG:4326")
    # 统一转为经纬度坐标，便于 Cartopy 用 PlateCarree 投影绘制
    huc2_gdf = huc2_gdf.to_crs("EPSG:4326")
    # 如果字段名是 HUC2 / huc2，保留 CONUS 01–18
    huc2_col = "huc2" if "huc2" in huc2_gdf.columns else "HUC2"
    huc2_gdf[huc2_col] = huc2_gdf[huc2_col].astype(str).str.zfill(2)
    huc2_gdf = huc2_gdf[huc2_gdf[huc2_col].isin([f"{i:02d}" for i in range(1, 19)])].copy()

    ax.add_feature(cfeature.LAND, facecolor='#E8E6DF', zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor='#E6F2F7', zorder=0)
    ax.add_feature(cfeature.LAKES, facecolor="#E6F2F7", edgecolor="none", zorder=0)

    # Add HUC-2 / USGS Water Resource Region boundaries
    ax.add_geometries(
        huc2_gdf.geometry,
        crs=ccrs.PlateCarree(),
        facecolor='none',
        edgecolor='0.15',
        linewidth=0.8,
        linestyle='-',
        zorder=3
    )

    gridliner = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=0.35,
        color="0.80",
        alpha=0.80,
        linestyle="--",
        x_inline=False,
        y_inline=False,
    )
    gridliner.top_labels = False
    gridliner.right_labels = False
    gridliner.bottom_labels = True
    gridliner.left_labels = True

    gridliner.xlocator = mticker.FixedLocator([-120, -100, -80])
    gridliner.ylocator = mticker.FixedLocator([25, 30, 35, 40, 45])
    gridliner.xformatter = LongitudeFormatter()
    gridliner.yformatter = LatitudeFormatter()
    gridliner.xlabel_style = {"size": 9, "rotation": 0}
    gridliner.ylabel_style = {"size": 9, "rotation": 0}
    gridliner.xpadding = 3
    gridliner.ypadding = 3

    ax.spines["geo"].set_linewidth(0.8)
    ax.spines["geo"].set_edgecolor("0.25")


def plot_class_map(ax, selected_df, color):
    """Plot basin locations for one class."""
    setup_conus_map(ax)
    ax.scatter(
        selected_df["gauge_lon"],
        selected_df["gauge_lat"],
        c=color,
        s=36,
        marker="o",
        edgecolors="black",
        linewidths=0.35,
        alpha=0.9,
        transform=ccrs.PlateCarree(),
        zorder=3,
    )


def align_map_axes_to_matrix_axes(fig, grid, matrix_axes, map_axes):
    """
    Match every map Axes vertically to the paired matrix Axes.
    """
    fig.canvas.draw()

    fig_width = fig.get_figwidth()
    fig_height = fig.get_figheight()

    for row, (matrix_ax, map_ax) in enumerate(zip(matrix_axes, map_axes)):
        matrix_pos = matrix_ax.get_position()
        map_slot = grid[row, 1].get_position(fig)

        xlim = map_ax.get_xlim()
        ylim = map_ax.get_ylim()
        projected_aspect = abs((xlim[1] - xlim[0]) / (ylim[1] - ylim[0]))

        target_height = matrix_pos.height
        target_width = (
            target_height
            * (fig_height / fig_width)
            * projected_aspect
        )

        if target_width > map_slot.width:
            raise RuntimeError(
                "The right GridSpec column is too narrow to align the map "
                "vertically without distorting it. Increase FIGSIZE[0], "
                "increase GRID_WIDTH_RATIOS[1], or reduce the row height."
            )

        new_left = map_slot.x0 + (map_slot.width - target_width) / 2
        map_ax.set_position(
            [new_left, matrix_pos.y0, target_width, target_height]
        )
        map_ax.set_anchor("C")

    fig.canvas.draw()
    tolerance = 2.0e-4
    for row, (matrix_ax, map_ax) in enumerate(zip(matrix_axes, map_axes), start=1):
        matrix_pos = matrix_ax.get_position()
        map_pos = map_ax.get_position()
        y0_error = abs(matrix_pos.y0 - map_pos.y0)
        y1_error = abs(matrix_pos.y1 - map_pos.y1)
        if max(y0_error, y1_error) > tolerance:
            warnings.warn(
                f"Row {row} vertical alignment error is larger than expected: "
                f"bottom={y0_error:.3e}, top={y1_error:.3e}.",
                RuntimeWarning,
            )


def set_panel_titles(matrix_ax, map_ax, record):
    """Set the same title for the matrix and map in one row."""
    title_text = f"{record['title']} (n={record['n']})"

    matrix_ax.set_title(
        title_text + "\nMean NSE structure",
        fontsize=15,
        fontweight="normal",
        pad=5,
    )
    map_ax.set_title(
        title_text + "\nCatchment spatial distribution",
        fontsize=15,
        fontweight="normal",
        pad=5,
    )


def add_panel_labels(matrix_axes, map_axes):
    """Add panel labels (a)-(h) inside the upper-left corner of each panel."""
    panel_letters = list("abcdefgh")
    k = 0
    for matrix_ax, map_ax in zip(matrix_axes, map_axes):
        matrix_ax.text(
            0.008,
            1.08,
            f"({panel_letters[k]})",
            transform=matrix_ax.transAxes,
            ha="left",
            va="top",
            fontsize=15,
            fontweight="bold",
            zorder=10,
        )
        k += 1

        map_ax.text(
            0.012,
            1.08,
            f"({panel_letters[k]})",
            transform=map_ax.transAxes,
            ha="left",
            va="top",
            fontsize=15,
            fontweight="bold",
            zorder=10,
        )
        k += 1


def add_interpanel_colorbars(fig, matrix_axes, map_axes):
    """
    Add one vertical NSE colorbar for each row.

    Each colorbar is placed in the gap between the matrix panel and the map
    panel so that it visually belongs to the left NSE barplot while remaining
    separated from the map.
    """
    scalar_mappable = mpl.cm.ScalarMappable(cmap=NSE_CMAP, norm=NSE_NORM)
    scalar_mappable.set_array([])

    for matrix_ax, map_ax in zip(matrix_axes, map_axes):
        matrix_pos = matrix_ax.get_position()
        map_pos = map_ax.get_position()

        gap = map_pos.x0 - matrix_pos.x1
        if gap <= 0:
            warnings.warn(
                "No horizontal gap is available between the matrix and map axes. "
                "The colorbar may overlap with a panel.",
                RuntimeWarning,
            )
            gap = max(gap, 0.006)

        cbar_width = min(0.010, gap * 0.20)
        cbar_height = matrix_pos.height * 0.82
        cbar_left = matrix_pos.x1 + (gap - cbar_width) / 2 - 0.02
        cbar_bottom = matrix_pos.y0 + (matrix_pos.height - cbar_height) / 2

        cax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])
        cbar = fig.colorbar(
            scalar_mappable,
            cax=cax,
            orientation="vertical",
            extend="both",
        )
        cbar.set_label("NSE", fontsize=11)
        cbar.ax.tick_params(labelsize=9)


# =============================================================================
# 5. Main program
# =============================================================================
def main():
    class_records = load_base_data()
    load_class_mean_nse(class_records)

    fig = plt.figure(figsize=FIGSIZE)
    grid = fig.add_gridspec(
        nrows=4,
        ncols=2,
        width_ratios=GRID_WIDTH_RATIOS,
        height_ratios=[1, 1, 1, 1],
        left=0.065,
        right=0.935,
        bottom=0.045,
        top=0.965,
        wspace=0.13,
        hspace=0.35,
    )

    matrix_axes = []
    map_axes = []

    for row, record in enumerate(class_records):
        matrix_ax = fig.add_subplot(grid[row, 0])
        map_ax = fig.add_subplot(grid[row, 1], projection=MAP_PROJECTION)

        plot_nse_matrix(matrix_ax, record["nse"])
        plot_class_map(map_ax, record["map_df"], record["color"])
        set_panel_titles(matrix_ax, map_ax, record)

        matrix_axes.append(matrix_ax)
        map_axes.append(map_ax)

    align_map_axes_to_matrix_axes(
        fig=fig,
        grid=grid,
        matrix_axes=matrix_axes,
        map_axes=map_axes,
    )

    add_interpanel_colorbars(fig, matrix_axes, map_axes)
    add_panel_labels(matrix_axes, map_axes)

    os.makedirs(SAVE_DIR, exist_ok=True)
    save_path = os.path.join(SAVE_DIR, SAVE_NAME)
    fig.savefig(
        save_path,
        dpi=600,
        facecolor="white",
        bbox_inches="tight",
    )

    plt.show()
    print(f"Figure saved to:\n{save_path}")


if __name__ == "__main__":
    main()






# %%
