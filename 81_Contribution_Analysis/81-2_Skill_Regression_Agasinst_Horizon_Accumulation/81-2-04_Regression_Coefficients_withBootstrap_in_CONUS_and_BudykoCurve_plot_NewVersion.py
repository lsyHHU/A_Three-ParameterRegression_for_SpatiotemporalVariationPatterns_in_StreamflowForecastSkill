#%%
import os
import sys

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.ticker as mticker
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

sys.path.append(
    '/home/liusy/MachineLearning_CSGD/CAMELS_LSTM_Q_predict_260601/'
    '81_Contribution_Analysis/81-1_Budyko_Curve'
)
from budyko_curve_plot import plot_budyko_skeleton


# ============================================================
# 0. Global plotting settings
# ============================================================

TITLE_FONTSIZE = 17
COLUMN_TITLE_FONTSIZE = 18
PANEL_LABEL_FONTSIZE = 14
TICK_FONTSIZE = 14
LABEL_FONTSIZE = 14
CBAR_LABEL_FONTSIZE = 14


# ============================================================
# 1. USGS HUC02 boundary
# ============================================================

HUC2_SHP = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '99_Plot/HUC2/USGS_WBD_HUC2_CONUS.shp'
)

huc2_gdf = gpd.read_file(HUC2_SHP)

if huc2_gdf.crs is None:
    huc2_gdf = huc2_gdf.set_crs('EPSG:4326')

huc2_gdf = huc2_gdf.to_crs('EPSG:4326')

huc2_col = 'huc2' if 'huc2' in huc2_gdf.columns else 'HUC2'
huc2_gdf[huc2_col] = huc2_gdf[huc2_col].astype(str).str.zfill(2)
huc2_gdf = huc2_gdf[
    huc2_gdf[huc2_col].isin([f'{i:02d}' for i in range(1, 19)])
].copy()


# ============================================================
# 2. Read and merge data
# ============================================================

# ---- Regression coefficients ----
coefficients_filename = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/'
    '81_Attribution_Analysis/81-2_Skill_Regression_Against_Horizon_Accumulation/'
    '81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv'
)

coef_csv = pd.read_csv(coefficients_filename)
coef_csv['basin_id'] = coef_csv['basin_id'].astype(str).str.zfill(8)
coef_csv = coef_csv[coef_csv['flag'] == 0].copy()

coef_df = coef_csv[
    ['basin_id', 'alpha', 'DecayRate', 'AggregationEffect', 'r2']
].copy()


# ---- Bootstrap robustness ----
bootstrap_summary_filename = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/'
    '81_Attribution_Analysis/81-2_Skill_Regression_Against_Horizon_Accumulation/'
    '81-2-03_Regression_without_Interaction_Effect_Bootstrap_Test/'
    'NSE_response_surface_coefficients_bootstrap_summary_by_basin_1000_no_Interaction.csv'
)

if os.path.exists(bootstrap_summary_filename):
    boot_summary = pd.read_csv(bootstrap_summary_filename)
    boot_summary['basin_id'] = boot_summary['basin_id'].astype(str).str.zfill(8)

    bootstrap_cols = ['basin_id']
    for col in [
        'alpha_ci_excludes_zero',
        'DecayRate_ci_excludes_zero',
        'AggregationEffect_ci_excludes_zero',
        'alpha_sign_consistency',
        'DecayRate_sign_consistency',
        'AggregationEffect_sign_consistency',
    ]:
        if col in boot_summary.columns:
            bootstrap_cols.append(col)

    if 'r2_mean' in boot_summary.columns:
        bootstrap_cols.append('r2_mean')

    boot_summary = boot_summary[bootstrap_cols].copy()
else:
    print(f'Warning: bootstrap summary file not found: {bootstrap_summary_filename}')
    boot_summary = pd.DataFrame({'basin_id': coef_df['basin_id'].values})


# ---- Aridity index ----
camels_clim_txt_filename = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '00_CAMELS_dataset_precessing/camels_attributes_v2.0/camels_clim.txt'
)
camels_clim_txt = pd.read_csv(camels_clim_txt_filename, sep=';')
camels_clim_txt['gauge_id'] = camels_clim_txt['gauge_id'].astype(str).str.zfill(8)

clim_df = camels_clim_txt[
    ['gauge_id', 'aridity']
].rename(columns={'gauge_id': 'basin_id'})


# ---- Runoff ratio ----
camels_hydro_txt_filename = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '00_CAMELS_dataset_precessing/camels_attributes_v2.0/camels_hydro.txt'
)
camels_hydro_txt = pd.read_csv(camels_hydro_txt_filename, sep=';')
camels_hydro_txt['gauge_id'] = camels_hydro_txt['gauge_id'].astype(str).str.zfill(8)

hydro_df = camels_hydro_txt[
    ['gauge_id', 'runoff_ratio']
].rename(columns={'gauge_id': 'basin_id'})


# ---- Basin coordinates ----
camels_topo_txt_filename = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260305/'
    '0000_CAMELS_catchment_attributes/camels_topo.txt'
)
camels_topo_txt = pd.read_csv(camels_topo_txt_filename, sep=';')
camels_topo_txt['gauge_id'] = camels_topo_txt['gauge_id'].astype(str).str.zfill(8)

topo_df = camels_topo_txt[
    ['gauge_id', 'gauge_lat', 'gauge_lon']
].rename(columns={'gauge_id': 'basin_id'})


# ---- Merge ----
plot_df = (
    coef_df
    .merge(clim_df, on='basin_id', how='left')
    .merge(hydro_df, on='basin_id', how='left')
    .merge(topo_df, on='basin_id', how='left')
    .merge(boot_summary, on='basin_id', how='left')
)

plot_df['et_ratio'] = 1.0 - plot_df['runoff_ratio']

plot_df = plot_df.dropna(
    subset=[
        'alpha', 'DecayRate', 'AggregationEffect', 'r2',
        'aridity', 'et_ratio', 'gauge_lat', 'gauge_lon'
    ]
).copy()


# Standardize bootstrap CI columns to bool; missing values are False.
for col in [
    'alpha_ci_excludes_zero',
    'DecayRate_ci_excludes_zero',
    'AggregationEffect_ci_excludes_zero',
]:
    if col not in plot_df.columns:
        plot_df[col] = False
    elif plot_df[col].dtype == bool:
        plot_df[col] = plot_df[col].fillna(False)
    else:
        plot_df[col] = (
            plot_df[col]
            .astype(str)
            .str.lower()
            .isin(['true', '1', 'yes', 'y'])
        )

print(plot_df.head())
print(f'Number of basins used = {len(plot_df)}')


# ============================================================
# 3. Metric settings
# ============================================================

metric_order = ['alpha', 'DecayRate', 'AggregationEffect']

metric_info = {
    'alpha': {
        'title': r'Overall skill level $\alpha$',
        'cmap': 'RdYlBu',
        'vmin': 0.10,
        'vmax': 0.60,
        'label': r'$\alpha$ value',
    },
    'DecayRate': {
        'title': r'Skill-decay parameter $D$',
        'cmap': 'RdYlBu',
        'vmin': 0.05,
        'vmax': 0.15,
        'label': r'$D$ value',
    },
    'AggregationEffect': {
        'title': r'Aggregation-effect parameter $G$',
        'cmap': 'RdYlBu',
        'vmin': 0.05,
        'vmax': 0.10,
        'label': r'$G$ value',
    },
}

# If preferred, replace the fixed ranges above with quantile-based ranges:
# for metric in metric_order:
#     metric_info[metric]['vmin'] = plot_df[metric].quantile(0.02)
#     metric_info[metric]['vmax'] = plot_df[metric].quantile(0.98)


# CONUS extent
lon_min, lon_max = -125, -66
lat_min, lat_max = 24, 50

# Budyko extent
bud_xmin, bud_xmax = 0.0, 3.5
bud_ymin, bud_ymax = 0.0, 1.1


# ============================================================
# 4. R2 -> marker size; Bootstrap CI -> black center marker
# ============================================================

R2_VMIN, R2_VMAX = 0.0, 1.0
R2_SIZE_MIN, R2_SIZE_MAX = 12, 58
R2_LEGEND_VALUES = [0.3, 0.6, 0.9]


def scale_r2_to_size(r2):
    """Map R2 values to matplotlib scatter marker areas."""
    r2 = np.asarray(r2, dtype=float)
    r2_clip = np.clip(r2, R2_VMIN, R2_VMAX)
    return (
        R2_SIZE_MIN
        + (r2_clip - R2_VMIN) / (R2_VMAX - R2_VMIN)
        * (R2_SIZE_MAX - R2_SIZE_MIN)
    )


def scale_inner_dot_size(marker_size):
    """Return the size of the central black robustness marker."""
    marker_size = np.asarray(marker_size, dtype=float)
    return np.maximum(marker_size * 0.01, 6.0)


plot_df['marker_size'] = scale_r2_to_size(plot_df['r2'].values)
plot_df['inner_dot_size'] = scale_inner_dot_size(plot_df['marker_size'].values)


def get_robust_mask(df, metric):
    """Whether the 95% bootstrap CI of a coefficient excludes zero."""
    col = f'{metric}_ci_excludes_zero'
    if col not in df.columns:
        return np.zeros(len(df), dtype=bool)
    return df[col].fillna(False).astype(bool).values


def add_r2_and_robust_legend(ax, metric):
    """Add marker-size and bootstrap-robustness legend to the CONUS panel."""
    handles = []

    for r2_val in R2_LEGEND_VALUES:
        handles.append(
            Line2D(
                [0], [0],
                marker='o',
                linestyle='None',
                markersize=np.sqrt(scale_r2_to_size([r2_val])[0]),
                markerfacecolor='white',
                markeredgecolor='0.25',
                markeredgewidth=0.8,
                label=fr'$R^2$={r2_val:.1f}',
            )
        )

    robust_col = f'{metric}_ci_excludes_zero'
    if robust_col in plot_df.columns:
        handles.append(
            Line2D(
                [0], [0],
                marker='o',
                linestyle='None',
                markerfacecolor='black',
                markeredgecolor='black',
                markersize=4.5,
                label='Significant\n(95% CI)',
            )
        )

    leg = ax.legend(
        handles=handles,
        loc='lower right',
        bbox_to_anchor=(1.00, 0.07),
        bbox_transform=ax.transAxes,
        fontsize=10,
        frameon=False,
        handletextpad=0.35,
        borderpad=0.35,
        labelspacing=0.35,
    )
    leg.set_zorder(10)


# ============================================================
# 5. CONUS map setup
# ============================================================


def setup_conus_map(ax, huc2_gdf=None):
    ax.set_extent(
        [lon_min, lon_max, lat_min, lat_max],
        crs=ccrs.PlateCarree(),
    )

    ax.add_feature(cfeature.LAND, facecolor='#E8E6DF', zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor='#E6F2F7', zorder=0)
    ax.add_feature(
        cfeature.LAKES,
        facecolor='#E6F2F7',
        edgecolor='none',
        zorder=0,
    )

    if huc2_gdf is not None:
        ax.add_geometries(
            huc2_gdf.geometry,
            crs=ccrs.PlateCarree(),
            facecolor='none',
            edgecolor='0.15',
            linewidth=0.8,
            linestyle='-',
            zorder=2,
        )

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=0.4,
        color='0.80',
        alpha=0.8,
        linestyle='--',
        x_inline=False,
        y_inline=False,
    )

    gl.top_labels = False
    gl.right_labels = False
    gl.bottom_labels = True
    gl.left_labels = True

    gl.xlocator = mticker.FixedLocator([-120, -100, -80])
    gl.ylocator = mticker.FixedLocator([25, 30, 35, 40, 45])
    gl.xformatter = LongitudeFormatter()
    gl.yformatter = LatitudeFormatter()

    gl.xlabel_style = {'size': TICK_FONTSIZE, 'rotation': 0}
    gl.ylabel_style = {'size': TICK_FONTSIZE, 'rotation': 0}
    gl.xpadding = 3
    gl.ypadding = 3


# ============================================================
# 6. Plot: 3 rows x 2 columns
#    col 1 = CONUS; col 2 = Budyko
#    rows = alpha, D, G
# ============================================================

map_proj = ccrs.LambertConformal(
    central_longitude=-96,
    central_latitude=39,
)

fig = plt.figure(figsize=(15.0, 17.0))

# The map column is slightly wider because the CONUS map is horizontally elongated.
outer = fig.add_gridspec(
    nrows=3,
    ncols=2,
    width_ratios=[1.28, 1.00],
    height_ratios=[1.0, 1.0, 1.0],
    left=0.065,
    right=0.975,
    bottom=0.055,
    top=0.925,
    wspace=0.16,
    hspace=0.31,
)

axes_map = []
axes_bud = []

for i, metric in enumerate(metric_order):
    info = metric_info[metric]
    cmap = plt.get_cmap(info['cmap'])
    norm = Normalize(vmin=info['vmin'], vmax=info['vmax'])

    marker_sizes = plot_df['marker_size'].values
    robust_mask = get_robust_mask(plot_df, metric)

    # --------------------------------------------------------
    # Left column: CONUS spatial distribution
    # --------------------------------------------------------
    ax_map = fig.add_subplot(outer[i, 0], projection=map_proj)
    setup_conus_map(ax_map, huc2_gdf=huc2_gdf)

    ax_map.scatter(
        plot_df['gauge_lon'],
        plot_df['gauge_lat'],
        c=plot_df[metric],
        cmap=cmap,
        norm=norm,
        s=marker_sizes,
        marker='o',
        edgecolors='0.35',
        linewidths=0.20,
        alpha=0.5,
        transform=ccrs.PlateCarree(),
        zorder=3,
    )

    if robust_mask.any():
        ax_map.scatter(
            plot_df.loc[robust_mask, 'gauge_lon'],
            plot_df.loc[robust_mask, 'gauge_lat'],
            s=plot_df.loc[robust_mask, 'inner_dot_size'].values,
            c='black',
            marker='o',
            edgecolors='none',
            alpha=0.95,
            transform=ccrs.PlateCarree(),
            zorder=4,
        )

    add_r2_and_robust_legend(ax_map, metric)

    ax_map.text(
        0.015,
        0.975,
        f'({chr(97 + 2 * i)})',
        transform=ax_map.transAxes,
        ha='left',
        va='top',
        fontsize=PANEL_LABEL_FONTSIZE,
        fontweight='bold',
        zorder=10,
    )

    # Row title is placed on the left panel only; it identifies the parameter
    # represented by both panels in this row.
    ax_map.set_title(
        info['title'],
        fontsize=TITLE_FONTSIZE,
        loc='left',
        pad=10,
    )

    # --------------------------------------------------------
    # Right column: Budyko space
    # --------------------------------------------------------
    ax_bud = fig.add_subplot(outer[i, 1])
    plot_budyko_skeleton(ax=ax_bud, x_max=bud_xmax)

    ax_bud.scatter(
        plot_df['aridity'],
        plot_df['et_ratio'],
        c=plot_df[metric],
        cmap=cmap,
        norm=norm,
        s=marker_sizes,
        marker='o',
        edgecolors='0.35',
        linewidths=0.20,
        alpha=0.5,
        zorder=3,
    )

    if robust_mask.any():
        ax_bud.scatter(
            plot_df.loc[robust_mask, 'aridity'],
            plot_df.loc[robust_mask, 'et_ratio'],
            s=plot_df.loc[robust_mask, 'inner_dot_size'].values,
            c='black',
            marker='o',
            edgecolors='none',
            alpha=0.95,
            zorder=4,
        )

    ax_bud.set_xlim(bud_xmin, bud_xmax)
    ax_bud.set_ylim(bud_ymin, bud_ymax)
    ax_bud.tick_params(axis='both', labelsize=TICK_FONTSIZE)

    ax_bud.set_title(
        info['title'],
        fontsize=TITLE_FONTSIZE,
        loc='left',
        pad=10,
    )

    ax_bud.text(
        0.015,
        0.975,
        f'({chr(98 + 2 * i)})',
        transform=ax_bud.transAxes,
        ha='left',
        va='top',
        fontsize=PANEL_LABEL_FONTSIZE,
        fontweight='bold',
        zorder=10,
    )

    axes_map.append(ax_map)
    axes_bud.append(ax_bud)

    # --------------------------------------------------------
    # One shared colorbar for the two panels in this row
    # --------------------------------------------------------
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    cb = fig.colorbar(
        sm,
        ax=[ax_map, ax_bud],
        orientation='horizontal',
        fraction=0.035,
        pad=0.15,
        aspect=45,
        extend='both',
    )
    cb.set_label(info['label'], fontsize=CBAR_LABEL_FONTSIZE)
    cb.ax.tick_params(labelsize=TICK_FONTSIZE)


# ============================================================
# 7. Column headings
# ============================================================

# Draw first so that GeoAxes have their final positions.
fig.canvas.draw()

map_pos = axes_map[0].get_position()
bud_pos = axes_bud[0].get_position()

fig.text(
    map_pos.x0 + map_pos.width / 2,
    0.975,
    'CONUS spatial distribution',
    ha='center',
    va='top',
    fontsize=COLUMN_TITLE_FONTSIZE,
)

fig.text(
    bud_pos.x0 + bud_pos.width / 2,
    0.975,
    'Budyko space',
    ha='center',
    va='top',
    fontsize=COLUMN_TITLE_FONTSIZE,
)


# ============================================================
# 8. Save
# ============================================================

savedir = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/'
    '81_Attribution_Analysis/81-2_Skill_Regression_Against_Horizon_Accumulation/'
)
os.makedirs(savedir, exist_ok=True)

savepath = os.path.join(
    savedir,
    '81-2-04_Regression_Coefficients_withBootstrap_CONUS_Budyko_NewVersion.jpg',
)

fig.savefig(savepath, dpi=600, bbox_inches='tight')
plt.show()

print(f'Saved to: {savepath}')

# %%
