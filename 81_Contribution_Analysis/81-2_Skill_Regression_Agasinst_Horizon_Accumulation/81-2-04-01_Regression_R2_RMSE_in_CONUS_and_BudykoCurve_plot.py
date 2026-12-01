#%%
import os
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

import sys
sys.path.append('/home/liusy/MachineLearning_CSGD/CAMELS_LSTM_Q_predict_260601/81_Contribution_Analysis/81-1_Budyko_Curve')
from budyko_curve_plot import plot_budyko_skeleton


TITLE_FONTSIZE = 18
TICK_FONTSIZE = 10
LABEL_FONTSIZE = 11
CBAR_LABEL_FONTSIZE = 12

# ============================================================
# 0. USGS HUC02 Boundary
# ============================================================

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


# ============================================================
# 1. 读取数据
# ============================================================

# ---- 系数文件 ----
coefficients_filename = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-2_Skill_Regression_Against_Horizon_Accumulation/81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv'

coef_csv = pd.read_csv(coefficients_filename)
coef_csv['basin_id'] = coef_csv['basin_id'].astype(str).str.zfill(8)

# 只保留正常流域
coef_csv = coef_csv[coef_csv['flag'] == 0].copy()

coef_df = coef_csv[
    ['basin_id', 'r2', 'rmse']
].copy()


# ---- 干旱指数 aridity ----
camels_clim_txt_filename = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/camels_attributes_v2.0/camels_clim.txt'
camels_clim_txt = pd.read_csv(camels_clim_txt_filename, sep=';')
camels_clim_txt['gauge_id'] = camels_clim_txt['gauge_id'].astype(str).str.zfill(8)

clim_df = camels_clim_txt[
    ['gauge_id', 'aridity']
].rename(columns={'gauge_id': 'basin_id'})


# ---- runoff ratio ----
camels_hydro_txt_filename = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/camels_attributes_v2.0/camels_hydro.txt'
camels_hydro_txt = pd.read_csv(camels_hydro_txt_filename, sep=';')
camels_hydro_txt['gauge_id'] = camels_hydro_txt['gauge_id'].astype(str).str.zfill(8)

hydro_df = camels_hydro_txt[
    ['gauge_id', 'runoff_ratio']
].rename(columns={'gauge_id': 'basin_id'})


# ---- 经纬度 ----
camels_topo_txt_filename = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260305/0000_CAMELS_catchment_attributes/camels_topo.txt'
camels_topo_txt = pd.read_csv(camels_topo_txt_filename, sep=';')
camels_topo_txt['gauge_id'] = camels_topo_txt['gauge_id'].astype(str).str.zfill(8)

# 若你的列名不是 gauge_lat / gauge_lon，请在这里修改
topo_df = camels_topo_txt[
    ['gauge_id', 'gauge_lat', 'gauge_lon']
].rename(columns={'gauge_id': 'basin_id'})


# ---- 合并 ----
plot_df = (
    coef_df
    .merge(clim_df, on='basin_id', how='left')
    .merge(hydro_df, on='basin_id', how='left')
    .merge(topo_df, on='basin_id', how='left')
)

plot_df['et_ratio'] = 1.0 - plot_df['runoff_ratio']

# 去掉缺失值
plot_df = plot_df.dropna(
    subset=['r2', 'rmse', 'aridity', 'et_ratio', 'gauge_lat', 'gauge_lon']
).copy()


print(plot_df.head())
print(f'Number of basins used = {len(plot_df)}')


# ============================================================
# 2. 基本设置
# ============================================================

metric_order = ['r2', 'rmse']

metric_info = {
    'r2': {
        'title': r'Goodness of fit $R^2$',
        # 'cmap': 'OrRd',
        'cmap': 'viridis',
        'vmin': 0.20,
        'vmax': 0.90,
        'label': r'$R^2$ value'
    },
    'rmse': {
        'title': r'Fitting error $RMSE$',
        'cmap': 'viridis',
        'vmin': 0.04,
        'vmax': 0.14,
        'label': r'$RMSE$ value'
    },
}

# 也可以换成分位数范围
# for m in metric_order:
#     metric_info[m]['vmin'] = plot_df[m].quantile(0.02)
#     metric_info[m]['vmax'] = plot_df[m].quantile(0.98)

# CONUS范围
lon_min, lon_max = -125, -66
lat_min, lat_max = 24, 50

# Budyko范围
bud_xmin, bud_xmax = 0.0, 3.5
bud_ymin, bud_ymax = 0.0, 1.1


# ============================================================
# 3. 底图函数
# ============================================================

def setup_conus_map(ax, huc2_gdf=None):
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND, facecolor='#E8E6DF', zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor='#E6F2F7', zorder=0)
    ax.add_feature(cfeature.LAKES, facecolor="#E6F2F7", edgecolor="none", zorder=0)
    # ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='0.35', zorder=1)
    # ax.add_feature(cfeature.BORDERS, linewidth=0.6, edgecolor='0.35', zorder=1)
    # ax.add_feature(cfeature.STATES, linewidth=0.4, edgecolor='0.60', zorder=1)

    # ========================================================
    # Add HUC-2 / USGS Water Resource Region boundaries
    # ========================================================
    if huc2_gdf is not None:
        ax.add_geometries(
            huc2_gdf.geometry,
            crs=ccrs.PlateCarree(),
            facecolor='none',
            edgecolor='0.15',
            linewidth=0.8,
            linestyle='-',
            zorder=3
        )

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=0.4,
        color='0.80',
        alpha=0.8,
        linestyle='--',
        x_inline=False,
        y_inline=False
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
# 4. 画 marginal：细 bins + 平滑曲线
#    bar 颜色 = 该 bin 内指标均值对应的颜色
# ============================================================

def smooth_counts(counts, window=5):
    """简单移动平均平滑"""
    counts = np.asarray(counts, dtype=float)
    if window <= 1:
        return counts
    kernel = np.ones(window) / window
    smoothed = np.convolve(counts, kernel, mode='same')
    return smoothed


def draw_colored_marginal(
    ax, coord, values, edges, cmap, norm, orientation='vertical',
    smooth_window=5, alpha_bar=0.95
):
    """
    orientation:
    - 'vertical'   : 顶部 histogram（x方向分箱，柱子竖着）
    - 'horizontal' : 右侧 histogram（y方向分箱，柱子横着）
    """

    coord = np.asarray(coord)
    values = np.asarray(values)

    nbin = len(edges) - 1
    counts = np.zeros(nbin)
    means = np.full(nbin, np.nan)

    for i in range(nbin):
        if i < nbin - 1:
            mask = (coord >= edges[i]) & (coord < edges[i+1])
        else:
            mask = (coord >= edges[i]) & (coord <= edges[i+1])

        counts[i] = mask.sum()
        if mask.sum() > 0:
            means[i] = np.nanmean(values[mask])

    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)
    colors = [cmap(norm(v)) if np.isfinite(v) else (0.85, 0.85, 0.85, 1.0) for v in means]
    # smooth_y = smooth_counts(counts, window=smooth_window)

    if orientation == 'vertical':
        ax.bar(
            centers, counts, width=widths,
            color=colors, edgecolor='0.40', linewidth=0.25,
            alpha=alpha_bar, align='center'
        )
        # ax.plot(centers, smooth_y, color='black', linewidth=1.2, zorder=3)
        ax.set_xlim(edges[0], edges[-1])
        ax.set_xticks([])
        ax.tick_params(axis='y', labelsize=TICK_FONTSIZE)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    elif orientation == 'horizontal':
        ax.barh(
            centers, counts, height=widths,
            color=colors, edgecolor='0.40', linewidth=0.25,
            alpha=alpha_bar, align='center'
        )
        # ax.plot(smooth_y, centers, color='black', linewidth=1.2, zorder=3)
        ax.set_ylim(edges[0], edges[-1])
        ax.set_yticks([])
        ax.tick_params(axis='x', labelsize=TICK_FONTSIZE)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)


# ============================================================
# 5. 单个 panel 的 axes（主图 + 上侧 + 右侧）
# ============================================================

def make_panel_axes(fig, subspec, projection=None):
    """
    返回：
    - ax_top
    - ax_main
    - ax_right
    """
    gs = subspec.subgridspec(
        2, 2,
        height_ratios=[0.26, 1.00],
        width_ratios=[1.00, 0.24],
        hspace=0.03,
        wspace=0.03
    )

    ax_top = fig.add_subplot(gs[0, 0])

    if projection is None:
        ax_main = fig.add_subplot(gs[1, 0])
    else:
        ax_main = fig.add_subplot(gs[1, 0], projection=projection)

    ax_right = fig.add_subplot(gs[1, 1])

    ax_empty = fig.add_subplot(gs[0, 1])
    ax_empty.axis('off')

    return ax_top, ax_main, ax_right


def align_marginals_to_main(ax_main, ax_top, ax_right, gap=0.004):
    """
    对于 GeoAxes，主图实际绘图区会比 SubplotSpec 小，
    所以需要在 draw 后根据 ax_main 的真实位置重新对齐 marginal axes。
    """
    main_pos = ax_main.get_position()
    top_pos = ax_top.get_position()
    right_pos = ax_right.get_position()

    # 顶部：与主图同宽
    ax_top.set_position([
        main_pos.x0,
        top_pos.y0,
        main_pos.width,
        top_pos.height
    ])

    # 右侧：与主图同高
    ax_right.set_position([
        main_pos.x1 + gap,
        main_pos.y0,
        right_pos.width,
        main_pos.height
    ])


# ============================================================
# 6. 画布与布局
#    第一行更矮，第二行更高
# ============================================================

map_proj = ccrs.LambertConformal(central_longitude=-96, central_latitude=39)

fig = plt.figure(figsize=(14, 9.5))
outer = fig.add_gridspec(
    2, 2,
    height_ratios=[0.82, 1.05],   # 第一行矮一些，第二行高一些
    left=0.04, right=0.98, bottom=0.08, top=0.96,
    wspace=0.20, hspace=0.15
)

axes_dict = {}
mappables = {}


for j, metric in enumerate(metric_order):

    info = metric_info[metric]
    cmap = plt.get_cmap(info['cmap'])
    norm = Normalize(vmin=info['vmin'], vmax=info['vmax'])

    # -------------------------------
    # 第一行：CONUS map
    # -------------------------------
    ax_top_map, ax_map, ax_right_map = make_panel_axes(
        fig, outer[0, j], projection=map_proj
    )

    setup_conus_map(ax_map, huc2_gdf=huc2_gdf)

    sc_map = ax_map.scatter(
        plot_df['gauge_lon'],
        plot_df['gauge_lat'],
        c=plot_df[metric],
        cmap=cmap,
        norm=norm,
        s=30,
        marker='o',
        edgecolors='0.35',
        linewidths=0.20,
        alpha=0.75,
        transform=ccrs.PlateCarree(),
        zorder=3
    )

    ax_map.text(
        0.015, 0.975, f'({chr(97+j)})',
        transform=ax_map.transAxes,
        ha='left',
        va='top',
        fontsize=14,
        fontweight='bold'
    )

    ax_top_map.set_title(
        info['title'],
        fontsize=TITLE_FONTSIZE,
        pad=8
    )

    # marginal for map
    lon_edges = np.linspace(lon_min, lon_max, 26)   # 更细 bins
    lat_edges = np.linspace(lat_min, lat_max, 18)

    draw_colored_marginal(
        ax=ax_top_map,
        coord=plot_df['gauge_lon'].values,
        values=plot_df[metric].values,
        edges=lon_edges,
        cmap=cmap,
        norm=norm,
        orientation='vertical',
        smooth_window=5
    )
    draw_colored_marginal(
        ax=ax_right_map,
        coord=plot_df['gauge_lat'].values,
        values=plot_df[metric].values,
        edges=lat_edges,
        cmap=cmap,
        norm=norm,
        orientation='horizontal',
        smooth_window=5
    )

    ax_top_map.set_ylabel('Count', fontsize=LABEL_FONTSIZE)
    ax_right_map.set_xlabel('Count', fontsize=LABEL_FONTSIZE)

    # -------------------------------
    # 第二行：Budyko
    # -------------------------------
    ax_top_bud, ax_bud, ax_right_bud = make_panel_axes(
        fig, outer[1, j], projection=None
    )

    plot_budyko_skeleton(ax=ax_bud, x_max=3.5)

    sc_bud = ax_bud.scatter(
        plot_df['aridity'],
        plot_df['et_ratio'],
        c=plot_df[metric],
        cmap=cmap,
        norm=norm,
        s=30,
        marker='o',
        edgecolors='0.35',
        linewidths=0.20,
        alpha=0.82,
        zorder=3
    )

    ax_bud.text(
        0.015, 0.975, f'({chr(99+j)})',
        transform=ax_bud.transAxes,
        ha='left',
        va='top',
        fontsize=14,
        fontweight='bold'
    )

    ax_bud.set_xlim(bud_xmin, bud_xmax)
    ax_bud.set_ylim(bud_ymin, bud_ymax)
    ax_bud.tick_params(axis='both', labelsize=TICK_FONTSIZE)

    # marginal for Budyko
    bud_x_edges = np.linspace(bud_xmin, bud_xmax, 24)
    bud_y_edges = np.linspace(bud_ymin, bud_ymax, 20)

    draw_colored_marginal(
        ax=ax_top_bud,
        coord=plot_df['aridity'].values,
        values=plot_df[metric].values,
        edges=bud_x_edges,
        cmap=cmap,
        norm=norm,
        orientation='vertical',
        smooth_window=5
    )
    draw_colored_marginal(
        ax=ax_right_bud,
        coord=plot_df['et_ratio'].values,
        values=plot_df[metric].values,
        edges=bud_y_edges,
        cmap=cmap,
        norm=norm,
        orientation='horizontal',
        smooth_window=5
    )

    ax_top_bud.set_ylabel('Count', fontsize=LABEL_FONTSIZE)
    ax_right_bud.set_xlabel('Count', fontsize=LABEL_FONTSIZE)

    ax_right_bud.set_xticks([50])
    ax_right_bud.set_xticklabels(['50'])

    axes_dict[metric] = {
        'top_map': ax_top_map,
        'map': ax_map,
        'right_map': ax_right_map,
        'top_bud': ax_top_bud,
        'bud': ax_bud,
        'right_bud': ax_right_bud
    }

    mappables[metric] = sc_bud   # 用 budyko 的 scatter 生成 colorbar


# ============================================================
# 7. 关键：draw后对齐 marginal axes
# ============================================================

fig.canvas.draw()

for metric in metric_order:
    align_marginals_to_main(
        ax_main=axes_dict[metric]['map'],
        ax_top=axes_dict[metric]['top_map'],
        ax_right=axes_dict[metric]['right_map'],
        gap=0.004
    )
    align_marginals_to_main(
        ax_main=axes_dict[metric]['bud'],
        ax_top=axes_dict[metric]['top_bud'],
        ax_right=axes_dict[metric]['right_bud'],
        gap=0.004
    )

fig.canvas.draw()


# ============================================================
# 8. 让每列下方 colorbar 与 Budyko 主轴对齐
# ============================================================

for metric in metric_order:
    info = metric_info[metric]
    ax_bud = axes_dict[metric]['bud']
    pos = ax_bud.get_position()

    cax = fig.add_axes([
        pos.x0,
        pos.y0 - 0.08,
        pos.width,
        0.012
    ])

    cb = fig.colorbar(
        mappables[metric],
        cax=cax,
        orientation='horizontal',
        extend='both'
    )
    cb.set_label(info['label'], fontsize=12)
    cb.ax.tick_params(labelsize=LABEL_FONTSIZE)


# ============================================================
# 9. 行标题（可选）
# ============================================================

# fig.text(0.018, 0.76, 'Spatial distribution in CONUS',
#          rotation=90, va='center', ha='center', fontsize=15)

# fig.text(0.018, 0.30, 'Distribution in Budyko space',
#          rotation=90, va='center', ha='center', fontsize=15)


# ============================================================
# 10. 保存
# ============================================================

savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-2_Skill_Regression_Against_Horizon_Accumulation/'
os.makedirs(savedir, exist_ok=True)

savepath = os.path.join(
    savedir,
    '81-2-04-01_Regression_R2_RMSE_in_CONUS_and_BudykoCurve_plot.jpg'
)

fig.savefig(savepath, dpi=300, bbox_inches='tight')
plt.show()

print(f'Saved to: {savepath}')






# %%
