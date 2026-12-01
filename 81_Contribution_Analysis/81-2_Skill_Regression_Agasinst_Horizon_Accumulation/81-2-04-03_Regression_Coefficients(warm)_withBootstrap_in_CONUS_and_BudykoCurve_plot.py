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
coefficients_filename = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-7_Seasonal_Skill_Regression_Against_Horizon_Accumulation/81-7-01_NSE_response_surface_coefficients(no_Interaction)_warm_cold.csv'

coef_csv = pd.read_csv(coefficients_filename)
coef_csv['basin_id'] = coef_csv['basin_id'].astype(str).str.zfill(8)

# 选出暖季数据
coef_csv = coef_csv[coef_csv['season'] == 'warm'].copy()

# 只保留正常流域
coef_csv = coef_csv[coef_csv['flag'] == 0].copy()

coef_df = coef_csv[
    ['basin_id', 'alpha', 'DecayRate', 'AggregationEffect', 'r2']
].copy()


# ---- Bootstrap 稳健性文件 ----
# 该文件来自之前的 bootstrap 曲面拟合脚本：
# NSE_response_surface_coefficients_bootstrap_summary_by_basin_1000_no_Interaction.csv
bootstrap_summary_filename = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-2_Skill_Regression_Against_Horizon_Accumulation/81-2-03_Regression_without_Interaction_Effect_Bootstrap_Test_seasonal/NSE_response_surface_coefficients_bootstrap_summary_by_basin_1000_no_Interaction_seasonal.csv'

if os.path.exists(bootstrap_summary_filename):
    boot_summary = pd.read_csv(bootstrap_summary_filename)
    boot_summary['basin_id'] = boot_summary['basin_id'].astype(str).str.zfill(8)

    # 挑出暖季的数据
    boot_summary = boot_summary[boot_summary['season'] == 'warm'].copy()

    # 每个系数是否通过 95% bootstrap CI 检验：即 95% CI 是否不跨 0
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

    # 如果你想用 bootstrap 平均 R2，也可以保留 r2_mean；当前主图大小默认使用原始拟合 r2。
    if 'r2_mean' in boot_summary.columns:
        bootstrap_cols.append('r2_mean')

    boot_summary = boot_summary[bootstrap_cols].copy()
else:
    print(f'Warning: bootstrap summary file not found: {bootstrap_summary_filename}')
    boot_summary = pd.DataFrame({'basin_id': coef_df['basin_id'].values})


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
    .merge(boot_summary, on='basin_id', how='left')
)

plot_df['et_ratio'] = 1.0 - plot_df['runoff_ratio']

# 去掉缺失值
plot_df = plot_df.dropna(
    subset=['alpha', 'DecayRate', 'AggregationEffect', 'r2',
            'aridity', 'et_ratio', 'gauge_lat', 'gauge_lon']
).copy()


# 将 bootstrap 稳健性列统一转成 bool，缺失值视为 False
for col in ['alpha_ci_excludes_zero', 'DecayRate_ci_excludes_zero', 'AggregationEffect_ci_excludes_zero']:
    if col not in plot_df.columns:
        plot_df[col] = False
    else:
        if plot_df[col].dtype == bool:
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
# 2. 基本设置
# ============================================================

metric_order = ['alpha', 'DecayRate', 'AggregationEffect']

metric_info = {
    'alpha': {
        'title': r'Overall skill level $\alpha$ (warm season)',
        # 'cmap': 'OrRd',
        'cmap': 'viridis',
        'vmin': 0.10,
        'vmax': 0.60,
        'label': r'$\alpha$ value (warm season)'
    },
    'DecayRate': {
        'title': r'Decay rate $D$ (warm season)',
        'cmap': 'viridis',
        'vmin': 0.05,
        'vmax': 0.15,
        'label': r'$D$ value (warm season)'
    },
    'AggregationEffect': {
        'title': r'Aggregation effect $G$ (warm season)',
        'cmap': 'viridis',
        'vmin': 0.05,
        'vmax': 0.10,
        'label': r'$G$ value (warm season)'
    }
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
# 2.1 R2 -> 散点大小；Bootstrap 95% CI -> 外圈标记
# ============================================================

# R2 可能会因为异常拟合出现略小于0或大于1，这里仅用于显示，所以裁剪到[0, 1]
R2_VMIN, R2_VMAX = 0.0, 1.0
R2_SIZE_MIN, R2_SIZE_MAX = 12, 58   # scatter 的 s 是面积，单位 points^2

# legend 中展示的 R2 档位，可以根据你的实际 r2 分布修改
R2_LEGEND_VALUES = [0.3, 0.6, 0.9]

# 稳健性外圈：通过 95% CI 的点会被额外套一个黑色空心圈
ROBUST_EDGE_COLOR = 'black'
ROBUST_LINEWIDTH = 0.95
ROBUST_SIZE_FACTOR = 1.45


def scale_r2_to_size(r2):
    """把 R2 映射到 scatter size。"""
    r2 = np.asarray(r2, dtype=float)
    r2_clip = np.clip(r2, R2_VMIN, R2_VMAX)
    size = R2_SIZE_MIN + (r2_clip - R2_VMIN) / (R2_VMAX - R2_VMIN) * (R2_SIZE_MAX - R2_SIZE_MIN)
    return size


def scale_inner_dot_size(marker_size):
    """
    根据外层圆圈大小，给中心黑点一个更小的尺寸。
    marker_size 是外层散点的 s 参数。
    """
    marker_size = np.asarray(marker_size, dtype=float)
    inner_size = np.maximum(marker_size * 0.01, 6.0)
    return inner_size


plot_df['marker_size'] = scale_r2_to_size(plot_df['r2'].values)
plot_df['inner_dot_size'] = scale_inner_dot_size(plot_df['marker_size'].values)


def get_robust_mask(df, metric):
    """返回某个系数是否通过 95% bootstrap CI 检验。"""
    col = f'{metric}_ci_excludes_zero'
    if col not in df.columns:
        return np.zeros(len(df), dtype=bool)
    return df[col].fillna(False).astype(bool).values


def add_r2_and_robust_legend(ax, metric):
    """在 CONUS map 左下角加入 R2 大小图例和 bootstrap 稳健性图例。"""
    handles = []

    for r2_val in R2_LEGEND_VALUES:
        handles.append(
            Line2D(
                [0], [0],
                marker='o', linestyle='None',
                markersize=np.sqrt(scale_r2_to_size([r2_val])[0]),
                markerfacecolor='white',
                markeredgecolor='0.25',
                markeredgewidth=0.8,
                label=fr'$R^2$={r2_val:.1f}'
            )
        )

    # 只有该 metric 存在 bootstrap CI 信息时，才加入稳健性标记说明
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
                label='95% CI'
            )
        )

    leg = ax.legend(
        handles=handles,
        loc='lower right',
        bbox_to_anchor=(1.0, 0.1),
        bbox_transform=ax.transAxes,
        fontsize=9,
        frameon=False,
        framealpha=0.88,
        facecolor='white',
        edgecolor='0.45',
        handletextpad=0.2,
        borderpad=0.45,
        labelspacing=0.35,
    )
    leg.set_zorder(10)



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

fig = plt.figure(figsize=(19, 9))
outer = fig.add_gridspec(
    2, 3,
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

    # R2 控制散点大小；系数值控制散点颜色
    marker_sizes = plot_df['marker_size'].values
    robust_mask = get_robust_mask(plot_df, metric)

    sc_map = ax_map.scatter(
        plot_df['gauge_lon'],
        plot_df['gauge_lat'],
        c=plot_df[metric],
        cmap=cmap,
        norm=norm,
        s=marker_sizes,
        marker='o',
        edgecolors='0.35',
        linewidths=0.20,
        alpha=0.75,
        transform=ccrs.PlateCarree(),
        zorder=3
    )

    ax_map.text(
        0.015, 0.975, f'({chr(103+j)})',
        transform=ax_map.transAxes,
        ha='left',
        va='top',
        fontsize=14,
        fontweight='bold'
    )

    # Bootstrap稳健性标记：95% CI不跨0的流域叠加黑色空心外圈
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
            zorder=4
        )

    add_r2_and_robust_legend(ax_map, metric)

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

    # Budyko图也使用相同的 R2 大小编码和 bootstrap 稳健性外圈，
    # 这样两行图的视觉语义保持一致。
    sc_bud = ax_bud.scatter(
        plot_df['aridity'],
        plot_df['et_ratio'],
        c=plot_df[metric],
        cmap=cmap,
        norm=norm,
        s=marker_sizes,
        marker='o',
        edgecolors='0.35',
        linewidths=0.20,
        alpha=0.82,
        zorder=3
    )

    ax_bud.text(
        0.015, 0.975, f'({chr(106+j)})',
        transform=ax_bud.transAxes,
        ha='left',
        va='top',
        fontsize=14,
        fontweight='bold'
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
            zorder=4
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
    '81-2-04-03_Regression_Coefficients(warm)_withBootstrap_in_CONUS_and_BudykoCurve_plot.jpg'
)

fig.savefig(savepath, dpi=300, bbox_inches='tight')
plt.show()

print(f'Saved to: {savepath}')


# %%
