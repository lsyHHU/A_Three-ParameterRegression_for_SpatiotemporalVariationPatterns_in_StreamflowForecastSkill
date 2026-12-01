#%%
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import matplotlib.ticker as mticker
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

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
# 1. 文件路径
# ============================================================

coef_season_path = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '99_Results/81_Attribution_Analysis/81-7_Seasonal_Skill_Regression_Against_Horizon_Accumulation_(NewBasinType)/'
    '81-7-01_NSE_response_surface_coefficients(no_Interaction)_warm_cold.csv'
)

coef_delta_path = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '99_Results/81_Attribution_Analysis/81-7_Seasonal_Skill_Regression_Against_Horizon_Accumulation_(NewBasinType)/'
    '81-7-01_NSE_response_surface_coefficients(no_Interaction)_warm_minus_cold.csv'
)

gauge_csv = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/guage_coords.csv'

savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-7_Seasonal_Skill_Regression_Against_Horizon_Accumulation_(NewBasinType)/'
os.makedirs(savedir, exist_ok=True)


# ============================================================
# 2. 读取数据
# ============================================================

coef_season = pd.read_csv(coef_season_path)
coef_delta = pd.read_csv(coef_delta_path)
gauge_df = pd.read_csv(gauge_csv)

coef_season['basin_id'] = coef_season['basin_id'].astype(str).str.zfill(8)
coef_delta['basin_id'] = coef_delta['basin_id'].astype(str).str.zfill(8)
gauge_df['gauge_id'] = gauge_df['gauge_id'].astype(str).str.zfill(8)

# 仅保留正常流域
if 'flag' in coef_season.columns:
    coef_season = coef_season[coef_season['flag'] == 0].copy()

if 'flag' in coef_delta.columns:
    coef_delta = coef_delta[coef_delta['flag'] == 0].copy()

# 仅保留 snow dry wet
coef_season = coef_season[coef_season['climate_type'].isin(['snow', 'dry', 'wet'])].copy()
coef_delta = coef_delta[coef_delta['climate_type'].isin(['snow', 'dry', 'wet'])].copy()

# 合并经纬度
# 请根据 guage_coords.csv 的列名确认是 gage_lat / gage_lon 还是 lat / lon
possible_lat_cols = ['gauge_lat', 'gauge_latitude', 'lat']
possible_lon_cols = ['gauge_lon', 'gauge_longitude', 'lon']

lat_col = None
lon_col = None

for c in possible_lat_cols:
    if c in gauge_df.columns:
        lat_col = c
        break

for c in possible_lon_cols:
    if c in gauge_df.columns:
        lon_col = c
        break

if lat_col is None or lon_col is None:
    raise ValueError(f'在 guage_coords.csv 中找不到经纬度列，请检查列名：{gauge_df.columns.tolist()}')

gauge_df = gauge_df[['gauge_id', lon_col, lat_col]].rename(columns={'gauge_id': 'basin_id',
                                                                    lon_col: 'lon',
                                                                    lat_col: 'lat'})

coef_delta = coef_delta.merge(gauge_df, on='basin_id', how='left')


# ============================================================
# 3. 一些绘图参数
# ============================================================

season_order = ['warm', 'cold']
climate_type_order = ['snow', 'dry', 'wet']

# 第一行 boxplot 使用的颜色
box_colors = {
    'snow': '#C72228',
    'dry': '#F98F34',
    'wet': '#0C4E9B'
}

# 第二行 map 使用的 marker
marker_dict = {
    'snow': '^',   # 三角形
    'dry': 'o',    # 圆形
    'wet': 's'    # 方形
}

# 你想展示的三个系数
coef_info_top = {
    'alpha': {
        'label': 'Alpha',
        'ylabel': 'Alpha'
    },
    'DecayRate': {
        'label': 'Decay rate',
        'ylabel': 'Decay rate'
    },
    'AggregationEffect': {
        'label': 'Aggregation effect',
        'ylabel': 'Aggregation effect'
    }
}

coef_info_bottom = {
    'delta_alpha_warm_minus_cold': {
        'label': r'$\Delta$' + 'Alpha (warm - cold)',
        'title': r'$\Delta$' + 'Alpha'
    },
    'delta_DecayRate_warm_minus_cold': {
        'label': r'$\Delta$' + 'Decay rate (warm - cold)',
        'title': r'$\Delta$' + 'Decay rate',
    },
    'delta_AggregationEffect_warm_minus_cold': {
        'label': r'$\Delta$' + 'Aggregation effect (warm - cold)',
        'title': r'$\Delta$' + 'Aggregation effect',
    }
}


# ============================================================
# 4. 工具函数
# ============================================================

def setup_conus_map(ax, huc2_gdf=None):
    # CONUS范围
    lon_min, lon_max = -125, -66
    lat_min, lat_max = 24, 50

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

    gl.xlabel_style = {'size': 12, 'rotation': 0}
    gl.ylabel_style = {'size': 12, 'rotation': 0}

    gl.xpadding = 3
    gl.ypadding = 3


def grouped_boxplot(ax, df, ycol, title, ylabel):
    """
    分组 boxplot:
    x轴两组 season = warm/cold
    每组下两个 box = snow/rain
    legend 放在每个子图内部
    """
    season_centers = [1, 2]
    offset = 0.18
    width = 0.15

    positions = {
        ('warm', 'snow'): season_centers[0] - offset,
        ('warm', 'dry'): season_centers[0],
        ('warm', 'wet'): season_centers[0] + offset,
        ('cold', 'snow'): season_centers[1] - offset,
        ('cold', 'dry'): season_centers[1],
        ('cold', 'wet'): season_centers[1] + offset,
    }

    for season in season_order:
        for btype in climate_type_order:
            vals = df.loc[
                (df['season'] == season) &
                (df['climate_type'] == btype),
                ycol
            ].dropna().values

            if len(vals) == 0:
                continue

            bp = ax.boxplot(
                vals,
                positions=[positions[(season, btype)]],
                widths=width,
                patch_artist=True,
                showfliers=True,
                whis=[5, 95]
            )

            for patch in bp['boxes']:
                patch.set_facecolor(box_colors[btype])
                patch.set_edgecolor('black')
                patch.set_linewidth(0.9)

            for median in bp['medians']:
                median.set_color('black')
                median.set_linewidth(1.2)

            for whisker in bp['whiskers']:
                whisker.set_color('black')
                whisker.set_linewidth(0.9)

            for cap in bp['caps']:
                cap.set_color('black')
                cap.set_linewidth(0.9)

    ax.set_xlim(0.5, 2.5)
    ax.set_xticks(season_centers)
    ax.set_xticklabels(['Warm', 'Cold'])
    ax.set_ylabel(ylabel, fontsize=12)
    ax.tick_params(labelsize=12)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=8)
    ax.grid(axis='y', linestyle='--', alpha=0.35, linewidth=0.7)

    # 保持边框清晰
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    # legend 放在每个 boxplot 子图中
    legend_elements = [
        mpl.patches.Patch(
            facecolor=box_colors['snow'],
            edgecolor='black',
            label='Snow'
        ),
        mpl.patches.Patch(
            facecolor=box_colors['dry'],
            edgecolor='black',
            label='Dry'
        ),
        mpl.patches.Patch(
            facecolor=box_colors['wet'],
            edgecolor='black',
            label='Wet'
        )
    ]

    ax.legend(
        handles=legend_elements,
        loc='upper right',
        frameon=True,
        framealpha=0.85,
        fontsize=9,
        handlelength=1.2,
        handletextpad=0.4,
        borderpad=0.35
    )


def plot_delta_map(ax, df, value_col, title, cbar_label):
    """
    绘制 warm-cold 差值 CONUS 分布图。

    当前版本适用于：
    projection = ccrs.LambertConformal(
        central_longitude=-96,
        central_latitude=39
    )

    - snow/rain 使用不同 marker
    - 颜色表示 warm-cold 差值
    - colorbar 放在每个 map 子图下方
    - marker legend 放在每个 map 子图内部
    """
    setup_conus_map(ax, huc2_gdf=huc2_gdf)

    vals = df[value_col].values
    vals = vals[np.isfinite(vals)]

    if len(vals) == 0:
        raise ValueError(f'{value_col} 没有有效值，无法绘图。')

    vmax = np.nanpercentile(np.abs(vals), 95)

    if vmax == 0 or not np.isfinite(vmax):
        vmax = np.nanmax(np.abs(vals))

    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    cmap = plt.cm.RdBu_r

    sc_for_cbar = None

    for btype in climate_type_order:
        sub = df[
            (df['climate_type'] == btype) &
            np.isfinite(df[value_col]) &
            np.isfinite(df['lon']) &
            np.isfinite(df['lat'])
        ].copy()

        if len(sub) == 0:
            continue

        sc = ax.scatter(
            sub['lon'],
            sub['lat'],
            c=sub[value_col],
            cmap=cmap,
            norm=norm,
            s=20,
            marker=marker_dict[btype],
            edgecolors='black',
            linewidths=0.25,
            alpha=0.95,
            transform=ccrs.PlateCarree(),     # 关键：流域坐标仍然是经纬度
            zorder=3
        )

        if sc_for_cbar is None:
            sc_for_cbar = sc

    ax.set_title(title, fontsize=13, fontweight='bold', pad=8)

    # -----------------------------
    # map legend 放到每个子图内部
    # -----------------------------
    marker_legend = [
        Line2D(
            [0], [0],
            marker=marker_dict['snow'],
            color='w',
            markerfacecolor='lightgray',
            markeredgecolor='black',
            markersize=7,
            linestyle='None',
            label='Snow'
        ),
        Line2D(
            [0], [0],
            marker=marker_dict['dry'],
            color='w',
            markerfacecolor='lightgray',
            markeredgecolor='black',
            markersize=7,
            linestyle='None',
            label='Dry'
        ),
        Line2D(
            [0], [0],
            marker=marker_dict['wet'],
            color='w',
            markerfacecolor='lightgray',
            markeredgecolor='black',
            markersize=7,
            linestyle='None',
            label='Wet'
        )
    ]

    ax.legend(
        handles=marker_legend,
        loc='lower right',
        frameon=True,
        framealpha=0.85,
        fontsize=9,
        handlelength=1.0,
        handletextpad=0.35,
        borderpad=0.35
    )

    # -----------------------------
    # colorbar 放在每个 map 子图下方
    # 不使用 plt.colorbar(..., ax=ax)，避免压缩 map axes
    # -----------------------------
    cax = inset_axes(
        ax,
        width='85%',
        height='5%',
        loc='lower center',
        bbox_to_anchor=(0.0, -0.18, 1.0, 1.0),
        bbox_transform=ax.transAxes,
        borderpad=0
    )

    cbar = plt.colorbar(
        sc_for_cbar,
        cax=cax,
        orientation='horizontal',
        extend='both'
    )

    cbar.set_label(cbar_label, fontsize=12, labelpad=2)
    cbar.ax.tick_params(labelsize=12, length=2, pad=1)

    return sc_for_cbar


# ============================================================
# 5. 开始绘图
# ============================================================

fig = plt.figure(figsize=(16, 7.5))

gs = fig.add_gridspec(
    2, 3,
    height_ratios=[1.2, 1.0],
    left=0.055,
    right=0.98,
    bottom=0.07,
    top=0.925,
    hspace=0.2,
    wspace=0.25
)

# ---------- 第一行：boxplot ----------
top_keys = ['alpha', 'DecayRate', 'AggregationEffect']
top_keys = ['alpha', 'DecayRate', 'AggregationEffect']

for i, key in enumerate(top_keys):
    ax = fig.add_subplot(gs[0, i])

    grouped_boxplot(
        ax=ax,
        df=coef_season,
        ycol=key,
        title=coef_info_top[key]['label'],
        ylabel=coef_info_top[key]['ylabel']
    )

    ax.text(
        0.015, 0.975, f'({chr(97+i)})',
        transform=ax.transAxes,
        ha='left',
        va='top',
        fontsize=14,
        fontweight='bold'
    )

# ---------- 第二行：Lambert Conformal CONUS maps ----------
bottom_keys = [
    'delta_alpha_warm_minus_cold',
    'delta_DecayRate_warm_minus_cold',
    'delta_AggregationEffect_warm_minus_cold'
]

for i, key in enumerate(bottom_keys):
    ax = fig.add_subplot(
        gs[1, i],
        projection=ccrs.LambertConformal(central_longitude=-96, central_latitude=39)
    )

    plot_delta_map(
        ax=ax,
        df=coef_delta,
        value_col=key,
        title=coef_info_bottom[key]['title'],
        cbar_label=coef_info_bottom[key]['label']
    )

    ax.text(
        0.015, 0.975, f'({chr(100+i)})',
        transform=ax.transAxes,
        ha='left',
        va='top',
        fontsize=14,
        fontweight='bold'
    )


savepath = os.path.join(
    savedir,
    '81-7-02_Regression_Seasonal_NewBasinType_Boxplot_and_in_CONUS_plot.jpg'
)

plt.savefig(savepath, dpi=600, bbox_inches='tight')
plt.show()

print(f'Saved to: {savepath}')


# %%
