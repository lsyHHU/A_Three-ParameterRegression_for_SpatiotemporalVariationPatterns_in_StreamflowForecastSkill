#%%
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.ticker as mticker
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

import pandas as pd
import numpy as np
import xarray as xr
import geopandas as gpd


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

# CONUS范围
lon_min, lon_max = -125, -66
lat_min, lat_max = 24, 50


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

    gl.xlabel_style = {'size': 12, 'rotation': 0}
    gl.ylabel_style = {'size': 12, 'rotation': 0}

    gl.xpadding = 3
    gl.ypadding = 3





# 读取CAMELS流域经纬度csv
basin_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260305/guage_coords.csv')
basin_csv['gauge_id'] = basin_csv['gauge_id'].astype(str).str.zfill(8)

# 生成画布
fig, ax = plt.subplots(3, 3, figsize=(16, 10), 
                        subplot_kw={'projection': ccrs.LambertConformal(central_longitude=-96, central_latitude=39)})
ax = ax.flatten()
ax[-1].set_axis_off()
ax[-2].set_axis_off()




tscale = ['daily', '3days', '5days', 'weekly', 'biweekly', '3weeks', '4weeks']
lead_name = ['30lead', '10lead', '6lead', '4lead', '2lead', '1lead', '1lead']


for t in range(7):
    _t = tscale[t]
    _l = lead_name[t]

    # 读取模拟结果NSE
    datadir = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/01-2_LSTM_Simulation/00-1_SimRes_EvalMetrics/'
    nse = xr.open_dataarray(datadir + f'CAMELS_LSTM_Simulation_nse_{_t}_totalQ(mm)_1985-2009.nc').sel(year='valid')
    # dim: (basin_id)

    # 将 basin 与经纬度对齐
    nse_df = nse.to_dataframe(name='NSE').reset_index()  # columns: basin_id, year, NSE
    nse_df = nse_df.merge(basin_csv, left_on='basin_id', right_on='gauge_id')  # columns: basin_id, year, NSE, gauge_id, lat, lon

    # 绘图
    ax[t].set_title(f'Accumulation scale: {_t}', fontsize=16)
    setup_conus_map(ax[t], huc2_gdf=huc2_gdf)

    # NSE数据散点
    sc = ax[t].scatter(
        nse_df['gauge_lon'], nse_df['gauge_lat'],
        c=nse_df['NSE'], alpha=0.8,
        cmap='viridis',
        s=30,
        vmin=0, vmax=1,
        edgecolor='k', linewidth=0.5,
        transform=ccrs.PlateCarree()
    )

    ax[t].text(
        -0.02, 1.065, f'({chr(97 + t)})',
        transform=ax[t].transAxes,
        fontsize=16,
        fontweight='bold',
        va='center', ha='left'
    )


# 添加 colorbar
cbar_ax = fig.add_axes([0.38, 0.21, 0.56, 0.03])
cbar = fig.colorbar(sc, cax=cbar_ax, orientation='horizontal', extend='min')
cbar.set_label('NSE', fontsize=22)
for tick in cbar.ax.get_xticklabels():
    tick.set_fontsize(20)

    

# 保存
fig.subplots_adjust(left=0.03, right=0.98, bottom=0.05, top=0.95, hspace=0.3)
savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/99_Plot/hydro/'
fig.savefig(savedir + '99-01-1_LSTM_Simulation_valid_NSE_7tscale_mapplot.jpg', dpi=300)





# %%
