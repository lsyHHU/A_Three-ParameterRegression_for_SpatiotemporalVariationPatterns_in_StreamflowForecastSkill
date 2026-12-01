#%%
import os
import pandas as pd
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.ticker as mticker
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter


# CONUS范围
lon_min, lon_max = -125, -66
lat_min, lat_max = 24, 50

def setup_conus_map(ax):
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND, facecolor='whitesmoke', zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor='white', zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='0.35', zorder=1)
    ax.add_feature(cfeature.BORDERS, linewidth=0.6, edgecolor='0.35', zorder=1)
    ax.add_feature(cfeature.STATES, linewidth=0.4, edgecolor='0.60', zorder=1)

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

    gl.xlabel_style = {'size': 10, 'rotation': 0}
    gl.ylabel_style = {'size': 10, 'rotation': 0}

    gl.xpadding = 3
    gl.ypadding = 3





tscale = ['daily', '3days', '5days', 'weekly', 'biweekly', '3weeks', '4weeks']
ntscale = len(tscale)
lead_name = ['30lead', '10lead', '6lead', '4lead', '2lead', '1lead', '1lead']


# 读取流域坐标信息
basin_coords_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/guage_coords.csv')
basin_coords_csv['gauge_id'] = basin_coords_csv['gauge_id'].astype(str).str.zfill(8)
basin_coords_csv = basin_coords_csv.rename(columns={'gauge_id': 'basin_id'})


# 读取Skill Regression Coefficient csv文件
coef_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-2_Skill_Regression_Against_Horizon_Accumulation/81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv')
coef_csv['basin_id'] = coef_csv['basin_id'].astype(str).str.zfill(8)
# 只保留正常流域
coef_csv = coef_csv[coef_csv['flag'] == 0].copy()
# 只保留三个系数列
coef_df = coef_csv[
    ['basin_id', 'alpha', 'DecayRate', 'AggregationEffect']
].copy()


# 计算中位数阈值
alpha_q50 = coef_df['alpha'].quantile(0.5)
decay_q50 = coef_df['DecayRate'].quantile(0.5)
agg_q50 = coef_df['AggregationEffect'].quantile(0.5)


# 将三个系数和经纬度合并
plot_df = coef_df.merge(basin_coords_csv, on='basin_id', how='left')


# 挑选规则
cond = [
    # 第一种：High Alpha + High Decay + High Aggregation
    (coef_df['alpha'] > alpha_q50) &
    (coef_df['DecayRate'] > decay_q50) &
    (coef_df['AggregationEffect'] > agg_q50),

    # 第二种：High Alpha + Low Decay + High Aggregation
    (coef_df['alpha'] > alpha_q50) &
    (coef_df['DecayRate'] <= decay_q50) &
    (coef_df['AggregationEffect'] > agg_q50),

    # 第三种: Low Alpha + High Decay + High Aggregation
    (coef_df['alpha'] <= alpha_q50) &
    (coef_df['DecayRate'] > decay_q50) &
    (coef_df['AggregationEffect'] > agg_q50),

    # 第四种：Low Alpha + Low Decay + High Aggregation
    (coef_df['alpha'] <= alpha_q50) &
    (coef_df['DecayRate'] <= decay_q50) &
    (coef_df['AggregationEffect'] > agg_q50),
]

class_name_list = [
    'High Alpha + High Decay + High Aggregation',
    'High Alpha + Low Decay + High Aggregation',
    'Low Alpha + High Decay + High Aggregation',
    'Low Alpha + Low Decay + High Aggregation',
]




# 生成画布
fig, ax = plt.subplots(1, 4, figsize=(20, 4), 
    subplot_kw={'projection': ccrs.LambertConformal(central_longitude=-96, central_latitude=39)})

colors = ['#B42B22', '#315A89', '#0E8585', '#996E2E']




samples = []  # 空列表，存储每个分类的流域样本数
# 规则循环
for i in range(4):
    # 挑选符合当前规则的流域代码
    selected_basin_id = coef_df[cond[i]].copy()['basin_id'].values
    basin_samples = len(selected_basin_id)
    samples.append(basin_samples)

    selected_df = plot_df[plot_df['basin_id'].isin(selected_basin_id)].copy()

    # 绘制CONUS底图
    setup_conus_map(ax[i])

    # 绘制当前分类的流域点
    sc_map = ax[i].scatter(
        selected_df['gauge_lon'],
        selected_df['gauge_lat'],
        c=colors[i],
        s=12,
        marker='o',
        edgecolors='black',
        linewidths=0.30,
        alpha=0.85,
        transform=ccrs.PlateCarree(),
    )

    ax[i].set_title(
        f'{class_name_list[i]}\n(n={basin_samples})',
        fontsize=10, fontweight='bold',
        pad=8
    )



savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-4_Skill_Regression_Basin_Cluset_Skill_Display/'
os.makedirs(savedir, exist_ok=True)
fig.savefig(savedir + '81-4-02_HighAggregation_BasinCluster(4Types)_CONUS_mapplot.jpg', 
            dpi=600, bbox_inches='tight')



# %%
