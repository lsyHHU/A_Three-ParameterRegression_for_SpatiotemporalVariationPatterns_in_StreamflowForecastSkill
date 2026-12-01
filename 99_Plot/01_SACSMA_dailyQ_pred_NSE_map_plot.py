#%%
import pandas as pd
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature


# 读取CAMELS流域经纬度csv
basin_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/00_CAMELS_dataset_precessing/guage_coords.csv')
basin_csv['gauge_id'] = basin_csv['gauge_id'].astype(str).str.zfill(8)


# 读取评价指标
datadir = '/home/liusy/MachineLearning_CSGD/CAMELS_LSTM_Q_predict_260420/SACSMA_daily_runoff_pred/verif_res/'
data_da = xr.open_dataarray(datadir + f'nse_daily_30lead.nc')  # (lead, basin_id)
data_da.close()
# 每5个lead取一个平均值
data_da_tmp = data_da.assign_coords(
    lead=np.arange(data_da.sizes['lead'])
)  # 先暂时把lead维度的字符串替换为数字
data_mean_da = data_da_tmp.coarsen(lead=5, boundary='trim').mean()
# coarsen函数会将lead维度值也平均掉，所以要将其换回字符串
data_mean_da = data_mean_da.assign_coords(
    lead=['days 1-5', 'days 6-10', 'days 11-15', 'days 16-20', 'days 21-25', 'days 26-30']
)


# 将 basin 与经纬度对齐
data_df = data_mean_da.to_dataframe(name='NSE').reset_index()  # columns: lead, basin_id, NSE
data_df = data_df.merge(basin_csv, left_on='basin_id', right_on='gauge_id')
# 获取所有预见期
leads = ['days 1-5', 'days 6-10', 'days 11-15', 'days 16-20', 'days 21-25', 'days 26-30']


# Lambert投影
proj = ccrs.LambertConformal(
    central_latitude=39,
    central_longitude=-96,
    standard_parallels=(33, 45)
)


# 绘图
fig, axes = plt.subplots(2, 3, figsize=(25, 10), subplot_kw={'projection': proj})
axes = axes.flatten()
# 绘制地图元素
for i in range(6):
    axes[i].add_feature(cfeature.LAND, facecolor='lightgray')
    axes[i].add_feature(cfeature.OCEAN, facecolor='lightblue')
    axes[i].add_feature(cfeature.COASTLINE.with_scale('50m'))
    axes[i].add_feature(cfeature.BORDERS.with_scale('50m'), linestyle='-' , linewidth=0.5)
    axes[i].add_feature(cfeature.STATES.with_scale('50m'), linestyle='--' , linewidth=0.3, edgecolor='gray')
    axes[i].set_extent([-125, -66, 24, 50], crs=ccrs.PlateCarree())

# 绘制评价指标
for l in range(len(leads)):
    ax = axes[l]
    lead = leads[l]
    # 当前lead数据
    df_plot = data_df[data_df['lead'] == lead]    
    sc = ax.scatter(
        df_plot['gauge_lon'], df_plot['gauge_lat'],
        c=df_plot['NSE'], alpha=0.8,
        cmap='RdBu_r',
        s=10,
        vmin=0, vmax=0.5,
        edgecolor='k', linewidth=0.3,
        transform=ccrs.PlateCarree()
    )

# 添加 colorbar
cbar_ax = fig.add_axes([0.92, 0.05, 0.02, 0.85])
cbar = fig.colorbar(sc, cax=cbar_ax, orientation='vertical')
cbar.set_label('NSE', fontsize=20)
for tick in cbar.ax.get_yticklabels():
    tick.set_fontsize(16)






# %%
