#%%
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.ticker as mticker
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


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

    gl.xlabel_style = {'size': 14, 'rotation': 0}
    gl.ylabel_style = {'size': 14, 'rotation': 0}

    gl.xpadding = 3
    gl.ypadding = 3


def add_nse_diff_hist_inset_vertical(
    ax,
    values,
    cmap,
    norm,
    bins=18,
    width="12%",
    height="62%",
    loc="center right",
    borderpad=0.8
):
    """
    在CONUS map中插入竖向频率直方图。
    y轴为NSE_diff，x轴为频率百分比。
    每个bin颜色由其bin中心值通过同一个cmap/norm映射得到。
    """

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        return None

    neg_pct = np.sum(values < 0) / values.size * 100
    pos_pct = np.sum(values > 0) / values.size * 100

    # 与colorbar范围一致，超出范围的值并入首尾bin
    values_for_hist = np.clip(values, norm.vmin, norm.vmax)

    bin_edges = np.linspace(norm.vmin, norm.vmax, bins + 1)
    counts, edges = np.histogram(values_for_hist, bins=bin_edges)

    freq = counts / values.size * 100

    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    bin_heights = np.diff(edges)

    bin_colors = cmap(norm(bin_centers))

    axins = inset_axes(
        ax,
        width=width,
        height=height,
        loc=loc,
        borderpad=borderpad
    )

    axins.barh(
        bin_centers,
        freq,
        height=bin_heights,
        color=bin_colors,
        edgecolor='0.25',
        linewidth=0.25,
        align='center'
    )

    # ΔNSE = 0 参考线
    axins.axhline(
        0,
        color='k',
        linewidth=0.8,
        linestyle='--',
        alpha=0.8
    )

    # 标注负值和正值比例
    axins.text(
        0.97,
        0.3,
        f'{neg_pct:.1f}%',
        transform=axins.transAxes,
        ha='right',
        va='top',
        fontsize=8,
        fontweight='bold',
        color='#8D2F25'
    )

    axins.text(
        0.97,
        0.7,
        f'{pos_pct:.1f}%',
        transform=axins.transAxes,
        ha='right',
        va='bottom',
        fontsize=8,
        fontweight='bold',
        color='#3E608D'
    )

    axins.set_ylim(norm.vmin, norm.vmax)
    axins.set_xlim(0, max(freq) * 1.25 if max(freq) > 0 else 1)

    axins.set_xlabel('%', fontsize=8, labelpad=1)
    axins.set_ylabel(r'$\Delta$NSE', fontsize=8, labelpad=1)

    axins.tick_params(axis='both', labelsize=7, length=2, pad=1)

    # 减少遮挡感
    axins.set_facecolor((1, 1, 1, 0.78))

    for spine in axins.spines.values():
        spine.set_linewidth(0.6)
        spine.set_edgecolor('0.3')

    return axins








# 读取流域坐标信息
basin_coords_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/guage_coords.csv')
basin_coords_csv['gauge_id'] = basin_coords_csv['gauge_id'].astype(str).str.zfill(8)
basin_coords_csv = basin_coords_csv.rename(columns={'gauge_id': 'basin_id'})


# 读取 EMOS total Q (direct) NSE 技能指标文件
direct_nse_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/ECMWF_S2S_emosfcst_CAMELS/'
sum_nse_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/ECMWF_S2S_emosfcst_CAMELS_EachLeadQSum/'


tscale = ['weekly', 'biweekly', '3weeks', '4weeks']   # direct（总量预报）的时间尺度
lead_name = ['4lead', '2lead', '1lead', '1lead']

daily_lead = [7, 14, 21, 28]   # 相对于 sum（逐日预报累加）的预见期



# 生成画布
fig, ax = plt.subplots(2, 2, figsize=(18, 12),
    subplot_kw={'projection': ccrs.LambertConformal(central_longitude=-96, central_latitude=39)})
ax = ax.flatten()

cmap = plt.get_cmap('coolwarm_r')
norm = plt.Normalize(-0.5, 0.5)

titles = [
    'Weekly − Daily-sum (1–7 days)',
    'Biweekly − Daily-sum (1–14 days)',
    '3-weeks − Daily-sum (1–21 days)',
    '4-weeks − Daily-sum (1–28 days)'
]

cbar_labels = [
    r'$\Delta$NSE = NSE$_{\mathrm{weekly}}$ − NSE$_{\mathrm{daily\!-\!sum}}$',
    r'$\Delta$NSE = NSE$_{\mathrm{biweekly}}$ − NSE$_{\mathrm{daily\!-\!sum}}$',
    r'$\Delta$NSE = NSE$_{\mathrm{3\!-\!weeks}}$ − NSE$_{\mathrm{daily\!-\!sum}}$',
    r'$\Delta$NSE = NSE$_{\mathrm{4\!-\!weeks}}$ − NSE$_{\mathrm{daily\!-\!sum}}$'
]

# 时间尺度循环
for t in range(len(tscale)):
    _t = tscale[t]
    _l = lead_name[t]

    # 读取direct nse文件
    direct_nse = xr.open_dataarray(direct_nse_dir + f'ECMWFemosfcst_CAMELS_nse_{_t}_{_l}_totalQ(mm)_2010-2013.nc').sel(year='AllYears')
    direct_nse = direct_nse.isel(lead=0)   # 只选择第一个lead：week-1, 2weeks-1, 3weeks-1, 4weeks-1
    # dims: (basin_id)

    # 读取sum nse文件
    sum_nse = xr.open_dataarray(sum_nse_dir + f'ECMWFemosfcst_CAMELS_nse_daily_30lead_EachLeadQSum(mm)_2010-2013.nc').sel(year='AllYears')
    sum_nse = sum_nse.isel(lead=daily_lead[t]-1)   # 对应的：day1-7, day1-14, day1-21, day1-28 的累加
    # dims: (basin_id)

    # 计算NSE差值
    nse_diff = direct_nse - sum_nse

    # NSE差值与basin_id及经纬度对应转换为dataframe
    nse_diff_df = pd.DataFrame(nse_diff.values, index=basin_coords_csv['basin_id'], columns=['NSE_diff'])
    plot_df = nse_diff_df.merge(basin_coords_csv, on='basin_id', how='left')

    # 绘制CONUS底图
    setup_conus_map(ax[t])

    # 绘制当前分类的流域点
    sc_map = ax[t].scatter(
        plot_df['gauge_lon'],
        plot_df['gauge_lat'],
        c=plot_df['NSE_diff'],
        cmap=cmap,
        norm=norm,
        s=30,
        marker='o',
        edgecolors='black',
        linewidths=0.30,
        alpha=0.9,
        transform=ccrs.PlateCarree(),
    )

    ax[t].set_title(titles[t], fontsize=18, fontweight='bold', pad=8)

    # 添加颜色条
    cax = inset_axes(
        ax[t],
        width="90%",
        height="3%",
        loc='lower center',
        borderpad=-3.0
    )
    cbar = plt.colorbar(sc_map, cax=cax, extend='both', orientation='horizontal')
    cbar.set_label(cbar_labels[t], fontsize=16)
    cbar.ax.tick_params(labelsize=16)

    # 插入右下角频率直方图
    add_nse_diff_hist_inset_vertical(
        ax=ax[t],
        values=plot_df['NSE_diff'].values,
        cmap=cmap,
        norm=norm,
        bins=18,
        width="10%",
        height="55%",
        loc="center right",
        borderpad=0.4
    )


# 保存
savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/99_Plot/hydro/'
os.makedirs(savedir, exist_ok=True)
fig.savefig(savedir + '99-04-1_EMOSfcst_DirectOverSum_NSE_Differences_CONUS_mapplot.jpg', dpi=600, bbox_inches='tight')



# %%
