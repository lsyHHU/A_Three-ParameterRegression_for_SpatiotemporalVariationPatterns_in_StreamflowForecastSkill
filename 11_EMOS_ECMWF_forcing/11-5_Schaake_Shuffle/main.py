#%%
import xarray as xr
import numpy as np
import pandas as pd

""" 只对 2010 - 2013 的预报做Schaake Shuffle """

tscale = '4weeks'
lead_name = '1lead'

years = np.arange(2010, 2014)

# 读取EMOS后处理预报
fcstdir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/98_EMOS_Results/00_nc/'
prcp_fcst = xr.open_dataarray(fcstdir + f'ECMWFemosfcst_{tscale}_{lead_name}_totalPrcp_2010-2013.nc')
prcp_fcst.close()  # (issuetime, number, lead, basin_id)

tmin_fcst = xr.open_dataarray(fcstdir + f'ECMWFemosfcst_{tscale}_{lead_name}_meanTmin_2010-2013.nc')
tmin_fcst.close()

tmax_fcst = xr.open_dataarray(fcstdir + f'ECMWFemosfcst_{tscale}_{lead_name}_meanTmax_2010-2013.nc')
tmax_fcst.close()

srad_fcst = xr.open_dataarray(fcstdir + f'ECMWFemosfcst_{tscale}_{lead_name}_totalSrad_2010-2013.nc')
srad_fcst.close()

n_ens = prcp_fcst.number.size  # 集合预报成员数

# 读取CAMELS观测数据
obsdir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260305/00_nc/'
prcp_obs = xr.open_dataarray(obsdir + f'camels_{tscale}({lead_name})_totalPrcp_1980-2014.nc')
prcp_obs.close()   # (basin, issuetime, lead), issuetime=pd.date_range(1980-1-1, 2014-7-31, freq='D')

tmin_obs = xr.open_dataarray(obsdir + f'camels_{tscale}({lead_name})_meanTmin_1980-2014.nc')
tmin_obs.close()

tmax_obs = xr.open_dataarray(obsdir + f'camels_{tscale}({lead_name})_meanTmax_1980-2014.nc')
tmax_obs.close()

srad_obs = xr.open_dataarray(obsdir + f'camels_{tscale}({lead_name})_totalSrad_1980-2014.nc')
srad_obs.close()


fcst_issuetime = pd.to_datetime(prcp_fcst.issuetime)
obs_time = pd.to_datetime(prcp_obs.issuetime)

shuffled_prcp_fcst_arr = np.full_like(prcp_fcst, np.nan, dtype=np.float32)  # (issuetime, number, lead, basin_id)
shuffled_tmin_fcst_arr = np.full_like(tmin_fcst, np.nan, dtype=np.float32)
shuffled_tmax_fcst_arr = np.full_like(tmax_fcst, np.nan, dtype=np.float32)
shuffled_srad_fcst_arr = np.full_like(srad_fcst, np.nan, dtype=np.float32)


# 预报发布日循环
for fd in range(len(fcst_issuetime)):
    # 当前预报发布日
    fcst_issue_date = fcst_issuetime[fd]
    # 找出历史日期中，与fcst_issue_date相同月、日的日期
    history_center_obs_date = obs_time[
        (obs_time.year != fcst_issue_date.year) &
        (obs_time.month == fcst_issue_date.month) &
        (obs_time.day == fcst_issue_date.day)
    ]

    #######################################################
    #-----  历史模板日期的选择
    #######################################################

    # 判断：
    # 情况1：history_center_obs_date > 预报集合成员数
    # 从history_center_obs_date中随机抽取n_ens个，作为历史模板的日期
    if len(history_center_obs_date) > n_ens:
        template_date = np.random.choice(history_center_obs_date, n_ens, replace=False)

    # 情况2：history_center_obs_date = 预报的集合成员数
    # 直接history_center_obs_date作为历史模板的日期
    elif len(history_center_obs_date) == n_ens:
        template_date = history_center_obs_date

    # 情况3：history_center_obs_date < 预报的集合成员数
    # 需要在当前筛选出的history_center_obs_date日期的两侧，继续添加历史观测日期，直到历史观测日期的个数 >= 预报的集合成员数
    elif len(history_center_obs_date) < n_ens:
        date_gap = n_ens - len(history_center_obs_date) # 计算还需要添加的历史观测日期的个数（还差多少样本）
        window_half = date_gap // len(history_center_obs_date)  # 差的天数 // 现在选出的历史观测日期的个数 = 每个历史观测日期两侧需要添加的天数
        window_half = 1 if window_half == 0 else window_half    # 避免 date_gap<len(history_center_obs_date) 时，window_half=0 的情况
        # 从当前筛选出的历史观测日期的两侧，继续添加历史观测日期
        window_half_date = []
        for d in history_center_obs_date:
            idx = obs_time.get_loc(d)
            window_half_date.append(obs_time[idx-window_half:idx+window_half+1])
            window_half_date_list = [date for idx in window_half_date for date in idx.to_list()]
        # 剔除不在历史观测日期中的日期 和 第一步中就已选定的日期
        window_half_date_list = [date for date in window_half_date_list 
                                if date in obs_time and date not in history_center_obs_date]
        # 如果继续添加的日期 > date_gap，则随机选择date_gap个日期
        if len(window_half_date_list) > date_gap: 
            window_half_date_list = np.random.choice(window_half_date_list, date_gap, replace=False)
        # 将第一步筛选出的历史日期和续添加的历史日期合并
        history_center_obs_date_enlarged = history_center_obs_date.append(pd.to_datetime(window_half_date_list)).sort_values()
        assert len(history_center_obs_date_enlarged) == n_ens
        template_date = history_center_obs_date_enlarged

    #######################################################
    #------------------------------------------------------
    #######################################################

    # 预见期循环
    for l in range(len(prcp_fcst.lead)):
        _l = prcp_fcst.lead[l]

        # 挑选出模板日期的观测变量作为历史模板
        prcp_obs_template_da = prcp_obs.sel(issuetime=template_date, lead=_l).transpose('issuetime', 'basin')  # (issuetime, basin)
        tmin_obs_template_da = tmin_obs.sel(issuetime=template_date, lead=_l).transpose('issuetime', 'basin')
        tmax_obs_template_da = tmax_obs.sel(issuetime=template_date, lead=_l).transpose('issuetime', 'basin')
        srad_obs_template_da = srad_obs.sel(issuetime=template_date, lead=_l).transpose('issuetime', 'basin')

        # 当前预报发布日、当前预见期的预报
        prcp_fcst_ori = prcp_fcst.sel(issuetime=fcst_issue_date, lead=_l)  # (number, basin_id)
        tmin_fcst_ori = tmin_fcst.sel(issuetime=fcst_issue_date, lead=_l)
        tmax_fcst_ori = tmax_fcst.sel(issuetime=fcst_issue_date, lead=_l)
        srad_fcst_ori = srad_fcst.sel(issuetime=fcst_issue_date, lead=_l)

        ######################################################
        # -----  多变量 Schaake Shuffle
        ######################################################

        # Step 1: 计算rank
        rank = prcp_obs_template_da.argsort(0).argsort(0).values  # 对issuetime维度进行排序，并计算排序的rank

        # Step 2: 排序 forecast
        prcp_fcst_sorted = np.sort(prcp_fcst_ori, axis=0)   # 对number维度排序
        tmin_fcst_sorted = np.sort(tmin_fcst_ori, axis=0)
        tmax_fcst_sorted = np.sort(tmax_fcst_ori, axis=0)
        srad_fcst_sorted = np.sort(srad_fcst_ori, axis=0)

        # Step 2: Schaake Shuffle
        prcp_fcst_shuffled = np.take_along_axis(prcp_fcst_sorted, rank, axis=0)  # (number, basin_id)
        tmin_fcst_shuffled = np.take_along_axis(tmin_fcst_sorted, rank, axis=0)
        tmax_fcst_shuffled = np.take_along_axis(tmax_fcst_sorted, rank, axis=0)
        srad_fcst_shuffled = np.take_along_axis(srad_fcst_sorted, rank, axis=0)

        shuffled_prcp_fcst_arr[fd, :, l, :] = prcp_fcst_shuffled
        shuffled_tmin_fcst_arr[fd, :, l, :] = tmin_fcst_shuffled
        shuffled_tmax_fcst_arr[fd, :, l, :] = tmax_fcst_shuffled
        shuffled_srad_fcst_arr[fd, :, l, :] = srad_fcst_shuffled

        print(f'Issue Date: {fcst_issue_date}, Lead: {_l.values}')


# 保存成nc
savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/98_EMOS_Results/00_nc_After_Schaake_Shuffle/'

shuffled_prcp_fcst_da = xr.DataArray(
    shuffled_prcp_fcst_arr,
    coords={
        'issuetime': fcst_issuetime,
        'number': np.arange(n_ens),
        'lead': prcp_fcst.lead,
        'basin_id': prcp_fcst.basin_id
    }, dims=['issuetime', 'number', 'lead', 'basin_id']
)
shuffled_prcp_fcst_da.to_netcdf(savedir + f'ECMWFemosfcst_{tscale}_{lead_name}_totalPrcp_2010-2013_Shuffled.nc')
print('nan check:', np.isnan(shuffled_prcp_fcst_da).sum().values)

shuffled_tmin_fcst_da = xr.DataArray(
    shuffled_tmin_fcst_arr,
    coords={
        'issuetime': fcst_issuetime,
        'number': np.arange(n_ens),
        'lead': tmin_fcst.lead,
        'basin_id': tmin_fcst.basin_id
    }, dims=['issuetime', 'number', 'lead', 'basin_id']
)
shuffled_tmin_fcst_da.to_netcdf(savedir + f'ECMWFemosfcst_{tscale}_{lead_name}_meanTmin_2010-2013_Shuffled.nc')
print('nan check:', np.isnan(shuffled_tmin_fcst_da).sum().values)

shuffled_tmax_fcst_da = xr.DataArray(
    shuffled_tmax_fcst_arr,
    coords={
        'issuetime': fcst_issuetime,
        'number': np.arange(n_ens),
        'lead': tmax_fcst.lead,
        'basin_id': tmax_fcst.basin_id
    }, dims=['issuetime', 'number', 'lead', 'basin_id']
)
shuffled_tmax_fcst_da.to_netcdf(savedir + f'ECMWFemosfcst_{tscale}_{lead_name}_meanTmax_2010-2013_Shuffled.nc')
print('nan check:', np.isnan(shuffled_tmax_fcst_da).sum().values)

shuffled_srad_fcst_da = xr.DataArray(
    shuffled_srad_fcst_arr,
    coords={
        'issuetime': fcst_issuetime,
        'number': np.arange(n_ens),
        'lead': srad_fcst.lead,
        'basin_id': srad_fcst.basin_id
    }, dims=['issuetime', 'number', 'lead', 'basin_id']
)
shuffled_srad_fcst_da.to_netcdf(savedir + f'ECMWFemosfcst_{tscale}_{lead_name}_totalSrad_2010-2013_Shuffled.nc')
print('nan check:', np.isnan(shuffled_srad_fcst_da).sum().values)

print('done')






# %%
