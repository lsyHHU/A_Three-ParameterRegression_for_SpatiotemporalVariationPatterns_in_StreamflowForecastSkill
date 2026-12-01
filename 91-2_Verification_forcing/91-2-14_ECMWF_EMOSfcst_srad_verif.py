#%%
import os
import numpy as np
import pandas as pd
import xarray as xr

import sys
sys.path.append('/home/liusy')
from pyNMME import module_verification


tscale_list = ['daily', '3days', '5days', 'weekly', 'biweekly', '3weeks', '4weeks']
lead_name_list = ['30lead', '10lead', '6lead', '4lead', '2lead', '1lead', '1lead']
lead_list_list = [
    [f'day-{i}' for i in range(1, 31)],
    [f'3days-{i}' for i in range(1, 11)],
    [f'5days-{i}' for i in range(1, 7)],
    [f'week-{i}' for i in range(1, 5)],
    [f'2weeks-{i}' for i in range(1, 3)],
    [f'3weeks-{i}' for i in range(1, 2)],
    [f'4weeks-{i}' for i in range(1, 2)]
]

years = np.arange(2010, 2014)
nyear = len(years)

# 读取CAMELS basin_id csv文件
basin_id_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/guage_coords.csv')
basin_id_csv['gauge_id'] = basin_id_csv['gauge_id'].astype(str).str.zfill(8)
basin_id = basin_id_csv['gauge_id'].values
nbasin = len(basin_id)


# 时间尺度循环
for t in range(len(tscale_list)):

    tscale = tscale_list[t]
    lead_name = lead_name_list[t]
    
    lead = lead_list_list[t]
    nlead = len(lead)


    # 初始化评价指标
    # pcc = np.full((nbasin, nlead), np.nan)
    # rmse = np.full((nbasin, nlead), np.nan)
    # nrmse = np.full((nbasin, nlead), np.nan)
    # rb = np.full((nbasin, nlead), np.nan)
    # crps = np.full((nbasin, nlead), np.nan)
    crpss = np.full((nbasin, nlead), np.nan)


    # 读取ECMWF EMOS后处理预报
    fcst_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/98_EMOS_Results/00_nc/'
    FCST_da = xr.open_dataarray(fcst_dir + f'ECMWFemosfcst_{tscale}_{lead_name}_totalSrad_2010-2013.nc')
    FCST_da = FCST_da.transpose('basin_id', 'issuetime', 'number', 'lead')
    # dims: (basin_id, issuetime, number, lead)

    # 读取CAMELS观测数据
    obs_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/000_npy/camels/'
    OBS_arr = np.load(obs_dir + f'obs_forcing_fcst_{tscale}.npy')[..., 3]  # 选择第4个变量：Srad
    # shape: (n_basin, nday, nlead)
    OBS_da = xr.DataArray(
        OBS_arr,
        coords={
            'basin_id': basin_id,
            'time': pd.date_range('1985-1-1', '2014-7-31', freq='D'),
            'lead': FCST_da.lead,
        }, dims=['basin_id', 'time', 'lead']
    )
    OBS_da = OBS_da.sel(time=FCST_da.issuetime)
    # dims: (basin_id, issuetime, lead)

    # 读取CAMELS气候态数据
    clima_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/01_CAMELS_obs_clima_100mem_nc/'
    CLIMA_da = xr.open_dataarray(clima_dir + f'CAMELSclima_{tscale}_{lead_name}_totalSrad_2010-2013.nc')
    CLIMA_da = CLIMA_da.transpose('basin_id', 'issuetime', 'number', 'lead')
    # dims: (basin_id, issuetime, number, lead)


    # 流域循环
    for b in range(nbasin):
        _basin = basin_id[b]

        # 预见期循环
        for l in range(nlead):
            _lead = lead[l]

            FCST = FCST_da.sel(basin_id=_basin, lead=_lead) # dims: (issuetime, number)
            OBS = OBS_da.sel(basin_id=_basin, lead=_lead)  # dims: (issuetime)
            CLIMA = CLIMA_da.sel(basin_id=_basin, lead=_lead) # dims: (issuetime, number)

            # 计算验证指标
            # pcc[b, l] = module_verification.pcc(FCST.values, OBS.values)
            # rmse[b, l] = module_verification.rmse(FCST.values, OBS.values)
            # nrmse[b, l] = module_verification.nrmse(FCST.values, OBS.values)
            # rb[b, l] = module_verification.rb(FCST.values, OBS.values)
            # crps[b, l] = module_verification.crps(FCST.values, OBS.values).mean()
            crpss[b, l] = module_verification.skill(FCST.values, OBS.values, CLIMA.values)

            print(f'basin_id: {_basin}, lead: {_lead} done!')


    # 保存验证结果
    savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-2_Verification_forcing/91-2-14_ECMWF_EMOSfcst_srad_verif/'
    os.makedirs(savedir, exist_ok=True)

    # pcc_da = xr.DataArray(pcc, coords={'basin_id': basin_id, 'lead': lead}, dims=['basin_id', 'lead'])
    # pcc_da.to_netcdf(savedir + f'pcc_{tscale}.nc')

    # rmse_da = xr.DataArray(rmse, coords={'basin_id': basin_id, 'lead': lead}, dims=['basin_id', 'lead'])
    # rmse_da.to_netcdf(savedir + f'rmse_{tscale}.nc')

    # nrmse_da = xr.DataArray(nrmse, coords={'basin_id': basin_id, 'lead': lead}, dims=['basin_id', 'lead'])
    # nrmse_da.to_netcdf(savedir + f'nrmse_{tscale}.nc')

    # rb_da = xr.DataArray(rb, coords={'basin_id': basin_id, 'lead': lead}, dims=['basin_id', 'lead'])
    # rb_da.to_netcdf(savedir + f'rb_{tscale}.nc')

    # crps_da = xr.DataArray(crps, coords={'basin_id': basin_id, 'lead': lead}, dims=['basin_id', 'lead'])
    # crps_da.to_netcdf(savedir + f'crps_{tscale}.nc')

    crpss_da = xr.DataArray(crpss, coords={'basin_id': basin_id, 'lead': lead}, dims=['basin_id', 'lead'])
    crpss_da.to_netcdf(savedir + f'crpss_{tscale}.nc')

    print(f'{tscale} done!')





# %%
# import xarray as xr

# post = xr.open_dataarray('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-2_Verification_forcing/91-2-14_ECMWF_EMOSfcst_srad_verif/pcc_3days.nc')
# raw = xr.open_dataarray('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-2_Verification_forcing/91-2-4_ECMWF_rawfcst_srad_verif/pcc_daily.nc')

# post_data = post.mean(dim='basin_id')
# raw_data = raw.mean(dim='basin_id')

# print(post_data.values)
# print(raw_data.values)







# %%
