#%%
import os
import sys
import numpy as np
import pandas as pd
import xarray as xr
sys.path.append('/home/liusy')
from pyNMME import module_verification

"""
一个时间尺度下、不同预见期的降水 -> 径流，做累加求和，预报技能评价
e.g., 
3days-1 -> 3days-1
3days-1+2+3+4+5 -> 15days ~= 2weeks 累积径流，然后做预报技能评价

"""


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


for t in range(len(tscale_list)):

    tscale = tscale_list[t]
    lead_name = lead_name_list[t]
    lead = lead_list_list[t]
    nlead = len(lead)

    # 读取预报径流
    pred_dir = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/02-2_LSTM_EMOSForcing_Fcst/{tscale}/Output/q_pred/'
    q_pred = xr.open_dataarray(pred_dir + 'q_pred.nc')
    q_pred.close()   # basin, issuetime, ens, lead

    # 读取观测径流
    obs_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/camels_usgs_streamflow_mmd/'
    q_obs = xr.open_dataarray(obs_dir + f'camels_{tscale}_{lead_name}_totalQ_mmd_1980-2014.nc')
    q_obs.close()   # basin, issuetime, lead



    pcc = np.full((nyear+1, nlead, nbasin), np.nan, dtype=np.float32)
    rb = np.full((nyear+1, nlead, nbasin), np.nan, dtype=np.float32)
    nse = np.full((nyear+1, nlead, nbasin), np.nan, dtype=np.float32)
    kge = np.full((nyear+1, nlead, nbasin), np.nan, dtype=np.float32)
    crps = np.full((nyear+1, nlead, nbasin), np.nan, dtype=np.float32)
    bs = np.full((nyear+1, nlead, nbasin, 4), np.nan, dtype=np.float32)
    bias = np.full((nyear+1, nlead, nbasin, 4), np.nan, dtype=np.float32)   # RMSE, NRMSE, MAE, NMAE


    # 预见期循环
    for l in range(nlead):
        _l = lead[l]

        # 年份循环
        for yr in range(1):
            if yr == 0:
                # 在lead上求和，得到相应的累积径流
                q_pred_da = q_pred.isel(lead=slice(0, l+1)).sum(dim='lead', skipna=True)  # (basin, issuetime, ens)
            else:
                q_pred_da = q_pred.sel(issuetime=q_pred.issuetime[q_pred.issuetime.dt.year==years[yr-1]])
                q_pred_da = q_pred_da.isel(lead=slice(0, l+1)).sum(dim='lead', skipna=True)
            q_obs_da = q_obs.sel(issuetime=np.intersect1d(q_obs.issuetime, q_pred_da.issuetime))
            q_obs_da = q_obs_da.isel(lead=slice(0, l+1)).sum(dim='lead', skipna=True)   # (basin, issuetime)


            # 流域循环
            for b in range(nbasin):
                q_pred_1basin_da = q_pred_da.sel(basin=basin_id[b])
                q_pred_1basin_arr = q_pred_1basin_da.values
                q_obs_1basin_da = q_obs_da.sel(basin=basin_id[b])
                q_obs_1basin_arr = q_obs_1basin_da.values

                # 计算评价指标
                pcc[yr, l, b] = module_verification.pcc(q_pred_1basin_arr, q_obs_1basin_arr)
                rb[yr, l, b] = module_verification.rb(q_pred_1basin_arr, q_obs_1basin_arr)
                nse[yr, l, b] = module_verification.nse(q_pred_1basin_arr, q_obs_1basin_arr)
                kge[yr, l, b] = module_verification.kge(q_pred_1basin_arr, q_obs_1basin_arr)
                crps[yr, l, b] = module_verification.crps(q_pred_1basin_arr, q_obs_1basin_arr).mean()

                ths = [10, 33.3, 66.7, 90]
                event = ['left', 'left', 'right', 'right']
                for i_ths in range(4):
                    bs[yr, l, b, i_ths] = module_verification.bs(q_pred_1basin_arr, q_obs_1basin_arr, ths[i_ths], event[i_ths])

                bias[yr, l, b, 0] = module_verification.rmse(q_pred_1basin_arr, q_obs_1basin_arr)
                bias[yr, l, b, 1] = module_verification.nrmse(q_pred_1basin_arr, q_obs_1basin_arr)
                bias[yr, l, b, 2] = module_verification.mae(q_pred_1basin_arr, q_obs_1basin_arr)
                bias[yr, l, b, 3] = module_verification.nmae(q_pred_1basin_arr, q_obs_1basin_arr)
                
                print(f'Year: {yr}/{nyear+1}, Lead: {l}/{nlead}, Basin: {b}/{nbasin}')


    # 保存结果
    savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/ECMWF_S2S_emosfcst_CAMELS_EachLeadQSum/'
    os.makedirs(savedir, exist_ok=True)

    pcc_da = xr.DataArray(
        pcc,
        coords={
            'year': ['AllYears'] + years.tolist(),
            'lead': lead,
            'basin_id': basin_id
        }, dims=['year', 'lead', 'basin_id']
    )
    pcc_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_pcc_{tscale}_{lead_name}_EachLeadQSum(mm)_2010-2013.nc')

    rb_da = xr.DataArray(
        rb,
        coords={
            'year': ['AllYears'] + years.tolist(),
            'lead': lead,
            'basin_id': basin_id
        }, dims=['year', 'lead', 'basin_id']
    )
    rb_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_rb_{tscale}_{lead_name}_EachLeadQSum(mm)_2010-2013.nc')

    nse_da = xr.DataArray(
        nse,
        coords={
            'year': ['AllYears'] + years.tolist(),
            'lead': lead,
            'basin_id': basin_id
        }, dims=['year', 'lead', 'basin_id']
    )
    nse_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_nse_{tscale}_{lead_name}_EachLeadQSum(mm)_2010-2013.nc')

    kge_da = xr.DataArray(
        kge,
        coords={
            'year': ['AllYears'] + years.tolist(),
            'lead': lead,
            'basin_id': basin_id
        }, dims=['year', 'lead', 'basin_id']
    )
    kge_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_kge_{tscale}_{lead_name}_EachLeadQSum(mm)_2010-2013.nc')

    crps_da = xr.DataArray(
        crps,
        coords={
            'year': ['AllYears'] + years.tolist(),
            'lead': lead,
            'basin_id': basin_id
        }, dims=['year', 'lead', 'basin_id']
    )
    crps_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_crps_{tscale}_{lead_name}_EachLeadQSum(mm)_2010-2013.nc')

    bs_da = xr.DataArray(
        bs,
        coords={
            'year': ['AllYears'] + years.tolist(),
            'lead': lead,
            'basin_id': basin_id,
            'threshold': [10, 33.3, 66.7, 90]
        }, dims=['year', 'lead', 'basin_id', 'threshold']
    )
    bs_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_bs_{tscale}_{lead_name}_EachLeadQSum(mm)_2010-2013.nc')

    bias_da = xr.DataArray(
        bias,
        coords={
            'year': ['AllYears'] + years.tolist(),
            'lead': lead,
            'basin_id': basin_id,
            'metric': ['RMSE', 'NRMSE', 'MAE', 'NMAE']
        }, dims=['year', 'lead', 'basin_id', 'metric']
    )
    bias_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_bias_{tscale}_{lead_name}_EachLeadQSum(mm)_2010-2013.nc')

    print('done')






# %%
