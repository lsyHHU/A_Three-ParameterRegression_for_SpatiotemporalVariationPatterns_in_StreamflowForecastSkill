#%%
import os
import sys
import numpy as np
import pandas as pd
import xarray as xr
sys.path.append('/home/liusy')
from pyNMME import module_verification


"""
对1985-2009年模拟期(训练+验证)的模拟结果进行评估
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

train_years = np.arange(1985, 2005)  # 1985-2004
val_years = np.arange(2005, 2010)  # 2005-2009

# 读取CAMELS basin_id csv文件
basin_id_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/guage_coords.csv')
basin_id_csv['gauge_id'] = basin_id_csv['gauge_id'].astype(str).str.zfill(8)
basin_id = basin_id_csv['gauge_id'].values
nbasin = len(basin_id)


# 时间尺度循环
# for t in range(len(tscale_list)):
for t in range(1):

    tscale = tscale_list[t]
    lead_name = lead_name_list[t]
    lead = lead_list_list[t]
    nlead = len(lead)

    # 初始化评价指标
    pcc = np.full((2, nbasin), np.nan, dtype=np.float32)
    rb = np.full((2, nbasin), np.nan, dtype=np.float32)
    nse = np.full((2, nbasin), np.nan, dtype=np.float32)
    bias = np.full((2, 4, nbasin), np.nan, dtype=np.float32)   # RMSE, NRMSE, MAE, NMAE
    

    # 读取模拟径流
    sim_dir = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/01-2_LSTM_Simulation/{tscale}/Output/q_sim/'
    q_sim = xr.open_dataarray(sim_dir + f'q_sim.nc')
    q_sim.close()   # basin, issuetime

    # 读取观测径流
    obs_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/camels_usgs_streamflow_mmd/'
    q_obs = xr.open_dataarray(obs_dir + f'camels_{tscale}_{lead_name}_totalQ_mmd_1980-2014.nc')
    q_obs = q_obs.isel(lead=0)  # 对于模拟，只选择第一个lead
    q_obs.close()   # basin, issuetime

    # 训练期/验证期分开评价
    for i in range(2):

        ind = 'train' if i == 0 else 'val'
        years = train_years if i == 0 else val_years

        # 选择相应年份的模拟径流和观测径流
        q_sim_i = q_sim.sel(issuetime=q_sim.issuetime.dt.year.isin(years))
        q_obs_i = q_obs.sel(issuetime=q_obs.issuetime.dt.year.isin(years))
        assert q_sim_i.issuetime.all() == q_obs_i.issuetime.all()

        # 流域循环
        for b in range(nbasin):
            q_sim_1basin_da = q_sim_i.sel(basin=basin_id[b])
            q_sim_1basin_arr = q_sim_1basin_da.values
            q_obs_1basin_da = q_obs_i.sel(basin=basin_id[b])
            q_obs_1basin_arr = q_obs_1basin_da.values

            # 计算评价指标
            pcc[i, b] = module_verification.pcc(q_sim_1basin_arr, q_obs_1basin_arr)
            rb[i, b] = module_verification.rb(q_sim_1basin_arr, q_obs_1basin_arr)
            nse[i, b] = module_verification.nse(q_sim_1basin_arr, q_obs_1basin_arr)

            bias[i, 0, b] = module_verification.rmse(q_sim_1basin_arr, q_obs_1basin_arr)
            bias[i, 1, b] = module_verification.nrmse(q_sim_1basin_arr, q_obs_1basin_arr)
            bias[i, 2, b] = module_verification.mae(q_sim_1basin_arr, q_obs_1basin_arr)
            bias[i, 3, b] = module_verification.nmae(q_sim_1basin_arr, q_obs_1basin_arr)

            print(f'Tscale: {tscale}, Year: {ind}, Basin: {b}/{nbasin}')


    # 保存结果
    savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/01-2_LSTM_Simulation/00-1_SimRes_EvalMetrics/'
    os.makedirs(savedir, exist_ok=True)

    pcc_da = xr.DataArray(
        pcc,
        coords={
            'year': ['train', 'valid'],
            'basin_id': basin_id
        }, dims=['year', 'basin_id']
    )
    pcc_da.to_netcdf(savedir + f'CAMELS_LSTM_Simulation_pcc_{tscale}_totalQ(mm)_1985-2009.nc')

    rb_da = xr.DataArray(
        rb,
        coords={
            'year': ['train', 'valid'],
            'basin_id': basin_id
        }, dims=['year', 'basin_id']
    )
    rb_da.to_netcdf(savedir + f'CAMELS_LSTM_Simulation_rb_{tscale}_totalQ(mm)_1985-2009.nc')

    nse_da = xr.DataArray(
        nse,
        coords={
            'year': ['train', 'valid'],
            'basin_id': basin_id
        }, dims=['year', 'basin_id']
    )
    nse_da.to_netcdf(savedir + f'CAMELS_LSTM_Simulation_nse_{tscale}_totalQ(mm)_1985-2009.nc')

    bias_da = xr.DataArray(
        bias,
        coords={
            'year': ['train', 'valid'],
            'metric': ['RMSE', 'NRMSE', 'MAE', 'NMAE'],
            'basin_id': basin_id
        }, dims=['year', 'metric', 'basin_id']
    )
    bias_da.to_netcdf(savedir + f'CAMELS_LSTM_Simulation_bias_{tscale}_totalQ(mm)_1985-2009.nc')

    print('done')





# %%
