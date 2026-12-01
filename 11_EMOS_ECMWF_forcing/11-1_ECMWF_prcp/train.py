#%%
import time, os
import xarray as xr
import numpy as np
import pandas as pd
from pandas.tseries.offsets import MonthEnd
import scipy as sp
from multiprocessing import Pool

import sys
sys.path.append('/home/liusy/MachineLearning_CSGD/CAMELS_LSTM_Q_predict_260420/11_EMOS_ECMWF_forcing/11-1_ECMWF_prcp')
from CSGD_EMOS_auxiliary_func import EMOSCSG


def multiprocess_Fit_crpsCSGDEMOS(b):
# for b in range(1):
    
    print('--------------- Func: multiprocess_Fit_crpsCSGDEMOS is running! ---------------')
    print(f'--------------------- Basin  No. {b} has begun! -----------------------')
    
    year = np.arange(2010, 2014)
    nyear = len(year)
    
    month = np.arange(1, 13)
    nmonth = len(month)
    
    tscale = '4weeks'
    lead = [f'4weeks-{i}' for i in range(1, 2)]
    nlead = len(lead)
    
    
    # 读取CAMELS basin_id csv文件
    basin_id_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/00_CAMELS_dataset_precessing/guage_coords.csv')
    basin_id_csv['gauge_id'] = basin_id_csv['gauge_id'].astype(str).str.zfill(8)
    basin_id = basin_id_csv['gauge_id'].values
    nbasin = len(basin_id)

    # 定义回归参数
    _a0 = np.zeros((nyear, nmonth, nlead))
    _a1 = np.zeros((nyear, nmonth, nlead))   # 11个成员均为 exchangeable，共享参数
    _b0 = np.zeros((nyear, nmonth, nlead))
    _b1 = np.zeros((nyear, nmonth, nlead))
    _delta = np.zeros((nyear, nmonth, nlead))
    _crps = np.zeros((nyear, nmonth, nlead))
    
    # 率定回归参数
    # 使用leave-one-year-out cross-validation，每个月份、每个预见期、每个流域都拟合一个CSG分布

    # 读取ECMWF S2S prcp 预报数据
    fcst = xr.open_dataarray(f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/01_ECMWF_basin_timescales/ECMWF_basin_totalPrcp_{tscale}_2010_2013.nc').\
            sel(basin_id=basin_id[b])
    fcst.close()    # (issuetime, number, lead)
    
    # 读取MSWEP prcp 观测数据
    obs = xr.open_dataarray(f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260305/00_nc/camels_{tscale}({nlead}lead)_totalPrcp_1980-2014.nc').\
            sel(basin=basin_id[b], issuetime=fcst.issuetime)
    obs.close()   # (issuetime, lead)
    
    
    # 预见期循环
    for l in range(nlead):
        # 当前预见期
        _l = lead[l]
        # 读取当前预见期的观测数据
        obs_da = obs.sel(lead=_l)    # (issuetime)
        obs_time = pd.to_datetime(obs.issuetime)
        # 读取当前预见期的预报数据
        fcst_da = fcst.sel(lead=_l)    # (issuetime, ens)
        assert fcst_da.issuetime.size == obs_da.issuetime.size

        # 年份循环
        for y in range(nyear):
            # 月份循环
            for m in range(nmonth):
                # 当前年份、月份
                _y = year[y]
                _m = month[m]
                # 挑选出训练日期序列
                train_central_date = obs_time[(obs_time.year != _y) & (obs_time.month == _m)]
                train_dates = pd.DatetimeIndex([], freq=None)
                for d in train_central_date:
                    # 前一个月的第一天
                    start = (d - pd.DateOffset(months=2)).replace(day=1)
                    # 后一个月的最后一天：先加1个月，再移动到该月的月末
                    end = (d + pd.DateOffset(months=2)) + MonthEnd(0)
                    # 该区间的完整日期序列
                    date_range = pd.date_range(start=start, end=end, freq='D')
                    # 与 all_dates 取交集（只保留实际存在于 allDates 的日子）
                    in_all = date_range.intersection(obs_time)
                    # 累加（union 自动去重）
                    train_dates = train_dates.union(in_all)
                # 挑选出当前网格、当前时间尺度、训练日期的观测序列
                obs_1grid = obs_da.sel(issuetime=train_dates)
                obs_1grid_arr = obs_1grid.to_numpy()   # shape: (n,)
                # 挑选出当前网格、当前时间尺度、训练日期的预报序列
                fcst_1grid = fcst_da.sel(issuetime=train_dates)
                fcst_1grid_arr = fcst_1grid.to_numpy() # shape: (n, m)
                
                # 拟合回归参数
                emos = EMOSCSG()
                emos.fit(fcst_1grid_arr, obs_1grid_arr)
                par = emos.params_
                _a0[y, m, l] = par[0]
                _a1[y, m, l] = par[1]
                _b0[y, m, l] = par[2]
                _b1[y, m, l] = par[3]
                _delta[y, m, l] = par[4]
                _crps[y, m, l] = emos.opt_result_.fun
                
                print(f'------ Year {_y} Month {_m} Lead {_l} has completed!-------')

    # 循环结束

    # 存储回归参数
    rootdir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/98_EMOS_Results/ECMWF_prcp/'

    a0_savepath = rootdir + f'{tscale}/CSGD_par_monthly/a0/'
    os.makedirs(a0_savepath, exist_ok=True)
    a0_filename = a0_savepath + f'a0_basin{basin_id[b]}.npy'
    np.save(a0_filename, _a0)  

    a1_savepath = rootdir + f'{tscale}/CSGD_par_monthly/a1/'
    os.makedirs(a1_savepath, exist_ok=True)
    a1_filename = a1_savepath + f'a1_basin{basin_id[b]}.npy'
    np.save(a1_filename, _a1)

    b0_savepath = rootdir + f'{tscale}/CSGD_par_monthly/b0/'
    os.makedirs(b0_savepath, exist_ok=True)
    b0_filename = b0_savepath + f'b0_basin{basin_id[b]}.npy'
    np.save(b0_filename, _b0)

    b1_savepath = rootdir + f'{tscale}/CSGD_par_monthly/b1/'
    os.makedirs(b1_savepath, exist_ok=True)
    b1_filename = b1_savepath + f'b1_basin{basin_id[b]}.npy'
    np.save(b1_filename, _b1)
    
    d_savepath = rootdir + f'{tscale}/CSGD_par_monthly/delta/'
    os.makedirs(d_savepath, exist_ok=True)
    d_filename = d_savepath + f'd_basin{basin_id[b]}.npy'
    np.save(d_filename, _delta)

    crps_savepath = rootdir + f'{tscale}/CSGD_par_monthly/crps/'
    os.makedirs(crps_savepath, exist_ok=True)
    crps_filename = crps_savepath + f'crps_basin{basin_id[b]}.npy'
    np.save(crps_filename, _crps)


    print(f'--------------------- Basin  No. {b} has completed! -----------------------')




if __name__ == '__main__':

    time1 = time.time()

    # 读取CAMELS basin_id csv文件
    basin_id_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/00_CAMELS_dataset_precessing/guage_coords.csv')
    basin_id_csv['gauge_id'] = basin_id_csv['gauge_id'].astype(str).str.zfill(8)
    basin_id = basin_id_csv['gauge_id'].values
    nbasin = len(basin_id)

    n_process = 20
    pool = Pool(n_process)
    jobs = np.arange(nbasin)
    pool.map_async(multiprocess_Fit_crpsCSGDEMOS, jobs)
    print('##############################################################')
    print('     Func: multiprocess_Fit_crpsCSGDEMOS has completed!       ')
    print('##############################################################')
    pool.close()
    pool.join()

    time2 = time.time()
    print(time2 - time1)             





# %%
