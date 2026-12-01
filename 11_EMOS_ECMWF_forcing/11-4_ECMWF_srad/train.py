#%%
import os
import time
import math
import itertools
import xarray as xr
import numpy as np
import pandas as pd
from pandas.tseries.offsets import MonthEnd
import scipy as sp
from multiprocessing import Pool

from numpy import ma
from scipy.optimize import minimize_scalar
from scipy.optimize import minimize

import sys
sys.path.append('/home/liusy/MachineLearning_CSGD/CAMELS_LSTM_Q_predict_260601/11_EMOS_ECMWF_forcing/11-4_ECMWF_srad')
from CL0_EMOS_auxiliary_func import EMOSCL0


def multiprocess_Fit_crpsCL0EMOS(b):
# for b in range(1):
    
    print('--------------- Func: multiprocess_Fit_crpsCL0EMOS is running! ---------------')
    print(f'--------------------- Basin  No. {b} has begun! -----------------------')
    
    year = np.arange(2010, 2014)
    nyear = len(year)
    
    month = np.arange(1, 13)
    nmonth = len(month)
    
    tscale = 'daily'
    lead = [f'day-{i}' for i in range(1, 31)]
    nlead = len(lead)
    
    
    # 读取CAMELS basin_id csv文件
    basin_id_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/guage_coords.csv')
    basin_id_csv['gauge_id'] = basin_id_csv['gauge_id'].astype(str).str.zfill(8)
    basin_id = basin_id_csv['gauge_id'].values
    nbasin = len(basin_id)

    # 定义回归参数
    _a = np.zeros((nyear, nmonth, nlead))
    _b = np.zeros((nyear, nmonth, nlead))   
    _nu = np.zeros((nyear, nmonth, nlead))
    _c = np.zeros((nyear, nmonth, nlead))
    _d = np.zeros((nyear, nmonth, nlead))
    _crps = np.zeros((nyear, nmonth, nlead))


    # 率定回归参数
    # 使用leave-one-year-out cross-validation，每个月份、每个预见期、每个流域都拟合一个 censored logistic 分布

    # 读取ECMWF S2S srad 预报数据
    fcst = xr.open_dataarray(f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/01_ECMWF_basin_timescales/ECMWF_basin_totalSrad_{tscale}_2010_2013.nc').\
            sel(basin_id=basin_id[b])
    fcst.close()    # (issuetime, number, lead)

    # 读取MSWEP srad 观测数据
    obs = xr.open_dataarray(f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260305/00_nc/camels_{tscale}({nlead}lead)_totalSrad_1980-2014.nc').\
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
                emos = EMOSCL0(
                    zero_threshold=1e-6,
                    spread_link="variance",
                    use_pzero=True,
                    min_train=30,
                    maxiter=1000,
                )
                emos.fit(fcst_1grid_arr, obs_1grid_arr)

                _a[y, m, l] = emos.a_
                _b[y, m, l] = emos.b_
                _nu[y, m, l] = emos.nu_
                _c[y, m, l] = emos.c_
                _d[y, m, l] = emos.d_
                _crps[y, m, l] = emos.optim_result_.fun

                print(f'------ Year {_y} Month {_m} Lead {_l} has completed!-------')


    # 循环结束

    # 存储回归参数
    rootdir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/98_EMOS_Results/ECMWF_srad/'

    # shape_cl
    a_savepath = rootdir + f'{tscale}/CL0_par_monthly/a/'
    os.makedirs(a_savepath, exist_ok=True)
    a_filename = a_savepath + f'a_basin{basin_id[b]}.npy'
    np.save(a_filename, _a)  

    b_savepath = rootdir + f'{tscale}/CL0_par_monthly/b/'
    os.makedirs(b_savepath, exist_ok=True)
    b_filename = b_savepath + f'b_basin{basin_id[b]}.npy'
    np.save(b_filename, _b)

    nu_savepath = rootdir + f'{tscale}/CL0_par_monthly/nu/'
    os.makedirs(nu_savepath, exist_ok=True)
    nu_filename = nu_savepath + f'nu_basin{basin_id[b]}.npy'
    np.save(nu_filename, _nu)

    c_savepath = rootdir + f'{tscale}/CL0_par_monthly/c/'
    os.makedirs(c_savepath, exist_ok=True)
    c_filename = c_savepath + f'c_basin{basin_id[b]}.npy'
    np.save(c_filename, _c)

    d_savepath = rootdir + f'{tscale}/CL0_par_monthly/d/'
    os.makedirs(d_savepath, exist_ok=True)
    d_filename = d_savepath + f'd_basin{basin_id[b]}.npy'
    np.save(d_filename, _d)

    crps_savepath = rootdir + f'{tscale}/CL0_par_monthly/crps/'
    os.makedirs(crps_savepath, exist_ok=True)
    crps_filename = crps_savepath + f'crps_basin{basin_id[b]}.npy'
    np.save(crps_filename, _crps)


    print(f'--------------------- Basin  No. {b} has completed! -----------------------')




if __name__ == '__main__':

    time1 = time.time()

    # 读取CAMELS basin_id csv文件
    basin_id_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/guage_coords.csv')
    basin_id_csv['gauge_id'] = basin_id_csv['gauge_id'].astype(str).str.zfill(8)
    basin_id = basin_id_csv['gauge_id'].values
    nbasin = len(basin_id)

    n_process = 40
    pool = Pool(n_process)
    jobs = np.arange(nbasin)
    pool.map_async(multiprocess_Fit_crpsCL0EMOS, jobs)
    print('##############################################################')
    print('     Func: multiprocess_Fit_crpsCL0EMOS has completed!       ')
    print('##############################################################')
    pool.close()
    pool.join()

    time2 = time.time()
    print(time2 - time1)   
    








# %%
