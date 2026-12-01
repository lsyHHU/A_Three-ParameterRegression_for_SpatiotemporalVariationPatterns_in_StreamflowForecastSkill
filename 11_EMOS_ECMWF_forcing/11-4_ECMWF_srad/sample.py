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


def multiprocess_CL0EMOS_sample(b):
# for b in range(1):
    
    print('--------------- Func: multiprocess_CL0EMOS_sample is running! ---------------')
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

    # 读取EMOS拟合参数
    par_dir = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/98_EMOS_Results/ECMWF_srad/{tscale}/CL0_par_monthly/'
    _a = np.load(par_dir + f'a/a_basin{basin_id[b]}.npy')  # (nyear, nmonth, nlead)
    _b = np.load(par_dir + f'b/b_basin{basin_id[b]}.npy')  # (nyear, nmonth, nlead)
    _nu = np.load(par_dir + f'nu/nu_basin{basin_id[b]}.npy')
    _c = np.load(par_dir + f'c/c_basin{basin_id[b]}.npy')  # (nyear, nmonth, nlead)
    _d = np.load(par_dir + f'd/d_basin{basin_id[b]}.npy')  # (nyear, nmonth, nlead)

    # 读取ECMWF S2S srad 预报数据
    fcst = xr.open_dataarray(f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/01_ECMWF_basin_timescales/ECMWF_basin_totalSrad_{tscale}_2010_2013.nc').\
            sel(basin_id=basin_id[b])
    fcst.close()    # (issuetime, number, lead)
    fcst_issustime = pd.to_datetime(fcst.issuetime)
    nday = len(fcst_issustime)

    n_member = 100

    # 定义后处理集合预报
    ensfcst = np.full((nday, n_member, nlead, 1), np.nan, dtype=np.float32)  # 最后一个维度存放流域ID

    # # 预见期循环
    for l in range(nlead):
        # 当前预见期
        _l = lead[l]

        # 年份循环
        date_idx = 0
        for y in range(nyear):
            # 月份循环
            for m in range(nmonth):
                # 当前年份、月份
                _y = year[y]
                _m = month[m]
                # 挑选出测试日期序列
                test_date = fcst_issustime[(fcst_issustime.year == _y) & (fcst_issustime.month == _m)]
                nday_test = len(test_date)
                # 挑选出当前网格、当前时间尺度、测试日期的预报序列
                fcst_1grid = fcst.sel(issuetime=test_date, lead=_l)  # (issuetime, ens)
                fcst_1grid_arr = fcst_1grid.values

                # 挑选出当前年月、当前预见期的回归系数
                a_arr = _a[y, m, l]
                b_arr = _b[y, m, l]
                nu_arr = _nu[y, m, l]
                c_arr = _c[y, m, l]
                d_arr = _d[y, m, l]

                # 已经训练好的EMOS模型
                emos = EMOSCL0(
                    zero_threshold=1e-6,
                    spread_link="variance",
                    use_pzero=True,
                )
                # 挑选出当前年月、当前预见期的回归系数
                emos.a_ = _a[y, m, l]
                emos.b_ = _b[y, m, l]
                emos.nu_ = _nu[y, m, l]
                emos.c_ = _c[y, m, l]
                emos.d_ = _d[y, m, l]

                # 采样生成后处理集合预报
                ensfcst[date_idx:date_idx+nday_test, :, l, 0] = \
                    emos.sample(
                        fcst_1grid_arr,
                        nens=n_member
                    )

                date_idx += nday_test

                print(f'------ Year {_y} Month {_m} Lead {_l} has completed!-------')


    # 循环结束

    # 存储后处理预报
    root_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/98_EMOS_Results/ECMWF_srad/'

    ensfcst_savedir = root_dir + f'{tscale}/ensfcst_eachBasin/'
    os.makedirs(ensfcst_savedir, exist_ok=True)
    ensfcst_da = xr.DataArray(
        ensfcst,
        coords={
            'issuetime': fcst_issustime,
            'number': np.arange(n_member),
            'lead': lead,
            'basin_id': [basin_id[b]]
        }, dims=['issuetime', 'number', 'lead', 'basin_id']
    )
    ensfcst_da.to_netcdf(ensfcst_savedir + f'ensfcst_basin{basin_id[b]}.nc')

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
    pool.map_async(multiprocess_CL0EMOS_sample, jobs)
    print('##############################################################')
    print('     Func: multiprocess_CL0EMOS_sample has completed!       ')
    print('##############################################################')
    pool.close()
    pool.join()

    time2 = time.time()
    print(time2 - time1)  





# %%
# import xarray as xr
# import numpy as np
# import pandas as pd

# import sys
# sys.path.append('/home/liusy')
# from pyNMME import module_verification


# postfcst = xr.open_dataarray('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/98_EMOS_Results/ECMWF_srad/weekly/ensfcst_eachBasin/ensfcst_basin01013500.nc').squeeze()


# obs = xr.open_dataarray('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260305/00_nc/camels_weekly(4lead)_meanSrad_1980-2014.nc')
# obs = obs.sel(basin='01013500', 
#               issuetime=np.intersect1d(obs.issuetime, postfcst.issuetime))


# rawfcst = xr.open_dataarray('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/01_ECMWF_basin_timescales/ECMWF_basin_meanSrad_weekly_2010_2013.nc')
# rawfcst = rawfcst.sel(basin_id='01013500',
#                       issuetime=np.intersect1d(rawfcst.issuetime, postfcst.issuetime))


# nlead = len(postfcst.lead)

# raw = np.zeros((4,))
# post = np.zeros((4,))

# for l in range(nlead):
#     _l = postfcst.lead[l].values
#     obs_1lead = obs.sel(lead=_l)
#     postfcst_1lead = postfcst.sel(lead=_l)
#     rawfcst_1lead = rawfcst.sel(lead=_l)
    
#     obs_arr = obs_1lead.values
#     postfcst_arr = postfcst_1lead.values
#     rawfcst_arr = rawfcst_1lead.values
    
#     raw[l] = module_verification.crps(rawfcst_arr, obs_arr).mean()
#     post[l] = module_verification.crps(postfcst_arr, obs_arr).mean()
    
# print(raw)
# print(post)


# rmse
# rb
# pcc
# crps
# %%
