# %%
import os
import math
import numpy as np
import pandas as pd
import xarray as xr
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

tscale = '4weeks'
lead_name = '1lead'

step_days = 28   # 注意修改 ！！！

precip_path = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260305/00_nc/camels_{tscale}({lead_name})_totalPrcp_1980-2014.nc'
tmin_path     = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260305/00_nc/camels_{tscale}({lead_name})_meanTmin_1980-2014.nc'
tmax_path     = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260305/00_nc/camels_{tscale}({lead_name})_meanTmax_1980-2014.nc'
srad_path = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260305/00_nc/camels_{tscale}({lead_name})_totalSrad_1980-2014.nc'

out_dir = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/000_npy/camels'
os.makedirs(out_dir, exist_ok=True)

date_range = pd.date_range('1985-01-01', '2014-07-31', freq='D')
# warmup_list = [10, 20, 30, 40, 50, 60, 70]
# warmup_list = [15, 25]
warmup_list = [20]

# 全局变量，供子进程使用
PRECIP = None
TMIN = None
TMAX = None
SRAD = None
N_BASIN = None
NLEAD = None
FIRST_WARMUP = None


def init_worker(precip_path, tmin_path, tmax_path, srad_path, first_warmup):
    """
    每个子进程初始化时各自读取一次数据
    这种方式最简单稳定，适合你现在这种“按 warmup 并行”
    """
    global PRECIP, TMIN, TMAX, SRAD, N_BASIN, NLEAD, FIRST_WARMUP

    PRECIP = xr.open_dataarray(precip_path).load()   # (basin, issuetime, lead)
    TMIN     = xr.open_dataarray(tmin_path).load()
    TMAX     = xr.open_dataarray(tmax_path).load()
    SRAD   = xr.open_dataarray(srad_path).load()

    N_BASIN = len(PRECIP.basin)
    NLEAD = len(PRECIP.lead)
    FIRST_WARMUP = first_warmup

def process_one_warmup(warmup):
    """
    每个进程处理一个 warmup
    """
    global PRECIP, TMIN, TMAX, SRAD, N_BASIN, NLEAD, FIRST_WARMUP

    nday = len(date_range)

    x_warm = np.full((N_BASIN, nday, warmup, 4), np.nan, dtype=np.float32)

    # 只有 warmup_list 的第一个元素负责生成 x_fcst
    build_fcst = (warmup == FIRST_WARMUP)
    if build_fcst:
        x_fcst = np.full((N_BASIN, nday, NLEAD, 4), np.nan, dtype=np.float32)
    else:
        x_fcst = None

    for d in range(nday):
        date = date_range[d]

        if build_fcst:
            x_fcst[:, d, :, 0] = PRECIP.sel(issuetime=date).values
            x_fcst[:, d, :, 1] = TMIN.sel(issuetime=date).values
            x_fcst[:, d, :, 2] = TMAX.sel(issuetime=date).values
            x_fcst[:, d, :, 3] = SRAD.sel(issuetime=date).values

        for lag in range(warmup):
            d_delta = date - pd.Timedelta(days=step_days * (warmup - lag))

            try:
                x_warm[:, d, lag, 0] = PRECIP.sel(
                    issuetime=d_delta, lead=f'4weeks-1'   # 注意修改 ！！
                ).values
                x_warm[:, d, lag, 1] = TMIN.sel(
                    issuetime=d_delta, lead=f'4weeks-1'
                ).values
                x_warm[:, d, lag, 2] = TMAX.sel(
                    issuetime=d_delta, lead=f'4weeks-1'
                ).values
                x_warm[:, d, lag, 3] = SRAD.sel(
                    issuetime=d_delta, lead=f'4weeks-1'
                ).values
               
            except KeyError:
                # 如果该日期不在 issuetime 中，则保持 NaN
                pass

        if d % 500 == 0:
            print(f'PID={os.getpid()} | warmup={warmup} | d={d}/{nday}')

    # 保存 x_warm
    warm_path = os.path.join(out_dir, f'obs_forcing_hist_{warmup}_{tscale}.npy')
    np.save(warm_path, x_warm)
    print(f'PID={os.getpid()} | saved: {warm_path}')

    # 保存 x_fcst
    if build_fcst:
        fcst_path = os.path.join(out_dir, f'obs_forcing_fcst_{tscale}.npy')
        np.save(fcst_path, x_fcst)
        print(f'PID={os.getpid()} | saved: {fcst_path}')

    return warmup


if __name__ == "__main__":
    # 进程数不要超过 warmup 个数
    nproc = min(len(warmup_list), 10)   # 这里可自己改，比如 4 / 6 / 8

    with mp.Pool(
        processes=nproc,
        initializer=init_worker,
        initargs=(precip_path, tmin_path, tmax_path, srad_path, warmup_list[0])
    ) as pool:
        results = pool.map(process_one_warmup, warmup_list)

    print("finished warmups:", results)









#%%
import xarray as xr
import numpy as np
import pandas as pd

tscale = 'daily'
lead_name = '30lead'

date_range = pd.date_range('1985-01-01', '2014-7-31', freq='D')
# 观测径流数据
# q = xr.open_dataarray(f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260305/00_nc/camels_{tscale}({lead_name})_totalQ_1980-2014.nc')
q = xr.open_dataarray(f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/camels_usgs_streamflow_mmd/camels_{tscale}_{lead_name}_totalQ_mmd_1980-2014.nc')
q = q.sel(issuetime=date_range)   # (basin, issuetime, lead)
q.close()
# 保存为npy文件
np.save(f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/000_npy/camels/obs_streamflow_mmd_{tscale}.npy', q)
print('nan check:', np.isnan(q).sum())







# %%
