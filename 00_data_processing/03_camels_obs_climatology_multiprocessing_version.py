#%%
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import xarray as xr
import numpy as np
import pandas as pd


def build_one_climatology_index(
    d,
    issue_times,
    clim_month,
    clim_day,
    nclim_time,
    clima_nens=100,
    seed_base=20260601,
):
    """
    为第 d 个目标 issuetime 构造 100 个 climatology 成员对应的历史时间索引。

    返回:
        shape = (clima_nens,) 的整数索引数组
    """
    date = pd.Timestamp(issue_times[d])
    month = date.month
    day = date.day

    # 1. 找出历史期中月日相同的日期位置
    central_idx = np.where((clim_month == month) & (clim_day == day))[0]

    if len(central_idx) == 0:
        raise ValueError(f'No central climatology dates found for {date:%m-%d}')

    # 2. 对每个 central date，取前2天和后1天，即 idx-2, idx-1, idx+1
    central_set = set(central_idx.tolist())
    window_idx = []

    for idx in central_idx:
        for j in range(idx - 2, idx + 2):  # idx-2, idx-1, idx, idx+1
            if 0 <= j < nclim_time and j not in central_set:
                window_idx.append(j)

    # 去重，避免极端情况下重复采样
    window_idx = np.array(sorted(set(window_idx)), dtype=np.int64)

    need = clima_nens - len(central_idx)

    if need < 0:
        raise ValueError(
            f'central_idx has {len(central_idx)} dates, larger than clima_nens={clima_nens}.'
        )

    if len(window_idx) < need:
        raise ValueError(
            f'Not enough surrounding dates for {date:%Y-%m-%d}. '
            f'central={len(central_idx)}, candidates={len(window_idx)}, need={need}. '
            f'This may happen for Feb 29.'
        )

    # 3. 每个 d 使用独立随机种子，保证多进程下结果可复现
    rng = np.random.default_rng(seed_base + d)
    sampled_idx = rng.choice(window_idx, size=need, replace=False)

    clima_idx = np.concatenate([central_idx, sampled_idx])
    clima_idx = np.sort(clima_idx)

    assert len(clima_idx) == clima_nens

    return clima_idx.astype(np.int64)


def open_obs_da(path, clim_year_range):
    """
    打开 CAMELS 观测数据，筛选历史气候态时段，并统一转为:
    (issuetime, lead, basin)
    """
    da = xr.open_dataarray(path)

    da = da.sel(issuetime=da.issuetime.dt.year.isin(clim_year_range))

    # 自动识别 basin 维度名称
    basin_dim = [dim for dim in da.dims if dim not in ['issuetime', 'lead']][0]

    da = da.transpose('issuetime', 'lead', basin_dim).load()

    return da, basin_dim


if __name__ == '__main__':

    tscale = 'daily'
    lead_name = '30lead'

    rootdir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'

    # 读取 ECMWF S2S 预报 issuetime
    issuetime = pd.to_datetime(
        np.load(
            rootdir + '000_npy/ecmwf_rawfcst/ecmwf_issuetime_20102013.npy',
            allow_pickle=True
        )
    )
    nday = len(issuetime)

    # 读取 CAMELS 观测数据
    camels_forcing_nc_dir = (
        '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260305/00_nc/'
    )

    clim_year_range = np.arange(1980, 2010)
    clima_nens = 100

    prcp, basin_dim = open_obs_da(
        camels_forcing_nc_dir + f'camels_{tscale}({lead_name})_totalPrcp_1980-2014.nc',
        clim_year_range
    )

    tmin, _ = open_obs_da(
        camels_forcing_nc_dir + f'camels_{tscale}({lead_name})_meanTmin_1980-2014.nc',
        clim_year_range
    )

    tmax, _ = open_obs_da(
        camels_forcing_nc_dir + f'camels_{tscale}({lead_name})_meanTmax_1980-2014.nc',
        clim_year_range
    )

    srad, _ = open_obs_da(
        camels_forcing_nc_dir + f'camels_{tscale}({lead_name})_totalSrad_1980-2014.nc',
        clim_year_range
    )

    nlead = prcp.lead.size
    nbasin = prcp[basin_dim].size

    # 历史气候态时间轴
    clim_time = pd.to_datetime(prcp.issuetime.values)
    clim_month = clim_time.month.values
    clim_day = clim_time.day.values
    nclim_time = len(clim_time)

    # -----------------------------
    # 多进程：构造每个 issuetime 的 100 个历史日期索引
    # -----------------------------
    nproc = 8

    worker = partial(
        build_one_climatology_index,
        issue_times=issuetime,
        clim_month=clim_month,
        clim_day=clim_day,
        nclim_time=nclim_time,
        clima_nens=clima_nens,
        seed_base=20260601,
    )

    with ProcessPoolExecutor(max_workers=nproc) as executor:
        clima_index_list = list(executor.map(worker, range(nday)))

    # shape: (nday, clima_nens)
    clima_indices = np.stack(clima_index_list, axis=0)

    print('clima_indices shape:', clima_indices.shape)

    # -----------------------------
    # 统一取值：避免在子进程中搬运大数组
    # -----------------------------
    prcp_arr = prcp.values.astype(np.float32)
    tmin_arr = tmin.values.astype(np.float32)
    tmax_arr = tmax.values.astype(np.float32)
    srad_arr = srad.values.astype(np.float32)

    # 原始 shape: (clim_time, lead, basin)
    # 索引后 shape: (nday, clima_nens, lead, basin)
    prcp_clima_arr = prcp_arr[clima_indices, :, :]
    tmin_clima_arr = tmin_arr[clima_indices, :, :]
    tmax_clima_arr = tmax_arr[clima_indices, :, :]
    srad_clima_arr = srad_arr[clima_indices, :, :]

    print('prcp_clima_arr shape:', prcp_clima_arr.shape)

    # -----------------------------
    # 保存
    # -----------------------------
    savedir = rootdir + '01_CAMELS_obs_clima_100mem_nc/'
    os.makedirs(savedir, exist_ok=True)

    lead_coord = prcp.lead.values

    if 'basin_id' in prcp.coords:
        basin_ids = prcp['basin_id'].values
    else:
        basin_ids = prcp[basin_dim].values

    coords = {
        'issuetime': issuetime,
        'number': np.arange(clima_nens),
        'lead': lead_coord,
        'basin_id': basin_ids,
    }

    dims = ['issuetime', 'number', 'lead', 'basin_id']

    prcp_clima_da = xr.DataArray(
        prcp_clima_arr,
        coords=coords,
        dims=dims,
        name='totalPrcp'
    )
    prcp_clima_da.to_netcdf(
        savedir + f'CAMELSclima_{tscale}_{lead_name}_totalPrcp_2010-2013.nc'
    )

    tmin_clima_da = xr.DataArray(
        tmin_clima_arr,
        coords=coords,
        dims=dims,
        name='meanTmin'
    )
    tmin_clima_da.to_netcdf(
        savedir + f'CAMELSclima_{tscale}_{lead_name}_meanTmin_2010-2013.nc'
    )

    tmax_clima_da = xr.DataArray(
        tmax_clima_arr,
        coords=coords,
        dims=dims,
        name='meanTmax'
    )
    tmax_clima_da.to_netcdf(
        savedir + f'CAMELSclima_{tscale}_{lead_name}_meanTmax_2010-2013.nc'
    )

    srad_clima_da = xr.DataArray(
        srad_clima_arr,
        coords=coords,
        dims=dims,
        name='totalSrad'
    )
    srad_clima_da.to_netcdf(
        savedir + f'CAMELSclima_{tscale}_{lead_name}_totalSrad_2010-2013.nc'
    )

    print('NaN count:')
    print('prcp:', np.isnan(prcp_clima_arr).sum())
    print('tmin:', np.isnan(tmin_clima_arr).sum())
    print('tmax:', np.isnan(tmax_clima_arr).sum())
    print('srad:', np.isnan(srad_clima_arr).sum())

    print('done')



# %%
