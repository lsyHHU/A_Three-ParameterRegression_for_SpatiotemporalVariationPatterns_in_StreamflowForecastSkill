#%%
import os
import xarray as xr
import numpy as np
import pandas as pd

# =========================
# 1. 时间尺度配置
# =========================
tscale_cfg = {
    'daily': {
        'window': 1,
        'total_days': 30,
        'lead_labels': [f'day-{i}' for i in range(1, 31)]
    },
    '3days': {
        'window': 3,
        'total_days': 30,
        'lead_labels': [f'3days-{i}' for i in range(1, 11)]
    },
    '5days': {
        'window': 5,
        'total_days': 30,
        'lead_labels': [f'5days-{i}' for i in range(1, 7)]
    },
    'weekly': {
        'window': 7,
        'total_days': 28,
        'lead_labels': [f'week-{i}' for i in range(1, 5)]
    },
    'biweekly': {
        'window': 14,
        'total_days': 28,
        'lead_labels': [f'2weeks-{i}' for i in range(1, 3)]
    },
    '3weeks': {
        'window': 21,
        'total_days': 21,
        'lead_labels': ['3weeks-1']
    },
    '4weeks': {
        'window': 28,
        'total_days': 28,
        'lead_labels': ['4weeks-1']
    }
}


# =========================
# 2. 工具函数
# =========================
def sixhourly_to_daily_tmin(da_6h, n_days=30, steps_per_day=4, first_lead_is_zero=False):
    """
    将 6 小时最低温数据转换为日最低温。

    Parameters
    ----------
    da_6h : xr.DataArray
        维度应为 (number, lead, lat, lon)
    n_days : int
        最终保留多少天
    steps_per_day : int
        每天几个时间步，6小时数据对应4
    first_lead_is_zero : bool
        如果原始第一个lead是0h（起报时刻，不想纳入day-1），设为True
        如果原始第一个lead就是+6h，则设为False

    Returns
    -------
    xr.DataArray
        日最低温，维度 (number, lead, lat, lon)，单位为摄氏度
    """
    n_steps = n_days * steps_per_day

    # 先挑选有效 step
    if first_lead_is_zero:
        da_6h = da_6h.isel(lead=slice(1, 1 + n_steps))
    else:
        da_6h = da_6h.isel(lead=slice(0, n_steps))

    # K -> °C
    da_6h = da_6h - 273.15
    da_6h.attrs['units'] = 'degC'

    # 构造 day 分组索引：每4个step为1天
    day_index = xr.DataArray(
        np.arange(da_6h.sizes['lead']) // steps_per_day + 1,
        dims='lead',
        coords={'lead': da_6h['lead']},
        name='lead'
    )

    # 每4个6小时step取最小值 => 日最低温
    da_daily = da_6h.groupby(day_index).min(dim='lead')

    # lead 坐标改成 day-1 ~ day-n
    da_daily = da_daily.assign_coords(
        lead=[f'day-{i}' for i in range(1, n_days + 1)]
    )

    return da_daily.transpose('number', 'lead', 'lat', 'lon').astype(np.float32)


def aggregate_daily_tmin_to_timescale(daily_tmin_da, window, total_days, lead_labels):
    """
    将流域日最低温聚合到不同时间尺度，并取窗口内平均最低温

    Parameters
    ----------
    daily_tmin_da : xr.DataArray
        dims: (number, lead, basin_id)
        lead 为 day-1, day-2, ...
    window : int
        窗口长度，如 3, 5, 7, 14...
    total_days : int
        总共使用多少天，如30/28/21
    lead_labels : list[str]
        输出的lead名称

    Returns
    -------
    xr.DataArray
        dims: (number, lead, basin_id)
    """
    out_list = []

    for label, start_day in zip(lead_labels, range(1, total_days + 1, window)):
        end_day = start_day + window - 1

        # day-1, day-2 这种字符串坐标，不适合直接 slice(1,3)
        # 所以这里直接按位置切片
        block = daily_tmin_da.isel(lead=slice(start_day - 1, end_day))

        da_one = block.mean(dim='lead')
        da_one = da_one.expand_dims(lead=[label])
        out_list.append(da_one)

    out_da = xr.concat(out_list, dim='lead')
    out_da = out_da.transpose('number', 'lead', 'basin_id').astype(np.float32)

    return out_da




# =========================
# 3. 读取起报时间
# =========================
# 读取2010-2013年ECMWF预报发布日序列
year_range = np.arange(2010, 2014)
issuetime = pd.to_datetime(np.load('/mnt/sdk/ECMWF_0p25grid_fcst_CONUS/ecmwf_fcst_hindcast_date_2002_2021.npy'))
issuetime = issuetime[issuetime.year.isin(year_range)]


# =========================
# 4. 读取 basin 权重
# =========================
# 读取ECMWF预报数据经纬度网格在CAMELS流域的权重
weights_da = xr.open_dataarray('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/00_CAMELS_dataset_precessing/ECMWF_fcst_basin_grid_weight.nc')
weights_da.close()
# 流域编号
basin_ids = weights_da['basin_id'].values


# =========================
# 5. 为7个时间尺度分别准备容器
# =========================
result_dict = {tscale: [] for tscale in tscale_cfg.keys()}


# =========================
# 6. 循环处理每个 issuetime
# =========================
for d in range(len(issuetime)):
    date = issuetime[d]
    date_year = str(date.year)
    date_month = str(date.month).zfill(2)
    date_day = str(date.day).zfill(2)

    print(f'Processing {d+1}/{len(issuetime)}: {date.strftime("%Y-%m-%d")}')

    # 打开prcp cf数据
    cf = xr.open_dataarray(f'/mnt/sdk/ECMWF_0p25grid_fcst_CONUS/tmin/cf_grouped/ECMWF_tmin_cf_group_2022-{date_month}-{date_day}.nc', engine='cfgrib')
    # (time, step, latitude, longitude)
    cf = cf.sel(time=date)
    cf = cf.expand_dims(number=[0], axis=0)
    cf = cf.rename({'step': 'lead', 'latitude': 'lat', 'longitude': 'lon'})

    # 打开prcp pf数据
    pf = xr.open_dataarray(f'/mnt/sdk/ECMWF_0p25grid_fcst_CONUS/tmin/pf_grouped/ECMWF_tmin_pf_group_2022-{date_month}-{date_day}.nc', engine='cfgrib')
    # (number, step, latitude, longitude)
    pf = pf.sel(time=date)
    pf = pf.rename({'step': 'lead', 'latitude': 'lat', 'longitude': 'lon'})

    # 拼接cf和pf
    f = xr.concat([cf, pf], dim='number')  # (number, lead, lat, lon)
    f = f.transpose('number', 'lead', 'lat', 'lon').astype(np.float32)
    
    # =========================
    # 6小时最低温 -> 日最低温（先格点上做）
    # =========================
    f_daily_min = sixhourly_to_daily_tmin(
        f,
        n_days=30,
        steps_per_day=4,
        first_lead_is_zero=False  
    )
    # -> (number, lead, lat, lon), 单位 degC

    # =========================
    # 再做流域面积加权平均
    # =========================
    f_AreaWeighted = xr.dot(f_daily_min, weights_da, dims=['lat', 'lon'])  # (number, lead, basin_id)
    f_AreaWeighted = f_AreaWeighted.transpose('number', 'lead', 'basin_id').astype(np.float32)

    # =========================
    # 聚合成不同时间尺度（平均最低温）
    # =========================
    for tscale, cfg in tscale_cfg.items():
        da_tscale = aggregate_daily_tmin_to_timescale(
            daily_tmin_da=f_AreaWeighted,
            window=cfg['window'],
            total_days=cfg['total_days'],
            lead_labels=cfg['lead_labels']
        )

        da_tscale = da_tscale.expand_dims(issuetime=[date])
        da_tscale = da_tscale.transpose('issuetime', 'number', 'lead', 'basin_id')
        da_tscale.name = 'tmin'

        result_dict[tscale].append(da_tscale)

    cf.close()
    pf.close()


# =========================
# 保存7个nc文件
# =========================
out_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/01_ECMWF_basin_timescales/'
os.makedirs(out_dir, exist_ok=True)

for tscale in tscale_cfg.keys():
    da_all = xr.concat(result_dict[tscale], dim='issuetime')
    da_all = da_all.sortby('issuetime')
    da_all = da_all.transpose('issuetime', 'number', 'lead', 'basin_id')
    da_all.name = 'tmin'
    da_all.attrs['description'] = f'ECMWF basin-averaged mean daily minimum temperature at {tscale} timescale'
    da_all.attrs['units'] = 'degC'

    out_file = os.path.join(
        out_dir,
        f'ECMWF_basin_meanTmin_{tscale}_{year_range[0]}_{year_range[-1]}.nc'
    )

    da_all.to_netcdf(
        out_file,
        encoding={'tmin': {'zlib': True, 'complevel': 4, 'dtype': 'float32'}}
    )

    print(f'Saved: {out_file}')





# %%
