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
def cumulative_to_daily(cum_da, max_day=30):
    """
    将逐 lead 累积srad转换为逐日srad。
    输入:
        cum_da: (number, lead, basin_id), 且 lead=1,2,3,... 表示从起报到该 lead 的累积srad
    输出:
        daily_da: (number, lead, basin_id)，表示每一天的降水
    """
    # 只保留前 max_day 天
    cum_da = cum_da.sel(lead=np.arange(1, max_day + 1))

    # daily(lead=1) = cum(lead=1)
    # daily(lead=n) = cum(n) - cum(n-1)
    daily_da = cum_da - cum_da.shift(lead=1, fill_value=0)

    # 理论上不应出现负值；若有插值/数值误差，截断为0
    daily_da = daily_da.clip(min=0)

    return daily_da.astype(np.float32)


def aggregate_daily_to_timescale(daily_da, window, total_days, lead_labels):
    """
    将逐日srad按给定窗口重新累加，然后计算该时间窗口内的累积srad。
    例如:
        window=3, total_days=30 -> 1-3, 4-6, ..., 28-30
    输入:
        daily_da: (number, lead, basin_id), lead 为逐日 lead（1~30）
    输出:
        out_da: (number, lead, basin_id), 其中 lead 已变成如 ['3days-1', '3days-2', ...]
    """
    out_list = []

    for label, start_day in zip(lead_labels, range(1, total_days + 1, window)):
        end_day = start_day + window - 1
        da_one = daily_da.sel(lead=slice(start_day, end_day)).sum(dim='lead')
        da_one = da_one.expand_dims(lead=[label])   # 给这一段新的 lead 名称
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
weights_da = xr.open_dataarray('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/ECMWF_fcst_basin_grid_weight.nc')
weights_da.close()
# 流域编号
basin_ids = weights_da['basin_id'].values

# 流域分类
basin_id_dict = np.load('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/basin_id_classifier_dict.npy', allow_pickle=True).item()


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

    # 预报期：
    fcst_dates = pd.date_range(
        start=date + pd.Timedelta(days=1), 
        periods=30, 
        freq='D'
    )

    # 打开srad cf数据
    cf = xr.open_dataarray(f'/mnt/sdk/ECMWF_0p25grid_fcst_CONUS/srad/cf_grouped/ECMWF_srad_cf_group_2022-{date_month}-{date_day}.nc', engine='cfgrib').\
        isel(step=np.arange(31))
    # (time, step, latitude, longitude)
    cf = cf.sel(time=date)
    cf = cf.expand_dims(number=[0], axis=0)
    cf = cf.assign_coords(step=np.arange(1, 32))
    cf = cf.rename({'step': 'lead', 'latitude': 'lat', 'longitude': 'lon'})

    # 打开srad pf数据
    pf = xr.open_dataarray(f'/mnt/sdk/ECMWF_0p25grid_fcst_CONUS/srad/pf_grouped/ECMWF_srad_pf_group_2022-{date_month}-{date_day}.nc', engine='cfgrib').\
        isel(step=np.arange(1,32))   # 去掉第一个预见期（0days无数据）
    # (number, step, latitude, longitude)
    pf = pf.sel(time=date)
    pf = pf.assign_coords(step=np.arange(1, 32))
    pf = pf.rename({'step': 'lead', 'latitude': 'lat', 'longitude': 'lon'})

    # 拼接cf和pf
    f = xr.concat([cf, pf], dim='number')  # (number, lead, lat, lon)
    f = f.transpose('number', 'lead', 'lat', 'lon').astype(np.float32)
    # 最小值设为0
    f = f.clip(min=0)

    # 求流域平均
    f_AreaWeighted = xr.dot(f, weights_da, dims=['lat', 'lon'])  # (number, lead, basin_id)

    # 累积srad -> 逐日srad (只保留前30天)
    f_daily = cumulative_to_daily(f_AreaWeighted, max_day=30).astype(np.float32)
    # (number, lead, basin_id)

    # 单位转换！！重要！！
    f_daily_new = np.full_like(f_daily.values, np.nan, dtype=np.float32)
    # 流域循环
    for b in range(len(basin_ids)):
        _basin = basin_ids[b]
        # 读取当前流域的CAMELS DAYMET观测数据（读取dayl数据）
        camel_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/camels_basin_mean_forcing_daymet/'
        basin_classifier = next((k for k, v in basin_id_dict.items() if _basin in v), None)
        obs_forcing_filename = camel_dir + f'{basin_classifier}/{_basin}_lump_cida_forcing_leap.txt'
        obs_forcing = pd.read_csv(obs_forcing_filename, delim_whitespace=True, skiprows=3)
        # 将Year, Mnth, Day转换为datetime格式，以便后续的日期索引
        obs_forcing = obs_forcing.rename(columns={'Year': 'year', 'Mnth': 'month', 'Day': 'day'})
        obs_forcing['date'] = pd.to_datetime(obs_forcing[['year', 'month', 'day']])

        # srad的单位转换，需要将srad_fcst / dayl(日照时长，这里使用daymet的数据)
        dayl_fcst = obs_forcing.loc[obs_forcing['date'].isin(fcst_dates), 'dayl(s)'].values
        # srad_fcst = srad_fcst / dayl_fcst
        f_daily_new[:, :, b] = f_daily[:, :, b] / dayl_fcst

    f_daily_new_da = xr.DataArray(
        f_daily_new,
        coords={
            'number': f_daily['number'].values,
            'lead': f_daily['lead'].values,
            'basin_id': f_daily['basin_id'].values
        }, dims=['number', 'lead', 'basin_id']
    )

    # 聚合成不同时间尺度
    for tscale, cfg in tscale_cfg.items():
        da_tscale = aggregate_daily_to_timescale(
            daily_da=f_daily_new_da,
            window=cfg['window'],
            total_days=cfg['total_days'],
            lead_labels=cfg['lead_labels']
        )
        # 增加issuetime维度
        da_tscale = da_tscale.expand_dims(issuetime=[date])
        da_tscale = da_tscale.transpose('issuetime', 'number', 'lead', 'basin_id')
        da_tscale.name = 'srad'

        result_dict[tscale].append(da_tscale)

    cf.close()
    pf.close()




# =========================
# 7. 保存为7个nc文件
# =========================
out_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/01_ECMWF_basin_timescales/'
os.makedirs(out_dir, exist_ok=True)

for tscale in tscale_cfg.keys():
    da_all = xr.concat(result_dict[tscale], dim='issuetime')
    da_all = da_all.sortby('issuetime')
    da_all = da_all.transpose('issuetime', 'number', 'lead', 'basin_id')
    da_all.name = 'srad'

    da_all.attrs['description'] = f'ECMWF basin-accumulated srad forecast at {tscale} timescale'
    da_all.attrs['source'] = 'Converted from cumulative ECMWF srad forecast'
    da_all.attrs['years'] = f'{year_range[0]}-{year_range[-1]}'
    da_all.attrs['units'] = 'W/m2'

    out_file = os.path.join(
        out_dir,
        f'ECMWF_basin_totalSrad_{tscale}_{year_range[0]}_{year_range[-1]}.nc'
    )

    da_all.to_netcdf(
        out_file,
        encoding={'srad': {'zlib': True, 'complevel': 4, 'dtype': 'float32'}}
    )

    print(f'Saved: {out_file}')





# %%
