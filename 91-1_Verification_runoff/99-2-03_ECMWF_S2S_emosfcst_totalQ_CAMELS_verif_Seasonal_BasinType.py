#%%
import os
import sys
import numpy as np
import pandas as pd
import xarray as xr
sys.path.append('/home/liusy')
from pyNMME import module_verification


"""
不同时间尺度的累积降水 -> 累积径流预报技能评价
新增：
1. 按目标预报窗口中心日划分 warm/cold season；
2. 按 CAMELS frac_snow 将流域划分为 snow/rain/mixed；
3. 输出评价指标维度：season, lead, basin_id, basin_type。

注意：
- 每个 basin 只属于一个 basin_type，因此在 basin_type 维度中，
  只有对应类型的切片有值，其他 basin_type 为 NaN。
- 如果需要重新加入 year 维度，建议在 season 循环外再加 year_mask，
  但分季节主分析通常 AllYears 样本量更稳定。
"""



# ============================================================
# 1. 基本设置
# ============================================================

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

tscale_to_acc_days = {
    'daily': 1,
    '3days': 3,
    '5days': 5,
    'weekly': 7,
    'biweekly': 14,
    '3weeks': 21,
    '4weeks': 28,
}

# season 定义：按目标窗口中心日期的月份划分
season_list = ['warm', 'cold']
warm_months = [4, 5, 6, 7, 8, 9]

# basin_type 定义
basin_type_list = ['snow', 'rain', 'mixed']

# basin_type 分类方法：
#   'quantile': 上 30% 为 snow，下 30% 为 rain，中间为 mixed；推荐用于统计对比
#   'fixed': frac_snow >= 0.5 为 snow，frac_snow <= 0.1 为 rain，中间为 mixed
basin_type_method = 'quantile'
snow_quantile = 0.70
rain_quantile = 0.30
snow_fixed_threshold = 0.50
rain_fixed_threshold = 0.10

# 至少需要多少个样本才计算指标。分季节以后样本量会减少，建议至少 10 或 20。
min_samples = 10

# 路径设置
basin_coord_path = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/guage_coords.csv'
camels_clim_path = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/camels_attributes_v2.0/camels_clim.txt'
obs_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/camels_usgs_streamflow_mmd/'
savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/ECMWF_S2S_emosfcst_CAMELS_Seasonal_BasinType/'
os.makedirs(savedir, exist_ok=True)


# ============================================================
# 2. 工具函数
# ============================================================

def read_camels_clim(path):
    """读取 CAMELS clim 属性文件，兼容分号分隔和空白分隔。"""
    df = pd.read_csv(path, sep=';')
    if len(df.columns) == 1:
        df = pd.read_csv(path, delim_whitespace=True)
    return df


def get_target_center_offset_days(tscale, lead_index):
    """
    根据时间尺度和 lead 序号，返回目标窗口中心日相对于 issuetime 的偏移天数。

    例子：
    daily lead-10      -> day 10
    3days lead-1      -> days 1-3, center day 2
    weekly lead-2     -> days 8-14, center day 11
    4weeks lead-1     -> days 1-28, center day 14
    """
    acc_days = tscale_to_acc_days[tscale]
    start_day = (lead_index - 1) * acc_days + 1
    end_day = lead_index * acc_days
    center_day = int(np.floor((start_day + end_day) / 2.0))
    return center_day


def get_season_mask_from_target_center(issuetime_values, tscale, lead_index):
    """按目标窗口中心日期划分 warm/cold。"""
    center_offset_days = get_target_center_offset_days(tscale, lead_index)
    issue_time = pd.to_datetime(issuetime_values)
    target_center_time = issue_time + pd.to_timedelta(center_offset_days, unit='D')
    target_month = target_center_time.month

    warm_mask = np.isin(target_month, warm_months)
    cold_mask = ~warm_mask

    return {
        'warm': warm_mask,
        'cold': cold_mask,
    }


def classify_basin_type(basin_id, camels_clim_path):
    """根据 frac_snow 将 basin 划分为 snow/rain/mixed。"""
    clim_df = read_camels_clim(camels_clim_path)

    if 'gauge_id' not in clim_df.columns:
        raise ValueError(f'Cannot find column gauge_id in {camels_clim_path}')
    if 'frac_snow' not in clim_df.columns:
        raise ValueError(f'Cannot find column frac_snow in {camels_clim_path}')

    clim_df['gauge_id'] = clim_df['gauge_id'].astype(str).str.zfill(8)

    basin_df = pd.DataFrame({'basin_id': basin_id})
    basin_df = basin_df.merge(
        clim_df[['gauge_id', 'frac_snow']],
        left_on='basin_id',
        right_on='gauge_id',
        how='left'
    )

    if basin_type_method == 'quantile':
        rain_thr = basin_df['frac_snow'].quantile(rain_quantile)
        snow_thr = basin_df['frac_snow'].quantile(snow_quantile)
    elif basin_type_method == 'fixed':
        rain_thr = rain_fixed_threshold
        snow_thr = snow_fixed_threshold
    else:
        raise ValueError("basin_type_method should be 'quantile' or 'fixed'.")

    basin_df['basin_type'] = 'mixed'
    basin_df.loc[basin_df['frac_snow'] <= rain_thr, 'basin_type'] = 'rain'
    basin_df.loc[basin_df['frac_snow'] >= snow_thr, 'basin_type'] = 'snow'

    # 如果个别流域缺失 frac_snow，这里保守归为 mixed，避免丢失 basin_id 维度
    basin_df.loc[basin_df['frac_snow'].isna(), 'basin_type'] = 'mixed'

    basin_type_arr = basin_df['basin_type'].values
    frac_snow_arr = basin_df['frac_snow'].values.astype(np.float32)

    print('Basin type thresholds:')
    print(f'  rain threshold = {rain_thr:.4f}')
    print(f'  snow threshold = {snow_thr:.4f}')
    print('Basin type counts:')
    print(basin_df['basin_type'].value_counts(dropna=False))

    return basin_type_arr, frac_snow_arr, rain_thr, snow_thr


def drop_invalid_samples(q_pred_arr, q_obs_arr):
    """去掉 obs 为 NaN、或该时次所有集合预报均为 NaN 的样本。"""
    q_pred_arr = np.asarray(q_pred_arr)
    q_obs_arr = np.asarray(q_obs_arr)

    obs_valid = np.isfinite(q_obs_arr)

    if q_pred_arr.ndim == 1:
        pred_valid = np.isfinite(q_pred_arr)
    else:
        # 除第 0 维 time/issuetime 外，其他维度通常是 ens/number
        pred_valid = np.any(
            np.isfinite(q_pred_arr),
            axis=tuple(range(1, q_pred_arr.ndim))
        )

    valid_mask = obs_valid & pred_valid
    return q_pred_arr[valid_mask], q_obs_arr[valid_mask]


def safe_metric(func, q_pred_arr, q_obs_arr, default=np.nan):
    """避免某个 basin/season 样本异常时中断整个脚本。"""
    try:
        return func(q_pred_arr, q_obs_arr)
    except Exception:
        return default


def make_base_dataarray(data, metric_name, lead, basin_id, basin_type_arr, frac_snow_arr, attrs_extra=None):
    """构造 season, lead, basin_id, basin_type 维度的 DataArray。"""
    da = xr.DataArray(
        data,
        coords={
            'season': season_list,
            'lead': lead,
            'basin_id': basin_id,
            'basin_type': basin_type_list,
            # 以下两个是 basin_id 维度上的辅助坐标，方便后续筛选或检查
            'basin_type_of_basin': ('basin_id', basin_type_arr),
            'frac_snow': ('basin_id', frac_snow_arr),
        },
        dims=['season', 'lead', 'basin_id', 'basin_type'],
        name=metric_name
    )

    da.attrs['season_definition'] = 'warm: Apr-Sep; cold: Oct-Mar, based on target-window center date'
    da.attrs['basin_type_definition'] = basin_type_method
    da.attrs['note'] = 'For each basin_id, values are only stored under its own basin_type slice; other basin_type slices are NaN.'

    if attrs_extra is not None:
        da.attrs.update(attrs_extra)

    return da


# ============================================================
# 3. 读取 basin_id 和 basin_type
# ============================================================

basin_id_csv = pd.read_csv(basin_coord_path)
basin_id_csv['gauge_id'] = basin_id_csv['gauge_id'].astype(str).str.zfill(8)
basin_id = basin_id_csv['gauge_id'].values
nbasin = len(basin_id)

basin_type_arr, frac_snow_arr, rain_thr, snow_thr = classify_basin_type(
    basin_id=basin_id,
    camels_clim_path=camels_clim_path
)

basin_type_to_index = {bt: i for i, bt in enumerate(basin_type_list)}
basin_type_index_arr = np.array([basin_type_to_index[bt] for bt in basin_type_arr], dtype=np.int32)


# ============================================================
# 4. 主循环：time scale -> lead -> season -> basin
# ============================================================

for t in range(len(tscale_list)):

    tscale = tscale_list[t]
    lead_name = lead_name_list[t]
    lead = lead_list_list[t]
    nlead = len(lead)

    print(f'\n===================== {tscale} | {lead_name} =====================')

    # 读取预报径流
    pred_dir = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/02-2_LSTM_EMOSForcing_Fcst/{tscale}/Output/q_pred/'
    q_pred = xr.open_dataarray(pred_dir + 'q_pred.nc')   # basin, issuetime, ens/number, lead

    # 读取观测径流
    q_obs = xr.open_dataarray(obs_dir + f'camels_{tscale}_{lead_name}_totalQ_mmd_1980-2014.nc')  # basin, issuetime, lead

    # 输出数组：season, lead, basin_id, basin_type
    base_shape = (len(season_list), nlead, nbasin, len(basin_type_list))

    pcc = np.full(base_shape, np.nan, dtype=np.float32)
    rb = np.full(base_shape, np.nan, dtype=np.float32)
    nse = np.full(base_shape, np.nan, dtype=np.float32)
    kge = np.full(base_shape, np.nan, dtype=np.float32)
    crps = np.full(base_shape, np.nan, dtype=np.float32)
    bs = np.full(base_shape + (4,), np.nan, dtype=np.float32)
    bias = np.full(base_shape + (4,), np.nan, dtype=np.float32)   # RMSE, NRMSE, MAE, NMAE

    ths = [10, 33.3, 66.7, 90]
    event = ['left', 'left', 'right', 'right']

    # 预见期循环
    for l in range(nlead):
        _l = lead[l]
        lead_index = l + 1

        # 先对齐该 lead 下预报和观测的 issuetime
        q_pred_l = q_pred.sel(lead=_l)
        q_obs_l = q_obs.sel(lead=_l)

        common_times = np.intersect1d(q_pred_l.issuetime.values, q_obs_l.issuetime.values)
        if len(common_times) == 0:
            print(f'No common issuetime for {tscale}, {_l}. Skip.')
            continue

        q_pred_l = q_pred_l.sel(issuetime=common_times)
        q_obs_l = q_obs_l.sel(issuetime=common_times)

        season_mask_dict = get_season_mask_from_target_center(
            issuetime_values=common_times,
            tscale=tscale,
            lead_index=lead_index
        )

        # 季节循环
        for s, season in enumerate(season_list):
            season_mask = season_mask_dict[season]
            nsample_raw = int(season_mask.sum())

            if nsample_raw < min_samples:
                print(f'{tscale} | {_l} | {season}: sample size {nsample_raw} < {min_samples}. Skip.')
                continue

            q_pred_s = q_pred_l.isel(issuetime=season_mask)
            q_obs_s = q_obs_l.isel(issuetime=season_mask)

            # 流域循环
            for b in range(nbasin):
                _basin_id = basin_id[b]
                bt_i = basin_type_index_arr[b]

                q_pred_1basin_arr = q_pred_s.sel(basin=_basin_id).values
                q_obs_1basin_arr = q_obs_s.sel(basin=_basin_id).values

                q_pred_1basin_arr, q_obs_1basin_arr = drop_invalid_samples(
                    q_pred_1basin_arr,
                    q_obs_1basin_arr
                )

                if q_obs_1basin_arr.size < min_samples:
                    continue

                # 如果观测完全无变化，NSE/KGE 等指标没有稳定意义，这里跳过
                if np.nanstd(q_obs_1basin_arr) == 0:
                    continue

                pcc[s, l, b, bt_i] = safe_metric(module_verification.pcc, q_pred_1basin_arr, q_obs_1basin_arr)
                rb[s, l, b, bt_i] = safe_metric(module_verification.rb, q_pred_1basin_arr, q_obs_1basin_arr)
                nse[s, l, b, bt_i] = safe_metric(module_verification.nse, q_pred_1basin_arr, q_obs_1basin_arr)
                kge[s, l, b, bt_i] = safe_metric(module_verification.kge, q_pred_1basin_arr, q_obs_1basin_arr)

                crps_tmp = safe_metric(module_verification.crps, q_pred_1basin_arr, q_obs_1basin_arr)
                if np.ndim(crps_tmp) > 0:
                    crps[s, l, b, bt_i] = np.nanmean(crps_tmp)
                else:
                    crps[s, l, b, bt_i] = crps_tmp

                for i_ths in range(4):
                    bs[s, l, b, bt_i, i_ths] = safe_metric(
                        lambda pred, obs, th=ths[i_ths], ev=event[i_ths]: module_verification.bs(pred, obs, th, ev),
                        q_pred_1basin_arr,
                        q_obs_1basin_arr
                    )

                bias[s, l, b, bt_i, 0] = safe_metric(module_verification.rmse, q_pred_1basin_arr, q_obs_1basin_arr)
                bias[s, l, b, bt_i, 1] = safe_metric(module_verification.nrmse, q_pred_1basin_arr, q_obs_1basin_arr)
                bias[s, l, b, bt_i, 2] = safe_metric(module_verification.mae, q_pred_1basin_arr, q_obs_1basin_arr)
                bias[s, l, b, bt_i, 3] = safe_metric(module_verification.nmae, q_pred_1basin_arr, q_obs_1basin_arr)

            print(f'{tscale} | {_l} | {season} | raw samples: {nsample_raw} has completed.')


    # ============================================================
    # 5. 保存结果
    # ============================================================

    attrs_extra = {
        'rain_frac_snow_threshold': float(rain_thr),
        'snow_frac_snow_threshold': float(snow_thr),
        'min_samples': int(min_samples),
        'tscale': tscale,
        'lead_name': lead_name,
    }

    pcc_da = make_base_dataarray(pcc, 'pcc', lead, basin_id, basin_type_arr, frac_snow_arr, attrs_extra)
    pcc_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_pcc_{tscale}_{lead_name}_totalQ(mm)_Seasonal_BasinType_2010-2013.nc')

    rb_da = make_base_dataarray(rb, 'rb', lead, basin_id, basin_type_arr, frac_snow_arr, attrs_extra)
    rb_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_rb_{tscale}_{lead_name}_totalQ(mm)_Seasonal_BasinType_2010-2013.nc')

    nse_da = make_base_dataarray(nse, 'nse', lead, basin_id, basin_type_arr, frac_snow_arr, attrs_extra)
    nse_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_nse_{tscale}_{lead_name}_totalQ(mm)_Seasonal_BasinType_2010-2013.nc')

    kge_da = make_base_dataarray(kge, 'kge', lead, basin_id, basin_type_arr, frac_snow_arr, attrs_extra)
    kge_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_kge_{tscale}_{lead_name}_totalQ(mm)_Seasonal_BasinType_2010-2013.nc')

    crps_da = make_base_dataarray(crps, 'crps', lead, basin_id, basin_type_arr, frac_snow_arr, attrs_extra)
    crps_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_crps_{tscale}_{lead_name}_totalQ(mm)_Seasonal_BasinType_2010-2013.nc')

    bs_da = xr.DataArray(
        bs,
        coords={
            'season': season_list,
            'lead': lead,
            'basin_id': basin_id,
            'basin_type': basin_type_list,
            'threshold': ths,
            'basin_type_of_basin': ('basin_id', basin_type_arr),
            'frac_snow': ('basin_id', frac_snow_arr),
        },
        dims=['season', 'lead', 'basin_id', 'basin_type', 'threshold'],
        name='bs'
    )
    bs_da.attrs.update(attrs_extra)
    bs_da.attrs['season_definition'] = 'warm: Apr-Sep; cold: Oct-Mar, based on target-window center date'
    bs_da.attrs['note'] = 'For each basin_id, values are only stored under its own basin_type slice; other basin_type slices are NaN.'
    bs_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_bs_{tscale}_{lead_name}_totalQ(mm)_Seasonal_BasinType_2010-2013.nc')

    bias_da = xr.DataArray(
        bias,
        coords={
            'season': season_list,
            'lead': lead,
            'basin_id': basin_id,
            'basin_type': basin_type_list,
            'metric': ['RMSE', 'NRMSE', 'MAE', 'NMAE'],
            'basin_type_of_basin': ('basin_id', basin_type_arr),
            'frac_snow': ('basin_id', frac_snow_arr),
        },
        dims=['season', 'lead', 'basin_id', 'basin_type', 'metric'],
        name='bias'
    )
    bias_da.attrs.update(attrs_extra)
    bias_da.attrs['season_definition'] = 'warm: Apr-Sep; cold: Oct-Mar, based on target-window center date'
    bias_da.attrs['note'] = 'For each basin_id, values are only stored under its own basin_type slice; other basin_type slices are NaN.'
    bias_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_bias_{tscale}_{lead_name}_totalQ(mm)_Seasonal_BasinType_2010-2013.nc')

    q_pred.close()
    q_obs.close()

    print(f'{tscale} done!')

print('All done!')




# %%
