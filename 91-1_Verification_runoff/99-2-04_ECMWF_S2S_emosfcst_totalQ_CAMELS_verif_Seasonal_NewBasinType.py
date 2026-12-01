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

本版本修改：
1. 仍按目标预报窗口中心日划分 warm/cold season；
2. 按 Stein et al. 的 climate type 规则，使用 CAMELS frac_snow 和 aridity
   将流域划分为 wet / dry / snow；
3. 输出评价指标维度：season, lead, basin_id, climate_type。

分类规则：
- snow: frac_snow > 0.20，不再受 aridity 限制；
- wet : frac_snow <= 0.20 且 aridity < 1.00；
- dry : frac_snow <= 0.20 且 aridity >= 1.00。

注意：
- 每个 basin 只属于一个 climate_type，因此在 climate_type 维度中，
  只有对应类型的切片有值，其他 climate_type 为 NaN。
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

# Stein climate type 定义
# 这里保留 wet, dry, snow 的顺序，便于后续图纸中按 wet-dry-snow 展示。
climate_type_list = ['wet', 'dry', 'snow']

# Stein climate type 阈值
snow_frac_snow_threshold = 0.20
aridity_threshold = 1.00

# 至少需要多少个样本才计算指标。分季节以后样本量会减少，建议至少 10 或 20。
min_samples = 10

# 路径设置
basin_coord_path = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/guage_coords.csv'
camels_clim_path = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/camels_attributes_v2.0/camels_clim.txt'
obs_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/camels_usgs_streamflow_mmd/'
savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/ECMWF_S2S_emosfcst_CAMELS_Seasonal_NewBasinType/'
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


def classify_climate_type_stein(basin_id, camels_clim_path):
    """根据 CAMELS frac_snow 和 aridity 将 basin 划分为 wet/dry/snow。"""
    clim_df = read_camels_clim(camels_clim_path)

    required_cols = ['gauge_id', 'frac_snow', 'aridity']
    missing_cols = [c for c in required_cols if c not in clim_df.columns]
    if len(missing_cols) > 0:
        raise ValueError(f'Cannot find columns {missing_cols} in {camels_clim_path}')
    
    clim_df['gauge_id'] = clim_df['gauge_id'].astype(str).str.zfill(8)

    basin_df = pd.DataFrame({'basin_id': basin_id})
    basin_df = basin_df.merge(
        clim_df[['gauge_id', 'frac_snow', 'aridity']],
        left_on='basin_id',
        right_on='gauge_id',
        how='left'
    )

    # 确保数值型，避免 camels_clim.txt 读取为字符串后比较出错。
    basin_df['frac_snow'] = pd.to_numeric(basin_df['frac_snow'], errors='coerce')
    basin_df['aridity'] = pd.to_numeric(basin_df['aridity'], errors='coerce')

    # 分类属性缺失时直接报错，避免静默归类造成后续统计偏差。
    missing_attr = basin_df['frac_snow'].isna() | basin_df['aridity'].isna()
    if missing_attr.any():
        raise ValueError(
            f'frac_snow or aridity is missing for {len(missing_ids)} basins. '
            f'Examples: {missing_ids[:10]}'
        )

    basin_df['climate_type'] = 'wet'
    snow_mask = basin_df['frac_snow'] > snow_frac_snow_threshold
    dry_mask = (~snow_mask) & (basin_df['aridity'] >= aridity_threshold)
    wet_mask = (~snow_mask) & (basin_df['aridity'] < aridity_threshold)

    basin_df.loc[snow_mask, 'climate_type'] = 'snow'
    basin_df.loc[dry_mask, 'climate_type'] = 'dry'
    basin_df.loc[wet_mask, 'climate_type'] = 'wet'

    climate_type_arr = basin_df['climate_type'].values
    frac_snow_arr = basin_df['frac_snow'].values.astype(np.float32)
    aridity_arr = basin_df['aridity'].values.astype(np.float32)

    print('Stein climate type thresholds:')
    print(f'  snow if frac_snow > {snow_frac_snow_threshold:.2f}')
    print(f'  wet  if frac_snow <= {snow_frac_snow_threshold:.2f} and aridity < {aridity_threshold:.2f}')
    print(f'  dry  if frac_snow <= {snow_frac_snow_threshold:.2f} and aridity >= {aridity_threshold:.2f}')
    print('Climate type counts:')
    print(basin_df['climate_type'].value_counts(dropna=False).reindex(climate_type_list))

    return climate_type_arr, frac_snow_arr, aridity_arr, basin_df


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


def make_base_dataarray(data, metric_name, lead, basin_id, climate_type_arr,
                        frac_snow_arr, aridity_arr, attrs_extra=None):
    """构造 season, lead, basin_id, climate_type 维度的 DataArray。"""
    da = xr.DataArray(
        data,
        coords={
            'season': season_list,
            'lead': lead,
            'basin_id': basin_id,
            'climate_type': climate_type_list,
            # 以下是 basin_id 维度上的辅助坐标，方便后续筛选或检查。
            'climate_type_of_basin': ('basin_id', climate_type_arr),
            'frac_snow': ('basin_id', frac_snow_arr),
            'aridity': ('basin_id', aridity_arr),
        },
        dims=['season', 'lead', 'basin_id', 'climate_type'],
        name=metric_name
    )

    da.attrs['season_definition'] = 'warm: Apr-Sep; cold: Oct-Mar, based on target-window center date'
    da.attrs['climate_type_definition'] = (
        'Stein-style rule using CAMELS frac_snow and aridity: '
        'snow if frac_snow > 0.20; wet if frac_snow <= 0.20 and aridity < 1.00; '
        'dry if frac_snow <= 0.20 and aridity >= 1.00.'
    )
    da.attrs['note'] = 'For each basin_id, values are only stored under its own climate_type slice; other climate_type slices are NaN.'

    if attrs_extra is not None:
        da.attrs.update(attrs_extra)

    return da


# ============================================================
# 3. 读取 basin_id 和 climate_type
# ============================================================

basin_id_csv = pd.read_csv(basin_coord_path)
basin_id_csv['gauge_id'] = basin_id_csv['gauge_id'].astype(str).str.zfill(8)
basin_id = basin_id_csv['gauge_id'].values
nbasin = len(basin_id)

climate_type_arr, frac_snow_arr, aridity_arr, basin_climate_df = classify_climate_type_stein(
    basin_id=basin_id,
    camels_clim_path=camels_clim_path
)

# 保存一份流域分类表，供后续二维响应曲面拟合和归因分析直接复用。
basin_climate_df.to_csv(
    os.path.join(savedir, 'CAMELS_basin_climate_type_Stein_fracSnow_aridity.csv'),
    index=False
)

climate_type_to_index = {ct: i for i, ct in enumerate(climate_type_list)}
climate_type_index_arr = np.array([climate_type_to_index[ct] for ct in climate_type_arr], dtype=np.int32)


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

    # 输出数组：season, lead, basin_id, climate_type
    base_shape = (len(season_list), nlead, nbasin, len(climate_type_list))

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
                ct_i = climate_type_index_arr[b]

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

                pcc[s, l, b, ct_i] = safe_metric(module_verification.pcc, q_pred_1basin_arr, q_obs_1basin_arr)
                rb[s, l, b, ct_i] = safe_metric(module_verification.rb, q_pred_1basin_arr, q_obs_1basin_arr)
                nse[s, l, b, ct_i] = safe_metric(module_verification.nse, q_pred_1basin_arr, q_obs_1basin_arr)
                kge[s, l, b, ct_i] = safe_metric(module_verification.kge, q_pred_1basin_arr, q_obs_1basin_arr)

                crps_tmp = safe_metric(module_verification.crps, q_pred_1basin_arr, q_obs_1basin_arr)
                if np.ndim(crps_tmp) > 0:
                    crps[s, l, b, ct_i] = np.nanmean(crps_tmp)
                else:
                    crps[s, l, b, ct_i] = crps_tmp

                for i_ths in range(4):
                    bs[s, l, b, ct_i, i_ths] = safe_metric(
                        lambda pred, obs, th=ths[i_ths], ev=event[i_ths]: module_verification.bs(pred, obs, th, ev),
                        q_pred_1basin_arr,
                        q_obs_1basin_arr
                    )

                bias[s, l, b, ct_i, 0] = safe_metric(module_verification.rmse, q_pred_1basin_arr, q_obs_1basin_arr)
                bias[s, l, b, ct_i, 1] = safe_metric(module_verification.nrmse, q_pred_1basin_arr, q_obs_1basin_arr)
                bias[s, l, b, ct_i, 2] = safe_metric(module_verification.mae, q_pred_1basin_arr, q_obs_1basin_arr)
                bias[s, l, b, ct_i, 3] = safe_metric(module_verification.nmae, q_pred_1basin_arr, q_obs_1basin_arr)

            print(f'{tscale} | {_l} | {season} | raw samples: {nsample_raw} has completed.')


    # ============================================================
    # 5. 保存结果
    # ============================================================

    attrs_extra = {
        'stein_snow_frac_snow_threshold': float(snow_frac_snow_threshold),
        'stein_aridity_threshold': float(aridity_threshold),
        'min_samples': int(min_samples),
        'tscale': tscale,
        'lead_name': lead_name,
    }

    pcc_da = make_base_dataarray(pcc, 'pcc', lead, basin_id, climate_type_arr, frac_snow_arr, aridity_arr, attrs_extra)
    pcc_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_pcc_{tscale}_{lead_name}_totalQ(mm)_Seasonal_ClimateType_Stein_2010-2013.nc')

    rb_da = make_base_dataarray(rb, 'rb', lead, basin_id, climate_type_arr, frac_snow_arr, aridity_arr, attrs_extra)
    rb_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_rb_{tscale}_{lead_name}_totalQ(mm)_Seasonal_ClimateType_Stein_2010-2013.nc')

    nse_da = make_base_dataarray(nse, 'nse', lead, basin_id, climate_type_arr, frac_snow_arr, aridity_arr, attrs_extra)
    nse_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_nse_{tscale}_{lead_name}_totalQ(mm)_Seasonal_ClimateType_Stein_2010-2013.nc')

    kge_da = make_base_dataarray(kge, 'kge', lead, basin_id, climate_type_arr, frac_snow_arr, aridity_arr, attrs_extra)
    kge_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_kge_{tscale}_{lead_name}_totalQ(mm)_Seasonal_ClimateType_Stein_2010-2013.nc')

    crps_da = make_base_dataarray(crps, 'crps', lead, basin_id, climate_type_arr, frac_snow_arr, aridity_arr, attrs_extra)
    crps_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_crps_{tscale}_{lead_name}_totalQ(mm)_Seasonal_ClimateType_Stein_2010-2013.nc')

    bs_da = xr.DataArray(
        bs,
        coords={
            'season': season_list,
            'lead': lead,
            'basin_id': basin_id,
            'climate_type': climate_type_list,
            'threshold': ths,
            'climate_type_of_basin': ('basin_id', climate_type_arr),
            'frac_snow': ('basin_id', frac_snow_arr),
            'aridity': ('basin_id', aridity_arr),
        },
        dims=['season', 'lead', 'basin_id', 'climate_type', 'threshold'],
        name='bs'
    )
    bs_da.attrs.update(attrs_extra)
    bs_da.attrs['season_definition'] = 'warm: Apr-Sep; cold: Oct-Mar, based on target-window center date'
    bs_da.attrs['climate_type_definition'] = (
        'Stein-style rule using CAMELS frac_snow and aridity: '
        'snow if frac_snow > 0.20; wet if frac_snow <= 0.20 and aridity < 1.00; '
        'dry if frac_snow <= 0.20 and aridity >= 1.00.'
    )
    bs_da.attrs['note'] = 'For each basin_id, values are only stored under its own climate_type slice; other climate_type slices are NaN.'
    bs_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_bs_{tscale}_{lead_name}_totalQ(mm)_Seasonal_ClimateType_Stein_2010-2013.nc')

    bias_da = xr.DataArray(
        bias,
        coords={
            'season': season_list,
            'lead': lead,
            'basin_id': basin_id,
            'climate_type': climate_type_list,
            'metric': ['RMSE', 'NRMSE', 'MAE', 'NMAE'],
            'climate_type_of_basin': ('basin_id', climate_type_arr),
            'frac_snow': ('basin_id', frac_snow_arr),
            'aridity': ('basin_id', aridity_arr),
        },
        dims=['season', 'lead', 'basin_id', 'climate_type', 'metric'],
        name='bias'
    )
    bias_da.attrs.update(attrs_extra)
    bias_da.attrs['season_definition'] = 'warm: Apr-Sep; cold: Oct-Mar, based on target-window center date'
    bias_da.attrs['climate_type_definition'] = (
        'Stein-style rule using CAMELS frac_snow and aridity: '
        'snow if frac_snow > 0.20; wet if frac_snow <= 0.20 and aridity < 1.00; '
        'dry if frac_snow <= 0.20 and aridity >= 1.00.'
    )
    bias_da.attrs['note'] = 'For each basin_id, values are only stored under its own climate_type slice; other climate_type slices are NaN.'
    bias_da.to_netcdf(savedir + f'ECMWFemosfcst_CAMELS_bias_{tscale}_{lead_name}_totalQ(mm)_Seasonal_ClimateType_Stein_2010-2013.nc')

    q_pred.close()
    q_obs.close()

    print(f'{tscale} done!')

print('All done!')





# %%
