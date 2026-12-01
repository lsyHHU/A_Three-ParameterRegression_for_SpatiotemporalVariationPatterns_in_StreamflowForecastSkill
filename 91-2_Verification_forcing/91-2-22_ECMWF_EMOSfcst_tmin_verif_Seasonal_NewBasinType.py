#%%
import os
import sys
import multiprocessing as mp
from functools import partial

import numpy as np
import pandas as pd
import xarray as xr

sys.path.append('/home/liusy')
from pyNMME import module_verification


"""
ECMWF EMOS precipitation forecast verification for CAMELS basins
新增：
1. 按目标预报窗口中心日划分 warm/cold season；
2. 按 CAMELS frac_snow 将流域划分为 snow/rain/mixed；
3. 输出评价指标维度：season, lead, basin_id, basin_type；
4. 保留原始 prcp 脚本中的 FCST/OBS/CLIMA 三类输入，因此可以计算 CRPSS；
5. basin 循环使用多进程加速。

说明：
- 每个 basin 只属于一个 basin_type，因此输出中只有该 basin 对应的 basin_type 切片有值，
  其他 basin_type 切片为 NaN。
- season 按目标窗口中心日期划分，而不是按起报日期划分。
- 默认只计算 crpss；如需同时输出 pcc/rmse/rb/crps 等，可修改 metrics_to_calc。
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
dry_aridity_threshold = 1.00

# 至少需要多少个有效样本才计算指标
min_samples = 10

# 多进程数量。若服务器内存紧张，可改为 1。
n_processes = 8

# 需要计算的指标。
# 第一份原始脚本实际只输出 crpss，因此这里默认只计算 crpss。
# 可选项：'pcc', 'rmse', 'nrmse', 'rb', 'crps', 'crpss'
metrics_to_calc = ['crpss']

# 路径设置
basin_coord_path = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/guage_coords.csv'
camels_clim_path = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/camels_attributes_v2.0/camels_clim.txt'

fcst_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/98_EMOS_Results/00_nc_After_Schaake_Shuffle/'
obs_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/000_npy/camels/'
clima_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/01_CAMELS_obs_clima_100mem_nc/'

savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-2_Verification_forcing/91-2-22_ECMWF_EMOSfcst_tmin_verif_Seasonal_NewBasinType/'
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


def normalize_basin_ids(values):
    """统一 basin_id/gauge_id 为 8 位字符串。"""
    out = []
    for v in values:
        if isinstance(v, (bytes, np.bytes_)):
            v = v.decode()
        out.append(str(v).zfill(8))
    return np.asarray(out)


def get_target_center_offset_days(tscale, lead_index):
    """
    根据时间尺度和 lead 序号，返回目标窗口中心日相对于 issuetime 的偏移天数。

    例子：
    daily lead-10      -> day 10
    3days lead-1       -> days 1-3, center day 2
    weekly lead-2      -> days 8-14, center day 11
    4weeks lead-1      -> days 1-28, center day 14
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
    dry_mask = (~snow_mask) & (basin_df['aridity'] >= dry_aridity_threshold)
    wet_mask = (~snow_mask) & (basin_df['aridity'] < dry_aridity_threshold)

    basin_df.loc[snow_mask, 'climate_type'] = 'snow'
    basin_df.loc[dry_mask, 'climate_type'] = 'dry'
    basin_df.loc[wet_mask, 'climate_type'] = 'wet'

    climate_type_arr = basin_df['climate_type'].values
    frac_snow_arr = basin_df['frac_snow'].values.astype(np.float32)
    aridity_arr = basin_df['aridity'].values.astype(np.float32)

    print('Stein climate type thresholds:')
    print(f'  snow if frac_snow > {snow_frac_snow_threshold:.2f}')
    print(f'  wet  if frac_snow <= {snow_frac_snow_threshold:.2f} and aridity < {dry_aridity_threshold:.2f}')
    print(f'  dry  if frac_snow <= {snow_frac_snow_threshold:.2f} and aridity >= {dry_aridity_threshold:.2f}')
    print('Climate type counts:')
    print(basin_df['climate_type'].value_counts(dropna=False).reindex(climate_type_list))

    return climate_type_arr, frac_snow_arr, aridity_arr


def drop_invalid_samples_for_fcst_obs_clima(fcst_arr, obs_arr, clima_arr):
    """
    去掉 obs、fcst、clima 存在无效值的样本。

    输入：
    - fcst_arr:  shape = (ntime, nmember) 或 (ntime,)
    - obs_arr:   shape = (ntime,)
    - clima_arr: shape = (ntime, nmember) 或 (ntime,)
    """
    fcst_arr = np.asarray(fcst_arr)
    obs_arr = np.asarray(obs_arr)
    clima_arr = np.asarray(clima_arr)

    obs_valid = np.isfinite(obs_arr)

    if fcst_arr.ndim == 1:
        fcst_valid = np.isfinite(fcst_arr)
    else:
        fcst_valid = np.all(np.isfinite(fcst_arr), axis=tuple(range(1, fcst_arr.ndim)))

    if clima_arr.ndim == 1:
        clima_valid = np.isfinite(clima_arr)
    else:
        clima_valid = np.all(np.isfinite(clima_arr), axis=tuple(range(1, clima_arr.ndim)))

    valid_mask = obs_valid & fcst_valid & clima_valid
    return fcst_arr[valid_mask], obs_arr[valid_mask], clima_arr[valid_mask]


def safe_metric_2arg(func, pred_arr, obs_arr, default=np.nan):
    """避免某个 basin/season 样本异常时中断整个脚本。"""
    try:
        out = func(pred_arr, obs_arr)
        if np.ndim(out) > 0:
            return np.nanmean(out)
        return out
    except Exception:
        return default


def safe_metric_3arg(func, pred_arr, obs_arr, ref_arr, default=np.nan):
    """用于 skill(pred, obs, ref) 这类三输入指标。"""
    try:
        out = func(pred_arr, obs_arr, ref_arr)
        if np.ndim(out) > 0:
            return np.nanmean(out)
        return out
    except Exception:
        return default


def make_base_dataarray(data, metric_name, lead, basin_id, climate_type_arr, frac_snow_arr, aridity_arr, attrs_extra=None):
    """构造 season, lead, basin_id, climate_type 维度的 DataArray。"""
    da = xr.DataArray(
        data,
        coords={
            'season': season_list,
            'lead': lead,
            'basin_id': basin_id,
            'climate_type': climate_type_list,
            'climate_type_of_basin': ('basin_id', climate_type_arr),
            'frac_snow': ('basin_id', frac_snow_arr),
            'aridity': ('basin_id', aridity_arr)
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
    da.attrs['note'] = (
        'For each basin_id, values are only stored under its own climate_type slice; '
        'other climate_type slices are NaN. Basins with missing frac_snow or aridity are stored as NaN in all climate_type slices.'
    )

    if attrs_extra is not None:
        da.attrs.update(attrs_extra)

    return da


# ============================================================
# 3. 多进程 worker
# ============================================================

_G_FCST = None
_G_OBS = None
_G_CLIMA = None
_G_CLIMATE_TYPE_INDEX = None
_G_MIN_SAMPLES = None
_G_METRICS_TO_CALC = None


def _calc_one_basin_metric(b):
    """单个 basin 的指标计算。依赖父进程中已设置的全局数组。"""
    fcst_1basin_arr = _G_FCST[b]
    obs_1basin_arr = _G_OBS[b]
    clima_1basin_arr = _G_CLIMA[b]

    fcst_1basin_arr, obs_1basin_arr, clima_1basin_arr = drop_invalid_samples_for_fcst_obs_clima(
        fcst_1basin_arr,
        obs_1basin_arr,
        clima_1basin_arr
    )

    ct_i = _G_CLIMATE_TYPE_INDEX[b]
    result = {m: np.nan for m in _G_METRICS_TO_CALC}

    if ct_i < 0:
        return b, ct_i, result

    if obs_1basin_arr.size < _G_MIN_SAMPLES:
        return b, ct_i, result

    # CRPS/CRPSS 对观测方差为 0 的情况仍然可以尝试计算；
    # PCC 等相关/方差型指标在 safe_metric 内异常时会返回 NaN。
    if 'pcc' in _G_METRICS_TO_CALC:
        result['pcc'] = safe_metric_2arg(module_verification.pcc, fcst_1basin_arr, obs_1basin_arr)
    if 'rmse' in _G_METRICS_TO_CALC:
        result['rmse'] = safe_metric_2arg(module_verification.rmse, fcst_1basin_arr, obs_1basin_arr)
    if 'nrmse' in _G_METRICS_TO_CALC:
        result['nrmse'] = safe_metric_2arg(module_verification.nrmse, fcst_1basin_arr, obs_1basin_arr)
    if 'rb' in _G_METRICS_TO_CALC:
        result['rb'] = safe_metric_2arg(module_verification.rb, fcst_1basin_arr, obs_1basin_arr)
    if 'crps' in _G_METRICS_TO_CALC:
        result['crps'] = safe_metric_2arg(module_verification.crps, fcst_1basin_arr, obs_1basin_arr)
    if 'crpss' in _G_METRICS_TO_CALC:
        result['crpss'] = safe_metric_3arg(module_verification.skill, fcst_1basin_arr, obs_1basin_arr, clima_1basin_arr)

    return b, ct_i, result


def calc_basin_metrics_parallel(fcst_arr, obs_arr, clima_arr, climate_type_index_arr, metrics_to_calc, n_processes=1):
    """
    对一个 lead-season 下所有 basin 计算指标。

    输入数组维度：
    - fcst_arr:  basin_id, issuetime, number
    - obs_arr:   basin_id, issuetime
    - clima_arr: basin_id, issuetime, number
    """
    global _G_FCST, _G_OBS, _G_CLIMA, _G_CLIMATE_TYPE_INDEX, _G_MIN_SAMPLES, _G_METRICS_TO_CALC

    _G_FCST = fcst_arr
    _G_OBS = obs_arr
    _G_CLIMA = clima_arr
    _G_CLIMATE_TYPE_INDEX = climate_type_index_arr
    _G_MIN_SAMPLES = min_samples
    _G_METRICS_TO_CALC = metrics_to_calc

    nbasin = obs_arr.shape[0]

    if n_processes is None or n_processes <= 1:
        return [_calc_one_basin_metric(b) for b in range(nbasin)]

    # Linux/超算环境一般默认 fork，可继承父进程中的只读全局数组，减少重复读文件开销。
    # 若在非 fork 环境中运行遇到内存问题，请将 n_processes 改为 1。
    ctx = mp.get_context('fork')
    with ctx.Pool(processes=n_processes) as pool:
        results = list(pool.imap_unordered(_calc_one_basin_metric, range(nbasin), chunksize=20))

    return results


# ============================================================
# 4. 读取 basin_id 和 climate type
# ============================================================

basin_id_csv = pd.read_csv(basin_coord_path)
basin_id_csv['gauge_id'] = basin_id_csv['gauge_id'].astype(str).str.zfill(8)
basin_id = basin_id_csv['gauge_id'].values
nbasin = len(basin_id)

climate_type_arr, frac_snow_arr, aridity_arr = classify_climate_type_stein(
    basin_id=basin_id,
    camels_clim_path=camels_clim_path,
)

climate_type_to_index = {ct: i for i, ct in enumerate(climate_type_list)}
climate_type_index_arr = np.array(
    [climate_type_to_index.get(ct, -1) for ct in climate_type_arr],
    dtype=np.int32,
)


# ============================================================
# 5. 主循环：time scale -> lead -> season -> basin
# ============================================================

for t in range(len(tscale_list)):

    tscale = tscale_list[t]
    lead_name = lead_name_list[t]
    lead = lead_list_list[t]
    nlead = len(lead)

    print(f'\n===================== {tscale} | {lead_name} =====================')

    # ------------------------------------------------------------
    # 5.1 读取 ECMWF EMOS 后处理降水预报
    # ------------------------------------------------------------
    FCST_da = xr.open_dataarray(
        os.path.join(fcst_dir, f'ECMWFemosfcst_{tscale}_{lead_name}_meanTmin_2010-2013_Shuffled.nc')
    ) + 273.15  # 转换为K
    FCST_da = FCST_da.transpose('basin_id', 'issuetime', 'number', 'lead')
    FCST_da = FCST_da.assign_coords(basin_id=normalize_basin_ids(FCST_da.basin_id.values))

    # ------------------------------------------------------------
    # 5.2 读取 CAMELS 观测降水
    # ------------------------------------------------------------
    OBS_arr = np.load(os.path.join(obs_dir, f'obs_forcing_fcst_{tscale}.npy'))[..., 1]  # 第 1 个变量为最低气温
    OBS_da = xr.DataArray(
        OBS_arr,
        coords={
            'basin_id': basin_id,
            'time': pd.date_range('1985-1-1', '2014-7-31', freq='D'),
            'lead': FCST_da.lead.values,
        },
        dims=['basin_id', 'time', 'lead']
    ) + 273.15  # 转换为K
    OBS_da = OBS_da.sel(time=FCST_da.issuetime.values)
    OBS_da = OBS_da.rename({'time': 'issuetime'})
    OBS_da = OBS_da.assign_coords(issuetime=FCST_da.issuetime.values)
    OBS_da = OBS_da.transpose('basin_id', 'issuetime', 'lead')

    # ------------------------------------------------------------
    # 5.3 读取 CAMELS 气候态集合预报
    # ------------------------------------------------------------
    CLIMA_da = xr.open_dataarray(
        os.path.join(clima_dir, f'CAMELSclima_{tscale}_{lead_name}_meanTmin_2010-2013.nc')
    ) + 273.15  # 转换为K
    CLIMA_da = CLIMA_da.transpose('basin_id', 'issuetime', 'number', 'lead')
    CLIMA_da = CLIMA_da.assign_coords(basin_id=normalize_basin_ids(CLIMA_da.basin_id.values))

    # ------------------------------------------------------------
    # 5.4 输出数组：season, lead, basin_id, climate_type
    # ------------------------------------------------------------
    base_shape = (len(season_list), nlead, nbasin, len(climate_type_list))
    metric_data = {
        metric_name: np.full(base_shape, np.nan, dtype=np.float32)
        for metric_name in metrics_to_calc
    }

    # ------------------------------------------------------------
    # 5.5 lead 和 season 循环
    # ------------------------------------------------------------
    for l in range(nlead):
        _lead = lead[l]
        lead_index = l + 1

        FCST_l = FCST_da.sel(lead=_lead)
        OBS_l = OBS_da.sel(lead=_lead)
        CLIMA_l = CLIMA_da.sel(lead=_lead)

        common_times = np.intersect1d(FCST_l.issuetime.values, OBS_l.issuetime.values)
        common_times = np.intersect1d(common_times, CLIMA_l.issuetime.values)

        if len(common_times) == 0:
            print(f'No common issuetime for {tscale}, {_lead}. Skip.')
            continue

        FCST_l = FCST_l.sel(issuetime=common_times)
        OBS_l = OBS_l.sel(issuetime=common_times)
        CLIMA_l = CLIMA_l.sel(issuetime=common_times)

        season_mask_dict = get_season_mask_from_target_center(
            issuetime_values=common_times,
            tscale=tscale,
            lead_index=lead_index
        )

        for s, season in enumerate(season_list):
            season_mask = season_mask_dict[season]
            nsample_raw = int(season_mask.sum())

            if nsample_raw < min_samples:
                print(f'{tscale} | {_lead} | {season}: sample size {nsample_raw} < {min_samples}. Skip.')
                continue

            FCST_s = FCST_l.isel(issuetime=season_mask)
            OBS_s = OBS_l.isel(issuetime=season_mask)
            CLIMA_s = CLIMA_l.isel(issuetime=season_mask)

            # 转成 numpy 数组后进入多进程，避免 worker 中反复触发 xarray 索引
            fcst_s_arr = FCST_s.transpose('basin_id', 'issuetime', 'number').values
            obs_s_arr = OBS_s.transpose('basin_id', 'issuetime').values
            clima_s_arr = CLIMA_s.transpose('basin_id', 'issuetime', 'number').values

            results = calc_basin_metrics_parallel(
                fcst_arr=fcst_s_arr,
                obs_arr=obs_s_arr,
                clima_arr=clima_s_arr,
                climate_type_index_arr=climate_type_index_arr,
                metrics_to_calc=metrics_to_calc,
                n_processes=n_processes
            )

            for b, ct_i, result_dict in results:
                if ct_i < 0:
                    continue
                for metric_name in metrics_to_calc:
                    metric_data[metric_name][s, l, b, ct_i] = result_dict[metric_name]

            print(f'{tscale} | {_lead} | {season} | raw samples: {nsample_raw} has completed.')

    # ============================================================
    # 6. 保存结果
    # ============================================================

    attrs_extra = {
        'snow_frac_snow_threshold': float(snow_frac_snow_threshold),
        'dry_aridity_threshold': float(dry_aridity_threshold),
        'min_samples': int(min_samples),
        'tscale': tscale,
        'lead_name': lead_name,
        'variable': 'meanTmin',
        'verification_period': '2010-2013',
        'metrics_to_calc': ','.join(metrics_to_calc),
    }

    for metric_name, data in metric_data.items():
        metric_da = make_base_dataarray(
            data=data,
            metric_name=metric_name,
            lead=lead,
            basin_id=basin_id,
            climate_type_arr=climate_type_arr,
            frac_snow_arr=frac_snow_arr,
            aridity_arr=aridity_arr,
            attrs_extra=attrs_extra
        )

        outfile = os.path.join(
            savedir,
            f'ECMWFemosfcst_CAMELS_{metric_name}_{tscale}_{lead_name}_meanTmin_Seasonal_NewBasinType_2010-2013.nc'
        )
        metric_da.to_netcdf(outfile)
        print(f'Saved: {outfile}')

    FCST_da.close()
    CLIMA_da.close()

    print(f'{tscale} done!')

print('All done!')



# %%
