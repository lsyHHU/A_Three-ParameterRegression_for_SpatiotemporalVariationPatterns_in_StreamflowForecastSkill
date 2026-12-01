#%%
import os
import re
import xarray as xr
import numpy as np
import pandas as pd
import statsmodels.api as sm


# ============================================================
# 1. 基本设置
# ============================================================

# 7个时间尺度对应的累积窗口长度
tscale_to_acc = {
    'daily': 1,
    '3days': 3,
    '5days': 5,
    'weekly': 7,
    'biweekly': 14,
    '3weeks': 21,
    '4weeks': 28,
}

# 理论上的 lead 数，用于检查
tscale_to_nlead = {
    'daily': 30,
    '3days': 10,
    '5days': 6,
    'weekly': 4,
    'biweekly': 2,
    '3weeks': 1,
    '4weeks': 1,
}

# NSE文件路径
datadir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/ECMWF_S2S_emosfcst_CAMELS/'
nse_files = {
    'daily':    datadir + 'ECMWFemosfcst_CAMELS_nse_daily_30lead_totalQ(mm)_2010-2013.nc',
    '3days':    datadir + 'ECMWFemosfcst_CAMELS_nse_3days_10lead_totalQ(mm)_2010-2013.nc',
    '5days':    datadir + 'ECMWFemosfcst_CAMELS_nse_5days_6lead_totalQ(mm)_2010-2013.nc',
    'weekly':   datadir + 'ECMWFemosfcst_CAMELS_nse_weekly_4lead_totalQ(mm)_2010-2013.nc',
    'biweekly': datadir + 'ECMWFemosfcst_CAMELS_nse_biweekly_2lead_totalQ(mm)_2010-2013.nc',
    '3weeks':   datadir + 'ECMWFemosfcst_CAMELS_nse_3weeks_1lead_totalQ(mm)_2010-2013.nc',
    '4weeks':   datadir + 'ECMWFemosfcst_CAMELS_nse_4weeks_1lead_totalQ(mm)_2010-2013.nc',
}


# ============================================================
# 2. 工具函数
# ============================================================

def parse_lead_index(lead_coord):
    """
    从 lead 坐标中解析 lead index。

    例如：
    day-1      -> 1
    day-30     -> 30
    3days-1    -> 1
    5days-6    -> 6
    week-4     -> 4
    2weeks-2   -> 2
    3weeks-1   -> 1
    4weeks-1   -> 1
    """
    lead_str = str(lead_coord)

    match = re.search(r'-(\d+)$', lead_str)

    if match is None:
        raise ValueError(f'无法从 lead 坐标中解析 lead index: {lead_coord}')

    return int(match.group(1))


def calc_horizon(lead_index, accumulation):
    """
    根据 lead index 和 accumulation 计算目标窗口中心日。

    lead_index 从 1 开始。
    例如：
    daily lead 1: day 1, H = 1
    3days lead 1: day 1-3, H = 2
    weekly lead 1: day 1-7, H = 4
    4weeks lead 1: day 1-28, H = 14.5
    """
    start_day = (lead_index - 1) * accumulation + 1
    end_day = lead_index * accumulation
    horizon = (start_day + end_day) / 2
    return horizon


def weighted_mean_std(x, w):
    """
    计算加权均值和标准差。
    这里用于对 log(Horizon) 和 log(Accumulation) 标准化。
    """
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)

    w = w / np.sum(w)
    mean = np.sum(w * x)
    var = np.sum(w * (x - mean) ** 2)
    std = np.sqrt(var)

    return mean, std


def fit_one_basin(g, use_interaction=True):
    """
    对单个流域拟合二维响应面，并返回：
    1) basin-level 系数与拟合诊断；
    2) point-level observed NSE、fitted NSE、residual 等逐点结果。

    注意：
    - residual = observed_NSE - fitted_NSE
    - error    = fitted_NSE - observed_NSE
    - unweighted_* 为普通平均误差；
    - weighted_* 与 WLS 拟合中使用的 weight 保持一致。
    """
    g = g.copy()

    # 去除无效NSE
    g = g[np.isfinite(g['NSE'])]

    # 至少需要足够多的点
    if len(g) < 10:
        return None

    y = g['NSE'].values

    if use_interaction:
        x_cols = ['xH', 'xA', 'xH_xA']
    else:
        x_cols = ['xH', 'xA']

    X = g[x_cols]
    X = sm.add_constant(X)

    w = g['weight'].values.astype(float)

    try:
        model = sm.WLS(y, X, weights=w)
        fit = model.fit()
    except Exception as e:
        print(f"Warning: basin {g['basin_id'].iloc[0]} fitting failed: {e}")
        return None, None

    # ========================================================
    # 1. 重构 fitted NSE 与 residual
    # ========================================================
    fitted_nse = np.asarray(fit.predict(X), dtype=float)
    residual = y - fitted_nse   # observed - fitted
    error = fitted_nse - y      # fitted - observed

    squared_error = residual ** 2
    abs_error = np.abs(residual)

    # 普通误差统计
    mse = np.mean(squared_error)
    rmse = np.sqrt(mse)
    mae = np.mean(abs_error)
    bias = np.mean(error)                 # fitted - observed
    residual_mean = np.mean(residual)     # observed - fitted
    residual_std = np.std(residual, ddof=1) if len(residual) > 1 else np.nan

    # 加权误差统计, 与 WLS 权重一致
    w_norm = w / np.sum(w)
    weighted_mse = np.sum(w_norm * squared_error)
    weighted_rmse = np.sqrt(weighted_mse)
    weighted_mae = np.sum(w_norm * abs_error)
    weighted_bias = np.sum(w_norm * error)
    weighted_residual_mean = np.sum(w_norm * residual)

    # ========================================================
    # 2. basin-level 输出：系数 + 拟合优度 + 误差诊断
    # ========================================================
    out = {
        'basin_id': g['basin_id'].iloc[0],
        'alpha': fit.params.get('const', np.nan),
        'beta_H': fit.params.get('xH', np.nan),
        'beta_A': fit.params.get('xA', np.nan),
        'r2': fit.rsquared,
        'adj_r2': fit.rsquared_adj,
        'aic': fit.aic,
        'bic': fit.bic,
        'n_points': len(g),

        # unweighted diagnostics
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'bias': bias,
        'residual_mean': residual_mean,
        'residual_std': residual_std,

        # weighted diagnostics
        'weighted_mse': weighted_mse,
        'weighted_rmse': weighted_rmse,
        'weighted_mae': weighted_mae,
        'weighted_bias': weighted_bias,
        'weighted_residual_mean': weighted_residual_mean,
    }

    if use_interaction:
        out['beta_HA'] = fit.params.get('xH_xA', np.nan)
    else:
        out['beta_HA'] = np.nan
    
    # 保存p-value，后面用于判断显著性
    out['p_H'] = fit.pvalues.get('xH', np.nan)
    out['p_A'] = fit.pvalues.get('xA', np.nan)

    if use_interaction:
        out['p_HA'] = fit.pvalues.get('xH_xA', np.nan)
    else:
        out['p_HA'] = np.nan

    # ========================================================
    # 3. point-level 输出：每个 basin × tscale × lead 一个点
    # ========================================================
    point_cols = [
        'basin_id', 'tscale', 'lead_index', 'lead_coord',
        'Accumulation', 'Horizon', 'weight',
        'logH', 'logA', 'xH', 'xA', 'xH_xA'
    ]

    point_df = g[point_cols].copy()
    point_df['observed_NSE'] = y
    point_df['fitted_NSE'] = fitted_nse
    point_df['residual'] = residual
    point_df['error'] = error
    point_df['abs_error'] = abs_error
    point_df['squared_error'] = squared_error

    return out, point_df


# ============================================================
# 3. 读取7个NSE文件，并整理成长表
# ============================================================

records = []

for tscale, fpath in nse_files.items():
    
    print(f'Processing {tscale}: {fpath}')

    A = tscale_to_acc[tscale]

    # 打开NSE DataArray (只选择'AllYears')
    nse_da = xr.open_dataarray(fpath).sel(year='AllYears')

    # 检查维度
    if 'lead' not in nse_da.dims:
        raise ValueError(f'{tscale} 文件中没有 lead 维度: {nse_da.dims}')

    if 'basin_id' not in nse_da.dims:
        raise ValueError(f'{tscale} 文件中没有 basin_id 维度: {nse_da.dims}')

    # 统一维度顺序
    nse_da = nse_da.transpose('lead', 'basin_id')

    nlead_actual = nse_da.sizes['lead']
    nlead_expected = tscale_to_nlead[tscale]

    if nlead_actual != nlead_expected:
        print(
            f'Warning: {tscale} 的实际 lead 数为 {nlead_actual}, '
            f'但预期为 {nlead_expected}'
        )

    # 当前时间尺度下，每个lead点的权重
    # 让每个时间尺度整体贡献相同，避免daily的30个lead主导拟合
    point_weight = 1.0 / nlead_actual

    # 从 lead 坐标中解析 lead_index
    lead_coords = nse_da['lead'].values

    lead_info = []

    for j, lead_coord in enumerate(lead_coords):
        lead_index = parse_lead_index(lead_coord)

        lead_info.append({
            'j': j,
            'lead_coord': lead_coord,
            'lead_index': lead_index
        })
    
    lead_info = pd.DataFrame(lead_info)

    # 按 lead_index 排序，避免原始 nc 文件中的 lead 顺序不规范
    lead_info = lead_info.sort_values('lead_index').reset_index(drop=True)

    for _, row in lead_info.iterrows():

        j = row['j']
        lead_coord = row['lead_coord']
        lead_index = row['lead_index']

        # 根据目标窗口中心日计算 Horizon
        horizon = calc_horizon(lead_index, A)

        # 取该 lead 下所有流域的 NSE
        sub = nse_da.isel(lead=j).rename('NSE')

        df_tmp = sub.to_dataframe().reset_index()

        df_tmp['tscale'] = tscale
        df_tmp['lead_index'] = lead_index
        df_tmp['lead_coord'] = lead_coord
        df_tmp['Accumulation'] = A
        df_tmp['Horizon'] = horizon
        df_tmp['weight'] = point_weight

        records.append(df_tmp)


df = pd.concat(records, ignore_index=True)

# 只保留有效NSE
df = df[np.isfinite(df['NSE'])].copy()

# print(df.head())
print(df.shape)


# ============================================================
# 4. 构造 log(Horizon)、log(Accumulation) 并标准化
# ============================================================

df['logH'] = np.log(df['Horizon'])
df['logA'] = np.log(df['Accumulation'])

# 为了让每个时间尺度在标准化时也相对均衡，
# 这里使用加权均值和加权标准差
# 注意：Horizon和Accumulation在所有流域中重复，因此按df计算也是可以的
mean_logH, std_logH = weighted_mean_std(df['logH'], df['weight'])
mean_logA, std_logA = weighted_mean_std(df['logA'], df['weight'])

df['xH'] = (df['logH'] - mean_logH) / std_logH
df['xA'] = (df['logA'] - mean_logA) / std_logA
df['xH_xA'] = df['xH'] * df['xA']


# ============================================================
# 5. 逐流域拟合二维响应面
# ============================================================

use_interaction = False

results = []
fitted_records = []

for basin_id, g in df.groupby('basin_id'):

    res, fitted_point_df = fit_one_basin(g, use_interaction=use_interaction)

    if res is not None:
        results.append(res)

    if fitted_point_df is not None:
        fitted_records.append(fitted_point_df)

coef_df = pd.DataFrame(results)

if len(fitted_records) > 0:
    fitted_df = pd.concat(fitted_records, ignore_index=True)
else:
    fitted_df = pd.DataFrame()


# ============================================================
# 6. 定义更容易解释的指标
# ============================================================

# beta_H 通常为负，表示Horizon越长，NSE越低
# 因此取负号后，DecayRate越大表示技能衰减越快
coef_df['DecayRate'] = -coef_df['beta_H']

# beta_A 表示Accumulation增加时，NSE如何变化
# 大于0表示时间累积有助于提高NSE
coef_df['AggregationEffect'] = coef_df['beta_A']

# 交互项
# 大于0通常表示较长时间尺度可以缓冲预见期增长带来的技能衰减
coef_df['InteractionEffect'] = coef_df['beta_HA']


# ============================================================
# 6.1 全局 pooled 拟合诊断
# ============================================================
if not fitted_df.empty:
    pooled_residual = fitted_df['observed_NSE'].values - fitted_df['fitted_NSE'].values
    pooled_error = fitted_df['fitted_NSE'].values - fitted_df['observed_NSE'].values

    pooled_mse = np.mean(pooled_residual ** 2)
    pooled_rmse = np.sqrt(pooled_mse)
    pooled_mae = np.mean(np.abs(pooled_error))
    pooled_bias = np.mean(pooled_error)

    # pooled R2: 对所有 basin × tscale × lead 点合并后重新计算
    ss_res = np.sum(pooled_residual ** 2)
    ss_tot = np.sum((fitted_df['observed_NSE'].values - fitted_df['observed_NSE'].mean()) ** 2)
    pooled_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    global_diag_df = pd.DataFrame([{
        'pooled_r2': pooled_r2,
        'pooled_mse': pooled_mse,
        'pooled_rmse': pooled_rmse,
        'pooled_mae': pooled_mae,
        'pooled_bias': pooled_bias,
        'n_points': len(fitted_df),
        'n_basins': fitted_df['basin_id'].nunique(),
    }])
else:
    global_diag_df = pd.DataFrame([{
        'pooled_r2': np.nan,
        'pooled_mse': np.nan,
        'pooled_rmse': np.nan,
        'pooled_mae': np.nan,
        'pooled_bias': np.nan,
        'n_points': 0,
        'n_basins': 0,
    }])


print(coef_df.head())
print(coef_df.describe())
print('#' * 50)

# 检查异常值
print("异常值检查...")
coef_df['flag'] = 0
coef_df['flag_reason'] = 'normal'

cond_alpha = coef_df['alpha'] < -1
cond_betaH = coef_df['beta_H'].abs() > 1
cond_betaA = coef_df['beta_A'].abs() > 1
cond_betaHA = coef_df['beta_HA'].abs() > 1

outlier_condition = cond_alpha | cond_betaH | cond_betaA | cond_betaHA

coef_df.loc[outlier_condition, 'flag'] = 1

coef_df.loc[cond_alpha, 'flag_reason'] = coef_df.loc[cond_alpha, 'flag_reason'] + '; alpha<-1'
coef_df.loc[cond_betaH, 'flag_reason'] = coef_df.loc[cond_betaH, 'flag_reason'] + '; |beta_H|>1'
coef_df.loc[cond_betaA, 'flag_reason'] = coef_df.loc[cond_betaA, 'flag_reason'] + '; |beta_A|>1'
coef_df.loc[cond_betaHA, 'flag_reason'] = coef_df.loc[cond_betaHA, 'flag_reason'] + '; |beta_HA|>1'

# 清理字符串
coef_df['flag_reason'] = coef_df['flag_reason'].str.replace('normal; ', '', regex=False)

print(coef_df['flag'].value_counts())
print(coef_df.loc[coef_df['flag'] == 1, ['basin_id', 'alpha', 'beta_H', 'beta_A', 'beta_HA', 'r2', 'flag_reason']])


# ============================================================
# 7. 保存结果
# ============================================================

# savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-2_Skill_Regression_Against_Horizon_Accumulation/'
# os.makedirs(savedir, exist_ok=True)
# coef_save_path = savedir + '81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv'
# fitted_save_path = savedir + '81-2-01_NSE_response_surface_fitted_points(no_Interaction)_AllYears.csv'
# global_diag_save_path = savedir + '81-2-01_NSE_response_surface_global_diagnostics(no_Interaction)_AllYears.csv'

# coef_df.to_csv(coef_save_path, index=False)
# fitted_df.to_csv(fitted_save_path, index=False)
# global_diag_df.to_csv(global_diag_save_path, index=False)

# print(f'Saved coefficient summary to: {coef_save_path}')
# print(f'Saved fitted point-level results to: {fitted_save_path}')
# print(f'Saved pooled diagnostics to: {global_diag_save_path}')






# %%
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import pearsonr

res_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-2_Skill_Regression_Against_Horizon_Accumulation/NSE_response_surface_coefficients(no_Interaction)_AllYears.csv')
res_csv['basin_id'] = res_csv['basin_id'].astype(str).str.zfill(8)
res_csv = res_csv[res_csv['flag'] == 0]
alpha = res_csv['alpha']


nse_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/ECMWF_S2S_emosfcst_CAMELS/'
nse_daily = xr.open_dataarray(nse_dir + 'ECMWFemosfcst_CAMELS_nse_daily_30lead_totalQ(mm)_2010-2013.nc').sel(year='AllYears', basin_id=res_csv['basin_id'].values)\
            .isel(lead=0)
nse_3days = xr.open_dataarray(nse_dir + 'ECMWFemosfcst_CAMELS_nse_3days_10lead_totalQ(mm)_2010-2013.nc').sel(year='AllYears', basin_id=res_csv['basin_id'].values)\
            .isel(lead=0)
nse_5days = xr.open_dataarray(nse_dir + 'ECMWFemosfcst_CAMELS_nse_5days_6lead_totalQ(mm)_2010-2013.nc').sel(year='AllYears', basin_id=res_csv['basin_id'].values)\
            .isel(lead=0)
nse_weekly = xr.open_dataarray(nse_dir + 'ECMWFemosfcst_CAMELS_nse_weekly_4lead_totalQ(mm)_2010-2013.nc').sel(year='AllYears', basin_id=res_csv['basin_id'].values)\
            .isel(lead=0)
nse_biweekly = xr.open_dataarray(nse_dir + 'ECMWFemosfcst_CAMELS_nse_biweekly_2lead_totalQ(mm)_2010-2013.nc').sel(year='AllYears', basin_id=res_csv['basin_id'].values)\
            .isel(lead=0)
nse_3weeks = xr.open_dataarray(nse_dir + 'ECMWFemosfcst_CAMELS_nse_3weeks_1lead_totalQ(mm)_2010-2013.nc').sel(year='AllYears', basin_id=res_csv['basin_id'].values)\
            .isel(lead=0)
nse_4weeks = xr.open_dataarray(nse_dir + 'ECMWFemosfcst_CAMELS_nse_4weeks_1lead_totalQ(mm)_2010-2013.nc').sel(year='AllYears', basin_id=res_csv['basin_id'].values)\
            .isel(lead=0)

nse_arr = np.concatenate(
    [nse_daily.values[np.newaxis, :],
    nse_3days.values[np.newaxis, :],
    nse_5days.values[np.newaxis, :],
    nse_weekly.values[np.newaxis, :],
    nse_biweekly.values[np.newaxis, :],
    nse_3weeks.values[np.newaxis, :],
    nse_4weeks.values[np.newaxis, :]], axis=0
)
nse_mean_arr = np.mean(nse_arr, axis=0)

corr, p = pearsonr(nse_mean_arr, alpha.values)
# (0.783858558204438, 3.630172938808044e-106)







# %%
