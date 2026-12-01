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
ef_datadir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/ECMWF_S2S_emosfcst_CAMELS/'
pf_datadir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/CAMELS_OBS_perfectfcst_CAMELS/'
nse_files = {
    'daily':    [
        pf_datadir + 'CAMELSperfectfcst_CAMELS_nse_daily_30lead_totalQ(mm)_2010-2013.nc',
        ef_datadir + 'ECMWFemosfcst_CAMELS_nse_daily_30lead_totalQ(mm)_2010-2013.nc'
    ],
    '3days':    [
        pf_datadir + 'CAMELSperfectfcst_CAMELS_nse_3days_10lead_totalQ(mm)_2010-2013.nc',
        ef_datadir + 'ECMWFemosfcst_CAMELS_nse_3days_10lead_totalQ(mm)_2010-2013.nc'
    ],
    '5days':    [
        pf_datadir + 'CAMELSperfectfcst_CAMELS_nse_5days_6lead_totalQ(mm)_2010-2013.nc',
        ef_datadir + 'ECMWFemosfcst_CAMELS_nse_5days_6lead_totalQ(mm)_2010-2013.nc'
    ],
    'weekly':   [
        pf_datadir + 'CAMELSperfectfcst_CAMELS_nse_weekly_4lead_totalQ(mm)_2010-2013.nc',
        ef_datadir + 'ECMWFemosfcst_CAMELS_nse_weekly_4lead_totalQ(mm)_2010-2013.nc',
    ],
    'biweekly': [
        pf_datadir + 'CAMELSperfectfcst_CAMELS_nse_biweekly_2lead_totalQ(mm)_2010-2013.nc',
        ef_datadir + 'ECMWFemosfcst_CAMELS_nse_biweekly_2lead_totalQ(mm)_2010-2013.nc',
    ],
    '3weeks':   [
        pf_datadir + 'CAMELSperfectfcst_CAMELS_nse_3weeks_1lead_totalQ(mm)_2010-2013.nc',
        ef_datadir + 'ECMWFemosfcst_CAMELS_nse_3weeks_1lead_totalQ(mm)_2010-2013.nc',
    ],
    '4weeks':   [
        pf_datadir + 'CAMELSperfectfcst_CAMELS_nse_4weeks_1lead_totalQ(mm)_2010-2013.nc',
        ef_datadir + 'ECMWFemosfcst_CAMELS_nse_4weeks_1lead_totalQ(mm)_2010-2013.nc'
    ],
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
    对单个流域拟合 NSE ~ xH + xA + xH:xA。
    """
    g = g.copy()

    # 去除无效NSE
    g = g[np.isfinite(g['deltaNSE'])]

    # 至少需要足够多的点
    if len(g) < 10:
        return None

    y = g['deltaNSE'].values

    if use_interaction:
        x_cols = ['xH', 'xA', 'xH_xA']
    else:
        x_cols = ['xH', 'xA']

    X = g[x_cols]
    X = sm.add_constant(X)

    w = g['weight'].values

    try:
        model = sm.WLS(y, X, weights=w)
        fit = model.fit()
    except Exception:
        return None
    
    out = {
        'basin_id': g['basin_id'].iloc[0],
        'alpha': fit.params.get('const', np.nan),
        'beta_H': fit.params.get('xH', np.nan),
        'beta_A': fit.params.get('xA', np.nan),
        'r2': fit.rsquared,
        'n_points': len(g),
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

    return out


# ============================================================
# 3. 读取7个NSE文件，并整理成长表
# ============================================================

records = []

for tscale, fpath in nse_files.items():
    
    print(f'Processing {tscale}: {fpath[0]}')

    A = tscale_to_acc[tscale]

    # 打开NSE DataArray (只选择'AllYears')
    pf_nse_da = xr.open_dataarray(fpath[0]).sel(year='AllYears')  # 完美预报
    ef_nse_da = xr.open_dataarray(fpath[1]).sel(year='AllYears')  # EMOS预报

    # 检查维度
    if 'lead' not in pf_nse_da.dims:
        raise ValueError(f'{tscale} 文件中没有 lead 维度: {pf_nse_da.dims}')

    if 'basin_id' not in pf_nse_da.dims:
        raise ValueError(f'{tscale} 文件中没有 basin_id 维度: {pf_nse_da.dims}')

    # 统一维度顺序
    pf_nse_da = pf_nse_da.transpose('lead', 'basin_id')
    ef_nse_da = ef_nse_da.transpose('lead', 'basin_id')

    nlead_actual = pf_nse_da.sizes['lead']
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
    lead_coords = pf_nse_da['lead'].values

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
        # 二者做差，求 delta NSE
        sub = pf_nse_da.isel(lead=j) - ef_nse_da.isel(lead=j)
        sub = sub.rename('deltaNSE')
        sub = sub.clip(min=0.0)

        df_tmp = sub.to_dataframe().reset_index()

        df_tmp['tscale'] = tscale
        df_tmp['lead_index'] = lead_index
        df_tmp['lead_coord'] = lead_coord
        df_tmp['Accumulation'] = A
        df_tmp['Horizon'] = horizon
        df_tmp['weight'] = point_weight

        records.append(df_tmp)


df = pd.concat(records, ignore_index=True)

# 只保留有效deltaNSE
df = df[np.isfinite(df['deltaNSE'])].copy()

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

for basin_id, g in df.groupby('basin_id'):

    res = fit_one_basin(g, use_interaction=use_interaction)

    if res is not None:
        results.append(res)

coef_df = pd.DataFrame(results)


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
# save_path = savedir + '81-2-05_NSE(ObsPerfectFcst)_response_surface_coefficients(no_Interaction)_AllYears.csv'
# coef_df.to_csv(save_path, index=False)

# print(f'Saved to: {save_path}')


# %%
