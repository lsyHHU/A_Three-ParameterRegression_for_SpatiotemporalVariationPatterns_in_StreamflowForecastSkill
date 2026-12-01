#%%
import os
import re
import xarray as xr
import numpy as np
import pandas as pd
import statsmodels.api as sm

"""
分别拟合 warm season 和 cold season 的 NSE 二维响应曲面。

模型形式：
    NSE = alpha + beta_H * xH + beta_A * xA              # use_interaction = False
或：
    NSE = alpha + beta_H * xH + beta_A * xA + beta_HA*xH*xA

其中：
    xH = standardized log(Horizon)
    xA = standardized log(Accumulation)

输出结果：
    每个 season × basin_id 一行，并保留 climate_type。

注意：
    本脚本假设前一步已经生成 seasonal NSE 文件，维度通常为：
        season, lead, basin_id, climate_type。
    如果文件中仍包含 year 维度，本脚本会自动选择 year='AllYears'。
"""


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

# 文件名中的 lead_name
# 注意：这里要与你前一步 verification 脚本保存的文件名保持一致。
tscale_to_lead_name = {
    'daily': '30lead',
    '3days': '10lead',
    '5days': '6lead',
    'weekly': '4lead',
    'biweekly': '2lead',
    '3weeks': '1lead',
    '4weeks': '1lead',
}

# 是否使用交互项
# False: NSE ~ xH + xA
# True : NSE ~ xH + xA + xH:xA
use_interaction = False

# 需要拟合的季节
season_list = ['warm', 'cold']

# 可选：是否只保留某些流域类型
# None 表示 snow/dry/wet 都拟合。
# 例如只分析 snow 和 rain，可以设置为 ['snow', 'rain']。
# climate_type_to_keep = None
climate_type_to_keep = ['snow', 'dry', 'wet']

# seasonal NSE 文件路径
# 如果你前一步保存文件夹名称不同，只需要修改这里。
nse_datadir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/ECMWF_S2S_emosfcst_CAMELS_Seasonal_NewBasinType/'

nse_files = {
    tscale: os.path.join(
        nse_datadir,
        f'ECMWFemosfcst_CAMELS_nse_{tscale}_{tscale_to_lead_name[tscale]}_totalQ(mm)_Seasonal_ClimateType_Stein_2010-2013.nc'
    )
    for tscale in tscale_to_acc.keys()
}

# 保存路径
savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-7_Seasonal_Skill_Regression_Against_Horizon_Accumulation_(NewBasinType)/'
os.makedirs(savedir, exist_ok=True)

if use_interaction:
    suffix = 'with_Interaction'
else:
    suffix = 'no_Interaction'

save_coef_path = os.path.join(
    savedir,
    f'81-7-01_NSE_response_surface_coefficients({suffix})_warm_cold.csv'
)

save_delta_path = os.path.join(
    savedir,
    f'81-7-01_NSE_response_surface_coefficients({suffix})_warm_minus_cold.csv'
)

# 如需检查设计矩阵，可以改成 True。
save_long_table = False
save_long_path = os.path.join(
    savedir,
    f'81-7-01_NSE_response_surface_long_table({suffix})_warm_cold.csv'
)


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
    标准化使用 warm/cold 所有样本共同计算，这样两个季节的系数具有可比性。
    """
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)

    valid = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x = x[valid]
    w = w[valid]

    if len(x) == 0:
        raise ValueError('weighted_mean_std: 没有有效样本。')

    w = w / np.sum(w)
    mean = np.sum(w * x)
    var = np.sum(w * (x - mean) ** 2)
    std = np.sqrt(var)

    if std == 0 or not np.isfinite(std):
        raise ValueError('weighted_mean_std: 标准差为0或非有限值。')

    return mean, std


def open_seasonal_nse(fpath, tscale):
    """
    打开 seasonal NSE DataArray，并统一处理维度。

    兼容以下两种结构：
    1. season, lead, basin_id, climate_type
    2. year, season, lead, basin_id, climate_type，其中 year 中包含 AllYears

    如果没有 climate_type 维度，则会创建 climate_type='unknown'，
    但建议仍使用前一步带 climate_type 的 seasonal NSE 文件。
    """
    if not os.path.exists(fpath):
        raise FileNotFoundError(f'{tscale} 的 NSE 文件不存在: {fpath}')

    nse_da = xr.open_dataarray(fpath)

    # 如果仍保留 year 维度，则优先选择 AllYears。
    if 'year' in nse_da.dims:
        if 'AllYears' in nse_da['year'].values:
            nse_da = nse_da.sel(year='AllYears')
        else:
            # 如果没有 AllYears，则默认取第一个 year，并给出提示。
            print(f'Warning: {tscale} 文件有 year 维度，但没有 AllYears，默认选择第一个 year。')
            nse_da = nse_da.isel(year=0)

    required_dims = ['season', 'lead', 'basin_id']
    for dim in required_dims:
        if dim not in nse_da.dims:
            raise ValueError(f'{tscale} 文件缺少 {dim} 维度，当前维度为: {nse_da.dims}')

    # 如果没有 climate_type 维度，则补一个 unknown，增强兼容性。
    if 'climate_type' not in nse_da.dims:
        print(f'Warning: {tscale} 文件没有 climate_type 维度，将使用 climate_type="unknown"。')
        nse_da = nse_da.expand_dims({'climate_type': ['unknown']})

    # 只保留需要的季节
    available_seasons = set([str(s) for s in nse_da['season'].values])
    missing_seasons = [s for s in season_list if s not in available_seasons]
    if len(missing_seasons) > 0:
        raise ValueError(f'{tscale} 文件缺少季节: {missing_seasons}; 当前 season={nse_da["season"].values}')

    nse_da = nse_da.sel(season=season_list)

    # 可选：只保留部分 climate_type
    if climate_type_to_keep is not None:
        keep_existing = [bt for bt in climate_type_to_keep if bt in nse_da['climate_type'].values]
        if len(keep_existing) == 0:
            raise ValueError(
                f'{tscale} 文件中没有任何需要保留的 climate_type: {climate_type_to_keep}; '
                f'当前 climate_type={nse_da["climate_type"].values}'
            )
        nse_da = nse_da.sel(climate_type=keep_existing)

    # 统一维度顺序
    nse_da = nse_da.transpose('season', 'lead', 'basin_id', 'climate_type')

    return nse_da


def fit_one_group(g, use_interaction=True):
    """
    对单个 season × basin_id 拟合 NSE 二维响应面。
    """
    g = g.copy()

    # 去除无效 NSE
    g = g[np.isfinite(g['NSE'])]

    # 至少需要足够多的点。理论上每个季节每个流域有 54 个点。
    if len(g) < 10:
        return None

    y = g['NSE'].values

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
    except Exception as e:
        print(
            f'Warning: 拟合失败 | season={g["season"].iloc[0]}, '
            f'basin_id={g["basin_id"].iloc[0]}, error={e}'
        )
        return None

    # climate_type 理论上每个 basin 只有一个有效类型。
    climate_type_values = g['climate_type'].dropna().astype(str).unique()
    if len(climate_type_values) == 0:
        climate_type = 'unknown'
    elif len(climate_type_values) == 1:
        climate_type = climate_type_values[0]
    else:
        # 如果出现多个类型，保留出现次数最多的一个。
        climate_type = g['climate_type'].astype(str).value_counts().index[0]

    out = {
        'season': str(g['season'].iloc[0]),
        'basin_id': str(g['basin_id'].iloc[0]).zfill(8),
        'climate_type': climate_type,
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

    # 保存 p-value，后面用于判断显著性
    out['p_H'] = fit.pvalues.get('xH', np.nan)
    out['p_A'] = fit.pvalues.get('xA', np.nan)

    if use_interaction:
        out['p_HA'] = fit.pvalues.get('xH_xA', np.nan)
    else:
        out['p_HA'] = np.nan

    return out


def add_interpretable_metrics_and_flags(coef_df):
    """
    添加 DecayRate / AggregationEffect / InteractionEffect，并做异常值标记。
    """
    coef_df = coef_df.copy()

    # beta_H 通常为负，表示 Horizon 越长，NSE 越低。
    # 因此取负号后，DecayRate 越大表示技能衰减越快。
    coef_df['DecayRate'] = -coef_df['beta_H']

    # beta_A 表示 Accumulation 增加时 NSE 如何变化。
    # 大于0表示时间累积有助于提高 NSE。
    coef_df['AggregationEffect'] = coef_df['beta_A']

    # 交互项：大于0通常表示较长时间尺度可以缓冲预见期增长带来的技能衰减。
    coef_df['InteractionEffect'] = coef_df['beta_HA']

    # 异常值检查：沿用你原始代码中的经验阈值。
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

    coef_df['flag_reason'] = coef_df['flag_reason'].str.replace('normal; ', '', regex=False)

    return coef_df


def make_warm_minus_cold_table(coef_df):
    """
    生成 warm - cold 的差值表。

    每个 basin_id 一行，便于后续画 CONUS map、Budyko curve 或 boxplot。
    """
    value_cols = [
        'alpha', 'beta_H', 'beta_A', 'beta_HA',
        'DecayRate', 'AggregationEffect', 'InteractionEffect',
        'r2', 'n_points', 'flag'
    ]

    id_cols = ['basin_id', 'climate_type']

    warm = coef_df[coef_df['season'] == 'warm'][id_cols + value_cols].copy()
    cold = coef_df[coef_df['season'] == 'cold'][id_cols + value_cols].copy()

    warm = warm.rename(columns={c: f'{c}_warm' for c in value_cols})
    cold = cold.rename(columns={c: f'{c}_cold' for c in value_cols})

    out = pd.merge(warm, cold, on=id_cols, how='inner')

    delta_cols = [
        'alpha', 'beta_H', 'beta_A', 'beta_HA',
        'DecayRate', 'AggregationEffect', 'InteractionEffect',
        'r2'
    ]
    for c in delta_cols:
        out[f'delta_{c}_warm_minus_cold'] = out[f'{c}_warm'] - out[f'{c}_cold']

    return out


# ============================================================
# 3. 读取7个 seasonal NSE 文件，并整理成长表
# ============================================================

records = []

for tscale, fpath in nse_files.items():
    print(f'Processing {tscale}: {fpath}')

    A = tscale_to_acc[tscale]

    # 打开 seasonal NSE DataArray
    nse_da = open_seasonal_nse(fpath, tscale)

    nlead_actual = nse_da.sizes['lead']
    nlead_expected = tscale_to_nlead[tscale]

    if nlead_actual != nlead_expected:
        print(
            f'Warning: {tscale} 的实际 lead 数为 {nlead_actual}, '
            f'但预期为 {nlead_expected}'
        )

    # 当前时间尺度下，每个 lead 点的权重。
    # 让每个时间尺度整体贡献相同，避免 daily 的 30 个 lead 主导拟合。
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

        # 取该 lead 下所有 season × basin × climate_type 的 NSE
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

# basin_id 统一成 8 位字符串
df['basin_id'] = df['basin_id'].astype(str).str.zfill(8)
df['season'] = df['season'].astype(str)
df['climate_type'] = df['climate_type'].astype(str)

# 只保留有效 NSE。
# 如果你的 seasonal NSE 文件采用 climate_type 维度存储，
# 则每个 basin 只会在所属 climate_type 上有有效值，其他 climate_type 为 NaN。
# 这里 dropna 后会自动保留正确 climate_type。
df = df[np.isfinite(df['NSE'])].copy()

print('Long table shape:', df.shape)
print('Season counts:')
print(df['season'].value_counts())
print('Basin type counts:')
print(df[['basin_id', 'climate_type']].drop_duplicates()['climate_type'].value_counts())

if df.empty:
    raise ValueError('整理后的 df 为空，请检查 seasonal NSE 文件路径、维度和 season/climate_type 坐标。')


# ============================================================
# 4. 构造 log(Horizon)、log(Accumulation) 并标准化
# ============================================================

# 这里使用 warm/cold 合并后的所有样本共同计算标准化参数。
# 这样 warm 和 cold 的 beta_H、beta_A、alpha 是在同一坐标系下估计的，可直接比较。
df['logH'] = np.log(df['Horizon'])
df['logA'] = np.log(df['Accumulation'])

mean_logH, std_logH = weighted_mean_std(df['logH'], df['weight'])
mean_logA, std_logA = weighted_mean_std(df['logA'], df['weight'])

df['xH'] = (df['logH'] - mean_logH) / std_logH
df['xA'] = (df['logA'] - mean_logA) / std_logA
df['xH_xA'] = df['xH'] * df['xA']

# 保存标准化信息，方便复现或后续画理论曲面
standardization_info = pd.DataFrame({
    'variable': ['logH', 'logA'],
    'mean': [mean_logH, mean_logA],
    'std': [std_logH, std_logA]
})
standardization_info_path = os.path.join(
    savedir,
    f'81-7-01_standardization_info({suffix})_warm_cold.csv'
)
standardization_info.to_csv(standardization_info_path, index=False)
print(f'Standardization info saved to: {standardization_info_path}')

if save_long_table:
    df.to_csv(save_long_path, index=False)
    print(f'Long table saved to: {save_long_path}')


# ============================================================
# 5. 分 season × basin_id 拟合二维响应面
# ============================================================

results = []

for (season, basin_id), g in df.groupby(['season', 'basin_id']):
    res = fit_one_group(g, use_interaction=use_interaction)

    if res is not None:
        results.append(res)

coef_df = pd.DataFrame(results)

if coef_df.empty:
    raise ValueError('没有成功拟合任何 season × basin_id 响应曲面，请检查 NSE 是否过多为 NaN。')

coef_df = add_interpretable_metrics_and_flags(coef_df)

# 排序，方便查看和后续匹配
coef_df = coef_df.sort_values(['climate_type', 'basin_id', 'season']).reset_index(drop=True)

print(coef_df.head())
print(coef_df.select_dtypes(include=[np.number]).describe())
print('#' * 50)
print('Flag counts:')
print(coef_df['flag'].value_counts())
print('Flag counts by season:')
print(coef_df.groupby(['season', 'flag']).size())
print('Flag counts by climate_type:')
print(coef_df.groupby(['climate_type', 'flag']).size())

if (coef_df['flag'] == 1).any():
    print('Abnormal rows:')
    print(
        coef_df.loc[
            coef_df['flag'] == 1,
            ['season', 'basin_id', 'climate_type', 'alpha', 'beta_H', 'beta_A', 'beta_HA', 'r2', 'flag_reason']
        ]
    )


# ============================================================
# 6. 保存结果
# ============================================================

coef_df.to_csv(save_coef_path, index=False)
print(f'Seasonal coefficients saved to: {save_coef_path}')

# 额外保存 warm - cold 差值，方便后续制图和解释
delta_df = make_warm_minus_cold_table(coef_df)
delta_df.to_csv(save_delta_path, index=False)
print(f'Warm-minus-cold coefficients saved to: {save_delta_path}')

print('done')











# %%
