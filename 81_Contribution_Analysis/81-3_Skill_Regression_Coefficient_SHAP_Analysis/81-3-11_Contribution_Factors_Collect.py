#%%
import os
import re
import numpy as np
import pandas as pd
from functools import reduce


def standardize_basin_id(s):
    """统一流域ID格式。"""
    return s.astype(str).str.extract(r"(\d+)")[0].str.zfill(8)



# 读取所有的影响因子文件（气象预报技能因子 + CAMELS流域属性）
# 合并为一个完整的csv文件


###########################################
# 读取气象预报技能因子文件
###########################################

forcing_factors_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-3_Skill_Regression_Coefficient_SHAP_Analysis/'
prcp_factors = pd.read_csv(
    forcing_factors_dir + '81-3-01_EMOSforcing_Prcp_CRPSS_response_surface_coefficients.csv'
)
prcp_factors['basin_id'] = standardize_basin_id(prcp_factors['basin_id'])

tmin_factors = pd.read_csv(
    forcing_factors_dir + '81-3-02_EMOSforcing_Tmin_CRPSS_response_surface_coefficients.csv'
)
tmin_factors['basin_id'] = standardize_basin_id(tmin_factors['basin_id'])

tmax_factors = pd.read_csv(
    forcing_factors_dir + '81-3-03_EMOSforcing_Tmax_CRPSS_response_surface_coefficients.csv'
)
tmax_factors['basin_id'] = standardize_basin_id(tmax_factors['basin_id'])

srad_factors = pd.read_csv(
    forcing_factors_dir + '81-3-04_EMOSforcing_Srad_CRPSS_response_surface_coefficients.csv'
)
srad_factors['basin_id'] = standardize_basin_id(srad_factors['basin_id'])

# 只保留：alpha, Decay rate, Aggregation effect三个因子
prcp_factors = prcp_factors[['basin_id', 'alpha', 'DecayRate', 'AggregationEffect']]
tmin_factors = tmin_factors[['basin_id', 'alpha', 'DecayRate', 'AggregationEffect']]
tmax_factors = tmax_factors[['basin_id', 'alpha', 'DecayRate', 'AggregationEffect']]
srad_factors = srad_factors[['basin_id', 'alpha', 'DecayRate', 'AggregationEffect']]

# 给气象预报技能因子加前缀，避免列名重复
def rename_meteo_factors(df, prefix):
    return df.rename(columns={
        'alpha': f'{prefix}_alpha',
        'DecayRate': f'{prefix}_decay',
        'AggregationEffect': f'{prefix}_aggregation'
    })

prcp_factors = rename_meteo_factors(prcp_factors, 'prcp')
tmin_factors = rename_meteo_factors(tmin_factors, 'tmin')
tmax_factors = rename_meteo_factors(tmax_factors, 'tmax')
srad_factors = rename_meteo_factors(srad_factors, 'srad')


###########################################
# 读取CAMELS流域属性文件
###########################################

camels_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/camels_attributes_v2.0/'
camels_clim_factors = pd.read_csv(camels_dir + 'camels_clim.txt', delimiter=';')
camels_clim_factors['gauge_id'] = standardize_basin_id(camels_clim_factors['gauge_id'])
camels_clim_factors = camels_clim_factors.rename(columns={'gauge_id': 'basin_id'})
camels_clim_factors = camels_clim_factors.drop(
    columns={'high_prec_timing', 'low_prec_timing'}
)

camels_geo_factors = pd.read_csv(camels_dir + 'camels_geol.txt', delimiter=';')
camels_geo_factors['gauge_id'] = standardize_basin_id(camels_geo_factors['gauge_id'])
camels_geo_factors = camels_geo_factors.rename(columns={'gauge_id': 'basin_id'})
camels_geo_factors = camels_geo_factors.drop(
    columns={'geol_1st_class', 'glim_1st_class_frac', 
            'geol_2nd_class', 'glim_2nd_class_frac'}
)

camels_hydro_factors = pd.read_csv(camels_dir + 'camels_hydro.txt', delimiter=';')
camels_hydro_factors['gauge_id'] = standardize_basin_id(camels_hydro_factors['gauge_id'])
camels_hydro_factors = camels_hydro_factors.rename(columns={'gauge_id': 'basin_id'})

camels_soil_factors = pd.read_csv(camels_dir + 'camels_soil.txt', delimiter=';')
camels_soil_factors['gauge_id'] = standardize_basin_id(camels_soil_factors['gauge_id'])
camels_soil_factors = camels_soil_factors.rename(columns={'gauge_id': 'basin_id'})

camels_topo_factors = pd.read_csv(camels_dir + 'camels_topo.txt', delimiter=';')
camels_topo_factors['gauge_id'] = standardize_basin_id(camels_topo_factors['gauge_id'])
camels_topo_factors = camels_topo_factors.rename(columns={'gauge_id': 'basin_id'})
camels_topo_factors = camels_topo_factors.drop(
    columns={'gauge_lat', 'gauge_lon'}
)

camels_vege_factors = pd.read_csv(camels_dir + 'camels_vege.txt', delimiter=';')
camels_vege_factors['gauge_id'] = standardize_basin_id(camels_vege_factors['gauge_id'])
camels_vege_factors = camels_vege_factors.rename(columns={'gauge_id': 'basin_id'})
camels_vege_factors = camels_vege_factors.drop(
    columns={'dom_land_cover', 'root_depth_50', 'root_depth_99'}
)


###########################################
# 检查 basin_id 是否唯一
###########################################

factor_dfs = [
    prcp_factors,
    tmin_factors,
    tmax_factors,
    srad_factors,
    camels_clim_factors,
    camels_geo_factors,
    camels_hydro_factors,
    camels_soil_factors,
    camels_topo_factors,
    camels_vege_factors,
]

factor_names = [
    'prcp_factors',
    'tmin_factors',
    'tmax_factors',
    'srad_factors',
    'camels_clim_factors',
    'camels_geo_factors',
    'camels_hydro_factors',
    'camels_soil_factors',
    'camels_topo_factors',
    'camels_vege_factors',
]

for name, df in zip(factor_names, factor_dfs):
    n_dup = df['basin_id'].duplicated().sum()
    print(f'{name}: shape={df.shape}, duplicated basin_id={n_dup}')

    if n_dup > 0:
        dup_ids = df.loc[df['basin_id'].duplicated(), 'basin_id'].unique()
        print(f'  duplicated ids example: {dup_ids[:10]}')


###########################################
# 拼接所有属性数据
###########################################

all_factors_df = reduce(
    lambda left, right: pd.merge(
        left,
        right,
        on='basin_id',
        how='inner',
        validate='one_to_one'
    ),
    factor_dfs
)

print('Merged shape:', all_factors_df.shape)
print('Number of basins:', all_factors_df['basin_id'].nunique())



all_factors_df.to_csv(
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-3_Skill_Regression_Coefficient_SHAP_Analysis/'
    '81-3-11_Contribution_Factors_Collect.csv',
    index=False
)





# %%
