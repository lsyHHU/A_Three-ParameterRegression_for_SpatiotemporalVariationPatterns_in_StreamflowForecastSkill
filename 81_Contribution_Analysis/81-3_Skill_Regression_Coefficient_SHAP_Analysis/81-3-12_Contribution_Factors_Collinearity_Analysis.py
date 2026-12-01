#%%
import os
import re
import numpy as np
import pandas as pd

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


outdir = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '99_Results/81_Attribution_Analysis/81-3_Skill_Regression_Coefficient_SHAP_Analysis/'
)

# ============================================================
# 1. 读取数据
# ============================================================

# 所有候选因子
factor_data_path = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '99_Results/81_Attribution_Analysis/81-3_Skill_Regression_Coefficient_SHAP_Analysis/'
    '81-3-11_Contribution_Factors_Collect.csv'
)
df = pd.read_csv(factor_data_path)
df['basin_id'] = df['basin_id'].astype(str).str.zfill(8)

# 径流预报技能二维响应曲面系数
coef_data_path = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '99_Results/81_Attribution_Analysis/81-2_Skill_Regression_Against_Horizon_Accumulation/'
    '81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv'
)
q_coef = pd.read_csv(coef_data_path)
q_coef['basin_id'] = q_coef['basin_id'].astype(str).str.zfill(8)
# 只保留三个系数
q_coef = q_coef[['basin_id', 'alpha', 'DecayRate', 'AggregationEffect']]
q_coef = q_coef.rename(
    columns={
        'alpha': 'q_alpha', 
        'DecayRate': 'q_decay', 
        'AggregationEffect': 'q_aggregation'
    }
)

# ============================================================
# 2. Spearman 相关矩阵
# ============================================================

# 去除basin_id计算spearman相关矩阵
X = df.drop(['basin_id'], axis=1)
corr = X.corr(method='spearman')

# abs corr 用于共线性分组
abs_corr = corr.abs()

# 防止 NaN 影响后续聚类
abs_corr = abs_corr.fillna(0.0)
np.fill_diagonal(abs_corr.values, 1.0)

corr.to_csv(os.path.join(outdir, '81-3-12_contribution_factors_spearman_corr_signed.csv'))
abs_corr.to_csv(os.path.join(outdir, '81-3-12_contribution_factors_spearman_corr_abs.csv'))

print('Spearman correlation matrix saved.')


# ============================================================
# 3. 基于相关性的层次聚类
# 如果两个变量的绝对相关性越高，它们之间的距离越小
# ============================================================

def cluster_correlated_features(abs_corr_matrix, threshold=0.85):
    """
    Cluster features based on absolute Spearman correlation.

    Parameters
    ----------
    abs_corr_matrix : pd.DataFrame
        Absolute correlation matrix.
    threshold : float
        Features with |rho| >= threshold are treated as highly correlated.

    Returns
    -------
    cluster_df : pd.DataFrame
        Feature-cluster mapping.
    """
    features = abs_corr_matrix.columns.tolist()

    # distance = 1 - abs(correlation)
    dist = 1.0 - abs_corr_matrix.values

    # numerical safety
    dist = np.clip(dist, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)

    # convert square distance matrix to condensed vector
    condensed_dist = squareform(dist, checks=False)

    # complete linkage makes clusters stricter:
    # all variables in the same cluster tend to be mutually correlated
    Z = linkage(condensed_dist, method='complete')

    # distance threshold = 1 - correlation threshold
    cluster_labels = fcluster(
        Z,
        t=1.0 - threshold,
        criterion='distance',
    )

    cluster_df = pd.DataFrame(
        {
            'feature': features,
            'cluster': cluster_labels,
        }
    )

    return cluster_df


# 共线性阈值
corr_threshold = 0.6

cluster_df = cluster_correlated_features(
    abs_corr_matrix=abs_corr,
    threshold=corr_threshold
)

print(f'Number of correlation clusters: {cluster_df["cluster"].nunique()}')


# ============================================================
# 4. 计算每个 factor 与三个目标变量的 Spearman 关系
# ============================================================

y_df = q_coef.copy()
y = y_df.drop(['basin_id'], axis=1)

feature_target_corr_records = []

for feat in X.columns:
    record = {'feature': feat}

    for y_col in y.columns:
        tmp = pd.concat([X[feat], y[y_col]], axis=1).dropna()

        if len(tmp) < 10:
            rho = np.nan
        else:
            rho = tmp.iloc[:, 0].corr(tmp.iloc[:, 1], method='spearman')

        record[f'rho_with_{y_col}'] = rho
        record[f'abs_rho_with_{y_col}'] = np.abs(rho)
        
    feature_target_corr_records.append(record)

feature_target_corr = pd.DataFrame(feature_target_corr_records)

abs_cols = [f'abs_rho_with_{y}' for y in ['q_alpha', 'q_decay', 'q_aggregation']]

feature_target_corr['max_abs_target_rho'] = feature_target_corr[abs_cols].max(axis=1)
feature_target_corr['mean_abs_target_rho'] = feature_target_corr[abs_cols].mean(axis=1)

feature_target_corr.to_csv(
    os.path.join(outdir, '81-3-12_feature_target_spearman_corr.csv'),
    index=False
)


# ============================================================
# 5. 选择每个相关簇的代表变量
# ============================================================

def choose_representative_features(
    X,
    cluster_df,
    feature_target_corr,
    selection_score_col='max_abs_target_rho'
):
    """
    Select one representative feature from each correlation cluster.
    """
    missing_rate = X.isna().mean().rename('missing_rate').reset_index()
    missing_rate = missing_rate.rename(columns={'index': 'feature'})

    n_unique = X.nunique(dropna=True).rename('n_unique').reset_index()
    n_unique = n_unique.rename(columns={'index': 'feature'})

    info = (
        cluster_df.
        merge(feature_target_corr, on='feature', how='left').
        merge(missing_rate, on='feature', how='left').
        merge(n_unique, on='feature', how='left')
    )

    selected_records = []
    dropped_records = []

    for cluser_id, sub in info.groupby('cluster'):
        sub = sub.copy()

        # 排序规则：
        # 1. 与目标变量最大绝对相关性越高越好
        # 2. 缺失率越低越好
        # 3. 非缺失唯一值越多越好
        # 4. 变量名越短越好，作为最后 tie-breaker
        sub['name_length'] = sub['feature'].str.len()

        sub_sorted = sub.sort_values(
            by=[selection_score_col, 'missing_rate', 'n_unique', 'name_length'],
            ascending=[False, True, False, True]
        )

        selected = sub_sorted.iloc[0].copy()
        selected_records.append(selected)

        dropped = sub_sorted.iloc[1:].copy()
        if len(dropped) > 0:
            dropped['selected_representative'] = selected['feature']
            dropped_records.append(dropped)

    selected_df = pd.DataFrame(selected_records)

    if len(dropped_records) > 0:
        dropped_df = pd.concat(dropped_records, axis=0)
    else:
        dropped_df = pd.DataFrame()
    
    selected_features = selected_df['feature'].tolist()

    return selected_features, selected_df, dropped_df


selected_features, selected_df, dropped_df = choose_representative_features(
    X=X,
    cluster_df=cluster_df,
    feature_target_corr=feature_target_corr,
    selection_score_col='max_abs_target_rho'
)

selected_df.to_csv(
    os.path.join(outdir, '81-3-12_selected_representative_features.csv'),
    index=False
)

dropped_df.to_csv(
    os.path.join(outdir, '81-3-12_dropped_collinear_features.csv'),
    index=False
)

print(f'Original predictors: {X.shape[1]}')
print(f'Selected predictors: {len(selected_features)}')


# ============================================================
# 6. 输出最终 SHAP 数据表
# ============================================================

final_df = pd.concat(
    [
        y_df,
        X[selected_features]
    ], 
    axis=1
)

final_df.to_csv(
    os.path.join(outdir, '81-3-12_final_data_for_xgboost_shap.csv'),
    index=False
)

with open(os.path.join(outdir, '81-3-12_selected_feature_list.txt'), 'w') as f:
    for feat in selected_features:
        f.write(feat + '\n')

print('Final SHAP-ready table saved.')


# %%
