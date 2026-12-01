#%%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory


outdir = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '99_Results/81_Attribution_Analysis/81-3_Skill_Regression_Coefficient_SHAP_Analysis/'
)

# ============================================================
# 0. 读取数据
# ============================================================
def standardize_basin_id(s):
    """统一流域ID格式。"""
    return s.astype(str).str.extract(r"(\d+)")[0].str.zfill(8)

# 读取气象预报技能因子文件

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

# 读取CAMELS流域属性文件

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

# 读取spearman corr数据文件
corr_csv = pd.read_csv(outdir + '81-3-12_contribution_factors_spearman_corr_signed.csv', 
                    index_col=0)



# ============================================================
# 1. 构建分组信息（基于你已经读入的原始因子表）
# ============================================================

group_defs = [
    ('Meteo forecast skill', 'prcp',
     [c for c in prcp_factors.columns if c != 'basin_id']),
    ('Meteo forecast skill', 'tmin',
     [c for c in tmin_factors.columns if c != 'basin_id']),
    ('Meteo forecast skill', 'tmax',
     [c for c in tmax_factors.columns if c != 'basin_id']),
    ('Meteo forecast skill', 'srad',
     [c for c in srad_factors.columns if c != 'basin_id']),

    ('CAMELS attributes', 'clim',
     [c for c in camels_clim_factors.columns if c != 'basin_id']),
    ('CAMELS attributes', 'geol',
     [c for c in camels_geo_factors.columns if c != 'basin_id']),
    ('CAMELS attributes', 'hydro',
     [c for c in camels_hydro_factors.columns if c != 'basin_id']),
    ('CAMELS attributes', 'soil',
     [c for c in camels_soil_factors.columns if c != 'basin_id']),
    ('CAMELS attributes', 'topo',
     [c for c in camels_topo_factors.columns if c != 'basin_id']),
    ('CAMELS attributes', 'vege',
     [c for c in camels_vege_factors.columns if c != 'basin_id']),
]

# 仅保留在 corr 中真实存在的列，并按照类别顺序排列
ordered_cols = []
subgroup_meta = []   # 二级类别信息
major_meta = []      # 一级大类信息

start_idx = 0
current_major = None
major_start = 0

for major_group, subgroup, cols in group_defs:
    cols_in_corr = [c for c in cols if c in corr_csv.columns]

    if len(cols_in_corr) == 0:
        continue

    ordered_cols.extend(cols_in_corr)

    subgroup_meta.append({
        'major': major_group,
        'subgroup': subgroup,
        'start': start_idx,
        'end': start_idx + len(cols_in_corr),
    })

    if current_major is None:
        current_major = major_group
        major_start = start_idx
    elif major_group != current_major:
        major_meta.append({
            'major': current_major,
            'start': major_start,
            'end': start_idx,
        })
        current_major = major_group
        major_start = start_idx

    start_idx += len(cols_in_corr)

# 最后一个 major group
if current_major is not None:
    major_meta.append({
        'major': current_major,
        'start': major_start,
        'end': start_idx,
    })

# 重排相关矩阵
corr_plot = corr_csv.loc[ordered_cols, ordered_cols].copy()
n = corr_plot.shape[0]


# ============================================================
# 2. 变量名美化
# ============================================================

def wrap_by_underscore(name, max_width=14):
    """
    将过长变量名按下划线尽量换行，避免标签过长。
    """
    if len(name) <= max_width:
        return name

    parts = name.split('_')
    lines = []
    current = parts[0]

    for p in parts[1:]:
        if len(current) + 1 + len(p) <= max_width:
            current += '_' + p
        else:
            lines.append(current)
            current = p
    lines.append(current)

    return '\n'.join(lines)

def pretty_label(col):
    """
    对变量名进行适度优化：
    1) 气象预报技能因子：prcp_alpha -> prcp\nα
    2) prcp_aggregation -> prcp\nagg
    3) 其他 CAMELS 变量适当按下划线换行
    """
    meteo_prefixes = ['prcp', 'tmin', 'tmax', 'srad']
    metric_map = {
        'alpha': 'α',
        'decay': 'decay',
        'aggregation': 'agg'
    }

    if '_' in col:
        first = col.split('_', 1)[0]
        if first in meteo_prefixes:
            var, metric = col.split('_', 1)
            metric_show = metric_map.get(metric, metric)
            return f'{var}\n{metric_show}'

    return wrap_by_underscore(col, max_width=14)


tick_labels = [pretty_label(c) for c in ordered_cols]


# ============================================================
# 3. 只保留下三角
# ============================================================

mat = corr_plot.values.copy()

# mask upper triangle，保留下三角（含对角线）
mask = np.triu(np.ones_like(mat, dtype=bool), k=1)
mat_masked = np.ma.masked_where(mask, mat)


# ============================================================
# 4. 绘图辅助函数：画外侧 bracket
# ============================================================

def draw_top_bracket(ax, start, end, y_axes, text, fontsize=12, lw=1.5):
    """
    在热力图上方画 bracket，并标注一级类别名
    start/end: 列范围，end 为开区间
    y_axes: bracket 在 axes 坐标中的高度
    """
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    x0 = start - 0.5
    x1 = end - 0.5

    ax.plot([x0, x1], [y_axes, y_axes], transform=trans,
            color='k', lw=lw, clip_on=False)
    ax.plot([x0, x0], [y_axes - 0.02, y_axes], transform=trans,
            color='k', lw=lw, clip_on=False)
    ax.plot([x1, x1], [y_axes - 0.02, y_axes], transform=trans,
            color='k', lw=lw, clip_on=False)

    ax.text((x0 + x1) / 2, y_axes + 0.01, text,
            transform=trans, ha='center', va='bottom',
            fontsize=fontsize, fontweight='bold')


def draw_left_bracket(ax, start, end, x_axes, text, fontsize=12, lw=1.5):
    """
    在热力图左侧画 bracket，并标注一级类别名
    """
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    y0 = start - 0.5
    y1 = end - 0.5

    ax.plot([x_axes, x_axes], [y0, y1], transform=trans,
            color='k', lw=lw, clip_on=False)
    ax.plot([x_axes, x_axes + 0.02], [y0, y0], transform=trans,
            color='k', lw=lw, clip_on=False)
    ax.plot([x_axes, x_axes + 0.02], [y1, y1], transform=trans,
            color='k', lw=lw, clip_on=False)

    ax.text(x_axes - 0.01, (y0 + y1) / 2, text,
            transform=trans, ha='right', va='center',
            rotation=90, fontsize=fontsize, fontweight='bold')


# ============================================================
# 5. 正式绘图
# ============================================================

# 根据变量数量自动控制图幅
fig_w = max(14, 0.34 * n + 6)
fig_h = max(12, 0.34 * n + 5)

fig, ax = plt.subplots(figsize=(fig_w, fig_h))

cmap = plt.cm.RdBu_r.copy()
cmap.set_bad(color='white')

im = ax.imshow(
    mat_masked, 
    cmap=cmap, 
    vmin=-1, 
    vmax=1,
    interpolation='none',
    aspect='equal',
)

# 坐标范围与方向
ax.set_xlim(-0.5, n - 0.5)
ax.set_ylim(n - 0.5, -0.5)

# ticks
ax.set_xticks(np.arange(n))
ax.set_yticks(np.arange(n))

ax.set_xticklabels(tick_labels, fontsize=7, rotation=90)
ax.set_yticklabels(tick_labels, fontsize=7)

ax.tick_params(axis='x', length=0, pad=2)
ax.tick_params(axis='y', length=0, pad=2)

# 去掉边框
for spine in ax.spines.values():
    spine.set_visible(False)

# ------------------------------------------------------------
# 5.1 画 subgroup 分界线（细）
# ------------------------------------------------------------
for meta in subgroup_meta[:-1]:
    boundary = meta['end'] - 0.5
    ax.axvline(boundary, color='k', lw=0.8)
    ax.axhline(boundary, color='k', lw=0.8)

# ------------------------------------------------------------
# 5.2 画 major group 分界线（粗）
# ------------------------------------------------------------
for meta in major_meta[:-1]:
    boundary = meta['end'] - 0.5
    ax.axvline(boundary, color='k', lw=1.8)
    ax.axhline(boundary, color='k', lw=1.8)

# ------------------------------------------------------------
# 5.3 在上方/左侧标注 subgroup 名称
# ------------------------------------------------------------
trans_top = blended_transform_factory(ax.transData, ax.transAxes)
trans_left = blended_transform_factory(ax.transAxes, ax.transData)

for meta in subgroup_meta:
    center = (meta['start'] + meta['end'] - 1) / 2

    # 上方 subgroup
    ax.text(center, 1.02, meta['subgroup'],
            transform=trans_top,
            ha='center', va='bottom',
            fontsize=10)

    # 左侧 subgroup
    ax.text(-0.02, center, meta['subgroup'],
            transform=trans_left,
            ha='right', va='center',
            fontsize=10)

# ------------------------------------------------------------
# 5.4 在最外层标注一级大类
# ------------------------------------------------------------
for meta in major_meta:
    draw_top_bracket(ax, meta['start'], meta['end'],
                     y_axes=1.10, text=meta['major'],
                     fontsize=12, lw=1.5)

    draw_left_bracket(ax, meta['start'], meta['end'],
                      x_axes=-0.11, text=meta['major'],
                      fontsize=12, lw=1.5)

# colorbar
cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label("Spearman's ρ", fontsize=11)
cbar.ax.tick_params(labelsize=9)

# 布局
plt.subplots_adjust(
    left=0.28,   # 给左侧类别标注留空间
    right=0.96,
    bottom=0.16,
    top=0.82     # 给上方 subgroup + major group 留空间
)

# %%
