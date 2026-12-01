#%%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

# ============================================================
# Figure size configuration
# ============================================================

FIGURE_CONFIG = {

    # --------------------------------------------------------
    # Large panels
    # --------------------------------------------------------
    'Meteo forecast skill': {
        'figsize': (8.0, 8.0),
        'ax_rect': [0.22, 0.20, 0.62, 0.62],
        'cbar_rect': [0.87, 0.25, 0.025, 0.52],
    },

    'Climate': {
        'figsize': (8.0, 8.0),
        'ax_rect': [0.22, 0.20, 0.62, 0.62],
        'cbar_rect': [0.87, 0.25, 0.025, 0.52],
    },

    'Hydrology': {
        'figsize': (8.0, 8.0),
        'ax_rect': [0.22, 0.20, 0.62, 0.62],
        'cbar_rect': [0.87, 0.25, 0.025, 0.52],
    },

    'Soil': {
        'figsize': (8.0, 8.0),
        'ax_rect': [0.22, 0.20, 0.62, 0.62],
        'cbar_rect': [0.87, 0.25, 0.025, 0.52],
    },


    # --------------------------------------------------------
    # Small panels
    # --------------------------------------------------------
    'Geology': {
        'figsize': (6.5, 6.5),
        'ax_rect': [0.22, 0.20, 0.62, 0.62],
        'cbar_rect': [0.87, 0.25, 0.025, 0.52],
    },

    'Topography': {
        'figsize': (6.5, 6.5),
        'ax_rect': [0.22, 0.20, 0.62, 0.62],
        'cbar_rect': [0.87, 0.25, 0.025, 0.52],
    },

    'Vegetation': {
        'figsize': (6.5, 6.5),
        'ax_rect': [0.22, 0.20, 0.62, 0.62],
        'cbar_rect': [0.87, 0.25, 0.025, 0.52],
    },
}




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
# 1. 分类别绘制 Spearman correlation triangle matrix
# ============================================================
corr_fig_dir = os.path.join(
    outdir,
    '81-3-13-1_Spearman_Correlation_Matrix_By_Group'
)
os.makedirs(corr_fig_dir, exist_ok=True)


# ------------------------------------------------------------
# 1.2 定义各类别包含的 factors
# ------------------------------------------------------------

# Meteo forecast skill:
# 将 prcp / tmin / tmax / srad 四类气象变量全部放在一个矩阵中
meteo_cols = (
    [c for c in prcp_factors.columns if c != 'basin_id']
    + [c for c in tmin_factors.columns if c != 'basin_id']
    + [c for c in tmax_factors.columns if c != 'basin_id']
    + [c for c in srad_factors.columns if c != 'basin_id']
)

factor_groups = {
    'Meteo forecast skill': meteo_cols,

    'Climate': [
        c for c in camels_clim_factors.columns
        if c != 'basin_id'
    ],

    'Geology': [
        c for c in camels_geo_factors.columns
        if c != 'basin_id'
    ],

    'Hydrology': [
        c for c in camels_hydro_factors.columns
        if c != 'basin_id'
    ],

    'Soil': [
        c for c in camels_soil_factors.columns
        if c != 'basin_id'
    ],

    'Topography': [
        c for c in camels_topo_factors.columns
        if c != 'basin_id'
    ],

    'Vegetation': [
        c for c in camels_vege_factors.columns
        if c != 'basin_id'
    ],
}


# 用于输出文件名
group_file_names = {
    'Meteo forecast skill': 'meteo_fcst',
    'Climate': 'clim',
    'Geology': 'geol',
    'Hydrology': 'hydro',
    'Soil': 'soil',
    'Topography': 'topo',
    'Vegetation': 'vege',
}


# ============================================================
# 2. Variable label formatting
# ============================================================

def wrap_by_underscore(name, max_width=14):
    """
    对较长的 CAMELS factor 名称按照 "_" 自动换行。
    """
    if len(name) <= max_width:
        return name

    parts = name.split('_')

    if len(parts) == 1:
        return name

    lines = []
    current = parts[0]

    for p in parts[1:]:

        candidate = current + '_' + p

        if len(candidate) <= max_width:
            current = candidate

        else:
            lines.append(current)
            current = p

    lines.append(current)

    return '\n'.join(lines)


def pretty_label(col):
    """
    美化 factor 名称。

    气象预报技能：
        prcp_alpha        -> prcp + α
        prcp_decay        -> prcp + D
        prcp_aggregation  -> prcp + G

    CAMELS attributes：
        按 "_" 自动换行。
    """

    meteo_prefixes = ['prcp', 'tmin', 'tmax', 'srad']

    metric_map = {
        'alpha': r'$\alpha$',
        'decay': r'$D$',
        'aggregation': r'$G$',
    }

    if '_' in col:

        first = col.split('_', 1)[0]

        if first in meteo_prefixes:

            var, metric = col.split('_', 1)

            metric_show = metric_map.get(
                metric,
                metric
            )

            return f'{var}\n{metric_show}'

    return wrap_by_underscore(
        col,
        max_width=14
    )


# ============================================================
# 3. Plotting function
# ============================================================

def plot_corr_triangle(
    corr_df,
    cols,
    group_name,
    save_name,
    outdir,
    annotate=False,
    show_title=True,
):
    """
    为一个 factor category 绘制 Spearman correlation
    lower-triangle matrix。

    Parameters
    ----------
    corr_df : DataFrame
        完整 Spearman correlation matrix。

    cols : list
        当前类别中包含的 factor 名称。

    group_name : str
        图标题。

    save_name : str
        保存文件名。

    outdir : str
        输出路径。

    annotate : bool
        是否在格点内部标注 Spearman rho 数值。

    show_title : bool
        是否显示图标题。
    """
    if group_name in [
        'Meteo forecast skill',
        'Climate',
        'Hydrology',
        'Soil',
    ]:
        number_fontsize = 8
        tick_fontsize = 9

    else:
        number_fontsize = 9
        tick_fontsize = 9

    # --------------------------------------------------------
    # 3.1 只保留 corr matrix 中真实存在的 variables
    # --------------------------------------------------------
    valid_cols = [
        c for c in cols
        if (
            c in corr_df.columns
            and
            c in corr_df.index
        )
    ]

    if len(valid_cols) == 0:
        print(
            f'[Warning] No variables found for '
            f'{group_name}'
        )
        return

    print('\n' + '=' * 80)
    print(f'Plotting: {group_name}')
    print(f'N factors: {len(valid_cols)}')

    # 输出 variables，方便检查
    for c in valid_cols:
        print(f'  {c}')

    # --------------------------------------------------------
    # 3.2 Extract submatrix
    # --------------------------------------------------------
    corr_sub = corr_df.loc[
        valid_cols,
        valid_cols
    ].copy()

    mat = corr_sub.to_numpy(dtype=float)

    n = len(valid_cols)

    # --------------------------------------------------------
    # 3.3 Mask upper triangle
    #
    # k=1:
    # 保留下三角 + diagonal
    # --------------------------------------------------------
    mask = np.triu(
        np.ones_like(mat, dtype=bool),
        k=1
    )

    mat_masked = np.ma.masked_where(
        mask,
        mat
    )

    # ========================================================
    # 3.4 Fixed figure layout
    # ========================================================

    config = FIGURE_CONFIG[group_name]

    fig = plt.figure(
        figsize=config['figsize']
    )

    # 固定 heatmap 在整个 figure 中的位置
    ax = fig.add_axes(
        config['ax_rect']
    )

    # --------------------------------------------------------
    # 3.5 Colormap
    # --------------------------------------------------------
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad('white')

    im = ax.imshow(
        mat_masked,
        cmap=cmap,
        vmin=-1,
        vmax=1,
        interpolation='none',
        aspect='equal',
    )

    # --------------------------------------------------------
    # 3.6 Axis labels
    # --------------------------------------------------------
    tick_labels = [
        pretty_label(c)
        for c in valid_cols
    ]

    ax.set_xticks(
        np.arange(n)
    )

    ax.set_yticks(
        np.arange(n)
    )

    ax.set_xticklabels(
        tick_labels,
        fontsize=tick_fontsize,
        rotation=90,
        ha='center',
    )

    ax.set_yticklabels(
        tick_labels,
        fontsize=tick_fontsize,
    )

    ax.tick_params(
        axis='both',
        which='both',
        length=0,
    )

    ax.tick_params(
        axis='x',
        pad=4,
    )

    ax.tick_params(
        axis='y',
        pad=4,
    )

    # --------------------------------------------------------
    # 3.7 Correct coordinate range
    # --------------------------------------------------------
    ax.set_xlim(
        -0.5,
        n - 0.5
    )

    ax.set_ylim(
        n - 0.5,
        -0.5
    )

    # --------------------------------------------------------
    # 3.8 Remove spines
    # --------------------------------------------------------
    for spine in ax.spines.values():
        spine.set_visible(False)

    # --------------------------------------------------------
    # 3.9 Optional numerical annotation
    # --------------------------------------------------------
    if annotate:

        for i in range(n):
            for j in range(n):

                # 只在 lower triangle 标数值
                if j <= i:

                    value = mat[i, j]

                    if np.isnan(value):
                        continue

                    # 根据背景深浅选择 black / white
                    if abs(value) >= 0.55:
                        text_color = 'white'
                    else:
                        text_color = 'black'

                    ax.text(
                        j,
                        i,
                        f'{value:.2f}',
                        ha='center',
                        va='center',
                        fontsize=number_fontsize,
                        color=text_color,
                    )

    # --------------------------------------------------------
    # 3.10 Title
    # --------------------------------------------------------
    if show_title:

        ax.set_title(
            group_name,
            fontsize=14,
            pad=12,
        )

    # --------------------------------------------------------
    # 3.11 Colorbar
    #
    # 所有 category 统一 [-1, 1]
    # --------------------------------------------------------
    cax = fig.add_axes(
        config['cbar_rect']
    )

    cbar = fig.colorbar(
        im,
        cax=cax
    )

    cbar.set_label(
        "Spearman's " + r'$\rho$',
        fontsize=11,
    )

    cbar.set_ticks(
        [-1, -0.5, 0, 0.5, 1]
    )

    cbar.ax.tick_params(
        labelsize=9,
        length=3,
    )

    # --------------------------------------------------------
    # 3.12 Save figure
    # --------------------------------------------------------
    png_file = os.path.join(
        outdir,
        f'{save_name}_spearman_corr_triangle.jpg'
    )

    fig.savefig(
        png_file,
        dpi=300,
        facecolor='white'
    )

    plt.close(fig)

    print(f'Saved PNG: {png_file}')


# ============================================================
# 4. Plot all factor categories
# ============================================================

for group_name, cols in factor_groups.items():

    plot_corr_triangle(
        corr_df=corr_csv,
        cols=cols,
        group_name=group_name,
        save_name=group_file_names[group_name],
        outdir=corr_fig_dir,

        # ----------------------------------------------------
        # 如果需要在 matrix 中显示 rho 数字，
        # 修改为 True
        # ----------------------------------------------------
        annotate=True,

        # ----------------------------------------------------
        # 后续如果需要自己拼成一个大图，
        # 可以考虑设为 False，
        # 然后在最终组合图中统一添加 panel title
        # ----------------------------------------------------
        show_title=True,
    )


print('\n' + '=' * 80)
print('All category-wise correlation matrices finished.')
print(f'Output directory:')
print(corr_fig_dir)








# %%
