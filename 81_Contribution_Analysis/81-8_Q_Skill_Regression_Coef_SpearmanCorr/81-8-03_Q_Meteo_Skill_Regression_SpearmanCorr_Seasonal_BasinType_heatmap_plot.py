#%%
# ============================================================
# Grouped Spearman heatmap
# Runoff response-surface coefficients vs meteo skill coefficients
# and CAMELS catchment attributes
#
# Layout: 2 rows x 2 columns
# Rows: Cold / Warm
# Columns: Rain-dominated / Snow-dominated
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from matplotlib.colors import TwoSlopeNorm


# ============================================================
# 0. User settings
# ============================================================

# ------------------------------------------------------------
# 0.1 Paths
# ------------------------------------------------------------

coef_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-7_Seasonal_Skill_Regression_Against_Horizon_Accumulation/'

# 径流预报技能二维曲面系数
RUNOFF_COEF_PATH = (
    coef_dir + '81-7-01_NSE_response_surface_coefficients(no_Interaction)_warm_cold.csv'
)

# 四个气象变量预报技能二维曲面系数
# key 会作为变量前缀，例如 prcp_DecayRate, tmin_AggregationEffect
METEO_COEF_PATHS = {
    'prcp': coef_dir + '81-7-03_EMOSforcing_Prcp_CRPSS_response_surface_coefficients(with_Interaction)_warm_cold.csv',
    'tmin': coef_dir + '81-7-04_EMOSforcing_Tmin_CRPSS_response_surface_coefficients(with_Interaction)_warm_cold.csv',
    'tmax': coef_dir + '81-7-05_EMOSforcing_Tmax_CRPSS_response_surface_coefficients(with_Interaction)_warm_cold.csv',
    'srad': coef_dir + '81-7-06_EMOSforcing_Srad_CRPSS_response_surface_coefficients(with_Interaction)_warm_cold.csv',
}

# CAMELS 属性文件夹
# 该文件夹下应包含：
# camels_clim.txt, camels_hydro.txt, camels_topo.txt,
# camels_soil.txt, camels_geol.txt, camels_vege.txt 等
CAMELS_ATTR_DIR = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '00_CAMELS_dataset_precessing/camels_attributes_v2.0'
)

# 输出文件夹
OUTDIR = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-8_Q_Skill_Regression_Coef_SpearmanCorr/'
os.makedirs(OUTDIR, exist_ok=True)

OUT_CORR_CSV = os.path.join(OUTDIR, '81-8-03_grouped_spearman_all_candidates.csv')
OUT_SELECTED_CSV = os.path.join(OUTDIR, '81-8-03_grouped_spearman_selected_candidates.csv')
OUT_FIG = os.path.join(OUTDIR, '81-8-03_Q_Meteo_Skill_Regression_SpearmanCorr_Seasonal_BasinType_heatmap_plot.jpg')


# ------------------------------------------------------------
# 0.2 Coefficient columns
# ------------------------------------------------------------

# csv 中二维曲面系数的原始列名
COEF_COLS = [
    'alpha',
    'DecayRate',
    'AggregationEffect',
]

# 作为因变量时，给径流系数加 q_ 前缀，避免和气象变量系数重名
RUNOFF_RENAME_DICT = {
    'alpha': 'q_alpha',
    'DecayRate': 'q_DecayRate',
    'AggregationEffect': 'q_AggregationEffect',
}

RESPONSE_COLS = [
    'q_alpha',
    'q_DecayRate',
    'q_AggregationEffect',
]

RESPONSE_LABELS = {
    'q_alpha': r'Overall skill level $\alpha$',
    'q_DecayRate': r'Skill-decay parameter $D$',
    'q_AggregationEffect': r'Aggregation-effect parameter $G$',
}
EASY_RESPONSE_LABELS = {
    'q_alpha': r'$\alpha$',
    'q_DecayRate': r'$D$',
    'q_AggregationEffect': r'$G$',
}



# ------------------------------------------------------------
# 0.3 CAMELS attributes to use
# ------------------------------------------------------------

# 推荐先用这些与水文气候机制关系比较清楚的变量。
# 如果某个变量在你的 CAMELS 文件中不存在，代码会自动跳过。
CAMELS_ATTR_SELECTED = {
    "clim": [
        "p_seasonality",
        "frac_snow",
        "aridity",
    ],

    "geol": [
        "carbonate_rocks_frac",
        "geol_permeability",
    ],

    "hydro": [
        "runoff_ratio",
        "baseflow_index",
        "stream_elas",
    ],

    "soil": [
        "soil_depth_pelletier",
        "soil_conductivity",
        "max_water_content",
        "clay_frac",
    ],

    "topo": [
        "slope_mean",
        "area_gages2",
    ],

    "vege": [
        "frac_forest",
        "lai_max",
    ],
}

# 如果你想读取某一类文件中的全部变量，可以把对应值设为 None，例如：
# CAMELS_ATTR_SELECTED = {
#     'clim': None,
#     'hydro': None,
#     'topo': None,
# }


# ------------------------------------------------------------
# 0.4 Panel and feature selection
# ------------------------------------------------------------

SEASON_ORDER = ['Cold', 'Warm']
BASIN_TYPE_ORDER = ['Rain-dominated', 'Snow-dominated']

GROUP_TITLES = {
    ('Cold', 'Rain-dominated'): 'Cold | Rain-dominated',
    ('Cold', 'Snow-dominated'): 'Cold | Snow-dominated',
    ('Warm', 'Rain-dominated'): 'Warm | Rain-dominated',
    ('Warm', 'Snow-dominated'): 'Warm | Snow-dominated',
}

# 每个子图最多展示几个自变量。
# 你可以改成 6 或 8。
TOP_K_FEATURES_PER_PANEL = 8

# 至少展示几个自变量。
# 如果达到相关阈值的变量太少，会自动补足到这个数量。
MIN_FEATURES_PER_PANEL = 6

# 优先展示 max(|rho|) 大于该阈值的变量。
MIN_ABS_RHO_TO_SHOW = 0.20

# 每个相关计算至少需要多少个流域。
MIN_N = 20

# 是否使用 FDR 校正后的 q 值标星
USE_FDR = True


# ------------------------------------------------------------
# 0.5 Figure settings
# ------------------------------------------------------------

FIGSIZE = (14.5, 8)
CMAP = 'RdBu_r'
VMIN, VMAX = -1.0, 1.0

plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 0.8


# ============================================================
# 1. Basic helper functions
# ============================================================

def find_col(df, candidates, required=True):
    """
    Find a column from possible candidate names.
    Case-insensitive.
    """
    lower_to_real = {c.lower(): c for c in df.columns}

    for c in candidates:
        if c in df.columns:
            return c

    for c in candidates:
        if c.lower() in lower_to_real:
            return lower_to_real[c.lower()]

    if required:
        raise KeyError(f'Cannot find any column from: {candidates}')

    return None


def normalize_season(x):
    """
    Normalize season labels.
    """
    if pd.isna(x):
        return np.nan

    s = str(x).strip().lower().replace('_', ' ').replace('-', ' ')

    if s in ['cold', 'cold season', 'cool', 'cool season', 'winter']:
        return 'Cold'

    if s in ['warm', 'warm season', 'summer']:
        return 'Warm'

    return str(x)


def normalize_basin_type(x):
    """
    Normalize basin type labels.
    """
    if pd.isna(x):
        return np.nan

    s = str(x).strip().lower().replace('_', ' ').replace('-', ' ')

    if 'snow' in s:
        return 'Snow-dominated'

    if 'rain' in s:
        return 'Rain-dominated'

    return str(x)


def bh_fdr(pvals):
    """
    Benjamini-Hochberg FDR correction.
    Avoids dependency on statsmodels.
    """
    pvals = np.asarray(pvals, dtype=float)
    qvals = np.full_like(pvals, np.nan, dtype=float)

    valid = np.isfinite(pvals)

    if valid.sum() == 0:
        return qvals

    p = pvals[valid]
    n = len(p)

    order = np.argsort(p)
    ranked_p = p[order]

    ranked_q = ranked_p * n / (np.arange(n) + 1)
    ranked_q = np.minimum.accumulate(ranked_q[::-1])[::-1]
    ranked_q = np.clip(ranked_q, 0, 1)

    q = np.empty_like(ranked_q)
    q[order] = ranked_q

    qvals[valid] = q

    return qvals


def significance_star(p_or_q):
    """
    Significance stars.
    """
    if not np.isfinite(p_or_q):
        return ''

    if p_or_q < 0.001:
        return '***'
    elif p_or_q < 0.01:
        return '**'
    elif p_or_q < 0.05:
        return '*'
    else:
        return ''


def safe_spearman(x, y, min_n=20):
    """
    Robust Spearman correlation.
    """
    tmp = pd.DataFrame({'x': x, 'y': y})
    tmp = tmp.replace([np.inf, -np.inf], np.nan).dropna()

    n = len(tmp)

    if n < min_n:
        return np.nan, np.nan, n

    if tmp['x'].nunique() < 2 or tmp['y'].nunique() < 2:
        return np.nan, np.nan, n

    rho, pval = spearmanr(tmp['x'].values, tmp['y'].values)

    return rho, pval, n


# ============================================================
# 2. Read coefficient csv files
# ============================================================

def read_surface_coef_csv(path, coef_cols=COEF_COLS):
    """
    Read response-surface coefficient csv.

    Expected columns:
        basin_id / gauge_id
        season
        basin_type
        alpha
        DecayRate
        AggregationEffect

    If flag exists, only flag == 0 is retained.
    """
    df = pd.read_csv(path)

    basin_col = find_col(df, ['basin_id', 'gauge_id', 'gage_id', 'hru_id', 'site_no'])
    season_col = find_col(df, ['season'])
    basin_type_col = find_col(df, ['basin_type', 'basinType', 'type', 'hydro_type'])

    rename_dict = {
        basin_col: 'basin_id',
        season_col: 'season',
        basin_type_col: 'basin_type',
    }

    for c in coef_cols:
        real_c = find_col(df, [c])
        rename_dict[real_c] = c

    df = df.rename(columns=rename_dict)

    df['basin_id'] = df['basin_id'].astype(str).str.zfill(8)
    df['season'] = df['season'].apply(normalize_season)
    df['basin_type'] = df['basin_type'].apply(normalize_basin_type)

    if 'flag' in df.columns:
        df = df[df['flag'] == 0].copy()

    keep_cols = ['basin_id', 'season', 'basin_type'] + coef_cols

    return df[keep_cols].copy()


# ============================================================
# 3. Read CAMELS attributes
# ============================================================

def read_one_camels_attr_file(filepath, selected_cols=None):
    """
    Read one CAMELS attribute txt file.

    CAMELS-US attribute files are usually semicolon-separated,
    with gauge_id as the first column.
    """
    if not os.path.exists(filepath):
        print(f'[Warning] CAMELS file not found: {filepath}')
        return None, []

    # CAMELS 属性文件通常是 ; 分隔
    df = pd.read_csv(filepath, sep=';')

    basin_col = find_col(df, ['gauge_id', 'basin_id', 'gage_id', 'site_no'])
    df = df.rename(columns={basin_col: 'basin_id'})
    df['basin_id'] = df['basin_id'].astype(str).str.zfill(8)

    if selected_cols is None:
        use_cols = [
            c for c in df.columns
            if c != 'basin_id' and pd.api.types.is_numeric_dtype(df[c])
        ]
    else:
        use_cols = [
            c for c in selected_cols
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
        ]

        missing_cols = [
            c for c in selected_cols
            if c not in df.columns
        ]

        if len(missing_cols) > 0:
            print(f'[Warning] Missing columns in {os.path.basename(filepath)}:')
            print('   ', missing_cols)

    return df[['basin_id'] + use_cols].copy(), use_cols


def read_camels_attributes(attr_dir, attr_selected):
    """
    Read and merge selected CAMELS attributes.

    Parameters
    ----------
    attr_dir : str
        Directory containing camels_clim.txt, camels_hydro.txt, etc.

    attr_selected : dict
        Example:
        {
            'clim': ['p_mean', 'aridity', 'frac_snow'],
            'topo': ['elev_mean', 'slope_mean'],
            'hydro': None,
        }

    Returns
    -------
    camels_df : DataFrame
        basin_id + selected attributes

    camels_cols : list
        selected attribute columns
    """
    merged = None
    camels_cols = []

    for attr_group, selected_cols in attr_selected.items():
        filepath = os.path.join(attr_dir, f'camels_{attr_group}.txt')

        one_df, one_cols = read_one_camels_attr_file(
            filepath,
            selected_cols=selected_cols
        )

        if one_df is None:
            continue

        if merged is None:
            merged = one_df.copy()
        else:
            merged = merged.merge(one_df, on='basin_id', how='outer')

        camels_cols.extend(one_cols)

    if merged is None:
        raise RuntimeError('No CAMELS attributes were successfully read.')

    # 去重，防止不同文件中有重名变量
    camels_cols = list(dict.fromkeys(camels_cols))

    return merged, camels_cols


# ============================================================
# 4. Build merged dataframe
# ============================================================

# ------------------------------------------------------------
# 4.1 Runoff coefficients as response variables
# ------------------------------------------------------------

runoff_df = read_surface_coef_csv(RUNOFF_COEF_PATH, coef_cols=COEF_COLS)

runoff_df = runoff_df.rename(columns=RUNOFF_RENAME_DICT)

merged_df = runoff_df.copy()


# ------------------------------------------------------------
# 4.2 Meteo coefficients as candidate explanatory variables
# ------------------------------------------------------------

meteo_factor_cols = []

for var_name, path in METEO_COEF_PATHS.items():
    meteo_df = read_surface_coef_csv(path, coef_cols=COEF_COLS)

    rename_dict = {}

    for c in COEF_COLS:
        if c == 'alpha':
            cc = 'alpha'
        if c == 'DecayRate':
            cc = 'decay'
        if c == 'AggregationEffect':
            cc = 'aggregation'

        new_c = f'{var_name}_{cc} (meteo fcst)'
        rename_dict[c] = new_c
        meteo_factor_cols.append(new_c)

    meteo_df = meteo_df.rename(columns=rename_dict)

    merged_df = merged_df.merge(
        meteo_df,
        on=['basin_id', 'season', 'basin_type'],
        how='inner'
    )


# ------------------------------------------------------------
# 4.3 CAMELS attributes as candidate explanatory variables
# ------------------------------------------------------------

camels_df, camels_factor_cols = read_camels_attributes(
    CAMELS_ATTR_DIR,
    CAMELS_ATTR_SELECTED
)

merged_df = merged_df.merge(
    camels_df,
    on='basin_id',
    how='left'
)


# ------------------------------------------------------------
# 4.4 Candidate factors
# ------------------------------------------------------------

candidate_factor_cols = meteo_factor_cols + camels_factor_cols

candidate_factor_cols = [
    c for c in candidate_factor_cols
    if c in merged_df.columns and pd.api.types.is_numeric_dtype(merged_df[c])
]

print('Merged dataframe shape:', merged_df.shape)
print('Number of candidate factors:', len(candidate_factor_cols))
print('Candidate factors:')
for c in candidate_factor_cols:
    print('  ', c)


# ============================================================
# 5. Labels
# ============================================================

def build_feature_label_dict(feature_cols):
    """
    Build display labels for heatmap x-axis.

    Meteo forecast-skill variables:
        prcp_alpha       -> Precipitation α
        prcp_decay       -> Precipitation D
        prcp_aggregation -> Precipitation G

        tmin_* -> Tmin. temperature ...
        tmax_* -> Tmax. temperature ...
        srad_* -> Shortwave radiation ...

    α, D, G are shown in italic math font.
    """
    label_dict = {}

    # --------------------------------------------------------
    # Meteo forecast-skill variable names
    # --------------------------------------------------------
    variable_labels = {
        'prcp': 'Precipitation',
        'tmin': 'Min. temperature',
        'tmax': 'Max. temperature',
        'srad': 'Shortwave radiation',
    }

    coef_labels = {
        'alpha': r'$\alpha$',
        'decay': r'$D$',
        'aggregation': r'$G$',
    }

    # --------------------------------------------------------
    # CAMELS attribute labels
    # --------------------------------------------------------
    camels_labels = {
        'p_seasonality': 'Precipitation seasonality (clim)',
        'frac_snow': 'Snow fraction (clim)',
        'aridity': 'Aridity (clim)',

        'carbonate_rocks_frac': 'Carbonate rock fraction (geol)',
        'geol_permeability': 'Geological permeability (geol)',

        'runoff_ratio': 'Runoff ratio (hydro)',
        'baseflow_index': 'Baseflow index (hydro)',
        'stream_elas': 'Streamflow elasticity (hydro)',

        'soil_depth_pelletier': 'Soil depth (soil)',
        'soil_conductivity': 'Soil conductivity (soil)',
        'max_water_content': 'Maximum water content (soil)',
        'clay_frac': 'Clay fraction (soil)',

        'slope_mean': 'Mean slope (topo)',
        'area_gages2': 'Catchment area (topo)',

        'frac_forest': 'Forest fraction (vege)',
        'lai_max': 'Maximum leaf area index (vege)',
    }

    # --------------------------------------------------------
    # Generate display labels
    # --------------------------------------------------------
    for f in feature_cols:

        label = f

        # ====================================================
        # 1. Meteo forecast-skill parameters
        #
        # Current internal names:
        # prcp_alpha (meteo fcst)
        # prcp_decay (meteo fcst)
        # prcp_aggregation (meteo fcst)
        # ====================================================
        if '(meteo fcst)' in f:

            # Remove group suffix only for parsing
            base_name = (
                f.replace(' (meteo fcst)', '')
                 .strip()
            )

            for var_name, var_label in variable_labels.items():

                prefix = f'{var_name}_'

                if base_name.startswith(prefix):

                    coef_name = base_name[len(prefix):]

                    if coef_name in coef_labels:
                        label = (
                            f'{var_label} '
                            f'{coef_labels[coef_name]}'
                            f' (meteo fcst)'
                        )

                    break

        # ====================================================
        # 2. CAMELS attributes
        # ====================================================
        elif f in camels_labels:
            label = camels_labels[f]

        label_dict[f] = label

    return label_dict


FEATURE_LABELS = build_feature_label_dict(candidate_factor_cols)


# ============================================================
# 6. Spearman correlation
# ============================================================

records = []

for season in SEASON_ORDER:
    for basin_type in BASIN_TYPE_ORDER:
        gdf = merged_df[
            (merged_df['season'] == season) &
            (merged_df['basin_type'] == basin_type)
        ].copy()

        for response in RESPONSE_COLS:
            for factor in candidate_factor_cols:

                rho, pval, n = safe_spearman(
                    gdf[response],
                    gdf[factor],
                    min_n=MIN_N
                )

                records.append({
                    'season': season,
                    'basin_type': basin_type,
                    'response': response,
                    'factor': factor,
                    'rho': rho,
                    'pval': pval,
                    'n': n,
                })

corr_df = pd.DataFrame(records)


# ------------------------------------------------------------
# 6.1 FDR correction within each panel
# ------------------------------------------------------------

corr_df['qval'] = np.nan

for (season, basin_type), idx in corr_df.groupby(['season', 'basin_type']).groups.items():
    corr_df.loc[idx, 'qval'] = bh_fdr(corr_df.loc[idx, 'pval'].values)

corr_df.to_csv(OUT_CORR_CSV, index=False)
print(f'Saved all correlation results to: {OUT_CORR_CSV}')


# ============================================================
# 7. Select top factors for each panel
# ============================================================

def select_top_factors_for_panel(
    corr_df,
    season,
    basin_type,
    top_k=8,
    min_features=6,
    min_abs_rho=0.20
):
    """
    For one panel, select strongest explanatory variables.

    Ranking score:
        max_abs_rho = max absolute Spearman rho across the three runoff coefficients.
    """
    sub = corr_df[
        (corr_df['season'] == season) &
        (corr_df['basin_type'] == basin_type)
    ].copy()

    score_df = (
        sub
        .groupby('factor', as_index=False)
        .agg(
            max_abs_rho=('rho', lambda x: np.nanmax(np.abs(x.values))),
            mean_abs_rho=('rho', lambda x: np.nanmean(np.abs(x.values))),
            min_pval=('pval', lambda x: np.nanmin(x.values)),
            min_qval=('qval', lambda x: np.nanmin(x.values)),
            max_n=('n', 'max')
        )
    )

    score_df = score_df.replace([np.inf, -np.inf], np.nan)
    score_df = score_df.dropna(subset=['max_abs_rho'])

    score_df = score_df.sort_values(
        ['max_abs_rho', 'mean_abs_rho'],
        ascending=False
    )

    selected = score_df[score_df['max_abs_rho'] >= min_abs_rho].copy()

    if len(selected) < min_features:
        selected = score_df.head(min_features).copy()

    selected = selected.head(top_k).copy()

    return selected['factor'].tolist(), score_df


panel_selected_factors = {}
score_df_list = []

for season in SEASON_ORDER:
    for basin_type in BASIN_TYPE_ORDER:

        selected_factors, score_df = select_top_factors_for_panel(
            corr_df,
            season=season,
            basin_type=basin_type,
            top_k=TOP_K_FEATURES_PER_PANEL,
            min_features=MIN_FEATURES_PER_PANEL,
            min_abs_rho=MIN_ABS_RHO_TO_SHOW
        )

        panel_selected_factors[(season, basin_type)] = selected_factors

        tmp = score_df.copy()
        tmp['season'] = season
        tmp['basin_type'] = basin_type
        tmp['selected'] = tmp['factor'].isin(selected_factors)

        score_df_list.append(tmp)

selected_score_df = pd.concat(score_df_list, ignore_index=True)
selected_score_df.to_csv(OUT_SELECTED_CSV, index=False)

print(f'Saved selected factor scores to: {OUT_SELECTED_CSV}')

for key, factors in panel_selected_factors.items():
    print('\nPanel:', key)
    for f in factors:
        print('  ', f)


# ============================================================
# 8. Plot 2 x 2 heatmap
# ============================================================

def get_panel_matrices(
    corr_df,
    season,
    basin_type,
    response_cols,
    factor_cols
):
    sub = corr_df[
        (corr_df['season'] == season) &
        (corr_df['basin_type'] == basin_type)
    ].copy()

    rho_mat = sub.pivot(index='response', columns='factor', values='rho')
    p_mat = sub.pivot(index='response', columns='factor', values='pval')
    q_mat = sub.pivot(index='response', columns='factor', values='qval')
    n_mat = sub.pivot(index='response', columns='factor', values='n')

    rho_mat = rho_mat.reindex(index=response_cols, columns=factor_cols)
    p_mat = p_mat.reindex(index=response_cols, columns=factor_cols)
    q_mat = q_mat.reindex(index=response_cols, columns=factor_cols)
    n_mat = n_mat.reindex(index=response_cols, columns=factor_cols)

    return rho_mat, p_mat, q_mat, n_mat


def plot_grouped_spearman_heatmap_2x2(
    corr_df,
    panel_selected_factors,
    response_cols,
    response_labels,
    easy_response_labels,
    feature_labels,
    season_order,
    basin_type_order,
    group_titles,
    figsize=(14.5, 7.2),
    cmap='RdBu_r',
    vmin=-1.0,
    vmax=1.0,
    use_fdr=True,
    savepath=None
):
    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=figsize,
        constrained_layout=False
    )

    norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
    im = None

    for i, season in enumerate(season_order):
        for j, basin_type in enumerate(basin_type_order):

            ax = axes[i, j]

            ax.text(
                -0.07, 1.075,
                f"({chr(97 + ((i*2)+j))})",
                transform=ax.transAxes,
                fontsize=13,
                fontweight='bold',
                ha='left', va='center',
            )

            selected_factors = panel_selected_factors[(season, basin_type)]

            rho_mat, p_mat, q_mat, n_mat = get_panel_matrices(
                corr_df=corr_df,
                season=season,
                basin_type=basin_type,
                response_cols=response_cols,
                factor_cols=selected_factors
            )

            im = ax.imshow(
                rho_mat.values,
                cmap=cmap,
                norm=norm,
                aspect='auto'
            )

            # ----------------------------
            # ticks
            # ----------------------------

            ax.set_yticks(np.arange(len(response_cols)))
            ax.set_yticklabels([
                response_labels.get(c, c) for c in response_cols
            ])

            ax.set_xticks(np.arange(len(selected_factors)))
            ax.set_xticklabels([
                feature_labels.get(c, c) for c in selected_factors
            ], rotation=30, ha='right', rotation_mode='anchor')

            if j != 0:
                ax.set_yticklabels([
                    easy_response_labels.get(c, c) for c in response_cols
                ])

            # ----------------------------
            # title
            # ----------------------------

            valid_n = n_mat.values[np.isfinite(n_mat.values)]
            panel_n = int(np.nanmax(valid_n)) if len(valid_n) > 0 else 0

            title = group_titles.get(
                (season, basin_type),
                f'{season} | {basin_type}'
            )

            ax.set_title(
                f'{title}  (n = {panel_n})',
                loc='left',
                fontsize=13,
                # fontweight='bold',
                pad=8
            )

            # ----------------------------
            # annotate cells
            # ----------------------------

            for r in range(rho_mat.shape[0]):
                for c in range(rho_mat.shape[1]):

                    rho = rho_mat.iloc[r, c]

                    if use_fdr:
                        sig_value = q_mat.iloc[r, c]
                    else:
                        sig_value = p_mat.iloc[r, c]

                    if np.isfinite(rho):
                        star = significance_star(sig_value)
                        text = f'{rho:.2f}{star}'

                        text_color = 'white' if abs(rho) >= 0.55 else 'black'

                        ax.text(
                            c,
                            r,
                            text,
                            ha='center',
                            va='center',
                            fontsize=10,
                            color=text_color
                        )

            # ----------------------------
            # grid lines
            # ----------------------------

            ax.set_xticks(np.arange(-0.5, len(selected_factors), 1), minor=True)
            ax.set_yticks(np.arange(-0.5, len(response_cols), 1), minor=True)
            ax.grid(which='minor', color='white', linewidth=0.8)
            ax.tick_params(which='minor', bottom=False, left=False)

            for spine in ax.spines.values():
                spine.set_linewidth(0.8)

    # ----------------------------
    # shared colorbar
    # ----------------------------

    cbar_ax = fig.add_axes([0.92, 0.22, 0.015, 0.56])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation='vertical')
    cbar.set_label('Spearman correlation coefficient')

    # ----------------------------
    # significance note
    # ----------------------------

    if use_fdr:
        note = (
            '* q < 0.05, ** q < 0.01, *** q < 0.001; '
            'q values are FDR-corrected within each panel.'
        )
    else:
        note = '* p < 0.05, ** p < 0.01, *** p < 0.001.'

    # fig.text(
    #     0.08,
    #     0.035,
    #     note,
    #     ha='left',
    #     va='center',
    #     fontsize=9
    # )

    fig.subplots_adjust(
        left=0.08,
        right=0.89,
        top=0.93,
        bottom=0.16,
        wspace=0.12,
        hspace=1.0
    )

    if savepath is not None:
        fig.savefig(savepath, dpi=600, bbox_inches='tight')
        print(f'Saved figure to: {savepath}')

    return fig, axes


fig, axes = plot_grouped_spearman_heatmap_2x2(
    corr_df=corr_df,
    panel_selected_factors=panel_selected_factors,
    response_cols=RESPONSE_COLS,
    response_labels=RESPONSE_LABELS,
    easy_response_labels=EASY_RESPONSE_LABELS,
    feature_labels=FEATURE_LABELS,
    season_order=SEASON_ORDER,
    basin_type_order=BASIN_TYPE_ORDER,
    group_titles=GROUP_TITLES,
    figsize=FIGSIZE,
    cmap=CMAP,
    vmin=VMIN,
    vmax=VMAX,
    use_fdr=USE_FDR,
    savepath=OUT_FIG
)

plt.show()





# %%
