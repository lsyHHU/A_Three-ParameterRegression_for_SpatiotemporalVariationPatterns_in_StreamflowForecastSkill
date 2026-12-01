#%%
# ============================================================
# XGBoost + out-of-fold SHAP analysis
# For runoff forecast-skill response-surface coefficients
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr

import xgboost as xgb


# ============================================================
# 0. 基本设置
# ============================================================

RANDOM_STATE = 42
N_SPLITS = 5
MAX_DISPLAY = 12

outdir = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '99_Results/81_Attribution_Analysis/'
    '81-3_Skill_Regression_Coefficient_SHAP_Analysis/'
    '81-3-14_XGBoost_SHAP_screened_features/'
)

os.makedirs(outdir, exist_ok=True)


factor_data_path = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '99_Results/81_Attribution_Analysis/'
    '81-3_Skill_Regression_Coefficient_SHAP_Analysis/'
    '81-3-11_Contribution_Factors_Collect.csv'
)

coef_data_path = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '99_Results/81_Attribution_Analysis/'
    '81-2_Skill_Regression_Against_Horizon_Accumulation/'
    '81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv'
)

# 修改为你筛选后输出的代表因子列表文件
# 支持 .txt 或 .csv
selected_feature_path = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '99_Results/81_Attribution_Analysis/'
    '81-3_Skill_Regression_Coefficient_SHAP_Analysis/'
    '81-3-12_selected_feature_list.txt'
)

target_cols = ['q_alpha', 'q_decay', 'q_aggregation']


# ============================================================
# 1. 工具函数
# ============================================================

def standardize_basin_id(x):
    return x.astype(str).str.zfill(8)


def load_selected_features(path):
    """
    Load selected feature names from txt or csv.
    """
    if path is None:
        return None

    if not os.path.exists(path):
        raise FileNotFoundError(f'Selected feature file not found: {path}')

    if path.endswith('.txt'):
        with open(path, 'r') as f:
            features = [line.strip() for line in f.readlines()]
        features = [f for f in features if f != '']
        return features

    elif path.endswith('.csv'):
        tmp = pd.read_csv(path)
        if 'feature' in tmp.columns:
            return tmp['feature'].dropna().astype(str).tolist()
        else:
            return tmp.iloc[:, 0].dropna().astype(str).tolist()

    else:
        raise ValueError('selected_feature_path should be .txt or .csv')


def infer_feature_group(feature):
    """
    Infer broad feature category for labels and group-level SHAP importance.
    """
    if feature.startswith(('prcp_', 'tmin_', 'tmax_', 'srad_')):
        return 'meteo fcst'

    # CAMELS groups inferred from common variable names.
    clim_vars = {
        'p_mean', 'pet_mean', 'p_seasonality', 'frac_snow',
        'aridity', 'high_prec_freq', 'high_prec_dur',
        'low_prec_freq', 'low_prec_dur'
    }

    geol_vars = {
        'carbonate_rocks_frac', 'geol_porostiy', 'geol_permeability'
    }

    hydro_vars = {
        'q_mean', 'runoff_ratio', 'slope_fdc', 'baseflow_index',
        'stream_elas', 'q5', 'q95', 'high_q_freq', 'high_q_dur',
        'low_q_freq', 'low_q_dur', 'zero_q_freq'
    }

    soil_vars = {
        'soil_depth_pelletier', 'soil_depth_statsgo',
        'soil_porosity', 'soil_conductivity',
        'max_water_content', 'sand_frac', 'silt_frac', 'clay_frac'
    }

    topo_vars = {
        'elev_mean', 'slope_mean', 'area_gages2'
    }

    vege_vars = {
        'frac_forest', 'lai_max', 'lai_diff', 'gvf_max', 'gvf_diff'
    }

    if feature in clim_vars:
        return 'clim'
    if feature in geol_vars:
        return 'geol'
    if feature in hydro_vars:
        return 'hydro'
    if feature in soil_vars:
        return 'soil'
    if feature in topo_vars:
        return 'topo'
    if feature in vege_vars:
        return 'vege'

    return 'CAMELS'


def pretty_feature_label(feature):
    """
    Format feature label for SHAP plots.
    """
    group = infer_feature_group(feature)

    if group == 'meteo fcst':
        return f'{feature} (meteo fcst)'
    else:
        return f'{feature} ({group})'


def get_xgb_model(random_state=42):
    """
    Conservative XGBoost setting for small-sample basin-level regression.
    """
    model = XGBRegressor(
        objective='reg:squarederror',
        booster='gbtree',

        n_estimators=500,
        learning_rate=0.03,
        max_depth=2,
        min_child_weight=3,

        subsample=0.80,
        colsample_bytree=0.80,

        reg_alpha=0.0,
        reg_lambda=2.0,

        tree_method='hist',
        eval_metric='rmse',

        random_state=random_state,
        n_jobs=8
    )

    return model


def regression_metrics(y_true, y_pred):
    """
    Calculate regression metrics.
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    try:
        pcc = pearsonr(y_true, y_pred)[0]
    except Exception:
        pcc = np.nan

    return {
        'R2': r2,
        'MAE': mae,
        'RMSE': rmse,
        'PCC': pcc
    }


# ============================================================
# 2. 读取数据
# ============================================================

factor_df = pd.read_csv(factor_data_path)
factor_df['basin_id'] = standardize_basin_id(factor_df['basin_id'])

q_coef = pd.read_csv(coef_data_path)
q_coef['basin_id'] = standardize_basin_id(q_coef['basin_id'])

q_coef = q_coef[['basin_id', 'alpha', 'DecayRate', 'AggregationEffect']]
q_coef = q_coef.rename(
    columns={
        'alpha': 'q_alpha',
        'DecayRate': 'q_decay',
        'AggregationEffect': 'q_aggregation'
    }
)

data = pd.merge(
    q_coef,
    factor_df,
    on='basin_id',
    how='inner',
    validate='one_to_one'
)

print('Merged data shape:', data.shape)
print('Number of basins:', data['basin_id'].nunique())


# ============================================================
# 3. 读取筛选后的因子
# ============================================================

selected_features = load_selected_features(selected_feature_path)

if selected_features is None:
    selected_features = [
        c for c in data.columns
        if c not in ['basin_id'] + target_cols
    ]

# 只保留真实存在于数据中的因子
missing_features = [c for c in selected_features if c not in data.columns]
if len(missing_features) > 0:
    print('Warning: these selected features are not found in data:')
    print(missing_features)

selected_features = [c for c in selected_features if c in data.columns]

print('Number of selected features:', len(selected_features))
print(selected_features)

# 转为数值型
for c in selected_features + target_cols:
    data[c] = pd.to_numeric(data[c], errors='coerce')

# 删除目标变量缺失的流域
data = data.dropna(subset=target_cols).copy()

# 删除全部缺失或常数 predictor
valid_features = []
for c in selected_features:
    if data[c].notna().sum() == 0:
        continue
    if data[c].nunique(dropna=True) <= 1:
        continue
    valid_features.append(c)

selected_features = valid_features

print('Number of valid selected features:', len(selected_features))


# ============================================================
# 4. 自定义 SHAP summary dot plot
# ============================================================

def plot_custom_shap_summary(
    ax,
    shap_values,
    X,
    feature_names,
    max_display=12,
    cmap='coolwarm',
    point_size=16,
    alpha=0.70,
    random_state=42
):
    """
    Custom SHAP summary dot plot.
    This avoids version-dependent behavior of shap.summary_plot axes handling.
    """
    rng = np.random.default_rng(random_state)

    shap_values = np.asarray(shap_values)
    mean_abs = np.nanmean(np.abs(shap_values), axis=0)

    top_idx = np.argsort(mean_abs)[::-1][:max_display]
    top_idx = top_idx[::-1]  # plot from bottom to top

    ytick_labels = []
    scatter_for_cbar = None

    for rank, j in enumerate(top_idx):
        sv = shap_values[:, j]
        fv = X.iloc[:, j].values.astype(float)

        # Normalize feature value to 0-1 for color only
        if np.all(np.isnan(fv)):
            fv_norm = np.full_like(fv, 0.5, dtype=float)
        else:
            lo = np.nanpercentile(fv, 5)
            hi = np.nanpercentile(fv, 95)
            if np.isclose(hi, lo):
                fv_norm = np.full_like(fv, 0.5, dtype=float)
            else:
                fv_norm = (fv - lo) / (hi - lo)
                fv_norm = np.clip(fv_norm, 0, 1)
                fv_norm = np.where(np.isnan(fv_norm), 0.5, fv_norm)

        y = np.full_like(sv, rank, dtype=float)
        y = y + rng.normal(0, 0.08, size=len(y))

        sc = ax.scatter(
            sv,
            y,
            c=fv_norm,
            cmap=cmap,
            vmin=0,
            vmax=1,
            s=point_size,
            alpha=alpha,
            edgecolors='none'
        )

        scatter_for_cbar = sc
        ytick_labels.append(feature_names[j])

    ax.axvline(0, color='0.3', lw=1.0, ls='--')
    ax.set_yticks(np.arange(len(top_idx)))
    ax.set_yticklabels(ytick_labels, fontsize=9)
    ax.set_xlabel('SHAP value', fontsize=11)
    ax.tick_params(axis='x', labelsize=9)
    ax.grid(axis='x', color='0.85', lw=0.6)
    ax.set_axisbelow(True)

    return scatter_for_cbar, top_idx


def plot_shap_importance_bar(
    ax,
    importance_df,
    max_display=12
):
    """
    Plot mean absolute SHAP importance.
    """
    sub = importance_df.head(max_display).iloc[::-1].copy()

    ax.barh(
        y=np.arange(len(sub)),
        width=sub['mean_abs_shap'].values
    )

    ax.set_yticks(np.arange(len(sub)))
    ax.set_yticklabels(sub['feature_label'].values, fontsize=9)
    ax.set_xlabel('mean |SHAP|', fontsize=11)
    ax.tick_params(axis='x', labelsize=9)
    ax.grid(axis='x', color='0.85', lw=0.6)
    ax.set_axisbelow(True)


def plot_pred_obs(ax, y_true, y_pred, target_name, metrics):
    """
    Predicted vs observed scatter plot.
    """
    ax.scatter(
        y_true,
        y_pred,
        s=28,
        alpha=0.75,
        edgecolors='none'
    )

    min_v = np.nanmin([np.nanmin(y_true), np.nanmin(y_pred)])
    max_v = np.nanmax([np.nanmax(y_true), np.nanmax(y_pred)])
    pad = 0.05 * (max_v - min_v)

    ax.plot(
        [min_v - pad, max_v + pad],
        [min_v - pad, max_v + pad],
        color='0.3',
        lw=1.0,
        ls='--'
    )

    ax.set_xlim(min_v - pad, max_v + pad)
    ax.set_ylim(min_v - pad, max_v + pad)

    ax.set_xlabel(f'Observed {target_name}', fontsize=11)
    ax.set_ylabel(f'Predicted {target_name}', fontsize=11)

    text = (
        f"R$^2$ = {metrics['R2']:.3f}\n"
        f"MAE = {metrics['MAE']:.3f}\n"
        f"RMSE = {metrics['RMSE']:.3f}"
    )

    ax.text(
        0.05, 0.95, text,
        transform=ax.transAxes,
        ha='left',
        va='top',
        fontsize=10,
        bbox=dict(facecolor='white', edgecolor='0.7', alpha=0.85)
    )

    ax.grid(color='0.85', lw=0.6)
    ax.set_axisbelow(True)


# ============================================================
# 5. 单个目标变量的 XGBoost + OOF SHAP
# ============================================================

def run_xgb_shap_for_target(
    data,
    target_col,
    feature_cols,
    outdir,
    n_splits=5,
    random_state=42,
    max_display=12
):
    print('\n' + '=' * 70)
    print(f'Running XGBoost + SHAP for target: {target_col}')
    print('=' * 70)

    # 只删除 y 缺失的样本
    sub = data[['basin_id', target_col] + feature_cols].dropna(subset=[target_col]).copy()

    X = sub[feature_cols].copy()
    y = sub[target_col].copy()
    basin_ids = sub['basin_id'].copy()

    feature_labels = [pretty_feature_label(f) for f in feature_cols]

    n_samples = len(sub)
    n_features = len(feature_cols)

    print(f'n_samples = {n_samples}')
    print(f'n_features = {n_features}')

    kf = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    oof_pred = np.full(n_samples, np.nan)
    oof_shap = np.full((n_samples, n_features), np.nan)

    fold_metrics_records = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(X), start=1):
        print(f'  Fold {fold}/{n_splits}')

        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()

        y_train = y.iloc[train_idx].copy()
        y_test = y.iloc[test_idx].copy()

        model = get_xgb_model(random_state=random_state + fold)
        model.fit(X_train, y_train)

        pred = model.predict(X_test)
        oof_pred[test_idx] = pred

        metrics = regression_metrics(y_test.values, pred)
        metrics['fold'] = fold
        metrics['n_train'] = len(train_idx)
        metrics['n_test'] = len(test_idx)
        fold_metrics_records.append(metrics)

        # SHAP on test fold only: out-of-fold SHAP
        # Use XGBoost native SHAP contributions to avoid SHAP-XGBoost version incompatibility.
        dtest = xgb.DMatrix(
            X_test,
            feature_names=feature_cols
        )

        contribs = model.get_booster().predict(
            dtest,
            pred_contribs=True
        )

        # For regression, contribs has shape:
        # (n_samples, n_features + 1)
        # The last column is the bias/base value.
        shap_values_test = contribs[:, :-1]
        bias_test = contribs[:, -1]

        oof_shap[test_idx, :] = shap_values_test

        # Optional diagnostic:
        # For reg:squarederror, sum(SHAP values + bias) should equal prediction.
        pred_from_contribs = contribs.sum(axis=1)
        max_diff = np.max(np.abs(pred_from_contribs - pred))

        if max_diff > 1e-5:
            print(
                f'Warning: fold {fold}, max difference between '
                f'prediction and SHAP reconstruction = {max_diff:.3e}'
            )

    # --------------------------------------------------------
    # Overall OOF metrics
    # --------------------------------------------------------
    overall_metrics = regression_metrics(y.values, oof_pred)
    overall_metrics['target'] = target_col
    overall_metrics['n_samples'] = n_samples
    overall_metrics['n_features'] = n_features

    print('OOF metrics:')
    for k, v in overall_metrics.items():
        if isinstance(v, float):
            print(f'  {k}: {v:.4f}')
        else:
            print(f'  {k}: {v}')

    # --------------------------------------------------------
    # Save metrics and predictions
    # --------------------------------------------------------
    fold_metrics_df = pd.DataFrame(fold_metrics_records)
    fold_metrics_df.to_csv(
        os.path.join(outdir, f'{target_col}_fold_metrics.csv'),
        index=False
    )

    overall_metrics_df = pd.DataFrame([overall_metrics])
    overall_metrics_df.to_csv(
        os.path.join(outdir, f'{target_col}_overall_oof_metrics.csv'),
        index=False
    )

    pred_df = pd.DataFrame({
        'basin_id': basin_ids.values,
        'y_true': y.values,
        'y_pred_oof': oof_pred,
        'residual': y.values - oof_pred
    })

    pred_df.to_csv(
        os.path.join(outdir, f'{target_col}_oof_predictions.csv'),
        index=False
    )

    shap_df = pd.DataFrame(
        oof_shap,
        columns=feature_cols
    )
    shap_df.insert(0, 'basin_id', basin_ids.values)

    shap_df.to_csv(
        os.path.join(outdir, f'{target_col}_oof_shap_values.csv'),
        index=False
    )

    # --------------------------------------------------------
    # SHAP importance
    # --------------------------------------------------------
    mean_abs_shap = np.nanmean(np.abs(oof_shap), axis=0)

    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'feature_label': feature_labels,
        'group': [infer_feature_group(f) for f in feature_cols],
        'mean_abs_shap': mean_abs_shap
    })

    importance_df = importance_df.sort_values(
        by='mean_abs_shap',
        ascending=False
    ).reset_index(drop=True)

    importance_df['relative_importance'] = (
        importance_df['mean_abs_shap'] /
        importance_df['mean_abs_shap'].sum()
    )

    importance_df.to_csv(
        os.path.join(outdir, f'{target_col}_shap_importance.csv'),
        index=False
    )

    group_importance = (
        importance_df
        .groupby('group', as_index=False)['mean_abs_shap']
        .sum()
        .sort_values('mean_abs_shap', ascending=False)
        .reset_index(drop=True)
    )

    group_importance['relative_importance'] = (
        group_importance['mean_abs_shap'] /
        group_importance['mean_abs_shap'].sum()
    )

    group_importance.to_csv(
        os.path.join(outdir, f'{target_col}_shap_group_importance.csv'),
        index=False
    )

    # --------------------------------------------------------
    # Figure 1: prediction performance
    # --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.2, 4.8))

    plot_pred_obs(
        ax=ax,
        y_true=y.values,
        y_pred=oof_pred,
        target_name=target_col,
        metrics=overall_metrics
    )

    fig.tight_layout()
    fig.savefig(
        os.path.join(outdir, f'{target_col}_oof_prediction_scatter.jpg'),
        dpi=400,
        bbox_inches='tight'
    )
    plt.close(fig)

    # --------------------------------------------------------
    # Figure 2: SHAP summary + importance
    # --------------------------------------------------------
    X_plot = X.copy()
    X_plot.columns = feature_labels

    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(12.5, 5.8),
        gridspec_kw={'width_ratios': [1.35, 1.0]}
    )

    sc, top_idx = plot_custom_shap_summary(
        ax=axes[0],
        shap_values=oof_shap,
        X=X,
        feature_names=feature_labels,
        max_display=max_display,
        random_state=random_state
    )

    axes[0].set_title(f'({target_col}) SHAP summary', fontsize=12)

    cbar = fig.colorbar(
        sc,
        ax=axes[0],
        fraction=0.046,
        pad=0.03
    )
    cbar.set_label('Standardized feature value', fontsize=10)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(['Low', 'High'])

    plot_shap_importance_bar(
        ax=axes[1],
        importance_df=importance_df,
        max_display=max_display
    )

    axes[1].set_title(f'({target_col}) Feature importance', fontsize=12)

    fig.tight_layout()
    fig.savefig(
        os.path.join(outdir, f'{target_col}_shap_summary_importance.jpg'),
        dpi=400,
        bbox_inches='tight'
    )
    plt.close(fig)

    # --------------------------------------------------------
    # Figure 3: group-level importance
    # --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.8, 4.2))

    gdf = group_importance.iloc[::-1].copy()

    ax.barh(
        np.arange(len(gdf)),
        gdf['relative_importance'].values
    )

    ax.set_yticks(np.arange(len(gdf)))
    ax.set_yticklabels(gdf['group'].values, fontsize=10)
    ax.set_xlabel('Relative SHAP importance', fontsize=11)
    ax.set_title(f'{target_col}: group-level importance', fontsize=12)
    ax.grid(axis='x', color='0.85', lw=0.6)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(
        os.path.join(outdir, f'{target_col}_shap_group_importance.jpg'),
        dpi=400,
        bbox_inches='tight'
    )
    plt.close(fig)

    return {
        'target': target_col,
        'overall_metrics': overall_metrics_df,
        'fold_metrics': fold_metrics_df,
        'predictions': pred_df,
        'shap_values': shap_df,
        'importance': importance_df,
        'group_importance': group_importance
    }


# ============================================================
# 6. 循环运行三个目标变量
# ============================================================

all_results = {}

for target_col in target_cols:
    res = run_xgb_shap_for_target(
        data=data,
        target_col=target_col,
        feature_cols=selected_features,
        outdir=outdir,
        n_splits=N_SPLITS,
        random_state=RANDOM_STATE,
        max_display=MAX_DISPLAY
    )

    all_results[target_col] = res


# ============================================================
# 7. 汇总三个目标变量的模型性能
# ============================================================

summary_metrics = []

for target_col, res in all_results.items():
    tmp = res['overall_metrics'].copy()
    summary_metrics.append(tmp)

summary_metrics = pd.concat(summary_metrics, axis=0, ignore_index=True)

summary_metrics.to_csv(
    os.path.join(outdir, 'all_targets_oof_metrics_summary.csv'),
    index=False
)

print('\nOverall OOF metrics summary:')
print(summary_metrics)

print('\nAll XGBoost + SHAP analysis finished.')
print('Output directory:')
print(outdir)








# %%
