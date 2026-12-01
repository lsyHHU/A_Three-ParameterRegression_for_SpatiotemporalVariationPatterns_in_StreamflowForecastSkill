#%%
import os
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import RepeatedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import shap


# ============================================================
# 1. 路径设置
# ============================================================

# 径流预报NSE二维响应曲面系数
streamflow_coef_file = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/'
    '81-2_Skill_Regression_Against_Horizon_Accumulation/'
    '81-2-01_NSE_response_surface_coefficients(no_Interaction)_AllYears.csv'
)

# 四个气象强迫变量CRPSS二维响应曲面系数
forcing_coef_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-3_Skill_Regression_Coefficient_SHAP_Analysis/'
forcing_coef_files = {
    "prcp": forcing_coef_dir + "81-3-01_EMOSforcing_Prcp_CRPSS_response_surface_coefficients.csv",
    "tmin": forcing_coef_dir + "81-3-02_EMOSforcing_Tmin_CRPSS_response_surface_coefficients.csv",
    "tmax": forcing_coef_dir + "81-3-03_EMOSforcing_Tmax_CRPSS_response_surface_coefficients.csv",
    "srad": forcing_coef_dir + "81-3-04_EMOSforcing_Srad_CRPSS_response_surface_coefficients.csv",
}

# CAMELS attributes 文件夹
camels_attr_dir = (
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/camels_attributes_v2.0/"
)

# 结果输出路径
outdir = (
    "/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/81_Attribution_Analysis/81-3_Skill_Regression_Coefficient_SHAP_Analysis/81-3-11_SHAP_Analysis_Resulst_new/"
)
os.makedirs(outdir, exist_ok=True)


# ============================================================
# 1.5 指定每个 CAMELS attribute 文件中参与SHAP的属性
# ============================================================
# key 对应 camels_*.txt 中 * 的部分
# 例如 camels_clim.txt -> "clim"
#      camels_hydro.txt -> "hydro"
#
# value 为希望保留的属性列名。
# 如果某一类设置为 None，则保留该txt文件中的所有属性。
# 如果某一类不写入字典，则默认不读取该类属性。

camels_attr_selected = {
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


# ============================================================
# 2. 一些辅助函数
# ============================================================

def normalize_colname(x):
    """用于模糊匹配列名。"""
    return (
        str(x)
        .lower()
        .replace(" ", "")
        .replace("_", "")
        .replace("-", "")
        .replace(".", "")
        .replace("(", "")
        .replace(")", "")
    )


def find_col(df, candidates, required=True):
    """
    在df中根据候选名称自动寻找列名。
    candidates可以写多个可能的列名。
    """
    norm_map = {normalize_colname(c): c for c in df.columns}

    for cand in candidates:
        key = normalize_colname(cand)
        if key in norm_map:
            return norm_map[key]

    if required:
        raise ValueError(
            f"Cannot find column from candidates {candidates}. "
            f"Available columns are: {list(df.columns)}"
        )
    else:
        return None


def standardize_basin_id(s):
    """统一流域ID格式。"""
    return s.astype(str).str.extract(r"(\d+)")[0].str.zfill(8)


def read_response_surface_coef(
    filename,
    prefix=None,
    keep_flag0=True,
):
    """
    读取二维响应曲面系数文件。

    期望至少包含：
        basin_id / gauge_id
        alpha
        decay_rate
        aggregation_effect

    如果prefix不为None，则输出列名变成：
        {prefix}_alpha
        {prefix}_decay
        {prefix}_aggregation
    """
    df = pd.read_csv(filename)

    basin_col = find_col(df, ["basin_id", "gauge_id", "gaugeid", "basin"])
    alpha_col = find_col(df, ["alpha", "Alpha"])
    decay_col = find_col(df, ["decay_rate", "DecayRate", "decay", "Decay Rate"])
    aggr_col = find_col(
        df,
        [
            "aggregation_effect",
            "AggregationEffect",
            "aggregation",
            "Aggregation Effect",
        ],
    )
    flag_col = find_col(df, ["flag"], required=False)

    df["basin_id"] = standardize_basin_id(df[basin_col])

    if keep_flag0 and flag_col is not None:
        df = df[df[flag_col] == 0].copy()

    if prefix is None:
        out = df[["basin_id", alpha_col, decay_col, aggr_col]].copy()
        out = out.rename(
            columns={
                alpha_col: "q_alpha",
                decay_col: "q_decay",
                aggr_col: "q_aggregation",
            }
        )
    else:
        out = df[["basin_id", alpha_col, decay_col, aggr_col]].copy()
        out = out.rename(
            columns={
                alpha_col: f"{prefix}_alpha",
                decay_col: f"{prefix}_decay",
                aggr_col: f"{prefix}_aggregation",
            }
        )

    return out


def read_all_camels_attributes(
    camels_attr_dir,
    attr_selected=None,
    keep_unlisted_files=False,
):
    """
    读取CAMELS attributes文件夹中的camels_*.txt文件，并允许指定每个txt中保留的属性。

    Parameters
    ----------
    camels_attr_dir : str
        CAMELS attributes 文件夹。

    attr_selected : dict or None
        指定每个属性文件中保留的属性。

        例如：
        {
            "clim": ["p_mean", "pet_mean", "aridity"],
            "hydro": ["q_mean", "runoff_ratio", "baseflow_index"],
            "topo": ["elev_mean", "slope_mean"],
        }

        其中 key 对应 camels_*.txt 中 * 的部分：
            camels_clim.txt  -> "clim"
            camels_hydro.txt -> "hydro"

        如果某个 key 的 value 为 None，则保留该文件中的所有属性。

    keep_unlisted_files : bool
        如果 False，则只读取 attr_selected 中列出的属性文件。
        如果 True，则 attr_selected 中未列出的属性文件会默认全部读取。

    Returns
    -------
    attr_all : pandas.DataFrame
        包含 basin_id 和筛选后的 CAMELS 属性。
    """

    files = sorted(glob.glob(os.path.join(camels_attr_dir, "camels_*.txt")))

    if len(files) == 0:
        raise FileNotFoundError(f"No camels_*.txt files found in {camels_attr_dir}")

    attr_all = None

    for f in files:
        group_name = Path(f).stem.replace("camels_", "")

        # 如果指定了 attr_selected，且当前属性组不在字典中，则可以选择跳过
        if attr_selected is not None:
            if group_name not in attr_selected and not keep_unlisted_files:
                print(f"Skip camels_{group_name}.txt because it is not listed in attr_selected.")
                continue

        # CAMELS-US attributes 一般是分号分隔
        df = pd.read_csv(f, sep=";", dtype=str)

        # 如果没有正确读入，则尝试空白分隔
        if len(df.columns) == 1:
            df = pd.read_csv(f, sep=r"\s+", dtype=str)

        basin_col = find_col(df, ["gauge_id", "gaugeid", "basin_id", "basin"])
        df["basin_id"] = standardize_basin_id(df[basin_col])

        # 当前文件中除 basin_id / gauge_id 外的原始属性列
        raw_attr_cols = [
            c for c in df.columns
            if c not in [basin_col, "basin_id"]
        ]

        # ----------------------------------------------------
        # 根据 attr_selected 筛选当前txt文件中的属性
        # ----------------------------------------------------
        if attr_selected is None:
            selected_cols = raw_attr_cols

        elif group_name in attr_selected:
            selected_for_group = attr_selected[group_name]

            # 如果该组设置为 None，则保留全部属性
            if selected_for_group is None:
                selected_cols = raw_attr_cols
            else:
                # 只保留确实存在于该txt文件中的属性
                selected_cols = [
                    c for c in selected_for_group
                    if c in raw_attr_cols
                ]

                # 检查用户指定但文件中不存在的属性
                missing_cols = [
                    c for c in selected_for_group
                    if c not in raw_attr_cols
                ]

                if len(missing_cols) > 0:
                    print(
                        f"Warning: These columns are not found in camels_{group_name}.txt "
                        f"and will be ignored: {missing_cols}"
                    )

        else:
            # group_name 不在 attr_selected 中，但 keep_unlisted_files=True
            selected_cols = raw_attr_cols

        if len(selected_cols) == 0:
            print(f"Skip camels_{group_name}.txt because no selected columns are available.")
            continue

        # 只保留 basin_id 和筛选后的属性
        df = df[["basin_id"] + selected_cols].copy()

        # 给不同属性组加前缀，方便后续分组统计SHAP
        rename_dict = {
            c: f"{group_name}__{c}"
            for c in selected_cols
        }

        df = df.rename(columns=rename_dict)

        print(
            f"Read camels_{group_name}.txt: "
            f"{len(selected_cols)} selected attributes."
        )

        if attr_all is None:
            attr_all = df
        else:
            attr_all = attr_all.merge(df, on="basin_id", how="outer")

    if attr_all is None:
        raise ValueError(
            "No CAMELS attributes were read. "
            "Please check attr_selected or set keep_unlisted_files=True."
        )

    return attr_all


def infer_feature_types(df, feature_cols):
    """
    自动区分数值变量和类别变量。
    对于能够较好转换成数值的列，作为数值变量；
    否则作为类别变量。
    """
    numeric_cols = []
    categorical_cols = []

    df2 = df.copy()

    for c in feature_cols:
        s_num = pd.to_numeric(df2[c], errors="coerce")
        valid_ratio = s_num.notna().mean()

        if valid_ratio >= 0.80:
            df2[c] = s_num
            numeric_cols.append(c)
        else:
            df2[c] = df2[c].astype("object")
            categorical_cols.append(c)

    return df2, numeric_cols, categorical_cols


def make_onehot_encoder():
    """
    兼容不同版本sklearn。
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def rmse_scorer(estimator, X, y):
    pred = estimator.predict(X)
    return -np.sqrt(mean_squared_error(y, pred))


def get_transformed_feature_names(preprocessor, numeric_cols, categorical_cols):
    """
    获取ColumnTransformer之后的特征名。
    """
    feature_names = []

    if len(numeric_cols) > 0:
        feature_names.extend([f"num__{c}" for c in numeric_cols])

    if len(categorical_cols) > 0:
        ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        cat_names = ohe.get_feature_names_out(categorical_cols)
        feature_names.extend([f"cat__{c}" for c in cat_names])

    return np.array(feature_names)


def transformed_to_raw_feature(transformed_name, raw_numeric_cols, raw_categorical_cols):
    """
    将one-hot之后的特征名映射回原始变量名。
    """
    name = transformed_name.replace("num__", "").replace("cat__", "")

    if name in raw_numeric_cols:
        return name

    for c in raw_categorical_cols:
        if name == c or name.startswith(c + "_"):
            return c

    return name


def raw_feature_to_group(raw_feature):
    """
    将原始变量名映射到特征组。
    """
    forcing_vars = ["prcp", "tmin", "tmax", "srad"]

    for v in forcing_vars:
        if raw_feature.startswith(f"{v}_"):
            return f"forcing_{v}"

    if "__" in raw_feature:
        return "CAMELS_" + raw_feature.split("__")[0]

    return "other"


def format_feature_display_name(name):
    """
    将特征名改成更适合展示的格式。

    示例：
    num__clim__frac_snow      -> frac_snow (clim)
    num__prcp_aggregation    -> prcp_aggregation (meteo fcst)
    clim__frac_snow          -> frac_snow (clim)
    prcp_aggregation         -> prcp_aggregation (meteo fcst)
    """
    # 去掉预处理阶段自动加的前缀
    name = str(name).replace("num__", "").replace("cat__", "")

    # 气象强迫预报特征
    if name.startswith(("prcp_", "tmin_", "tmax_", "srad_")):
        return f"{name} (meteo fcst)"

    # CAMELS attributes
    if "__" in name:
        group, var = name.split("__", 1)
        return f"{var} ({group})"

    return name


# ============================================================
# 3. 构建总特征表
# ============================================================

# 3.1 读取径流响应曲面系数
streamflow_coef = read_response_surface_coef(
    streamflow_coef_file,
    prefix=None,
    keep_flag0=True,
)

# 3.2 读取四个气象强迫变量CRPSS响应曲面系数
forcing_all = None

for varname, f in forcing_coef_files.items():
    tmp = read_response_surface_coef(
        f,
        prefix=varname,
        keep_flag0=True,
    )

    if forcing_all is None:
        forcing_all = tmp
    else:
        forcing_all = forcing_all.merge(tmp, on="basin_id", how="inner")

# 3.3 读取CAMELS attributes
camels_attr = read_all_camels_attributes(
    camels_attr_dir=camels_attr_dir,
    attr_selected=camels_attr_selected,
    keep_unlisted_files=False,
)

# 3.4 合并所有数据
data = streamflow_coef.merge(forcing_all, on="basin_id", how="inner")
data = data.merge(camels_attr, on="basin_id", how="inner")

print("Merged data shape:", data.shape)
print("Number of basins:", data["basin_id"].nunique())

# 保存合并后的表格，方便检查
data.to_csv(os.path.join(outdir, "81-3-11_merged_SHAP_input_table.csv"), index=False)


#%%
# ============================================================
# 4. 定义SHAP训练与解释函数/绘图函数
# ============================================================
def plot_combined_shap_figure(
    shap_values,
    X_trans_df,
    raw_importance,
    numeric_cols,
    categorical_cols,
    outpath,
    max_display=10,
    target_col=None,
):
    """
    画 1行2列 的组合图：
    左侧：SHAP summary plot
    右侧：SHAP importance raw feature bar plot
    """

    # --------------------------------------------------
    # 1. 构建 summary plot 使用的显示名称
    # --------------------------------------------------
    transformed_display_names = [
        format_feature_display_name(c) for c in X_trans_df.columns
    ]

    X_plot = X_trans_df.copy()
    X_plot.columns = transformed_display_names

    # --------------------------------------------------
    # 2. 构建 raw importance plot 使用的显示名称
    # --------------------------------------------------
    raw_imp_plot = raw_importance.copy()
    raw_imp_plot["display_name"] = raw_imp_plot["raw_feature"].apply(format_feature_display_name)

    # 只保留前 max_display 个
    raw_imp_plot = raw_imp_plot.head(max_display).copy()

    # 为了 barh 从上到下显示“最重要到较不重要”，绘图时倒序
    raw_imp_plot_rev = raw_imp_plot.iloc[::-1].copy()

    # --------------------------------------------------
    # 3. 创建组合图
    # --------------------------------------------------
    fig = plt.figure(figsize=(16, 7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1.2], wspace=0.05)

    # -------- 左图：SHAP summary plot --------
    ax1 = fig.add_subplot(gs[0, 0])
    plt.sca(ax1)

    shap.summary_plot(
        shap_values,
        X_plot,
        max_display=max_display,
        show=False,
        plot_size=None,   # 很重要，避免shap自己重新控制画布大小
    )

    ax1.set_title(f"SHAP summary plot (Target: {target_col})", 
                    fontsize=13, fontweight='bold')

    # -------- 右图：SHAP raw importance --------
    ax2 = fig.add_subplot(gs[0, 1])

    ax2.barh(
        raw_imp_plot_rev["display_name"],
        raw_imp_plot_rev["mean_abs_SHAP"],
    )

    ax2.set_title("SHAP importance (raw features)", fontsize=13, fontweight='bold')
    ax2.set_xlabel("Mean absolute SHAP value", fontsize=13)

    # 去掉右图 y 轴标签和 tick labels
    ax2.set_ylabel("")
    ax2.set_yticklabels([])

    # 右图保留刻度线但不显示文字
    ax2.tick_params(axis="y", length=0)

    # 可选：让x轴从0开始更整洁
    ax2.set_xlim(left=0)

    # if target_col is not None:
    #     fig.suptitle(f"Target: {target_col}", fontsize=14, y=0.98)

    plt.tight_layout()
    plt.savefig(outpath, dpi=600, bbox_inches="tight")
    plt.close()


def fit_shap_model(
    data,
    target_col,
    outdir,
    random_state=42,
    n_splits=5,
    n_repeats=20,
    max_display=30,
):
    """
    对某一个目标变量训练SHAP模型。

    target_col:
        "q_alpha" or
        "q_decay"  or
        "q_aggregation"
    """
    print("\n" + "=" * 80)
    print(f"Target: {target_col}")
    print("=" * 80)

    # ------------------------------
    # 4.1 准备X和y
    # ------------------------------
    exclude_cols = [
        "basin_id",
        "q_alpha",
        "q_decay",
        "q_aggregation",
    ]

    feature_cols = [c for c in data.columns if c not in exclude_cols]

    df_model = data[["basin_id", target_col] + feature_cols].copy()
    df_model = df_model.dropna(subset=[target_col]).copy()

    # 自动识别数值/类别变量
    df_model, numeric_cols, categorical_cols = infer_feature_types(
        df_model,
        feature_cols,
    )

    X = df_model[feature_cols]
    y = df_model[target_col].astype(float).values

    print("Number of samples:", len(df_model))
    print("Number of raw features:", len(feature_cols))
    print("Number of numeric features:", len(numeric_cols))
    print("Number of categorical features:", len(categorical_cols))

    # ------------------------------
    # 4.2 预处理和模型
    # ------------------------------
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_onehot_encoder()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    model = ExtraTreesRegressor(
        n_estimators=800,
        max_features=0.60,
        min_samples_leaf=5,
        random_state=random_state,
        n_jobs=-1,
    )

    pipe = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )

    # ------------------------------
    # 4.3 交叉验证，先检查可解释性是否可信
    # ------------------------------
    cv = RepeatedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )

    scoring = {
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
        "rmse": rmse_scorer,
    }

    cv_result = cross_validate(
        pipe,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False,
    )

    perf = pd.DataFrame(
        {
            "metric": ["R2", "MAE", "RMSE"],
            "mean": [
                np.nanmean(cv_result["test_r2"]),
                -np.nanmean(cv_result["test_mae"]),
                -np.nanmean(cv_result["test_rmse"]),
            ],
            "std": [
                np.nanstd(cv_result["test_r2"]),
                np.nanstd(-cv_result["test_mae"]),
                np.nanstd(-cv_result["test_rmse"]),
            ],
        }
    )

    print(perf)

    perf.to_csv(
        os.path.join(outdir, f"{target_col}_cross_validation_performance.csv"),
        index=False,
    )

    # ------------------------------
    # 4.4 在全部样本上重新训练最终模型
    # ------------------------------
    pipe.fit(X, y)

    y_pred = pipe.predict(X)

    train_perf = {
        "target": target_col,
        "R2_all": r2_score(y, y_pred),
        "MAE_all": mean_absolute_error(y, y_pred),
        "RMSE_all": np.sqrt(mean_squared_error(y, y_pred)),
    }

    pd.DataFrame([train_perf]).to_csv(
        os.path.join(outdir, f"{target_col}_final_model_fit_on_all_samples.csv"),
        index=False,
    )

    print("Final model fitted on all samples:")
    print(train_perf)

    # ------------------------------
    # 4.5 计算SHAP
    # ------------------------------
    fitted_preprocessor = pipe.named_steps["preprocess"]
    fitted_model = pipe.named_steps["model"]

    X_trans = fitted_preprocessor.transform(X)

    transformed_feature_names = get_transformed_feature_names(
        fitted_preprocessor,
        numeric_cols,
        categorical_cols,
    )

    X_trans_df = pd.DataFrame(
        X_trans,
        columns=transformed_feature_names,
        index=df_model["basin_id"].values,
    )

    explainer = shap.TreeExplainer(fitted_model)
    shap_values = explainer.shap_values(X_trans_df)

    shap_df = pd.DataFrame(
        shap_values,
        columns=transformed_feature_names,
        index=df_model["basin_id"].values,
    )

    shap_df.index.name = "basin_id"

    shap_df.to_csv(
        os.path.join(outdir, f"{target_col}_SHAP_values_transformed_features.csv")
    )

    X_trans_df.to_csv(
        os.path.join(outdir, f"{target_col}_transformed_X_for_SHAP.csv")
    )

    # ------------------------------
    # 4.6 one-hot之后的特征重要性
    # ------------------------------
    transformed_importance = (
        shap_df.abs()
        .mean(axis=0)
        .sort_values(ascending=False)
        .reset_index()
    )
    transformed_importance.columns = ["transformed_feature", "mean_abs_SHAP"]

    transformed_importance.to_csv(
        os.path.join(outdir, f"{target_col}_SHAP_importance_transformed_features.csv"),
        index=False,
    )

    # ------------------------------
    # 4.7 映射回原始变量后的重要性
    # ------------------------------
    raw_features = [
        transformed_to_raw_feature(
            name,
            raw_numeric_cols=numeric_cols,
            raw_categorical_cols=categorical_cols,
        )
        for name in transformed_feature_names
    ]

    raw_groups = [raw_feature_to_group(f) for f in raw_features]

    map_df = pd.DataFrame(
        {
            "transformed_feature": transformed_feature_names,
            "raw_feature": raw_features,
            "feature_group": raw_groups,
        }
    )

    map_df.to_csv(
        os.path.join(outdir, f"{target_col}_transformed_to_raw_feature_map.csv"),
        index=False,
    )

    shap_abs = shap_df.abs().copy()
    shap_abs.columns = pd.MultiIndex.from_arrays(
        [raw_features, raw_groups],
        names=["raw_feature", "feature_group"],
    )

    raw_importance = (
        shap_abs.groupby(level="raw_feature", axis=1)
        .sum()
        .mean(axis=0)
        .sort_values(ascending=False)
        .reset_index()
    )
    raw_importance.columns = ["raw_feature", "mean_abs_SHAP"]

    raw_importance["feature_group"] = raw_importance["raw_feature"].apply(
        raw_feature_to_group
    )

    raw_importance.to_csv(
        os.path.join(outdir, f"{target_col}_SHAP_importance_raw_features.csv"),
        index=False,
    )

    # ------------------------------
    # 4.8 按大类统计重要性
    # ------------------------------
    group_importance = (
        shap_abs.groupby(level="feature_group", axis=1)
        .sum()
        .mean(axis=0)
        .sort_values(ascending=False)
        .reset_index()
    )
    group_importance.columns = ["feature_group", "mean_abs_SHAP"]

    group_importance.to_csv(
        os.path.join(outdir, f"{target_col}_SHAP_importance_feature_groups.csv"),
        index=False,
    )

    print("\nTop 20 raw features:")
    print(raw_importance.head(20))

    print("\nFeature group importance:")
    print(group_importance)

    # # ------------------------------
    # # 4.9 SHAP summary plot
    # # ------------------------------
    # plt.figure(figsize=(10, 8))
    # shap.summary_plot(
    #     shap_values,
    #     X_trans_df,
    #     max_display=max_display,
    #     show=False,
    # )
    # plt.tight_layout()
    # plt.savefig(
    #     os.path.join(outdir, f"{target_col}_SHAP_summary_plot.jpg"),
    #     dpi=600,
    #     bbox_inches="tight",
    # )
    # plt.close()

    # # ------------------------------
    # # 4.10 SHAP bar plot: transformed features
    # # ------------------------------
    # plt.figure(figsize=(8, 10))
    # shap.summary_plot(
    #     shap_values,
    #     X_trans_df,
    #     plot_type="bar",
    #     max_display=max_display,
    #     show=False,
    # )
    # plt.tight_layout()
    # plt.savefig(
    #     os.path.join(outdir, f"{target_col}_SHAP_bar_plot_transformed_features.jpg"),
    #     dpi=600,
    #     bbox_inches="tight",
    # )
    # plt.close()

    # # ------------------------------
    # # 4.11 原始变量重要性柱状图
    # # ------------------------------
    # top_raw = raw_importance.head(max_display).iloc[::-1]

    # plt.figure(figsize=(8, 10))
    # plt.barh(top_raw["raw_feature"], top_raw["mean_abs_SHAP"])
    # plt.xlabel("Mean absolute SHAP value")
    # plt.ylabel("Raw feature")
    # plt.title(f"SHAP importance for {target_col}")
    # plt.tight_layout()
    # plt.savefig(
    #     os.path.join(outdir, f"{target_col}_SHAP_bar_plot_raw_features.jpg"),
    #     dpi=600,
    #     bbox_inches="tight",
    # )
    # plt.close()

    # # ------------------------------
    # # 4.12 特征组重要性柱状图
    # # ------------------------------
    # group_plot = group_importance.iloc[::-1]

    # plt.figure(figsize=(7, 5))
    # plt.barh(group_plot["feature_group"], group_plot["mean_abs_SHAP"])
    # plt.xlabel("Mean absolute SHAP value")
    # plt.ylabel("Feature group")
    # plt.title(f"Grouped SHAP importance for {target_col}")
    # plt.tight_layout()
    # plt.savefig(
    #     os.path.join(outdir, f"{target_col}_SHAP_bar_plot_feature_groups.jpg"),
    #     dpi=600,
    #     bbox_inches="tight",
    # )
    # plt.close()

    # ------------------------------
    # 4.9 组合图：summary plot + raw feature importance
    # ------------------------------
    plot_combined_shap_figure(
        shap_values=shap_values,
        X_trans_df=X_trans_df,
        raw_importance=raw_importance,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        outpath=os.path.join(outdir, f"{target_col}_SHAP_combined_plot.jpg"),
        max_display=max_display,
        target_col=target_col,
    )

    return {
        "pipe": pipe,
        "cv_performance": perf,
        "train_performance": train_perf,
        "raw_importance": raw_importance,
        "group_importance": group_importance,
        "shap_values": shap_values,
        "X_trans_df": X_trans_df,
        "shap_df": shap_df,
        "df_model": df_model,
    }


# ============================================================
# 5. 分别对径流Alpha, Decay rate和Aggregation effect建模
# ============================================================

result_alpha = fit_shap_model(
    data=data,
    target_col="q_alpha",
    outdir=outdir,
    random_state=42,
    n_splits=5,
    n_repeats=20,
    max_display=10,
)

result_decay = fit_shap_model(
    data=data,
    target_col="q_decay",
    outdir=outdir,
    random_state=42,
    n_splits=5,
    n_repeats=20,
    max_display=10,
)

result_aggregation = fit_shap_model(
    data=data,
    target_col="q_aggregation",
    outdir=outdir,
    random_state=42,
    n_splits=5,
    n_repeats=20,
    max_display=10,
)

print("All SHAP analyses finished.")



# %%
