#%%
import os
import numpy as np
import xarray as xr

"""
由于EMOS后处理之后，可能会出现最低温大于最高温的情况，所以要做相关的检查和调整
"""

def open_dataarray_fully(path):
    """
    读取 DataArray，并立即关闭原 nc 文件句柄。
    """
    with xr.open_dataarray(path) as da:
        da_loaded = da.load()
    return da_loaded

def overwrite_netcdf_safely(da, path):
    """
    安全覆盖 nc 文件：
    1. 先写入临时文件；
    2. 再用 os.replace 覆盖原文件。
    """
    tmp_path = path + ".tmp"

    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    da.to_netcdf(tmp_path, mode="w")

    # 原子替换原文件
    os.replace(tmp_path, path)

def check_tmin_tmax_crossing(tmin_da, tmax_da):
    """
    检查 EMOS 后处理后的 tmin 是否大于 tmax。

    Parameters
    ----------
    tmin_da, tmax_da : xr.DataArray
        维度应为 (basin_id, issuetime, number, lead)

    Returns
    -------
    cross_mask : xr.DataArray
        True 表示 tmin > tmax
    stats : dict
        交叉比例、最大交叉幅度、平均交叉幅度等统计量
    """

    # 保证两个 DataArray 的坐标完全对齐
    tmin_da, tmax_da = xr.align(tmin_da, tmax_da, join="inner")

    valid_mask = np.isfinite(tmin_da) & np.isfinite(tmax_da)

    cross_mask = valid_mask & (tmin_da > tmax_da)
    cross_diff = (tmin_da - tmax_da).where(cross_mask)

    n_total = valid_mask.sum().item()
    n_cross = cross_mask.sum().item()

    stats = {
        "n_total": int(n_total),
        "n_cross": int(n_cross),
        "cross_ratio_%": float(n_cross / n_total * 100) if n_total > 0 else np.nan,
        "max_crossing_degree": float(cross_diff.max().item()) if n_cross > 0 else 0.0,
        "mean_crossing_degree": float(cross_diff.mean().item()) if n_cross > 0 else 0.0,
    }

    return cross_mask, stats

def adjust_tmin_tmax(
    tmin_da,
    tmax_da,
    method="midpoint",
    min_gap=0.0
):
    """
    修正 tmin > tmax 的物理不一致问题。

    Parameters
    ----------
    tmin_da, tmax_da : xr.DataArray
        EMOS 后处理后的最低温和最高温预报。
        维度通常为 (basin_id, issuetime, number, lead)

    method : str
        修正方法：
        - "midpoint" : 推荐。交叉时将二者调整到中点附近。
        - "swap"     : 交叉时直接交换 tmin 和 tmax。
        - "clip_tmin": 交叉时只降低 tmin。
        - "clip_tmax": 交叉时只抬高 tmax。

    min_gap : float
        修正后要求 tmax - tmin 至少为多少。
        如果为 0，则只保证 tmin <= tmax。
        如果为 0.1，则保证 tmax - tmin >= 0.1 ℃。

    Returns
    -------
    tmin_adj, tmax_adj : xr.DataArray
        修正后的 tmin 和 tmax。
    """

    tmin_da, tmax_da = xr.align(tmin_da, tmax_da, join="inner")

    valid_mask = np.isfinite(tmin_da) & np.isfinite(tmax_da)

    # 不仅检查 tmin > tmax，也可以检查 tmax - tmin 是否小于 min_gap
    problem_mask = valid_mask & ((tmax_da - tmin_da) < min_gap)

    if method == "midpoint":
        center = (tmin_da + tmax_da) / 2.0

        tmin_adj = xr.where(
            problem_mask,
            center - min_gap / 2.0,
            tmin_da
        )

        tmax_adj = xr.where(
            problem_mask,
            center + min_gap / 2.0,
            tmax_da
        )

    elif method == "swap":
        lower = xr.where(tmin_da <= tmax_da, tmin_da, tmax_da)
        upper = xr.where(tmin_da <= tmax_da, tmax_da, tmin_da)

        too_close = valid_mask & ((upper - lower) < min_gap)
        center = (lower + upper) / 2.0

        tmin_adj = xr.where(
            too_close,
            center - min_gap / 2.0,
            lower
        )

        tmax_adj = xr.where(
            too_close,
            center + min_gap / 2.0,
            upper
        )

    elif method == "clip_tmin":
        # 只调整 tmin，使其不超过 tmax - min_gap
        tmin_adj = xr.where(
            problem_mask,
            tmax_da - min_gap,
            tmin_da
        )
        tmax_adj = tmax_da

    elif method == "clip_tmax":
        # 只调整 tmax，使其不低于 tmin + min_gap
        tmin_adj = tmin_da
        tmax_adj = xr.where(
            problem_mask,
            tmin_da + min_gap,
            tmax_da
        )

    else:
        raise ValueError(
            "method must be one of: 'midpoint', 'swap', 'clip_tmin', 'clip_tmax'"
        )

    # 保留原始属性
    tmin_adj.attrs = tmin_da.attrs.copy()
    tmax_adj.attrs = tmax_da.attrs.copy()

    tmin_adj.name = tmin_da.name if tmin_da.name is not None else "tmin_adjusted"
    tmax_adj.name = tmax_da.name if tmax_da.name is not None else "tmax_adjusted"

    return tmin_adj, tmax_adj



tscale = ['daily', '3days', '5days', 'weekly', 'biweekly', '3weeks', '4weeks']
lead = ['30lead', '10lead', '6lead', '4lead', '2lead', '1lead', '1lead']


for t in range(len(tscale)):
    _t = tscale[t]
    _l = lead[t]

    # 打开EMOS最低温和最高温预报
    datadir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/98_EMOS_Results/00_nc/'
    tmin_path = datadir + f'ECMWFemosfcst_{_t}_{_l}_meanTmin_2010-2013.nc'
    tmax_path = datadir + f'ECMWFemosfcst_{_t}_{_l}_meanTmax_2010-2013.nc'

    tmin_emos_da = open_dataarray_fully(tmin_path)
    tmax_emos_da = open_dataarray_fully(tmax_path)

    # 对EMOS最低温和最高温进行检查
    cross_mask, stats = check_tmin_tmax_crossing(tmin_emos_da, tmax_emos_da)
    print(_t, stats)

    # 如果存在最低温大于最高温的情况，则将最低温调整为最高温
    if stats['n_cross'] != 0:
        print(_t, '存在最低温大于最高温的情况，进行调整')
        tmin_adj_da, tmax_adj_da = adjust_tmin_tmax(
            tmin_emos_da,
            tmax_emos_da,
            method="swap",  
        )

        # 保存调整后的最低温和最高温，直接覆盖原数据
        tmin_adj_da.to_netcdf(tmin_path, mode='w')
        tmax_adj_da.to_netcdf(tmax_path, mode='w')

        print(_t, '调整完成')

    else:
        print(_t, '不存在最低温大于最高温的情况，无需调整')





# %%
