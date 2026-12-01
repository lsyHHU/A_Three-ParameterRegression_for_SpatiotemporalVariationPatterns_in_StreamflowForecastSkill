#%%
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


###################################
###################################

# ---- Budyko Curve 辅助函数

###################################
###################################

def budyko_original(phi):
    """
    Original Budyko curve.

    Parameters
    ----------
    phi : array-like
        Aridity index, PET / P.

    Returns
    -------
    array-like
        Evaporative index, ET / P.
    """
    phi = np.asarray(phi, dtype=float)

    ei = np.sqrt(
        phi * np.tanh(1.0 / phi) * (1.0 - np.exp(-phi))
    )

    return ei


def plot_budyko_skeleton(
    ax=None,
    x_max=5.0,
    n_points=500,
    xlabel=r'Aridity index, $PET/P$',
    ylabel=r'Evaporative index, $ET/P$',
):
    """
    Plot Budyko curve skeleton, including energy limit and water limit.

    Parameters
    ----------
    ax : matplotlib.axes.Axes or None
        Existing axes. If None, a new figure and axes will be created.
    x_max : float
        Maximum value of PET/P shown on x-axis.
    n_points : int
        Number of points used to draw Budyko curve.
    xlabel, ylabel : str
        Axis labels.

    Returns
    -------
    fig, ax
        Matplotlib figure and axes.
    """

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
    else:
        fig = ax.figure

    # Avoid phi = 0 because the Budyko equation contains 1 / phi
    phi = np.linspace(1e-4, x_max, n_points)

    # Budyko curve
    ei_budyko = budyko_original(phi)

    # Energy limit: ET/P = PET/P
    energy_limit = phi

    # Water limit: ET/P = 1
    water_limit = np.ones_like(phi)

    # Plot Budyko curve
    ax.plot(
        phi,
        ei_budyko,
        linewidth=2.5,
        color='black',
        label='Budyko curve'
    )

    # Plot energy limit
    ax.plot(
        phi,
        energy_limit,
        linestyle='--',
        linewidth=1.5,
        label='Energy limit'
    )

    # Plot water limit
    ax.plot(
        phi,
        water_limit,
        linestyle='--',
        linewidth=1.5,
        label='Water limit'
    )

    # Axis limits
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, 1.2)

    # Labels
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)

    # Grid and legend
    ax.grid(True, linestyle=':', linewidth=0.8, alpha=0.7)
    ax.legend(frameon=False, fontsize=10, loc='lower right')

    # Make axes cleaner
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    return fig, ax


###################################
###################################


# # 512个研究流域ID
# basin_id_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/00_CAMELS_dataset_precessing/guage_coords.csv')
# basin_id_csv['gauge_id'] = basin_id_csv['gauge_id'].astype(str).str.zfill(8)
# basin_id = basin_id_csv['gauge_id'].values
# nbasin = len(basin_id)


# # 读取camels_clim.txt中的aridity数据
# camels_clim_txt_filename = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260305/0000_CAMELS_catchment_attributes/camels_clim.txt'
# camels_clim_txt = pd.read_csv(camels_clim_txt_filename, sep=';')
# camels_clim_txt['gauge_id'] = camels_clim_txt['gauge_id'].astype(str).str.zfill(8)
# # 将aridity数据与流域ID进行匹配
# aridity = camels_clim_txt.set_index('gauge_id')['aridity'].loc[basin_id].values


# # 读取camels_hydro.txt中的runoff ratio数据
# camels_hydro_txt_filename = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260305/0000_CAMELS_catchment_attributes/camels_hydro.txt'
# camels_hydro_txt = pd.read_csv(camels_hydro_txt_filename, sep=';')
# camels_hydro_txt['gauge_id'] = camels_hydro_txt['gauge_id'].astype(str).str.zfill(8)
# # 将runoff ratio数据与流域ID进行匹配
# rr = camels_hydro_txt.set_index('gauge_id')['runoff_ratio'].loc[basin_id].values



# # 绘制Budyko curve骨架
# # （只包括Budyko曲线、water limit参考线、energy limit参考线）
# fig, ax = plot_budyko_skeleton(x_max=5.0)

# # 在Budyko curve上绘制散点
# # 横轴为aridity，纵轴为1 - runoff ratio
# ax.scatter(aridity, 1 - rr, s=5, color='red', alpha=0.5)



# %%
