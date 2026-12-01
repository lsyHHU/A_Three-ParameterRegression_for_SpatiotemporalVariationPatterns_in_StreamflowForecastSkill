#%%
import os
import time
import xarray as xr
import numpy as np
import pandas as pd


# tscale = ['weekly', 'biweekly', '3weeks', '4weeks']
# lead = ['4lead', '2lead', '1lead', '1lead']
tscale = ['daily']
lead = ['30lead']

for t in range(len(tscale)):

    datadir = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/98_EMOS_Results/ECMWF_srad/{tscale[t]}/'
    ensfcst_concat = xr.open_mfdataset(datadir + 'ensfcst_eachBasin/*.nc')

    savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/98_EMOS_Results/00_nc/'
    ensfcst_concat.to_netcdf(savedir + f'ECMWFemosfcst_{tscale[t]}_{lead[t]}_totalSrad_2010-2013.nc')
    ensfcst_concat.close()

    print(np.isnan(ensfcst_concat).sum())

    print(t)










# %%
