#%%
import os
import xarray as xr
import numpy as np
import pandas as pd


tscale_list = ['daily', '3days', '5days', 'weekly', 'biweekly', '3weeks', '4weeks']
ntscale = len(tscale_list)

def clean_da(da, varname):
    da = da.transpose('basin_id', 'issuetime', 'number', 'lead')

    # 删除非维度坐标，例如 time
    drop_coords = [c for c in da.coords if c not in da.dims]
    if len(drop_coords) > 0:
        da = da.drop_vars(drop_coords)

    da = da.expand_dims({'variable': [varname]}, axis=-1)
    return da


# 时间尺度循环
for t in range(ntscale):
    _t = tscale_list[t]

    # 打开nc数据
    datadir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/01_ECMWF_basin_timescales/'

    prcp_da = clean_da(
        xr.open_dataarray(datadir + f'ECMWF_basin_totalPrcp_{_t}_2010_2013.nc'),
        'prcp'
    )

    tmin_da = clean_da(
        xr.open_dataarray(datadir + f'ECMWF_basin_meanTmin_{_t}_2010_2013.nc'),
        'tmin'
    )

    tmax_da = clean_da(
        xr.open_dataarray(datadir + f'ECMWF_basin_meanTmax_{_t}_2010_2013.nc'),
        'tmax'
    )

    srad_da = clean_da(
        xr.open_dataarray(datadir + f'ECMWF_basin_totalSrad_{_t}_2010_2013.nc'),
        'srad'
    )

    # 合并
    concat_da = xr.concat(
        [prcp_da, tmin_da, tmax_da, srad_da],
        dim='variable',
        coords='minimal',
        compat='override',
        join='exact'
    )

    # 转npy
    concat_arr = concat_da.values
    print('nan check:', np.isnan(concat_arr).sum())

    savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/000_npy/ecmwf_rawfcst/'
    np.save(savedir + f'ecmwf_forcing_fcst_{_t}.npy', concat_arr)

    print(_t)

    


    




# %%
# import xarray as xr
# import numpy as np
# import pandas as pd


# datadir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/01_ECMWF_basin_timescales/'
# prcp_da = xr.open_dataarray(datadir + f'ECMWF_basin_totalPrcp_daily_2010_2013.nc')
# prcp_da.close()

# issuetime = pd.to_datetime(prcp_da['issuetime'].values)
# savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/000_npy/ecmwf_rawfcst/'
# np.save(savedir + 'ecmwf_issuetime_20102013.npy', issuetime)


# %%
"""
将 EMOS + Schaake Shuffle 后的ECMWF后处理预报数据转换为npy格式
"""

import os
import xarray as xr
import numpy as np
import pandas as pd


tscale_list = ['daily', '3days', '5days', 'weekly', 'biweekly', '3weeks', '4weeks']
lead_name_list = ['30lead', '10lead', '6lead', '4lead', '2lead', '1lead', '1lead']
ntscale = len(tscale_list)


# 时间尺度循环
for t in range(1):
    _t = tscale_list[t]
    _l = lead_name_list[t]

    # 打开nc数据
    datadir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/98_EMOS_Results/00_nc_After_Schaake_Shuffle/'

    prcp_da = xr.open_dataarray(datadir + f'ECMWFemosfcst_{_t}_{_l}_totalPrcp_2010-2013_Shuffled.nc').\
        transpose('basin_id', 'issuetime', 'number', 'lead')
    tmin_da = xr.open_dataarray(datadir + f'ECMWFemosfcst_{_t}_{_l}_meanTmin_2010-2013_Shuffled.nc').\
        transpose('basin_id', 'issuetime', 'number', 'lead')
    tmax_da = xr.open_dataarray(datadir + f'ECMWFemosfcst_{_t}_{_l}_meanTmax_2010-2013_Shuffled.nc').\
        transpose('basin_id', 'issuetime', 'number', 'lead')
    srad_da = xr.open_dataarray(datadir + f'ECMWFemosfcst_{_t}_{_l}_totalSrad_2010-2013_Shuffled.nc').\
        transpose('basin_id', 'issuetime', 'number', 'lead')


    # 合并
    concat_da = xr.concat(
        [prcp_da, tmin_da, tmax_da, srad_da],
        dim='variable',
        coords='minimal',
        compat='override',
        join='exact'
    ).transpose('basin_id', 'issuetime', 'number', 'lead', 'variable')

    # 转npy
    concat_arr = concat_da.values
    print('nan check:', np.isnan(concat_arr).sum())

    savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/000_npy/ecmwf_emosfcst/'
    np.save(savedir + f'ecmwf_emos_forcing_fcst_{_t}.npy', concat_arr)

    print(_t)







# %%
# %%
