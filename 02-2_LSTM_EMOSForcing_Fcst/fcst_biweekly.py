#%%
import sys
import os
import time
import gc
import xarray as xr
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch import optim
from torch.utils.data import DataLoader, random_split

sys.path.append('/home/liusy/MachineLearning_CSGD/CAMELS_LSTM_Q_predict_260601/02-2_LSTM_EMOSForcing_Fcst')
from model import RunoffLSTM_ED_withStaticFeatEmbedding
from aux import compute_dynamic_stats, compute_SF_stats, transform_inputs_outputs, CustomDataset, EarlyStopping, inv_transform_Q
from aux import model_train, model_valid
from aux import save_model, load_model


device = torch.device('cuda:1')


tscale = 'biweekly'
lead_name = '2lead'
lead = [f'2weeks-{i}' for i in range(1, 3)]

file_path = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/02-2_LSTM_EMOSForcing_Fcst/{tscale}/'

wsl = 50   # warmup seq length


##################################
### Step 1: Data Preparation
##################################

# 读取观测气象数据(预热)、流域静态属性数据、S2S预报数据(测试集部分)
datadir = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
XH = np.load(datadir + f'000_npy/camels/obs_forcing_hist_{wsl}_{tscale}.npy')   # (nB, nday, Th, 4)
XF = np.load(datadir + f'000_npy/ecmwf_emosfcst/ecmwf_emos_forcing_fcst_{tscale}.npy')  # (nB, nday_issuetime, nens, nlead, 4)
SF = np.load(datadir + '000_npy/camels_catchment_attr.npy')  # (basin, attr)

nB = XH.shape[0]  # 流域数
nens = XF.shape[2]  # 集合成员数
nlead = XF.shape[3]  # 预见期个数

# ECMWF预报日
issuetime = pd.to_datetime(
    np.load(datadir + '000_npy/ecmwf_rawfcst/ecmwf_issuetime_20102013.npy', allow_pickle=True)
)
# 测试集日期
test_years = (2010, 2013)
test_dates = issuetime[(issuetime.year >= test_years[0]) & (issuetime.year <= test_years[1])]
nday_test = len(test_dates)
test_mask_for_XF = (issuetime.year >= test_years[0]) & (issuetime.year <= test_years[1])
# XH观测气象数据(预热)的日期（1985-2014）
XH_date = pd.date_range('1985-01-01', '2014-7-31', freq='D')
assert len(XH_date) == XH.shape[1]
# XH_time与test_dates取交集
XH_test_date = XH_date.intersection(test_dates)
test_mask_for_XH = (XH_date.isin(XH_test_date))

# 挑选出测试集数据
XH_test = XH[:, test_mask_for_XH, :, :]  # (nB, nday, Th=wsl, 4)
XF_test = XF[:, test_mask_for_XF, :, :, :]  # (nB, nday_issuetime, nens, Tf=nlead, 4)
assert XH_test.shape[1] == XF_test.shape[1]
# 将XH_test扩展y一个维度：nens, 与F_test相同
XH_test = np.repeat(XH_test[:, :, np.newaxis, :, :], repeats=nens, axis=2)
# 将前三维度展平: nbasin*nday*nens, nlead, 4
XH_test_flatten = XH_test.reshape(-1, XH_test.shape[3], XH_test.shape[4])  # (nB*nday*nens, Th=wsl, 4)
XF_test_flatten = XF_test.reshape(-1, nlead, XF_test.shape[4])  # (nB*nday*nens, Tf=nlead, 4)

# 将流域属性数据扩展一个维度：nB*nday*nens, nattr
SF_test = np.broadcast_to(
    SF[:, np.newaxis, np.newaxis, :],
    (nB, nday_test, nens, SF.shape[1])
)  # (basin, nday, nens, attr)
SF_test_flatten = SF_test.reshape(-1, SF_test.shape[3])  # (nB*nday*nens, attr)

assert XH_test_flatten.shape[0] == XF_test_flatten.shape[0] == SF_test_flatten.shape[0]


##############################################
### Step 2: Dataset Construction for ML Model
##############################################

XH_test_tr = torch.tensor(XH_test_flatten, dtype=torch.float32)
XF_test_tr = torch.tensor(XF_test_flatten, dtype=torch.float32)
Y_test_tr = torch.tensor(np.random.rand(XH_test_tr.shape[0], nlead), dtype=torch.float32)  # 假径流，没用
SF_test_tr = torch.tensor(SF_test_flatten, dtype=torch.float32)

# 读取用于数据归一化的参数
static_dict = np.load(
    f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/01_LSTM_Hyperparameters_Test/{tscale}/Output/data_preprocessing_statics/statics_{wsl}.npy',
    allow_pickle=True
).item()

# 归一化处理
XH_test_tr, XF_test_tr, Y_test_tr, SF_test_tr = \
    transform_inputs_outputs(
        XH_test_tr, XF_test_tr, Y_test_tr, SF_test_tr, 
        static_dict['dyn_stats_dict'], static_dict['min_SF'], static_dict['max_SF'])
# 构造数据集
test_dataset = CustomDataset(XH_test_tr, XF_test_tr, Y_test_tr, SF_test_tr)
gc.collect()


##############################################
### Step 3: Model Initialization
##############################################

model = RunoffLSTM_ED_withStaticFeatEmbedding(
    din_hist=4, din_fcst=4, din_static=47,
    hidden_enc=256, hidden_dec=256, hidden_sfemb=256,
    num_layers=2, dropout=0.1,
    dout=1, return_hindcast=False, out_activation='identity',
    transfer_hidden=256
).to(device)
model_path = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/01_LSTM_Hyperparameters_Test/{tscale}/Output/model/lstm_{wsl}.pth'
model.load_state_dict(torch.load(model_path))


##############################################
### Step 4: Runoff Prediction
##############################################

BATCH_SIZE = 1024
test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

q_pred_list = []
for batch_idx, (x_warm, x_fcst, labels, static_feat) in enumerate(
    tqdm(test_dataloader, unit='batch')
):
    x_warm, x_fcst = x_warm.to(device), x_fcst.to(device)
    labels, static_feat = labels.to(device), static_feat.to(device)

    model.eval()
    with torch.no_grad():
        q_pred, _ = model(x_warm, x_fcst, static_feat)  # q_pred.shape: (batch_size, nlead, 1)
        # 反归一化
        q_pred = inv_transform_Q(q_pred)
        q_pred_list.append(q_pred.detach().cpu().numpy())

q_pred_arr = np.concatenate(q_pred_list, axis=0)  # (nB*nday*nens, nlead, 1)
q_pred_arr = q_pred_arr.reshape(nB, nday_test, nens, nlead, 1)  # (nB, nday, nens, nlead, 1)


# 存储预测结果
res_savedir = file_path + f'Output/q_pred/'
os.makedirs(res_savedir, exist_ok=True)
np.save(res_savedir + 'q_pred.npy', q_pred_arr)

# basin_id
# 读取CAMELS basin_id csv文件
basin_id_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/guage_coords.csv')
basin_id_csv['gauge_id'] = basin_id_csv['gauge_id'].astype(str).str.zfill(8)
basin_id = basin_id_csv['gauge_id'].values

# 存为nc文件
q_pred_nc = xr.DataArray(
    q_pred_arr.squeeze(-1),
    coords={
        'basin': basin_id,
        'issuetime': test_dates,
        'ens': np.arange(nens),
        'lead': lead,
    }, 
    dims=['basin', 'issuetime', 'ens', 'lead'],
    attrs={'unit': 'mm/2weeks'}
)
q_pred_nc.to_netcdf(res_savedir + 'q_pred.nc')


print('done')



# %%
