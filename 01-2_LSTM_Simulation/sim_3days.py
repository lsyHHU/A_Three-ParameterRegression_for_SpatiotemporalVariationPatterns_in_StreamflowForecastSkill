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

sys.path.append('/home/liusy/MachineLearning_CSGD/CAMELS_LSTM_Q_predict_260601/01-2_LSTM_Simulation')
from model import RunoffLSTM_ED_withStaticFeatEmbedding
from aux import compute_dynamic_stats, compute_SF_stats, transform_inputs_outputs, CustomDataset, EarlyStopping, inv_transform_Q
from aux import model_train, model_valid
from aux import save_model, load_model



device = torch.device('cuda:1')


tscale = '3days'
lead_name = '10lead'
lead = ['3days-1', '3days-2', '3days-3', '3days-4', '3days-5', '3days-6', '3days-7', '3days-8', '3days-9', '3days-10']

wsl = 80   # warmup seq length


file_path = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/01-2_LSTM_Simulation/{tscale}/'

##################################
### Step 1: Data Preparation
##################################

# 读取观测气象数据(预热)、流域静态属性数据、观测气象数据(模拟部分)
datadir = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
XH = np.load(datadir + f'000_npy/camels/obs_forcing_hist_{wsl}_{tscale}.npy')   # (nB, nday, Th, 4)
XF = np.load(datadir + f'000_npy/camels/obs_forcing_fcst_{tscale}.npy')  # (nB, nday, nens, nlead, 4)
SF = np.load(datadir + '000_npy/camels_catchment_attr.npy')  # (basin, attr)

nB = XH.shape[0]  # 流域数
nlead = XF.shape[2]  # 预见期个数

# 对齐issuetime
issuetime = pd.date_range('1985-01-01', '2014-7-31', freq='D')
# 1985 - 2009年
run_years = (1985, 2009)
date_mask = (issuetime.year >= run_years[0]) & (issuetime.year <= run_years[1])
run_dates = issuetime[date_mask]
run_nday = len(run_dates)

XH_run = XH[:, date_mask, :, :]  # (nB, run_nday, Th, 2)
XF_run = XF[:, date_mask, :, :]  # (nB, run_nday, Tf, 2)
SF_run = np.broadcast_to(
    SF[:, np.newaxis, :],
    (nB, run_nday, SF.shape[1])
)   # (nB, run_nday, 47)

# reshape: (nB, run_nday, Th, 2) -> (nB*run_nday, Th, 2)
XH_run_t = np.reshape(XH_run, (-1, XH_run.shape[2], XH_run.shape[3]))
XF_run_t = np.reshape(XF_run, (-1, XF_run.shape[2], XF_run.shape[3]))
SF_run_r = np.reshape(SF_run, (-1, SF_run.shape[2]))
assert XH_run_t.shape[0] == XF_run_t.shape[0] == SF_run_r.shape[0]


##############################################
### Step 2: Dataset Construction for ML Model
##############################################

XH_run_tr = torch.tensor(XH_run_t, dtype=torch.float32)
XF_run_tr = torch.tensor(XF_run_t, dtype=torch.float32)
Y_run_tr = torch.tensor(np.random.rand(XF_run_tr.shape[0], XF_run_tr.shape[1]), dtype=torch.float32)  # 假径流，没用
SF_run_tr = torch.tensor(SF_run_r, dtype=torch.float32)

# 读取用于数据归一化的参数
# 读取用于数据归一化的参数
static_dict = np.load(
    f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/01_LSTM_Hyperparameters_Test/{tscale}/Output/data_preprocessing_statics/statics_{wsl}.npy',
    allow_pickle=True
).item()

# 数据归一化
XH_run_tr, XF_run_tr, Y_run_tr, SF_run_tr = \
    transform_inputs_outputs(
        XH_run_tr, XF_run_tr, Y_run_tr, SF_run_tr,
        static_dict['dyn_stats_dict'], static_dict['min_SF'], static_dict['max_SF'])
# 构造数据集
test_dataset = CustomDataset(XH_run_tr, XF_run_tr, Y_run_tr, SF_run_tr)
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
### Step 4: Runoff Simulation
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
        # 只取第一个lead的模拟结果
        q_pred = q_pred[:, 0, :]  # (batch_size, 1)
        q_pred_list.append(q_pred.detach().cpu().numpy())

q_pred_arr = np.concatenate(q_pred_list, axis=0)  # (nB*nday, 1)
q_pred_arr = q_pred_arr.reshape(nB, run_nday, 1)  # (nB, nday, 1)

# 存储模拟结果
res_savedir = file_path + f'Output/q_sim/'
os.makedirs(res_savedir, exist_ok=True)
np.save(res_savedir + 'q_sim.npy', q_pred_arr)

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
        'issuetime': run_dates,
    }, 
    dims=['basin', 'issuetime'],
    attrs={'unit': 'mm/3days'}
)
q_pred_nc.to_netcdf(res_savedir + 'q_sim.nc')
print('done')










# %%
