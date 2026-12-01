#%%
import sys
import os
import time
import gc
import xarray as xr
import numpy as np
import pandas as pd

import torch
from torch import optim
from torch.utils.data import DataLoader, random_split

sys.path.append('/home/liusy/MachineLearning_CSGD/CAMELS_LSTM_Q_predict_260601/01_LSTM_Hyperparameters_Test')
from model import RunoffLSTM_ED_withStaticFeatEmbedding
from aux import compute_dynamic_stats, compute_SF_stats, transform_inputs_outputs, CustomDataset, EarlyStopping
from aux import model_train, model_valid
from aux import save_model, load_model



device = torch.device('cuda:2')


tscale = 'biweekly'
file_path = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/01_LSTM_Hyperparameters_Test/{tscale}/'

wsl_list = [10, 20, 30, 40, 50, 60, 70, 80]


##################################
### Step 1: Data Preparation
##################################

for i_wsl in range(len(wsl_list)):
    wsl = wsl_list[i_wsl]
    print(f'wsl = {wsl}')

    # 读取观测气象数据、径流数据、流域静态属性数据
    datadir = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    XH = np.load(datadir + f'000_npy/camels/obs_forcing_hist_{wsl}_{tscale}.npy')   # (nB, nday, Th, 2)
    XF = np.load(datadir + f'000_npy/camels/obs_forcing_fcst_{tscale}.npy')   # (nB, nday, Tf, 2)
    Y = np.load(datadir + f'000_npy/camels/obs_streamflow_mmd_{tscale}.npy')   # (nB, nday, Tf)
    SF = np.load(datadir + '000_npy/camels_catchment_attr.npy')  # (basin, attr)

    nB = XH.shape[0]  # 流域数
    nday = XH.shape[1]  # 天数

    # 划分训练集和验证集
    train_years = (1985, 2004)  # 20 years for training
    val_years = (2005, 2009)  # 5 years for validation
    # 对齐issuetime
    issuetime = pd.date_range('1985-01-01', '2014-7-31', freq='D')
    assert len(issuetime) == XH.shape[1]
    train_mask = (issuetime.year >= train_years[0]) & (issuetime.year <= train_years[1])
    val_mask = (issuetime.year >= val_years[0]) & (issuetime.year <= val_years[1])

    XH_tr = XH[:, train_mask, :, :]; XF_tr = XF[:, train_mask, :, :]; Y_tr = Y[:, train_mask, :]
    XH_va = XH[:, val_mask, :, :]; XF_va = XF[:, val_mask, :, :]; Y_va = Y[:, val_mask, :]
    SF_tr = np.repeat(SF[:, np.newaxis, :], XH_tr.shape[1], axis=1)
    SF_va = np.repeat(SF[:, np.newaxis, :], XH_va.shape[1], axis=1)

    # reshape: (nB, nday, Th, 2) -> (nB*nday, Th, 2)
    XH_tr_r = np.reshape(XH_tr, (-1, XH_tr.shape[2], XH_tr.shape[3]))
    XF_tr_r = np.reshape(XF_tr, (-1, XF_tr.shape[2], XF_tr.shape[3]))
    Y_tr_r = np.reshape(Y_tr, (-1, Y_tr.shape[2]))
    SF_tr_r = np.reshape(SF_tr, (-1, SF_tr.shape[2]))

    XH_va_r = np.reshape(XH_va, (-1, XH_va.shape[2], XH_va.shape[3]))
    XF_va_r = np.reshape(XF_va, (-1, XF_va.shape[2], XF_va.shape[3]))
    Y_va_r = np.reshape(Y_va, (-1, Y_va.shape[2]))
    SF_va_r = np.reshape(SF_va, (-1, SF_va.shape[2]))


    ####################################
    ### Step 2: Model Simulation
    ####################################

    # 模型参数存储地址
    checkpoint_savepath = file_path + 'Output/checkpoint_savepath/'
    os.makedirs(checkpoint_savepath, exist_ok=True)

    # 创建日志文件
    log_file_path = os.path.join(file_path, f'log_{wsl}.txt')

    ##############################################
    ### Step 3: Dataset Construction for ML Model
    ##############################################

    XH_tr_t = torch.tensor(XH_tr_r, dtype=torch.float32)
    XF_tr_t = torch.tensor(XF_tr_r, dtype=torch.float32)
    Y_tr_t = torch.tensor(Y_tr_r, dtype=torch.float32)
    SF_tr_t = torch.tensor(SF_tr_r, dtype=torch.float32)

    XH_va_t = torch.tensor(XH_va_r, dtype=torch.float32)
    XF_va_t = torch.tensor(XF_va_r, dtype=torch.float32)
    Y_va_t = torch.tensor(Y_va_r, dtype=torch.float32)
    SF_va_t = torch.tensor(SF_va_r, dtype=torch.float32)

    # 在训练集上计算气象变量的均值和标准差
    dyn_stats = compute_dynamic_stats(XH_tr_t, XF_tr_t)
    # 在训练集上计算SF各通道的最小值和最大值
    min_SF, max_SF = compute_SF_stats(SF_tr_t)

    dict = {
        'dyn_stats_dict': dyn_stats,
        'min_SF': min_SF,
        'max_SF': max_SF
    }
    statics_savedir = file_path + 'Output/data_preprocessing_statics/'
    os.makedirs(statics_savedir, exist_ok=True)
    np.save(statics_savedir + f'statics_{wsl}.npy', dict)

    # 归一化处理
    XH_tr_t, XF_tr_t, Y_tr_t, SF_tr_t = transform_inputs_outputs(XH_tr_t, XF_tr_t, Y_tr_t, SF_tr_t, dyn_stats, min_SF, max_SF)
    XH_va_t, XF_va_t, Y_va_t, SF_va_t = transform_inputs_outputs(XH_va_t, XF_va_t, Y_va_t, SF_va_t, dyn_stats, min_SF, max_SF)

    # 构造数据集
    train_dataset = CustomDataset(XH_tr_t, XF_tr_t, Y_tr_t, SF_tr_t)
    val_dataset = CustomDataset(XH_va_t, XF_va_t, Y_va_t, SF_va_t)
    gc.collect()


    ##############################################
    ### Step 4: Model Initialization
    ##############################################

    latest_checkpoint = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/01_LSTM_Hyperparameters_Test/{tscale}/Output/checkpoint_savepath/ckpt_latest_{wsl}.pth'
    model = RunoffLSTM_ED_withStaticFeatEmbedding(
        din_hist=4, din_fcst=4, din_static=47,
        hidden_enc=256, hidden_dec=256, hidden_sfemb=256,
        num_layers=2, dropout=0.1,
        dout=1, return_hindcast=False, out_activation='identity',
        transfer_hidden=256
    ).to(device)

    # 超参数设置
    EPOCHS = 50
    BATCHSIZE = 512
    LR = 1e-6

    # 早停、优化器、损失函数
    early_stopping = EarlyStopping(patience=5, delta=-0.001, verbose=False, start_early_stop_epoch=5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-6)
        
    # 创建dataloader
    train_dataloader = DataLoader(train_dataset, batch_size=BATCHSIZE, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=BATCHSIZE, shuffle=True)

    # 训练
    with open(log_file_path, 'w', buffering=1) as log_file:
        log_file.write(f"{'='*40}\n")
        log_file.write(f"Tscale: {tscale}\n")
        log_file.write(f"Warmup sequence length: {wsl}\n")
        log_file.write(f"Batch size: {BATCHSIZE}\n")
        log_file.write(f"Learning rate: {LR}\n")
        log_file.write(f"{'='*40}\n")

        # 当前折的损失序列
        if latest_checkpoint is not None:
            epoch, train_loss_vec, valid_loss_vec = load_model(latest_checkpoint, model, optimizer, device)
            train_nse_vec = []
            valid_nse_vec = []
        else:
            epoch = 0
            train_loss_vec = [] # 用于存储：所有epoch的损失组成的序列
            valid_loss_vec = []
            train_nse_vec = []
            valid_nse_vec = []

        # Epoch循环
        while epoch < EPOCHS:

            train_loss, valid_loss = 0, 0
            loss_abnormal = False

            # 模型训练
            train_loss, train_nse = model_train(epoch, EPOCHS, model, optimizer, train_dataloader, device)
            # 模型验证
            valid_loss, valid_nse = model_valid(epoch, EPOCHS, model, val_dataloader, device)

            # 判断损失是否为nan / 判断损失是否异常
            if np.isnan(train_loss) or np.isnan(valid_loss):
                print(f"Loss is NaN at epoch {epoch + 1}.")
                loss_abnormal = True
            elif epoch > 0: # 只有在epoch > 0时才比较上一轮的损失
                if (train_loss > 1.5*(train_loss_vec[-1])) or (valid_loss > 1.5*(valid_loss_vec[-1])):
                    print(f"Loss is abnormal at epoch {epoch + 1}.")
                    loss_abnormal = True

            # if loss_abnormal:
            #     if len(os.listdir(checkpoint_savepath)) == 0:
            #         # 如果没有存储任何checkpoint
            #         print('There is no checkpoint. Restart training from Epoch 1...')
            #         break   # 跳出epoch循环，重新开始训练
            #     else:
            #         # 寻找最新的checkpoint文件
            #         latest_checkpoint = max([checkpoint_savepath + f for f in os.listdir(checkpoint_savepath)], 
            #                                 key=os.path.getctime)
            #         print(f'Loading checkpoint from {latest_checkpoint}...')
            #         break
            if loss_abnormal:
                ckpt_file = checkpoint_savepath + f'ckpt_latest_{wsl}.pth'
                if not os.path.exists(ckpt_file):
                    # 如果当前 wsl 没有对应的 checkpoint
                    print(f'There is no checkpoint for wsl={wsl}. Restart training from Epoch 1...')
                    break
                else:
                    latest_checkpoint = ckpt_file
                    print(f'Loading checkpoint from {latest_checkpoint}...')
                    break
                
            # 打印损失
            print(f" Epoch {epoch + 1}| Train Loss: {train_loss} | Valid Loss: {valid_loss}") 
            print(f" Epoch {epoch + 1}| Train NSE: {train_nse} | Valid NSE: {valid_nse}")
            train_loss_vec.append(np.round(train_loss, 3))
            valid_loss_vec.append(np.round(valid_loss, 3))
            train_nse_vec.append(train_nse)
            valid_nse_vec.append(valid_nse)
            
            template = 'Epoch {}, Train Loss: {:.4f}, Valid Loss: {:.4f}\n'
            epoch_info = template.format(epoch + 1, train_loss, valid_loss)
            print(epoch_info.strip())
            log_file.write(epoch_info)

            # 每隔10个epoch存储一次模型参数
            if ((epoch+1) % 5 == 0) and (epoch != 0):
                # 存储模型参数
                save_model(epoch+1, model, optimizer, train_loss_vec, valid_loss_vec,
                            checkpoint_savepath + f'ckpt_latest_{wsl}.pth')
                print(f'Saving checkpoint... Epoch {epoch+1}...')
                log_file.write(f"Saved checkpoint at Epoch {epoch + 1}.\n")
            
            # early stop
            early_stopping(valid_loss, epoch)
            if early_stopping.early_stop:
                log_file.write(f"Early stopping at Epoch {epoch + 1}.\n")
                print(f'Early stop at Epoch {epoch+1}... Training Success !')
                break   # 跳出epoch循环
            
            # epoch reach the max EPOCH
            if epoch == EPOCHS-1:
                log_file.write(f"Max Epoch reached. Training Success !\n")
                print('Epoch reaches the maximum... Training Success !')
            
            # scheduler.step()
            epoch += 1
        

            
            
        # 训练成功
        # 写入最终的损失序列
        log_file.write("\nTrain Loss Sequence:\n")
        log_file.write(", ".join(map(str, train_loss_vec)) + "\n")
        log_file.write("\nValidation Loss Sequence:\n")
        log_file.write(", ".join(map(str, valid_loss_vec)) + "\n")
        # 存储损失序列
        loss_savepath = file_path + 'Output/loss/'
        os.makedirs(loss_savepath, exist_ok=True)
        np.save(loss_savepath + f'loss_{wsl}.npy', np.array([train_loss_vec, valid_loss_vec]))
        # 存储NSE结果
        np.save(loss_savepath + f'nse_{wsl}.npy', np.array([train_nse_vec, valid_nse_vec]))
        
        # 存储模型参数
        model_savepath = file_path + 'Output/model/'
        os.makedirs(model_savepath, exist_ok=True)
        torch.save(model.state_dict(), model_savepath + f'lstm_{wsl}.pth')

        log_file.write("training completed.\n")
        print('training completed.')









# # %%
# import numpy as np
# a = np.load('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/000_npy/camels/obs_forcing_hist_40_weekly.npy')
# print(np.isnan(a).sum())
# %%
