#%%
import os
import numpy as np
import pandas as pd

tscale = 'daily'

# warmup_seq_len = [10,20,30,40,50,60,70,80]
# warmup_seq_len = [10,15,20,25,30,40,50,60]  # 4weeks
warmup_seq_len = [30,60,90,120,150,180,270,360]  # daily


n_wsl = len(warmup_seq_len)


rows = []

for i_wsl in range(n_wsl):
    wsl = warmup_seq_len[i_wsl]

    rootdir = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/01_LSTM_Hyperparameters_Test/{tscale}/Output/loss/'
    nse_arr = np.load(rootdir + f'nse_{wsl}.npy')
    train_nse = nse_arr[0][-1]
    valid_nse = nse_arr[1][-1]
    train_nse_mean = np.mean(train_nse)
    valid_nse_mean = np.mean(valid_nse)

    rows.append({
        'warmup_seq_len': wsl,
        **{f'train_nse (day-{i+1})': train_nse[i] for i in range(30)},
        **{f'valid_nse (day-{i+1})': valid_nse[i] for i in range(30)},
        'train_nse_mean': train_nse_mean,
        'valid_nse_mean': valid_nse_mean
    })
    # rows.append({
    #     'warmup_seq_len': wsl,
    #     **{f'train_nse (3days-{i+1})': train_nse[i] for i in range(10)},
    #     **{f'valid_nse (3days-{i+1})': valid_nse[i] for i in range(10)},
    #     'train_nse_mean': train_nse_mean,
    #     'valid_nse_mean': valid_nse_mean
    # })
    # rows.append({
    #     'warmup_seq_len': wsl,
    #     **{f'train_nse (5days-{i+1})': train_nse[i] for i in range(6)},
    #     **{f'valid_nse (5days-{i+1})': valid_nse[i] for i in range(6)},
    #     'train_nse_mean': train_nse_mean,
    #     'valid_nse_mean': valid_nse_mean
    # })
    # rows.append({
    #     'warmup_seq_len': wsl,
    #     **{f'train_nse (week-{i+1})': train_nse[i] for i in range(4)},
    #     **{f'valid_nse (week-{i+1})': valid_nse[i] for i in range(4)},
    #     'train_nse_mean': train_nse_mean,
    #     'valid_nse_mean': valid_nse_mean
    # })
    # rows.append({
    #     'warmup_seq_len': wsl,
    #     **{f'train_nse (2weeks-{i+1})': train_nse[i] for i in range(2)},
    #     **{f'valid_nse (2weeks-{i+1})': valid_nse[i] for i in range(2)},
    #     'train_nse_mean': train_nse_mean,
    #     'valid_nse_mean': valid_nse_mean
    # })
    # rows.append({
    #     'warmup_seq_len': wsl,
    #     'train_nse (3weeks-1)': train_nse[0],
    #     'valid_nse (3weeks-1)': valid_nse[0],
    #     'train_nse_mean': train_nse_mean,
    #     'valid_nse_mean': valid_nse_mean
    # })

df = pd.DataFrame(rows)
# 保存为csv文件
df.to_csv(f'99_hyperparam_exp_results_{tscale}.csv', index=False)








# %%
