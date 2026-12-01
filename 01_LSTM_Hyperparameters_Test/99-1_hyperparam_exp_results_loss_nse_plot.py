#%%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


tscale_list = ['daily', '3days', '5days', 'weekly', 'biweekly', '3weeks', '4weeks']
xlabel = ['days', '3 days', '5 days', 'weeks', '2 weeks', '3 weeks', '4 weeks']


warmup_seq_len = [
    [30,60,90,120,150,180,270,460],   # daily
    [10,20,30,40,50,60,70,80],   # 3days
    [10,20,30,40,50,60,70,80],   # 5days
    [10,20,30,40,50,60,70,80],   # weekly
    [10,20,30,40,50,60,70,80],   # biweekly 
    [10,20,30,40,50,60,70,80],   # 3weeks
    [10,15,20,25,30,40,50,60],   # 4weeks
]    


# 绘图
fig, ax = plt.subplots(2, 4, figsize=(30, 15))
ax = ax.flatten()
ax[7].set_axis_off()

for t in range(len(tscale_list)):
    
    tscale = tscale_list[t]
    wsl = warmup_seq_len[t]
    
    # 读取当前时间尺度的NSE结果数据
    rootdir = '/home/liusy/MachineLearning_CSGD/CAMELS_LSTM_Q_predict_260601/01_LSTM_Hyperparameters_Test/'
    nse_df = pd.read_csv(rootdir + f'99_hyperparam_exp_results_{tscale}.csv')
    train_nse = nse_df['train_nse_mean'].values
    valid_nse = nse_df['valid_nse_mean'].values

    ax[t].plot(wsl, train_nse, label='NSE (train)', color='red', ls='-', lw=2, marker='o', mfc='none', markersize=10)
    ax[t].plot(wsl, valid_nse, label='NSE (valid)', color='blue', ls='--', lw=2, marker='s', mfc='none', markersize=10)
    ax[t].set_title(f'Accumulation scale: {tscale}', fontsize=20, pad=15.0)
    ax[t].set_xlabel(rf'$Warmup\ Sequence\ Length\ (n \times {xlabel[t]})$', fontsize=16)
    ax[t].set_ylabel('NSE', fontsize=16)
    ax[t].tick_params(labelsize=16)
    ax[t].grid(True)
    ax[t].legend(fontsize=16)

    ax[t].text(
        0.00, 1.055, f'({chr(97 + t)})',
        transform=ax[t].transAxes,
        fontsize=20,
        fontweight='bold',
        va='center', ha='left'
    )


fig.subplots_adjust(left=0.05, right=0.98, top=0.95, bottom=0.05, wspace=0.3, hspace=0.3)
fig.savefig('99-1_hyperparam_exp_results_loss_nse.jpg', dpi=300)







# %%
