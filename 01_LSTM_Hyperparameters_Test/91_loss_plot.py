#%%
import numpy as np
import matplotlib.pyplot as plt


tscale = 'daily'

# wsl = [10, 20, 30, 40, 50, 60, 70, 80]
# wsl = [10, 15, 20, 25, 30, 40, 50, 60]   # 4weeks
wsl = [30, 60, 90, 120, 150, 180, 270, 360]   # daily


fig, ax = plt.subplots(2, 4, figsize=(18, 8))
ax = ax.flatten()

for i_wsl in range(len(wsl)):
    wsl_i = wsl[i_wsl]

    loss_dir = f'/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/01_LSTM_Hyperparameters_Test/{tscale}/Output/loss/'
    loss_arr = np.load(loss_dir + f'loss_{wsl_i}.npy')
    train_loss = loss_arr[0, :]
    val_loss = loss_arr[1, :]

    ax[i_wsl].plot(train_loss, 'r', label='train_loss')
    ax[i_wsl].plot(val_loss, 'b', label='val_loss')
    ax[i_wsl].set_xlabel('Epoch')
    ax[i_wsl].set_ylabel('Loss')
    ax[i_wsl].set_title(f'tscale={tscale}, wsl={wsl_i}')
    ax[i_wsl].grid(True)


fig.subplots_adjust(left=0.05, right=0.95, bottom=0.1, top=0.9, wspace=0.4, hspace=0.3)
savepath = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/01_LSTM_Hyperparameters_Test/'
fig.savefig(savepath + f'loss_curve_{tscale}.jpg', dpi=600)







# %%
