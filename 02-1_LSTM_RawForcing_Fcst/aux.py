#%%
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch.utils.data import Dataset

def nse(q_pred, q_obs):
    """
    q_pred: tensor, (B, 4, 1), 模型预测的径流
    q_obs: tensor, (B, 4, 1), 实测径流
    分预见期计算NSE
    return: nse (4,)
    """
    eps = 1e-6

    err2 = (q_pred - q_obs).pow(2)   # (B, 4, 1)
    mse = err2.mean(dim=(0, 2))   # (4,) 对 batch 和最后一维求均值

    var = q_obs.var(dim=(0, 2), unbiased=False)   # (L,)  按 lead 分组，求 batch 方差
    nse = 1.0 - mse / (var + eps)
    return nse


def compute_dynamic_stats(x_warm_t, x_fcst_t, eps=1e-6):
    """
    计算动态变量的标准化统计量

    Parameters
    ----------
    x_warm_t : torch.Tensor, shape (B, 28, 4)
        变量顺序: [prcp, tmin, tmax, srad]

    x_fcst_t : torch.Tensor, shape (B, 4, 4)
        变量顺序: [prcp, tmin, tmax, srad]

    Returns
    -------
    stats : dict
        包含:
        - mean_Tmin, std_Tmin
        - mean_Tmax, std_Tmax
        - mean_srad, std_srad
    """
    stats = {}

    # ---------- prcp: 先 log1p 再统计, warm + fcst 一起统计 ----------
    prcp_all_log = torch.log1p(torch.cat([
        x_warm_t[..., 0].reshape(-1),
        x_fcst_t[..., 0].reshape(-1)
    ], dim=0))
    stats["mean_prcp_log"] = prcp_all_log.mean()
    stats["std_prcp_log"] = torch.clamp(prcp_all_log.std(unbiased=False), min=eps)

    # ---------- tmin/tmax/srad: warm + fcst 一起统计 ----------
    Tmin_all = torch.cat([
        x_warm_t[..., 1].reshape(-1),
        x_fcst_t[..., 1].reshape(-1)
    ], dim=0)
    stats["mean_Tmin"] = Tmin_all.mean()
    stats["std_Tmin"] = torch.clamp(Tmin_all.std(unbiased=False), min=eps)

    Tmax_all = torch.cat([
        x_warm_t[..., 2].reshape(-1),
        x_fcst_t[..., 2].reshape(-1)
    ], dim=0)
    stats["mean_Tmax"] = Tmax_all.mean()
    stats["std_Tmax"] = torch.clamp(Tmax_all.std(unbiased=False), min=eps)

    srad_all = torch.cat([
        x_warm_t[..., 3].reshape(-1),
        x_fcst_t[..., 3].reshape(-1)
    ], dim=0)
    stats["mean_srad"] = srad_all.mean()
    stats["std_srad"] = torch.clamp(srad_all.std(unbiased=False), min=eps)

    return stats


def compute_SF_stats(static_feat_t):
    """
    static_feat_t: (B, n_static)
    返回每个静态通道的 min, max
    """
    return static_feat_t.min(dim=0).values, static_feat_t.max(dim=0).values


def transform_inputs_outputs(
    x_warm_t, x_fcst_t, y_t, static_feat_t,
    dyn_stats,
    min_SF, max_SF,
    eps=1e-6
):
    """
    参数
    ----
    x_warm_t : (B, 28, 4)
        [prcp, tmin, tmax, srad]

    x_fcst_t : (B, 4, 4)
        [prcp, tmin, tmax, srad]

    y_t : (B, 4)
        runoff

    static_feat_t : (B, n_static)

    dyn_stats : dict
        由 compute_dynamic_stats 返回

    min_SF, max_SF : (n_static,)
        静态特征 min-max 统计量

    返回
    ----
    x_warm_t, x_fcst_t, y_t, static_feat_t
    """
    x_warm_t = x_warm_t.clone()
    x_fcst_t = x_fcst_t.clone()
    y_t = y_t.clone()
    static_feat_t = static_feat_t.clone()

    # =========================================================
    # 1. 动态输入变量
    # =========================================================
    # ---------- prcp: log1p + z-score ----------
    x_warm_t[..., 0] = torch.log1p(x_warm_t[..., 0])
    x_warm_t[..., 0] = (
        x_warm_t[..., 0] - dyn_stats["mean_prcp_log"]
    ) / (dyn_stats["std_prcp_log"] + eps)

    # ---------- tmin/tmax/srad: z-score ----------
    x_warm_t[..., 1] = (
        x_warm_t[..., 1] - dyn_stats["mean_Tmin"]
    ) / (dyn_stats["std_Tmin"] + eps)
    x_fcst_t[..., 1] = (
        x_fcst_t[..., 1] - dyn_stats["mean_Tmin"]
    ) / (dyn_stats["std_Tmin"] + eps)

    x_warm_t[..., 2] = (
        x_warm_t[..., 2] - dyn_stats["mean_Tmax"]
    ) / (dyn_stats["std_Tmax"] + eps)
    x_fcst_t[..., 2] = (
        x_fcst_t[..., 2] - dyn_stats["mean_Tmax"]
    ) / (dyn_stats["std_Tmax"] + eps)
    
    x_warm_t[..., 3] = (
        x_warm_t[..., 3] - dyn_stats["mean_srad"]
    ) / (dyn_stats["std_srad"] + eps)
    x_fcst_t[..., 3] = (
        x_fcst_t[..., 3] - dyn_stats["mean_srad"]
    ) / (dyn_stats["std_srad"] + eps)

    # =========================================================
    # 2. 输出变量 runoff
    # =========================================================
    y_t = torch.log10(y_t + 0.1).unsqueeze(-1)

    # =========================================================
    # 3. 静态特征
    # =========================================================
    static_feat_t = (static_feat_t - min_SF) / (max_SF - min_SF + eps)

    return x_warm_t, x_fcst_t, y_t, static_feat_t


def inv_transform_Q(y_t):
    """
    y_t: (B, 4, 1)
    """
    return torch.pow(10, y_t) - 0.1


class CustomDataset(Dataset):
    def __init__(self, x_warm, x_fcst, labels, static_feat):
        self.x_warm = x_warm
        self.x_fcst = x_fcst
        self.labels = labels
        self.static_feat = static_feat
    
    def __len__(self):
        return len(self.x_warm)
    
    def __getitem__(self, idx):
        return self.x_warm[idx], self.x_fcst[idx], self.labels[idx], self.static_feat[idx]

class EarlyStopping:
    def __init__(self, patience, delta, verbose=False, start_early_stop_epoch=100):
        """
        patience (int): 在早停之前, 验证损失可以不改善的epoch数。
        verbose (bool): 如果为True, 则每次更新早停时打印一条消息。
        delta (float): 提高的最小变化, 视为改善。
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        # self.val_loss_min = float('inf')
        self.delta = delta
        self.start_early_stop_epoch = start_early_stop_epoch

    def __call__(self, valid_loss, epoch):
        # 如果当前epoch小于start_early_stop_epoch，则不执行早停逻辑
        if epoch < self.start_early_stop_epoch:
            return
        
        score = valid_loss

        if self.best_score == None:
            self.best_score = score
        
        if score > self.best_score - self.delta:
            self.counter += 1
            print(f'Early Stopping Counter: {self.counter} / {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.counter = 0

        if score < self.best_score:
            self.best_score = score
            self.counter = 0
        
            # self.val_loss_min = valid_loss
            # if self.verbose:
            #     print(f'Validation Loss Decrease ({self.val_loss_min:.6f} --> {valid_loss:.6f}).  Saving Model ...')


            

def model_train(epoch, num_epochs, model, optimizer, train_dataloader, device):
    train_loss_batch = []
    train_nse_batch = []  # list of (L=4,) tensors
    """模型训练阶段"""
    for batch_idx, (x_warm, x_fcst, labels, static_feat) in enumerate(
        tqdm(train_dataloader,
             desc=f'Epoch {epoch+1}/{num_epochs}',
             unit='batch')
    ):
        x_warm, x_fcst = x_warm.to(device), x_fcst.to(device)
        labels, static_feat = labels.to(device), static_feat.to(device)

        model.train()
        optimizer.zero_grad()
        # 前向传播
        q_hat, res_dict = model(x_warm, x_fcst, static_feat)
        # 计算MSE损失
        q = labels.float()
        loss = torch.mean((q_hat - q) ** 2)
        # 反向传播
        loss.backward()
        optimizer.step()
        train_loss_batch.append(loss.detach().item())
        # 计算NSE指标
        q_hat_inv = inv_transform_Q(q_hat.detach())
        q_inv = inv_transform_Q(q)
        nse_1batch = nse(q_hat_inv, q_inv)   # (4,)
        train_nse_batch.append(nse_1batch.cpu())
    # 求epoch平均loss
    mean_loss = float(np.mean(train_loss_batch))
    # 求epoch 每个 lead 的平均 NSE: (L,)
    mean_nse_per_lead = torch.stack(train_nse_batch, dim=0).mean(dim=0)  # (L,)
    mean_nse_np = mean_nse_per_lead.detach().cpu().numpy()
    return mean_loss, mean_nse_np

def model_valid(epoch, num_epochs, model, valid_dataloader, device):
    valid_loss_batch = []
    valid_nse_batch = []  # list of (L=4,) tensors
    """模型验证阶段"""
    for batch_idx, (x_warm, x_fcst, labels, static_feat) in enumerate(
        tqdm(valid_dataloader,
             desc=f'Epoch {epoch+1}/{num_epochs}',
             unit='batch')
    ):
        x_warm, x_fcst = x_warm.to(device), x_fcst.to(device)
        labels, static_feat = labels.to(device), static_feat.to(device)

        model.eval()
        with torch.no_grad():
            # 前向传播
            q_hat, res_dict = model(x_warm, x_fcst, static_feat)
            # 计算MSE损失
            q = labels.float()
            loss = torch.mean((q_hat - q) ** 2)
            valid_loss_batch.append(loss.detach().item())
            # 计算NSE指标
            q_hat_inv = inv_transform_Q(q_hat.detach())
            q_inv = inv_transform_Q(q)
            nse_1batch = nse(q_hat_inv, q_inv)   # (4,)
            valid_nse_batch.append(nse_1batch.cpu())
    # 求epoch平均loss
    mean_loss = float(np.mean(valid_loss_batch))
    # 求epoch 每个 lead 的平均 NSE: (L,)
    mean_nse_per_lead = torch.stack(valid_nse_batch, dim=0).mean(dim=0)  # (L,)
    mean_nse_np = mean_nse_per_lead.detach().cpu().numpy()
    return mean_loss, mean_nse_np

def save_model(epoch, model, optimizer, train_loss_vec, valid_loss_vec, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss_vec': train_loss_vec,
        'valid_loss_vec': valid_loss_vec,
    }, path)


def load_model(path, model, optimizer, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch'] + 1
    train_loss_vec = checkpoint['train_loss_vec']
    valid_loss_vec = checkpoint['valid_loss_vec']
    return epoch, train_loss_vec, valid_loss_vec








# %%
