#%%
import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import minimize
from scipy.stats import gamma
from scipy.special import beta


EPS = 1e-8


def softplus(x):
    """稳定版 softplus，保证参数为正。"""
    x = np.asarray(x)
    return np.where(x > 30, x, np.log1p(np.exp(x)))


def inv_softplus(y):
    """softplus 的近似反函数，用于初始化。"""
    y = np.maximum(np.asarray(y), EPS)
    return np.where(y > 30, y, np.log(np.expm1(y)))


# ============================================================
# 集合统计量
# ============================================================


def ensemble_variance(X):
    """
    S^2 = 1/(m-1) * sum_k (f_k - fbar)^2
    X: (n_samples, m)
    返回: (n_samples,)
    """
    return np.var(X, axis=1, ddof=1)


# ============================================================
# CSG 分布：CDF / PPF / 等百分采样
# ============================================================

def csg_gamma_shape_scale(mu, var):
    mu = np.maximum(mu, EPS)
    var = np.maximum(var, EPS)
    k = mu ** 2 / var
    theta = var / mu
    return k, theta


def csg_cdf(x, mu, var, delta):
    """
    CSG 分布 CDF:
      F(x)=0, x<0
      F(x)=G(x+delta), x>=0
    其中 G 为 gamma(k, theta) 的 CDF
    """
    x = np.asarray(x)
    mu = np.asarray(mu)
    var = np.asarray(var)

    k, theta = csg_gamma_shape_scale(mu, var)

    out = np.zeros(np.broadcast(x, mu).shape, dtype=np.float64)
    mask = x >= 0
    out[mask] = gamma.cdf(x[mask] + delta, a=k[mask], scale=theta[mask])
    return out


def csg_p0(mu, var, delta):
    """
    零降水概率质量：
      P(X=0)=G(delta)
    """
    k, theta = csg_gamma_shape_scale(mu, var)
    return gamma.cdf(delta, a=k, scale=theta)


def csg_ppf(q, mu, var, delta):
    """
    CSG 分位数函数
    """
    mu = np.asarray(mu)
    var = np.asarray(var)
    q = np.asarray(q)

    k, theta = csg_gamma_shape_scale(mu, var)
    p0 = gamma.cdf(delta, a=k, scale=theta)

    out = np.zeros((mu.shape[0], q.size), dtype=np.float64)

    for i, qq in enumerate(q):
        raw = gamma.ppf(np.full(mu.shape[0], qq), a=k, scale=theta) - delta
        out[:, i] = np.where(qq <= p0, 0.0, np.maximum(raw, 0.0))

    return out


def csg_equal_prob_ensemble(mu, var, delta, n_members=100):
    """
    等百分采样:
      q_i = (i - 0.5)/n, i=1,...,n
    """
    q = (np.arange(1, n_members + 1) - 0.5) / n_members
    return csg_ppf(q, mu, var, delta)


# ============================================================
# 闭式 CRPS
# ============================================================

def crps_csg_closed_form(obs, mu, var, delta):
    """
    obs : (n,)
    mu  : (n,)
    var : (n,)
    delta : scalar > 0

    闭式 CRPS for censored and shifted gamma distribution

    采用公式：
    CRPS(G^0(k,θ,δ), x)
      = (x+δ)(2G_k(x+δ)-1)
        - θk/π * B(1/2, k+1/2) * (1 - G_{2k}(2δ))
        + θk * [1 + 2G_k(δ)G_{k+1}(δ) - G_k(δ)^2 - 2G_{k+1}(x+δ)]
        - δ G_k(δ)^2
    """
    obs = np.asarray(obs, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)

    mu = np.maximum(mu, EPS)
    var = np.maximum(var, EPS)
    delta = float(max(delta, EPS))

    k, theta = csg_gamma_shape_scale(mu, var)

    x_plus_delta = obs + delta

    G_k_xd = gamma.cdf(x_plus_delta, a=k, scale=theta)
    G_k_d = gamma.cdf(delta, a=k, scale=theta)
    G_k1_d = gamma.cdf(delta, a=k + 1.0, scale=theta)
    G_k1_xd = gamma.cdf(x_plus_delta, a=k + 1.0, scale=theta)
    G_2k_2d = gamma.cdf(2.0 * delta, a=2.0 * k, scale=theta)

    B_term = beta(0.5, k + 0.5)

    crps = (
        (obs + delta) * (2.0 * G_k_xd - 1.0)
        - (theta * k / np.pi) * B_term * (1.0 - G_2k_2d)
        + theta * k * (
            1.0
            + 2.0 * G_k_d * G_k1_d
            - G_k_d ** 2
            - 2.0 * G_k1_xd
        )
        - delta * G_k_d ** 2
    )

    return crps

    
# ============================================================
# Exchangeable 11-member CSG-EMOS (for ECMWF fcst)
# Literature-consistent version:
#    mu  = a0 + a1 * sum(f_i)
#    var = b0 + b1 * fbar
# ============================================================

class EMOSCSG:
    """
    CSG-EMOS for exchangeable 11-member ECMWF precipitation forecasts.

    Underlying gamma distribution:
      mu  = a0 + a1 * sum(f_i)
      var = b0 + b1 * fbar

    where fbar is the ensemble mean.

    Parameters are constrained to be positive using softplus.
    """
    def __init__(self, verbose=False):
        self.verbose = verbose
        self.params_ = None
        self.opt_result_ = None

    def _unpack(self, z):
        """
        参数结构:
          z -> [a0, a1, b0, b1, delta]

        返回:
          a0    : scalar
          a1    : scalar
          b0    : scalar
          b1    : scalar
          delta : scalar
        """
        p = softplus(z)

        a0 = p[0]
        a1 = p[1]
        b0 = p[2]
        b1 = p[3]
        delta = p[4]

        return a0, a1, b0, b1, delta

    def _predict_mu_var_from_z(self, X, z):
        a0, a1, b0, b1, delta = self._unpack(z)

        # X: (n_samples, n_members)
        fsum = np.sum(X, axis=1)
        fbar = np.mean(X, axis=1)

        # Literature-consistent CSG-EMOS structure
        mu = a0 + a1 * fsum
        var = b0 + b1 * fbar

        mu = np.maximum(mu, EPS)
        var = np.maximum(var, EPS)

        return mu, var, delta

    def _loss(self, z, X, y):
        mu, var, delta = self._predict_mu_var_from_z(X, z)
        crps = crps_csg_closed_form(y, mu, var, delta)

        if np.any(~np.isfinite(crps)):
            return 1e20

        return float(np.mean(crps))

    def fit(self, X, y):
        """
        X: (n_samples, n_members)
        y: (n_samples,)
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        # 去除 NaN 样本，避免优化异常
        valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        X = X[valid]
        y = y[valid]

        if X.shape[0] < 10:
            raise ValueError("Too few valid training samples for EMOS fitting.")

        y_mean = max(np.mean(y), 0.1)
        y_var = max(np.var(y), 0.1)

        fsum = np.sum(X, axis=1)
        fbar = np.mean(X, axis=1)

        fsum_mean = max(np.mean(fsum), 0.1)
        fbar_mean = max(np.mean(fbar), 0.1)

        # 初始化
        # 使初始 mu 大致接近观测平均值
        init_a0 = 0.05 * y_mean
        init_a1 = 0.95 * y_mean / (fsum_mean + EPS)

        # 使初始 var 大致接近观测方差
        init_b0 = 0.1 * y_var + 0.1
        init_b1 = 0.9 * y_var / (fbar_mean + EPS)

        init_delta = 0.1

        init_params = np.array([
            init_a0,
            init_a1,
            init_b0,
            init_b1,
            init_delta
        ], dtype=np.float64)

        z0 = inv_softplus(init_params)

        res = minimize(
            fun=self._loss,
            x0=z0,
            args=(X, y),
            method="L-BFGS-B",
            options={"maxiter": 800}
        )

        self.opt_result_ = res
        self.params_ = self._unpack(res.x)

        if self.verbose:
            a0, a1, b0, b1, delta = self.params_
            print("Optimization success:", res.success)
            print("Message:", res.message)
            print("Final loss:", res.fun)
            print("a0:", a0)
            print("a1:", a1)
            print("b0:", b0)
            print("b1:", b1)
            print("delta:", delta)

        return self

    def predict_distribution_params(self, X):
        if self.params_ is None:
            raise RuntimeError("Model has not been fitted yet.")

        X = np.asarray(X, dtype=np.float64)

        a0, a1, b0, b1, delta = self.params_

        fsum = np.sum(X, axis=1)
        fbar = np.mean(X, axis=1)

        mu = a0 + a1 * fsum
        var = b0 + b1 * fbar

        mu = np.maximum(mu, EPS)
        var = np.maximum(var, EPS)

        return mu, var, delta

    def predict_post_ensemble(self, X, n_members=100):
        mu, var, delta = self.predict_distribution_params(X)
        return csg_equal_prob_ensemble(mu, var, delta, n_members=n_members)
    
    


# %%
