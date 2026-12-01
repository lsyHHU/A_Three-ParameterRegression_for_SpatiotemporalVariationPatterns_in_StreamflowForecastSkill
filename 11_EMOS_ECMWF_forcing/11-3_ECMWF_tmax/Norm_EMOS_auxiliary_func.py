#%%
import numpy as np
from scipy.optimize import minimize
from scipy.special import erf
from scipy.stats import norm


###################################
##### 训练集拟合函数
###################################
class EMOSNormal:
    """
    Exchangeable EMOS for temperature / other approximately Gaussian variables.

    Predictive distribution:
        Y | X_1,...,X_m ~ N(mu, sigma^2)

    For one exchangeable ensemble group:
        mu       = a + b * X_bar
        sigma^2  = c + d * S^2

    where
        X_bar is the ensemble mean of all members,
        S^2   is the sample variance across ensemble members.

    Compared with the unexchangeable version:
        mu = a + b_1 X_1 + ... + b_m X_m

    this version estimates only one common coefficient b for all members.
    Parameters are estimated by minimizing mean CRPS over training data.
    """

    def __init__(self):
        self.fitted = False
        self.a_ = None
        self.b_ = None   # scalar coefficient for the exchangeable ensemble mean
        self.c_ = None
        self.d_ = None
        self.n_members_ = None

    @staticmethod
    def _phi(z):
        """Standard normal PDF"""
        return np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)

    @staticmethod
    def _Phi(z):
        """Standard normal CDF"""
        return 0.5 * (1.0 + erf(z / np.sqrt(2.0)))

    @staticmethod
    def _ensemble_mean(X):
        """
        X: shape (n_samples, n_members)
        return ensemble mean for each sample, shape (n_samples,)
        """
        return np.mean(X, axis=1)

    @staticmethod
    def _ensemble_variance(X):
        """
        X: shape (n_samples, n_members)
        return unbiased sample variance S^2 for each sample, shape (n_samples,)
        """
        if X.shape[1] < 2:
            raise ValueError("At least two ensemble members are required to compute sample variance.")
        return np.var(X, axis=1, ddof=1)

    def _unpack_params(self, theta):
        """
        theta = [a, b, gamma, delta]

        We enforce:
            c = exp(gamma) > 0
            d = exp(delta) > 0

        This avoids invalid variance during optimization.
        """
        a = theta[0]
        b = theta[1]
        gamma = theta[2]
        delta = theta[3]

        c = np.exp(gamma)
        d = np.exp(delta)
        return a, b, c, d

    def _crps_normal(self, y, mu, sigma):
        """
        Closed-form CRPS for normal distribution N(mu, sigma^2)

        CRPS(N(mu,sigma^2), y) =
            sigma * [ z*(2*Phi(z)-1) + 2*phi(z) - 1/sqrt(pi) ]

        where
            z = (y - mu) / sigma
        """
        sigma = np.maximum(sigma, 1e-8)
        z = (y - mu) / sigma
        return sigma * (
            z * (2.0 * self._Phi(z) - 1.0)
            + 2.0 * self._phi(z)
            - 1.0 / np.sqrt(np.pi)
        )

    def _objective(self, theta, X, y):
        """
        Mean CRPS objective function.
        """
        a, b, c, d = self._unpack_params(theta)

        X_bar = self._ensemble_mean(X)
        mu = a + b * X_bar

        S2 = self._ensemble_variance(X)
        var = c + d * S2
        var = np.maximum(var, 1e-8)
        sigma = np.sqrt(var)

        crps = self._crps_normal(y, mu, sigma)
        return np.mean(crps)

    def fit(self, X_train, y_train, theta0=None, maxiter=2000):
        """
        Fit exchangeable EMOS parameters using training data.

        Parameters
        ----------
        X_train : ndarray, shape (n_samples, n_members)
            Ensemble forecasts for training samples.
            All ensemble members are treated as exchangeable.
        y_train : ndarray, shape (n_samples,)
            Observations for training samples.
        theta0 : ndarray or None
            Optional initial values [a, b, log(c), log(d)].
        maxiter : int
            Maximum iterations for optimizer.

        Returns
        -------
        self
        """
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float)

        if X_train.ndim != 2:
            raise ValueError("X_train must be 2D: (n_samples, n_members)")
        if y_train.ndim != 1:
            raise ValueError("y_train must be 1D: (n_samples,)")
        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError("X_train and y_train must have same number of samples")
        if X_train.shape[1] < 2:
            raise ValueError("At least two ensemble members are required for exchangeable EMOS.")

        # remove invalid rows
        valid = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train)
        X = X_train[valid]
        y = y_train[valid]

        if len(y) == 0:
            raise ValueError("No valid training samples after removing NaNs/Infs.")

        n, m = X.shape

        # Initial values
        # A good starting point:
        #   mu approx = intercept + 1.0 * ensemble mean
        #   c, d small positive values
        if theta0 is None:
            ens_mean = X.mean(axis=1)
            a0 = np.mean(y - ens_mean)
            b0 = 1.0

            # Use rough variance scale from residuals
            resid0 = y - (a0 + b0 * ens_mean)
            c0 = max(np.var(resid0), 1e-3)
            d0 = 0.1

            theta0 = np.array([a0, b0, np.log(c0), np.log(d0)], dtype=float)
        else:
            theta0 = np.asarray(theta0, dtype=float)
            if theta0.shape != (4,):
                raise ValueError("For exchangeable EMOS, theta0 must be [a, b, log(c), log(d)] with shape (4,).")

        result = minimize(
            fun=self._objective,
            x0=theta0,
            args=(X, y),
            method="L-BFGS-B",
            options={"maxiter": maxiter}
        )

        if not result.success:
            print("Warning: optimization may not have fully converged.")
            print("Optimizer message:", result.message)

        a, b, c, d = self._unpack_params(result.x)

        self.a_ = a
        self.b_ = b
        self.c_ = c
        self.d_ = d
        self.n_members_ = m
        self.fitted = True
        self.optim_result_ = result

        return self

    def predict_params(self, X):
        """
        Predict EMOS distribution parameters for new samples.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_members)

        Returns
        -------
        mu : ndarray, shape (n_samples,)
        sigma : ndarray, shape (n_samples,)
        var : ndarray, shape (n_samples,)
        """
        if not self.fitted:
            raise RuntimeError("Model is not fitted yet.")

        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2D: (n_samples, n_members)")
        if X.shape[1] != self.n_members_:
            raise ValueError(
                f"X has {X.shape[1]} ensemble members, but the model was trained with {self.n_members_} members."
            )

        X_bar = self._ensemble_mean(X)
        mu = self.a_ + self.b_ * X_bar

        S2 = self._ensemble_variance(X)
        var = self.c_ + self.d_ * S2
        var = np.maximum(var, 1e-8)
        sigma = np.sqrt(var)
        return mu, sigma, var

    def predict_mean(self, X):
        """
        Return EMOS predictive mean.
        """
        mu, _, _ = self.predict_params(X)
        return mu

    def predict_distribution(self, X):
        """
        Return dict of predictive distribution parameters.
        """
        mu, sigma, var = self.predict_params(X)
        return {
            "mean": mu,
            "std": sigma,
            "var": var
        }

    def crps_score(self, X, y):
        """
        Compute mean CRPS on a given dataset.
        """
        y = np.asarray(y, dtype=float)
        mu, sigma, _ = self.predict_params(X)
        valid = np.isfinite(mu) & np.isfinite(sigma) & np.isfinite(y)
        if not np.any(valid):
            return np.nan
        crps = self._crps_normal(y[valid], mu[valid], sigma[valid])
        return np.mean(crps)


###################################
##### 测试集采样函数
###################################
def quantile_sampling(mu, sigma, n_members):
    """
    Generate equal-probability ensemble members from EMOS normal distribution.

    Parameters
    ----------
    mu : array, shape (n_samples,)
    sigma : array, shape (n_samples,)
    n_members : int

    Returns
    -------
    ens : ndarray, shape (n_samples, n_members)
    """
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    # 等概率分位
    p = (np.arange(1, n_members + 1)) / (n_members + 1)

    # 正态分位数
    z = norm.ppf(p)

    # broadcast
    ens = mu[:, None] + sigma[:, None] * z[None, :]
    return ens


def generate_ensemble(X_test, a, b, c, d, n_members):
    """
    Generate EMOS ensemble samples for exchangeable EMOS.

    Parameters
    ----------
    X_test : ndarray, shape (n_samples, n_raw_members)
        Raw ensemble forecasts.
    a, b, c, d : float
        Exchangeable EMOS parameters.
        Mean equation is mu = a + b * ensemble_mean.
    n_members : int
        Number of generated post-processed ensemble members.

    Returns
    -------
    emos_ens : ndarray, shape (n_samples, n_members)
    """
    X_test = np.asarray(X_test, dtype=float)
    if X_test.ndim != 2:
        raise ValueError("X_test must be 2D: (n_samples, n_members)")
    if X_test.shape[1] < 2:
        raise ValueError("At least two raw ensemble members are required to compute sample variance.")

    b = float(np.asarray(b))

    # 计算 EMOS mean：exchangeable 情况下只使用 ensemble mean
    X_bar = np.mean(X_test, axis=1)
    mu = a + b * X_bar

    # 计算 ensemble variance
    S2 = np.var(X_test, axis=1, ddof=1)

    # EMOS variance
    sigma2 = c + d * S2
    sigma = np.sqrt(np.maximum(sigma2, 1e-6))

    # 生成 ensemble 成员
    emos_ens = quantile_sampling(mu, sigma, n_members)
    return emos_ens









