#%%
import numpy as np
from scipy.optimize import minimize, OptimizeResult
from scipy.special import expit, logit


def _log1pexp(x):
    """
    Numerically stable log(1 + exp(x)).
    """
    return np.logaddexp(0.0, x)


def crps_cl0_logistic(y, mu, sigma):
    """
    CRPS for left-censored logistic distribution at zero.

    Let X ~ Logistic(mu, sigma), Y = max(0, X).

    Parameters
    ----------
    y : array-like, shape (n,)
        Observations, y >= 0.
    mu : array-like, shape (n,)
        Location parameter.
    sigma : array-like, shape (n,)
        Scale parameter, sigma > 0.

    Returns
    -------
    crps : np.ndarray, shape (n,)
    """

    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    y = np.maximum(y, 0.0)
    sigma = np.maximum(sigma, 1e-6)

    a = -mu / sigma
    b = (y - mu) / sigma

    crps = sigma * (
        2.0 * _log1pexp(b)
        - b
        - 1.0
        - _log1pexp(a)
        + expit(a)
    )

    return crps


def qcl0_logistic(q, mu, sigma):
    """
    Quantile function of left-censored logistic distribution at zero.

    Parameters
    ----------
    q : np.ndarray, shape (n, nens)
        Quantile levels in (0, 1).
    mu : np.ndarray, shape (n,)
        Location parameter.
    sigma : np.ndarray, shape (n,)
        Scale parameter.

    Returns
    -------
    out : np.ndarray, shape (n, nens)
        Quantiles on original scale.
    """

    q = np.asarray(q, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    q = np.clip(q, 1e-10, 1.0 - 1e-10)
    sigma = np.maximum(sigma, 1e-6)

    mu2 = mu[:, None]
    sigma2 = sigma[:, None]

    p_zero = expit(-mu2 / sigma2)

    x = mu2 + sigma2 * logit(q)

    out = np.where(q <= p_zero, 0.0, x)
    out = np.maximum(out, 0.0)

    return out


def mean_cl0_logistic(mu, sigma):
    """
    Mean of Y = max(0, X), where X ~ Logistic(mu, sigma).
    """

    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    sigma = np.maximum(sigma, 1e-6)

    return sigma * _log1pexp(mu / sigma)


class EMOSCL0:
    """
    Exchangeable CL0-EMOS for solar radiation.

    Distribution:
        Y ~ CL0-Logistic(mu, sigma)

    Model:
        mu    = a + b * ens_mean + nu * p_zero
        sigma = c + d * ens_spread

    where:
        ens_mean   = ensemble mean
        ens_spread = ensemble variance by default
        p_zero     = fraction of ensemble members equal to zero

    Notes
    -----
    - Designed for srad on original scale, e.g. W m-2.
    - Forecast members are treated as exchangeable.
    - No seasonal terms.
    - No clear-sky index.
    """

    def __init__(
        self,
        zero_threshold=1e-6,
        spread_link="variance",
        use_pzero=True,
        min_train=30,
        maxiter=1000,
        eps=1e-6,
    ):
        """
        Parameters
        ----------
        zero_threshold : float
            Values <= zero_threshold are regarded as zero.
        spread_link : {"variance", "std"}
            Use ensemble variance or standard deviation as spread predictor.
        use_pzero : bool
            Whether to include p_zero in the location model.
        min_train : int
            Minimum number of valid training samples.
        maxiter : int
            Maximum optimizer iterations.
        eps : float
            Numerical lower bound.
        """

        self.zero_threshold = zero_threshold
        self.spread_link = spread_link
        self.use_pzero = use_pzero
        self.min_train = min_train
        self.maxiter = maxiter
        self.eps = eps

        self.a_ = np.nan
        self.b_ = np.nan
        self.nu_ = np.nan
        self.c_ = np.nan
        self.d_ = np.nan

        self.optim_result_ = None
        self.ntrain_ = 0
        self.success_ = False

    def _failure_result(self, message):
        """
        Create a scipy-like OptimizeResult for failed fitting.
        This allows using emos.optim_result_.fun safely.
        """

        return OptimizeResult(
            x=np.full(5, np.nan),
            fun=np.nan,
            success=False,
            message=message,
        )

    def _check_input(self, fcst, obs):
        fcst = np.asarray(fcst, dtype=float)
        obs = np.asarray(obs, dtype=float)

        if fcst.ndim != 2:
            raise ValueError("fcst must be a 2D array with shape (n, m).")

        if obs.ndim != 1:
            raise ValueError("obs must be a 1D array with shape (n,).")

        if fcst.shape[0] != obs.shape[0]:
            raise ValueError(
                f"fcst and obs have inconsistent sample sizes: "
                f"{fcst.shape[0]} vs {obs.shape[0]}"
            )

        return fcst, obs

    def _make_features(self, fcst):
        """
        Construct exchangeable ensemble features.

        Parameters
        ----------
        fcst : np.ndarray, shape (n, m)

        Returns
        -------
        ens_mean : np.ndarray, shape (n,)
        ens_spread : np.ndarray, shape (n,)
        p_zero : np.ndarray, shape (n,)
        """

        fcst = np.asarray(fcst, dtype=float)

        # srad should be non-negative
        fcst = np.maximum(fcst, 0.0)

        ens_mean = np.mean(fcst, axis=1)

        if fcst.shape[1] > 1:
            ens_var = np.var(fcst, axis=1, ddof=1)
        else:
            ens_var = np.zeros(fcst.shape[0], dtype=float)

        ens_var = np.maximum(ens_var, 0.0)

        if self.spread_link == "variance":
            ens_spread = ens_var
        elif self.spread_link == "std":
            ens_spread = np.sqrt(ens_var)
        else:
            raise ValueError("spread_link must be 'variance' or 'std'.")

        p_zero = np.mean(fcst <= self.zero_threshold, axis=1)

        return ens_mean, ens_spread, p_zero

    def fit(self, fcst, obs):
        """
        Fit exchangeable CL0-EMOS.

        Parameters
        ----------
        fcst : np.ndarray, shape (n, m)
            Ensemble forecasts.
        obs : np.ndarray, shape (n,)
            Observations.

        Returns
        -------
        self
        """

        fcst, obs = self._check_input(fcst, obs)

        valid = (
            np.all(np.isfinite(fcst), axis=1)
            & np.isfinite(obs)
        )

        fcst = fcst[valid]
        obs = obs[valid]

        fcst = np.maximum(fcst, 0.0)
        obs = np.maximum(obs, 0.0)

        if len(obs) < self.min_train:
            self.optim_result_ = self._failure_result("Not enough valid samples.")
            self.ntrain_ = len(obs)
            self.success_ = False
            return self

        ens_mean, ens_spread, p_zero = self._make_features(fcst)

        valid2 = (
            np.isfinite(ens_mean)
            & np.isfinite(ens_spread)
            & np.isfinite(p_zero)
            & np.isfinite(obs)
        )

        ens_mean = ens_mean[valid2]
        ens_spread = ens_spread[valid2]
        p_zero = p_zero[valid2]
        obs = obs[valid2]

        if len(obs) < self.min_train:
            self.optim_result_ = self._failure_result("Not enough valid samples after feature construction.")
            self.ntrain_ = len(obs)
            self.success_ = False
            return self

        self.ntrain_ = len(obs)

        # -----------------------------
        # Initial values for mu equation
        # -----------------------------
        if self.use_pzero:
            X = np.vstack([
                np.ones_like(ens_mean),
                ens_mean,
                p_zero,
            ]).T
        else:
            X = np.vstack([
                np.ones_like(ens_mean),
                ens_mean,
            ]).T

        try:
            beta, *_ = np.linalg.lstsq(X, obs, rcond=None)
            a_init = float(beta[0])
            b_init = float(max(beta[1], 1e-6))

            if self.use_pzero:
                nu_init = float(beta[2])
            else:
                nu_init = 0.0

        except Exception:
            a_init = float(np.mean(obs) * 0.1)
            b_init = 1.0
            nu_init = 0.0

        mu_init = a_init + b_init * ens_mean + nu_init * p_zero
        resid = obs - mu_init

        c_init = max(float(np.std(resid)), 1.0)

        if np.max(ens_spread) > 0:
            d_init = c_init / (np.max(ens_spread) + self.eps)
        else:
            d_init = 1e-6

        # theta:
        # theta[0] = a
        # theta[1] = log(b), b > 0
        # theta[2] = nu
        # theta[3] = log(c), c > 0
        # theta[4] = log(d), d > 0

        theta0 = np.array([
            a_init,
            np.log(max(b_init, self.eps)),
            nu_init,
            np.log(max(c_init, self.eps)),
            np.log(max(d_init, self.eps)),
        ], dtype=float)

        def objective(theta):
            a = theta[0]
            b = np.exp(theta[1])

            if self.use_pzero:
                nu = theta[2]
            else:
                nu = 0.0

            c = np.exp(theta[3])
            d = np.exp(theta[4])

            mu = a + b * ens_mean + nu * p_zero
            sigma = c + d * ens_spread
            sigma = np.maximum(sigma, self.eps)

            crps = crps_cl0_logistic(obs, mu, sigma)

            if not np.all(np.isfinite(crps)):
                return 1e20

            return float(np.mean(crps))

        res = minimize(
            objective,
            theta0,
            method="L-BFGS-B",
            options={"maxiter": self.maxiter}
        )

        theta = res.x

        self.a_ = float(theta[0])
        self.b_ = float(np.exp(theta[1]))

        if self.use_pzero:
            self.nu_ = float(theta[2])
        else:
            self.nu_ = 0.0

        self.c_ = float(np.exp(theta[3]))
        self.d_ = float(np.exp(theta[4]))

        self.optim_result_ = res
        self.success_ = bool(res.success)

        return self

    def predict_params(self, fcst):
        """
        Predict CL0-Logistic parameters.

        Parameters
        ----------
        fcst : np.ndarray, shape (n, m)

        Returns
        -------
        mu : np.ndarray, shape (n,)
        sigma : np.ndarray, shape (n,)
        """

        fcst = np.asarray(fcst, dtype=float)

        if fcst.ndim != 2:
            raise ValueError("fcst must be a 2D array with shape (n, m).")

        ens_mean, ens_spread, p_zero = self._make_features(fcst)

        mu = self.a_ + self.b_ * ens_mean + self.nu_ * p_zero
        sigma = self.c_ + self.d_ * ens_spread
        sigma = np.maximum(sigma, self.eps)

        return mu, sigma

    def predict_mean(self, fcst):
        """
        Predict the mean of the CL0-Logistic distribution.

        Parameters
        ----------
        fcst : np.ndarray, shape (n, m)

        Returns
        -------
        pred_mean : np.ndarray, shape (n,)
        """

        mu, sigma = self.predict_params(fcst)

        return mean_cl0_logistic(mu, sigma)

    def sample(self, fcst, nens=100, quantile_method="midpoint"):
        """
        Generate postprocessed ensemble members using fixed percentiles.

        Parameters
        ----------
        fcst : np.ndarray, shape (n, m)
            Raw ensemble forecasts.
        nens : int
            Number of postprocessed ensemble members.
        quantile_method : {"midpoint", "endpoint"}
            "midpoint":
                q = 0.005, 0.015, ..., 0.995 for nens=100.
            "endpoint":
                q = 1/(nens+1), ..., nens/(nens+1).

        Returns
        -------
        samples : np.ndarray, shape (n, nens)
        """

        mu, sigma = self.predict_params(fcst)

        if quantile_method == "midpoint":
            q_1d = (np.arange(1, nens + 1) - 0.5) / nens
        elif quantile_method == "endpoint":
            q_1d = np.arange(1, nens + 1) / (nens + 1)
        else:
            raise ValueError("quantile_method must be 'midpoint' or 'endpoint'.")

        q = np.tile(q_1d[None, :], (len(mu), 1))

        samples = qcl0_logistic(q, mu, sigma)

        return samples

    def score(self, fcst, obs):
        """
        Compute mean CRPS for given forecasts and observations.

        Parameters
        ----------
        fcst : np.ndarray, shape (n, m)
        obs : np.ndarray, shape (n,)

        Returns
        -------
        mean_crps : float
        """

        fcst, obs = self._check_input(fcst, obs)

        valid = (
            np.all(np.isfinite(fcst), axis=1)
            & np.isfinite(obs)
        )

        fcst = fcst[valid]
        obs = obs[valid]

        obs = np.maximum(obs, 0.0)

        mu, sigma = self.predict_params(fcst)

        crps = crps_cl0_logistic(obs, mu, sigma)

        return float(np.mean(crps))



        