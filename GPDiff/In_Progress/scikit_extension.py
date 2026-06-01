import numpy as np
from dataclasses import dataclass
from typing import Optional, Callable, Tuple, Union

from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_X_y, check_array
from sklearn.gaussian_process.kernels import Kernel
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import fmin_l_bfgs_b


ArrayLike = Union[np.ndarray]

class FullCovGaussianProcessRegressor(BaseEstimator, RegressorMixin):

    def __init__(
        self,
        kernel: Kernel,
        noise_cov: Optional[Union[np.ndarray, Callable[[np.ndarray], np.ndarray]]] = None,
        optimizer: Union[str, Callable] = "fmin_l_bfgs_b",
        n_restarts_optimizer: int = 0,
        normalize_y: bool = False,
        random_state: Optional[int] = None,
        jitter: float = 1e-10,
    ):
        self.kernel = kernel
        self.noise_cov = noise_cov
        self.optimizer = optimizer
        self.n_restarts_optimizer = n_restarts_optimizer
        self.normalize_y = normalize_y
        self.random_state = random_state
        self.jitter = jitter

    # --------- Utilities ---------
    def _build_noise_cov(self, X: np.ndarray) -> np.ndarray:
        if self.noise_cov is None:
            return np.zeros((X.shape[0], X.shape[0]), dtype=float)
        if callable(self.noise_cov):
            S = np.asarray(self.noise_cov(X), dtype=float)
        else:
            S = np.asarray(self.noise_cov, dtype=float)
        if S.shape != (X.shape[0], X.shape[0]):
            raise ValueError(f"noise_cov shape {S.shape} != ({X.shape[0]}, {X.shape[0]})")
        S = 0.5 * (S + S.T)
        return S

    def _solve(self, L: np.ndarray, y: np.ndarray) -> np.ndarray:
        return cho_solve((L, True), y)

    def _obj_func_factory(self, X: np.ndarray, y: np.ndarray):
        def obj_func(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            k = self.kernel.clone_with_theta(theta)
            K = k(X)
            S = self._build_noise_cov(X)
            K_yy = K + S + self.jitter * np.eye(X.shape[0])
            try:
                L = cho_factor(K_yy, lower=True, check_finite=False)
            except np.linalg.LinAlgError:

                return 1e25, np.zeros_like(theta)

            alpha = cho_solve(L, y, check_finite=False)
            logdet = 2.0 * np.sum(np.log(np.diag(L[0])))
            lml = -0.5 * np.dot(y, alpha) - 0.5 * logdet - 0.5 * X.shape[0] * np.log(2.0 * np.pi)
            return -lml, np.zeros_like(theta)

        return obj_func

    # --------- API ---------
    def fit(self, X: ArrayLike, y: ArrayLike):
        X, y = check_X_y(X, y, multi_output=False, y_numeric=True, ensure_2d=True)
        y = y.astype(float, copy=False)

        self.X_train_ = X
        if self.normalize_y:
            self.y_mean_ = float(np.mean(y))
            y0 = y - self.y_mean_
        else:
            self.y_mean_ = 0.0
            y0 = y

        rng = np.random.RandomState(self.random_state)
        initial_theta = self.kernel.theta
        bounds = self.kernel.bounds

        best_theta = initial_theta
        best_obj = np.inf

        thetas = [initial_theta]
        for _ in range(self.n_restarts_optimizer):
            jitter_theta = initial_theta + 0.1 * rng.normal(size=initial_theta.shape)
            theta_proj = np.clip(jitter_theta, bounds[:, 0], bounds[:, 1])
            thetas.append(theta_proj)

        obj_func = self._obj_func_factory(X, y0)

        for theta0 in thetas:
            if isinstance(self.optimizer, str):
                if self.optimizer != "fmin_l_bfgs_b":
                    raise ValueError("Only 'fmin_l_bfgs_b' string optimizer is supported.")
                theta_opt, obj_val, _ = fmin_l_bfgs_b(
                    func=lambda th: obj_func(th)[0],
                    x0=theta0,
                    bounds=bounds,
                    approx_grad=True,
                    maxiter=200,
                )
            else:
                theta_opt, obj_val = self.optimizer(obj_func, theta0, bounds)

            if obj_val < best_obj:
                best_obj = obj_val
                best_theta = theta_opt

        self.kernel_ = self.kernel.clone_with_theta(best_theta)
        K = self.kernel_(X)
        S = self._build_noise_cov(X)
        K_yy = K + S + self.jitter * np.eye(X.shape[0])

        self.L_ = cho_factor(K_yy, lower=True, check_finite=False)
        self.alpha_ = cho_solve(self.L_, y0, check_finite=False)

        logdet = 2.0 * np.sum(np.log(np.diag(self.L_[0])))
        lml = -0.5 * np.dot(y0, self.alpha_) - 0.5 * logdet - 0.5 * X.shape[0] * np.log(2.0 * np.pi)
        self.log_marginal_likelihood_value_ = float(lml)
        return self

    def predict(self, X: ArrayLike, return_std: bool = False, return_cov: bool = False):
        if return_std and return_cov:
            raise ValueError("Only one of return_std or return_cov can be True.")

        X = check_array(X, ensure_2d=True)
        K_trans = self.kernel_(X, self.X_train_)

        y_mean = K_trans @ self.alpha_ + self.y_mean_

        if not (return_std or return_cov):
            return y_mean

        v = solve_triangular(self.L_[0], K_trans.T, lower=True, check_finite=False)
        K_xx = self.kernel_(X, X)

        cov = K_xx - v.T @ v
        cov = 0.5 * (cov + cov.T)
        if return_cov:
            return y_mean, cov
        else:
            std = np.sqrt(np.clip(np.diag(cov), 0.0, np.inf))
            return y_mean, std

    def log_marginal_likelihood(self, theta: Optional[np.ndarray] = None) -> float:

        if theta is None:
            return self.log_marginal_likelihood_value_

        k = self.kernel.clone_with_theta(theta)
        X = self.X_train_
        y0 = (self.y_train_ - self.y_mean_) if hasattr(self, "y_train_") else None
        if y0 is None:
            raise RuntimeError("Call fit() before evaluating log_marginal_likelihood at custom theta.")
        K = k(X)
        S = self._build_noise_cov(X)
        K_yy = K + S + self.jitter * np.eye(X.shape[0])
        L = cho_factor(K_yy, lower=True, check_finite=False)
        alpha = cho_solve(L, y0, check_finite=False)
        logdet = 2.0 * np.sum(np.log(np.diag(L[0])))
        lml = -0.5 * np.dot(y0, alpha) - 0.5 * logdet - 0.5 * X.shape[0] * np.log(2.0*np.pi)
        return float(lml)
