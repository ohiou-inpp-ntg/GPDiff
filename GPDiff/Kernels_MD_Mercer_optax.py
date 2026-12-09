"""Import JAX"""

from GPDiff.ParamsSet import *
from GPDiff.Priors import *

"""Import JAX"""

import math
import numpy as np
import scipy.special as sc

import jax.numpy as jnp
import jax
from jax import config
"""For 64 bit calculation"""

config.update("jax_enable_x64", True)

from jax import grad, jit, vmap
from jax import value_and_grad
from jax import random
from jax.scipy.optimize import minimize
from jax.scipy.special import gammaln
from jax.scipy.linalg import cho_factor, cho_solve
from jax import custom_jvp
from jax import ShapeDtypeStruct, lax
from functools import partial
from jax import ffi as jffi
import kv_ffi
import optax

from sympy import Derivative, Tuple, symbols, sympify
from sympy import lambdify

from typing import Tuple
from operator import index

jffi.register_ffi_target("kv_f32", kv_ffi.kv_f32_cpu(), platform="cpu")
jffi.register_ffi_target("kv_f64", kv_ffi.kv_f64_cpu(), platform="cpu")

def make_kv_any(nu: float):
    """Function for Matern kernel"""
    nu = float(nu)
    nu_call = float(abs(nu))

    def _ffi_kv_scalar(z):
        out_spec = jax.ShapeDtypeStruct((), z.dtype)
        if z.dtype == jnp.float64:
            target = "kv_f64"
        elif z.dtype == jnp.float32:
            target = "kv_f32"
        else:
            raise TypeError("kv: only float32/float64 are supported")
        call = jax.ffi.ffi_call(target, out_spec, vmap_method="broadcast_all")
        return call(z, nu=nu_call)

    @custom_jvp
    def kv_z(z):
        z = jnp.asarray(z).reshape()
        return _ffi_kv_scalar(z)

    @kv_z.defjvp
    def _kv_z_jvp(primals, tangents):
        (z,), (dz,) = primals, tangents
        dz = jnp.zeros_like(z) if dz is None else dz
        z  = jnp.asarray(z).reshape()

        y   = kv_z(z)
        Km1 = make_kv_any(nu - 1.0)(z)
        Kp1 = make_kv_any(nu + 1.0)(z)
        dy_dz = -0.5 * (Km1 + Kp1)

        return y, dy_dz * dz

    return kv_z

def make_Snu_any(nu: float, kv_factory):
    """Function for Matern kernel"""
    nu = float(nu)
    nu_call = float(abs(nu))

    kv_nu   = kv_factory(nu_call)
    kv_num1 = kv_factory(nu_call - 1.0)

    @custom_jvp
    def S_nu(z):
        z = jnp.asarray(z).reshape()
        return jnp.exp(nu * jnp.log(z)) * kv_nu(z)

    @S_nu.defjvp
    def _S_nu_jvp(primals, tangents):
        (z,), (dz,) = primals, tangents
        dz = jnp.zeros_like(z) if dz is None else dz
        z  = jnp.asarray(z).reshape()

        y = S_nu(z)
        ydot = - jnp.exp(nu * jnp.log(z)) * kv_num1(z) * dz
        return y, ydot

    return S_nu

def _is_half_integer_py(nu: float, atol: float = 1e-12) -> bool:
    """Function for Matern kernel"""   
    two = 2.0 * float(nu)
    nearest = round(two)
    
    return (math.isclose(two, nearest, rel_tol=0.0, abs_tol=atol) and nearest % 2 != 0)

class Kernel:
    
    """The General kernels
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model. 
    """
    
    _Kernel_n : jnp.int64
    _n: jnp.int64
    
    """Getters and Setters for the instance variables"""
    
    @property
    def Kernel_n(self):
        return self._Kernel_n
    
    @Kernel_n.setter
    def Kernel_n(self, Kernel_n_value):
        self._Kernel_n = Kernel_n_value
        
    @property
    def n(self):
        return self._n
    
    @n.setter
    def n(self, n_value):
        self._n = n_value
    
    def __init__(self):
        """Initialization with given paramters"""
        return
    
    @partial(jit, static_argnames=['self'])
    def kernel_sameX(self, params : PyTreeNode, X : jnp.ndarray):
        """Calculate kernel for same X"""
        return vmap(lambda x: vmap(lambda y: self.covfn_train(params, x, y))(X))(X)
    
    @partial(jit, static_argnames=['self'])
    def kernel_sameX_test(self, params : PyTreeNode, X : jnp.ndarray):
        """Calculate kernel for same X, except white noise kernel"""
        return vmap(lambda x: vmap(lambda y: self.covfn(params, *(tuple(x) + tuple(y))))(X))(X)

    @partial(jit, static_argnames=['self'])
    def kernel_diffX(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray):
        """Calculate kernel for X and Xstar"""
        return vmap(lambda x: vmap(lambda y: self.covfn(params, *(tuple(x) + tuple(y))))(Xstar))(X)
    
    """
    
    @partial(jax.jit, static_argnames=['self'])
    def kernel_diffX_row(self, params: PyTreeNode, X: jnp.ndarray, Xstar: jnp.ndarray):

        def row_kernel(x):
            Ns = Xstar.shape[0]

            sample = self.covfn_train(params, x, Xstar[0])
            out = jnp.zeros((Ns,) + sample.shape, dtype=sample.dtype)

            def body(j, acc):
                yj = Xstar[j]
                val = self.covfn_train(params, x, yj)
                return acc.at[j].set(val)

            return lax.fori_loop(0, Ns, body, out)

        return vmap(row_kernel)(X)
    """
    
    @partial(jax.jit, static_argnames=['self'])
    def _make_col_no_vmap(self, params, X, y):
        """Calculate kernel without using vmap for single column"""
        N = X.shape[0]
        col0 = jnp.zeros((N,), dtype=X.dtype)

        def body(i, col):
            xi = lax.dynamic_index_in_dim(X, i, axis=0, keepdims=False)
            val = self.covfn_train(params, xi, y)   # scalar
            return col.at[i].set(val)

        return lax.fori_loop(0, N, body, col0)

    @partial(jax.jit, static_argnames=['self'])
    def kernel_sameX_no_vmap(self, params, X):
        """Calculate kernel for same X without using vmap"""
        N = X.shape[0]
        K0 = jnp.zeros((N, N), dtype=X.dtype)

        def body(j, K):
            y = lax.dynamic_index_in_dim(X, j, axis=0, keepdims=False)
            col = self._make_col_no_vmap(params, X, y)  # (N,)
            return K.at[:, j].set(col)

        return lax.fori_loop(0, N, body, K0)    
    
    @partial(jax.jit, static_argnames=['self'])
    def kernel_diffX_no_vmap(self, params, X, Xstar):
        """Calculate kernel for X and Xstar without using vmap"""
        N = X.shape[0]
        M = Xstar.shape[0]
        K0 = jnp.zeros((N, M), dtype=X.dtype)

        def body(j, K):
            y = lax.dynamic_index_in_dim(Xstar, j, axis=0, keepdims=False)
            col = self._make_col_no_vmap(params, X, y)  # (N,)
            return K.at[:, j].set(col)

        return lax.fori_loop(0, M, body, K0)   
    
class FixedNoiseRBFKernel(Kernel):
    
    """The Fixed Noise RBF Kernel
    
    
    """
    
    """State instance variables
    
    variables:
    :var prior_lambda: List[Prior_Info] -- The list of priors for the lengthscales of the kernel, where the i-th element is the prior for the lengthscale of the i-th dimension.
    :var prior_sigma: Prior_Info -- The prior for the signal variance of the kernel.
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    :var sigma_kernel: Kernel -- A GP kernel modeling σ(x)
    :var sigma_params: Params -- The frozen parameters for sigma_kernel
    :var sigma_epsilon: jnp.float64 -- The constant for numerical instability for sigma_kernel -- 
    :var x_array: jnp.ndarray -- The input for fixed noise - x
    :var y_noise: jnp.ndarray -- The input for fixed noise - Delta y
    :var cov_noise: jnp.ndarray -- The input for fixed noise - covariance matrix for Delta y
    :var Ks: jnp.ndarray -- The covariance matrix for the sigma kernel
    :var epsilon_M: jnp.ndarray -- The numerical instability matrix for the sigma kernel
    :var L: jnp.ndarray -- The Cholesky decomposition for the sigma kernel
    :var alpha: jnp.ndarray -- The solution to the linear system for the sigma kernel
    """
    
    prior_lambda : List[Prior_Info]
    prior_sigma : Prior_Info
    sigma_kernel : Kernel
    sigma_params : Params
    sigma_epsilon : jnp.float64
    x_array : jnp.ndarray
    y_noise : jnp.ndarray
    cov_noise : jnp.ndarray
    Ks : jnp.ndarray
    epsilon_M : jnp.ndarray
    L : jnp.ndarray
    alpha : jnp.ndarray
        
    def __init__(self, n, prior_lambda : List[Prior_Info], prior_sigma : Prior_Info, sigma_gp_kernel: Kernel, sigma_gp_params: Params, sigma_epsilon: jnp.float64, X: jnp.ndarray, y_noise: jnp.ndarray, cov_noise: jnp.ndarray):
        
        self._Kernel_n = 1
        self._n = n
        self.prior_lambda = prior_lambda
        self.prior_sigma = prior_sigma
        self.sigma_kernel = sigma_gp_kernel
        self.sigma_params = sigma_gp_params
        self.sigma_epsilon = sigma_epsilon
        self.x_array = jnp.array(X, jnp.float64)
        self.y_noise = jnp.array(y_noise, jnp.float64)
        self.cov_noise = jnp.array(cov_noise, jnp.float64)
        
        self.Ks = jnp.squeeze(self.sigma_kernel.kernel_sameX_test(self.sigma_params, self.x_array)).block_until_ready()
        self.epsilon_M = self.sigma_epsilon * jnp.eye(self.cov_noise.shape[0])
        self.L = jnp.linalg.cholesky(self.Ks + self.cov_noise + self.epsilon_M).block_until_ready()
        self.alpha = jnp.linalg.solve(self.L.T, jnp.linalg.solve(self.L, (self.y_noise))).block_until_ready()
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        diff = x1 - y1
        
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)
        
        sigma = jnp.exp(params.logsigma)
        sigma2 = sigma * sigma
        
        sigmax, sigmay  = self.predict_sigma_train(x1, y1)
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        
        return sigma2 * sigmax * sigmay * jnp.squeeze(jnp.exp(sqdist))
        
    @partial(jit, static_argnames=["self"])
    def predict_sigma_train(self, x1: jnp.ndarray, y1: jnp.ndarray) -> Tuple[float, ...]:
        """Use GP prediction mean of sigma_model to get σ(x1), σ(x2) for training purpose"""
        Xstar = jnp.stack([x1, y1])  # shape: (2, d)
    
        # Compute predictive mean
        Kstar = self.sigma_kernel.kernel_diffX(self.sigma_params, self.x_array, Xstar)  # shape: (N, 2)
        Kstars = jnp.squeeze(Kstar)

        sigma = jnp.dot(Kstars.T, self.alpha)  # shape: (2,)
        return sigma[0], sigma[1]
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
        sum_p += jnp.sum(jnp.log(self.prior_sigma.Prior_Possibility(sigma)))
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter, but with the log of the parameters"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
            sum_p += params.loglamb[i]
        sum_p += jnp.sum(jnp.log(self.prior_sigma.Prior_Possibility(sigma)))
        sum_p += params.logsigma
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the prior"""
        
        keys = jax.random.split(key, len(self.prior_lambda) + 1)
        
        p = []
        
        for i in range(len(self.prior_lambda)):
            p.append(jnp.log(self.prior_lambda[i].Prior_Gen(keys[i], shape)))
            
        p.append(jnp.log(self.prior_sigma.Prior_Gen(keys[len(self.prior_lambda)], shape)))
        
        p0 = np.array(p[0])
        for i in range(1, len(p)):
            p0 = np.concatenate((p0, p[i]), axis=1)
        
        return p0
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : Params, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose"""
        diff = jnp.stack(xy[0 : self._n]) - jnp.stack(xy[self._n : ])
        
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)

        sigma = jnp.exp(params.logsigma)
        sigma2 = sigma * sigma
        
        sigmax, sigmay = self.predict_sigma(*xy)
        
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        return jnp.squeeze(sigma2 * sigmax * sigmay * jnp.exp(sqdist))
    
    @partial(jit, static_argnames=["self"])
    def predict_sigma(self, *xy) -> Tuple[float, ...]:
        """Use GP prediction mean of sigma_model to get σ(x1), σ(x2) for test and automatic differentiation purpose"""
        x1 = jnp.stack(xy[:self._n])
        x2 = jnp.stack(xy[self._n:])
        Xstar = jnp.stack([x1, x2])  # shape: (2, d)

        # Compute predictive mean
        Kstar = self.sigma_kernel.kernel_diffX(self.sigma_params, self.x_array, Xstar)  # shape: (N, 2)
        Kstars = jnp.squeeze(Kstar)

        sigma = jnp.dot(Kstars.T, self.alpha)  # shape: (2,)
        return sigma[0], sigma[1]
    
class FixedNoiseRBFKernel_nD_multi(FixedNoiseRBFKernel):
    """The automatic differentiation support for Fixed Noise RBF Kernel
    
    
    """
        
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for X and Xstar with derivatives for the second variable"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for X and Xstar with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)    

class FixedNoiseKernel_cov(Kernel):
    
    """The Fixed Noise Kernel for covariance matrix
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    :var sigma_kernel: Kernel -- A GP kernel modeling σ(x)
    :var sigma_params: Params -- The frozen parameters for sigma_kernel
    :var sigma_epsilon: jnp.float64 -- The constant for numerical instability for sigma_kernel -- 
    :var x_array: jnp.ndarray -- The input for fixed noise - x
    :var y_noise: jnp.ndarray -- The input for fixed noise - Delta y
    :var cov_noise: jnp.ndarray -- The input for fixed noise - covariance matrix for Delta y
    :var const : jnp.float64 -- The constant for the mean function of the sigma GP
    :var Ks : jnp.ndarray -- The covariance matrix for the sigma kernel
    :var epsilon_M : jnp.ndarray -- The numerical instability matrix for the sigma kernel
    :var L : jnp.ndarray -- The Cholesky decomposition for the sigma kernel
    :var alpha : jnp.ndarray -- The solution to the linear system for the sigma kernel
    """
    
    sigma_kernel : Kernel
    sigma_params : Params
    sigma_epsilon : jnp.float64
    params_lambda : jnp.ndarray
    x_array : jnp.ndarray
    y_noise : jnp.ndarray
    cov_noise : jnp.ndarray
    const : jnp.float64
    Ks : jnp.ndarray
    epsilon_M : jnp.ndarray
    L : jnp.ndarray
    alpha : jnp.ndarray
        
    def __init__(self, n, sigma_gp_kernel: Kernel, sigma_gp_params: Params, sigma_epsilon: jnp.float64, params_lambda : jnp.ndarray, X: jnp.ndarray, y_noise: jnp.ndarray, cov_noise: jnp.ndarray, const: jnp.float64):
        
        self._Kernel_n = 1
        self._n = n
        self.sigma_kernel = sigma_gp_kernel
        self.sigma_params = sigma_gp_params
        self.sigma_epsilon = sigma_epsilon
        self.params_lambda = params_lambda
        self.x_array = jnp.array(X, jnp.float64)
        self.y_noise = jnp.array(y_noise, jnp.float64)
        self.cov_noise = jnp.array(cov_noise, jnp.float64)
        self.const = const
        
        self.Ks = jnp.squeeze(self.sigma_kernel.kernel_sameX_test(self.sigma_params, self.x_array)).block_until_ready()
        self.epsilon_M = self.sigma_epsilon * jnp.eye(self.cov_noise.shape[0])
        self.L = jnp.linalg.cholesky(self.Ks + self.cov_noise + self.epsilon_M).block_until_ready()
        self.alpha = jnp.linalg.solve(self.L.T, jnp.linalg.solve(self.L, (self.y_noise - self.const))).block_until_ready()
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        diff = x1 - y1
        
        sigmax, sigmay  = self.predict_sigma_train(x1, y1)
        lamb2inv = 1.0 / (self.params_lambda * self.params_lambda)
        
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        
        return sigmax * sigmay * jnp.squeeze(jnp.exp(sqdist))
    
    @partial(jit, static_argnames=["self"])
    def predict_sigma_train(self, x1: jnp.ndarray, y1: jnp.ndarray) -> Tuple[float, ...]:
        """Use GP prediction mean of sigma_model to get σ(x1), σ(x2) for training purpose"""
        Xstar = jnp.stack([x1, y1])  # shape: (2, d)

        # Compute predictive mean
        Kstar = self.sigma_kernel.kernel_diffX(self.sigma_params, self.x_array, Xstar)  # shape: (N, 2)
        Kstars = jnp.squeeze(Kstar)

        sigma = jnp.dot(Kstars.T, self.alpha) + self.const  # shape: (2,)
        return sigma[0], sigma[1]
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter"""
        
        return None
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter, but with the log of the parameters"""
        
        return None
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the prior"""
        
        return None    

    @partial(jit, static_argnames=['self'])
    def covfn(self, params, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose"""
        diff = jnp.stack(xy[0 : self._n]) - jnp.stack(xy[self._n : ])
        
        sigmax, sigmay = self.predict_sigma(*xy)
        lamb2inv = 1.0 / (self.params_lambda * self.params_lambda)
        
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        
        return sigmax * sigmay * jnp.squeeze(jnp.exp(sqdist))
    
    @partial(jit, static_argnames=["self"])
    def predict_sigma(self, *xy) -> Tuple[float, ...]:
        """Use GP prediction mean of sigma_model to get σ(x1), σ(x2) for test and automatic differentiation purpose"""
        x1 = jnp.stack(xy[:self._n])
        x2 = jnp.stack(xy[self._n:])
        Xstar = jnp.stack([x1, x2])  # shape: (2, d)

        # Compute predictive mean
        Kstar = self.sigma_kernel.kernel_diffX(self.sigma_params, self.x_array, Xstar)  # shape: (N, 2)
        Kstars = jnp.squeeze(Kstar)

        sigma = jnp.dot(Kstars.T, self.alpha) + self.const  # shape: (2,)
        return sigma[0], sigma[1]
    
class FixedNoiseKernel_cov_nD_multi(FixedNoiseKernel_cov):   
    """The automatic differentiation support for Fixed Noise Kernel for covariance matrix
    
    
    """

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)
    
    def kernel_sameX_derivative(self, params: Params, X: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_sameX_row_jit(params, X, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_sameX_row_jit(self, params, X, orderm_row):
        """Calculate one block row of the kernel for same X with derivatives for the first and second variable"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(X))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

    def kernel_diffX_derivative_1(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, order: jnp.ndarray):
        """Calculate kernel for X and Xstar with derivatives for the first variable by jitting row by row"""
        rows = []
        for i in range(len(order)):
            z = self._compute_diffX_1_block_jit(params, X, Xstar, order[i])
            rows.append(z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'order_i'])
    def _compute_diffX_1_block_jit(self, params, X, Xstar, order_i):
        """Calculate one block row of the kernel for X and Xstar with derivatives for the first variable"""
        return vmap(lambda x: vmap(lambda y: 
            self.derivative_kernel_1(params, order_i, *(tuple(x) + tuple(y)))
        )(Xstar))(X)

    def kernel_diffX_derivative_2(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, order: jnp.ndarray):
        """Calculate kernel for X and Xstar with derivatives for the second variable by jitting column by column"""
        cols = []
        for i in range(len(order)):
            z = self._compute_diffX_2_block_jit(params, X, Xstar, order[i])
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

    @partial(jit, static_argnames=['self', 'order_i'])
    def _compute_diffX_2_block_jit(self, params, X, Xstar, order_i):
        """Calculate one block column of the kernel for X and Xstar with derivatives for the second variable"""
        return vmap(lambda x: vmap(lambda y: 
            self.derivative_kernel_2(params, order_i, *(tuple(x) + tuple(y)))
        )(Xstar))(X)

    def kernel_diffX_derivative(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for X and Xstar with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_diffX_12_row_jit(params, X, Xstar, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_diffX_12_row_jit(self, params, X, Xstar, orderm_row):
        """Calculate one block row of the kernel for X and Xstar with derivatives for the first and second variable"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

class FixedNoiseKernel_cov_input_derivative_flexible(FixedNoiseKernel_cov):
    
    """The Fixed Noise Kernel for covariance matrix with flexible input for derivatives
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)
    
    def kernel_sameX_input_derivative(self, params: Params, X: jnp.ndarray, orderm_input: jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable with flexible input for derivatives by jitting row by row"""
        rows = []
        for i in range(len(orderm_input)):
            row_z = self._compute_sameX_input_row_jit(params, X, orderm_input[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_sameX_input_row_jit(self, params, X, orderm_row):
        """Calculate one block row of the kernel for same X with derivatives for the first and second variable with flexible input for derivatives"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(X))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

    def kernel_diffX_input_derivative(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for X and Xstar with derivatives for the first and second variable with flexible input for derivatives by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_diffX_input_row_jit(params, X, Xstar, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_diffX_input_row_jit(self, params, X, Xstar, orderm_row):
        """Calculate one block row of the kernel for X and Xstar with derivatives for the first and second variable with flexible input for derivatives"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    def kernel_sameX_derivative(self, params: Params, X: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable by jitting row by row """
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_sameX_row_jit(params, X, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_sameX_row_jit(self, params, X, orderm_row):
        """"Calculate one block row of the kernel for same X with derivatives for the first and second variable"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(X))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

    @partial(jit, static_argnames=['self', 'order_input', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order_input : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on first variable for X and Xstar"""
        orderm = np.zeros((len(order), len(order_input), self._n + self._n), np.int64)
        for i in range(len(order)):
            for j in range(len(order_input)):
                for k in range(self._n):
                    orderm[i, j, k] = order[i][k]
                    orderm[i, j, k + self._n] = order_input[j][k]
        orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))      
        
        N = X.shape[0]
        M = Xstar.shape[0]
        arr = []

        for i in range(N):
            row = []
            for j in range(M):
                xi = X[i]
                xj = Xstar[j]
                order_ij = orderm[i][j]
                val = self.derivative_kernel_12(params, order_ij, *(tuple(xi) + tuple(xj)))
                row.append(val)
            arr.append(jnp.stack(row, axis=0))  # shape: (M, )

        return jnp.stack(arr, axis=0)  # shape: (N, M)
    
    # Should be X * (4*Xstar)
    @partial(jit, static_argnames=['self', 'order_input', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order_input : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on second variable for X and Xstar"""
        orderm = np.zeros((len(order_input), len(order), self._n + self._n), np.int64)
        for i in range(len(order_input)):
            for j in range(len(order)):
                for k in range(self._n):
                    orderm[i, j, k] = order_input[i][k]
                    orderm[i, j, k + self._n] = order[j][k]
        orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))            
        
        N = X.shape[0]
        M = Xstar.shape[0]
        arr = []

        for i in range(N):
            row = []
            for j in range(M):
                xi = X[i]
                xj = Xstar[j]
                order_ij = orderm[i][j]
                val = self.derivative_kernel_12(params, order_ij, *(tuple(xi) + tuple(xj)))
                row.append(val)
            arr.append(jnp.stack(row, axis=0))  # shape: (M, )

        return jnp.stack(arr, axis=0)  # shape: (N, M)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Make the correlated derivative kernel on first and second variable for X and Xstar"""
        N = X.shape[0]
        M = Xstar.shape[0]
        arr = []

        for i in range(N):
            row = []
            for j in range(M):
                xi = X[i]
                xj = Xstar[j]
                order_ij = orderm[i][j]
                val = self.derivative_kernel_12(params, order_ij, *(tuple(xi) + tuple(xj)))
                row.append(val)
            arr.append(jnp.stack(row, axis=0))  # shape: (M, )

        return jnp.stack(arr, axis=0)  # shape: (N, M)
    
class MercerKernel(Kernel):
    
    """The covariance kernel constructed by Mercer expansion with fixed number of basis GP functions
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    :var N_basis : int -- The number of basis functions for Mercer expansion
    :var mercer_kernel_list : List[Kernel] -- The list of GP kernels for the basis functions in Mercer expansion
    :var mercer_params_list : List[Params] -- The list of parameters for the basis functions in Mercer expansion
    :var epsilon_list : List[jnp.float64] -- The list of epsilon values for numerical stability

    :var x_array : jnp.ndarray -- The input array for the basis functions
    :var eigenvalues : jnp.ndarray -- The eigenvalues for the basis functions
    :var eigenvalues_sq : jnp.ndarray -- The square root of the eigenvalues
    :var eigenvector_list : List[jnp.ndarray] -- The list of eigenvectors for the basis functions
    :var cov_eigenvector_list : List[jnp.ndarray] -- The list of covariance eigenvectors for the basis functions
    :var const_list : List[jnp.float64] -- The list of constant values for the basis functions

    :var Ks_list : List[jnp.ndarray] -- The list of kernel matrices for the basis functions
    :var epsilon_M_list : List[jnp.ndarray] -- The list of epsilon matrices for numerical stability
    :var L_list : List[jnp.ndarray] -- The list of lower triangular matrices from Cholesky decomposition
    :var alpha_list : List[jnp.ndarray] -- The list of alpha vectors for the basis functions

    """
    
    N_basis : int
    mercer_kernel_list : List[Kernel]
    mercer_params_list : List[Params]
    epsilon_list : List[jnp.float64]

    x_array : jnp.ndarray
    eigenvalues : jnp.ndarray
    eigenvalues_sq : jnp.ndarray 
    eigenvector_list : List[jnp.ndarray]
    cov_eigenvector_list : List[jnp.ndarray]
    const_list : List[jnp.float64]
        
    def __init__(self, n, N_basis: int, mercer_kernel_list: List[Kernel], mercer_params_list: List[Params], epsilon_list: List[jnp.float64], X: jnp.ndarray, eigenvalues: jnp.ndarray, eigenvector_list: List[jnp.ndarray], cov_eigenvector_list: List[jnp.ndarray], const_list: List[jnp.float64]):
        
        self._Kernel_n = 1
        self._n = n
        self.N_basis = N_basis
        self.mercer_kernel_list = mercer_kernel_list
        self.mercer_params_list = mercer_params_list
        self.epsilon_list = epsilon_list

        self.x_array = jnp.array(X, jnp.float64)
        self.eigenvalues = jnp.array(eigenvalues, jnp.float64)
        self.eigenvalues_sq = jnp.sqrt(self.eigenvalues)
        self.eigenvector_list = eigenvector_list
        self.cov_eigenvector_list = cov_eigenvector_list
        self.const_list = const_list
        
        self.Ks_list = []
        self.epsilon_M_list = []
        self.L_list = []
        self.alpha_list = []
        for i in range(self.N_basis):
            self.Ks_list.append(jnp.squeeze(self.mercer_kernel_list[i].kernel_sameX_test(self.mercer_params_list[i], self.x_array)).block_until_ready())
            self.epsilon_M_list.append(self.epsilon_list[i] * jnp.eye(self.x_array.shape[0]))
            self.L_list.append(jnp.linalg.cholesky(self.Ks_list[i] + self.cov_eigenvector_list[i] + self.epsilon_M_list[i]).block_until_ready())
            self.alpha_list.append(jnp.linalg.solve(self.L_list[i].T, jnp.linalg.solve(self.L_list[i], (self.eigenvector_list[i] - self.const_list[i]))).block_until_ready())
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        vector = jnp.stack([x1, y1])

        mu_pos_x1 = []
        mu_pos_y1 = []

        for i in range(self.N_basis):
            
            Kstars = jnp.squeeze(self.mercer_kernel_list[i].kernel_diffX(self.mercer_params_list[i], self.x_array, vector))
            v = jnp.linalg.solve(self.L_list[i], Kstars)
            mu_pos = jnp.dot(Kstars.T, self.alpha_list[i]) + self.const_list[i]

            mu_pos_x1.append(self.eigenvalues_sq[i] * mu_pos[0])
            mu_pos_y1.append(self.eigenvalues_sq[i] * mu_pos[1])

        return jnp.inner(jnp.stack(mu_pos_x1), jnp.stack(mu_pos_y1))
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter"""
        
        return None
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter, but with the log of the parameters"""
        
        return None
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the prior"""
        
        return None
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose"""
        vector = jnp.stack([jnp.stack(xy[0 : self._n]), jnp.stack(xy[self._n : ])])
        
        mu_pos_x1 = []
        mu_pos_y1 = []

        for i in range(self.N_basis):
            
            Kstars = jnp.squeeze(self.mercer_kernel_list[i].kernel_diffX(self.mercer_params_list[i], self.x_array, vector))
            v = jnp.linalg.solve(self.L_list[i], Kstars)
            mu_pos = jnp.dot(Kstars.T, self.alpha_list[i]) + self.const_list[i]

            mu_pos_x1.append(self.eigenvalues_sq[i] * mu_pos[0])
            mu_pos_y1.append(self.eigenvalues_sq[i] * mu_pos[1])

        return jnp.inner(jnp.stack(mu_pos_x1), jnp.stack(mu_pos_y1))

class MercerKernel_nD_multi(MercerKernel):

    """The automatic differentiation support for Mercer Kernel with fixed number of basis GP functions
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)
    
    def kernel_sameX_derivative(self, params: Params, X: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_sameX_row_jit(params, X, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_sameX_row_jit(self, params, X, orderm_row):
        """Calculate one block row of the kernel for same X with derivatives for the first and second variable"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(X))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

    def kernel_diffX_derivative_1(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, order: jnp.ndarray):
        """Calculate kernel for X and Xstar with derivatives for the first variable by jitting row by row"""
        rows = []
        for i in range(len(order)):
            z = self._compute_diffX_1_block_jit(params, X, Xstar, order[i])
            rows.append(z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'order_i'])
    def _compute_diffX_1_block_jit(self, params, X, Xstar, order_i):
        """Calculate one block row of the kernel for X and Xstar with derivatives for the first variable"""
        return vmap(lambda x: vmap(lambda y: 
            self.derivative_kernel_1(params, order_i, *(tuple(x) + tuple(y)))
        )(Xstar))(X)

    def kernel_diffX_derivative_2(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, order: jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable"""
        cols = []
        for i in range(len(order)):
            z = self._compute_diffX_2_block_jit(params, X, Xstar, order[i])
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

    @partial(jit, static_argnames=['self', 'order_i'])
    def _compute_diffX_2_block_jit(self, params, X, Xstar, order_i):
        """Calculate one block row of the kernel for different X with derivatives for the second variable"""
        return vmap(lambda x: vmap(lambda y: 
            self.derivative_kernel_2(params, order_i, *(tuple(x) + tuple(y)))
        )(Xstar))(X)

    def kernel_diffX_derivative(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_diffX_12_row_jit(params, X, Xstar, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_diffX_12_row_jit(self, params, X, Xstar, orderm_row):
        """Calculate one block row of the kernel for different X with derivatives for the first and second variable"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

class MercerKernel_input_derivative_flexible(MercerKernel):
    
    """The Mercer Kernel for covariance matrix with flexible input for derivatives
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)
    
    def kernel_sameX_input_derivative(self, params: Params, X: jnp.ndarray, orderm_input: jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable with flexible input for derivatives by jitting row by row"""
        rows = []
        for i in range(len(orderm_input)):
            row_z = self._compute_sameX_input_row_jit(params, X, orderm_input[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_sameX_input_row_jit(self, params, X, orderm_row):
        """Calculate one block row of the kernel for same X with derivatives for the first and second variable with flexible input for derivatives"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(X))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

    def kernel_diffX_input_derivative(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable with flexible input for derivatives by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_diffX_input_row_jit(params, X, Xstar, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_diffX_input_row_jit(self, params, X, Xstar, orderm_row):
        """Calculate one block row of the kernel for different X with derivatives for the first and second variable with flexible input for derivatives"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    def kernel_sameX_derivative(self, params: Params, X: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable by jitting row by row """
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_sameX_row_jit(params, X, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_sameX_row_jit(self, params, X, orderm_row):
        """Calculate one block row of the kernel for same X with derivatives for the first and second variable with flexible input for derivatives"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(X))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

    @partial(jit, static_argnames=['self', 'order_input', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order_input : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on first variable for X and Xstar"""
        orderm = np.zeros((len(order), len(order_input), self._n + self._n), np.int64)
        for i in range(len(order)):
            for j in range(len(order_input)):
                for k in range(self._n):
                    orderm[i, j, k] = order[i][k]
                    orderm[i, j, k + self._n] = order_input[j][k]
        orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))      
        
        N = X.shape[0]
        M = Xstar.shape[0]
        arr = []

        for i in range(N):
            row = []
            for j in range(M):
                xi = X[i]
                xj = Xstar[j]
                order_ij = orderm[i][j]
                val = self.derivative_kernel_12(params, order_ij, *(tuple(xi) + tuple(xj)))
                row.append(val)
            arr.append(jnp.stack(row, axis=0))  # shape: (M, )

        return jnp.stack(arr, axis=0)  # shape: (N, M)
    
    # Should be X * (4*Xstar)
    @partial(jit, static_argnames=['self', 'order_input', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order_input : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on second variable for X and Xstar"""
        orderm = np.zeros((len(order_input), len(order), self._n + self._n), np.int64)
        for i in range(len(order_input)):
            for j in range(len(order)):
                for k in range(self._n):
                    orderm[i, j, k] = order_input[i][k]
                    orderm[i, j, k + self._n] = order[j][k]
        orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))            
        
        N = X.shape[0]
        M = Xstar.shape[0]
        arr = []

        for i in range(N):
            row = []
            for j in range(M):
                xi = X[i]
                xj = Xstar[j]
                order_ij = orderm[i][j]
                val = self.derivative_kernel_12(params, order_ij, *(tuple(xi) + tuple(xj)))
                row.append(val)
            arr.append(jnp.stack(row, axis=0))  # shape: (M, )

        return jnp.stack(arr, axis=0)  # shape: (N, M)
    
    def kernel_diffX_derivative(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable with flexible input for derivatives by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_diffX_row_jit(params, X, Xstar, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_diffX_row_jit(self, params, X, Xstar, orderm_row):
        """Calculate one block row of the kernel for different X with derivatives for the first and second variable with flexible input for derivatives"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
class dimension_specific_2D_polynomial_covariance_kernel(Kernel):
    """Polynomial covariance kernel with GP-interpolated mixing functions.

    phi(t) = (1, t**p_0, t**p_1, ...)

    k(x, y) = phi(x[n_0]).T @ L(x[n_1]) @ diag(r_q(x[n_1], y[n_1])) @ L(y[n_1]).T @ phi(y[n_0])

    Here n_1 = 1 - n_0.

    L has shape (N_basis, N_correlation).
    Unspecified entries of L are zero.

    The supplied GP hyperparameters are fixed; no fitting is performed here.
    """

    """State instance variables

    variables:
    :var _Kernel_n: int -- The number of kernels represented by this kernel.
    :var _n: int -- The input dimension, fixed to 2.
    :var n_0: int -- The polynomial dimension, either 0 or 1.
    :var n_1: int -- The GP interpolation and correlation dimension.
    :var polynomial_order_array: jnp.ndarray -- Positive polynomial orders.
    :var N_basis: int -- The number of basis functions, including the constant.
    :var N_correlation: int -- The number of columns of L.
    :var N_L: int -- The number of GP-interpolated entries of L.
    :var L_gp_indices: tuple -- The L entries, in interpolation-GP order.
    :var x_array: jnp.ndarray -- GP training inputs, shape (N_train, 1).
    :var Ks_list: list -- GP training covariance matrices.
    :var epsilon_M_list: list -- Numerical jitter matrices.
    :var L_list: list -- GP Cholesky factors, distinct from L(x).
    :var alpha_list: list -- GP posterior-mean coefficients.
    """

    def __init__(self, n_0, polynomial_order_array, L_gp_indices, L_kernel_list, L_params_list, X, L_target_list, epsilon_list, correlation_kernel_list, correlation_params_list, L_transform_list=None, cov_target_list=None, const_list=None):
        """Initialization with the supplied GP kernels and parameters."""

        self._Kernel_n = 1
        self._n = 2

        self.n_0 = index(n_0)
        self.n_1 = 1 - self.n_0

        if self.n_0 not in (0, 1):
            raise ValueError("n_0 must be 0 or 1.")

        orders = np.asarray(polynomial_order_array)

        if orders.ndim != 1: raise ValueError("polynomial_order_array must be a 1D array.")

        if orders.size and (not np.issubdtype(orders.dtype, np.integer) or np.any(orders < 0)):
            raise ValueError("Polynomial orders must be semi-positive integers.")

        self.polynomial_order_array = jnp.array(orders, dtype=jnp.int32)

        # Fixed Python integer powers support higher derivatives at zero.
        self._orders = tuple(int(power) for power in orders)
        self.N_basis = len(self._orders)

        self.L_gp_indices = tuple((index(i), index(j)) for i, j in L_gp_indices)
        self.N_L = len(self.L_gp_indices)

        self.L_kernel_list = list(L_kernel_list)
        self.L_params_list = list(L_params_list)
        self.epsilon_list = list(epsilon_list)

        self.correlation_kernel_list = list(correlation_kernel_list)
        self.correlation_params_list = list(correlation_params_list)
        self.N_correlation = len(self.correlation_kernel_list)

        if (self.N_correlation < 1 or len(self.correlation_params_list) != self.N_correlation):
            raise ValueError("Supply one parameter object per correlation kernel, with at least one kernel.")

        for values in (self.L_kernel_list, self.L_params_list, L_target_list, self.epsilon_list):
            if len(values) != self.N_L:
                raise ValueError("Supply one GP kernel, parameter object, target, and epsilon per L index.")

        if len(set(self.L_gp_indices)) != self.N_L:
            raise ValueError("L_gp_indices must not contain duplicates.")

        for i, j in self.L_gp_indices:
            if not (0 <= i < self.N_basis and 0 <= j < self.N_correlation):
                raise ValueError("An L index is outside (N_basis, N_correlation).")

        self.x_array = jnp.array(X, jnp.float64)

        if self.x_array.ndim == 1:
            self.x_array = self.x_array[:, None]

        if (self.x_array.ndim != 2 or self.x_array.shape[1] != 1 or self.x_array.shape[0] == 0):
            raise ValueError("X must have shape (N_train,) or (N_train, 1), with N_train > 0.")

        self.N_train = self.x_array.shape[0]

        self.L_target_list = [jnp.array(target, jnp.float64).reshape(self.N_train) for target in L_target_list]

        self.L_transform_list = ([None] * self.N_L if L_transform_list is None else list(L_transform_list))

        self.cov_target_list = ([jnp.zeros((self.N_train, self.N_train), jnp.float64) for _ in range(self.N_L)] if cov_target_list is None else list(cov_target_list))

        self.const_list = ([0.0] * self.N_L if const_list is None else list(const_list))

        for values in (self.L_transform_list, self.cov_target_list, self.const_list):
            if len(values) != self.N_L:
                raise ValueError("Supply one transform, target covariance, and constant mean per L index.")

        self.Ks_list = []
        self.epsilon_M_list = []
        self.L_list = []
        self.alpha_list = []

        for i in range(self.N_L):

            self.cov_target_list[i] = jnp.array(self.cov_target_list[i], jnp.float64)

            if self.cov_target_list[i].shape != (self.N_train, self.N_train):
                raise ValueError("Each target covariance must have shape (N_train, N_train).")

            self.const_list[i] = jnp.asarray(self.const_list[i], jnp.float64).reshape(())

            self.epsilon_list[i] = jnp.asarray(self.epsilon_list[i], jnp.float64).reshape(())

            self.Ks_list.append(jnp.reshape(self.L_kernel_list[i].kernel_sameX_test(self.L_params_list[i], self.x_array), (self.N_train, self.N_train)).block_until_ready())

            self.epsilon_M_list.append(self.epsilon_list[i] * jnp.eye(self.N_train))

            self.L_list.append(jnp.linalg.cholesky(self.Ks_list[i] + self.cov_target_list[i] + self.epsilon_M_list[i]).block_until_ready())

            self.alpha_list.append(jnp.linalg.solve(self.L_list[i].T,jnp.linalg.solve(self.L_list[i],self.L_target_list[i] - self.const_list[i])).block_until_ready())

        return

    def _phi(self, point):
        """Return the polynomial basis, including the constant term."""

        return jnp.stack([point**power for power in self._orders])

    def _covariance(self, x1, y1):
        """Calculate covariance for two points of shape (2,)."""

        phi_x1 = self._phi(x1[self.n_0])
        phi_y1 = self._phi(y1[self.n_0])

        vector = jnp.stack([x1[self.n_1], y1[self.n_1]]).reshape(2, 1)

        L_x1 = jnp.zeros((self.N_basis, self.N_correlation), jnp.float64)
        L_y1 = jnp.zeros((self.N_basis, self.N_correlation), jnp.float64)

        for i in range(self.N_L):

            Kstars = jnp.reshape(self.L_kernel_list[i].kernel_diffX(self.L_params_list[i], self.x_array, vector), (self.N_train, 2))

            mu_pos = (jnp.dot(Kstars.T, self.alpha_list[i]) + self.const_list[i])

            if self.L_transform_list[i] is not None: mu_pos = self.L_transform_list[i](mu_pos)

            row, column = self.L_gp_indices[i]

            L_x1 = L_x1.at[row, column].set(mu_pos[0])
            L_y1 = L_y1.at[row, column].set(mu_pos[1])

        weights_x1 = jnp.dot(L_x1.T, phi_x1)
        weights_y1 = jnp.dot(L_y1.T, phi_y1)

        correlations = jnp.stack([jnp.asarray(self.correlation_kernel_list[q].covfn(self.correlation_params_list[q], *(tuple(vector[0]) + tuple(vector[1])))).reshape(()) for q in range(self.N_correlation)])

        return jnp.dot(weights_x1, correlations * weights_y1)

    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params: Params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose."""

        return self._covariance(x1, y1)

    @partial(jit, static_argnames=['self'])
    def log_prior(self, params: Params) -> jnp.float64:
        """No trainable parameters, following MercerKernel."""

        return None

    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params: Params) -> jnp.float64:
        """No trainable parameters, following MercerKernel."""

        return None

    def samples_make(self, key: jax.random.PRNGKey, shape: Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """No parameters to sample, following MercerKernel."""

        return None

    @partial(jit, static_argnames=['self'])
    def covfn(self, params: Params, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation."""

        x1 = jnp.stack(xy[0:self._n])
        y1 = jnp.stack(xy[self._n:])

        return self._covariance(x1, y1)
    
class dimension_specific_2D_polynomial_covariance_kernel_nD_multi(dimension_specific_2D_polynomial_covariance_kernel):

    """The automatic differentiation support for dimension_specific_2D_polynomial_covariance Kernel with fixed number of basis GP functions
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)
    
    def kernel_sameX_derivative(self, params: Params, X: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_sameX_row_jit(params, X, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_sameX_row_jit(self, params, X, orderm_row):
        """Calculate one block row of the kernel for same X with derivatives for the first and second variable"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(X))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

    def kernel_diffX_derivative_1(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, order: jnp.ndarray):
        """Calculate kernel for X and Xstar with derivatives for the first variable by jitting row by row"""
        rows = []
        for i in range(len(order)):
            z = self._compute_diffX_1_block_jit(params, X, Xstar, order[i])
            rows.append(z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'order_i'])
    def _compute_diffX_1_block_jit(self, params, X, Xstar, order_i):
        """Calculate one block row of the kernel for X and Xstar with derivatives for the first variable"""
        return vmap(lambda x: vmap(lambda y: 
            self.derivative_kernel_1(params, order_i, *(tuple(x) + tuple(y)))
        )(Xstar))(X)

    def kernel_diffX_derivative_2(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, order: jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable"""
        cols = []
        for i in range(len(order)):
            z = self._compute_diffX_2_block_jit(params, X, Xstar, order[i])
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

    @partial(jit, static_argnames=['self', 'order_i'])
    def _compute_diffX_2_block_jit(self, params, X, Xstar, order_i):
        """Calculate one block row of the kernel for different X with derivatives for the second variable"""
        return vmap(lambda x: vmap(lambda y: 
            self.derivative_kernel_2(params, order_i, *(tuple(x) + tuple(y)))
        )(Xstar))(X)

    def kernel_diffX_derivative(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_diffX_12_row_jit(params, X, Xstar, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_diffX_12_row_jit(self, params, X, Xstar, orderm_row):
        """Calculate one block row of the kernel for different X with derivatives for the first and second variable"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

class dimension_specific_2D_polynomial_covariance_kernel_input_derivative_flexible(dimension_specific_2D_polynomial_covariance_kernel):
    
    """The dimension_specific_2D_polynomial_covariance Kernel for covariance matrix with flexible input for derivatives
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)
    
    def kernel_sameX_input_derivative(self, params: Params, X: jnp.ndarray, orderm_input: jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable with flexible input for derivatives by jitting row by row"""
        rows = []
        for i in range(len(orderm_input)):
            row_z = self._compute_sameX_input_row_jit(params, X, orderm_input[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_sameX_input_row_jit(self, params, X, orderm_row):
        """Calculate one block row of the kernel for same X with derivatives for the first and second variable with flexible input for derivatives"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(X))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

    def kernel_diffX_input_derivative(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable with flexible input for derivatives by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_diffX_input_row_jit(params, X, Xstar, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_diffX_input_row_jit(self, params, X, Xstar, orderm_row):
        """Calculate one block row of the kernel for different X with derivatives for the first and second variable with flexible input for derivatives"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    def kernel_sameX_derivative(self, params: Params, X: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable by jitting row by row """
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_sameX_row_jit(params, X, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_sameX_row_jit(self, params, X, orderm_row):
        """Calculate one block row of the kernel for same X with derivatives for the first and second variable with flexible input for derivatives"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(X))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

    @partial(jit, static_argnames=['self', 'order_input', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order_input : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on first variable for X and Xstar"""
        orderm = np.zeros((len(order), len(order_input), self._n + self._n), np.int64)
        for i in range(len(order)):
            for j in range(len(order_input)):
                for k in range(self._n):
                    orderm[i, j, k] = order[i][k]
                    orderm[i, j, k + self._n] = order_input[j][k]
        orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))      
        
        N = X.shape[0]
        M = Xstar.shape[0]
        arr = []

        for i in range(N):
            row = []
            for j in range(M):
                xi = X[i]
                xj = Xstar[j]
                order_ij = orderm[i][j]
                val = self.derivative_kernel_12(params, order_ij, *(tuple(xi) + tuple(xj)))
                row.append(val)
            arr.append(jnp.stack(row, axis=0))  # shape: (M, )

        return jnp.stack(arr, axis=0)  # shape: (N, M)
    
    # Should be X * (4*Xstar)
    @partial(jit, static_argnames=['self', 'order_input', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order_input : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on second variable for X and Xstar"""
        orderm = np.zeros((len(order_input), len(order), self._n + self._n), np.int64)
        for i in range(len(order_input)):
            for j in range(len(order)):
                for k in range(self._n):
                    orderm[i, j, k] = order_input[i][k]
                    orderm[i, j, k + self._n] = order[j][k]
        orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))            
        
        N = X.shape[0]
        M = Xstar.shape[0]
        arr = []

        for i in range(N):
            row = []
            for j in range(M):
                xi = X[i]
                xj = Xstar[j]
                order_ij = orderm[i][j]
                val = self.derivative_kernel_12(params, order_ij, *(tuple(xi) + tuple(xj)))
                row.append(val)
            arr.append(jnp.stack(row, axis=0))  # shape: (M, )

        return jnp.stack(arr, axis=0)  # shape: (N, M)
    
    def kernel_diffX_derivative(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable with flexible input for derivatives by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_diffX_row_jit(params, X, Xstar, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_diffX_row_jit(self, params, X, Xstar, orderm_row):
        """Calculate one block row of the kernel for different X with derivatives for the first and second variable with flexible input for derivatives"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
class FixedNoiseKernel_cov_train(Kernel):
    
    """The Fixed Noise Kernel for covariance matrix, but after training.
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    :var sigma_kernel: Kernel -- A GP kernel modeling σ(x)
    :var sigma_params: Params -- The frozen parameters for sigma_kernel
    :var sigma_epsilon: jnp.float64 -- The constant for numerical instability for sigma_kernel -- 
    :var x_array: jnp.ndarray -- The input for fixed noise - x
    :var y_noise: jnp.ndarray -- The input for fixed noise - Delta y
    :var cov_noise: jnp.ndarray -- The input for fixed noise - covariance matrix for Delta y
    :var const : jnp.float64 -- The constant for the mean function of sigma_model
    :var Ks : jnp.ndarray -- The kernel matrix for sigma_model on x_array
    :var epsilon_M : jnp.ndarray -- The epsilon matrix for numerical stability for sigma_model
    :var L : jnp.ndarray -- The lower triangular matrix from Cholesky decomposition for sigma_model
    :var alpha : jnp.ndarray -- The alpha vector for sigma_model
    """
    
    sigma_kernel : Kernel
    sigma_params : Params
    sigma_epsilon : jnp.float64
    x_array : jnp.ndarray
    y_noise : jnp.ndarray
    cov_noise : jnp.ndarray
    const : jnp.float64
    Ks : jnp.ndarray
    epsilon_M : jnp.ndarray
    L : jnp.ndarray
    alpha : jnp.ndarray
        
    def __init__(self, n, sigma_gp_kernel: Kernel, sigma_gp_params: Params, sigma_epsilon: jnp.float64, X: jnp.ndarray, y_noise: jnp.ndarray, cov_noise: jnp.ndarray, const: jnp.float64):
        
        self._Kernel_n = 1
        self._n = n
        self.sigma_kernel = sigma_gp_kernel
        self.sigma_params = sigma_gp_params
        self.sigma_epsilon = sigma_epsilon
        self.x_array = jnp.array(X, jnp.float64)
        self.y_noise = jnp.array(y_noise, jnp.float64)
        self.cov_noise = jnp.array(cov_noise, jnp.float64)
        self.const = const
        
        self.Ks = jnp.squeeze(self.sigma_kernel.kernel_sameX_test(self.sigma_params, self.x_array)).block_until_ready()
        self.epsilon_M = self.sigma_epsilon * jnp.eye(self.cov_noise.shape[0])
        self.L = jnp.linalg.cholesky(self.Ks + self.cov_noise + self.epsilon_M).block_until_ready()
        self.alpha = jnp.linalg.solve(self.L.T, jnp.linalg.solve(self.L, (self.y_noise - self.const))).block_until_ready()
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        diff = x1 - y1
        
        sigmax, sigmay  = self.predict_sigma_train(x1, y1)
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)
        
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        
        return sigmax * sigmay * jnp.squeeze(jnp.exp(sqdist))
    
    @partial(jit, static_argnames=["self"])
    def predict_sigma_train(self, x1: jnp.ndarray, y1: jnp.ndarray) -> Tuple[float, ...]:
        """Use GP prediction mean of sigma_model to get σ(x1), σ(x2) for training purpose"""
        Xstar = jnp.stack([x1, y1])  # shape: (2, d)

        # Compute predictive mean
        Kstar = self.sigma_kernel.kernel_diffX(self.sigma_params, self.x_array, Xstar)  # shape: (N, 2)
        Kstars = jnp.squeeze(Kstar)

        sigma = jnp.dot(Kstars.T, self.alpha) + self.const  # shape: (2,)
        return sigma[0], sigma[1]
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter"""
        
        return None
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter, but with the log of the parameters"""
        
        return None
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the prior"""
        
        return None
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose"""
        diff = jnp.stack(xy[0 : self._n]) - jnp.stack(xy[self._n : ])
        
        sigmax, sigmay = self.predict_sigma(*xy)
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)
        
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        
        return sigmax * sigmay * jnp.squeeze(jnp.exp(sqdist))
    
    @partial(jit, static_argnames=["self"])
    def predict_sigma(self, *xy) -> Tuple[float, ...]:
        """Use GP prediction mean of sigma_model to get σ(x1), σ(x2) for test and automatic differentiation purpose"""
        x1 = jnp.stack(xy[:self._n])
        x2 = jnp.stack(xy[self._n:])
        Xstar = jnp.stack([x1, x2])  # shape: (2, d)

       # Compute predictive mean
        Kstar = self.sigma_kernel.kernel_diffX(self.sigma_params, self.x_array, Xstar)  # shape: (N, 2)
        Kstars = jnp.squeeze(Kstar)

        sigma = jnp.dot(Kstars.T, self.alpha) + self.const  # shape: (2,)
        return sigma[0], sigma[1]

class FixedNoiseKernel_cov_train_nD_multi(FixedNoiseKernel_cov_train):
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)
    
class FixedNoiseKernel(Kernel):
    
    """The Fixed Noise Kernel
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    :var sigma_kernel: Kernel -- A GP kernel modeling σ(x)
    :var sigma_params: Params -- The frozen parameters for sigma_kernel
    :var sigma_epsilon: jnp.float64 -- The constant for numerical instability for sigma_kernel -- 
    :var x_array: jnp.ndarray -- The input for fixed noise - x
    :var y_noise: jnp.ndarray -- The input for fixed noise - Delta y
    :var cov_noise: jnp.ndarray -- The input for fixed noise - covariance matrix for Delta y
    :var Ks: jnp.ndarray -- The kernel matrix for the sigma model
    :var epsilon_M: jnp.ndarray -- The noise matrix for numerical instability
    :var L: jnp.ndarray -- The Cholesky decomposition of the kernel matrix
    :var alpha: jnp.ndarray -- The solution to the linear system
    """
    
    sigma_kernel : Kernel
    sigma_params : Params
    sigma_epsilon : jnp.float64
    x_array : jnp.ndarray
    y_noise : jnp.ndarray
    cov_noise : jnp.ndarray
    Ks : jnp.ndarray
    epsilon_M : jnp.ndarray
    L : jnp.ndarray
    alpha : jnp.ndarray
        
    def __init__(self, n, sigma_gp_kernel: Kernel, sigma_gp_params: Params, sigma_epsilon: jnp.float64, X: jnp.ndarray, y_noise: jnp.ndarray, cov_noise: jnp.ndarray):
        
        self._Kernel_n = 1
        self._n = n
        self.sigma_kernel = sigma_gp_kernel
        self.sigma_params = sigma_gp_params
        self.sigma_epsilon = sigma_epsilon
        self.x_array = jnp.array(X, jnp.float64)
        self.y_noise = jnp.array(y_noise, jnp.float64)
        self.cov_noise = jnp.array(cov_noise, jnp.float64)
        
        self.Ks = jnp.squeeze(self.sigma_kernel.kernel_sameX_test(self.sigma_params, self.x_array)).block_until_ready()
        self.epsilon_M = self.sigma_epsilon * jnp.eye(self.cov_noise.shape[0])
        self.L = jnp.linalg.cholesky(self.Ks + self.cov_noise + self.epsilon_M).block_until_ready()
        self.alpha = jnp.linalg.solve(self.L.T, jnp.linalg.solve(self.L, (self.y_noise))).block_until_ready()

    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        sigmax, sigmay  = self.predict_sigma_train(x1, y1)
        return sigmax * sigmay

    @partial(jit, static_argnames=['self'])
    def covfn(self, params, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose"""
        sigmax, sigmay = self.predict_sigma(*xy)
        return sigmax * sigmay
    
    @partial(jit, static_argnames=["self"])
    def predict_sigma_train(self, x1: jnp.ndarray, y1: jnp.ndarray) -> Tuple[float, ...]:
        """Use GP prediction mean of sigma_model to get σ(x1), σ(x2) for training purpose"""
        Xstar = jnp.stack([x1, y1])  # shape: (2, d)

        # Compute predictive mean
        Kstar = self.sigma_kernel.kernel_diffX(self.sigma_params, self.x_array, Xstar)  # shape: (N, 2)
        Kstars = jnp.squeeze(Kstar)

        sigma = jnp.dot(Kstars.T, self.alpha)  # shape: (2,)
        return sigma[0], sigma[1]
    
    @partial(jit, static_argnames=["self"])
    def predict_sigma(self, *xy) -> Tuple[float, ...]:
        """Use GP prediction mean of sigma_model to get σ(x1), σ(x2) for test and automatic differentiation purpose"""
        x1 = jnp.stack(xy[:self._n])
        x2 = jnp.stack(xy[self._n:])
        Xstar = jnp.stack([x1, x2])  # shape: (2, d)

        # Compute predictive mean
        Kstar = self.sigma_kernel.kernel_diffX_no_vmap(self.sigma_params, self.x_array, Xstar)  # shape: (N, 2)
        Kstars = jnp.squeeze(Kstar)

        sigma = jnp.dot(Kstars.T, self.alpha)  # shape: (2,)
        return sigma[0], sigma[1]
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter"""
        
        return None
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter, but with the log of the parameters"""
        
        return None
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the prior"""
        
        return None

class Constant_Diagonal_Kernel(Kernel):
    
    """The Constant_Diagonal_Kernel C.
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _X: jnp.ndarray  -- The training points to recongnize the matrix location.
    :var constant_diag: jnp.ndarray -- The diagonal variance matrix elements that replace the standard isotropic noise (sigma^2 * I) for the training points.

    """
    
    _X : jnp.ndarray
        
    def __init__(self, n, X : jnp.ndarray, constant_matrix : jnp.ndarray):
        
        self._Kernel_n = 1
        self._n = n
        self._X = X
        self.constant_diag = jnp.diag(constant_matrix)
        
        
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        same = jnp.all(jnp.equal(x1, y1))
        
        diff = jnp.abs(self._X - x1).sum(axis=1)
        idx = jnp.argmin(diff)
    
        multiplier = self.constant_diag[idx]
        result = jnp.where(same, multiplier, jnp.array(0.0, dtype=jnp.float64))
        
        return jnp.squeeze(result)

    @partial(jit, static_argnames=['self'])
    def covfn(self, params, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose"""
        return 0.0
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter"""
        
        return None
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter, but with the log of the parameters"""
        
        return None
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the prior"""
        
        return None   
    
class WhiteNoiseKernel(Kernel):
    
    """The White Noise Kernel (sigma^2 I)
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    :var prior_noise: Prior_Info -- The prior for white noise (sigma, not sigma^2).

    """
    
    prior_noise : Prior_Info
        
    def __init__(self, n, prior_noise : Prior_Info):
        
        self._Kernel_n = 1
        self._n = n
        self.prior_noise = prior_noise
        
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        noise = jnp.exp(params.lognoise)
        noise2 = noise * noise
        
        same = jnp.all(jnp.equal(x1, y1))
        
        result = jnp.where(same, noise2, jnp.array(0.0, dtype=noise2.dtype))
        
        return jnp.squeeze(result)

    @partial(jit, static_argnames=['self'])
    def covfn(self, params, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose"""
        return 0.0
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter"""
        
        noise = jnp.exp(params.lognoise)
        
        sum_p = 0.0
        sum_p += jnp.log(self.prior_noise.Prior_Possibility(noise))
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter, but with the log of the parameters"""
        
        noise = jnp.exp(params.lognoise)
        
        sum_p = 0.0
        sum_p += jnp.log(self.prior_noise.Prior_Possibility(noise))
        sum_p += params.lognoise
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the prior"""
        
        p = []
            
        p.append(jnp.log(self.prior_noise.Prior_Gen(key, shape)))
        
        p0 = np.array(p[0])
        
        return p0

class WhiteNoise_Constant_Multiple_Matrix_Kernel(Kernel):
    
    """The White Noise Constant_Multiple Kernel (sigma^2 C), C should be diagonal matrix.
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _X: jnp.ndarray  -- The training points to recongnize the matrix location.
    :var prior_noise: Prior_Info -- The prior for white noise (sigma, not sigma^2).
    :var constant_diag: jnp.ndarray -- The diagonal variance matrix elements that replace the standard isotropic noise (sigma^2 * I) for the training points.

    """
    
    _X : jnp.ndarray
    prior_noise : Prior_Info
        
    def __init__(self, n, prior_noise : Prior_Info, X : jnp.ndarray, constant_matrix : jnp.ndarray):
        
        self._Kernel_n = 1
        self._n = n
        self._X = X
        self.prior_noise = prior_noise
        self.constant_diag = jnp.diag(constant_matrix)
        
        
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        noise = jnp.exp(params.lognoise)
        noise2 = noise * noise
        
        same = jnp.all(jnp.equal(x1, y1))
        
        diff = jnp.abs(self._X - x1).sum(axis=1)
        idx = jnp.argmin(diff)
    
        multiplier = self.constant_diag[idx]
        result = jnp.where(same, noise2 * multiplier, jnp.array(0.0, dtype=noise2.dtype))
        
        return jnp.squeeze(result)

    @partial(jit, static_argnames=['self'])
    def covfn(self, params, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose"""
        
        return 0.0
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter"""
        
        noise = jnp.exp(params.lognoise)
        
        sum_p = 0.0
        sum_p += jnp.log(self.prior_noise.Prior_Possibility(noise))
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter, but with the log of the parameters"""
        
        noise = jnp.exp(params.lognoise)
        
        sum_p = 0.0
        sum_p += jnp.log(self.prior_noise.Prior_Possibility(noise))
        sum_p += params.lognoise
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the prior"""
        
        p = []
            
        p.append(jnp.log(self.prior_noise.Prior_Gen(key, shape)))
        
        p0 = np.array(p[0])
        
        return p0

class MaternKernel(Kernel):
    """The General Matern kernels
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    :var prior_lambda: Prior_Info -- The prior for lambda.
    :var prior_sigma: Prior_Info -- The prior for sigma.
    :var nu: float -- The value of nu for Matern kernel.
    """
    
    prior_lambda : List[Prior_Info]
    prior_sigma : Prior_Info
    nu : float

    def __init__(self, n, nu, prior_lambda = None, prior_sigma = None):
        """Initialization with given paramters"""
        self._Kernel_n = 1
        self._n = n
        self.nu = float(nu)
        self._Snu = make_Snu_any(self.nu, make_kv_any)
        self.prior_lambda = prior_lambda
        self.prior_sigma = prior_sigma
        return    
        
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        diff = x1 - y1

        lamb   = jnp.exp(params.loglamb)
        sigma  = jnp.exp(params.logsigma)
        sigma2 = jnp.squeeze(sigma * sigma)

        nu = self.nu
        scale = diff / lamb
        
        r2 = jnp.dot(scale, scale)
        beta = jnp.sqrt(2.0 * nu)
        br2  = beta * beta * r2
        br2 = jnp.squeeze(br2)
        
        br_switch = 1e-10
        
        if nu == 0.5:
            
            br = jnp.sqrt(br2)
            k = sigma2 * jnp.exp(-br)
            
        elif nu == 1.5:
            
            def _series3_2(op):
                
                br2, sigma2 = op
                
                return sigma2 * (1.0 - 0.5 * br2)

            def _exact3_2(op):
                
                br2, sigma2 = op
                
                br = jnp.sqrt(br2)
                
                return sigma2 * (1.0 + br) * jnp.exp(-br)
            
            op = (br2, sigma2)
            
            k = lax.cond(br2 < br_switch*br_switch, _series3_2, _exact3_2, op)
            
        elif nu == 2.5:
            
            def _series5_2(op):
                
                br2, sigma2 = op
                
                return sigma2 * (1.0 - (1.0/6.0)*br2 + (1.0/72.0)*(br2*br2))

            def _exact5_2(op):
                
                br2, sigma2 = op
                
                br = jnp.sqrt(br2)
                P  = 1.0 + br + (br*br)/3.0
                
                return sigma2 * P * jnp.exp(-br)
            
            op = (br2, sigma2)
            
            k = lax.cond(br2 < br_switch*br_switch, _series5_2, _exact5_2, op)
            
        elif nu == 3.5:
            
            def _series7_2(op):
                
                br2, sigma2 = op
                
                return sigma2 * (1.0 - 0.1 * br2 + (1.0/120.0) * (br2 * br2) - (1.0/720.0) * (br2 * br2 * br2))

            def _exact7_2(op):
                
                br2, sigma2 = op
                
                br = jnp.sqrt(br2)
                P  = (1.0 + br + 2.0 * (br * br) / 5.0 + (br * br * br) / 15.0)
                
                return sigma2 * P * jnp.exp(-br)
            
            op = (br2, sigma2)
            
            k = lax.cond(br2 < br_switch * br_switch, _series7_2, _exact7_2, op)

        elif nu == 4.5:

            def _series9_2(op):

                br2, sigma2 = op

                br4 = br2 * br2
                br6 = br4 * br2

                return sigma2 * (1.0 - (1.0/14.0) * br2 + (1.0/280.0)  * br4 - (1.0/5040.0) * br6
                )

            def _exact9_2(op):
                br2, sigma2 = op

                br = jnp.sqrt(br2)
                P  = (1.0 + br + (3.0/7.0)  * (br*br) + (2.0/21.0) * (br*br*br) + (1.0/105.0)* (br*br*br*br))

                return sigma2 * P * jnp.exp(-br)

            op = (br2, sigma2)

            k = lax.cond(br2 < br_switch * br_switch, _series9_2, _exact9_2, op)
            
        elif _is_half_integer_py(nu):
                    
            p = int(round(2.0 * nu))
            p_half = p // 2

            def _series_halfint(op):
                
                br2, sigma2 = op
                
                max_terms = 10

                s       = 1.0
                denom   = 1.0
                br2_pow = 1.0
                jfact   = 1.0
                sign    = 1.0
                pow4    = 1.0


                def body(j, carry):
                    
                    s, br2_pow, jfact, sign, pow4 = carry
                    br2_pow = br2_pow * br2
                    jfact   = jfact   * j
                    sign    = -sign
                    pow4    = pow4    * 4.0

                    denom = lax.fori_loop(1, j+1, lambda m, d: d * (float(nu) - m), 1.0)

                    term = sign * br2_pow / (pow4 * jfact * denom)
                    return (s + term, br2_pow, jfact, sign, pow4)

                s, br2_pow, jfact, sign, pow4 = lax.fori_loop(1, p_half+1, body, (s, br2_pow, jfact, sign, pow4))
                
                return sigma2 * s

            def _exact_halfint(op):
                
                br2, sigma2 = op

                br   = jnp.sqrt(br2)
                dt   = br.dtype

                a = jnp.zeros((p_half + 1, ), dt).at[0].set(1.0)

                def body(k, a_curr):
                    prev = a_curr[k-1]
                    ratio = (2.0 * (p_half - k + 1)) / (k * (2*p_half - k + 1))
                    return a_curr.at[k].set(prev * ratio)

                a = lax.fori_loop(1, p_half+1, body, a)

                P = 0.0
                for k in range(p_half, -1, -1):
                    P = P * br + a[k]

                return sigma2 * P * jnp.exp(-br)

            op = (br2, sigma2)
            
            k  = lax.cond(br2 < br_switch * br_switch, _series_halfint, _exact_halfint, op)
            
        else:

            def _S_series_general(op):
                
                br2, sigma2, nu = op
                
                max_terms = 10
                s       = 1.0
                denom   = 1.0
                br2_pow = 1.0
                jfact   = 1.0
                sign    = 1.0
                pow4 = 1.0

                def body_fun(j, carry):
                    s, denom, br2_pow, jfact, sign, pow4 = carry

                    br2_pow = br2_pow * br2
                    sign    = -sign
                    denom   = denom * (nu - j)
                    jfact   = jfact * j
                    pow4 = pow4 * 4.0
                    
                    def use_term(args):
                        sign, jfact, denom, s_in, br2_pow_in, pow4_in = args
                        c = sign / (pow4_in * jfact * denom)
                        return s_in + c * br2_pow_in

                    def skip_term(args):
                        (_, _, _, s_in, _, _) = args
                        return s_in

                    s = lax.cond(nu - j > 0,
                                 use_term,
                                 skip_term,
                                 operand=(sign, jfact, denom, s, br2_pow, pow4))

                    return (s, denom, br2_pow, jfact, sign, pow4)

                s, denom, br2_pow, jfact, sign, pow4 = lax.fori_loop(
                    1, max_terms + 1, body_fun, (s, denom, br2_pow, jfact, sign, pow4)
                )

                return sigma2 * s

            def _S_exact_general(op):
                
                br2, sigma2, nu = op
                
                br = jnp.sqrt(br2)
                S  = self._Snu(br)
                logpref = jnp.log(sigma2) + (1.0 - nu) * jnp.log(2.0) - gammaln(nu)
                
                return jnp.exp(logpref) * S

            op = (br2, sigma2, nu)
            
            k  = lax.cond(br2 < br_switch * br_switch, _S_series_general, _S_exact_general, op)

        return k

        
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
        sum_p += jnp.sum(jnp.log(self.prior_sigma.Prior_Possibility(sigma)))
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter, but with the log of the parameters"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
            sum_p += params.loglamb[i]
        sum_p += jnp.sum(jnp.log(self.prior_sigma.Prior_Possibility(sigma)))
        sum_p += params.logsigma
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the prior"""
        
        keys = jax.random.split(key, len(self.prior_lambda) + 1)
        
        p = []
        
        for i in range(len(self.prior_lambda)):
            p.append(jnp.log(self.prior_lambda[i].Prior_Gen(keys[i], shape)))
            
        p.append(jnp.log(self.prior_sigma.Prior_Gen(keys[len(self.prior_lambda)], shape)))
        
        p0 = np.array(p[0])
        for i in range(1, len(p)):
            p0 = np.concatenate((p0, p[i]), axis=1)
        
        return p0
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : Params, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose"""
        diff = jnp.stack(xy[0 : self._n]) - jnp.stack(xy[self._n : ])

        lamb   = jnp.exp(params.loglamb)
        sigma  = jnp.exp(params.logsigma)
        sigma2 = jnp.squeeze(sigma * sigma)

        nu = self.nu
        scale = diff / lamb
        
        r2 = jnp.dot(scale, scale)
        beta = jnp.sqrt(2.0 * nu)
        br2  = beta * beta * r2
        br2 = jnp.squeeze(br2)
        
        br_switch = 1e-10
        
        if nu == 0.5:
            
            br = jnp.sqrt(br2)
            k = sigma2 * jnp.exp(-br)
            
        elif nu == 1.5:
            
            def _series3_2(op):
                
                br2, sigma2 = op
                
                return sigma2 * (1.0 - 0.5 * br2)

            def _exact3_2(op):
                
                br2, sigma2 = op
                
                br = jnp.sqrt(br2)
                
                return sigma2 * (1.0 + br) * jnp.exp(-br)
            
            op = (br2, sigma2)
            
            k = lax.cond(br2 < br_switch*br_switch, _series3_2, _exact3_2, op)
            
        elif nu == 2.5:
            
            def _series5_2(op):
                
                br2, sigma2 = op
                
                return sigma2 * (1.0 - (1.0/6.0)*br2 + (1.0/72.0)*(br2*br2))

            def _exact5_2(op):
                
                br2, sigma2 = op
                
                br = jnp.sqrt(br2)
                P  = 1.0 + br + (br*br)/3.0
                
                return sigma2 * P * jnp.exp(-br)
            
            op = (br2, sigma2)
            
            k = lax.cond(br2 < br_switch*br_switch, _series5_2, _exact5_2, op)
            
        elif nu == 3.5:
            
            def _series7_2(op):
                
                br2, sigma2 = op
                
                return sigma2 * (1.0 - 0.1 * br2 + (1.0/120.0) * (br2 * br2) - (1.0/720.0) * (br2 * br2 * br2))

            def _exact7_2(op):
                
                br2, sigma2 = op
                
                br = jnp.sqrt(br2)
                P  = (1.0 + br + 2.0 * (br * br) / 5.0 + (br * br * br) / 15.0)
                
                return sigma2 * P * jnp.exp(-br)
            
            op = (br2, sigma2)
            
            k = lax.cond(br2 < br_switch * br_switch, _series7_2, _exact7_2, op)

        elif nu == 4.5:

            def _series9_2(op):

                br2, sigma2 = op

                br4 = br2 * br2
                br6 = br4 * br2

                return sigma2 * (1.0 - (1.0/14.0) * br2 + (1.0/280.0)  * br4 - (1.0/5040.0) * br6
                )

            def _exact9_2(op):
                br2, sigma2 = op

                br = jnp.sqrt(br2)
                P  = (1.0 + br + (3.0/7.0)  * (br*br) + (2.0/21.0) * (br*br*br) + (1.0/105.0)* (br*br*br*br))

                return sigma2 * P * jnp.exp(-br)

            op = (br2, sigma2)

            k = lax.cond(br2 < br_switch * br_switch, _series9_2, _exact9_2, op)
            
        elif _is_half_integer_py(nu):
                    
            p = int(round(2.0 * nu))
            p_half = p // 2

            def _series_halfint(op):
                
                br2, sigma2 = op
                
                max_terms = 10

                s       = 1.0
                denom   = 1.0
                br2_pow = 1.0
                jfact   = 1.0
                sign    = 1.0
                pow4    = 1.0


                def body(j, carry):
                    
                    s, br2_pow, jfact, sign, pow4 = carry
                    br2_pow = br2_pow * br2
                    jfact   = jfact   * j
                    sign    = -sign
                    pow4    = pow4    * 4.0

                    denom = lax.fori_loop(1, j+1, lambda m, d: d * (float(nu) - m), 1.0)

                    term = sign * br2_pow / (pow4 * jfact * denom)
                    return (s + term, br2_pow, jfact, sign, pow4)

                s, br2_pow, jfact, sign, pow4 = lax.fori_loop(1, p_half+1, body, (s, br2_pow, jfact, sign, pow4))
                
                return sigma2 * s

            def _exact_halfint(op):
                
                br2, sigma2 = op

                br   = jnp.sqrt(br2)
                dt   = br.dtype

                a = jnp.zeros((p_half + 1, ), dt).at[0].set(1.0)

                def body(k, a_curr):
                    prev = a_curr[k-1]
                    ratio = (2.0 * (p_half - k + 1)) / (k * (2*p_half - k + 1))
                    return a_curr.at[k].set(prev * ratio)

                a = lax.fori_loop(1, p_half+1, body, a)

                P = 0.0
                for k in range(p_half, -1, -1):
                    P = P * br + a[k]

                return sigma2 * P * jnp.exp(-br)

            op = (br2, sigma2)
            
            k  = lax.cond(br2 < br_switch * br_switch, _series_halfint, _exact_halfint, op)
            
        else:

            def _S_series_general(op):
                
                br2, sigma2, nu = op
                
                max_terms = 10
                s       = 1.0
                denom   = 1.0
                br2_pow = 1.0
                jfact   = 1.0
                sign    = 1.0
                pow4 = 1.0

                def body_fun(j, carry):
                    s, denom, br2_pow, jfact, sign, pow4 = carry

                    br2_pow = br2_pow * br2
                    sign    = -sign
                    denom   = denom * (nu - j)
                    jfact   = jfact * j
                    pow4 = pow4 * 4.0
                    
                    def use_term(args):
                        sign, jfact, denom, s_in, br2_pow_in, pow4_in = args
                        c = sign / (pow4_in * jfact * denom)
                        return s_in + c * br2_pow_in

                    def skip_term(args):
                        (_, _, _, s_in, _, _) = args
                        return s_in

                    s = lax.cond(nu - j > 0,
                                 use_term,
                                 skip_term,
                                 operand=(sign, jfact, denom, s, br2_pow, pow4))

                    return (s, denom, br2_pow, jfact, sign, pow4)

                s, denom, br2_pow, jfact, sign, pow4 = lax.fori_loop(
                    1, max_terms + 1, body_fun, (s, denom, br2_pow, jfact, sign, pow4)
                )

                return sigma2 * s

            def _S_exact_general(op):
                
                br2, sigma2, nu = op
                
                br = jnp.sqrt(br2)
                S  = self._Snu(br)
                logpref = jnp.log(sigma2) + (1.0 - nu) * jnp.log(2.0) - gammaln(nu)
                
                return jnp.exp(logpref) * S

            op = (br2, sigma2, nu)
            
            k  = lax.cond(br2 < br_switch * br_switch, _S_series_general, _S_exact_general, op)

        return k

class MaternKernel_nD_multi(MaternKernel):
    """The automatic differentiation support for Matern kernel.
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)
    
class RBFKernel(Kernel):
    """The General RBF kernels
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    :var prior_lambda: Prior_Info -- The prior for lambda.
    :var prior_sigma: Prior_Info -- The prior for sigma.
    """
    
    prior_lambda : List[Prior_Info]
    prior_sigma : Prior_Info

    def __init__(self, n, prior_lambda = None, prior_sigma = None):
        """Initialization with given paramters"""
        self._Kernel_n = 1
        self._n = n
        self.prior_lambda = prior_lambda
        self.prior_sigma = prior_sigma
        return
    
        
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        diff = x1 - y1
        
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)
        sigma = jnp.exp(params.logsigma)
        sigma2 = sigma * sigma
        
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        return sigma2 * jnp.squeeze(jnp.exp(sqdist))
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
        sum_p += jnp.sum(jnp.log(self.prior_sigma.Prior_Possibility(sigma)))
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter, but with the log of the parameters"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
            sum_p += params.loglamb[i]
        sum_p += jnp.sum(jnp.log(self.prior_sigma.Prior_Possibility(sigma)))
        sum_p += params.logsigma
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the prior"""
        
        keys = jax.random.split(key, len(self.prior_lambda) + 1)
        
        p = []
        
        for i in range(len(self.prior_lambda)):
            p.append(jnp.log(self.prior_lambda[i].Prior_Gen(keys[i], shape)))
            
        p.append(jnp.log(self.prior_sigma.Prior_Gen(keys[len(self.prior_lambda)], shape)))
        
        p0 = np.array(p[0])
        for i in range(1, len(p)):
            p0 = np.concatenate((p0, p[i]), axis=1)
        
        return p0
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : Params, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose"""
        diff = jnp.stack(xy[0 : self._n]) - jnp.stack(xy[self._n : ])
        
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)
        sigma = jnp.exp(params.logsigma)
        sigma2 = sigma * sigma
        
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        return jnp.squeeze(sigma2 * jnp.exp(sqdist))
        
class RBFKernel_nD_multi(RBFKernel):
    """The automatic differentiation support for RBF kernel.
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """"Calculate kernel for different X with derivatives for the second variable"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """"Calculate kernel for different X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

class Lambda_RBFKernel(Kernel):
    """The Lambda RBF kernels, which only has the lengthscale parameter, and the variance is set to 1.0.
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    :var prior_lambda: Prior_Info -- The prior for lambda.
    """
    
    prior_lambda : List[Prior_Info]

    def __init__(self, n, prior_lambda = None):
        """Initialization with given paramters"""
        self._Kernel_n = 1
        self._n = n
        self.prior_lambda = prior_lambda
        return
    
        
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        diff = x1 - y1
        
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)
        
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        return jnp.squeeze(jnp.exp(sqdist))
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter"""
        
        lamb = jnp.exp(params.loglamb)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter, but with the log of the parameters"""
        
        lamb = jnp.exp(params.loglamb)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
            sum_p += params.loglamb[i]
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the prior distribution"""
        
        keys = jax.random.split(key, len(self.prior_lambda) + 1)
        
        p = []
        
        for i in range(len(self.prior_lambda)):
            p.append(jnp.log(self.prior_lambda[i].Prior_Gen(keys[i], shape)))
            
        
        p0 = np.array(p[0])
        for i in range(1, len(p)):
            p0 = np.concatenate((p0, p[i]), axis=1)
        
        return p0
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : Params, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose"""
        diff = jnp.stack(xy[0 : self._n]) - jnp.stack(xy[self._n : ])
        
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)
        
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        return jnp.squeeze(jnp.exp(sqdist))
        
class Lambda_RBFKernel_nD_multi(Lambda_RBFKernel):
    """The automatic differentiation support for Lambda RBF kernel.
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)
    
class RBFKernel_log(Kernel):
    """The General RBF kernels with log filter
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    :var prior_lambda: Prior_Info -- The prior for lambda.
    :var prior_sigma: Prior_Info -- The prior for sigma.
    """
    
    prior_lambda : List[Prior_Info]
    prior_sigma : Prior_Info

    def __init__(self, n, prior_lambda = None, prior_sigma = None):
        """Initialization with given paramters"""
        self._Kernel_n = 1
        self._n = n
        self.prior_lambda = prior_lambda
        self.prior_sigma = prior_sigma
        return
    
        
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        log_x1 = jnp.log(x1)
        log_y1 = jnp.log(y1)
        diff = log_x1 - log_y1
        
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)
        sigma = jnp.exp(params.logsigma)
        sigma2 = sigma * sigma
        
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        return sigma2 * jnp.squeeze(jnp.exp(sqdist))
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
        sum_p += jnp.sum(jnp.log(self.prior_sigma.Prior_Possibility(sigma)))
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter, but with the log of the parameters"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
            sum_p += params.loglamb[i]
        sum_p += jnp.sum(jnp.log(self.prior_sigma.Prior_Possibility(sigma)))
        sum_p += params.logsigma
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the prior distribution"""
        
        keys = jax.random.split(key, len(self.prior_lambda) + 1)
        
        p = []
        
        for i in range(len(self.prior_lambda)):
            p.append(jnp.log(self.prior_lambda[i].Prior_Gen(keys[i], shape)))
            
        p.append(jnp.log(self.prior_sigma.Prior_Gen(keys[len(self.prior_lambda)], shape)))
        
        p0 = np.array(p[0])
        for i in range(1, len(p)):
            p0 = np.concatenate((p0, p[i]), axis=1)
        
        return p0
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : Params, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose"""
        log_x1 = jnp.log(jnp.stack(xy[0 : self._n]))
        log_y1 = jnp.log(jnp.stack(xy[self._n : ]))

        diff = log_x1 - log_y1
        
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)
        sigma = jnp.exp(params.logsigma)
        sigma2 = sigma * sigma
        
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        return jnp.squeeze(sigma2 * jnp.exp(sqdist))
        
class RBFKernel_log_nD_multi(RBFKernel_log):
    """The automatic differentiation support for RBF kernel with log filter.
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)
    
class RBFKernel_nD_multi_input_derivative(RBFKernel):
    """The RBF kernels with automatic differentiation support with fixed block input for derivatives.
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)


    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)


    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)

    @partial(jit, static_argnames=['self', 'orderm_input'])
    def kernel_sameX_input_derivative(self, params : Params, X : jnp.ndarray, orderm_input : jnp.ndarray):
        """Calculate kernel for same X"""
        #orderm_input.shape = (D, D, 2d)
        for i in range(len(orderm_input)):
            for j in range(len(orderm_input[0])):
                if j == 0:
                    arrp = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm_input[i][0][:], *(tuple(x) + tuple(y))))(X))(X)
                else :
                    z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm_input[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                    arrp = jnp.concatenate((arrp, z), axis=1)
            if i == 0:
                arr = jnp.array(arrp)
            else:
                arr = jnp.concatenate((arr, arrp), axis=0)
        return arr

    @partial(jit, static_argnames=['self', 'orderm_input'])
    def kernel_diffX_input_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm_input : jnp.ndarray):
        """Calculate kernel for X and Xstar"""
        for i in range(len(orderm_input)):
            for j in range(len(orderm_input[0])):
                if j == 0:
                    arrp = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm_input[i][0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                else :
                    z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm_input[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                    arrp = jnp.concatenate((arrp, z), axis=1)
            if i == 0:
                arr = jnp.array(arrp)
            else:
                arr = jnp.concatenate((arr, arrp), axis=0)
        return arr
    
    # Should be (4*Xstar) * (4*Xstar)
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Make the correlated derivative kernel for same X"""
        for i in range(len(orderm)):
            for j in range(len(orderm[0])):
                if j == 0:
                    arrp = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][0][:], *(tuple(x) + tuple(y))))(X))(X)
                else :
                    z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                    arrp = jnp.concatenate((arrp, z), axis=1)
            if i == 0:
                arr = jnp.array(arrp)
            else:
                arr = jnp.concatenate((arr, arrp), axis=0)
        return arr

    @partial(jit, static_argnames=['self', 'order_input', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order_input : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on first variable for X and Xstar"""
        orderm = np.zeros((len(order), len(order_input), self._n + self._n), np.int64)
        for i in range(len(order)):
            for j in range(len(order_input)):
                for k in range(self._n):
                    orderm[i, j, k] = order[i][k]
                    orderm[i, j, k + self._n] = order_input[j][k]
        orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))      
        
        for i in range(len(orderm)):
            for j in range(len(orderm[0])):
                if j == 0:
                    arrp = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                else :
                    z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                    arrp = jnp.concatenate((arrp, z), axis=1)
            if i == 0:
                arr = jnp.array(arrp)
            else:
                arr = jnp.concatenate((arr, arrp), axis=0)
        return arr
    
    # Should be X * (4*Xstar)
    @partial(jit, static_argnames=['self', 'order_input', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order_input : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on second variable for X and Xstar"""
        orderm = np.zeros((len(order_input), len(order), self._n + self._n), np.int64)
        for i in range(len(order_input)):
            for j in range(len(order)):
                for k in range(self._n):
                    orderm[i, j, k] = order_input[i][k]
                    orderm[i, j, k + self._n] = order[j][k]
        orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))            
                    
        for i in range(len(orderm)):
            for j in range(len(orderm[0])):
                if j == 0:
                    arrp = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                else :
                    z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                    arrp = jnp.concatenate((arrp, z), axis=1)
            if i == 0:
                arr = jnp.array(arrp)
            else:
                arr = jnp.concatenate((arr, arrp), axis=0)
        return arr
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Make the correlated derivative kernel on first and second variable for X and Xstar"""
        for i in range(len(orderm)):
            for j in range(len(orderm[0])):
                if j == 0:
                    arrp = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                else :
                    z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                    arrp = jnp.concatenate((arrp, z), axis=1)
            if i == 0:
                arr = jnp.array(arrp)
            else:
                arr = jnp.concatenate((arr, arrp), axis=0)
        return arr

class RBFKernel_nD_multi_input_derivative_flexible(RBFKernel):
    """The RBF kernels with automatic differentiation support with flexible input for derivatives.
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)


    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)


    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)

    @partial(jit, static_argnames=['self', 'orderm_input'])
    def kernel_sameX_input_derivative(self, params : Params, X : jnp.ndarray, orderm_input : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable with flexible input for derivatives"""
        #orderm_input.shape = (N, N, 2d)
        N = X.shape[0]
        arr = []

        for i in range(N):
            row = []
            for j in range(N):
                xi = X[i]
                xj = X[j]
                order_ij = orderm_input[i][j]
                val = self.derivative_kernel_12(params, order_ij, *(tuple(xi) + tuple(xj)))
                row.append(val)
            arr.append(jnp.stack(row, axis=0))  # shape: (N, )

        return jnp.stack(arr, axis=0)  # shape: (N, N)

    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_input_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for X and Xstar with derivatives for the first and second variable with flexible input for derivatives"""
        #orderm.shape = (N, N^*, 2d)
        N = X.shape[0]
        M = Xstar.shape[0]
        arr = []

        for i in range(N):
            row = []
            for j in range(M):
                xi = X[i]
                xj = Xstar[j]
                order_ij = orderm[i][j]
                val = self.derivative_kernel_12(params, order_ij, *(tuple(xi) + tuple(xj)))
                row.append(val)
            arr.append(jnp.stack(row, axis=0))  # shape: (M, )

        return jnp.stack(arr, axis=0)  # shape: (N, M)
    
    # Should be (4*Xstar) * (4*Xstar)
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Make the correlated derivative kernel for same X"""
        N = X.shape[0]
        arr = []

        for i in range(N):
            row = []
            for j in range(N):
                xi = X[i]
                xj = X[j]
                order_ij = orderm[i][j]
                val = self.derivative_kernel_12(params, order_ij, *(tuple(xi) + tuple(xj)))
                row.append(val)
            arr.append(jnp.stack(row, axis=0))  # shape: (N, )

        return jnp.stack(arr, axis=0)  # shape: (N, N)

    @partial(jit, static_argnames=['self', 'order_input', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order_input : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on first variable for X and Xstar"""
        orderm = np.zeros((len(order), len(order_input), self._n + self._n), np.int64)
        for i in range(len(order)):
            for j in range(len(order_input)):
                for k in range(self._n):
                    orderm[i, j, k] = order[i][k]
                    orderm[i, j, k + self._n] = order_input[j][k]
        orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))      
        
        N = X.shape[0]
        M = Xstar.shape[0]
        arr = []

        for i in range(N):
            row = []
            for j in range(M):
                xi = X[i]
                xj = Xstar[j]
                order_ij = orderm[i][j]
                val = self.derivative_kernel_12(params, order_ij, *(tuple(xi) + tuple(xj)))
                row.append(val)
            arr.append(jnp.stack(row, axis=0))  # shape: (M, )

        return jnp.stack(arr, axis=0)  # shape: (N, M)
    
    # Should be X * (4*Xstar)
    @partial(jit, static_argnames=['self', 'order_input', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order_input : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on second variable for X and Xstar"""
        orderm = np.zeros((len(order_input), len(order), self._n + self._n), np.int64)
        for i in range(len(order_input)):
            for j in range(len(order)):
                for k in range(self._n):
                    orderm[i, j, k] = order_input[i][k]
                    orderm[i, j, k + self._n] = order[j][k]
        orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))            
        
        N = X.shape[0]
        M = Xstar.shape[0]
        arr = []

        for i in range(N):
            row = []
            for j in range(M):
                xi = X[i]
                xj = Xstar[j]
                order_ij = orderm[i][j]
                val = self.derivative_kernel_12(params, order_ij, *(tuple(xi) + tuple(xj)))
                row.append(val)
            arr.append(jnp.stack(row, axis=0))  # shape: (M, )

        return jnp.stack(arr, axis=0)  # shape: (N, M)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Make the correlated derivative kernel on first and second variable for X and Xstar"""
        N = X.shape[0]
        M = Xstar.shape[0]
        arr = []

        for i in range(N):
            row = []
            for j in range(M):
                xi = X[i]
                xj = Xstar[j]
                order_ij = orderm[i][j]
                val = self.derivative_kernel_12(params, order_ij, *(tuple(xi) + tuple(xj)))
                row.append(val)
            arr.append(jnp.stack(row, axis=0))  # shape: (M, )

        return jnp.stack(arr, axis=0)  # shape: (N, M)
    
class RQKernel(Kernel):
    """The Rational Quadratic kernel
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n : jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    :var prior_lambda: Prior_Info -- The prior for lambda.
    :var prior_sigma: Prior_Info -- The prior for sigma.
    :var prior_alpha: Prior_Info -- The prior for alpha.
    """

    prior_lambda : List[Prior_Info]
    prior_sigma : Prior_Info
    prior_alpha : Prior_Info
        
        
    def __init__(self, n : jnp.int32, prior_lambda = None, prior_sigma = None, prior_alpha = None):
        """Initialization with given paramters"""
        self._Kernel_n = 1
        self._n = n
        self.prior_lambda = prior_lambda
        self.prior_sigma = prior_sigma
        self.prior_alpha = prior_alpha
          
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        diff = x1 - y1
        
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)
        sigma = jnp.exp(params.logsigma)
        sigma2 = sigma * sigma
        alpha = jnp.exp(params.logalpha)
        
        sqdist = 0.5 * jnp.inner(jnp.multiply(diff, jnp.multiply(lamb2inv, 1.0 / alpha)), diff)
        return jnp.squeeze(sigma2  * jnp.power(1.0 + sqdist, - 1.0 * alpha))
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        alpha = jnp.exp(params.logalpha)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
        sum_p += jnp.sum(jnp.log(self.prior_sigma.Prior_Possibility(sigma)))
        sum_p += jnp.sum(jnp.log(self.prior_alpha.Prior_Possibility(alpha)))
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter, but with the log of the parameters"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        alpha = jnp.exp(params.logalpha)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
            sum_p += params.loglamb[i]
        sum_p += jnp.sum(jnp.log(self.prior_sigma.Prior_Possibility(sigma)))
        sum_p += params.logsigma
        sum_p += jnp.sum(jnp.log(self.prior_alpha.Prior_Possibility(alpha)))
        sum_p += params.logalpha
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the prior distribution"""
        
        keys = jax.random.split(key, len(self.prior_lambda) + 2)
        
        p = []
        
        for i in range(len(self.prior_lambda)):
            p.append(jnp.log(self.prior_lambda[i].Prior_Gen(keys[i], shape)))
            
        p.append(jnp.log(self.prior_sigma.Prior_Gen(keys[len(self.prior_lambda)], shape)))
        p.append(jnp.log(self.prior_alpha.Prior_Gen(keys[len(self.prior_lambda) + 1], shape)))
        
        p0 = np.array(p[0])
        for i in range(1, len(p)):
            p0 = np.concatenate((p0, p[i]), axis=1)
        
        return p0
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : Params, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose"""
        diff = jnp.stack(xy[0 : self._n]) - jnp.stack(xy[self._n : ])
        
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)
        sigma = jnp.exp(params.logsigma)
        sigma2 = sigma * sigma
        alpha = jnp.exp(params.logalpha)
        
        sqdist = 0.5 * jnp.inner(jnp.multiply(diff, jnp.multiply(lamb2inv, 1.0 / alpha)), diff)
        return jnp.squeeze(sigma2 * jnp.power(1.0 + sqdist, - 1.0 * alpha))
    
class RQKernel_nD_multi(RQKernel):
    """Automatic differentiation support for Rational Quadratic kernel.
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """"Calculate kernel for different X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

class SymmetricSingleKernel(Kernel):
    """Symmetrized Single kernel which satisfies k(x,x') = k(Rx, Rx') under reflection of a specified coordinate axis.
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of the kernels.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _single_kernel: Kernel -- The single kernel which satisfies k(x,x') = k(Rx, Rx')
    :var _symmetry_axis: int -- The specified axis of symmetry. Default value is 0.
    """
    _single_kernel: Kernel
    _symmetry_axis: int
    
        
    def __init__(self, n: jnp.int32, single_kernel, symmetry_axis: int = 0):
        """Initialization with given paramters"""
        self._Kernel_n = 1
        self._n = n
        self._single_kernel = single_kernel
        self._symmetry_axis = int(symmetry_axis)
    
    """Getters and Setters for the instance variables"""        
    @property
    def single_kernel(self):
        return self._single_kernel
    
    @single_kernel.setter
    def single_kernel(self, single_kernel_value):
        self._single_kernel = single_kernel_value
       
    @property
    def symmetry_axis(self):
        return self._symmetry_axis

    @symmetry_axis.setter
    def symmetry_axis(self, symmetry_axis_value):
        self._symmetry_axis = symmetry_axis_value
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose."""
        
        axis = self._symmetry_axis

        y1_reflected = y1.at[axis].set(-y1[axis])

        result = 0.5 * (self._single_kernel.covfn_train(params, x1, y1) + self._single_kernel.covfn_train(params, x1, y1_reflected))

        return jnp.squeeze(result)
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each kernel"""

        return self._single_kernel.log_prior(params)
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter, but with the log of the parameters"""

        return self._single_kernel.log_prior_sampling(params)
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the kernel"""

        return self._single_kernel.samples_make(key, shape)
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : PyTreeNode, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose."""
    
        x1 = jnp.stack(xy[0 : self._n])
        y1 = jnp.stack(xy[self._n : ])

        axis = self._symmetry_axis

        y1_reflected = y1.at[axis].set(-y1[axis])

        result = 0.5 * (self._single_kernel.covfn(params, *x1, *y1) + self._single_kernel.covfn(params, *x1, *y1_reflected))

        return jnp.squeeze(result)
    
class SymmetricSingleKernel_nD_multi(SymmetricSingleKernel):
    """Automatic differentiation support for the SymmetricSingleKernel.
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={self._n + i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        eval_s = ""
        for i in range(self._n + self._n - 1, self._n - 1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.derivative_kernel_1"
        for i in range(self._n, self._n + self._n):
            eval_s += "".join([f", argnums={i + 2})"]*order_array[i])
        return eval(eval_s)(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)
    
class SymmetricGeneralKernel(Kernel):
    """Symmetrized general kernel under reflection of a specified coordinate axis.
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of the kernels.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _single_kernel: Kernel -- The general single kernel.
    :var _symmetry_axis: int -- The specified axis of symmetry. Default value is 0.
    """
    _single_kernel: Kernel
    _symmetry_axis: int
    
        
    def __init__(self, n: jnp.int32, single_kernel, symmetry_axis: int = 0):
        """Initialization with given paramters"""
        self._Kernel_n = 1
        self._n = n
        self._single_kernel = single_kernel
        self._symmetry_axis = int(symmetry_axis)
    
    """Getters and Setters for the instance variables"""        
    @property
    def single_kernel(self):
        return self._single_kernel
    
    @single_kernel.setter
    def single_kernel(self, single_kernel_value):
        self._single_kernel = single_kernel_value
       
    @property
    def symmetry_axis(self):
        return self._symmetry_axis

    @symmetry_axis.setter
    def symmetry_axis(self, symmetry_axis_value):
        self._symmetry_axis = symmetry_axis_value
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose."""
        
        axis = self._symmetry_axis

        x1_reflected = x1.at[axis].set(-x1[axis])
        y1_reflected = y1.at[axis].set(-y1[axis])

        result = 0.25 * (
            self._single_kernel.covfn_train(params, x1, y1)
            + self._single_kernel.covfn_train(params, x1_reflected, y1)
            + self._single_kernel.covfn_train(params, x1, y1_reflected)
            + self._single_kernel.covfn_train(params, x1_reflected, y1_reflected)
        )

        return jnp.squeeze(result)
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each kernel"""

        return self._single_kernel.log_prior(params)
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each parameter, but with the log of the parameters"""

        return self._single_kernel.log_prior_sampling(params)
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the kernel"""

        return self._single_kernel.samples_make(key, shape)
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : PyTreeNode, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose."""
    
        x1 = jnp.stack(xy[0 : self._n])
        y1 = jnp.stack(xy[self._n : ])

        axis = self._symmetry_axis

        x1_reflected = x1.at[axis].set(-x1[axis])
        y1_reflected = y1.at[axis].set(-y1[axis])

        result = 0.25 * (
            self._single_kernel.covfn(params, *x1, *y1)
            + self._single_kernel.covfn(params, *x1_reflected, *y1)
            + self._single_kernel.covfn(params, *x1, *y1_reflected)
            + self._single_kernel.covfn(params, *x1_reflected, *y1_reflected)
        )

        return jnp.squeeze(result)
    
class SymmetricGeneralKernel_nD_multi(SymmetricGeneralKernel):
    """Automatic differentiation support for the SymmetricGeneralKernel.
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={self._n + i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        eval_s = ""
        for i in range(self._n + self._n - 1, self._n - 1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.derivative_kernel_1"
        for i in range(self._n, self._n + self._n):
            eval_s += "".join([f", argnums={i + 2})"]*order_array[i])
        return eval(eval_s)(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows) 
    
class multi_CSKernel(Kernel):
    """The multi Change Surface kernel with multi kernels
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of the kernels.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _cent_points: jnp.ndarray -- The center point for each kernel
    :var _weights: jnp.ndarray -- The coefficient for each kernel
    :var _smearing: jnp.ndarray -- The exponential factor on each kernel
    :var _kernels: list of Kernel -- The (sub-)kernels inside of the kernel.
    :var _params_mapping: list of int -- The mapping from the kernel index to the parameter index in the Params class. If None, it will be set to the default mapping (0, 1, ..., Kernel_n - 1).
    """

    _kernels : List[Kernel]
    _params_mapping : jnp.ndarray
    _cent_points: jnp.ndarray
    _weights: jnp.ndarray
    _smearing: jnp.ndarray
    
        
    def __init__(self, Kernel_n: jnp.int32, n: jnp.int32, cent_points: jnp.ndarray, weights: jnp.ndarray, smearing: jnp.ndarray, kernels, params_mapping: list = None):
        """Initialization with given paramters"""
        self._Kernel_n = Kernel_n
        self._n = n
        self._cent_points = jnp.array(cent_points)
        self._weights = jnp.array(weights)
        self._smearing = jnp.array(smearing)
        self._kernels = kernels
        
        if params_mapping is None:
            self._params_mapping = list(range(int(Kernel_n)))
        else:
            self._params_mapping = list(params_mapping)
    
    """Getters and Setters for the instance variables"""
    
    @property
    def params_mapping(self):
        return self._params_mapping
    
    @params_mapping.setter
    def params_mapping(self, params_mapping_value):
        self._params_mapping = params_mapping_value
        
    @property
    def cent_points(self):
        return self._cent_points
    
    @cent_points.setter
    def cent_points(self,cent_points_value):
        self._cent_points = cent_points_value
    
    @property
    def weights(self):
        return self._weights
    
    @weights.setter
    def weights(self, weights_value):
        self._weights = weights_value
        
    @property
    def smearing(self):
        return self._smearing
    
    @smearing.setter
    def smearing(self,smearing_value):
        self._smearing = smearing_value
        
    @property
    def kernels(self):
        return self._kernels
    
    @kernels.setter
    def kernels(self, kernels_value):
        self._kernels = kernels_value
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose with optimized gating and stabilization."""
    
        diff_x = x1 - self._cent_points
        diff_y = y1 - self._cent_points

        distx1_sq = jnp.sum(jnp.square(diff_x / self._smearing), axis=1)
        disty1_sq = jnp.sum(jnp.square(diff_y / self._smearing), axis=1)

        logits_x = jnp.log(self._weights) - distx1_sq
        logits_y = jnp.log(self._weights) - disty1_sq

        sigx1 = jax.nn.softmax(logits_x)
        sigy1 = jax.nn.softmax(logits_y)

        kernel_results = jnp.stack([
            self._kernels[i].covfn_train(params.params_list[self.params_mapping[i]], x1, y1)
            for i in range(len(self._kernels))
        ])

        result = jnp.dot(kernel_results, sigx1 * sigy1)

        return jnp.squeeze(result)
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each kernel"""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            sum_p += self._kernels[i].log_prior(params.params_list[self.params_mapping[i]])
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for sampling the kernel parameters, which is the sum of the log prior for each kernel"""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            sum_p += self._kernels[i].log_prior_sampling(params.params_list[self.params_mapping[i]])
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the kernel"""
        
        keys = jax.random.split(key, self._Kernel_n)
        
        p0 = self._kernels[0].samples_make(keys[0], shape)
        for i in range(1, self._Kernel_n):
            p0 = jnp.concatenate((p0, self._kernels[i].samples_make(keys[i], shape)), axis=1)
            
        return p0
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : PyTreeNode, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose with optimized gating and stabilization."""
    
        x1 = jnp.stack(xy[0 : self._n])
        y1 = jnp.stack(xy[self._n : ])

        diff_x = x1 - self._cent_points
        diff_y = y1 - self._cent_points

        distx1_sq = jnp.sum(jnp.square(diff_x / self._smearing), axis=1)
        disty1_sq = jnp.sum(jnp.square(diff_y / self._smearing), axis=1)

        logits_x = jnp.log(self._weights) - distx1_sq
        logits_y = jnp.log(self._weights) - disty1_sq

        sigx1 = jax.nn.softmax(logits_x)
        sigy1 = jax.nn.softmax(logits_y)

        kernel_results = jnp.stack([
            self._kernels[i].covfn(params.params_list[self.params_mapping[i]], *xy)
            for i in range(len(self._kernels))
        ])

        result = jnp.dot(kernel_results, sigx1 * sigy1)

        return jnp.squeeze(result)
    
class multi_CSKernel_nD_multi(multi_CSKernel):
    """Automatic differentiation support for the multi Change Surface kernel with multi kernels.
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={self._n + i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        eval_s = ""
        for i in range(self._n + self._n - 1, self._n - 1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.derivative_kernel_1"
        for i in range(self._n, self._n + self._n):
            eval_s += "".join([f", argnums={i + 2})"]*order_array[i])
        return eval(eval_s)(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)
    
class multi_CSKernel_flexible(Kernel):
    """The multi Change Surface kernel with multi kernels with flexible state
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of the kernels.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _kernels: List[Kernel] -- The (sub-)kernels inside of the kernel.
    :var prior_cent_points: Prior_Info -- The prior for cent_points.
    :var prior_weights: Prior_Info -- The prior for weights.
    :var prior_smearing: Prior_Info -- The prior for smearing.
    """
    
    _kernels : List[Kernel]
    _params_mapping : jnp.ndarray
    prior_cent_points : List[Prior_Info]
    prior_weight : List[Prior_Info]
    prior_smearing : List[Prior_Info]
        
    def __init__(self, Kernel_n: jnp.int32, n: jnp.int32, kernels, prior_cent_points = None, prior_weight = None, prior_smearing = None, params_mapping: list = None):
        """Initialization with given paramters"""
        self._Kernel_n = Kernel_n
        self._n = n
        self._kernels = kernels
        self.prior_cent_points = prior_cent_points
        self.prior_weight = prior_weight
        self.prior_smearing = prior_smearing
        
        if params_mapping is None:
            self._params_mapping = list(range(int(Kernel_n)))
        else:
            self._params_mapping = list(params_mapping)
    
    """Getters and Setters for the instance variables"""
    
    @property
    def params_mapping(self):
        return self._params_mapping
    
    @params_mapping.setter
    def params_mapping(self, params_mapping_value):
        self._params_mapping = params_mapping_value
        
    @property
    def kernels(self):
        return self._kernels
    
    @kernels.setter
    def kernels(self, kernels_value):
        self._kernels = kernels_value
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params: PyTreeNode, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose with optimized gating and stabilization, and flexible state."""
        smearing = jnp.exp(params.smearing_list) 

        diff_x = (x1 - params.cent_points_list) / smearing
        diff_y = (y1 - params.cent_points_list) / smearing

        dist_x_sq = jnp.sum(jnp.square(diff_x), axis=1)
        dist_y_sq = jnp.sum(jnp.square(diff_y), axis=1)

        logits_x = params.weight_list - dist_x_sq
        logits_y = params.weight_list - dist_y_sq

        sigx1 = jax.nn.softmax(logits_x)
        sigy1 = jax.nn.softmax(logits_y)

        kernel_results = jnp.stack([
            self._kernels[i].covfn_train(params.params_list[self.params_mapping[i]], x1, y1)
            for i in range(len(self._kernels))
        ])

        result = jnp.dot(kernel_results, sigx1 * sigy1)

        return jnp.squeeze(result)
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each kernel and the log prior for the cent points, weights and smearing."""
        
        weight_list = jnp.exp(params.weight_list)
        smearing_list = jnp.exp(params.smearing_list)
        
        seen = set()
        sum_p = 0.0
        for i in range(self._Kernel_n):
            p_idx = self.params_mapping[i]
            if p_idx not in seen:
                sum_p += self._kernels[i].log_prior(params.params_list[self.params_mapping[p_idx]])
                seen.add(p_idx)
        
        for i in range(len(self.prior_cent_points)):
            for j in range(self._n):
                sum_p += jnp.log(self.prior_cent_points[i][j].Prior_Possibility(params.cent_points_list[i, j]))
            sum_p += jnp.log(self.prior_weight[i].Prior_Possibility(weight_list[i]))
            for j in range(self._n):
                sum_p += jnp.log(self.prior_smearing[i][j].Prior_Possibility(smearing_list[i, j]))
            
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for sampling the kernel parameters, which is the sum of the log prior for each kernel and the log prior for the cent points, weights and smearing, but with the log of the weights and smearing."""
        
        weight_list = jnp.exp(params.weight_list)
        smearing_list = jnp.exp(params.smearing_list)
        
        seen = set()
        sum_p = 0.0
        for i in range(self._Kernel_n):
            p_idx = self.params_mapping[i]
            if p_idx not in seen:
                sum_p += self._kernels[i].log_prior_sampling(params.params_list[self.params_mapping[p_idx]])
                seen.add(p_idx)
        
        for i in range(len(self.prior_cent_points)):
            for j in range(self._n):
                sum_p += jnp.log(self.prior_cent_points[i][j].Prior_Possibility(params.cent_points_list[i, j]))
            sum_p += jnp.log(self.prior_weight[i].Prior_Possibility(weight_list[i]))
            sum_p += params.weight_list[i]
            for j in range(self._n):
                sum_p += jnp.log(self.prior_smearing[i][j].Prior_Possibility(smearing_list[i, j]))
                sum_p += params.smearing_list[i, j]

            
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape: Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples for shared kernel parameters, centers, weights, and smearing."""

        # Representative kernel for each params_list index.
        mapping = list(self.params_mapping)
        kernel_indices = [mapping.index(i) for i in range(max(mapping) + 1)]
        n_params = len(kernel_indices)

        n_cent = len(self.prior_cent_points)
        n_weight = len(self.prior_weight)
        n_smearing = len(self.prior_smearing)

        keys = jax.random.split(key, n_params + self._n * n_cent + n_weight + self._n * n_smearing)

        p0 = self._kernels[kernel_indices[0]].samples_make(keys[0], shape)
        for i in range(1, n_params):
            p0 = jnp.concatenate((p0, self._kernels[kernel_indices[i]].samples_make(keys[i], shape)), axis=1)

        k = n_params

        for i in range(n_cent):
            for j in range(self._n):
                p0 = jnp.concatenate((p0, self.prior_cent_points[i][j].Prior_Gen(keys[k], shape)),axis=1)
                k += 1

        for i in range(n_weight):
            p0 = jnp.concatenate((p0, jnp.log(self.prior_weight[i].Prior_Gen(keys[k], shape))),axis=1)
            k += 1

        for i in range(n_smearing):
            for j in range(self._n):
                p0 = jnp.concatenate((p0, jnp.log(self.prior_smearing[i][j].Prior_Gen(keys[k], shape))),axis=1)
                k += 1

        return p0

    @partial(jit, static_argnames=['self'])
    def covfn(self, params : PyTreeNode, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose with optimized gating and stabilization, and flexible state."""
    
        x1 = jnp.stack(xy[0 : self._n])
        y1 = jnp.stack(xy[self._n : ])

        smearing = jnp.exp(params.smearing_list)  # Shape: (Kernels_n, dim)

        diff_x = (x1 - params.cent_points_list) / smearing
        diff_y = (y1 - params.cent_points_list) / smearing

        dist_x_sq = jnp.sum(jnp.square(diff_x), axis=1)
        dist_y_sq = jnp.sum(jnp.square(diff_y), axis=1)

        logits_x = params.weight_list - dist_x_sq
        logits_y = params.weight_list - dist_y_sq

        sigx1 = jax.nn.softmax(logits_x)
        sigy1 = jax.nn.softmax(logits_y)

        kernel_results = jnp.stack([
            self._kernels[i].covfn(params.params_list[self.params_mapping[i]], *xy)
            for i in range(len(self._kernels))
        ])

        result = jnp.dot(kernel_results, sigx1 * sigy1)

        return jnp.squeeze(result)
    
class multi_CSKernel_flexible_nD_multi(multi_CSKernel_flexible):
    """Automatic differentiation Support for the multi Change Surface kernel with flexible state
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={self._n + i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        eval_s = ""
        for i in range(self._n + self._n - 1, self._n - 1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.derivative_kernel_1"
        for i in range(self._n, self._n + self._n):
            eval_s += "".join([f", argnums={i + 2})"]*order_array[i])
        return eval(eval_s)(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

class trainable_multi_sum_Kernel(Kernel):
    """The trainable summed kernel with multi kernels, that will be trained with the Maximum Marginal Likelihood Estimation.
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of the kernels.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _coeffs: jnp.ndarray -- The coefficients for each kernel
    :var _kernels: list of Kernel -- The (sub-)kernels inside of the kernel.
    :var _S_delta: jnp.ndarray -- The data covariance matrix that will be compared with the summed kernel. (Target Matrix)
    :var _epsilon_M: jnp.ndarray -- The numerical artifact matrix for the summed kernel.
    :var _H: jnp.int64 -- The number of training sets.
    :var _X: jnp.ndarray -- The training points.
    :var _prior_coeff: List[Prior_Info] -- The prior information for the coefficients.
    :var _precomputed_fixed_matrices: List[jnp.ndarray] -- The precomputed fixed matrices for the summed kernel.
    :var _fixed_indices: jnp.ndarray -- The indices of the fixed kernels.
    :var _trainable_indices: jnp.ndarray -- The indices of the trainable kernels.
    """
    
    _kernels : List[Kernel]
    _S_delta : jnp.ndarray
    _epsilon_M : jnp.ndarray
    _H : jnp.int64
    _X : jnp.ndarray
    _prior_coeff : List[Prior_Info]
    _precomputed_fixed_matrices : List[jnp.ndarray]
        
    def __init__(self, Kernel_n: jnp.int32, n: jnp.int32, kernels, S_delta, epsilon_M, H, X, prior_coeff, fixed_indices=None):
        """Initialization with given paramters"""
        self._Kernel_n = Kernel_n
        self._n = n
        self._kernels = kernels
        self._S_delta = S_delta
        self._epsilon_M = epsilon_M
        self._H = H
        self._X = X
        self._prior_coeff = prior_coeff
        self._jit_vgLH_trainable = jit(value_and_grad(self.minuslogLH_trainable, 0))
        self._jit_vgPS_trainable = jit(value_and_grad(self.minuslogPS_trainable, 0))
        self._fixed_indices = jnp.array(fixed_indices) if fixed_indices is not None else jnp.array([], dtype=jnp.int32)
        all_indices = np.arange(Kernel_n)
        train_idx = [i for i in all_indices if i not in self._fixed_indices]
        self._trainable_indices = jnp.array(train_idx, dtype=jnp.int32)
        self._precomputed_fixed_matrices = self._precompute_fixed_kernels()
    
    """Getters and Setters for the instance variables"""
    
    
    def _precompute_fixed_kernels(self):
        """Precompute the kernel matrices for the fixed kernels to avoid redundant computation during training."""
        if len(self._fixed_indices) == 0:
            return jnp.array([])

        fixed_matrices = []
        for i in self._fixed_indices.tolist():
            matrix = jnp.squeeze(self._kernels[i].kernel_sameX(NoParams(empty=None), self._X))
            fixed_matrices.append(matrix)
            
        return jnp.stack(fixed_matrices)

    @property
    def kernels(self):
        return self._kernels
    
    @kernels.setter
    def kernels(self, kernels_value):
        self._kernels = kernels_value
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params: Params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate weighted sum kernel for training purpose."""

        kernel_results = jnp.stack([
            self._kernels[i].covfn_train(params.params_list[i], x1, y1)
            for i in range(self._Kernel_n)
        ])

        result = jnp.dot(jnp.squeeze(kernel_results), jnp.exp(params.coeff_list))

        return jnp.squeeze(result)
    
    @partial(jit, static_argnames=['self'])
    def minuslogLH_trainable(self, params : PyTreeNode) -> jnp.ndarray:
        """Calculate minus of the log marginal likelihood of the summed matrix compared to the target matrix."""
        
        all_coeffs = jnp.exp(params.coeff_list)
        
        trainable_matrices = jnp.stack([
            self._kernels[idx].kernel_sameX(params.params_list[idx], self._X)
            for idx in self._trainable_indices.tolist()
        ])
        
        K_tt = jnp.tensordot(all_coeffs[self._trainable_indices], trainable_matrices, axes=1)
    
        if len(self._fixed_indices) > 0:
            K_tt += jnp.tensordot(all_coeffs[self._fixed_indices], 
                                  self._precomputed_fixed_matrices, axes=1)
    
        c, low = cho_factor(K_tt + self._epsilon_M, lower=True)
        
        logdet_K = 2.0 * jnp.sum(jnp.log(jnp.diag(c)))
        
        inv_K_S = cho_solve((c, low), self._S_delta)
        trace_val = jnp.trace(inv_K_S)
        
        term1 = ((self._H - 1) / 2) * logdet_K
        term2 = ((self._H - 1) / 2) * trace_val
        
        return term1 + term2
    
    @partial(jit, static_argnames=['self'])
    def minuslogPS_trainable(self, params : PyTreeNode, prior_coeff = 1.0) -> jnp.ndarray:
        """Calculate minus of the log marginal posterior of the summed matrix compared to the target matrix."""
        
        log_prior_val = 0
        for i in range(self._Kernel_n):
            log_prior_val += self._kernels[i].log_prior(params.params_list[i])
            log_prior_val += jnp.log(self._prior_coeff[i].Prior_Possibility(jnp.exp(params.coeff_list[i])))

        return self.minuslogLH_trainable(params) - prior_coeff * log_prior_val
    
    def get_step_LH_trainable(self, step, opt_state):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogLH_trainable)"""
        params = self.get_params(opt_state)
        
        loss, grads = self._jit_vgLH_trainable(params)

        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads
    
    def get_step_PS_trainable(self, step, opt_state, prior_coeff):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogPS_trainable)"""
        params = self.get_params(opt_state)
        
        loss, grads = self._jit_vgPS_trainable(params, prior_coeff = 1.0)

        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads
    
    def get_train_LH_trainable(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, print_grad = False):
        """Train the model with the Maximum Marginal (Log)-Likelihood Estimation(MMLE). (minuslogLH_trainable)"""
        
        self.opt_init = opt_init
        self.opt_update = jit(opt_update)
        self.get_params = jit(get_params)
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)

        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_LH_trainable(i, opt_state)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        value = self.minuslogLH_trainable(params)
        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, params
    
    def get_train_PS_trainable(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, prior_coeff = 1.0, print_grad = False):
        """Train the model with the Maximum Marginal a Posterior Estimation(MMAP). (minuslogPS_trainable)"""
        
        self.opt_init = opt_init
        self.opt_update = jit(opt_update)
        self.get_params = jit(get_params)
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)

        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_PS_trainable(i, opt_state, prior_coeff)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        value = self.minuslogPS_trainable(params)
        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, params
        
    def get_step_LH_trainable_optax(self, step, params, opt_state):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogLH)"""
        loss, grads = self._jit_vgLH_trainable(params)

        params, opt_state = self.jitted_update(params, opt_state, grads)
        
        return loss, params, opt_state, grads
    
    def get_step_PS_trainable_optax(self, step, params, opt_state, prior_coeff):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogPS)"""
        loss, grads = self._jit_vgPS_trainable(params, prior_coeff = 1.0)
        
        params, opt_state = self.jitted_update(params, opt_state, grads)
        
        return loss, params, opt_state, grads
    
    
    def get_train_LH_trainable_optax(self, optimizer, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, print_grad = False):
        """Train the model with the Maximum Marginal (Log)-Likelihood Estimation(MMLE) with optax. (minuslogLH_trainable)"""
        
        self.optimizer = optimizer
        
        @jit
        def jitted_update(params, opt_state, grads):
            updates, opt_state = self.optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return params, opt_state
        
        self.jitted_update = jitted_update
        
        loss_array = np.zeros(num_steps+1, np.float64)
        
        opt_state = self.optimizer.init(init_params)
        params = init_params

        for i in range(num_steps + 1):
            value, params, opt_state, grads = self.get_step_LH_trainable_optax(i, params, opt_state)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        value = self.minuslogLH_trainable(params)
        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, params, opt_state
    
    def get_train_PS_trainable_optax(self, optimizer, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, prior_coeff = 1.0, print_grad = False):
        """Train the model with the Maximum Marginal a Posterior Estimation(MMAP) with optax. (minuslogPS_trainable)"""
        
        self.optimizer = optimizer
        
        @jit
        def jitted_update(params, opt_state, grads):
            updates, opt_state = self.optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return params, opt_state
        
        self.jitted_update = jitted_update
        
        loss_array = np.zeros(num_steps+1, np.float64)
        
        opt_state = self.optimizer.init(init_params)
        params = init_params

        for i in range(num_steps + 1):
            value, params, opt_state, grads = self.get_step_PS_trainable_optax(i, params, opt_state, prior_coeff)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        value = self.minuslogPS_trainable(params)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, params, opt_state
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params: Params, *xy) -> jnp.float64:
        """Calculate weighted sum kernel for test and automatic differentiation purpose."""

        kernel_results = jnp.stack([
            self._kernels[i].covfn(params.params_list[i], *xy)
            for i in range(self._Kernel_n)
        ])

        result = jnp.dot(jnp.squeeze(kernel_results), jnp.exp(params.coeff_list))

        return jnp.squeeze(result)


class trainable_dimension_specific_2D_polynomial_covariance_kernel(Kernel):
    """Coefficient covariance with fixed GP factors and trainable r_q.

    X is the common density grid, with shape (M,) or (M, 1).
    polynomial_order_array contains ALL basis orders, e.g. [0, 2].
    Training uses coefficient covariance blocks:
    K_a[i, j] = L(X[i]) @ diag(r_q(X[i], X[j])) @ L(X[j]).T

    S_delta is S_a, and epsilon_M is Sigma_MC_a (plus any chosen jitter).
    Both matrices have shape (N_basis*M, N_basis*M).
    coefficient_layout specifies their common coefficient-vector ordering:
    'density_major': (a_0(n_0), a_2(n_0), a_0(n_1), a_2(n_1), ...)
    'basis_major':   (a_0(all densities), a_2(all densities), ...)
    Basis indices follow polynomial_order_array exactly.

    EOS evaluation still accepts two-dimensional points:
    w(x) = L(x[n_1]).T @ phi(x[n_0]), with n_1 = 1 - n_0.
    k(x, y) = sum_q w_q(x) * w_q(y) * r_q(x[n_1], y[n_1]).

    Both product terms contribute to the covariance. Only the parameter
    objects in params.params_list are optimized; there are no sum weights.
    L_target_list and const_list are BEFORE L_transform_list, e.g. log(s)
    targets for an exp transform. Unspecified L entries are zero.

    L has shape (N_basis, N_correlation). There is one r_q parameter object
    per correlation kernel. Each transform must be JAX-compatible and
    elementwise. Supplied r_q covariance values are used without rescaling.
    """

    def __init__(self, n_0, polynomial_order_array, L_gp_indices, L_kernel_list, L_params_list, X, L_target_list, epsilon_list, correlation_kernel_list, S_delta, epsilon_M, H, L_transform_list=None, cov_target_list=None, const_list=None, coefficient_layout='density_major'):
        """Initialize using the supplied GP kernels and parameters."""

        self._Kernel_n = 1
        self._n = 2
        self.n_0 = index(n_0)
        self.n_1 = 1 - self.n_0

        if self.n_0 not in (0, 1):
            raise ValueError("n_0 must be 0 or 1.")

        orders = np.asarray(polynomial_order_array)
        if orders.ndim != 1 or orders.size == 0:
            raise ValueError("polynomial_order_array must be a non-empty 1D array.")
        if not np.issubdtype(orders.dtype, np.integer) or np.any(orders < 0):
            raise ValueError("Polynomial orders must be non-negative integers.")

        self.polynomial_order_array = jnp.array(orders, dtype=jnp.int32)
        # Fixed Python integer powers also support higher derivatives at zero.
        self._orders = tuple(int(power) for power in orders)
        self.N_basis = len(self._orders)

        self.coefficient_layout = coefficient_layout
        if self.coefficient_layout not in ('density_major', 'basis_major'):
            raise ValueError("coefficient_layout must be 'density_major' or 'basis_major'.")

        self.L_gp_indices = tuple((index(i), index(j)) for i, j in L_gp_indices)
        self.N_L = len(self.L_gp_indices)
        self.L_kernel_list = list(L_kernel_list)
        self.L_params_list = list(L_params_list)
        self.epsilon_list = list(epsilon_list)
        self.correlation_kernel_list = list(correlation_kernel_list)
        self.N_correlation = len(self.correlation_kernel_list)

        if self.N_correlation < 1:
            raise ValueError("Supply at least one correlation kernel.")
        for values in (self.L_kernel_list, self.L_params_list, L_target_list, self.epsilon_list):
            if len(values) != self.N_L:
                raise ValueError("Supply one GP kernel, parameter object, target, and epsilon per L index.")
        if len(set(self.L_gp_indices)) != self.N_L:
            raise ValueError("L_gp_indices must not contain duplicates.")
        for i, j in self.L_gp_indices:
            if not (0 <= i < self.N_basis and 0 <= j < self.N_correlation):
                raise ValueError("An L index is outside (N_basis, N_correlation).")

        self.x_array = jnp.array(X, jnp.float64)
        if self.x_array.ndim == 1:
            self.x_array = self.x_array[:, None]
        if self.x_array.ndim != 2 or self.x_array.shape[1] != 1 or self.x_array.shape[0] == 0:
            raise ValueError("X must have shape (M,) or (M, 1), with M > 0.")
        self.N_train = self.x_array.shape[0]
        self.M = self.N_train

        self.L_target_list = [
            jnp.array(target, jnp.float64).reshape(self.N_train)
            for target in L_target_list
        ]
        self.L_transform_list = (
            [None] * self.N_L if L_transform_list is None else list(L_transform_list)
        )
        self.cov_target_list = (
            [jnp.zeros((self.N_train, self.N_train), jnp.float64) for _ in range(self.N_L)]
            if cov_target_list is None else list(cov_target_list)
        )
        self.const_list = (
            [0.0] * self.N_L if const_list is None else list(const_list)
        )
        for values in (self.L_transform_list, self.cov_target_list, self.const_list):
            if len(values) != self.N_L:
                raise ValueError("Supply one transform, target covariance, and constant mean per L index.")

        self.Ks_list = []
        self.epsilon_M_list = []
        self.L_list = []
        self.alpha_list = []
        for i in range(self.N_L):
            self.cov_target_list[i] = jnp.array(self.cov_target_list[i], jnp.float64)
            if self.cov_target_list[i].shape != (self.N_train, self.N_train):
                raise ValueError("Each target covariance must have shape (N_train, N_train).")
            self.const_list[i] = jnp.asarray(self.const_list[i], jnp.float64).reshape(())
            self.epsilon_list[i] = jnp.asarray(self.epsilon_list[i], jnp.float64).reshape(())

            self.Ks_list.append(
                jnp.reshape(
                    self.L_kernel_list[i].kernel_sameX_test(self.L_params_list[i], self.x_array),
                    (self.N_train, self.N_train),
                ).block_until_ready()
            )
            self.epsilon_M_list.append(self.epsilon_list[i] * jnp.eye(self.N_train))
            self.L_list.append(
                jnp.linalg.cholesky(
                    self.Ks_list[i] + self.cov_target_list[i] + self.epsilon_M_list[i]
                ).block_until_ready()
            )
            self.alpha_list.append(
                jnp.linalg.solve(
                    self.L_list[i].T,
                    jnp.linalg.solve(self.L_list[i], self.L_target_list[i] - self.const_list[i]),
                ).block_until_ready()
            )
        self._S_delta = jnp.array(S_delta, jnp.float64)
        self._epsilon_M = jnp.array(epsilon_M, jnp.float64)
        N_coefficients = self.N_basis * self.M
        matrix_shape = (N_coefficients, N_coefficients)
        if self._S_delta.shape != matrix_shape or self._epsilon_M.shape != matrix_shape:
            raise ValueError(
                f"S_delta (S_a) and epsilon_M (Sigma_MC_a) must have shape {matrix_shape}."
            )
        self._H = index(H)
        if self._H < 2:
            raise ValueError("H must be at least 2.")

        # L is fixed during optimization; r_q matrices are evaluated from params.
        self._L_array = self._mixing_values(self.x_array).block_until_ready()
        self._jit_vgLH_trainable = jit(value_and_grad(self.minuslogLH_trainable, 0))
        self._jit_vgPS_trainable = jit(value_and_grad(self.minuslogPS_trainable, 0))
        return

    def _phi(self, point):
        """Return the basis in polynomial_order_array order."""

        return jnp.stack([point**power for power in self._orders])


    def _mixing_values(self, vector):
        """Evaluate L at density inputs of shape (N_star, 1)."""

        N_star = vector.shape[0]
        L_values = jnp.zeros((N_star, self.N_basis, self.N_correlation), jnp.float64)

        for i in range(self.N_L):
            Kstars = jnp.reshape(self.L_kernel_list[i].kernel_diffX(self.L_params_list[i], self.x_array, vector),(self.N_train, N_star))
            mu_pos = jnp.dot(Kstars.T, self.alpha_list[i]) + self.const_list[i]
            if self.L_transform_list[i] is not None:
                mu_pos = self.L_transform_list[i](mu_pos)
            row, column = self.L_gp_indices[i]
            L_values = L_values.at[:, row, column].set(mu_pos)

        return L_values

    def _weights(self, points):
        """Evaluate fixed EOS factors at points of shape (N_star, 2)."""

        vector = points[:, self.n_1:self.n_1 + 1]
        phi = jax.vmap(self._phi)(points[:, self.n_0])
        L_values = self._mixing_values(vector)

        return jnp.einsum('nb,nbq->nq', phi, L_values)

    def _covariance(self, params, x1, y1):
        """Keep both fixed factors while varying only the r_q parameters."""

        if len(params.params_list) != self.N_correlation:
            raise ValueError("Supply one trainable parameter object per r_q.")
        points = jnp.stack([x1, y1])
        weights = self._weights(points)
        vector = points[:, self.n_1:self.n_1 + 1]
        correlations = jnp.stack([jnp.asarray(self.correlation_kernel_list[q].covfn(params.params_list[q], *(tuple(vector[0]) + tuple(vector[1])))).reshape(()) for q in range(self.N_correlation)])
        return jnp.dot(weights[0], correlations * weights[1])

    @partial(jit, static_argnames=['self'])
    def log_prior(self, params: Params) -> jnp.float64:
        """The log prior for the trainable r_q parameters only."""

        sum_p = 0.0
        for q in range(self.N_correlation):
            prior = self.correlation_kernel_list[q].log_prior(params.params_list[q])
            if prior is not None:
                sum_p += jnp.sum(prior)
        return sum_p

    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params: Params) -> jnp.float64:
        """Delegate sampling-space priors and Jacobians to each r_q."""

        sum_p = 0.0
        for q in range(self.N_correlation):
            prior = self.correlation_kernel_list[q].log_prior_sampling(params.params_list[q])
            if prior is not None:
                sum_p += jnp.sum(prior)
        return sum_p

    def _kernel_matrix_train(self, params):
        """Assemble coefficient covariance blocks L_i diag(r_q) L_j.T."""

        if len(params.params_list) != self.N_correlation:
            raise ValueError("Supply one trainable parameter object per r_q.")
        K_tt = jnp.zeros_like(self._S_delta)
        for q in range(self.N_correlation):
            R_q = jnp.reshape(
                self.correlation_kernel_list[q].kernel_sameX(params.params_list[q], self.x_array),
                (self.M, self.M),
            )
            L_q = self._L_array[:, :, q]

            # Indices are (density_i, basis_a, density_j, basis_b).
            blocks = jnp.einsum('ia,ij,jb->iajb', L_q, R_q, L_q)
            if self.coefficient_layout == 'basis_major':
                blocks = jnp.transpose(blocks, (1, 0, 3, 2))

            K_tt += jnp.reshape(blocks, self._S_delta.shape)
        return K_tt

    @partial(jit, static_argnames=['self'])
    def minuslogLH_trainable(self, params: PyTreeNode) -> jnp.ndarray:
        """Coefficient-space covariance likelihood with fixed L and trainable r_q."""

        K_tt = self._kernel_matrix_train(params)
        c, low = cho_factor(K_tt + self._epsilon_M, lower=True)
        logdet_K = 2.0 * jnp.sum(jnp.log(jnp.diag(c)))
        inv_K_S = cho_solve((c, low), self._S_delta)
        trace_val = jnp.trace(inv_K_S)
        return ((self._H - 1) / 2) * (logdet_K + trace_val)

    @partial(jit, static_argnames=['self'])
    def minuslogPS_trainable(self, params: PyTreeNode, prior_coeff=1.0) -> jnp.ndarray:
        """Covariance posterior using priors for r_q only."""

        return self.minuslogLH_trainable(params) - prior_coeff * self.log_prior(params)

    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params: Params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate the covariance, training only the r_q parameters."""

        return self._covariance(params, x1, y1)

    def samples_make(self, key: jax.random.PRNGKey, shape: Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Concatenate r_q samples along their last parameter axis.

        Child samplers must use matching batch axes and a final parameter axis
        for batched draws. Scalar draws are accepted for a single parameter.
        """

        keys = jax.random.split(key, self.N_correlation)
        p = [jnp.atleast_1d(self.correlation_kernel_list[q].samples_make(keys[q], shape)) for q in range(self.N_correlation)]
        return jnp.concatenate(p, axis=-1)

    @partial(jit, static_argnames=['self'])
    def covfn(self, params: Params, *xy) -> jnp.float64:
        """Accept scalar coordinates (x[0], x[1], y[0], y[1]) for AD."""

        x1 = jnp.stack(xy[0:self._n])
        y1 = jnp.stack(xy[self._n:])

        return self._covariance(params, x1, y1)

    def get_step_LH_trainable(self, step, opt_state):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogLH_trainable)"""
        params = self.get_params(opt_state)
        
        loss, grads = self._jit_vgLH_trainable(params)

        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads

    def get_step_PS_trainable(self, step, opt_state, prior_coeff):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogPS_trainable)"""
        params = self.get_params(opt_state)
        
        loss, grads = self._jit_vgPS_trainable(params, prior_coeff = prior_coeff)

        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads

    def get_train_LH_trainable(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, print_grad = False):
        """Train the model with the Maximum Marginal (Log)-Likelihood Estimation(MMLE). (minuslogLH_trainable)"""
        
        self.opt_init = opt_init
        self.opt_update = jit(opt_update)
        self.get_params = jit(get_params)
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)

        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_LH_trainable(i, opt_state)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        value = self.minuslogLH_trainable(params)
        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, params

    def get_train_PS_trainable(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, prior_coeff = 1.0, print_grad = False):
        """Train the model with the Maximum Marginal a Posterior Estimation(MMAP). (minuslogPS_trainable)"""
        
        self.opt_init = opt_init
        self.opt_update = jit(opt_update)
        self.get_params = jit(get_params)
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)

        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_PS_trainable(i, opt_state, prior_coeff)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        value = self.minuslogPS_trainable(params, prior_coeff = prior_coeff)
        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, params

    def get_step_LH_trainable_optax(self, step, params, opt_state):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogLH)"""
        loss, grads = self._jit_vgLH_trainable(params)

        params, opt_state = self.jitted_update(params, opt_state, grads)
        
        return loss, params, opt_state, grads

    def get_step_PS_trainable_optax(self, step, params, opt_state, prior_coeff):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogPS)"""
        loss, grads = self._jit_vgPS_trainable(params, prior_coeff = prior_coeff)
        
        params, opt_state = self.jitted_update(params, opt_state, grads)
        
        return loss, params, opt_state, grads

    def get_train_LH_trainable_optax(self, optimizer, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, print_grad = False):
        """Train the model with the Maximum Marginal (Log)-Likelihood Estimation(MMLE) with optax. (minuslogLH_trainable)"""
        
        self.optimizer = optimizer
        
        @jit
        def jitted_update(params, opt_state, grads):
            updates, opt_state = self.optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return params, opt_state
        
        self.jitted_update = jitted_update
        
        loss_array = np.zeros(num_steps+1, np.float64)
        
        opt_state = self.optimizer.init(init_params)
        params = init_params

        for i in range(num_steps + 1):
            value, params, opt_state, grads = self.get_step_LH_trainable_optax(i, params, opt_state)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        value = self.minuslogLH_trainable(params)
        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, params, opt_state

    def get_train_PS_trainable_optax(self, optimizer, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, prior_coeff = 1.0, print_grad = False):
        """Train the model with the Maximum Marginal a Posterior Estimation(MMAP) with optax. (minuslogPS_trainable)"""
        
        self.optimizer = optimizer
        
        @jit
        def jitted_update(params, opt_state, grads):
            updates, opt_state = self.optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return params, opt_state
        
        self.jitted_update = jitted_update
        
        loss_array = np.zeros(num_steps+1, np.float64)
        
        opt_state = self.optimizer.init(init_params)
        params = init_params

        for i in range(num_steps + 1):
            value, params, opt_state, grads = self.get_step_PS_trainable_optax(i, params, opt_state, prior_coeff)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        value = self.minuslogPS_trainable(params, prior_coeff = prior_coeff)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, params, opt_state
    
class cov_multi_sum_Kernel(Kernel):
    """The summed kernel with multi kernels for covariance matrix.
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of the kernels.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _coeffs: jnp.ndarray -- The coefficients for each kernel
    :var _kernels: list of Kernel -- The (sub-)kernels inside of the kernel.
    """
    
    _kernels : List[Kernel]
    _coeffs: jnp.ndarray
        
    def __init__(self, Kernel_n: jnp.int32, n: jnp.int32, coeffs: jnp.ndarray, kernels):
        """Initialization with given paramters"""
        self._Kernel_n = Kernel_n
        self._n = n
        self._coeffs = coeffs
        self._kernels = kernels
    
    """Getters and Setters for the instance variables"""
    
    @property
    def coeffs(self):
        return self._coeffs
    
    @coeffs.setter
    def coeffs(self, coeffs_value):
        self._coeffs = coeffs_value

    @property
    def kernels(self):
        return self._kernels
    
    @kernels.setter
    def kernels(self, kernels_value):
        self._kernels = kernels_value
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params: Params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate weighted sum kernel for training purpose."""

        kernel_results = jnp.stack([
            self._kernels[i].covfn_train(params.params_list[i], x1, y1)
            for i in range(self._Kernel_n)
        ])

        result = jnp.dot(jnp.squeeze(kernel_results), self.coeffs)

        return jnp.squeeze(result)
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each kernel."""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            part_p = self._kernels[i].log_prior(params.params_list[i])
            if part_p is not None:
                sum_p += part_p
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for sampling the kernel parameters, which is the sum of the log prior for each kernel, but with the log of the coefficients."""

        sum_p = 0.0
        for i in range(self._Kernel_n):
            part_p = self._kernels[i].log_prior_sampling(params.params_list[i])
            if part_p is not None:
                sum_p += part_p
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the kernel, which is the concatenation of the samples from each kernel."""
        
        keys = jax.random.split(key, self._Kernel_n)
        
        p0 = self._kernels[0].samples_make(keys[0], shape)
        for i in range(1, self._Kernel_n):
            part_p0 = self._kernels[i].samples_make(keys[i], shape)
            if part_p0 is not None:
                p0 = jnp.concatenate((p0, part_p0), axis=1)
            
        return p0
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params: PyTreeNode, *xy) -> jnp.float64:
        """Calculate weighted sum kernel for test and automatic differentiation purpose."""

        kernel_results = jnp.stack([
            self._kernels[i].covfn(params.params_list[i], *xy)
            for i in range(self._Kernel_n)
        ])

        return jnp.dot(jnp.squeeze(kernel_results), self.coeffs)
    
class cov_multi_sum_Kernel_nD_multi(cov_multi_sum_Kernel):
    """Automatic differentiation for the summed kernel with multi kernels for covariance matrix.
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={self._n + i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        eval_s = ""
        for i in range(self._n + self._n - 1, self._n - 1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.derivative_kernel_1"
        for i in range(self._n, self._n + self._n):
            eval_s += "".join([f", argnums={i + 2})"]*order_array[i])
        return eval(eval_s)(params, order_array[0 : self._n], *xy)
    
    def kernel_sameX_derivative(self, params: Params, X: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_sameX_row_jit(params, X, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_sameX_row_jit(self, params, X, orderm_row):
        """Calculate one block row of the kernel for same X with derivatives for the first and second variable"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(X))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

    def kernel_diffX_derivative_1(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, order: jnp.ndarray):
        """Calculate kernel for X and Xstar with derivatives for the first variable by jitting row by row"""
        rows = []
        for i in range(len(order)):
            z = self._compute_diffX_1_block_jit(params, X, Xstar, order[i])
            rows.append(z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'order_i'])
    def _compute_diffX_1_block_jit(self, params, X, Xstar, order_i):
        """Calculate one block row of the kernel for X and Xstar with derivatives for the first variable"""
        return vmap(lambda x: vmap(lambda y: 
            self.derivative_kernel_1(params, order_i, *(tuple(x) + tuple(y)))
        )(Xstar))(X)

    def kernel_diffX_derivative_2(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, order: jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable by jitting column by column"""
        cols = []
        for i in range(len(order)):
            z = self._compute_diffX_2_block_jit(params, X, Xstar, order[i])
            cols.append(z)
        return jnp.concatenate(cols, axis=1)

    @partial(jit, static_argnames=['self', 'order_i'])
    def _compute_diffX_2_block_jit(self, params, X, Xstar, order_i):
        """Calculate one block column of the kernel for different X with derivatives for the second variable"""
        return vmap(lambda x: vmap(lambda y: 
            self.derivative_kernel_2(params, order_i, *(tuple(x) + tuple(y)))
        )(Xstar))(X)

    def kernel_diffX_derivative(self, params: Params, X: jnp.ndarray, Xstar: jnp.ndarray, orderm: jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            row_z = self._compute_diffX_12_row_jit(params, X, Xstar, orderm[i])
            rows.append(row_z)
        return jnp.concatenate(rows, axis=0)

    @partial(jit, static_argnames=['self', 'orderm_row'])
    def _compute_diffX_12_row_jit(self, params, X, Xstar, orderm_row):
        """Calculate one block row of the kernel for different X with derivatives for the first and second variable"""
        cols = []
        for j in range(len(orderm_row)):
            z = vmap(lambda x: vmap(lambda y: 
                self.derivative_kernel_12(params, orderm_row[j], *(tuple(x) + tuple(y)))
            )(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
class multi_sum_Kernel(Kernel):
    """The summed kernel with multi kernels
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of the kernels.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _coeffs: jnp.ndarray -- The coefficients for each kernel
    :var _kernels: list of Kernel -- The (sub-)kernels inside of the kernel.
    """
    
    _kernels : List[Kernel]
    _coeffs: jnp.ndarray
        
    def __init__(self, Kernel_n: jnp.int32, n: jnp.int32, coeffs: jnp.ndarray, kernels):
        """Initialization with given paramters"""
        self._Kernel_n = Kernel_n
        self._n = n
        self._coeffs = coeffs
        self._kernels = kernels
    
    """Getters and Setters for the instance variables"""
    
    @property
    def coeffs(self):
        return self._coeffs
    
    @coeffs.setter
    def coeffs(self, coeffs_value):
        self._coeffs = coeffs_value

    @property
    def kernels(self):
        return self._kernels
    
    @kernels.setter
    def kernels(self, kernels_value):
        self._kernels = kernels_value
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params: Params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate weighted sum kernel for training purpose"""

        kernel_results = jnp.stack([
            self._kernels[i].covfn_train(params.params_list[i], x1, y1)
            for i in range(self._Kernel_n)
        ])

        result = jnp.dot(jnp.squeeze(kernel_results), self.coeffs)

        return jnp.squeeze(result)
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each kernel."""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            part_p = self._kernels[i].log_prior(params.params_list[i])
            if part_p is not None:
                sum_p += part_p
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for sampling the kernel parameters, which is the sum of the log prior for each kernel, but with the log of the coefficients."""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            part_p = self._kernels[i].log_prior_sampling(params.params_list[i])
            if part_p is not None:
                sum_p += part_p
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the summed kernel."""
        
        keys = jax.random.split(key, self._Kernel_n)
        
        p0 = self._kernels[0].samples_make(keys[0], shape)
        for i in range(1, self._Kernel_n):
            part_p0 = self._kernels[i].samples_make(keys[i], shape)
            if part_p0 is not None:
                p0 = jnp.concatenate((p0, part_p0), axis=1)
            
        return p0
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params: PyTreeNode, *xy) -> jnp.float64:
        """Calculate weighted sum kernel for test and automatic differentiation purpose."""

        kernel_results = jnp.stack([
            self._kernels[i].covfn(params.params_list[i], *xy)
            for i in range(self._Kernel_n)
        ])

        return jnp.dot(jnp.squeeze(kernel_results), self.coeffs)

class multi_sum_Kernel_nD_multi(multi_sum_Kernel):
    """Automatic Differentiation Support for the summed kernel with multi kernels
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={self._n + i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        eval_s = ""
        for i in range(self._n + self._n - 1, self._n - 1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.derivative_kernel_1"
        for i in range(self._n, self._n + self._n):
            eval_s += "".join([f", argnums={i + 2})"]*order_array[i])
        return eval(eval_s)(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable by jitting row by row"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable by jitting column by column"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

class multi_sum_Kernel_dim_separate(Kernel):
    """The weighted sum kernel, different kernels for different dimensions.
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of the kernels.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _coeffs: jnp.float64-- The coefficients for each kernel.
    :var _kernels: list of Kernel -- The (sub-)kernels inside of the kernel.
    """

    _kernels : List[Kernel]
    _coeffs: jnp.float64
        
    def __init__(self, Kernel_n: jnp.int32, n: jnp.int32, coeffs: jnp.float64, kernels):
        """Initialization with given paramters"""
        self._Kernel_n = Kernel_n
        self._n = n
        self._coeffs = coeffs
        self._kernels = kernels
    
    """Getters and Setters for the instance variables"""
    
    @property
    def coeffs(self):
        return self._coeffs
    
    @coeffs.setter
    def coeffs(self, coeffs_value):
        self._coeffs = coeffs_value

    @property
    def kernels(self):
        return self._kernels
    
    @kernels.setter
    def kernels(self, kernels_value):
        self._kernels = kernels_value
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params: Params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose."""
        kernel_results = jnp.stack([
            self._kernels[i].covfn_train(params.params_list[i], x1[i:i+1], y1[i:i+1])
            for i in range(self._Kernel_n)
        ])

        result = jnp.dot(jnp.squeeze(kernel_results), self._coeffs)

        return jnp.squeeze(result)
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each kernel."""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            part_p = self._kernels[i].log_prior(params.params_list[i])
            if part_p is not None:
                sum_p += part_p
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for sampling the kernel parameters, which is the sum of the log prior for each kernel, but with the log of the coefficients."""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            part_p = self._kernels[i].log_prior_sampling(params.params_list[i])
            if part_p is not None:
                sum_p += part_p
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the kernel."""
        
        keys = jax.random.split(key, self._Kernel_n)
        
        p0 = self._kernels[0].samples_make(keys[0], shape)
        for i in range(1, self._Kernel_n):
            part_p0 = self._kernels[i].samples_make(keys[i], shape)
            if part_p0 is not None:
                p0 = jnp.concatenate((p0, part_p0), axis=1)
            
        return p0
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params: PyTreeNode, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose."""

        x1 = jnp.stack(xy[0 : self._n])
        y1 = jnp.stack(xy[self._n : ])


        def eval_i(i):
            xi = x1[i : i + 1]
            yi = y1[i : i + 1]
            xy_i = jnp.concatenate([xi, yi])
            return self._kernels[i].covfn(params.params_list[i], *xy_i)

        results = jnp.stack([eval_i(i) for i in range(self._Kernel_n)])

        return jnp.dot(jnp.squeeze(results), self._coeffs)

class multi_sum_Kernel_nD_multi_dim_separate(multi_sum_Kernel_dim_separate):
    """Automatic Differentiation Support with the weighted sum kernel, different kernels for different dimensions.
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={self._n + i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        eval_s = ""
        for i in range(self._n + self._n - 1, self._n - 1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.derivative_kernel_1"
        for i in range(self._n, self._n + self._n):
            eval_s += "".join([f", argnums={i + 2})"]*order_array[i])
        return eval(eval_s)(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable by jitting row by row"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable by jitting column by column"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)
    
class multi_prod_Kernel(Kernel):
    """The producted kernel with multi kernels
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of the kernels.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _coeff: jnp.float64-- The coefficient for the entire kernel.
    :var _kernels: list of Kernel -- The (sub-)kernels inside of the kernel.
    """

    _kernels : List[Kernel]
    _coeff: jnp.float64
        
    def __init__(self, Kernel_n: jnp.int32, n: jnp.int32, coeff: jnp.float64, kernels):
        """Initialization with given paramters"""
        self._Kernel_n = Kernel_n
        self._n = n
        self._coeff = coeff
        self._kernels = kernels
    
    """Getters and Setters for the instance variables"""
    
    @property
    def coeff(self):
        return self._coeff
    
    @coeff.setter
    def coeff(self, coeff_value):
        self._coeff = coeff_value

    @property
    def kernels(self):
        return self._kernels
    
    @kernels.setter
    def kernels(self, kernels_value):
        self._kernels = kernels_value
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params: Params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate product kernel for training purpose."""

        kernel_results = jnp.stack([
            self._kernels[i].covfn_train(params.params_list[i], x1, y1)
            for i in range(self._Kernel_n)
        ])

        result = self.coeff * jnp.prod(kernel_results)

        return jnp.squeeze(result)
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each kernel."""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            part_p = self._kernels[i].log_prior(params.params_list[i])
            if part_p is not None:
                sum_p += part_p
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for sampling the kernel parameters, which is the sum of the log prior for each kernel, but with the log of the coefficients."""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            part_p = self._kernels[i].log_prior_sampling(params.params_list[i])
            if part_p is not None:
                sum_p += part_p
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the kernel."""
        
        keys = jax.random.split(key, self._Kernel_n)
        
        p0 = self._kernels[0].samples_make(keys[0], shape)
        for i in range(1, self._Kernel_n):
            part_p0 = self._kernels[i].samples_make(keys[i], shape)
            if part_p0 is not None:
                p0 = jnp.concatenate((p0, part_p0), axis=1)
            
        return p0
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params: PyTreeNode, *xy) -> jnp.float64:
        """Calculate product kernel for test and automatic differentiation purpose."""

        kernel_results = jnp.stack([
            self._kernels[i].covfn(params.params_list[i], *xy)
            for i in range(self._Kernel_n)
        ])

        final_result = self.coeff * jnp.prod(kernel_results)

        return jnp.squeeze(final_result)

class multi_prod_Kernel_nD_multi(multi_prod_Kernel):
    """Automatic Differentiation Support for the producted kernel with multi kernels
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={self._n + i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        eval_s = ""
        for i in range(self._n + self._n - 1, self._n - 1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.derivative_kernel_1"
        for i in range(self._n, self._n + self._n):
            eval_s += "".join([f", argnums={i + 2})"]*order_array[i])
        return eval(eval_s)(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable by jitting row by row"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable by jitting column by column"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)
    

class multi_prod_Kernel_dim_separate(Kernel):
    """The producted kernel, different kernels for different dimensions.
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of the kernels.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _coeff: jnp.float64-- The coefficient for the entire kernel.
    :var _kernels: list of Kernel -- The (sub-)kernels inside of the kernel.
    """

    _kernels : List[Kernel]
    _coeff: jnp.float64
        
    def __init__(self, Kernel_n: jnp.int32, n: jnp.int32, coeff: jnp.float64, kernels):
        """Initialization with given paramters"""
        self._Kernel_n = Kernel_n
        self._n = n
        self._coeff = coeff
        self._kernels = kernels
    
    """Getters and Setters for the instance variables"""
    
    @property
    def coeff(self):
        return self._coeff
    
    @coeff.setter
    def coeff(self, coeff_value):
        self._coeff = coeff_value

    @property
    def kernels(self):
        return self._kernels
    
    @kernels.setter
    def kernels(self, kernels_value):
        self._kernels = kernels_value
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params: Params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        """Calculate product kernel for training purpose."""

        kernel_results = jnp.stack([
            self._kernels[i].covfn_train(params.params_list[i], x1[i:i+1], y1[i:i+1])
            for i in range(self._Kernel_n)
        ])

        result = self.coeff * jnp.prod(kernel_results)

        return jnp.squeeze(result)
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the sum of the log prior for each kernel."""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            part_p = self._kernels[i].log_prior(params.params_list[i])
            if part_p is not None:
                sum_p += part_p
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for sampling the kernel parameters, which is the sum of the log prior for each kernel, but with the log of the coefficients."""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            part_p = self._kernels[i].log_prior_sampling(params.params_list[i])
            if part_p is not None:
                sum_p += part_p
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the kernel."""
        
        keys = jax.random.split(key, self._Kernel_n)
        
        p0 = self._kernels[0].samples_make(keys[0], shape)
        for i in range(1, self._Kernel_n):
            part_p0 = self._kernels[i].samples_make(keys[i], shape)
            if part_p0 is not None:
                p0 = jnp.concatenate((p0, part_p0), axis=1)
            
        return p0
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params: PyTreeNode, *xy) -> jnp.float64:
        """Calculate product kernel for test and automatic differentiation purpose."""

        x1 = jnp.stack(xy[0 : self._n])
        y1 = jnp.stack(xy[self._n : ])

        def eval_i(i):
            xi = x1[i : i + 1]
            yi = y1[i : i + 1]
            xy_i = jnp.concatenate([xi, yi])
            return self._kernels[i].covfn(params.params_list[i], *xy_i)

        results = jnp.stack([eval_i(i) for i in range(self._Kernel_n)])

        return self.coeff * jnp.prod(results)

class multi_prod_Kernel_nD_multi_dim_separate(multi_prod_Kernel_dim_separate):
    """Automatic Differentiation Support for the producted kernel, different kernels for different dimensions.
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        eval_s = ""
        for i in range(self._n - 1, -1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.covfn"
        for i in range(0, self._n):
            eval_s += "".join([f", argnums={self._n + i + 1})"]*order_array[i]) 
        return eval(eval_s)(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : PyTreeNode, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        eval_s = ""
        for i in range(self._n + self._n - 1, self._n - 1, -1):
            eval_s += "".join(["grad("]*order_array[i])
        eval_s += "self.derivative_kernel_1"
        for i in range(self._n, self._n + self._n):
            eval_s += "".join([f", argnums={i + 2})"]*order_array[i])
        return eval(eval_s)(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable by jitting row by row"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable by jitting column by column"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)
    
class PolyKernel(Kernel):
    """The Polynomial kernel, only carries single order.
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    :var order: jnp.int32 -- The order of the polynomial kernel.
    :var prior_coeff: Prior_Info -- The prior for coefficient.
    """
    
    order : jnp.int32
    prior_coeff : Prior_Info

    def __init__(self, n, order = 2, prior_coeff = None):
        """Initialization with given paramters"""
        self._Kernel_n = 1
        self._n = n
        self.order = order
        self.prior_coeff = prior_coeff
        return
    
        
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        coeff = jnp.exp(params.logcoeff)
        coeff2 = coeff * coeff
        dotp = jnp.dot(x1, y1)
        
        return coeff2 * dotp ** self.order
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the log prior for the coefficient."""
        
        coeff = jnp.exp(params.logcoeff)
        
        sum_p = 0.0
        sum_p += jnp.log(self.prior_coeff.Prior_Possibility(coeff))
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for sampling the kernel parameters, which is the sum of the log prior for each kernel, but with the log of the coefficients."""
        
        coeff = jnp.exp(params.logcoeff)
        
        sum_p = 0.0
        sum_p += jnp.log(self.prior_coeff.Prior_Possibility(coeff))
        sum_p += params.logcoeff
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the kernel."""
        
        keys = jax.random.split(key, len(self.prior_coeff) + 1)
        
        p = []
            
        p.append(jnp.log(self.prior_coeff.Prior_Gen(keys[len(self.prior_coeff)], shape)))
        
        p0 = np.array(p[0])
        for i in range(1, len(p)):
            p0 = np.concatenate((p0, p[i]), axis=1)
        
        return p0
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : Params, *xy) -> jnp.float64:
        """Calculate kernel for test and automatic differentiation purpose."""
        x1 = jnp.stack(xy[0 : self._n])
        y1 = jnp.stack(xy[self._n : ])
        
        coeff = jnp.exp(params.logcoeff)
        coeff2 = coeff * coeff
        dotp = jnp.dot(x1, y1)
        
        return coeff2 * dotp ** self.order
        
class PolyKernel_nD_multi(PolyKernel):
    """Automatic Differentiation Support for the Polynomial kernel, only carries single order.
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable by jitting row by row"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable by jitting column by column"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

class PolyFeatureKernel(Kernel):
    """Polynomial-feature kernel. g(t) = sum_j coeffs[j] * t**orders[j]
    For vector inputs:
    k(x, y) = sum_i g_p(x[i]) * g_p(y[i])
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    :var orders: jnp.ndarray -- The orders of the polynomials.
    :var prior_coeffs: List[Prior_Info] -- The List of priors for coefficients.
    """

    def __init__(self, n, orders_array, prior_coeffs=None):
        self._Kernel_n = 1
        self._n = n

        if self._n < 1:
            raise ValueError("n must be positive.")

        orders = np.asarray(orders_array)
        if orders.ndim != 1 or orders.size == 0:
            raise ValueError("orders_array must be a non-empty 1D array.")
        if not np.issubdtype(orders.dtype, np.integer) or np.any(orders < 0):
            raise ValueError("Polynomial orders must be non-negative integers.")

        self.orders = jnp.asarray(orders)
        # Fixed Python integer powers avoid tracer-to-int conversions inside jit.
        self._orders = tuple(int(power) for power in orders)
        self.prior_coeffs = prior_coeffs

        if prior_coeffs is not None and len(prior_coeffs) != len(self._orders):
            raise ValueError("Supply one prior per entry of orders_array.")

    def _feature(self, params: PolyFeatureParams, x):
        value = jnp.zeros_like(x)
        for j, power in enumerate(self._orders):
            value += params.coeffs[j] * x**power
        return value

    @partial(jit, static_argnames=["self"])
    def feature(self, params: PolyFeatureParams, x):
        """Return the elementwise polynomial feature vector."""
        return self._feature(params, x)

    @partial(jit, static_argnames=["self"])
    def covfn_train(self, params: PolyFeatureParams, x1, y1):
        """Return a scalar covariance for two points of shape (n,)."""
        feature_x = self._feature(params, x1)
        feature_y = self._feature(params, y1)
        return jnp.dot(feature_x, feature_y)

    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """The log prior for the kernel parameters, which is the log prior for the coefficient."""
        
        sum_p = 0.0
        for i in range(len(params.coeffs)):
            sum_p += jnp.log(self.prior_coeffs[i].Prior_Possibility(coeffs[i]))
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """The log prior for sampling the kernel parameters, which is the sum of the log prior for each kernel, but with the log of the coefficients."""
        
        sum_p = 0.0
        for i in range(len(params.coeffs)):
            sum_p += jnp.log(self.prior_coeffs[i].Prior_Possibility(coeffs[i]))
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Generate samples from the kernel."""
        
        keys = jax.random.split(key, len(self.prior_coeffs))
        
        p = []
        for i in range(len(self.prior_coeffs)):
            p.append(self.prior_coeffs[i].Prior_Gen(keys[i], shape))
        
        p0 = np.array(p[0])
        for i in range(1, len(p)):
            p0 = np.concatenate((p0, p[i]), axis=1)
        
        return p0

    @partial(jit, static_argnames=["self"])
    def covfn(self, params: PolyFeatureParams, *xy):
        """Accept two point vectors or the original 2*n scalar coordinates."""

        x1 = jnp.stack(xy[: self._n])
        y1 = jnp.stack(xy[self._n :])
        
        feature_x = self._feature(params, x1)
        feature_y = self._feature(params, y1)
        
        return jnp.dot(feature_x, feature_y)
    
class PolyFeatureKernel_nD_multi(PolyFeatureKernel):
    """Automatic Differentiation Support for the Polynomial Feature kernel, only carries single order.
    
    
    """
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_2(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the second variable"""
        f = self.covfn
        
        for i in range(self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=self._n + i + 1)
        
        return f(params, *xy)

    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_12(self, params : Params, order_array : jnp.ndarray, *xy):
        """Calculate the derivative for the first and second variable"""
        f = self.derivative_kernel_1
        
        for i in range(self._n, 2 * self._n):
            for _ in range(order_array[i]):
                f  = grad(f, argnums=i + 2)
        
        return f(params, order_array[0 : self._n], *xy)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(X))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first variable by jitting row by row"""
        rows = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)
    
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the second variable by jitting column by column"""
        cols = []
        for i in range(len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            cols.append(z)
        return jnp.concatenate(cols, axis=1)
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for different X with derivatives for the first and second variable by jitting row by row"""
        rows = []
        for i in range(len(orderm)):
            cols = []
            for j in range(len(orderm[0])):
                z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_12(params, orderm[i][j][:], *(tuple(x) + tuple(y))))(Xstar))(X)
                cols.append(z)
            rows.append(cols)
        return jnp.block(rows)
    
@jit
def Loss_function_kernel(coeff_param : jnp.ndarray, func: jnp.ndarray, y_diff : jnp.ndarray):
    """Loss function for the (predefined) mean function fitting."""
    diff = (func @ coeff_param) - y_diff

    return jnp.mean(diff * diff)

    #return (params.loglamb[0] - 1.0) ** 2 + (params.logsigma - 1.0) ** 2 + (params.logtrain_s - 1.0) ** 2

def get_train_basis_function(basis_fit : jnp.ndarray, opt_init, opt_update, get_params, init_params, num_steps : jnp.int64, num_steps_confirm : jnp.int64, X : jnp.ndarray, SM : jnp.ndarray, std_index : jnp.int32):
    """The training process for the (predefined) mean function fitting."""
    func = []
    for i in range(basis_fit.shape[0]):
        func_element = jnp.ones((X.shape[0], 1), jnp.float64)
        for j in range(X.shape[1]):
            func_element *= jnp.power(X[:, j], basis_fit[i, j]).reshape(-1, 1)

        if i == 0:
            func = func_element.reshape(-1, 1)
        else:
            func = jnp.concatenate((func, func_element), axis = 1)
        
    loss_array = np.zeros(num_steps+1, np.float64)
    opt_state = opt_init(init_params)
    
    SM_div = np.zeros(SM.shape, np.float64)
   
    for i in range(SM.shape[0]):
        SM_div[i, :] = SM[i, :] / SM[std_index, :]
        
    SM_fit = np.mean(SM_div, axis=1)
    
    @jit
    def get_step_Loss(step, opt_state, func : jnp.ndarray, SM_fit : jnp.ndarray):
        """Loss function for the (predefined) mean function fitting."""
        params = get_params(opt_state)

        #loss, grads = value_and_grad(minuslogLH)(params, y, alpha, L, n)
        loss, grads = value_and_grad(Loss_function_kernel, 0)(params, func, SM_fit)

        opt_state = opt_update(step, grads, opt_state)
        return loss, opt_state

    for i in range(num_steps + 1):
        value, opt_state = get_step_Loss(i, opt_state, func, SM_fit)
        params = get_params(opt_state)
        loss_array[i] = value
        if i % num_steps_confirm == 0:
            print(i, value)
    
    print(f"Loss Value = {value}, Coefficients for the Polynomials : {params}")
    
    return loss_array, opt_state

def make_tuple_kernel(n, X : jnp.ndarray):
    """Make the dataset as tuple."""
    eval_str = "("
    for i in range(n - 1):
        eval_str += f"X[:, {i}], "
    eval_str += f"X[:, {n - 1}],)"

    return eval(eval_str)

KERNEL_TO_PARAMS = {
    "FixedNoiseRBFKernel" : "RBFParams",
    "FixedNoiseRBFKernel_nD_multi" : "RBFParams",
    "FixedNoiseKernel": "NoParams",
    "Constant_Diagonal_Kernel": "NoParams",
    "WhiteNoiseKernel": "WhiteNoiseParams",
    "WhiteNoise_Constant_Multiple_Matrix_Kernel": "WhiteNoiseParams",
    "FixedNoiseKernel_cov": "NoParams",
    "FixedNoiseKernel_cov_nD_multi": "NoParams",
    "FixedNoiseKernel_cov_input_derivative_flexible": "NoParams",
    "MercerKernel": "NoParams",
    "MercerKernel_nD_multi": "NoParams",
    "MercerKernel_input_derivative_flexible": "NoParams",
    "dimension_specific_2D_polynomial_covariance_kernel": "NoParams",
    "dimension_specific_2D_polynomial_covariance_kernel_nD_multi": "NoParams",
    "dimension_specific_2D_polynomial_covariance_kernel_input_derivative_flexible": "NoParams",    
    "FixedNoiseKernel_cov_train": "LambdaParams",
    "FixedNoiseKernel_cov_train_nD_multi": "LambdaParams",
    "MaternKernel": "MaternParams",
    "MaternKernel_nD_multi": "RBFParams",
    "RBFKernel": "RBFParams",
    "RBFKernel_nD_multi": "RBFParams",
    "RBFKernel_nD_multi_input_derivative": "RBFParams",
    "RBFKernel_nD_multi_input_derivative_flexible": "RBFParams",
    "Lambda_RBFKernel": "LambdaParams",
    "Lambda_RBFKernel_nD_multi": "LambdaParams",
    "RBFKernel_log": "RBFParams",
    "RBFKernel_log_nD_multi": "RBFParams",
    "RQKernel": "RQParams",
    "RQKernel_nD_multi": "RQParams",
    "SymmetricSingleKernel": "Params", 
    "SymmetricSingleKernel_nD_multi": "Params", 
    "SymmetricGeneralKernel": "Params",
    "SymmetricGeneralKernel_nD_multi": "Params",   
    "multi_CSKernel": "multi_CS_Params",
    "multi_CSKernel_nD_multi": "multi_CS_Params",
    "multi_CSKernel_flexible": "multi_CS_flexible_Params",
    "multi_CSKernel_flexible_nD_multi": "multi_CS_flexible_Params",
    "trainable_multi_sum_Kernel" : "Trainable_multi_Kernel_Params",
    "trainable_dimension_specific_2D_polynomial_covariance_kernel" : "Trainable_dimension_specific_2D_polynomial_covariance_kernel_Params",
    "cov_multi_sum_Kernel": "multi_Kernel_Params",
    "cov_multi_sum_Kernel_nD_multi": "multi_Kernel_Params",
    "multi_sum_Kernel": "multi_Kernel_Params",
    "multi_sum_Kernel_nD_multi": "multi_Kernel_Params",
    "multi_sum_Kernel_dim_separate": "multi_Kernel_Params",
    "multi_sum_Kernel_nD_multi_dim_separate": "multi_Kernel_Params",
    "multi_prod_Kernel": "multi_Kernel_Params",
    "multi_prod_Kernel_nD_multi": "multi_Kernel_Params",
    "multi_prod_Kernel_dim_separate": "multi_Kernel_Params",
    "multi_prod_Kernel_nD_multi_dim_separate": "multi_Kernel_Params",
    "PolyKernel": "PolyParams",
    "PolyKernel_nD_multi": "PolyParams",
    "PolyFeatureKernel": "PolyFeatureParams",
    "PolyFeatureKernel_nD_multi": "PolyFeatureParams",
}

# _input_derivative for FixedNoiseKernel_cov, MaternKernel, RQKernel, multi_CPKernel, multi_CPKernel_flexible, multi_sum_Kernel, multi_sum_Kernel_dim_separate, multi_prod_Kernel, multi_prod_Kernel_dim_separate, PolyKernel should be updated
# _input_derivative_flexible for MaternKernel, RQKernel, multi_CPKernel, multi_CPKernel_flexible, multi_sum_Kernel, multi_sum_Kernel_dim_separate, multi_prod_Kernel, multi_prod_Kernel_dim_separate, PolyKernel should be updated