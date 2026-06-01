"""Import JAX"""

from GPDiff.ParamsSet import *
from GPDiff.Priors import *

"""Import JAX"""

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
from jax import custom_jvp
from jax import ShapeDtypeStruct, lax
from functools import partial
from jax import ffi as jffi
import kv_ffi

from sympy import Derivative, symbols, sympify
from sympy import lambdify

jffi.register_ffi_target("kv_f32", kv_ffi.kv_f32_cpu(), platform="cpu")
jffi.register_ffi_target("kv_f64", kv_ffi.kv_f64_cpu(), platform="cpu")

import jax
import jax.numpy as jnp
from jax import custom_jvp, lax

def make_kv_any(nu: float):
    nu = float(nu)
    nu_call = float(abs(nu))

    @custom_jvp
    def kv_z(z):
        z = jnp.asarray(z).reshape()
        out_spec = jax.ShapeDtypeStruct((), z.dtype)


        if z.dtype == jnp.float32:
            target = "kv_f32"
        elif z.dtype == jnp.float64:
            target = "kv_f64"
        else:
            raise TypeError("kv: only float32/float64 are supported")

        call = jax.ffi.ffi_call(target, out_spec, vmap_method="broadcast_all")
        return call(z, nu=nu_call)

    @kv_z.defjvp
    def _kv_z_jvp(primals, tangents):
        (z,), (dz,) = primals, tangents
        dz = jnp.zeros_like(z) if (dz is None) else dz

        z    = jnp.asarray(z).reshape()

        y = kv_z(z)

        Km1 = make_kv_any(nu - 1.0)(z)
        Kp1 = make_kv_any(nu + 1.0)(z)
        dy_dz = -0.5 * (Km1 + Kp1)

        tangent = dy_dz * dz
        return y, tangent

    return kv_z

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
    def kernel_diffX(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray):
        """Calculate kernel for X and Xstar"""
        return vmap(lambda x: vmap(lambda y: self.covfn_train(params, x, y))(Xstar))(X)

class FixedNoiseKernel(Kernel):
    def __init__(self, n, sigma_gp_kernel: Kernel, sigma_gp_params: Params, sigma_epsilon: jnp.float64, X: jnp.ndarray, y_noise: jnp.ndarray, cov_noise: jnp.ndarray):
        """
        sigma_gp_kernel: a GP kernel modeling σ(x)
        sigma_gp_params: frozen parameters for sigma GP
        n: input dimension
        """
        self._Kernel_n = 1
        self._n = n
        self.sigma_kernel = sigma_gp_kernel
        self.sigma_params = sigma_gp_params
        self.sigma_epsilon = sigma_epsilon
        self.x_array = jnp.array(X, jnp.float64)
        self.y_noise = jnp.array(y_noise, jnp.float64)
        self.cov_noise = jnp.array(cov_noise, jnp.float64)
        
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params, x1: jnp.ndarray, y1: jnp.ndarray) -> jnp.float64:
        sigmax, sigmay  = self.predict_sigma_train(x1, y1)
        return sigmax * sigmay

    @partial(jit, static_argnames=['self'])
    def covfn(self, params, *xy) -> jnp.float64:
        sigmax, sigmay = self.predict_sigma(*xy)
        return sigmax * sigmay
    
    @partial(jit, static_argnames=["self"])
    def predict_sigma_train(self, x1: jnp.ndarray, y1: jnp.ndarray) -> Tuple[jnp.float64, jnp.float64]:
        """Use GP prediction mean of sigma_model to get σ(x1), σ(x2)"""
        Xstar = jnp.stack([x1, y1])  # shape: (2, d)

        # Compute K and its Cholesky decomposition
        K = self.sigma_kernel.kernel_sameX(self.sigma_params, self.x_array)
        Ks = jnp.squeeze(K)  # shape: (N, N)

        epsilon_M = self.sigma_epsilon * jnp.eye(self.cov_noise.shape[0])
        L = jnp.linalg.cholesky(Ks + self.cov_noise + epsilon_M)
        alpha = jnp.linalg.solve(L.T, jnp.linalg.solve(L, self.y_noise))

        # Compute predictive mean
        Kstar = self.sigma_kernel.kernel_diffX(self.sigma_params, self.x_array, Xstar)  # shape: (N, 2)
        Kstars = jnp.squeeze(Kstar)

        sigma = jnp.dot(Kstars.T, alpha)  # shape: (2,)
        return sigma[0], sigma[1]
    
    @partial(jit, static_argnames=["self"])
    def predict_sigma(self, *xy) -> Tuple[jnp.float64, jnp.float64]:
        """Use GP prediction mean of sigma_model to get σ(x1), σ(x2)"""
        x1 = jnp.array(xy[:self._n])
        x2 = jnp.array(xy[self._n:])
        Xstar = jnp.stack([x1, x2])  # shape: (2, d)

        # Compute K and its Cholesky decomposition
        K = self.sigma_kernel.kernel_sameX(self.sigma_params, self.x_array)
        Ks = jnp.squeeze(K)  # shape: (N, N)

        epsilon_M = self.sigma_epsilon * jnp.eye(self.cov_noise.shape[0])
        L = jnp.linalg.cholesky(Ks + self.cov_noise + epsilon_M)
        alpha = jnp.linalg.solve(L.T, jnp.linalg.solve(L, self.y_noise))

        # Compute predictive mean
        Kstar = self.sigma_kernel.kernel_diffX(self.sigma_params, self.x_array, Xstar)  # shape: (N, 2)
        Kstars = jnp.squeeze(Kstar)

        sigma = jnp.dot(Kstars.T, alpha)  # shape: (2,)
        return sigma[0], sigma[1]
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        return None
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        return None
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        return None

class MaternKernel(Kernel):
    """The General Matern kernels
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model. 
    """
    
    prior_lambda : List[Prior_Info]
    prior_sigma : Prior_Info
    nu : float

    def __init__(self, n, nu, prior_lambda = None, prior_sigma = None):
        """Initialization with given paramters"""
        self._Kernel_n = 1
        self._n = n
        self.nu = float(nu)
        self._kv = make_kv_any(self.nu)
        self.prior_lambda = prior_lambda
        self.prior_sigma = prior_sigma
        return    
        
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """
        Stable Matérn kernel k(x1, y1) for training (function-function block).
        - Small-r polynomial (Taylor) branch up to r^(taylor_order_r) for AD stability.
        - Smooth C1 blend between small-r polynomial and exact forms.
        - Supports both half-integer ν (closed forms) and general ν (Bessel Kν).
        - Returns float64 scalar.

        Notes:
          * For m-th order derivatives via autodiff, set self.taylor_order_r >= 2*m.
          * Uses float64 throughout; ensure inputs are float64 to avoid precision issues.
        """
        diff = x1 - y1
        # -----------------------------
        # Hyperparameters and geometry
        # -----------------------------
        lamb   = jnp.exp(params.loglamb)               # (d,) ARD length scales
        sigma  = jnp.exp(params.logsigma)              # scalar amplitude
        sigma2 = jnp.squeeze(sigma * sigma)

        nu     = self.nu                                # scalar smoothness
        eps = 0.0
        scale = diff / lamb
        
        r2 = jnp.dot(scale, scale)
        beta = jnp.sqrt(2.0 * nu)
        br2  = beta * beta * r2
        br2 = jnp.squeeze(br2)
        
        if nu == 0.5:
            k = sigma2 * jnp.exp(-r)
        elif nu == 1.5:
            
            br = beta * r
            k = sigma2 * (1.0 + br) * jnp.exp(-br)
        elif nu == 2.5:
            beta = jnp.sqrt(5.0)
            br = beta * r
            k = sigma2 * (1.0 + br + (br * br) / 3.0) * jnp.exp(-br)
        elif nu == 3.5:
            # β = sqrt(7)
            
            def _series72(op):
                br2, sigma2, br0, br1 = op
                return sigma2 * (
                    1.0
                    - 0.1         * br2
                    + (1.0/120.0) * (br2 * br2)
                    - (1.0/720.0) * (br2 * br2 * br2)
                )

            def _exact72(op):
                br2, sigma2, br0, br1 = op
                br = jnp.sqrt(br2)
                P  = (1.0 + br + 2.0 * (br * br) / 5.0 + (br * br * br) / 15.0)
                return sigma2 * P * jnp.exp(-br)
            
            def _blend72(op):
                br2, sigma2, br0, br1 = op
                s = _series72(op)
                e = _exact72(op)
                br = jnp.sqrt(br2)
                inv_d = 1.0 / (br1 - br0)
                t = jnp.clip((br - br0) * inv_d, 0.0, 1.0)
                w = t**3 * (t * (6.0 * t - 15.0) + 10.0)   # C2 smoothstep (quintic)
                return s + (e - s) * w
            
            br_small_switch = 1e-5
            br_large_switch = 0.1
            
            op = (br2, sigma2, br_small_switch, br_large_switch)
            
            k = lax.cond(br2 < br_small_switch * br_small_switch, _series72,
                lambda op_: lax.cond(
                    br2 < br_large_switch * br_large_switch,
                    _blend72,
                    _exact72,
                    op_
                ),
                op
            )
            
        else:
            z        = jnp.sqrt(2.0 * nu) * r
            log_c    = 2.0*jnp.log(sigma) + (1.0 - nu)*jnp.log(2.0) - gammaln(nu)
            log_term = nu * jnp.log(jnp.maximum(z, jnp.asarray(1e-40, z.dtype)))
            Knu      = self._kv(z)
            k        = jnp.exp(log_c + log_term) * Knu

        return k

        
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
        sum_p += jnp.log(self.prior_sigma.Prior_Possibility(sigma))
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
            sum_p += params.loglamb[i]
        sum_p += jnp.log(self.prior_sigma.Prior_Possibility(sigma))
        sum_p += params.logsigma
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        keys = jax.random.split(key, len(self.prior_lambda) + 1)
        
        p = []
        
        for i in range(len(self.prior_lambda)):
            p.append(jnp.log(self.prior_lambda[i].Prior_Gen(keys[i], shape)))
            
        p.append(jnp.log(self.prior_sigma.Prior_Gen(keys[len(self.prior_lambda)], shape)))
        
        p0 = np.array(p[0])
        for i in range(1, len(p)):
            p0 = np.concatenate((p0, p[i]), axis=1)
        
        return p0

class MaternKernel_nD_multi(MaternKernel):
    """The nD RBF kernels with correlated derivatives
    
    
    """
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : Params, *xy) -> jnp.float64:
        """Calculate kernel for automatic differentiation purpose"""
        """
        Stable Matérn kernel k(x1, y1) for training (function-function block).
        - Small-r polynomial (Taylor) branch up to r^(taylor_order_r) for AD stability.
        - Smooth C1 blend between small-r polynomial and exact forms.
        - Supports both half-integer ν (closed forms) and general ν (Bessel Kν).
        - Returns float64 scalar.

        Notes:
          * For m-th order derivatives via autodiff, set self.taylor_order_r >= 2*m.
          * Uses float64 throughout; ensure inputs are float64 to avoid precision issues.
        """
        diff = jnp.array(xy[0 : self._n], jnp.float64) - jnp.array(xy[self._n : ], jnp.float64)
        # -----------------------------
        # Hyperparameters and geometry
        # -----------------------------
        lamb   = jnp.exp(params.loglamb)               # (d,) ARD length scales
        sigma  = jnp.exp(params.logsigma)              # scalar amplitude
        sigma2 = jnp.squeeze(sigma * sigma)
        
        nu     = self.nu                                # scalar smoothness
        eps = 0.0
        scale = diff / lamb
        
        r2 = jnp.dot(scale, scale)
        beta = jnp.sqrt(2.0 * nu)
        br2  = beta * beta * r2
        br2 = jnp.squeeze(br2)
        
        if nu == 0.5:
            k = sigma2 * jnp.exp(-r)
        elif nu == 1.5:
            
            br = beta * r
            k = sigma2 * (1.0 + br) * jnp.exp(-br)
        elif nu == 2.5:
            beta = jnp.sqrt(5.0)
            br = beta * r
            k = sigma2 * (1.0 + br + (br * br) / 3.0) * jnp.exp(-br)
        elif nu == 3.5:
            # β = sqrt(7)
            
            def _series72(op):
                br2, sigma2, br0, br1 = op
                return sigma2 * (
                    1.0
                    - 0.1         * br2
                    + (1.0/120.0) * (br2 * br2)
                    - (1.0/720.0) * (br2 * br2 * br2)
                )

            def _exact72(op):
                br2, sigma2, br0, br1 = op
                br = jnp.sqrt(br2)
                P  = (1.0 + br + 2.0 * (br * br) / 5.0 + (br * br * br) / 15.0)
                return sigma2 * P * jnp.exp(-br)
            
            def _blend72(op):
                br2, sigma2, br0, br1 = op
                s = _series72(op)
                e = _exact72(op)
                br = jnp.sqrt(br2)
                inv_d = 1.0 / (br1 - br0)
                t = jnp.clip((br - br0) * inv_d, 0.0, 1.0)
                w = t**3 * (t * (6.0 * t - 15.0) + 10.0)   # C2 smoothstep (quintic)
                return s + (e - s) * w
            
            br_small_switch = 1e-5
            br_large_switch = 0.1
            
            op = (br2, sigma2, br_small_switch, br_large_switch)
            
            k = lax.cond(br2 < br_small_switch * br_small_switch, _series72,
                lambda op_: lax.cond(
                    br2 < br_large_switch * br_large_switch,
                    _blend72,
                    _exact72,
                    op_
                ),
                op
            )
            
        else:
            z        = jnp.sqrt(2.0 * nu) * r
            log_c    = 2.0*jnp.log(sigma) + (1.0 - nu)*jnp.log(2.0) - gammaln(nu)
            log_term = nu * jnp.log(jnp.maximum(z, jnp.asarray(1e-40, z.dtype)))
            Knu      = self._kv(z)
            k        = jnp.exp(log_c + log_term) * Knu

        return k
    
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

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on first variable for X and Xstar"""
        arr = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
        for i in range(1, len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            arr = jnp.concatenate((arr, z), axis=1)
        return arr
    
    # Should be X * (4*Xstar)
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on second variable for X and Xstar"""
        arr = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
        for i in range(1, len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            arr = jnp.concatenate((arr, z), axis=1)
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
    
class RBFKernel(Kernel):
    """The General RBF kernels
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model. 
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
        """Calculate kernel for training purpose"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
        sum_p += jnp.log(self.prior_sigma.Prior_Possibility(sigma))
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
            sum_p += params.loglamb[i]
        sum_p += jnp.log(self.prior_sigma.Prior_Possibility(sigma))
        sum_p += params.logsigma
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        keys = jax.random.split(key, len(self.prior_lambda) + 1)
        
        p = []
        
        for i in range(len(self.prior_lambda)):
            p.append(jnp.log(self.prior_lambda[i].Prior_Gen(keys[i], shape)))
            
        p.append(jnp.log(self.prior_sigma.Prior_Gen(keys[len(self.prior_lambda)], shape)))
        
        p0 = np.array(p[0])
        for i in range(1, len(p)):
            p0 = np.concatenate((p0, p[i]), axis=1)
        
        return p0
        
        
class RBFKernel_nD_multi(RBFKernel):
    """The nD RBF kernels with correlated derivatives
    
    
    """
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : Params, *xy) -> jnp.float64:
        """Calculate kernel for automatic differentiation purpose"""
        diff = jnp.array(xy[0 : self._n], jnp.float64) - jnp.array(xy[self._n : ], jnp.float64)
        
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)
        sigma = jnp.exp(params.logsigma)
        sigma2 = sigma * sigma
        
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        return jnp.squeeze(sigma2 * jnp.exp(sqdist))
    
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

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on first variable for X and Xstar"""
        arr = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
        for i in range(1, len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            arr = jnp.concatenate((arr, z), axis=1)
        return arr
    
    # Should be X * (4*Xstar)
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on second variable for X and Xstar"""
        arr = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
        for i in range(1, len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            arr = jnp.concatenate((arr, z), axis=1)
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
    
class RBFKernel_nD_multi_input_derivative(RBFKernel):
    """The nD RBF kernels with correlated derivatives and input of derivatives
    
    
    """
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : Params, *xy) -> jnp.float64:
        """Calculate kernel for automatic differentiation purpose"""
        diff = jnp.array(xy[0 : self._n], jnp.float64) - jnp.array(xy[self._n : ], jnp.float64)
        
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)
        sigma = jnp.exp(params.logsigma)
        sigma2 = sigma * sigma
        
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        return jnp.squeeze(sigma2 * jnp.exp(sqdist))
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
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
    """The nD RBF kernels with correlated derivatives and input of derivatives
    
    
    """
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : Params, *xy) -> jnp.float64:
        """Calculate kernel for automatic differentiation purpose"""
        diff = jnp.array(xy[0 : self._n], jnp.float64) - jnp.array(xy[self._n : ], jnp.float64)
        
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)
        sigma = jnp.exp(params.logsigma)
        sigma2 = sigma * sigma
        
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        return jnp.squeeze(sigma2 * jnp.exp(sqdist))
    
    @partial(jit, static_argnames=['self', 'order_array'])
    def derivative_kernel_1(self, params : Params, order_array : jnp.ndarray, *xy):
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
        """Calculate kernel for X and Xstar"""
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
        """Calculate kernel for training purpose"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        alpha = jnp.exp(params.logalpha)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
        sum_p += jnp.log(self.prior_sigma.Prior_Possibility(sigma))
        sum_p += jnp.log(self.prior_alpha.Prior_Possibility(alpha))
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        lamb = jnp.exp(params.loglamb)
        sigma = jnp.exp(params.logsigma)
        alpha = jnp.exp(params.logalpha)
        
        sum_p = 0.0
        for i in range(len(lamb)):
            sum_p += jnp.log(self.prior_lambda[i].Prior_Possibility(lamb[i]))
            sum_p += params.loglamb[i]
        sum_p += jnp.log(self.prior_sigma.Prior_Possibility(sigma))
        sum_p += params.logsigma
        sum_p += jnp.log(self.prior_alpha.Prior_Possibility(alpha))
        sum_p += params.logalpha
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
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
    
class RQKernel_nD_multi(RQKernel):
    """The Rational Quadratic kernel with correlated derivatives
    
    
    """
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : Params, *xy) -> jnp.float64:
        """Calculate kernel for automatic differentiation purpose"""
        diff = jnp.array(xy[0 : self._n], jnp.float64) - jnp.array(xy[self._n : ], jnp.float64)
        
        lamb = jnp.exp(params.loglamb)
        lamb2inv = 1.0 / (lamb * lamb)
        sigma = jnp.exp(params.logsigma)
        sigma2 = sigma * sigma
        alpha = jnp.exp(params.logalpha)
        
        sqdist = 0.5 * jnp.inner(jnp.multiply(diff, jnp.multiply(lamb2inv, 1.0 / alpha)), diff)
        return jnp.squeeze(sigma2 * jnp.power(1.0 + sqdist, - 1.0 * alpha))
    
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

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on first variable for X and Xstar"""
        arr = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
        for i in range(1, len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            arr = jnp.concatenate((arr, z), axis=1)
        return arr
    
    # Should be X * (4*Xstar)
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on second variable for X and Xstar"""
        arr = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
        for i in range(1, len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            arr = jnp.concatenate((arr, z), axis=1)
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
    
class multi_CPKernel(Kernel):
    """The change point kernel with multi kernels
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of the kernels.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _cent_points: jnp.ndarray -- The center point for each kernel
    :var _smearing: jnp.ndarray -- The coefficient for each kernel
    :var _sharpness: jnp.ndarray -- The exponential factor on each kernel
    :var _kernels: list of Kernel -- The (sub-)kernels inside of the kernel.
    """

    _cent_points: jnp.ndarray
    _smearing: jnp.ndarray
    _sharpness: jnp.ndarray
        
    def __init__(self, Kernel_n: jnp.int32, n: jnp.int32, cent_points: jnp.ndarray, smearing: jnp.ndarray, sharpness: jnp.ndarray, kernels):
        """Initialization with given paramters"""
        self._Kernel_n = Kernel_n
        self._n = n
        self._cent_points = cent_points
        self._smearing = smearing
        self._sharpness = sharpness
        self._kernels = kernels
    
    """Getters and Setters for the instance variables"""
    
    @property
    def cent_points(self):
        return self._cent_points
    
    @cent_points.setter
    def cent_points(self,cent_points_value):
        self._cent_points = cent_points_value
        
    @property
    def smearing(self):
        return self._smearing
    
    @smearing.setter
    def smearing(self,smearing_value):
        self._smearing = smearing_value
        
    @property
    def sharpness(self):
        return self._sharpness
    
    @sharpness.setter
    def sharpness(self, sharpness_value):
        self._sharpness = sharpness_value
        
    @property
    def kernels(self):
        return self._kernels
    
    @kernels.setter
    def kernels(self, kernels_value):
        self._kernels = kernels_value
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        distx1 = jnp.linalg.norm((x1 - self._cent_points) * (x1 - self._cent_points), axis = 1)
        disty1 = jnp.linalg.norm((y1 - self._cent_points) * (y1 - self._cent_points), axis = 1)
        sigx1 = self._smearing * jnp.exp(- 1.0 * distx1 / self._sharpness)
        sigx1_filter = (sigx1 != 0) * sigx1 + (sigx1 == 0) * jnp.finfo(jnp.float64).tiny
        sigy1 = self._smearing * jnp.exp(- 1.0 * disty1 / self._sharpness)
        sigy1_filter = (sigy1 != 0) * sigy1 + (sigy1 == 0) * jnp.finfo(jnp.float64).tiny
        normx1 = jnp.sum(sigx1_filter)
        normy1 = jnp.sum(sigy1_filter)
        sigx1 = sigx1_filter / normx1
        sigy1 = sigy1_filter / normy1
         
        result = 0.0
        
        for i in range(self._Kernel_n):
            result += jnp.squeeze(self._kernels[i].covfn_train(params.params_list[i], x1, y1) * sigx1[i] * sigy1[i])
        
        return result
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            sum_p += jnp.log(self._kernels[i].log_prior(params.params_list[i]))
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            sum_p += jnp.log(self._kernels[i].log_prior_sampling(params.params_list[i]))
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        keys = jax.random.split(key, self._Kernel_n)
        
        p0 = self._kernels[0].samples_make(keys[0], shape)
        for i in range(1, self._Kernel_n):
            p0 = jnp.concatenate((p0, self._kernels[i].samples_make(keys[i], shape)), axis=1)
            
        return p0

class multi_CPKernel_nD_multi(multi_CPKernel):
    """The change point kernel with correlated derivatives
    
    
    """
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : PyTreeNode, *xy) -> jnp.float64:
        """Calculate kernel for automatic differentiation purpose"""
        x1 = jnp.array(xy[0 : self._n], jnp.float64)
        y1 = jnp.array(xy[self._n : ], jnp.float64)
 
        distx1 = jnp.linalg.norm((x1 - self._cent_points) * (x1 - self._cent_points), axis = 1)
        disty1 = jnp.linalg.norm((y1 - self._cent_points) * (y1 - self._cent_points), axis = 1)
        sigx1 = self._smearing * jnp.exp(- 1.0 * distx1 / self._sharpness)
        sigx1_filter = (sigx1 != 0) * sigx1 + (sigx1 == 0) * jnp.finfo(jnp.float64).tiny
        sigy1 = self._smearing * jnp.exp(- 1.0 * disty1 / self._sharpness)
        sigy1_filter = (sigy1 != 0) * sigy1 + (sigy1 == 0) * jnp.finfo(jnp.float64).tiny
        normx1 = jnp.sum(sigx1_filter)
        normy1 = jnp.sum(sigy1_filter)
        sigx1 = sigx1_filter / normx1
        sigy1 = sigy1_filter / normy1
         
        result = 0.0
        
        for i in range(self._Kernel_n):
            result += jnp.squeeze(self._kernels[i].covfn(params.params_list[i], *xy) * sigx1[i] * sigy1[i])
        
        return result
    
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
    
    # Should be (4*Xstar) * (4*Xstar)
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : PyTreeNode, X : jnp.ndarray, orderm : jnp.ndarray):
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

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on first variable for X and Xstar"""
        arr = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
        for i in range(1, len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            arr = jnp.concatenate((arr, z), axis=1)
        return arr
    
    # Should be X * (4*Xstar)
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on second variable for X and Xstar"""
        arr = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
        for i in range(1, len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            arr = jnp.concatenate((arr, z), axis=1)
        return arr
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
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
    
class multi_CPKernel_flexible(Kernel):
    """The change point kernel with multi kernels
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of the kernels.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _kernels: list of Kernel -- The (sub-)kernels inside of the kernel.
    """
    
    prior_cent_points : List[Prior_Info]
    prior_smearing : List[Prior_Info]
    prior_sharpness : List[Prior_Info]
        
    def __init__(self, Kernel_n: jnp.int32, n: jnp.int32, kernels, prior_cent_points = None, prior_smearing = None, prior_sharpness = None):
        """Initialization with given paramters"""
        self._Kernel_n = Kernel_n
        self._n = n
        self._kernels = kernels
        self.prior_cent_points = prior_cent_points
        self.prior_smearing = prior_smearing
        self.prior_sharpness = prior_sharpness
    
    """Getters and Setters for the instance variables"""
        
    @property
    def kernels(self):
        return self._kernels
    
    @kernels.setter
    def kernels(self, kernels_value):
        self._kernels = kernels_value
    
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params : PyTreeNode, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        smearing_list = jnp.exp(params.smearing_list)
        sharpness_list = jnp.exp(params.sharpness_list)
        
        distx1 = jnp.linalg.norm((x1 - params.cent_points_list) * (x1 - params.cent_points_list), axis = 1)
        disty1 = jnp.linalg.norm((y1 - params.cent_points_list) * (y1 - params.cent_points_list), axis = 1)
        sigx1 = smearing_list * jnp.exp(- 1.0 * distx1 / sharpness_list)
        sigx1_filter = (sigx1 != 0) * sigx1 + (sigx1 == 0) * jnp.finfo(jnp.float64).tiny
        sigy1 = smearing_list * jnp.exp(- 1.0 * disty1 / sharpness_list)
        sigy1_filter = (sigy1 != 0) * sigy1 + (sigy1 == 0) * jnp.finfo(jnp.float64).tiny
        normx1 = jnp.sum(sigx1_filter)
        normy1 = jnp.sum(sigy1_filter)
        sigx1 = sigx1_filter / normx1
        sigy1 = sigy1_filter / normy1
         
        result = 0.0
        
        for i in range(self._Kernel_n):
            result += jnp.squeeze(self._kernels[i].covfn_train(params.params_list[i], x1, y1) * sigx1[i] * sigy1[i])
        
        return result
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        smearing_list = jnp.exp(params.smearing_list)
        sharpness_list = jnp.exp(params.sharpness_list)
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            sum_p += self._kernels[i].log_prior(params.params_list[i])
        
        for i in range(len(prior_cent_points)):
            sum_p += jnp.log(self.prior_cent_points.Prior_Possibility(params.cent_points_list[i]))
            sum_p += jnp.log(self.prior_smearing.Prior_Possibility(smearing_list[i]))
            sum_p += jnp.log(self.prior_sharpness.Prior_Possibility(sharpness_list[i]))
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        smearing_list = jnp.exp(params.smearing_list)
        sharpness_list = jnp.exp(params.sharpness_list)
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            sum_p += jnp.log(self._kernels[i].log_prior_sampling(params.params_list[i]))
        
        for i in range(len(prior_cent_points)):
            sum_p += jnp.log(self.prior_cent_points.Prior_Possibility(params.cent_points_list[i]))
            sum_p += jnp.log(self.prior_smearing.Prior_Possibility(smearing_list[i]))
            sum_p += params.smearing_list
            sum_p += jnp.log(self.prior_sharpness.Prior_Possibility(sharpness_list[i]))
            sum_p += params.sharpness_list
            
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        keys = jax.random.split(key, self._Kernel_n + 3 * len(self.prior_cent_points))
        
        p0 = self._kernels[0].samples_make(keys[0], shape)
        for i in range(1, self._Kernel_n):
            p0 = jnp.concatenate((p0, self._kernels[i].samples_make(keys[i], shape)), axis=1)
            
        for i in range(len(self.prior_cent_points)):
            p0 = jnp.concatenate((p0, self.prior_cent_points[i].Prior_Gen(keys[self._Kernel_n + i], shape)), axis=1)
            
        for i in range(len(self.prior_smearing)):
            p0 = jnp.concatenate((p0, jnp.log(self.prior_smearing[i].Prior_Gen(keys[self._Kernel_n + len(self.prior_cent_points) + i], shape))), axis=1)
            
        for i in range(len(self.prior_sharpness)):
            p0 = jnp.concatenate((p0, jnp.log(self.prior_sharpness[i].Prior_Gen(keys[self._Kernel_n + len(self.prior_cent_points) + len(self.prior_smearing) + i], shape))), axis=1)
            
        return p0

class multi_CPKernel_flexible_nD_multi(multi_CPKernel_flexible):
    """The change point kernel with correlated derivatives
    
    
    """
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : PyTreeNode, *xy) -> jnp.float64:
        """Calculate kernel for automatic differentiation purpose"""
        x1 = jnp.array(xy[0 : self._n], jnp.float64)
        y1 = jnp.array(xy[self._n : ], jnp.float64)
 
        smearing_list = jnp.exp(params.smearing_list)
        sharpness_list = jnp.exp(params.sharpness_list)
    
        distx1 = jnp.linalg.norm((x1 - params.cent_points_list) * (x1 - params.cent_points_list), axis = 1)
        disty1 = jnp.linalg.norm((y1 - params.cent_points_list) * (y1 - params.cent_points_list), axis = 1)
        sigx1 = smearing_list * jnp.exp(- 1.0 * distx1 / sharpness_list)
        sigx1_filter = (sigx1 != 0) * sigx1 + (sigx1 == 0) * jnp.finfo(jnp.float64).tiny
        sigy1 = smearing_list * jnp.exp(- 1.0 * disty1 / sharpness_list)
        sigy1_filter = (sigy1 != 0) * sigy1 + (sigy1 == 0) * jnp.finfo(jnp.float64).tiny
        normx1 = jnp.sum(sigx1_filter)
        normy1 = jnp.sum(sigy1_filter)
        sigx1 = sigx1_filter / normx1
        sigy1 = sigy1_filter / normy1
         
        result = 0.0
        
        for i in range(self._Kernel_n):
            result += jnp.squeeze(self._kernels[i].covfn(params.params_list[i], *xy) * sigx1[i] * sigy1[i])
        
        return result
    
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
    
    # Should be (4*Xstar) * (4*Xstar)
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : PyTreeNode, X : jnp.ndarray, orderm : jnp.ndarray):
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

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on first variable for X and Xstar"""
        arr = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
        for i in range(1, len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            arr = jnp.concatenate((arr, z), axis=1)
        return arr
    
    # Should be X * (4*Xstar)
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on second variable for X and Xstar"""
        arr = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
        for i in range(1, len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            arr = jnp.concatenate((arr, z), axis=1)
        return arr
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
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

class multi_sum_Kernel(Kernel):
    """The change point kernel with multi kernels
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of the kernels.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _cent_points: jnp.ndarray -- The center point for each kernel
    :var _smearing: jnp.ndarray -- The coefficient for each kernel
    :var _sharpness: jnp.ndarray -- The exponential factor on each kernel
    :var _kernels: list of Kernel -- The (sub-)kernels inside of the kernel.
    """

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
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        result = 0.0
        
        for i in range(self._Kernel_n):
            result += jnp.squeeze(self._kernels[i].covfn_train(params.params_list[i], x1, y1) * self.coeffs[i])
        
        return result
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            part_p = self._kernels[i].log_prior(params.params_list[i])
            if part_p is not None:
                sum_p += part_p
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            part_p = self._kernels[i].log_prior_sampling(params.params_list[i])
            if part_p is not None:
                sum_p += part_p
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        keys = jax.random.split(key, self._Kernel_n)
        
        p0 = self._kernels[0].samples_make(keys[0], shape)
        for i in range(1, self._Kernel_n):
            part_p0 = self._kernels[i].samples_make(keys[i], shape)
            if part_p0 is not None:
                p0 = jnp.concatenate((p0, part_p0), axis=1)
            
        return p0

class multi_sum_Kernel_nD_multi(multi_sum_Kernel):
    """The change point kernel with correlated derivatives
    
    
    """
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : PyTreeNode, *xy) -> jnp.float64:
        """Calculate kernel for automatic differentiation purpose"""
        x1 = jnp.array(xy[0 : self._n], jnp.float64)
        y1 = jnp.array(xy[self._n : ], jnp.float64)
         
        result = 0.0
        
        for i in range(self._Kernel_n):
            result += jnp.squeeze(self._kernels[i].covfn(params.params_list[i], *xy) * self.coeffs[i])
        
        return result
    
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
    
    # Should be (4*Xstar) * (4*Xstar)
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : PyTreeNode, X : jnp.ndarray, orderm : jnp.ndarray):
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

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on first variable for X and Xstar"""
        arr = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
        for i in range(1, len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            arr = jnp.concatenate((arr, z), axis=1)
        return arr
    
    # Should be X * (4*Xstar)
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on second variable for X and Xstar"""
        arr = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
        for i in range(1, len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            arr = jnp.concatenate((arr, z), axis=1)
        return arr
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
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
    
class multi_prod_Kernel(Kernel):
    """The change point kernel with multi kernels
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of the kernels.
    :var _n: jnp.int64 -- The dimension of the model.
    :var _cent_points: jnp.ndarray -- The center point for each kernel
    :var _smearing: jnp.ndarray -- The coefficient for each kernel
    :var _sharpness: jnp.ndarray -- The exponential factor on each kernel
    :var _kernels: list of Kernel -- The (sub-)kernels inside of the kernel.
    """

    _coeff: jnp.ndarray
        
    def __init__(self, Kernel_n: jnp.int32, n: jnp.int32, coeff: jnp.ndarray, kernels):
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
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        result = self.coeff
        
        for i in range(self._Kernel_n):
            result *= jnp.squeeze(self._kernels[i].covfn_train(params.params_list[i], x1, y1))
        
        return result
    
    @partial(jit, static_argnames=['self'])
    def log_prior(self, params : Params) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            part_p = self._kernels[i].log_prior(params.params_list[i])
            if part_p is not None:
                sum_p += part_p
        
        return sum_p
    
    @partial(jit, static_argnames=['self'])
    def log_prior_sampling(self, params : Params) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        sum_p = 0.0
        for i in range(self._Kernel_n):
            part_p = self._kernels[i].log_prior_sampling(params.params_list[i])
            if part_p is not None:
                sum_p += part_p
        
        return sum_p
    
    def samples_make(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Calculate kernel for training purpose"""
        
        keys = jax.random.split(key, self._Kernel_n)
        
        p0 = self._kernels[0].samples_make(keys[0], shape)
        for i in range(1, self._Kernel_n):
            part_p0 = self._kernels[i].samples_make(keys[i], shape)
            if part_p0 is not None:
                p0 = jnp.concatenate((p0, part_p0), axis=1)
            
        return p0

class multi_prod_Kernel_nD_multi(multi_prod_Kernel):
    """The change point kernel with correlated derivatives
    
    
    """
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : PyTreeNode, *xy) -> jnp.float64:
        """Calculate kernel for automatic differentiation purpose"""
        x1 = jnp.array(xy[0 : self._n], jnp.float64)
        y1 = jnp.array(xy[self._n : ], jnp.float64)
         
        result = self.coeff
        
        for i in range(self._Kernel_n):
            result *= jnp.squeeze(self._kernels[i].covfn(params.params_list[i], *xy))
        
        return result
    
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
    
    # Should be (4*Xstar) * (4*Xstar)
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_derivative(self, params : PyTreeNode, X : jnp.ndarray, orderm : jnp.ndarray):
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

    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_1(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on first variable for X and Xstar"""
        arr = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
        for i in range(1, len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_1(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            arr = jnp.concatenate((arr, z), axis=1)
        return arr
    
    # Should be X * (4*Xstar)
    @partial(jit, static_argnames=['self', 'order'])
    def kernel_diffX_derivative_2(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray, order : jnp.ndarray):
        """Make the correlated derivative kernel on second variable for X and Xstar"""
        arr = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[0][:], *(tuple(x) + tuple(y))))(Xstar))(X)
        for i in range(1, len(order)):
            z = vmap(lambda x: vmap(lambda y: self.derivative_kernel_2(params, order[i][:], *(tuple(x) + tuple(y))))(Xstar))(X)
            arr = jnp.concatenate((arr, z), axis=1)
        return arr
    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_diffX_derivative(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray, orderm : jnp.ndarray):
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
    "FixedNoiseKernel": "NoParams",
    "MaternKernel": "MaternParams",
    "MaternKernel_nD_multi": "RBFParams",
    "RBFKernel": "RBFParams",
    "RBFKernel_nD_multi": "RBFParams",
    "RBFKernel_nD_multi_input_derivative": "RBFParams",
    "RBFKernel_nD_multi_input_derivative_flexible": "RBFParams",
    "RQKernel": "RQParams",
    "RQKernel_nD_multi": "RQParams",
    "multi_CPKernel": "multi_CP_Params",
    "multi_CPKernel_nD_multi": "multi_CP_Params",
    "multi_CPKernel_flexible": "multi_CP_flexible_Params",
    "multi_CPKernel_flexible_nD_multi": "multi_CP_flexible_Params",
    "multi_sum_Kernel": "multi_Kernel_Params",
    "multi_sum_Kernel_nD_multi": "multi_Kernel_Params",
    "multi_prod_Kernel": "multi_Kernel_Params",
    "multi_prod_Kernel_nD_multi": "multi_Kernel_Params"
}