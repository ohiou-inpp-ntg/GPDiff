"""Import requirements for the GPModel"""

from GPDiff.Kernels_Math import *
from GPDiff.ParamsSet import *
from GPDiff.Priors import *


"""Import JAX"""

import jax.numpy as jnp
import jax
from jax import grad, jit, vmap
from jax import value_and_grad
from jax import random
from jax import config
from jax import lax
from jax.scipy.optimize import minimize
from functools import partial
from typing import Tuple, Any

"""For 64 bit calculation"""

config.update("jax_enable_x64", True)

"""Import EMCEE for MCMC"""

import emcee
import sys

"""Import sympy"""

from sympy import Derivative, symbols, sympify
from sympy import lambdify


class Corr_Math:
    """Executing GP Fitting with Optimizers and MCMC Sampling for GP Parameters
    
    
    """
    
    """State instance variables
    
    variables:
    
    :var _n: jnp.int64 -- The dimension of the model
    :var _kernel: Kernel -- The kernel of the model
    :var _mean_params: NamedTuple  -- The coefficients for bases of the mean function
    :var _basis_fit: jnp.ndarray (should be one dimension) -- The basis for the mean function
    
    """
    
    _n: jnp.int64
    _kernel: Kernel
    _R: jnp.ndarray
    _S: jnp.ndarray

    const = 1.0 / jnp.sqrt(2.0 * jnp.pi)
    
    def __init__(self, n, kernel, R, S):
        """Initialize the model with the given arguments"""
        self._n = n
        self._kernel = kernel
        self._R = jax.device_put(R)
        self._S = jax.device_put(S)
        self._jit_vgLH_R = jit(value_and_grad(self.minuslogLH_R, 0))
        self._jit_vgPS_R = jit(value_and_grad(self.minuslogPS_R, 0))
        self._jit_vgLH_S = jit(value_and_grad(self.minuslogLH_S, 0))
        self._jit_vgPS_S = jit(value_and_grad(self.minuslogPS_S, 0))

        
    """Getters and Setters for the instance variables"""
        
    @property
    def n(self):
        return self._n
    
    @n.setter
    def n(self, n_value):
        self._n = n_value
        
    @property
    def kernel(self):
        return self._kernel
    
    @kernel.setter
    def kernel(self, kernel_value):
        self._kernel = kernel_value
    
    @partial(jit, static_argnames=['self'])
    def minuslogLH_R(self, params : PyTreeNode, epsilon_M : jnp.ndarray, X : jnp.ndarray) -> jnp.ndarray:
        """Calculate minus of the log likelihood of the GP model with given parameters.
        
        Keyword arguments:
        
        :param params: Params -- The hyperparameters for GP
        :param S: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param m: jnp.int64 -- The number of the correlated dataset.
        :param epsilon_M: jnp.ndarray -- The numerical artifact matrix to resolve the nan error in cholesky decomposition when it is needed.
        
        Returns:
        
        Log likelihood of the model
        """
        
        K = self._kernel.kernel_sameX(params, X)
        Ks = jnp.squeeze(K)
        
        L = jnp.linalg.cholesky(Ks + epsilon_M)
        
        V = lax.linalg.triangular_solve(L, self._R, left_side=True, lower=True, transpose_a=False)
        quad = jnp.sum(V * V)

        return self._R.shape[1] * jnp.sum(jnp.log(jnp.diag(L))) + 1.0 / 2.0 * quad + 0.5 * X.shape[0] * self._R.shape[1] * jnp.log(2.0 * jnp.pi)
    
    @partial(jit, static_argnames=['self'], donate_argnums=(1,))
    def minuslogPS_R(self, params : PyTreeNode, epsilon_M : jnp.ndarray, X : jnp.ndarray, prior_coeff = 1.0) -> jnp.ndarray:
        """Calculate minus of the log Posterior of the GP model with given parameters and given priors."""
        
        log_prior_val = self._kernel.log_prior(params)

        return self.minuslogLH_R(params, epsilon_M) - prior_coeff * log_prior_val
    
    def get_step_LH_R(self, step, opt_state, epsilon_M : jnp.ndarray, X : jnp.ndarray):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogLH)"""
        #loss, grads = value_and_grad(minuslogLH)(params, y, alpha, L, n)
        params = self.get_params(opt_state)
        
        #loss, grads = jit(value_and_grad(self.minuslogLH, 0))(params, SM, epsilon_M, X, y_edited)
        loss, grads = self._jit_vgLH_R(params, epsilon_M, X)

        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads

    def get_step_PS_R(self, step, opt_state, epsilon_M : jnp.ndarray, X : jnp.ndarray, prior_coeff = 1.0):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogPS)"""
        #loss, grads = value_and_grad(minuslogLH)(params, y, alpha, L, n)
        params = self.get_params(opt_state)
        
        #loss, grads = jit(value_and_grad(self.minuslogPS, 0))(params, SM, epsilon_M, X, y_edited, prior_coeff)
        loss, grads = self._jit_vgPS_R(params, epsilon_M, X, prior_coeff)

        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads
    
    def get_train_LH_R(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, epsilon : jnp.float64, X : jnp.ndarray, print_grad = False):
        """Train the GP model with the Maximum Likelihood Estimation(MLE). (minuslogLH)
        
        Keyword arguments:
        
        :param opt_init: -- The function from optimizers
        :param opt_update: -- The function from optimizers
        :param get_params: -- The function from optimizers
        :param init_params: Params -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the state
        
        :param epsilon: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed. (would be multiplied with identity matrix)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param print_grad: bool -- The flag for the printing gradient in training process
        
        Returns:
        
        :return loss array: -- sign-fliped likelihood for the steps.
        :return processed_unit: -- The final state of params, which would be lambda and sigma for RBF.
        :return opt_state: -- The final state of optimizer.
        """
        
        self.opt_init = opt_init
        self.opt_update = jit(opt_update)
        self.get_params = jit(get_params)
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)
        
        tup_X = make_tuple(self._n, X)
        epsilon_M = epsilon * jnp.eye(X.shape[0])
        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_LH_R(i, opt_state, epsilon_M, X)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, opt_state
    
    def get_train_PS_R(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, epsilon : jnp.float64, X : jnp.ndarray, prior_coeff = 1.0, print_grad = False):
        """Train the GP model with the Maximum A Posterior(MAP). (minuslogPS)
        
        Keyword arguments:
        
        :param opt_init: -- The function from optimizers
        :param opt_update: -- The function from optimizers
        :param get_params: -- The function from optimizers
        :param init_params: Params -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the state
        
        :param epsilon: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed. (would be multiplied with identity matrix)
        :param prior_coeff: jnp.float64 -- The coefficeint for the prior.
        :param print_grad: bool -- The flag for the printing gradient in training process
        
        Returns:
        
        :return loss array: -- sign-fliped posterior for the steps.
        :return processed_unit: -- The final state of params, which would be lambda and sigma for RBF.
        :return opt_state: -- The final state of optimizer.
        """
                
        self.opt_init = opt_init
        self.opt_update = jit(opt_update)
        self.get_params = jit(get_params)
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)
        
        tup_X = make_tuple(self._n, X)
        epsilon_M = epsilon * jnp.eye(X.shape[0])
        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_PS_R(i, opt_state, epsilon_M, X)
            loss_array[i] = value
            if i % num_steps_confirm == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, opt_state
    
    def get_status_R(self, params : Params, epsilon : jnp.float64, X : jnp.ndarray):
        """The status of the GP model with the likelihood. (minuslogLH)
        
        Keyword arguments:
        
        :param params: Params -- The hyperparameters for GP

        :param epsilon: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed. (would be multiplied with identity matrix)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        
        Returns:
        
        :return loss: sign-fliped likelihood for the current params
        :return processed_unit: The current state of params, which would be lambda and sigma for RBF.

        """
        
        print(f"{self._n}-dimension model")
        
        tup_X = make_tuple(self._n, X)
        epsilon_M = epsilon * jnp.eye(X.shape[0])
        loss = self.minuslogLH_R(params, epsilon_M, X)
        
        processed_unit = params.process_unit()

        print(f"Minus log value = {loss}")
        params.print_Params()
        
        return loss, processed_unit
    
    @partial(jit, static_argnames=['self'])
    def minuslogLH_S(self, params : PyTreeNode, m : jnp.int64, epsilon_M : jnp.ndarray, X : jnp.ndarray) -> jnp.ndarray:
        """Calculate minus of the log likelihood of the GP model with given parameters.
        
        Keyword arguments:
        
        :param params: Params -- The hyperparameters for GP
        :param S: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param m: jnp.int64 -- The number of the correlated dataset.
        :param epsilon_M: jnp.ndarray -- The numerical artifact matrix to resolve the nan error in cholesky decomposition when it is needed.
        
        Returns:
        
        Log likelihood of the model
        """
        
        K = self._kernel.kernel_sameX(params, X)
        Ks = jnp.squeeze(K)
        
        L = jnp.linalg.cholesky(Ks + epsilon_M)
        
        Y = jnp.linalg.solve(L, self._S)
        X = jnp.linalg.solve(L.T, Y)


        return m * (jnp.sum(jnp.log(jnp.diag(L))) + 1.0 / 2.0 * jnp.sum(jnp.diag(X))) + 0.5 * X.shape[0] * m * jnp.log(2.0 * jnp.pi)
    
    @partial(jit, static_argnames=['self'])
    def minuslogPS_S(self, params : PyTreeNode, m : jnp.int64, epsilon_M : jnp.ndarray, X : jnp.ndarray, prior_coeff = 1.0) -> jnp.ndarray:
        """Calculate minus of the log Posterior of the GP model with given parameters and given priors."""
        
        log_prior_val = self._kernel.log_prior(params)

        return self.minuslogLH_S(params, m, epsilon_M) - prior_coeff * log_prior_val
    
    def get_step_LH_S(self, step, opt_state, m : jnp.int64, epsilon_M : jnp.ndarray, X : jnp.ndarray):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogLH)"""
        #loss, grads = value_and_grad(minuslogLH)(params, y, alpha, L, n)
        params = self.get_params(opt_state)
        
        #loss, grads = jit(value_and_grad(self.minuslogLH, 0))(params, SM, epsilon_M, X, y_edited)
        loss, grads = self._jit_vgLH_S(params, m, epsilon_M, X)

        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads

    def get_step_PS_S(self, step, opt_state, m : jnp.int64, epsilon_M : jnp.ndarray, X : jnp.ndarray, prior_coeff = 1.0):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogPS)"""
        #loss, grads = value_and_grad(minuslogLH)(params, y, alpha, L, n)
        params = self.get_params(opt_state)
        
        #loss, grads = jit(value_and_grad(self.minuslogPS, 0))(params, SM, epsilon_M, X, y_edited, prior_coeff)
        loss, grads = self._jit_vgPS_S(params, m, epsilon_M, X, prior_coeff)

        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads
    
    def get_train_LH_S(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, m : jnp.int64, epsilon : jnp.float64, X : jnp.ndarray, print_grad = False):
        """Train the GP model with the Maximum Likelihood Estimation(MLE). (minuslogLH)
        
        Keyword arguments:
        
        :param opt_init: -- The function from optimizers
        :param opt_update: -- The function from optimizers
        :param get_params: -- The function from optimizers
        :param init_params: Params -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the state
        
        :param epsilon: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed. (would be multiplied with identity matrix)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param print_grad: bool -- The flag for the printing gradient in training process
        
        Returns:
        
        :return loss array: -- sign-fliped likelihood for the steps.
        :return processed_unit: -- The final state of params, which would be lambda and sigma for RBF.
        :return opt_state: -- The final state of optimizer.
        """
        
        self.opt_init = opt_init
        self.opt_update = jit(opt_update)
        self.get_params = jit(get_params)
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)
        
        tup_X = make_tuple(self._n, X)
        epsilon_M = epsilon * jnp.eye(X.shape[0])
        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_LH_S(i, opt_state, m, epsilon_M, X)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, opt_state
    
    def get_train_PS_S(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, m : jnp.int64, epsilon : jnp.float64, X : jnp.ndarray, prior_coeff = 1.0, print_grad = False):
        """Train the GP model with the Maximum A Posterior(MAP). (minuslogPS)
        
        Keyword arguments:
        
        :param opt_init: -- The function from optimizers
        :param opt_update: -- The function from optimizers
        :param get_params: -- The function from optimizers
        :param init_params: Params -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the state
        
        :param epsilon: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed. (would be multiplied with identity matrix)
        :param prior_coeff: jnp.float64 -- The coefficeint for the prior.
        :param print_grad: bool -- The flag for the printing gradient in training process
        
        Returns:
        
        :return loss array: -- sign-fliped posterior for the steps.
        :return processed_unit: -- The final state of params, which would be lambda and sigma for RBF.
        :return opt_state: -- The final state of optimizer.
        """
                
        self.opt_init = opt_init
        self.opt_update = jit(opt_update)
        self.get_params = jit(get_params)
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)
        
        tup_X = make_tuple(self._n, X)
        epsilon_M = epsilon * jnp.eye(X.shape[0])
        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_PS_S(i, opt_state, m, epsilon_M, X)
            loss_array[i] = value
            if i % num_steps_confirm == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, opt_state
    
    def get_status_S(self, params : Params, m : jnp.int64, epsilon : jnp.float64, X : jnp.ndarray):
        """The status of the GP model with the likelihood. (minuslogLH)
        
        Keyword arguments:
        
        :param params: Params -- The hyperparameters for GP

        :param epsilon: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed. (would be multiplied with identity matrix)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        
        Returns:
        
        :return loss: sign-fliped likelihood for the current params
        :return processed_unit: The current state of params, which would be lambda and sigma for RBF.

        """
        
        print(f"{self._n}-dimension model")
        
        tup_X = make_tuple(self._n, X)
        epsilon_M = epsilon * jnp.eye(X.shape[0])
        loss = self.minuslogLH_S(params, m, epsilon_M, X)
        
        processed_unit = params.process_unit()

        print(f"Minus log value = {loss}")
        params.print_Params()
        
        return loss, processed_unit
    
    
def make_tuple(n, X : jnp.ndarray):
    """Make the dataset as tuple."""
    eval_str = "("
    for i in range(n - 1):
        eval_str += f"X[:, {i}], "
    eval_str += f"X[:, {n - 1}],)"

    return eval(eval_str)

def convert_to_array(params : RBFParams) -> jnp.ndarray:
        
    array = jnp.concatenate((params.loglamb, params.logsigma), axis=None)

    return array