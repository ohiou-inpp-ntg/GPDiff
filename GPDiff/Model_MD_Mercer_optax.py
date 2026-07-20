"""Import requirements for the GPModel"""

from GPDiff.Kernels_MD_Mercer_optax import *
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
import optax

"""For 64 bit calculation"""

config.update("jax_enable_x64", True)

"""Import EMCEE for MCMC"""

import emcee
import sys

"""Import sympy"""

import sympy
from sympy import Derivative, symbols, sympify
from sympy import lambdify


class GPModel_MD:
    """Executing GP Fitting with Optimizers with Deviation Kernel with optax
    
    
    """
    
    """State instance variables
    
    variables:
    
    :var _n: jnp.int64 -- The dimension of the model
    :var _mean_kernel: Kernel -- The mean kernel of the model
    :var _cov_kernel: Kernel -- The covariance kernel of the model
    :var _params_fit: jnp.ndarray  -- The coefficients for bases of the predefined mean function
    :var _basis_fit: jnp.ndarray (should be one dimension) -- The basis for the mean function
    :var _sw_L_gen: jnp.bool_ -- The boolean variable for switching the L generation in the training process (for the efficiency of training)
    :var _L_gen: jnp.ndarray -- The L generated in the training process (for the efficiency of training)
    :var _epsilon_Generator: jnp.ndarray -- The epsilon array or scalar for sample generation
    :var _order: Tuple[Tuple[int,...], ...] -- The derivative information for the prediction for sample generation (shape = (number_of_derivatives, n))
    :var _Xstar: jnp.ndarray -- The test points for sample generation

    """
    
    _n: jnp.int64
    _mean_kernel: Kernel
    _cov_kernel: Kernel
    _params_fit: jnp.ndarray
    _basis_fit: jnp.ndarray
    _sw_L_gen : jnp.bool_
    _L_gen : jnp.ndarray
    _epsilon_Generator : jnp.ndarray
    _order : Tuple[Tuple[int,...], ...]
    _Xstar : jnp.ndarray

    const = 1.0 / jnp.sqrt(2.0 * jnp.pi)
    
    def __init__(self, n, mean_kernel, cov_kernel, params_fit, basis_fit):
        """Initialize the model with the given arguments"""
        self._n = n
        self._mean_kernel = mean_kernel
        self._cov_kernel = cov_kernel
        self._params_fit = params_fit
        self._basis_fit = basis_fit
        self._sw_L_gen = False
        self._epsilon_Generator = 0.0
        self._order = None
        self._Xstar = jnp.ones((2,), jnp.float64)
        self._mean_function = [lambda x : x * 0]
        self._jit_vgLH = jit(value_and_grad(self.minuslogLH, 0))
        self._jit_vgLH_ID = partial(jit, static_argnames=['orderm_input'])(value_and_grad(self.minuslogLH_input_derivative, 0))
        self._jit_vgPS = jit(value_and_grad(self.minuslogPS, 0))
        self._jit_vgPS_ID = partial(jit, static_argnames=['orderm_input'])(value_and_grad(self.minuslogPS_input_derivative, 0))

        
    """Getters and Setters for the instance variables"""
        
    @property
    def n(self):
        return self._n
    
    @n.setter
    def n(self, n_value):
        self._n = n_value
        
    @property
    def mean_kernel(self):
        return self._mean_kernel
    
    @property
    def cov_kernel(self):
        return self._cov_kernel
    
    @property
    def params_fit(self):
        return self._params_fit
    
    @property
    def basis_fit(self):
        return self._basis_fit
    
    @property
    def mean_function(self):
        return self._mean_function    
    
    @mean_kernel.setter
    def mean_kernel(self, mean_kernel_value):
        self._mean_kernel = mean_kernel_value
    
    @cov_kernel.setter
    def cov_kernel(self, cov_kernel_value):
        self._cov_kernel = cov_kernel_value
        
    @params_fit.setter
    def params_fit(self, params_fit_value):
        self._params_fit = params_fit_value
        
    @basis_fit.setter
    def basis_fit(self, basis_fit_value):
        self._basis_fit = basis_fit_value
        
    @mean_function.setter
    def mean_function(self, mean_function_value):
        self._mean_function = mean_function_value    
    
    @partial(jit, static_argnames=['self'])
    def Calc_Ks(self, params : PyTreeNode, X : jnp.ndarray):
        """Calculate K with given kernel expression and X"""
        K = self._mean_kernel.kernel_sameX(params, X)
        Ks = jnp.squeeze(K)
        return Ks
    
    @partial(jit, static_argnames=['self'])
    def Calc_Ks_test(self, params : PyTreeNode, X : jnp.ndarray):
        """Calculate K with given kernel expression and X"""
        K = self._mean_kernel.kernel_sameX_test(params, X)
        Ks = jnp.squeeze(K)
        return Ks
    
    @partial(jit, static_argnames=['self'])
    def Calc_Kstars(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray):
        """Calculate K with given kernel expression and X and Xstar"""
        Kstar = self._mean_kernel.kernel_diffX(params, X, Xstar)
        Kstars = jnp.squeeze(Kstar)
        return Kstars
    
    @partial(jit, static_argnames=['self'])
    def Calc_L(self, Ks : jnp.ndarray, cov : jnp.ndarray, epsilon_M : jnp.ndarray):
        """Calculate L by cholesky decomposition"""
        return jnp.linalg.cholesky(Ks + cov + epsilon_M)
        #return jnp.linalg.cholesky(Ks + epsilon_M)
    
    @partial(jit, static_argnames=['self'])
    def Calc_alpha(self, L : jnp.ndarray, y : jnp.ndarray):
        """Calculate α by cholesky decomposition"""
        return jax.scipy.linalg.solve_triangular(L, jax.scipy.linalg.solve_triangular(L, y, lower=True), lower=True, trans=True)
    
    @partial(jit, static_argnames=['self'])
    def Calc_v(self, L : jnp.ndarray, Kstars : jnp.ndarray):
        """Calculate v"""
        return jax.scipy.linalg.solve_triangular(L, Kstars, lower=True)
    
    @partial(jit, static_argnames=['self'])
    def Calc_mean(self, Kstars : jnp.ndarray, alpha : jnp.ndarray):
        """Calculate mean"""
        return jnp.dot(Kstars.T, alpha)
    
    @partial(jit, static_argnames=['self'])
    def Calc_Sig(self, K2stars : jnp.ndarray, v : jnp.ndarray, cov_params : PyTreeNode, Xstar : jnp.ndarray):
        """Calculate variance"""
        return K2stars - jnp.dot(v.T, v) + jnp.squeeze(self._cov_kernel.kernel_sameX_test(cov_params, Xstar))
    
    @partial(jit, static_argnames=['self'])
    def Calc_stddev(self, Sig : jnp.ndarray):
        """Calculate standard deviation"""
        return jnp.sqrt(jnp.diag(Sig))
    
    @partial(jit, static_argnames=['self'])
    def Predict_Mean_Variance(self, mean_params : PyTreeNode, cov_params : PyTreeNode, cov : jnp.ndarray, epsilon : jnp.ndarray, Xstar : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray):
        """Predict mean and variance with the given X, y and Xstar
        
        Keyword arguments:
        
        :param mean_params: Params -- The hyperparameters for mean kernel
        :param cov_params: Params -- The hyperparameters for covariance kernel
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param Xstar: jnp.ndarray -- X of the prediction; shape = (p, n)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        
        Returns:
        
        :return mu_pos: -- means at Xstar; shape = (p, )
        :return s: -- standard deviations at Xstar; shape = (p, )
        :return Sig: -- covariances at Xstar; shape = (p, p)
        """
        
        order = np.zeros((1, self._n), np.int64)
        order = tuple(map(tuple, order))
        self.mean_function_expression_nD(order)
        
        Ks = self.Calc_Ks(mean_params, X)
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(cov.shape[0]), epsilon)
            
        L = self.Calc_L(Ks, cov, epsilon_M)
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        alpha = self.Calc_alpha(L, y_edited)
        
        Kstars = self.Calc_Kstars(mean_params, X, Xstar)
        v = self.Calc_v(L, Kstars)
        
        tup_Xstar = make_tuple(self._n, Xstar)
        mu_pos = self.Calc_mean(Kstars, alpha) + self._mean_function[0](*tup_Xstar).reshape(Xstar.shape[0])
        
        K2stars = self.Calc_Ks_test(mean_params, Xstar)
        Sig = self.Calc_Sig(K2stars, v, cov_params, Xstar)
        s = self.Calc_stddev(Sig)

        return mu_pos, s, Sig
    
    def Predict_Mean_Variance_input_derivative_flexible(self, mean_params : PyTreeNode, cov_params : PyTreeNode, cov : jnp.ndarray, epsilon : jnp.ndarray, Xstar : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, order_input : Tuple[Tuple[int,...], ...], order : Tuple[Tuple[int,...], ...]):
        """Predict mean and variance with the given X, y and Xstar considering the input derivative information
        
        Keyword arguments:
        
        :param mean_params: PyTreeNode -- The hyperparameters for mean kernel
        :param cov_params: PyTreeNode -- The hyperparameters for covariance kernel
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param Xstar: jnp.ndarray -- X of the prediction; shape = (p, n)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        :param order_input: Tuple[Tuple[int,...], ...] -- derivative information for input, shape = (m, n) -> Tuple[Tuple[int,...], ...] for jitting
        :param order: Tuple[Tuple[int,...], ...] -- derivative information for prediction, shape = (p, n) -> Tuple[Tuple[int,...], ...] for jitting

        Returns:
        
        :return mu_pos: -- means at Xstar; shape = (p, )
        :return s: -- standard deviations at Xstar; shape = (p, )
        :return Sig: -- covariances at Xstar; shape = (p, p)
        """
        
        def get_unique_orders_and_match_indices(
            order_input: Tuple[Tuple[int, ...], ...]
        ) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
            
            unique_orders_set = set(order_input)
            unique_orders_sorted = tuple(sorted(unique_orders_set))
            order_to_index = {order: idx for idx, order in enumerate(unique_orders_sorted)}
            match_indices = jnp.array([order_to_index[order] for order in order_input])

            return unique_orders_sorted, match_indices
        
        unique_orders_sorted, match_indices = get_unique_orders_and_match_indices(order_input)

        self.mean_function_expression_nD(unique_orders_sorted)
        
        orderm_input = np.zeros((len(order_input), len(order_input), self._n + self._n), np.int64)
    
        for i in range(len(order_input)):
            for j in range(len(order_input)):
                for k in range(self._n):
                    orderm_input[i, j, k] = order_input[i][k]
                    orderm_input[i, j, k + self._n] = order_input[j][k]
        orderm_input = tuple(map(lambda x: tuple(map(tuple, x)), orderm_input))

        
        K = self._mean_kernel.kernel_sameX_input_derivative(mean_params, X, orderm_input)
        Ks = jnp.squeeze(K)
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(cov.shape[0]), epsilon)
            
        L = self.Calc_L(Ks, cov, epsilon_M)
        tup_X = make_tuple(self._n, X)
        
        def compute_single(i, *args):
            return lax.switch(i, self._mean_function, *args)
        
        mean_values = vmap(compute_single)(match_indices, *tup_X)  # shape (N,)
        y_edited = y - mean_values
        
        alpha = self.Calc_alpha(L, y_edited)
        
        Kstar = self._mean_kernel.kernel_diffX_derivative_2(mean_params, X, Xstar, order_input, order)
        Kstars = jnp.squeeze(Kstar)
        v = self.Calc_v(L, Kstars)
        mu_pos = self.Calc_mean(Kstars, alpha)
        
        tup_Xstar = make_tuple(self._n, Xstar)
        
        unique_orders_sorted_star, match_indices_star = get_unique_orders_and_match_indices(order)
        self.mean_function_expression_nD(unique_orders_sorted_star)
        
        mean_values_star = vmap(compute_single)(match_indices_star, *tup_Xstar)
        
        mu_pos += mean_values_star

        orderm = np.zeros((len(order), len(order), self._n + self._n), np.int64)
        for i in range(len(order)):
            for j in range(len(order)):
                for k in range(self._n):
                    orderm[i, j, k] = order[i][k]
                    orderm[i, j, k + self._n] = order[j][k]
        orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))
        
        K2star = self._mean_kernel.kernel_sameX_derivative(mean_params, Xstar, orderm)
        K2stars = jnp.squeeze(K2star)
        Sig = K2stars - jnp.dot(v.T, v) + jnp.squeeze(self._cov_kernel.kernel_sameX_derivative(cov_params, Xstar, orderm))
        s = self.Calc_stddev(Sig)

        return mu_pos, s, Sig
    
    def Predict_Derivative_Mean_Variance_nD(self, mean_params : PyTreeNode, cov_params : PyTreeNode, cov : jnp.ndarray, epsilon : jnp.ndarray, Xstar : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, order : Tuple[Tuple[int,...], ...]):
        """Predict mean and variance of the derivatives with the given X, y and Xstar in nD case
        
        Keyword arguments:
        
        :param mean_params: PyTreeNode -- The hyperparameters for mean kernel
        :param cov_params: PyTreeNode -- The hyperparameters for covariance kernel
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param Xstar: jnp.ndarray -- X of the prediction; shape = (p, n)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        :param order: Tuple[Tuple[int,...], ...] -- derivative information for prediction, shape = (number_of_derivatives, n) -> Tuple[Tuple[int,...], ...] for jitting
        
        Returns:
        
        :return mu_pos: -- means at Xstar; shape = (p, number_of_derivatives)
        :return s: -- standard deviations at Xstar; shape = (p, number_of_derivatives)
        :return Sig: -- covariances at Xstar; shape = (p * number_of_derivatives, p * number_of_derivatives)
        """
        
        self.mean_function_expression_nD(order)
        
        Ks = self.Calc_Ks(mean_params, X)
        
        epsilon_arr = np.asanyarray(epsilon)
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(X.shape[0]), epsilon)
            
        L = self.Calc_L(Ks, cov, epsilon_M)
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        alpha = self.Calc_alpha(L, y_edited)

        Kstar = self._mean_kernel.kernel_diffX_derivative_2(mean_params, X, Xstar, order)
        Kstars = jnp.squeeze(Kstar)
        v = self.Calc_v(L, Kstars)
        mu_pos = self.Calc_mean(Kstars, alpha)
        
        tup_Xstar = make_tuple(self._n, Xstar)
        
        preds = [self._mean_function[i](*tup_Xstar).reshape(-1) for i in range(len(order))]
        add = jnp.concatenate(preds, axis=0)

        mu_pos += add
        
        orderm = np.zeros((len(order), len(order), self._n + self._n), np.int64)
        for i in range(len(order)):
            for j in range(len(order)):
                for k in range(self._n):
                    orderm[i, j, k] = order[i][k]
                    orderm[i, j, k + self._n] = order[j][k]
        orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))
        
        K2star = self._mean_kernel.kernel_sameX_derivative(mean_params, Xstar, orderm)
        K2stars = jnp.squeeze(K2star)
        Sig = K2stars - jnp.dot(v.T, v) + jnp.squeeze(self._cov_kernel.kernel_sameX_derivative(cov_params, Xstar, orderm))
        s = self.Calc_stddev(Sig)

        return jnp.reshape(mu_pos, (Xstar.shape[0], len(order)), order='F'), jnp.reshape(s, (Xstar.shape[0], len(order)), order='F'), Sig
    
    def Predict_Derivative_Mean_Variance_nD_input_derivative_flexible(self, mean_params : PyTreeNode, cov_params : PyTreeNode, cov : jnp.ndarray, epsilon : jnp.ndarray, Xstar : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, order_input : Tuple[Tuple[int,...], ...], order : Tuple[Tuple[int,...], ...]):
        """Predict mean and variance of the derivatives with the given X, y and Xstar considering the input derivative information in nD case 
        
        Keyword arguments:
        
        :param mean_params: PyTreeNode -- The hyperparameters for mean kernel
        :param cov_params: PyTreeNode -- The hyperparameters for covariance kernel
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param Xstar: jnp.ndarray -- X of the prediction; shape = (p, n)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset with derivative information; shape = (m, )
        :param order_input: Tuple[Tuple[int,...], ...] -- derivative information for input, shape = (m, n) -> Tuple[Tuple[int,...], ...] for jitting
        :param order: Tuple[Tuple[int,...], ...] -- derivative information for prediction, shape = (p, n) -> Tuple[Tuple[int,...], ...] for jitting
        
        Returns:
        
        :return mu_pos: -- means at Xstar; shape = (p, )
        :return s: -- standard deviations at Xstar; shape = (p, )
        :return Sig: -- covariances at Xstar; shape = (p, p)
        """
            
        def get_unique_orders_and_match_indices(
            order_input: Tuple[Tuple[int, ...], ...]
        ) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
            
            unique_orders_set = set(order_input)
            unique_orders_sorted = tuple(sorted(unique_orders_set))
            order_to_index = {order: idx for idx, order in enumerate(unique_orders_sorted)}
            match_indices = jnp.array([order_to_index[order] for order in order_input])

            return unique_orders_sorted, match_indices
        
        unique_orders_sorted, match_indices = get_unique_orders_and_match_indices(order_input)

        self.mean_function_expression_nD(unique_orders_sorted)
        
        orderm_input = np.zeros((len(order_input), len(order_input), self._n + self._n), np.int64)
    
        for i in range(len(order_input)):
            for j in range(len(order_input)):
                for k in range(self._n):
                    orderm_input[i, j, k] = order_input[i][k]
                    orderm_input[i, j, k + self._n] = order_input[j][k]
        orderm_input = tuple(map(lambda x: tuple(map(tuple, x)), orderm_input))

        
        K = self._mean_kernel.kernel_sameX_input_derivative(mean_params, X, orderm_input)
        Ks = jnp.squeeze(K)
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(cov.shape[0]), epsilon)
        
        L = self.Calc_L(Ks, cov, epsilon_M)
        tup_X = make_tuple(self._n, X)
        
        def compute_single(i, *args):
            return lax.switch(i, self._mean_function, *args)
        
        mean_values = vmap(compute_single)(match_indices, *tup_X)  # shape (N,)
        y_edited = y - mean_values
        
        alpha = self.Calc_alpha(L, y_edited)
        
        Kstar = self._mean_kernel.kernel_diffX_derivative_2(mean_params, X, Xstar, order_input, order)
        Kstars = jnp.squeeze(Kstar)
        v = self.Calc_v(L, Kstars)
        mu_pos = self.Calc_mean(Kstars, alpha)
        
        tup_Xstar = make_tuple(self._n, Xstar)
        
        unique_orders_sorted_star, match_indices_star = get_unique_orders_and_match_indices(order)
        self.mean_function_expression_nD(unique_orders_sorted_star)
        
        mean_values_star = vmap(compute_single)(match_indices_star, *tup_Xstar)
        
        mu_pos += mean_values_star

        orderm = np.zeros((len(order), len(order), self._n + self._n), np.int64)
        for i in range(len(order)):
            for j in range(len(order)):
                for k in range(self._n):
                    orderm[i, j, k] = order[i][k]
                    orderm[i, j, k + self._n] = order[j][k]
        orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))
        
        K2star = self._mean_kernel.kernel_sameX_derivative(mean_params, Xstar, orderm)
        K2stars = jnp.squeeze(K2star)
        Sig = K2stars - jnp.dot(v.T, v) + jnp.squeeze(self._cov_kernel.kernel_sameX_derivative(cov_params, Xstar, orderm))
        s = self.Calc_stddev(Sig)

        return mu_pos, s, Sig
        #return jnp.reshape(mu_pos, (Xstar.shape[0], len(order)), order='F'), jnp.reshape(s, (Xstar.shape[0], len(order)), order='F'), Sig
    
    def Print_Mean_Function(self, Xstar : jnp.ndarray, order : Tuple[Tuple[int,...], ...]):
        """Print Mean_Function
        
        Keyword arguments:
        
        :param Xstar: jnp.ndarray -- X of the prediction; shape = (p, n)
        :param order: Tuple[Tuple[int,...], ...] -- derivative information, shape = (number_of_derivatives, n))
        
        Returns:
        
        :return mu_pos: -- means at Xstar; shape = (p, number_of_derivatives)
        """
        
        self.mean_function_expression_nD(order)
        
        tup_Xstar = make_tuple(self._n, Xstar)
        
        preds = [self._mean_function[i](*tup_Xstar).reshape(-1) for i in range(len(order))]
        add = jnp.concatenate(preds, axis=0)

        mu_pos = add

        return jnp.reshape(mu_pos, (Xstar.shape[0], len(order)), order='F')
    
    @partial(jit, static_argnames=['self'])
    def minuslogLH(self, params : PyTreeNode, cov : jnp.ndarray, epsilon_M : jnp.ndarray, X : jnp.ndarray, y_edited : jnp.ndarray) -> jnp.ndarray:
        """Calculate minus of the log likelihood of the GP model with given parameters.
        
        Keyword arguments:
        
        :param params: PyTreeNode -- The hyperparameters for mean kernel
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon_M: jnp.ndarray -- The 2D white noise matrix; shape = (m, m)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y_edited: jnp.ndarray -- y_edited of the dataset; shape = (m, )
        
        Returns:
        
        :return: jnp.ndarray -- The value of the log likelihood at the current step
        """
        
        Ks = self.Calc_Ks(params, X)
        L = self.Calc_L(Ks, cov, epsilon_M)
        
        alpha = self.Calc_alpha(L, y_edited)

        return 0.5 * jnp.dot(y_edited.T, alpha) + jnp.sum(jnp.log(jnp.diag(L))) + 0.5 * X.shape[0] * jnp.log(2.0 * jnp.pi)
    
    @partial(jit, static_argnames=['self', 'orderm_input'])
    def minuslogLH_input_derivative(self, params : PyTreeNode, cov : jnp.ndarray, epsilon_M : jnp.ndarray, X : jnp.ndarray, y_edited : jnp.ndarray, orderm_input : Tuple[Tuple[Tuple[int, ...], ...], ...]) -> jnp.ndarray:
        """Calculate minus of the log likelihood of the GP model with given parameters considering the input derivative information.
        
        Keyword arguments:
        
        :param params: PyTreeNode -- The hyperparameters for mean kernel
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon_M: jnp.ndarray -- The 2D white noise matrix
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y_edited: jnp.ndarray -- y_edited of the dataset with derivative information; shape = (m, )
        :param orderm_input: Tuple[Tuple[Tuple[int, ...], ...], ...] -- The derivative information for input; shape = (m, m, 2n) -> Tuple[Tuple[Tuple[int, ...], ...], ...] for jitting
        
        Returns:
        
        :return: jnp.ndarray -- The value of the log likelihood at the current step
        """
                    
        K = self._mean_kernel.kernel_sameX_input_derivative(params, X, orderm_input)        
        Ks = jnp.squeeze(K)
        #print(Ks)
        
        L = self.Calc_L(Ks, cov, epsilon_M)
        
        alpha = self.Calc_alpha(L, y_edited)
        
        #Kstar = self._kernel.kernel_sameX(X, orderm_input)
        #Kstars = jnp.squeeze(Kstar)
        #v = self.Calc_v(L, Kstars)

        #Sig = self.Calc_Sig(Kstars, v)
        #s = self.Calc_stddev(Sig)

        return 0.5 * jnp.dot(y_edited.T, alpha) + jnp.sum(jnp.log(jnp.diag(L))) + 0.5 * X.shape[0] * jnp.log(2.0 * jnp.pi)
    
    @partial(jit, static_argnames=['self'])
    def minuslogPS(self, params : PyTreeNode, cov : jnp.ndarray, epsilon_M : jnp.ndarray, X : jnp.ndarray, y_edited : jnp.ndarray, prior_coeff = 1.0) -> jnp.ndarray:
        """Calculate minus of the log posterior of the GP model with given parameters.
        
        Keyword arguments:
        
        :param params: PyTreeNode -- The hyperparameters for mean kernel
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon_M: jnp.ndarray -- The 2D white noise matrix; shape = (m, m)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y_edited: jnp.ndarray -- y_edited of the dataset; shape = (m, )
        :param prior_coeff: float -- The coefficient for the log prior term in the posterior (default: 1.0)
        
        Returns:
        
        :return: jnp.ndarray -- The value of the log posterior at the current step
        """
        
        log_prior_val = self._mean_kernel.log_prior(params)

        return self.minuslogLH(params, cov, epsilon_M, X, y_edited) - prior_coeff * log_prior_val
    
    @partial(jit, static_argnames=['self', 'orderm_input'])
    def minuslogPS_input_derivative(self, params : PyTreeNode, cov : jnp.ndarray, epsilon_M : jnp.ndarray, X : jnp.ndarray, y_edited : jnp.ndarray, orderm_input : Tuple[Tuple[Tuple[int, ...], ...], ...], prior_coeff = 1.0) -> jnp.ndarray:
        """Calculate minus of the log posterior of the GP model with given parameters considering the input derivative information.
        
        Keyword arguments:
        
        :param params: PyTreeNode -- The hyperparameters for mean kernel
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon_M: jnp.ndarray -- The 2D white noise matrix; shape = (m, m)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y_edited: jnp.ndarray -- y_edited of the dataset with derivative information; shape = (m, )
        :param orderm_input: Tuple[Tuple[Tuple[int, ...], ...], ...] -- The derivative information for input; shape = (m, m, 2n) -> Tuple[Tuple[Tuple[int, ...], ...], ...] for jitting
        :param prior_coeff: float -- The coefficient for the log prior term in the posterior (default: 1.0)

        Returns:
        
        :return: jnp.ndarray -- The value of the log posterior at the current step
        """
        
        log_prior_val = self._mean_kernel.log_prior(params)

        return self.minuslogLH_input_derivative(params, cov, epsilon_M, X, y_edited, orderm_input) - prior_coeff * log_prior_val
    
    def get_step_LH(self, step, opt_state, cov : jnp.ndarray, epsilon_M : jnp.ndarray, X: jnp.ndarray, y_edited : jnp.ndarray):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogLH)
        
        Keyword arguments:
        
        :param step: jnp.int64 -- The current step of the optimization process
        :param opt_state: The current state of the optimizer
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon_M: jnp.ndarray -- The 2D white noise matrix; shape = (m, m)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y_edited: jnp.ndarray -- y_edited of the dataset; shape = (m, )
        
        Returns:
        
        :return loss: jnp.ndarray -- The value of the loss function (minus log likelihood) at the current step
        :return opt_state: opt_state -- The updated state of the optimizer after performing the optimization step
        :return grads: jnp.ndarray -- The gradients of the loss function with respect to the parameters at the current step
        """
        #loss, grads = value_and_grad(minuslogLH)(params, y, alpha, L, n)
        params = self.get_params(opt_state)
        
        #loss, grads = jit(value_and_grad(self.minuslogLH, 0))(params, SM, epsilon_M, X, y_edited)
        loss, grads = self._jit_vgLH(params, cov, epsilon_M, X, y_edited)

        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads

    def get_step_LH_input_derivative(self, step, opt_state, cov : jnp.ndarray, epsilon_M : jnp.ndarray, X: jnp.ndarray, y_edited : jnp.ndarray, orderm_input : Tuple[Tuple[Tuple[int, ...], ...], ...]):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogLH_input_derivative)

        Keyword arguments:
        
        :param step: jnp.int64 -- The current step of the optimization process
        :param opt_state: The current state of the optimizer
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon_M: jnp.ndarray -- The 2D white noise matrix; shape = (m, m)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y_edited: jnp.ndarray -- y_edited of the dataset with derivative information; shape = (m, )
        :param orderm_input: Tuple[Tuple[Tuple[int, ...], ...], ...] -- The derivative information for input; shape = (m, m, 2n) -> Tuple[Tuple[Tuple[int, ...], ...], ...] for jitting
        
        Returns:
        
        :return loss: jnp.ndarray -- The value of the loss function (minus log likelihood) at the current step
        :return opt_state: opt_state -- The updated state of the optimizer after performing the optimization step
        :return grads: jnp.ndarray -- The gradients of the loss function with respect to the parameters at the current step
        """
        #loss, grads = value_and_grad(minuslogLH)(params, y, alpha, L, n)   
        params = self.get_params(opt_state)
        
        #loss, grads = value_and_grad(self.minuslogLH_input_derivative, 0)(params, cov, epsilon_M, X, y_edited, orderm_input)
        loss, grads = self._jit_vgLH_ID(params, cov, epsilon_M, X, y_edited, orderm_input)
        
        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads
    
    def get_step_PS(self, step, opt_state, cov : jnp.ndarray, epsilon_M : jnp.ndarray, X: jnp.ndarray, y_edited : jnp.ndarray, prior_coeff = 1.0):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogPS)
                
        Keyword arguments:
        
        :param step: jnp.int64 -- The current step of the optimization process
        :param opt_state: The current state of the optimizer
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon_M: jnp.ndarray -- The 2D white noise matrix; shape = (m, m)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y_edited: jnp.ndarray -- y_edited of the dataset; shape = (m, )
        :param prior_coeff: float -- The coefficient for the log prior term in the posterior (default: 1.0)

        Returns:
        
        :return loss: jnp.ndarray -- The value of the loss function (minus log posterior) at the current step
        :return opt_state: opt_state -- The updated state of the optimizer after performing the optimization step
        :return grads: jnp.ndarray -- The gradients of the loss function with respect to the parameters at the current step
        """
        #loss, grads = value_and_grad(minuslogLH)(params, y, alpha, L, n)
        params = self.get_params(opt_state)
        
        #loss, grads = jit(value_and_grad(self.minuslogPS, 0))(params, SM, epsilon_M, X, y_edited, prior_coeff)
        loss, grads = self._jit_vgPS(params, cov, epsilon_M, X, y_edited, prior_coeff)

        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads
    
    def get_step_PS_input_derivative(self, step, opt_state, cov : jnp.ndarray, epsilon_M : jnp.ndarray, X: jnp.ndarray, y_edited : jnp.ndarray, orderm_input : Tuple[Tuple[Tuple[int, ...], ...], ...], prior_coeff = 1.0):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogPS_input_derivative)
        
        Keyword arguments:
        
        :param step: jnp.int64 -- The current step of the optimization process
        :param opt_state: The current state of the optimizer
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon_M: jnp.ndarray -- The 2D white noise matrix; shape = (m, m)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y_edited: jnp.ndarray -- y_edited of the dataset with derivative information; shape = (m, )
        :param orderm_input: Tuple[Tuple[Tuple[int, ...], ...], ...] -- The derivative information for input; shape = (m, m, 2n) -> Tuple[Tuple[Tuple[int, ...], ...], ...] for jitting
        :param prior_coeff: float -- The coefficient for the log prior term in the posterior (default: 1.0)

        Returns:
        
        :return loss: jnp.ndarray -- The value of the loss function (minus log posterior) at the current step
        :return opt_state: opt_state -- The updated state of the optimizer after performing the optimization step
        :return grads: jnp.ndarray -- The gradients of the loss function with respect to the parameters at the current step
        """
        #loss, grads = value_and_grad(minuslogLH)(params, y, alpha, L, n)   
        params = self.get_params(opt_state)
        
        #loss, grads = value_and_grad(self.minuslogLH_input_derivative, 0)(params, cov, epsilon_M, X, y_edited, orderm_input)
        loss, grads = self._jit_vgPS_ID(params, cov, epsilon_M, X, y_edited, orderm_input, prior_coeff)
        
        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads
    
    def get_train_LH(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, cov : jnp.ndarray, epsilon : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, print_grad = False):
        """Train the GP model with the Maximum Likelihood Estimation(MLE). (minuslogLH)
        
        Keyword arguments:
        
        :param opt_init: -- The function from optimizers
        :param opt_update: -- The function from optimizers
        :param get_params: -- The function from optimizers
        :param init_params: PyTreeNode -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the stat
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        :param print_grad: bool -- The flag for the printing gradient in training process (default: False)
        
        Returns:
        
        :return loss array: jnp.ndarray -- sign-fliped likelihood for the steps.
        :return processed_unit: jnp.ndarray -- The final state of params, which would be lambda and sigma for RBF.
        :return opt_state: opt_state -- The final state of optimizer.
        """
        
        self.opt_init = opt_init
        self.opt_update = jit(opt_update)
        self.get_params = jit(get_params)
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)
        
        order = np.zeros((1, self._n), np.int64)
        order = tuple(map(tuple, order))
        
        self.mean_function_expression_nD(order)
        
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(X.shape[0]), epsilon)
        
        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_LH(i, opt_state, cov, epsilon_M, X, y_edited)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        value = self.minuslogLH(params, cov, epsilon_M, X, y_edited)
        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, opt_state
    
    def get_train_LH_input_derivative_flexible(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, cov : jnp.ndarray, epsilon : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, order_input : Tuple[Tuple[int,...], ...], print_grad = False):
        """Train the GP model with the Maximum Likelihood Estimation(MLE). (minuslogLH_input_derivative)
        
        Keyword arguments:
        
        :param opt_init: -- The function from optimizers
        :param opt_update: -- The function from optimizers
        :param get_params: -- The function from optimizers
        :param init_params: PyTreeNode -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the state
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        :param order_input: Tuple[Tuple[int,...], ...] -- derivative information for input, shape = (m, n)) -> Tuple[Tuple[int,...], ...] for jitting
        :param print_grad: bool -- The flag for the printing gradient in training process (default: False)
        
        Returns:
        
        :return loss array: jnp.ndarray -- sign-fliped likelihood for the steps.
        :return processed_unit: jnp.ndarray -- The final state of params, which would be lambda and sigma for RBF.
        :return opt_state: opt_state -- The final state of optimizer.
        """
        
        self.opt_init = opt_init
        self.opt_update = jit(opt_update)
        self.get_params = jit(get_params)
        
        def get_unique_orders_and_match_indices(
        order_input: Tuple[Tuple[int, ...], ...]
        ) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
            
            unique_orders_set = set(order_input)
            unique_orders_sorted = tuple(sorted(unique_orders_set))
            order_to_index = {order: idx for idx, order in enumerate(unique_orders_sorted)}
            match_indices = jnp.array([order_to_index[order] for order in order_input])

            return unique_orders_sorted, match_indices
        
        unique_orders_sorted, match_indices = get_unique_orders_and_match_indices(order_input)

        self.mean_function_expression_nD(unique_orders_sorted)
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)
                    
        tup_X = make_tuple(self._n, X)
        
        def compute_single(i, *args):
            return lax.switch(i, self._mean_function, *args)
        
        mean_values = vmap(compute_single)(match_indices, *tup_X)  # shape (N,)
        y_edited = y - mean_values
        
        orderm_input = np.zeros((len(order_input), len(order_input), self._n + self._n), np.int64)
    
        for i in range(len(order_input)):
            for j in range(len(order_input)):
                for k in range(self._n):
                    orderm_input[i, j, k] = order_input[i][k]
                    orderm_input[i, j, k + self._n] = order_input[j][k]
        orderm_input = tuple(map(lambda x: tuple(map(tuple, x)), orderm_input))
        
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(cov.shape[0]), epsilon)
        
        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_LH_input_derivative(i, opt_state, cov, epsilon_M, X, y_edited, orderm_input)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        value = self.minuslogLH_input_derivative(params, cov, epsilon_M, X, y_edited, orderm_input)
        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, opt_state
    
    def get_train_PS(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, cov : jnp.ndarray, epsilon : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, prior_coeff = 1.0, print_grad = False):
        """Train the GP model with the Maximum A Posterior(MAP). (minuslogPS)
        
        Keyword arguments:
        
        :param opt_init: -- The function from optimizers
        :param opt_update: -- The function from optimizers
        :param get_params: -- The function from optimizers
        :param init_params: PyTreeNode -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the state
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        :param prior_coeff: float -- The coefficient for the log prior term in the posterior (default: 1.0)
        :param print_grad: bool -- The flag for the printing gradient in training process (default: False)
        
        Returns:
        
        :return loss array: jnp.ndarray -- sign-fliped likelihood for the steps.
        :return processed_unit: jnp.ndarray -- The final state of params, which would be lambda and sigma for RBF.
        :return opt_state: opt_state -- The final state of optimizer.
        """
                
        self.opt_init = opt_init
        self.opt_update = jit(opt_update)
        self.get_params = jit(get_params)
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)
        
        order = np.zeros((1, self._n), np.int64)
        order = tuple(map(tuple, order))
        
        self.mean_function_expression_nD(order)
        
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(X.shape[0]), epsilon)
        
        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_PS(i, opt_state, cov, epsilon_M, X, y_edited, prior_coeff)
            loss_array[i] = value
            if i % num_steps_confirm == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        value = self.minuslogPS(params, cov, epsilon_M, X, y_edited, prior_coeff)
        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, opt_state
    
    def get_train_PS_input_derivative_flexible(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, cov : jnp.ndarray, epsilon : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, order_input : Tuple[Tuple[int,...], ...], prior_coeff = 1.0, print_grad = False):
        """Train the GP model with the Maximum Likelihood Estimation(MLE). (minuslogPS_input_derivative)
        
        Keyword arguments:
        
        :param opt_init: -- The function from optimizers
        :param opt_update: -- The function from optimizers
        :param get_params: -- The function from optimizers
        :param init_params: PyTreeNode -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the state
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        :param order_input: Tuple[Tuple[int,...], ...] -- derivative information for input, shape = (m, n)) -> Tuple[Tuple[int,...], ...] for jitting
        :param prior_coeff: float -- The coefficient for the log prior term in the posterior (default: 1.0)
        :param print_grad: bool -- The flag for the printing gradient in training process (default: False)
        
        Returns:
        
        :return loss array: jnp.ndarray -- sign-fliped likelihood for the steps.
        :return processed_unit: jnp.ndarray -- The final state of params, which would be lambda and sigma for RBF.
        :return opt_state: opt_state -- The final state of optimizer.
        """
        
        self.opt_init = opt_init
        self.opt_update = jit(opt_update)
        self.get_params = jit(get_params)
        
        def get_unique_orders_and_match_indices(
        order_input: Tuple[Tuple[int, ...], ...]
        ) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
            
            unique_orders_set = set(order_input)
            unique_orders_sorted = tuple(sorted(unique_orders_set))
            order_to_index = {order: idx for idx, order in enumerate(unique_orders_sorted)}
            match_indices = jnp.array([order_to_index[order] for order in order_input])

            return unique_orders_sorted, match_indices
        
        unique_orders_sorted, match_indices = get_unique_orders_and_match_indices(order_input)

        self.mean_function_expression_nD(unique_orders_sorted)
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)
                    
        tup_X = make_tuple(self._n, X)
        
        def compute_single(i, *args):
            return lax.switch(i, self._mean_function, *args)
        
        mean_values = vmap(compute_single)(match_indices, *tup_X)  # shape (N,)
        y_edited = y - mean_values
        
        orderm_input = np.zeros((len(order_input), len(order_input), self._n + self._n), np.int64)
    
        for i in range(len(order_input)):
            for j in range(len(order_input)):
                for k in range(self._n):
                    orderm_input[i, j, k] = order_input[i][k]
                    orderm_input[i, j, k + self._n] = order_input[j][k]
        orderm_input = tuple(map(lambda x: tuple(map(tuple, x)), orderm_input))
        
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(cov.shape[0]), epsilon)
        
        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_PS_input_derivative(i, opt_state, cov, epsilon_M, X, y_edited, orderm_input, prior_coeff)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        value = self.minuslogPS_input_derivative(params, cov, epsilon_M, X, y_edited, orderm_input, prior_coeff)
        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, opt_state

    def get_step_LH_optax(self, params: PyTreeNode, opt_state, cov : jnp.ndarray, epsilon_M : jnp.ndarray, X: jnp.ndarray, y_edited : jnp.ndarray):
        """Update the parameter with the optaxoptimizer by automatic differentiation feature. (minuslogLH)
        
        Keyword arguments:
        
        :param params: PyTreeNode -- The current parameters of the model
        :param opt_state: opt_state -- The current state of the optimizer
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon_M: jnp.ndarray -- The 2D white noise matrix; shape = (m, m)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y_edited: jnp.ndarray -- y_edited of the dataset; shape = (m, )
        
        Returns:
        
        :return loss: jnp.ndarray -- The value of the loss function (minus log likelihood) at the current step
        :return params: PyTreeNode -- The updated parameters of the model after performing the optimization step
        :return opt_state: opt_state -- The updated state of the optimizer after performing the optimization step
        :return grads: jnp.ndarray -- The gradients of the loss function with respect to the parameters at the current step
        """
                
        loss, grads = self._jit_vgLH(params, cov, epsilon_M, X, y_edited)

        params, opt_state = self.jitted_update(params, opt_state, grads)
        
        return loss, params, opt_state, grads

    def get_step_LH_input_derivative_optax(self, params: PyTreeNode, opt_state, cov : jnp.ndarray, epsilon_M : jnp.ndarray, X: jnp.ndarray, y_edited : jnp.ndarray, orderm_input : Tuple[Tuple[Tuple[int, ...], ...], ...]):
        """Update the parameter with the optax optimizer. (minuslogLH_input_derivative)
                
        Keyword arguments:
        
        :param params: PyTreeNode -- The current parameters of the model
        :param opt_state: opt_state -- The current state of the optimizer
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon_M: jnp.ndarray -- The 2D white noise matrix; shape = (m, m)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y_edited: jnp.ndarray -- y_edited of the dataset; shape = (m, )
        :param orderm_input: Tuple[Tuple[Tuple[int, ...], ...], ...] -- The derivative information for input; shape = (m, m, 2n) -> Tuple[Tuple[Tuple[int, ...], ...], ...] for jitting
        
        Returns:
        
        :return loss: jnp.ndarray -- The value of the loss function (minus log likelihood) at the current step
        :return params: PyTreeNode -- The updated parameters of the model after performing the optimization step
        :return opt_state: opt_state -- The updated state of the optimizer after performing the optimization step
        :return grads: jnp.ndarray -- The gradients of the loss function with respect to the parameters at the current step
        """

        loss, grads = self._jit_vgLH_ID(params, cov, epsilon_M, X, y_edited, orderm_input)
        
        params, opt_state = self.jitted_update(params, opt_state, grads)
        
        return loss, params, opt_state, grads
    
    def get_step_PS_optax(self, params: PyTreeNode, opt_state, cov : jnp.ndarray, epsilon_M : jnp.ndarray, X: jnp.ndarray, y_edited : jnp.ndarray, prior_coeff = 1.0):
        """Update the parameter with the optax optimizer. (minuslogPS)
              
        Keyword arguments:
        
        :param params: PyTreeNode -- The current parameters of the model
        :param opt_state: opt_state -- The current state of the optimizer
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon_M: jnp.ndarray -- The 2D white noise matrix; shape = (m, m)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y_edited: jnp.ndarray -- y_edited of the dataset; shape = (m, )
        :param prior_coeff: float -- The coefficient for the log prior term in the posterior (default: 1.0)
        
        Returns:
        
        :return loss: jnp.ndarray -- The value of the loss function (minus log posterior) at the current step
        :return params: PyTreeNode -- The updated parameters of the model after performing the optimization step
        :return opt_state: opt_state -- The updated state of the optimizer after performing the optimization step
        :return grads: jnp.ndarray -- The gradients of the loss function with respect to the parameters at the current step
        """

        loss, grads = self._jit_vgPS(params, cov, epsilon_M, X, y_edited, prior_coeff)

        params, opt_state = self.jitted_update(params, opt_state, grads)
        
        return loss, params, opt_state, grads
    
    def get_step_PS_input_derivative_optax(self, params: PyTreeNode, opt_state, cov : jnp.ndarray, epsilon_M : jnp.ndarray, X: jnp.ndarray, y_edited : jnp.ndarray, orderm_input : Tuple[Tuple[Tuple[int, ...], ...], ...], prior_coeff = 1.0):
        """Update the parameter with the optax optimizer. (minuslogPS_input_derivative)
        
        Keyword arguments:
        
        :param params: PyTreeNode -- The current parameters of the model
        :param opt_state: opt_state -- The current state of the optimizer
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon_M: jnp.ndarray -- The 2D white noise matrix; shape = (m, m)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y_edited: jnp.ndarray -- y_edited of the dataset; shape = (m, )
        :param orderm_input: Tuple[Tuple[Tuple[int, ...], ...], ...] -- The derivative information for input; shape = (m, m, 2n) -> Tuple[Tuple[Tuple[int, ...], ...], ...] for jitting
        :param prior_coeff: float -- The coefficient for the log prior term in the posterior (default: 1.0)
        
        Returns:
        
        :return loss: jnp.ndarray -- The value of the loss function (minus log posterior) at the current step
        :return params: PyTreeNode -- The updated parameters of the model after performing the optimization step
        :return opt_state: opt_state -- The updated state of the optimizer after performing the optimization step
        :return grads: jnp.ndarray -- The gradients of the loss function with respect to the parameters at the current step
        """

        loss, grads = self._jit_vgPS_ID(params, cov, epsilon_M, X, y_edited, orderm_input, prior_coeff)
        
        params, opt_state = self.jitted_update(params, opt_state, grads)
        
        return loss, params, opt_state, grads
    
    def get_train_LH_optax(self, optimizer, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, cov : jnp.ndarray, epsilon : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, print_grad = False):
        """Train the GP model with the optax optimizer with the Maximum Likelihood Estimation(MLE). (minuslogLH)
        
        Keyword arguments:

        :param optimizer: -- The optax optimizer object (e.g., optax.adam(learning_rate))
        :param init_params: PyTreeNode -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the state
        :param cov: jnp.ndarray -- The covariance matrix; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        :param print_grad: bool -- The flag for the printing gradient in training process
        
        Returns:

        :return loss_array: jnp.ndarray -- The array of the sign-fliped likelihood for the steps.
        :return processed_unit: jnp.ndarray -- The final state of params, which would be lambda and sigma for RBF.
        :return params: PyTreeNode -- The final state of parameters.
        :return opt_state: opt_state -- The final state of optimizer.
        """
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
        
        order = np.zeros((1, self._n), np.int64)
        order = tuple(map(tuple, order))
        
        self.mean_function_expression_nD(order)
        
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(X.shape[0]), epsilon)
        
        for i in range(num_steps + 1):
            value, params, opt_state, grads = self.get_step_LH_optax(params, opt_state, cov, epsilon_M, X, y_edited)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        value = self.minuslogLH(params, cov, epsilon_M, X, y_edited)
        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, params, opt_state
    
    def get_train_LH_input_derivative_flexible_optax(self, optimizer, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, cov : jnp.ndarray, epsilon : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, order_input : Tuple[Tuple[int,...], ...], print_grad = False):
        """Train the GP model with the Maximum Likelihood Estimation(MLE). (minuslogLH_input_derivative)
        
        Keyword arguments:

        :param optimizer: -- The optax optimizer object (e.g., optax.adam(learning_rate))
        :param init_params: PyTreeNode -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the state
        :param cov: jnp.ndarray -- The covariance matrix; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        :param order_input: Tuple[Tuple[int,...], ...] -- derivative information for input, shape = (m, n)) -> Tuple[Tuple[int,...], ...] for jitting
        :param print_grad: bool -- The flag for the printing gradient in training process
        
        Returns:

        :return loss_array: jnp.ndarray -- The array of the sign-fliped likelihood for the steps.
        :return processed_unit: jnp.ndarray -- The final state of params, which would be lambda and sigma for RBF.
        :return params: PyTreeNode -- The final state of parameters.
        :return opt_state: opt_state -- The final state of optimizer.
        """

        self.optimizer = optimizer
        
        @jit
        def jitted_update(params, opt_state, grads):
            updates, opt_state = self.optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return params, opt_state
        
        self.jitted_update = jitted_update
        
        def get_unique_orders_and_match_indices(
        order_input: Tuple[Tuple[int, ...], ...]
        ) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
            
            unique_orders_set = set(order_input)
            unique_orders_sorted = tuple(sorted(unique_orders_set))
            order_to_index = {order: idx for idx, order in enumerate(unique_orders_sorted)}
            match_indices = jnp.array([order_to_index[order] for order in order_input])

            return unique_orders_sorted, match_indices
        
        unique_orders_sorted, match_indices = get_unique_orders_and_match_indices(order_input)
        self.mean_function_expression_nD(unique_orders_sorted)
        
        loss_array = np.zeros(num_steps+1, np.float64)
        
        opt_state = self.optimizer.init(init_params)
        params = init_params
                    
        tup_X = make_tuple(self._n, X)
        
        def compute_single(i, *args):
            return lax.switch(i, self._mean_function, *args)
        
        mean_values = vmap(compute_single)(match_indices, *tup_X)  # shape (N,)
        y_edited = y - mean_values
        
        orderm_input = np.zeros((len(order_input), len(order_input), self._n + self._n), np.int64)
    
        for i in range(len(order_input)):
            for j in range(len(order_input)):
                for k in range(self._n):
                    orderm_input[i, j, k] = order_input[i][k]
                    orderm_input[i, j, k + self._n] = order_input[j][k]
        orderm_input = tuple(map(lambda x: tuple(map(tuple, x)), orderm_input))
        
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(cov.shape[0]), epsilon)
        
        for i in range(num_steps + 1):
            value, params, opt_state, grads = self.get_step_LH_input_derivative_optax(params, opt_state, cov, epsilon_M, X, y_edited, orderm_input)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        value = self.minuslogLH_input_derivative(params, cov, epsilon_M, X, y_edited, orderm_input)
        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, params, opt_state
    
    def get_train_PS_optax(self, optimizer, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, cov : jnp.ndarray, epsilon : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, prior_coeff = 1.0, print_grad = False):
        """Train the GP model with the Maximum A Posterior(MAP). (minuslogPS)
                
        Keyword arguments:

        :param optimizer: -- The optax optimizer object (e.g., optax.adam(learning_rate))
        :param init_params: PyTreeNode -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the state
        :param cov: jnp.ndarray -- The covariance matrix; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        :param prior_coeff: float -- The coefficient for the log prior term in the posterior (default: 1.0)
        :param print_grad: bool -- The flag for the printing gradient in training process
        
        Returns:

        :return loss_array: jnp.ndarray -- The array of the sign-fliped posterior for the steps.
        :return processed_unit: jnp.ndarray -- The final state of params, which would be lambda and sigma for RBF.
        :return params: PyTreeNode -- The final state of parameters.
        :return opt_state: opt_state -- The final state of optimizer.
        """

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
        
        order = np.zeros((1, self._n), np.int64)
        order = tuple(map(tuple, order))
        
        self.mean_function_expression_nD(order)
        
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(X.shape[0]), epsilon)
        
        for i in range(num_steps + 1):
            value, params, opt_state, grads = self.get_step_PS_optax(params, opt_state, cov, epsilon_M, X, y_edited, prior_coeff)
            loss_array[i] = value
            if i % num_steps_confirm == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        value = self.minuslogPS(params, cov, epsilon_M, X, y_edited, prior_coeff)
        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, params, opt_state
    
    def get_train_PS_input_derivative_flexible_optax(self, optimizer, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, cov : jnp.ndarray, epsilon : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, order_input : Tuple[Tuple[int,...], ...], prior_coeff = 1.0, print_grad = False):
        """Train the GP model with the Maximum A Posterior(MAP). (minuslogPS_input_derivative)
        
                
        Keyword arguments:

        :param optimizer: -- The optax optimizer object (e.g., optax.adam(learning_rate))
        :param init_params: PyTreeNode -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the state
        :param cov: jnp.ndarray -- The covariance matrix; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        :param order_input: Tuple[Tuple[int,...], ...] -- derivative information for input, shape = (m, n)) -> Tuple[Tuple[int,...], ...] for jitting
        :param prior_coeff: float -- The coefficient for the log prior term in the posterior (default: 1.0)
        :param print_grad: bool -- The flag for the printing gradient in training process
        
        Returns:
        
        :return loss_array: jnp.ndarray -- The array of the sign-fliped posterior for the steps.
        :return processed_unit: jnp.ndarray -- The final state of params, which would be lambda and sigma for RBF.
        :return params: PyTreeNode -- The final state of parameters.
        :return opt_state: opt_state -- The final state of optimizer.
        """

        self.optimizer = optimizer
        
        @jit
        def jitted_update(params, opt_state, grads):
            updates, opt_state = self.optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return params, opt_state
        
        self.jitted_update = jitted_update
        
        def get_unique_orders_and_match_indices(
        order_input: Tuple[Tuple[int, ...], ...]
        ) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
            
            unique_orders_set = set(order_input)
            unique_orders_sorted = tuple(sorted(unique_orders_set))
            order_to_index = {order: idx for idx, order in enumerate(unique_orders_sorted)}
            match_indices = jnp.array([order_to_index[order] for order in order_input])

            return unique_orders_sorted, match_indices
        
        unique_orders_sorted, match_indices = get_unique_orders_and_match_indices(order_input)
        self.mean_function_expression_nD(unique_orders_sorted)
        
        loss_array = np.zeros(num_steps+1, np.float64)
        
        opt_state = self.optimizer.init(init_params)
        params = init_params
                    
        tup_X = make_tuple(self._n, X)
        
        def compute_single(i, *args):
            return lax.switch(i, self._mean_function, *args)
        
        mean_values = vmap(compute_single)(match_indices, *tup_X)  # shape (N,)
        y_edited = y - mean_values
        
        orderm_input = np.zeros((len(order_input), len(order_input), self._n + self._n), np.int64)
    
        for i in range(len(order_input)):
            for j in range(len(order_input)):
                for k in range(self._n):
                    orderm_input[i, j, k] = order_input[i][k]
                    orderm_input[i, j, k + self._n] = order_input[j][k]
        orderm_input = tuple(map(lambda x: tuple(map(tuple, x)), orderm_input))
        
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(cov.shape[0]), epsilon)
        
        for i in range(num_steps + 1):
            value, params, opt_state, grads = self.get_step_PS_input_derivative_optax(params, opt_state, cov, epsilon_M, X, y_edited, orderm_input, prior_coeff)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                if (print_grad):
                    print(grads)

        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        value = self.minuslogPS_input_derivative(params, cov, epsilon_M, X, y_edited, orderm_input, prior_coeff)
        print(f"Minus log value = {value}")
        params.print_Params()
        
        return loss_array, processed_unit, params, opt_state
    
    def SampleGeneratorforDerivative_nD(self, mean_params : PyTreeNode, cov_params : PyTreeNode, cov : jnp.ndarray, epsilon : jnp.ndarray, Xstar : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, order : Tuple[Tuple[int,...], ...], rng : jnp.ndarray, num_set : jnp.int32, epsilon_Generator = 1e-6):
        """Generate samples following the GP that trained in nD case
        
        Keyword arguments:
        
        :param mean_params: PyTreeNode -- The hyperparameters for the mean kernel
        :param cov_params: PyTreeNode -- The hyperparameters for the covariance kernel
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param Xstar: jnp.ndarray -- X of the prediction; shape = (p, n)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        :param order: Tuple[Tuple[int,...], ...] -- The derivative information, shape = (number_of_derivatives, n)) -> Tuple[Tuple[int,...], ...] for jitting
        :param rng: jnp.random.PRNGKey -- PRNGkey information
        :param num_set: jnp.int32 -- The number of the samples.
        :param epsilon_Generator: jnp.ndarray -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed for sample-generating process; shape = (p * number_of_derivatives, p * number_of_derivatives), (p * number_of_derivatives) or scalar
        
        Returns:
        
        :return f_post: -- samples at Xstar; shape = (p, number_of_derivatives, num_set)
        """
        
        self.mean_function_expression_nD(order)
        
        Ks = self.Calc_Ks(mean_params, X)
        
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(X.shape[0]), epsilon)
        
        L = self.Calc_L(Ks, cov, epsilon_M)
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        alpha = self.Calc_alpha(L, y_edited)

        Kstar = self._mean_kernel.kernel_diffX_derivative_2(mean_params, X, Xstar, order)
        Kstars = jnp.squeeze(Kstar)
        v = self.Calc_v(L, Kstars)
        mu_pos = self.Calc_mean(Kstars, alpha)

        tup_Xstar = make_tuple(self._n, Xstar)
        
        preds = [self._mean_function[i](*tup_Xstar).reshape(-1) for i in range(len(order))]
        add = jnp.concatenate(preds, axis=0)
        
        mu_pos += add
        
        epsilon_Generator_processed = jnp.asarray(epsilon_Generator)

        if epsilon_Generator_processed.ndim == 0:
            epsilon_Generator_processed = epsilon_Generator_processed * jnp.eye(Xstar.shape[0] * len(order))

        elif epsilon_Generator_processed.ndim == 1:
            epsilon_Generator_processed = jnp.diag(epsilon_Generator_processed)
                
        
        if (self._sw_L_gen == False or (not jnp.array_equal(self._epsilon_Generator, epsilon_Generator_processed).item()) or self._order != order or (not jnp.array_equal(self._Xstar, Xstar).item())):
            
            orderm = np.zeros((len(order), len(order), self._n + self._n), np.int64)
            for i in range(len(order)):
                for j in range(len(order)):
                    for k in range(self._n):
                        orderm[i, j, k] = order[i][k]
                        orderm[i, j, k + self._n] = order[j][k]
            orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))

            K2star = self._mean_kernel.kernel_sameX_derivative(mean_params, Xstar, orderm)
            K2stars = jnp.squeeze(K2star)
                
            self._L_gen = jnp.linalg.cholesky(K2stars + epsilon_Generator_processed - jnp.dot(v.T, v) + jnp.squeeze(self._cov_kernel.kernel_sameX_derivative(cov_params, Xstar, orderm)))
            self._sw_L_gen = True
            self._epsilon_Generator = epsilon_Generator_processed
            self._Xstar = Xstar
            self._order = order
            
        f_post = mu_pos.reshape(-1,1) + jnp.dot(self._L_gen, random.normal(rng, shape=(Xstar.shape[0] * len(order), num_set)))

        return jnp.reshape(f_post, (Xstar.shape[0], len(order), num_set), order='F')

    def SampleGeneratorforDerivative_input_derivative_flexible_nD(self, mean_params : PyTreeNode, cov_params : PyTreeNode, cov : jnp.ndarray, epsilon : jnp.ndarray, Xstar : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, order_input : Tuple[Tuple[int,...], ...], order : Tuple[Tuple[int,...], ...], rng, num_set, epsilon_Generator = 1e-6):
        """Generate samples following the GP that trained considering the input derivative information in nD case
        
        Keyword arguments:
        
        :param mean_params: PyTreeNode -- The hyperparameters for the mean kernel
        :param cov_params: PyTreeNode -- The hyperparameters for the covariance kernel
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param Xstar: jnp.ndarray -- X of the prediction; shape = (p, n)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset with derivative information; shape = (m, )
        :param order_input: Tuple[Tuple[int,...], ...] -- derivative information for input, shape = (m, n)) -> Tuple[Tuple[int,...], ...] for jitting
        :param order: Tuple[Tuple[int,...], ...] -- derivative information for prediction, shape = (p, n)) -> Tuple[Tuple[int,...], ...] for jitting
        :param rng: jnp.random.PRNGKey -- PRNGkey information
        :param num_set: jnp.int32 -- The number of the samples.
        :param epsilon_Generator: jnp.ndarray -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed for sample-generating process; shape = (p, p), (p) or scalar
        
        Returns:
        
        :return f_post: -- samples at Xstar; shape = (p, num_set)
        """
        
        def get_unique_orders_and_match_indices(
        order_input: Tuple[Tuple[int, ...], ...]
        ) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
            
            unique_orders_set = set(order_input)
            unique_orders_sorted = tuple(sorted(unique_orders_set))
            order_to_index = {order: idx for idx, order in enumerate(unique_orders_sorted)}
            match_indices = jnp.array([order_to_index[order] for order in order_input])

            return unique_orders_sorted, match_indices
        
        unique_orders_sorted, match_indices = get_unique_orders_and_match_indices(order_input)

        self.mean_function_expression_nD(unique_orders_sorted)
        
        orderm_input = np.zeros((len(order_input), len(order_input), self._n + self._n), np.int64)
    
        for i in range(len(order_input)):
            for j in range(len(order_input)):
                for k in range(self._n):
                    orderm_input[i, j, k] = order_input[i][k]
                    orderm_input[i, j, k + self._n] = order_input[j][k]
        orderm_input = tuple(map(lambda x: tuple(map(tuple, x)), orderm_input))
        
        K = self._mean_kernel.kernel_sameX_input_derivative(mean_params, X, orderm_input)
        Ks = jnp.squeeze(K)
        
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(cov.shape[0]), epsilon)
        
        L = self.Calc_L(Ks, cov, epsilon_M)
        tup_X = make_tuple(self._n, X)
        
        def compute_single(i, *args):
            return lax.switch(i, self._mean_function, *args)
        
        mean_values = vmap(compute_single)(match_indices, *tup_X)  # shape (N,)
        y_edited = y - mean_values
        
        alpha = self.Calc_alpha(L, y_edited)

        Kstar = self._mean_kernel.kernel_diffX_derivative_2(mean_params, X, Xstar, order_input, order)
        Kstars = jnp.squeeze(Kstar)
        v = self.Calc_v(L, Kstars)
        mu_pos = self.Calc_mean(Kstars, alpha)

        tup_Xstar = make_tuple(self._n, Xstar)
        
        unique_orders_sorted_star, match_indices_star = get_unique_orders_and_match_indices(order)
        self.mean_function_expression_nD(unique_orders_sorted_star)
        
        mean_values_star = vmap(compute_single)(match_indices_star, *tup_Xstar)
        
        mu_pos += mean_values_star    
    
        epsilon_Generator_processed = jnp.asarray(epsilon_Generator)

        if epsilon_Generator_processed.ndim == 0:
            epsilon_Generator_processed = epsilon_Generator_processed * jnp.eye(Xstar.shape[0])

        elif epsilon_Generator_processed.ndim == 1:
            epsilon_Generator_processed = jnp.diag(epsilon_Generator_processed)
                
        
        if (self._sw_L_gen == False or (not jnp.array_equal(self._epsilon_Generator, epsilon_Generator_processed).item()) or self._order != order or (not jnp.array_equal(self._Xstar, Xstar).item())):
            
            orderm = np.zeros((len(order), len(order), self._n + self._n), np.int64)
            for i in range(len(order)):
                for j in range(len(order)):
                    for k in range(self._n):
                        orderm[i, j, k] = order[i][k]
                        orderm[i, j, k + self._n] = order[j][k]
            orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))

            K2star = self._mean_kernel.kernel_sameX_derivative(mean_params, Xstar, orderm)
            K2stars = jnp.squeeze(K2star)
                
            self._L_gen = jnp.linalg.cholesky(K2stars + epsilon_Generator_processed - jnp.dot(v.T, v) + jnp.squeeze(self._cov_kernel.kernel_sameX_derivative(cov_params, Xstar, orderm)))
            self._sw_L_gen = True
            self._epsilon_Generator = epsilon_Generator_processed
            self._Xstar = Xstar
            self._order = order
            
        f_post = mu_pos.reshape(-1,1) + jnp.dot(self._L_gen, random.normal(rng, shape=(Xstar.shape[0], num_set)))

        return f_post
    
    #@partial(jit, static_argnames=['self'])
    def get_status(self, params : PyTreeNode, cov : jnp.ndarray, epsilon : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray):
        """The status of the GP model with the likelihood. (minuslogLH)
        
        Keyword arguments:
        
        :param params: PyTreeNode -- The hyperparameters for mean kernel
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        
        Returns:
        
        :return loss: sign-fliped likelihood for the current params
        :return processed_unit: The current state of params, which would be lambda and sigma for RBF.
        :return self._params_fit: The coefficients for bases of the mean function
        :return self._basis_fit: The basis for the mean function
        """
        
        print(f"{self._n}-dimension model")
        
        order = np.zeros((1, self._n), np.int64)
        order = tuple(map(tuple, order))
        
        self.mean_function_expression_nD(order)
        
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(X.shape[0]), epsilon)
        
        loss = self.minuslogLH(params, cov, epsilon_M, X, y_edited)
        
        processed_unit = params.process_unit()

        print(f"Minus log value = {loss}")
        params.print_Params()
        print(f"Mean Function Coefficients from 0th degree term : {self._params_fit}")
        print(f"The fitting Basis Degree Information : {self._basis_fit}")
        
        return loss, processed_unit, self._params_fit, self._basis_fit
    
    #@partial(jit, static_argnames=['self', 'order_input'])
    def get_status_input_derivative_flexible(self, params : PyTreeNode, cov : jnp.ndarray, epsilon : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, order_input : Tuple[Tuple[int,...], ...]):
        """The status of the GP model with the likelihood. (minuslogLH_input_derivative)
        
        Keyword arguments:
        
        :param params: PyTreeNode -- The hyperparameters for GP
        :param cov: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.ndarray -- The white noise (2D array or scalar, would be multiplied with identity matrix); shape = (m, m) or scalar
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset with derivative information; shape = (m, )
        :param order_input: Tuple[Tuple[int,...], ...] -- derivative information for input, shape = (m, n)) -> Tuple[Tuple[int,...], ...] for jitting
        
        Returns:
        
        :return loss: sign-fliped likelihood for the current params
        :return processed_unit: The current state of params, which would be lambda and sigma for RBF.
        :return self._params_fit: The coefficients for bases of the mean function
        :return self._basis_fit: The basis for the mean function
        
        """
        
        print(f"{self._n}-dimension model")
        
        def get_unique_orders_and_match_indices(
        order_input: Tuple[Tuple[int, ...], ...]
        ) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
            
            unique_orders_set = set(order_input)
            unique_orders_sorted = tuple(sorted(unique_orders_set))
            order_to_index = {order: idx for idx, order in enumerate(unique_orders_sorted)}
            match_indices = jnp.array([order_to_index[order] for order in order_input])

            return unique_orders_sorted, match_indices
        
        unique_orders_sorted, match_indices = get_unique_orders_and_match_indices(order_input)

        self.mean_function_expression_nD(unique_orders_sorted)
        
        orderm_input = np.zeros((len(order_input), len(order_input), self._n + self._n), np.int64)
    
        for i in range(len(order_input)):
            for j in range(len(order_input)):
                for k in range(self._n):
                    orderm_input[i, j, k] = order_input[i][k]
                    orderm_input[i, j, k + self._n] = order_input[j][k]
        orderm_input = tuple(map(lambda x: tuple(map(tuple, x)), orderm_input))
        
        tup_X = make_tuple(self._n, X)
        
        def compute_single(i, *args):
            return lax.switch(i, self._mean_function, *args)
        
        mean_values = vmap(compute_single)(match_indices, *tup_X)  # shape (N,)
        y_edited = y - mean_values
        
        epsilon_M = jnp.where(jnp.ndim(epsilon) == 0, epsilon * jnp.eye(cov.shape[0]), epsilon)
        
        loss = self.minuslogLH_input_derivative(params, cov, epsilon_M, X, y_edited, orderm_input)
        
        processed_unit = params.process_unit()

        print(f"Minus log value = {loss}")
        params.print_Params()
        print(f"Mean Function Coefficients from 0th degree term : {self._params_fit}")
        print(f"The fitting Basis Degree Information : {self._basis_fit}")
        
        return loss, processed_unit, self._params_fit, self._basis_fit    
    
    def mean_function_expression_nD(self, order: Tuple[Tuple[int, ...], ...], include_log: bool = None):
        """Assigning (predefined) mean function from the basis functions and the coefficients for the model.
        
        Keyword arguments:
        
        :param order: Tuple[Tuple[int,...], ...] -- derivative information for interest, shape = (number_of_derivatives, n)) -> Tuple[Tuple[int,...], ...] for jitting
        :param include_log: bool -- (Optional) Flag to process logarithmic terms. 
                                    If None, automatically inferred from the shape of basis_fit (checks if columns == 2 * n).
        """
        
        fstring = "0"
        
        # 1. Automatically determine the mode if include_log is None
        if include_log is None:
            # Check if the number of columns in basis_fit is twice the number of variables (n)
            is_log_mode = (self._basis_fit.shape[1] == 2 * self._n)
        else:
            is_log_mode = include_log
            
            # Safety check: if explicitly set to True, ensure the array shape is correct
            if is_log_mode and self._basis_fit.shape[1] != 2 * self._n:
                raise ValueError(f"Log mode requires basis_fit to have {2 * self._n} columns, but got {self._basis_fit.shape[1]}")

        # 2. Loop through parameters to construct the string representation of the function
        for i in range(self._params_fit.shape[0]):
            if self._params_fit[i] == 0:
                continue
            else:
                if i == 0:
                    fstring = f"{self._params_fit[i]}"
                else:
                    fstring += f" + {self._params_fit[i]}"
                
                if is_log_mode:
                    # [New Logic] Process the 2n array where polynomial and log powers alternate
                    for j in range(self._n):
                        poly_power = self._basis_fit[i, 2 * j]      # Even index: polynomial power
                        log_power = self._basis_fit[i, 2 * j + 1]   # Odd index: logarithmic power
                        
                        if poly_power != 0.0:
                            fstring += f" * x{j} ** {poly_power}"
                        if log_power != 0.0:
                            # Note: log(x{j}) is used here; adjust to log(abs(x{j})) if negative domains are expected
                            fstring += f" * log(abs(x{j})) ** {log_power}"
                else:
                    # [Original Logic] Process the n array with only polynomial powers
                    for j in range(self._n):
                        if self._basis_fit[i, j] != 0.0:
                            fstring += f" * x{j} ** {self._basis_fit[i, j]}"

        # --- The rest of the SymPy processing remains identical ---
        def func_0(*tup):
            return tup[0] * 0.0

        temp = []
        
        list_x = []
        for i in range(self._n):
            x = symbols(f"x{i}", real=True)
            list_x.append(x)

        local_dict = {f"x{i}": list_x[i] for i in range(self._n)}
        expr = sympify(fstring, locals=local_dict)

        for i in range(len(order)):
            eval_s = ""
            for j in range(self._n):
                eval_s += "".join(["Derivative("]*order[i][j])
            eval_s += "expr"
            for j in range(self._n):
                eval_s += "".join([f", list_x[{j}]).doit()"]*order[i][j])
            eval_s += ".simplify()"
            temp.append(str(eval(eval_s)))
        
        #eval_s = f"x{0}"
        #for i in range(len(order)):
        #    eval_s = ""
        #    for j in range(self._n):
        #        eval_s += "".join(["Derivative("]*order[i][j])
        #    eval_s += "fstring"
        #    for j in range(self._n):
        #        eval_s += "".join([f", list_x[{j}]).doit()"]*order[i][j])
        #    temp.append(str(eval(eval_s)))
        
        #eval_s = f"x{0}"
        #for i in range(1, self._n):
        #    eval_s += f",x{i}"

        #var = symbols(eval_s)
        #var = symbols(eval_s, real=True, positive=True)
        var = tuple(list_x)
        
        mean_function = []
        mean_function_sympy = []

        for i in range(len(order)):
            # mean_function.append(lambdify(var, temp[i]))
            if temp[i] == '0':
                mean_function.append(func_0)
                mean_function_sympy.append(func_0)
            else:
                sw = False
                for j in range(self._n):
                    if f"x{j}" in temp[i]:
                        sw = True
                        break
                if sw == False:
                    const_func = float(temp[i])   
                    def func_const(*tup):
                        return tup[0] * 0.0 + const_func
                    mean_function.append(func_const)
                    mean_function_sympy.append(func_const)
                else:
                    func_num = lambdify(var, temp[i], modules=[{"Abs": jnp.abs, "abs": jnp.abs, "log": lambda x: jnp.log(jnp.where(x == 0, 1e-15, x)), "sign": jnp.sign, "DiracDelta": lambda x: jnp.zeros_like(x)}, "numpy"])
                    func_sym = lambdify(var, temp[i], modules=[{"Abs": sympy.Abs, "abs": sympy.Abs, "log": sympy.log, "sign": sympy.sign, "DiracDelta": sympy.DiracDelta}, "sympy"])
                    mean_function.append(func_num)
                    mean_function_sympy.append(func_sym)
        
        self._mean_function = mean_function
        
        return mean_function_sympy
    
@jit
def Loss_function(coeff_param : jnp.ndarray, func: jnp.ndarray, y_diff : jnp.ndarray):
    """Loss function for the (predefined) mean function fitting."""
    diff = (func @ coeff_param) - y_diff

    return jnp.mean(diff * diff)

    #return (params.loglamb[0] - 1.0) ** 2 + (params.logsigma - 1.0) ** 2 + (params.logtrain_s - 1.0) ** 2

def get_train_mean_function(basis_fit : jnp.ndarray, opt_init, opt_update, get_params, num_steps : jnp.int64, num_steps_confirm : jnp.int64, X : jnp.ndarray, y_diff : jnp.ndarray):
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
    opt_state = opt_init(jnp.ones((basis_fit.shape[0]), jnp.float64))
    
    @jit
    def get_step_Loss(step, opt_state, func : jnp.ndarray, y_diff : jnp.ndarray):
        """Loss function for the (predefined) mean function fitting."""
        params = get_params(opt_state)

        #loss, grads = value_and_grad(minuslogLH)(params, y, alpha, L, n)
        loss, grads = value_and_grad(Loss_function, 0)(params, func, y_diff)

        opt_state = opt_update(step, grads, opt_state)
        return loss, opt_state

    for i in range(num_steps + 1):
        value, opt_state = get_step_Loss(i, opt_state, func, y_diff)
        params = get_params(opt_state)
        loss_array[i] = value
        if i % num_steps_confirm == 0:
            print(i, value)
    
    print(f"Loss Value = {value}, Coefficients for the Polynomials : {params}")
    
    return loss_array, opt_state

def get_train_mean_function_optax(basis_fit : jnp.ndarray, optimizer, num_steps : jnp.int64, num_steps_confirm : jnp.int64, X : jnp.ndarray, y_diff : jnp.ndarray):
    """The training process for the (predefined) mean function fitting with optax."""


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

    opt_state = optimizer.init(jnp.ones((basis_fit.shape[0]), jnp.float64))
    params = jnp.ones((basis_fit.shape[0]), jnp.float64)
    
    @jit
    def get_step_Loss_optax(step, params, opt_state, func : jnp.ndarray, y_diff : jnp.ndarray):
        """Loss function for the (predefined) mean function fitting with optax."""

        loss, grads = jit(value_and_grad(Loss_function, 0)(params, func, y_diff))

        params, opt_state = jitted_update(params, opt_state, grads)

        return loss, opt_state

    @jit
    def jitted_update(params, opt_state, grads):
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state
    
    for i in range(num_steps + 1):
        value, opt_state = get_step_Loss_optax(i, params, opt_state, func, y_diff)
        params = get_params(opt_state)
        loss_array[i] = value
        if i % num_steps_confirm == 0:
            print(i, value)
    
    print(f"Loss Value = {value}, Coefficients for the Polynomials : {params}")
    
    return loss_array, opt_state
    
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

# Input Derivative (Not flexible) routines should be updated