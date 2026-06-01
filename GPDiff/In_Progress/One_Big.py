"""Import JAX"""

import numpy as np
import jax.numpy as jnp
import jax
from jax import grad, jit, vmap
from jax import value_and_grad
from jax import random
from jax import config
from jax import tree_util
from jax.scipy.optimize import minimize
from functools import partial, cached_property
from typing import NamedTuple, Tuple, Union, List, Dict
from dataclasses import dataclass, fields
from abc import ABC, abstractmethod

"""For 64 bit calculation"""

config.update("jax_enable_x64", True)

"""Import EMCEE for MCMC"""

import emcee
import sys

"""Import sympy"""

from sympy import Derivative, symbols, sympify
from sympy import lambdify


class PyTreeNode(ABC):
    @abstractmethod
    def tree_flatten(self):
        pass

    @classmethod
    @abstractmethod
    def tree_unflatten(cls, aux_data, children):
        pass

    @classmethod
    def register(cls):
        tree_util.register_pytree_node_class(cls)

"""For 64 bit calculation"""

config.update("jax_enable_x64", True)

"""Import NamedTuple"""

from typing import NamedTuple

class Params(PyTreeNode):
    """The General parameters
    
    
    """
    
    _field_names = None
    
    def initialize(self):
        return
    
    def tree_flatten(self):
        return tuple(getattr(self, name) for name in self._field_names), None
    
    @classmethod
    def tree_unflatten(cls, aux_data, children):
        field_names = [f.name for f in fields(cls)]
        return cls(**dict(zip(field_names, children)))
    
    @classmethod
    def register(cls):
        tree_util.register_pytree_node_class(cls)

@dataclass(slots=True)
class RBFParams(Params):
    """The parameters for RBF Kernel
    
    
    """
    """State instance variables
    
    variables:
    :var loglamb2: jnp.ndarray -- The log of squared length-scale factor. 
    :var logsigma2: jnp.ndarray -- The log of squared variance-scale factor. 
    """
    
    loglamb2: jnp.ndarray
    logsigma2: jnp.ndarray
        
    def __init__(self, loglamb2, logsigma2):
        self.loglamb2 = loglamb2
        self.logsigma2 = logsigma2
        self.__class__._field_names = tuple(f.name for f in fields(self))
    
    def process_unit(self):
        """Print length-scale factor and variance-scale factor."""
        lamb = jnp.sqrt(jnp.exp(self.loglamb2))
        sigma = jnp.sqrt(jnp.exp(self.logsigma2))        
        
        return lamb, sigma
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        np.save(f"{filename}_loglamb2.npy", self.loglamb2)
        np.save(f"{filename}_logsigma2.npy", self.logsigma2)
        return
    
RBFParams.register()
    
def initialize_RBFParams(n_value : jnp.int64) -> RBFParams:
    """Pre-Initialization"""
    
    loglamb2 = jnp.ones(n_value) * jnp.log(2.0)
    logsigma2 = jnp.ones(1) * jnp.log(2.0)
    
    return RBFParams(loglamb2, logsigma2)

@dataclass(slots=True)
class RQParams(Params):
    """The parameters for Rational Quadratic Kernel
    
    
    """
    """State instance variables
    
    variables:
    :var loglamb2: jnp.ndarray -- The log of squared length-scale factor. 
    :var logsigma2: jnp.ndarray -- The log of squared variance-scale factor. 
    :var logalpha: jnp.ndarray -- The log of other factor.
    """
    
    loglamb2: jnp.ndarray
    logsigma2: jnp.ndarray
    logalpha: jnp.ndarray
        
    def __init__(self, loglamb2, logsigma2, logalpha):
        self.loglamb2 = loglamb2
        self.logsigma2 = logsigma2
        self.logalpha = logalpha
        self.__class__._field_names = tuple(f.name for f in fields(self))
    
    def process_unit(self):
        """Print length-scale factor, variance-scale factor, and other factor."""
        lamb = jnp.sqrt(jnp.exp(self.loglamb2))
        sigma = jnp.sqrt(jnp.exp(self.logsigma2))
        alpha = jnp.exp(self.logalpha)
        
        return lamb, sigma, alpha
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        np.save(f"{filename}_loglamb2.npy", self.loglamb2)
        np.save(f"{filename}_logsigma2.npy", self.logsigma2)
        np.save(f"{filename}_logalpha.npy", self.logalpha)
        
        return
    
RQParams.register()

def initialize_RQParams(n_value : jnp.int64) -> RBFParams:
    """Pre-Initialization"""
    
    loglamb2 = jnp.ones(n_value) * jnp.log(2.0)
    logsigma2 = jnp.ones(1) * jnp.log(2.0)
    logalpha = jnp.ones(1) * jnp.log(2.0)
    
    return RQParams(loglamb2, logsigma2, logalpha)

@dataclass(slots=True)
class multi_Kernel_Params(PyTreeNode):
    """The parameters for multi CP Kernel
    
    
    """
    
    """State instance variables
    
    variables:
    :var params_list: List[Params] -- List of the Params in multi_Params
    """
    params_list: List[Params]
    _field_names = None
        
    def __init__(self, params_list: List[Params]):
        self.params_list = params_list
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    def process_unit(self):
        """Print length-scale factor, variance-scale factor, and other factor."""
        tup_list = []
        for i in range(len(self.params_list)):
            tup_list.append(self.params_list[i].process_unit())
            
        return tup_list
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        for i in range(len(self.params_list)):
            self.params_list[i].save_Params(filename + f"_{i}th")
            
        return

    def tree_flatten(self):
        return tuple(getattr(self, name) for name in self._field_names), None
    
    @classmethod
    def tree_unflatten(cls, aux_data, children):
        field_names = [f.name for f in fields(cls)]
        return cls(**dict(zip(field_names, children)))

multi_Kernel_Params.register()

@dataclass(slots=True)
class multi_CP_Params(PyTreeNode):
    """The parameters for multi CP Kernel
    
    
    """
    
    """State instance variables
    
    variables:
    :var params_list: List[Params] -- List of the Params in multi_Params
    """
    params_list: List[Params]
    _field_names = None
        
    def __init__(self, params_list: List[Params]):
        self.params_list = params_list
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    def process_unit(self):
        """Print length-scale factor, variance-scale factor, and other factor."""
        tup_list = []
        for i in range(len(self.params_list)):
            tup_list.append(self.params_list[i].process_unit())
            
        return tup_list
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        for i in range(len(self.params_list)):
            self.params_list[i].save_Params(filename + f"_{i}th")
            
        return

    def tree_flatten(self):
        return tuple(getattr(self, name) for name in self._field_names), None
    
    @classmethod
    def tree_unflatten(cls, aux_data, children):
        field_names = [f.name for f in fields(cls)]
        return cls(**dict(zip(field_names, children)))

multi_CP_Params.register()

@dataclass(slots=True)
class multi_CP_flexible_Params(PyTreeNode):
    """The parameters for multi CP Kernel
    
    
    """
    
    """State instance variables
    
    variables:
    :var params_list: List[Params] -- List of the Params in multi_Params
    """
    params_list: List[Params]
    cent_points_list: jnp.ndarray
    smearing_list: jnp.ndarray
    sharpness_list: jnp.ndarray
    _field_names = None
        
    def __init__(self, params_list: List[Params], cent_points_list: jnp.ndarray, smearing_list: jnp.ndarray, sharpness_list: jnp.ndarray):
        self.params_list = params_list
        self.cent_points_list = cent_points_list
        self.smearing_list = smearing_list
        self.sharpness_list = sharpness_list
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    def process_unit(self):
        """Print length-scale factor, variance-scale factor, and other factor."""
        tup_list = []
        for i in range(len(self.params_list)):
            tup_list.append(self.params_list[i].process_unit())
        
        return tup_list, self.cent_points_list, jnp.exp(self.sharpness_list), jnp.exp(self.smearing_list)
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        for i in range(len(self.params_list)):
            self.params_list[i].save_Params(filename + f"_{i}th")
        np.save(f"{filename}_cent_points_list.npy", self.cent_points_list)
        np.save(f"{filename}_smearing_list_list.npy", self.smearing_list)
        np.save(f"{filename}_sharpness_list.npy", self.sharpness_list)
        return

    def tree_flatten(self):
        return tuple(getattr(self, name) for name in self._field_names), None
    
    @classmethod
    def tree_unflatten(cls, aux_data, children):
        field_names = [f.name for f in fields(cls)]
        return cls(**dict(zip(field_names, children)))

multi_CP_flexible_Params.register()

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
    
class RBFKernel(Kernel):
    """The General RBF kernels
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n: jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model. 
    """

    def __init__(self, n):
        """Initialization with given paramters"""
        self._Kernel_n = 1
        self._n = n
        return
    
        
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        diff = x1 - y1
        
        lamb2inv = 1.0 / jnp.exp(params.loglamb2)
        sigma2 = jnp.exp(params.logsigma2)
        
        sqdist = -.5 * jnp.inner(jnp.multiply(diff, lamb2inv), diff)
        return sigma2 * jnp.squeeze(jnp.exp(sqdist))

class RBFKernel_nD_multi(RBFKernel):
    """The nD RBF kernels with correlated derivatives
    
    
    """
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : Params, *xy) -> jnp.float64:
        """Calculate kernel for automatic differentiation purpose"""
        diff = jnp.array(xy[0 : self._n], jnp.float64) - jnp.array(xy[self._n : ], jnp.float64)
        
        lamb2inv = 1.0 / jnp.exp(params.loglamb2)
        sigma2 = jnp.exp(params.logsigma2)
        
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
    
class RBFKernel_nD_multi_derivative(RBFKernel):
    """The nD RBF kernels with correlated derivatives and input of derivatives
    
    
    """
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : Params, *xy) -> jnp.float64:
        """Calculate kernel for automatic differentiation purpose"""
        diff = jnp.array(xy[0 : self._n], jnp.float64) - jnp.array(xy[self._n : ], jnp.float64)
        
        lamb2inv = 1.0 / jnp.exp(params.loglamb2)
        sigma2 = jnp.exp(params.logsigma2)
        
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

    
    @partial(jit, static_argnames=['self', 'orderm'])
    def kernel_sameX_input_derivative(self, params : Params, X : jnp.ndarray, orderm : jnp.ndarray):
        """Calculate kernel for same X"""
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

    @partial(jit, static_argnames=['self', 'order_input'])
    def kernel_diffX_input_derivative(self, params : Params, X : jnp.ndarray, Xstar : jnp.ndarray, order_input : jnp.ndarray):
        """Calculate kernel for X and Xstar"""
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

class RQKernel(Kernel):
    """The Rational Quadratic kernel
    
    
    """
    
    """State instance variables
    
    variables:
    :var _Kernel_n : jnp.int64 -- The number of (sub-)kernel inside of kernel.
    :var _n: jnp.int64 -- The dimension of the model.
    """

    def __init__(self, n : jnp.int32):
        """Initialization with given paramters"""
        self._Kernel_n = 1
        self._n = n
          
    @partial(jit, static_argnames=['self'])
    def covfn_train(self, params : Params, x1 : jnp.ndarray, y1 : jnp.ndarray) -> jnp.float64:
        """Calculate kernel for training purpose"""
        diff = x1 - y1
        
        lamb2inv = 1.0 / jnp.exp(params.loglamb2)
        sigma2 = jnp.exp(params.logsigma2)
        alpha = jnp.exp(params.logalpha)
        
        sqdist = 0.5 * jnp.inner(jnp.multiply(diff, jnp.multiply(lamb2inv, 1.0 / alpha)), diff)
        return jnp.squeeze(sigma2  * jnp.power(1.0 + sqdist, - 1.0 * alpha))
    
class RQKernel_nD_multi(RQKernel):
    """The Rational Quadratic kernel with correlated derivatives
    
    
    """
    
    @partial(jit, static_argnames=['self'])
    def covfn(self, params : Params, *xy) -> jnp.float64:
        """Calculate kernel for automatic differentiation purpose"""
        diff = jnp.array(xy[0 : self._n], jnp.float64) - jnp.array(xy[self._n : ], jnp.float64)
        
        lamb2inv = 1.0 / jnp.exp(params.loglamb2)
        sigma2 = jnp.exp(params.logsigma2)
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
        
    def __init__(self, Kernel_n: jnp.int32, n: jnp.int32, kernels):
        """Initialization with given paramters"""
        self._Kernel_n = Kernel_n
        self._n = n
        self._kernels = kernels
    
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
            result += jnp.squeeze(self._kernels[i].covfn_train(params.params_list[i], *xy) * self.coeffs[i])
        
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
            result *= jnp.squeeze(self._kernels[i].covfn_train(params.params_list[i], *xy))
        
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

class Prior_Info(PyTreeNode):
    """The parameters for the prior and the calculation of probability for each type of prior
    
    
    """
    _field_names = None
    
    def initialize():
        return
    
    def tree_flatten(self):
        return tuple(getattr(self, name) for name in self._field_names), None
    
    @classmethod
    def tree_unflatten(cls, aux_data, children):
        field_names = [f.name for f in fields(cls)]
        return cls(**dict(zip(field_names, children)))

@dataclass(slots=True)
class General_RQ_Prior(Prior_Info):
        
    """State instance variables
    
    variables:
    
    :var lamb_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the length-scale factor. 
    :var lamb_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the length-scale factor. 
    :var sigma_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the variance-scale factor. 
    :var sigma_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the variance-scale factor. 
    :var alpha_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the other factor. 
    :var alpha_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the other factor. 
    """
    
    lamb_1: jnp.ndarray
    lamb_2: jnp.ndarray  
    sigma_1: jnp.ndarray
    sigma_2: jnp.ndarray
    alpha_1: jnp.ndarray
    alpha_2: jnp.ndarray
    params_type: jnp.ndarray
    
    def __init__(self, lamb_1, lamb_2, sigma_1, sigma_2, alpha_1, alpha_2, params_type):
        self.lamb_1 = lamb_1
        self.lamb_2 = lamb_2
        self.sigma_1 = sigma_1
        self.sigma_2 = sigma_2
        self.alpha_1 = alpha_1
        self.alpha_2 = alpha_2
        self.params_type = params_type
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    #@jit
    def Prior_Possibility(self, params : NamedTuple) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""
        const = 1.0 / jnp.sqrt(2.0 * jnp.pi)

        lamb = jnp.sqrt(jnp.exp(params.loglamb2))
        sigma = jnp.sqrt(jnp.exp(params.logsigma2))
        alpha = jnp.exp(params.logalpha)

        p_lamb_Gaussian = jnp.expand_dims(jnp.asarray(const * 1.0 / self.lamb_2 * jnp.exp(- 0.5 * (lamb - self.lamb_1) * (lamb - self.lamb_1) / (self.lamb_2 * self.lamb_2)), jnp.float64), axis=0)
        p_sigma_Gaussian = jnp.expand_dims(jnp.asarray(const * 1.0 / self.sigma_2 * jnp.exp(- 0.5 * (sigma - self.sigma_1) * (sigma - self.sigma_1) / (self.sigma_2 * self.sigma_2)), jnp.float64), axis=0)
        p_alpha_Gaussian = jnp.expand_dims(jnp.asarray(const * 1.0 / self.alpha_2 * jnp.exp(- 0.5 * (alpha  - self.alpha_1) * (alpha - self.alpha_1) / (self.alpha_2 * self.alpha_2)), jnp.float64), axis=0)

        p_lamb_Uniform = jnp.expand_dims(jnp.asarray(1.0 / (self.lamb_2 - self.lamb_1) * ((lamb - self.lamb_1) > 0) * ((self.lamb_2 - lamb) > 0), jnp.float64), axis=0)
        p_sigma_Uniform = jnp.expand_dims(jnp.asarray(1.0 / (self.sigma_2 - self.sigma_1) * ((sigma - self.sigma_1) > 0) * ((self.sigma_2 - sigma) > 0), jnp.float64), axis=0)
        p_alpha_Uniform = jnp.expand_dims(jnp.asarray(1.0 / (self.alpha_2 - self.alpha_1) * ((alpha - self.alpha_1) > 0) * ((self.alpha_2 - alpha) > 0), jnp.float64), axis=0)
                                          
        p_Gaussian_total = jnp.concatenate([p_lamb_Gaussian, p_sigma_Gaussian, p_alpha_Gaussian], axis=1)
        p_uniform_total = jnp.concatenate([p_lamb_Uniform, p_sigma_Uniform, p_alpha_Uniform], axis=1)
        p_else_total = jnp.ones(p_Gaussian_total.shape, jnp.float64)

        p_total = jnp.concatenate([p_Gaussian_total, p_uniform_total, p_else_total], axis = 0)
        
        return jnp.prod(jnp.sum(jnp.multiply(p_total, self.params_type), axis = 0))
        
    def Prior_Possibility_arr(self, arr : np.float64, var_num : jnp.ndarray) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information for monte carlo simulation"""
        const = 1.0 / jnp.sqrt(2.0 * jnp.pi)
        
        lamb = arr[0 : var_num[0]]
        sigma = arr[var_num[0] : var_num[0] + var_num[1]]
        alpha = arr[var_num[0] + var_num[1] : var_num[0] + var_num[1] + var_num[2]]

        p_lamb_Gaussian = jnp.expand_dims(jnp.asarray(const * 1.0 / self.lamb_2 * jnp.exp(- 0.5 * (lamb - self.lamb_1) * (lamb - self.lamb_1) / (self.lamb_2 * self.lamb_2)), jnp.float64), axis=0)
        p_sigma_Gaussian = jnp.expand_dims(jnp.asarray(const * 1.0 / self.sigma_2 * jnp.exp(- 0.5 * (sigma - self.sigma_1) * (sigma - self.sigma_1) / (self.sigma_2 * self.sigma_2)), jnp.float64), axis=0)
        p_alpha_Gaussian = jnp.expand_dims(jnp.asarray(const * 1.0 / self.alpha_2 * jnp.exp(- 0.5 * (alpha  - self.alpha_1) * (alpha - self.alpha_1) / (self.alpha_2 * self.alpha_2)), jnp.float64), axis=0)

        p_lamb_Uniform = jnp.expand_dims(jnp.asarray(1.0 / (self.lamb_2 - self.lamb_1) * ((lamb - self.lamb_1) > 0) * ((self.lamb_2 - lamb) > 0), jnp.float64), axis=0)
        p_sigma_Uniform = jnp.expand_dims(jnp.asarray(1.0 / (self.sigma_2 - self.sigma_1) * ((sigma - self.sigma_1) > 0) * ((self.sigma_2 - sigma) > 0), jnp.float64), axis=0)
        p_alpha_Uniform = jnp.expand_dims(jnp.asarray(1.0 / (self.alpha_2 - self.alpha_1) * ((alpha - self.alpha_1) > 0) * ((self.alpha_2 - alpha) > 0), jnp.float64), axis=0)
                                          
        p_Gaussian_total = jnp.concatenate([p_lamb_Gaussian, p_sigma_Gaussian, p_alpha_Gaussian], axis=1)
        p_uniform_total = jnp.concatenate([p_lamb_Uniform, p_sigma_Uniform, p_alpha_Uniform], axis=1)
        p_else_total = jnp.ones(p_Gaussian_total.shape, jnp.float64)

        p_total = jnp.concatenate([p_Gaussian_total, p_uniform_total, p_else_total], axis = 0)
        
        return jnp.prod(jnp.sum(jnp.multiply(p_total, self.params_type), axis = 0))
    
    def save_Prior(self, filename = 'model'):
        """Save the prior information"""
        np.save(f"{filename}_Prior_lamb_1.npy", self.lamb_1)
        np.save(f"{filename}_Prior_lamb_2.npy", self.lamb_2)
        np.save(f"{filename}_Prior_sigma_1.npy", self.sigma_1)
        np.save(f"{filename}_Prior_sigma_2.npy", self.sigma_2)
        np.save(f"{filename}_Prior_alpha_1.npy", self.alpha_1)
        np.save(f"{filename}_Prior_alpha_2.npy", self.alpha_2)
        
        return
    
    def get_prior_status(self):
        """Print the prior information"""
        print("Prior Status")
        print(f"lamb_1 = {self.lamb_1}")
        print(f"lamb_2 = {self.lamb_2}")
        print(f"sigma_1 = {self.sigma_1}")
        print(f"sigma_2 = {self.sigma_2}")
        print(f"alpha_1 = {self.alpha_1}")
        print(f"alpha_2 = {self.alpha_2}")

        return self.lamb_1, self.lamb_2, self.sigma_1, self.sigma_2, self.alpha_1, self.alpha_2

@dataclass(slots=True)
class General_RBF_Prior(Prior_Info):
        
    """State instance variables
    
    variables:
    
    :var lamb_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the length-scale factor. 
    :var lamb_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the length-scale factor. 
    :var sigma_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the variance-scale factor. 
    :var sigma_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the variance-scale factor. 
    """
    
    lamb_1: jnp.ndarray
    lamb_2: jnp.ndarray  
    sigma_1: jnp.ndarray
    sigma_2: jnp.ndarray
    params_type: jnp.ndarray
    
    def __init__(self, lamb_1, lamb_2, sigma_1, sigma_2, params_type):
        self.lamb_1 = lamb_1
        self.lamb_2 = lamb_2
        self.sigma_1 = sigma_1
        self.sigma_2 = sigma_2
        self.params_type = params_type
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    #@jit
    def Prior_Possibility(self, params : NamedTuple) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""
        const = 1.0 / jnp.sqrt(2.0 * jnp.pi)

        lamb = jnp.sqrt(jnp.exp(params.loglamb2))
        sigma = jnp.sqrt(jnp.exp(params.logsigma2))

        p_lamb_Gaussian = jnp.expand_dims(jnp.asarray(const * 1.0 / self.lamb_2 * jnp.exp(- 0.5 * (lamb - self.lamb_1) * (lamb - self.lamb_1) / (self.lamb_2 * self.lamb_2)), jnp.float64), axis=0)
        p_sigma_Gaussian = jnp.expand_dims(jnp.asarray(const * 1.0 / self.sigma_2 * jnp.exp(- 0.5 * (sigma - self.sigma_1) * (sigma - self.sigma_1) / (self.sigma_2 * self.sigma_2)), jnp.float64), axis=0)

        p_lamb_Uniform = jnp.expand_dims(jnp.asarray(1.0 / (self.lamb_2 - self.lamb_1) * ((lamb - self.lamb_1) > 0) * ((self.lamb_2 - lamb) > 0), jnp.float64), axis=0)
        p_sigma_Uniform = jnp.expand_dims(jnp.asarray(1.0 / (self.sigma_2 - self.sigma_1) * ((sigma - self.sigma_1) > 0) * ((self.sigma_2 - sigma) > 0), jnp.float64), axis=0)
                                          
        p_Gaussian_total = jnp.concatenate([p_lamb_Gaussian, p_sigma_Gaussian], axis=1)
        p_uniform_total = jnp.concatenate([p_lamb_Uniform, p_sigma_Uniform], axis=1)
        p_else_total = jnp.ones(p_Gaussian_total.shape, jnp.float64)

        p_total = jnp.concatenate([p_Gaussian_total, p_uniform_total, p_else_total], axis = 0)
        
        return jnp.prod(jnp.sum(jnp.multiply(p_total, self.params_type), axis = 0))
        
    def Prior_Possibility_arr(self, arr : np.float64, var_num : jnp.ndarray) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information for monte carlo simulation"""
        const = 1.0 / jnp.sqrt(2.0 * jnp.pi)
        
        lamb = arr[0 : var_num[0]]
        sigma = arr[var_num[0] : var_num[0] + var_num[1]]

        p_lamb_Gaussian = jnp.expand_dims(jnp.asarray(const * 1.0 / self.lamb_2 * jnp.exp(- 0.5 * (lamb - self.lamb_1) * (lamb - self.lamb_1) / (self.lamb_2 * self.lamb_2)), jnp.float64), axis=0)
        p_sigma_Gaussian = jnp.expand_dims(jnp.asarray(const * 1.0 / self.sigma_2 * jnp.exp(- 0.5 * (sigma - self.sigma_1) * (sigma - self.sigma_1) / (self.sigma_2 * self.sigma_2)), jnp.float64), axis=0)

        p_lamb_Uniform = jnp.expand_dims(jnp.asarray(1.0 / (self.lamb_2 - self.lamb_1) * ((lamb - self.lamb_1) > 0) * ((self.lamb_2 - lamb) > 0), jnp.float64), axis=0)
        p_sigma_Uniform = jnp.expand_dims(jnp.asarray(1.0 / (self.sigma_2 - self.sigma_1) * ((sigma - self.sigma_1) > 0) * ((self.sigma_2 - sigma) > 0), jnp.float64), axis=0)
                                          
        p_Gaussian_total = jnp.concatenate([p_lamb_Gaussian, p_sigma_Gaussian], axis=1)
        p_uniform_total = jnp.concatenate([p_lamb_Uniform, p_sigma_Uniform], axis=1)
        p_else_total = jnp.ones(p_Gaussian_total.shape, jnp.float64)

        p_total = jnp.concatenate([p_Gaussian_total, p_uniform_total, p_else_total], axis = 0)
        
        return jnp.prod(jnp.sum(jnp.multiply(p_total, self.params_type), axis = 0))
    
    def save_Prior(self, filename = 'model'):
        """Save the prior information"""
        np.save(f"{filename}_Prior_lamb_1.npy", self.lamb_1)
        np.save(f"{filename}_Prior_lamb_2.npy", self.lamb_2)
        np.save(f"{filename}_Prior_sigma_1.npy", self.sigma_1)
        np.save(f"{filename}_Prior_sigma_2.npy", self.sigma_2)
        
        return
    
    def get_prior_status(self):
        """Print the prior information"""
        print("Prior Status")
        print(f"lamb_1 = {self.lamb_1}")
        print(f"lamb_2 = {self.lamb_2}")
        print(f"sigma_1 = {self.sigma_1}")
        print(f"sigma_2 = {self.sigma_2}")

        return self.lamb_1, self.lamb_2, self.sigma_1, self.sigma_2

@dataclass(slots=True)
class Gaussian_RBF_Prior(Prior_Info):
    """The Gaussian Prior for RBF Kernel
    
    
    """
    """State instance variables
    
    variables:
    
    :var lamb_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the length-scale factor. 
    :var lamb_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the length-scale factor. 
    :var sigma_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the variance-scale factor. 
    :var sigma_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the variance-scale factor. 
    """
    
    lamb_1: jnp.ndarray
    lamb_2: jnp.ndarray  
    sigma_1: jnp.ndarray
    sigma_2: jnp.ndarray
    
    def __init__(self, lamb_1, lamb_2, sigma_1, sigma_2):
        self.lamb_1 = lamb_1
        self.lamb_2 = lamb_2
        self.sigma_1 = sigma_1
        self.sigma_2 = sigma_2
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    #@jit
    def Prior_Possibility(self, params : NamedTuple) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""
        const = 1.0 / jnp.sqrt(2.0 * jnp.pi)
        
        lamb = jnp.sqrt(jnp.exp(params.loglamb2))
        sigma = jnp.sqrt(jnp.exp(params.logsigma2))

        p_lamb = jnp.prod(const * 1.0 / self.lamb_2 * jnp.exp(- 0.5 * (lamb - self.lamb_1) * (lamb - self.lamb_1) / (self.lamb_2 * self.lamb_2)))
        p_sigma = jnp.prod(const * 1.0 / self.sigma_2 * jnp.exp(- 0.5 * (sigma - self.sigma_1) * (sigma - self.sigma_1) / (self.sigma_2 * self.sigma_2)))
        
        return p_lamb * p_sigma
        
    def Prior_Possibility_arr(self, arr : np.float64, var_num : jnp.ndarray) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information for monte carlo simulation"""
        const = 1.0 / jnp.sqrt(2 * jnp.pi)
        
        lamb = arr[0 : var_num[0]]
        sigma = arr[var_num[0] : var_num[0] + var_num[1]]

        p_lamb = jnp.prod(const * 1.0 / self.lamb_2 * jnp.exp(- 0.5 * (lamb - self.lamb_1) * (lamb - self.lamb_1) / (self.lamb_2 * self.lamb_2)))
        p_sigma = jnp.prod(const * 1.0 / self.sigma_2 * jnp.exp(- 0.5 * (sigma - self.sigma_1) * (sigma - self.sigma_1) / (self.sigma_2 * self.sigma_2)))        
        
        return p_lamb * p_sigma
    
    def save_Prior(self, filename = 'model'):
        """Save the prior information"""
        np.save(f"{filename}_Prior_lamb_mean.npy", self.lamb_1)
        np.save(f"{filename}_Prior_lamb_std.npy", self.lamb_2)
        np.save(f"{filename}_Prior_sigma_mean.npy", self.sigma_1)
        np.save(f"{filename}_Prior_sigma_std.npy", self.sigma_2)
        
        return
    
    def get_prior_status(self):
        """Print the prior information"""
        print("Prior Status")
        print(f"lamb_mean = {self.lamb_1}")
        print(f"lamb_std = {self.lamb_2}")
        print(f"sigma_mean = {self.sigma_1}")
        print(f"sigma_std = {self.sigma_2}")

        return self.lamb_1, self.lamb_2, self.sigma_1, self.sigma_2

@dataclass(slots=True)
class Gaussian_RQ_Prior(Prior_Info):
    """The Gaussian Prior for RBF Kernel
    
    
    """
    """State instance variables
    
    variables:
    
    :var lamb_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the length-scale factor. 
    :var lamb_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the length-scale factor. 
    :var sigma_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the variance-scale factor. 
    :var sigma_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the variance-scale factor. 
    :var alpha_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the other factor. 
    :var alpha_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the other factor. 
    """
    
    lamb_1: jnp.ndarray
    lamb_2: jnp.ndarray  
    sigma_1: jnp.ndarray
    sigma_2: jnp.ndarray
    alpha_1: jnp.ndarray
    alpha_2: jnp.ndarray
        
    def __init__(self, lamb_1, lamb_2, sigma_1, sigma_2, alpha_1, alpha_2):
        self.lamb_1 = lamb_1
        self.lamb_2 = lamb_2
        self.sigma_1 = sigma_1
        self.sigma_2 = sigma_2
        self.alpha_1 = alpha_1
        self.alpha_2 = alpha_2
        self.__class__._field_names = tuple(f.name for f in fields(self))
    
    #@jit
    def Prior_Possibility(self, params : NamedTuple) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""
        const = 1.0 / jnp.sqrt(2.0 * jnp.pi)
        
        lamb = jnp.sqrt(jnp.exp(params.loglamb2))
        sigma = jnp.sqrt(jnp.exp(params.logsigma2))
        alpha = jnp.exp(params.logalpha)

        p_lamb = jnp.prod(const * 1.0 / self.lamb_2 * jnp.exp(- 0.5 * (lamb - self.lamb_1) * (lamb - self.lamb_1) / (self.lamb_2 * self.lamb_2)))
        p_sigma = jnp.prod(const * 1.0 / self.sigma_2 * jnp.exp(- 0.5 * (sigma - self.sigma_1) * (sigma - self.sigma_1) / (self.sigma_2 * self.sigma_2)))
        p_alpha = jnp.prod(const * 1.0 / self.alpha_2 * jnp.exp(- 0.5 * (alpha  - self.alpha_1) * (alpha - self.alpha_1) / (self.alpha_2 * self.alpha_2)))
        
        return p_lamb * p_sigma * p_alpha
        
    def Prior_Possibility_arr(self, arr : np.float64, var_num : jnp.ndarray) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information for monte carlo simulation"""
        const = 1.0 / jnp.sqrt(2.0 * jnp.pi)
        
        lamb = arr[0 : var_num[0]]
        sigma = arr[var_num[0] : var_num[0] + var_num[1]]
        alpha = arr[var_num[0] + var_num[1] : var_num[0] + var_num[1] + var_num[2]]

        p_lamb = jnp.prod(const * 1.0 / self.lamb_2 * jnp.exp(- 0.5 * (lamb - self.lamb_1) * (lamb - self.lamb_1) / (self.lamb_2 * self.lamb_2)))
        p_sigma = jnp.prod(const * 1.0 / self.sigma_2 * jnp.exp(- 0.5 * (sigma - self.sigma_1) * (sigma - self.sigma_1) / (self.sigma_2 * self.sigma_2)))        
        p_alpha = jnp.prod(const * 1.0 / self.alpha_2 * jnp.exp(- 0.5 * (alpha  - self.alpha_1) * (alpha - self.alpha_1) / (self.alpha_2 * self.alpha_2)))
        
        return p_lamb * p_sigma * p_alpha
    
    def save_Prior(self, filename = 'model'):
        """Save the prior information"""
        np.save(f"{filename}_Prior_lamb_mean.npy", self.lamb_1)
        np.save(f"{filename}_Prior_lamb_std.npy", self.lamb_2)
        np.save(f"{filename}_Prior_sigma_mean.npy", self.sigma_1)
        np.save(f"{filename}_Prior_sigma_std.npy", self.sigma_2)
        np.save(f"{filename}_Prior_alpha_mean.npy", self.alpha_1)
        np.save(f"{filename}_Prior_alpha_std.npy", self.alpha_2)
        
        return
    
    def get_prior_status(self):
        """Print the prior information"""
        print("Prior Status")
        print(f"lamb_mean = {self.lamb_1}")
        print(f"lamb_std = {self.lamb_2}")
        print(f"sigma_mean = {self.sigma_1}")
        print(f"sigma_std = {self.sigma_2}")
        print(f"alpha_mean = {self.alpha_1}")
        print(f"alpha_std = {self.alpha_2}")

        return self.lamb_1, self.lamb_2, self.sigma_1, self.sigma_2, self.alpha_1, self.alpha_2
    
def initialize_Gaussian_RBF_Prior(n_value : jnp.int64) -> Gaussian_RBF_Prior:
    """Pre-Initialization"""
    if n_value == 1 :
        lamb_1 = jnp.array(100, dtype=jnp.float64)
        lamb_2 = jnp.array(30, dtype=jnp.float64)
        sigma_1 = jnp.array(100, dtype=jnp.float64)
        sigma_2 = jnp.array(30, dtype=jnp.float64)
    if n_value == 2:
        lamb_1 = jnp.array((100.0, 100.0), dtype=jnp.float64)
        lamb_2 = jnp.array((30.0, 30.0), dtype=jnp.float64)
        sigma_1 = jnp.array(25000.0, dtype=jnp.float64)
        sigma_2 = jnp.array(5000.0, dtype=jnp.float64)
    
    return Gaussian_RBF_Prior(lamb_1, lamb_2, sigma_1, sigma_2)

def initialize_Gaussian_RQ_Prior(n_value : jnp.int64) -> Gaussian_RQ_Prior:
    """Pre-Initialization"""
    if n_value == 1 :
        lamb_1 = jnp.array(100, dtype=jnp.float64)
        lamb_2 = jnp.array(30, dtype=jnp.float64)
        sigma_1 = jnp.array(100, dtype=jnp.float64)
        sigma_2 = jnp.array(30, dtype=jnp.float64)
        alpha_1 = jnp.array(100, dtype=jnp.float64)
        alpha_2 = jnp.array(30, dtype=jnp.float64)
    if n_value == 2:
        lamb_1 = jnp.array((100.0, 100.0), dtype=jnp.float64)
        lamb_2 = jnp.array((30.0, 30.0), dtype=jnp.float64)
        sigma_1 = jnp.array(25000.0, dtype=jnp.float64)
        sigma_2 = jnp.array(5000.0, dtype=jnp.float64)
        alpha_1 = jnp.array(25000.0, dtype=jnp.float64)
        alpha_2 = jnp.array(5000.0, dtype=jnp.float64)
    
    return Gaussian_RQ_Prior(lamb_1, lamb_2, sigma_1, sigma_2, alpha_1, alpha_2)

@dataclass(slots=True)
class Uniform_RQ_Prior(Prior_Info):
    """The Uniform Prior for RBF Kernel
    
    
    """
    """State instance variables
    
    variables:
    
    :var lamb_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the length-scale factor. 
    :var lamb_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the length-scale factor. 
    :var sigma_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the variance-scale factor. 
    :var sigma_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the variance-scale factor. 
    :var alpha_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the other factor. 
    :var alpha_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the other factor. 
    """
    
    lamb_1: jnp.ndarray
    lamb_2: jnp.ndarray  
    sigma_1: jnp.ndarray
    sigma_2: jnp.ndarray
    alpha_1: jnp.ndarray
    alpha_2: jnp.ndarray
        
    def __init__(self, lamb_1, lamb_2, sigma_1, sigma_2, alpha_1, alpha_2):
        self.lamb_1 = lamb_1
        self.lamb_2 = lamb_2
        self.sigma_1 = sigma_1
        self.sigma_2 = sigma_2
        self.alpha_1 = alpha_1
        self.alpha_2 = alpha_2
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    #@jit
    def Prior_Possibility(self, params : NamedTuple) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""
        lamb = jnp.sqrt(jnp.exp(params.loglamb2))
        sigma = jnp.sqrt(jnp.exp(params.logsigma2))
        alpha = jnp.exp(params.logalpha)
        

        p_lamb = jnp.prod(1.0 / (self.lamb_2 - self.lamb_1) * ((lamb - self.lamb_1) > 0) * ((self.lamb_2 - lamb) > 0))
        p_sigma = jnp.prod(1.0 / (self.sigma_2 - self.sigma_1) * ((sigma - self.sigma_1) > 0) * ((self.sigma_2 - sigma) > 0))
        p_alpha = jnp.prod(1.0 / (self.alpha_2 - self.alpha_1) * ((alpha - self.alpha_1) > 0) * ((self.alpha_2 - alpha) > 0))
        
        return p_lamb * p_sigma * p_alpha
    
    def Prior_Possibility_arr(self, arr : np.float64, var_num : jnp.ndarray) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information for monte carlo simulation"""
        lamb = arr[0 : var_num[0]]
        sigma = arr[var_num[0] : var_num[0] + var_num[1]]
        alpha = arr[var_num[0] + var_num[1] : var_num[0] + var_num[1] + var_num[2]]

        p_lamb = jnp.prod(1.0 / (self.lamb_2 - self.lamb_1) * ((lamb - self.lamb_1) > 0) * ((self.lamb_2 - lamb) > 0))
        p_sigma = jnp.prod(1.0 / (self.sigma_2 - self.sigma_1) * ((sigma - self.sigma_1) > 0) * ((self.sigma_2 - sigma) > 0))   
        p_alpha = jnp.prod(1.0 / (self.alpha_2 - self.alpha_1) * ((alpha - self.alpha_1) > 0) * ((self.alpha_2 - alpha) > 0))
        
        return alpha_bool * p_lamb * p_sigma * p_alpha
    
    def save_Prior(self, filename = 'model'):
        """Save the prior information"""
        np.save(f"{filename}_Prior_lamb_start.npy", self.lamb_1)
        np.save(f"{filename}_Prior_lamb_end.npy", self.lamb_2)
        np.save(f"{filename}_Prior_sigma_start.npy", self.sigma_1)
        np.save(f"{filename}_Prior_sigma_end.npy", self.sigma_2)
        np.save(f"{filename}_Prior_alpha_start.npy", self.alpha_1)
        np.save(f"{filename}_Prior_alpha_end.npy", self.alpha_2)
        
        return
    
    def get_prior_status(self):
        """Print the prior information"""
        print("Prior Status")
        print(f"lamb_start = {self.lamb_1}")
        print(f"lamb_end = {self.lamb_2}")
        print(f"sigma_start = {self.sigma_1}")
        print(f"sigma_end = {self.sigma_2}")
        print(f"alpha_start = {self.alpha_1}")
        print(f"alpha_end = {self.alpha_2}")

        return self.lamb_1, self.lamb_2, self.sigma_1, self.sigma_2, self.alpha_1, self.alpha_2
    
@dataclass(slots=True)
class Uniform_RBF_Prior(Prior_Info):
    """The Uniform Prior for RBF Kernel
    
    
    """
    """State instance variables
    
    variables:
    
    :var lamb_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the length-scale factor. 
    :var lamb_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the length-scale factor. 
    :var sigma_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the variance-scale factor. 
    :var sigma_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the variance-scale factor. 
    """
    
    lamb_1: jnp.ndarray
    lamb_2: jnp.ndarray  
    sigma_1: jnp.ndarray
    sigma_2: jnp.ndarray
        
    def __init__(self, lamb_1, lamb_2, sigma_1, sigma_2):
        self.lamb_1 = lamb_1
        self.lamb_2 = lamb_2
        self.sigma_1 = sigma_1
        self.sigma_2 = sigma_2
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    #@jit
    def Prior_Possibility(self, params : NamedTuple) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""
        lamb = jnp.sqrt(jnp.exp(params.loglamb2))
        sigma = jnp.sqrt(jnp.exp(params.logsigma2))
        

        p_lamb = jnp.prod(1.0 / (self.lamb_2 - self.lamb_1) * ((lamb - self.lamb_1) > 0) * ((self.lamb_2 - lamb) > 0))
        p_sigma = jnp.prod(1.0 / (self.sigma_2 - self.sigma_1) * ((sigma - self.sigma_1) > 0) * ((self.sigma_2 - sigma) > 0))
        
        return p_lamb * p_sigma
    
    def Prior_Possibility_arr(self, arr : np.float64, var_num : jnp.ndarray) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information for monte carlo simulation"""
        lamb = arr[0 : var_num[0]]
        sigma = arr[var_num[0] : var_num[0] + var_num[1]]

        p_lamb = jnp.prod(1.0 / (self.lamb_2 - self.lamb_1) * ((lamb - self.lamb_1) > 0) * ((self.lamb_2 - lamb) > 0))
        p_sigma = jnp.prod(1.0 / (self.sigma_2 - self.sigma_1) * ((sigma - self.sigma_1) > 0) * ((self.sigma_2 - sigma) > 0))   
        
        return p_lamb * p_sigma
    
    def save_Prior(self, filename = 'model'):
        """Save the prior information"""
        np.save(f"{filename}_Prior_lamb_start.npy", self.lamb_1)
        np.save(f"{filename}_Prior_lamb_end.npy", self.lamb_2)
        np.save(f"{filename}_Prior_sigma_start.npy", self.sigma_1)
        np.save(f"{filename}_Prior_sigma_end.npy", self.sigma_2)
        
        return
    
    def get_prior_status(self):
        """Print the prior information"""
        print("Prior Status")
        print(f"lamb_start = {self.lamb_1}")
        print(f"lamb_end = {self.lamb_2}")
        print(f"sigma_start = {self.sigma_1}")
        print(f"sigma_end = {self.sigma_2}")

        return self.lamb_1, self.lamb_2, self.sigma_1, self.sigma_2

@dataclass(slots=True)
class multi_Kernel_Priors(PyTreeNode):
    """The parameters for multi CP Kernel
    
    
    """
    
    """State instance variables
    
    variables:
    :var priors_list: List[Prior_Info] -- List of the Params in multi_Params
    """
    priors_list: List[Prior_Info]
    _field_names = None
        
    def __init__(self, priors_list: List[Prior_Info]):
        self.priors_list = priors_list
        self.__class__._field_names = tuple(f.name for f in fields(self))
    
    #@jit
    def Prior_Possibility(self, params : PyTreeNode) -> jnp.float64:
        """Print length-scale factor, variance-scale factor, and other factor."""
        poss = 1.0
        for i in range(len(self.priors_list)):
            poss *= self.priors_list[i].Prior_Possibility(params.params_list[i])
            
        return poss
    
    def Prior_Possibility_arr(self, arr : np.float64, var_num : jnp.ndarray) -> jnp.float64:
        poss = 1.0
        index = 0
        for i in range(len(self.priors_list)):
            poss *= self.priors_list[i].Prior_Possibility_arr(arr[index:index+jnp.sum(var_num[i])], var_num[i])
            index += jnp.sum(var_num[i])
            
        return poss
        
    def save_Prior(self, filename = 'model'):
        """Save the paramter information"""
        for i in range(len(self.priors_list)):
            self.priors_list[i].save_Prior(filename + f"_{i}th")
            
        return
    
    def get_prior_status(self):
        """Print the prior information"""
        tup_list = []
        for i in range(len(self.priors_list)):
            tup_list.append(self.priors_list[i].get_prior_status())

        return tup_list

    def tree_flatten(self):       
        return tuple(getattr(self, name) for name in self._field_names), None
    
    @classmethod
    def tree_unflatten(cls, aux_data, children):
        field_names = [f.name for f in fields(cls)]
        return cls(**dict(zip(field_names, children)))
    
@dataclass(slots=True)
class multi_CP_Priors(PyTreeNode):
    """The parameters for multi CP Kernel
    
    
    """
    
    """State instance variables
    
    variables:
    :var priors_list: List[Prior_Info] -- List of the Params in multi_Params
    """
    priors_list: List[Prior_Info]
    _field_names = None
        
    def __init__(self, priors_list: List[Prior_Info]):
        self.priors_list = priors_list
        self.__class__._field_names = tuple(f.name for f in fields(self))
    
    #@jit
    def Prior_Possibility(self, params : PyTreeNode) -> jnp.float64:
        """Print length-scale factor, variance-scale factor, and other factor."""
        poss = 1.0
        for i in range(len(self.priors_list)):
            poss *= self.priors_list[i].Prior_Possibility(params.params_list[i])
            
        return poss
    
    def Prior_Possibility_arr(self, arr : np.float64, var_num : jnp.ndarray) -> jnp.float64:
        poss = 1.0
        index = 0
        for i in range(len(self.priors_list)):
            poss *= self.priors_list[i].Prior_Possibility_arr(arr[index:index+jnp.sum(var_num[i])], var_num[i])
            index += jnp.sum(var_num[i])
            
        return poss
        
    def save_Prior(self, filename = 'model'):
        """Save the paramter information"""
        for i in range(len(self.priors_list)):
            self.priors_list[i].save_Prior(filename + f"_{i}th")
            
        return
    
    def get_prior_status(self):
        """Print the prior information"""
        tup_list = []
        for i in range(len(self.priors_list)):
            tup_list.append(self.priors_list[i].get_prior_status())

        return tup_list

    def tree_flatten(self):       
        return tuple(getattr(self, name) for name in self._field_names), None
    
    @classmethod
    def tree_unflatten(cls, aux_data, children):
        field_names = [f.name for f in fields(cls)]
        return cls(**dict(zip(field_names, children)))

@dataclass(slots=True)
class General_Prior(Prior_Info):
        
    """State instance variables
    
    variables:
    
    :var lamb_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the length-scale factor. 
    :var lamb_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the length-scale factor. 
    :var sigma_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the variance-scale factor. 
    :var sigma_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the variance-scale factor. 
    """
    
    prior_1: jnp.ndarray
    prior_2: jnp.ndarray  
    params_type: jnp.ndarray
    
    def __init__(self, prior_1: jnp.ndarray, prior_2: jnp.ndarray, params_type: jnp.ndarray):
        self.prior_1 = prior_1
        self.prior_2 = prior_2
        self.params_type = params_type
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    #@jit
    def Prior_Possibility(self, params : PyTreeNode) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""
        const = 1.0 / jnp.sqrt(2.0 * jnp.pi)

        p_Gaussian = jnp.expand_dims(jnp.asarray(const * 1.0 / self.prior_2 * jnp.exp(- 0.5 * (params - self.prior_1) * (params - self.prior_1) / (self.prior_2 * self.prior_2)), jnp.float64), axis=0)

        p_Uniform = jnp.expand_dims(jnp.asarray(1.0 / (self.prior_2 - self.prior_1) * ((params - self.prior_1) > 0) * ((self.prior_2 - params) > 0), jnp.float64), axis=0)
                                          
        p_else = jnp.ones(p_Gaussian.shape, jnp.float64)

        p_total = jnp.concatenate([p_Gaussian, p_Uniform, p_else], axis = 0)
        
        return jnp.prod(jnp.sum(jnp.multiply(jnp.squeeze(p_total), self.params_type), axis = 0))
        
    def Prior_Possibility_arr(self, arr : np.float64) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information for monte carlo simulation"""
        const = 1.0 / jnp.sqrt(2.0 * jnp.pi)

        p_Gaussian = jnp.expand_dims(jnp.asarray(const * 1.0 / self.prior_2 * jnp.exp(- 0.5 * (arr - self.prior_1) * (arr - self.prior_1) / (self.prior_2 * self.prior_2)), jnp.float64), axis=0)

        p_Uniform = jnp.expand_dims(jnp.asarray(1.0 / (self.prior_2 - self.prior_1) * ((arr - self.prior_1) > 0) * ((self.prior_2 - arr) > 0), jnp.float64), axis=0)
                                          
        p_else = jnp.ones(p_Gaussian.shape, jnp.float64)

        p_total = jnp.concatenate([p_Gaussian, p_Uniform, p_else], axis = 0)
        
        return jnp.prod(jnp.sum(jnp.multiply(jnp.squeeze(p_total), self.params_type), axis = 0))
    
    def save_Prior(self, filename = 'model'):
        """Save the prior information"""
        np.save(f"{filename}_Prior_prior_1.npy", self.prior_1)
        np.save(f"{filename}_Prior_prior_2.npy", self.prior_2)
        np.save(f"{filename}_Prior_params_type.npy", self.params_type)
        
        return
    
    def get_prior_status(self):
        """Print the prior information"""
        print("Prior Status")
        print(f"prior_1 = {self.prior_1}")
        print(f"prior_2 = {self.prior_2}")
        print(f"params_type = {self.params_type}")

        return self.prior_1, self.prior_2, self.params_type
    
@dataclass(slots=True)
class General_log_Prior(Prior_Info):
        
    """State instance variables
    
    variables:
    
    :var lamb_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the length-scale factor. 
    :var lamb_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the length-scale factor. 
    :var sigma_1: jnp.ndarray -- The mean value(For Gaussian) or the start value(For Uniform) for the variance-scale factor. 
    :var sigma_2: jnp.ndarray -- The standard deviation value(For Gaussian) or the end value(For Uniform) for the variance-scale factor. 
    """
    
    prior_1: jnp.ndarray
    prior_2: jnp.ndarray  
    params_type: jnp.ndarray
    
    def __init__(self, prior_1: jnp.ndarray, prior_2: jnp.ndarray, params_type: jnp.ndarray):
        self.prior_1 = prior_1
        self.prior_2 = prior_2
        self.params_type = params_type
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    #@jit
    def Prior_Possibility(self, params : PyTreeNode) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""
        
        const = 1.0 / jnp.sqrt(2.0 * jnp.pi)

        params_real_value = jnp.exp(params)
        
        p_Gaussian = jnp.expand_dims(jnp.asarray(const * 1.0 / self.prior_2 * jnp.exp(- 0.5 * (params_real_value - self.prior_1) * (params_real_value - self.prior_1) / (self.prior_2 * self.prior_2)), jnp.float64), axis=0)

        p_Uniform = jnp.expand_dims(jnp.asarray(1.0 / (self.prior_2 - self.prior_1) * ((params_real_value - self.prior_1) > 0) * ((self.prior_2 - params_real_value) > 0), jnp.float64), axis=0)
                                          
        p_else = jnp.ones(p_Gaussian.shape, jnp.float64)

        p_total = jnp.concatenate([p_Gaussian, p_Uniform, p_else], axis = 0)
        
        return jnp.prod(jnp.sum(jnp.multiply(jnp.squeeze(p_total), self.params_type), axis = 0))
        
    def Prior_Possibility_arr(self, arr : np.float64) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information for monte carlo simulation"""
        const = 1.0 / jnp.sqrt(2 * jnp.pi)
        
        params_real_value = jnp.exp(arr)

        p_Gaussian = jnp.expand_dims(jnp.asarray(const * 1.0 / self.prior_2 * jnp.exp(- 0.5 * (params_real_value - self.prior_1) * (params_real_value  - self.prior_1) / (self.prior_2 * self.prior_2)), jnp.float64), axis=0)

        p_Uniform = jnp.expand_dims(jnp.asarray(1.0 / (self.prior_2 - self.prior_1) * ((params_real_value - self.prior_1) > 0) * ((self.prior_2 - params_real_value) > 0), jnp.float64), axis=0)
                                          
        p_else = jnp.ones(p_Gaussian.shape, jnp.float64)

        p_total = jnp.concatenate([p_Gaussian, p_Uniform, p_else], axis = 0)
        
        return jnp.prod(jnp.sum(jnp.multiply(jnp.squeeze(p_total), self.params_type), axis = 0))
    
    def save_Prior(self, filename = 'model'):
        """Save the prior information"""
        np.save(f"{filename}_Prior_prior_1.npy", self.prior_1)
        np.save(f"{filename}_Prior_prior_2.npy", self.prior_2)
        np.save(f"{filename}_Prior_params_type.npy", self.params_type)
        
        return
    
    def get_prior_status(self):
        """Print the prior information"""
        print("Prior Status")
        print(f"prior_1 = {self.prior_1}")
        print(f"prior_2 = {self.prior_2}")
        print(f"params_type = {self.params_type}")

        return self.prior_1, self.prior_2, self.params_type
    
@dataclass(slots=True)
class multi_CP_flexible_Priors(PyTreeNode):
    """The parameters for multi CP Kernel
    
    
    """
    
    """State instance variables
    
    variables:
    :var priors_list: List[Prior_Info] -- List of the Params in multi_Params
    """
    priors_list: List[Prior_Info]
    cent_points_prior: jnp.ndarray
    smearing_prior: jnp.ndarray
    sharpness_prior: jnp.ndarray
    _field_names = None
        
    def __init__(self, priors_list: List[Prior_Info], cent_points_prior: General_Prior, smearing_prior: General_log_Prior, sharpness_prior: General_log_Prior):
        self.priors_list = priors_list
        self.cent_points_prior = cent_points_prior
        self.smearing_prior = smearing_prior
        self.sharpness_prior = sharpness_prior
        self.__class__._field_names = tuple(f.name for f in fields(self))
    
    #@jit
    def Prior_Possibility(self, params : PyTreeNode) -> jnp.float64:
        """Print length-scale factor, variance-scale factor, and other factor."""
        poss = 1.0
        for i in range(len(self.priors_list)):
            poss *= self.priors_list[i].Prior_Possibility(params.params_list[i])
        
        poss *= self.cent_points_prior.Prior_Possibility(params.cent_points_list)
        poss *= self.smearing_prior.Prior_Possibility(params.smearing_list)
        poss *= self.sharpness_prior.Prior_Possibility(params.sharpness_list)
        return poss
    
    def Prior_Possibility_arr(self, arr : np.float64, var_num : jnp.ndarray) -> jnp.float64:
        poss = 1.0
        index = 0
        for i in range(len(self.priors_list)):
            poss *= self.priors_list[i].Prior_Possibility_arr(arr[index:index + jnp.sum(var_num[i])], var_num[i])
            index += jnp.sum(var_num[i])
        
        poss *= self.cent_points_prior.Prior_Possibility_arr(arr[index:index + len(self.cent_points_prior.prior_1)])
        index += len(self.cent_points_prior.prior_1)
        poss *= self.smearing_prior.Prior_Possibility_arr(arr[index:index + len(self.smearing_prior.prior_1)])
        index += len(self.smearing_prior.prior_1)
        poss *= self.sharpness_prior.Prior_Possibility_arr(arr[index:index + len(self.sharpness_list.prior_1)])
        index += len(self.sharpness_prior.prior_1)
        return poss
        
    def save_Prior(self, filename = 'model'):
        """Save the paramter information"""
        for i in range(len(self.priors_list)):
            self.priors_list[i].save_Prior(filename + f"_{i}th")
            
        return
    
    def get_prior_status(self):
        """Print the prior information"""
        tup_list = []
        for i in range(len(self.priors_list)):
            tup_list.append(self.priors_list[i].get_prior_status())

        return tup_list

    def tree_flatten(self):       
        return tuple(getattr(self, name) for name in self._field_names), None
    
    @classmethod
    def tree_unflatten(cls, aux_data, children):
        field_names = [f.name for f in fields(cls)]
        return cls(**dict(zip(field_names, children)))
    

    
General_RQ_Prior.register()
General_RBF_Prior.register()
Gaussian_RBF_Prior.register()
Gaussian_RQ_Prior.register()
Uniform_RQ_Prior.register()
Uniform_RBF_Prior.register()
General_Prior.register()
General_log_Prior.register()
multi_Kernel_Priors.register()
multi_CP_Priors.register()
multi_CP_flexible_Priors.register()

class GPModel:
    """Executing GP Fitting with Optimizers and MCMC Sampling for GP Parameters
    
    
    """
    
    """State instance variables
    
    variables:
    
    :var _n: jnp.int64 -- The dimension of the model
    :var _kernel: Kernel -- The kernel of the model
    :var _prior_info: Prior -- The prior of the model
    :var _mean_params: NamedTuple  -- The coefficients for bases of the mean function
    :var _basis_fit: jnp.ndarray (should be one dimension) -- The basis for the mean function
    
    """
    
    _n: jnp.int64
    _kernel: Kernel
    _prior_info : PyTreeNode
    _mean_params: NamedTuple
    _basis_fit: NamedTuple

    const = 1.0 / jnp.sqrt(2.0 * jnp.pi)
    
    def __init__(self, n, kernel, mean_params, basis_fit, prior_info):
        """Initialize the model with the given arguments"""
        self._n = n
        self._kernel = kernel
        self._prior_info = prior_info
        self._mean_params = mean_params 
        self._basis_fit = basis_fit
        self._mean_function = [lambda x : x * 0]
        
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
    
    @property
    def prior_info(self):
        return self._prior_info
    
    @property
    def mean_params(self):
        return self._mean_params
    
    @property
    def basis_fit(self):
        return self._basis_fit
    
    @property
    def mean_function(self):
        return self._mean_function    
    
    @kernel.setter
    def kernel(self, kernel_value):
        self._kernel = kernel_value
        
    @prior_info.setter
    def prior_info(self, prior_info_value):
        self._prior_info = prior_info_value
        
    @mean_params.setter
    def mean_params(self, mean_params_value):
        self._mean_params = mean_params_value
        
    @basis_fit.setter
    def basis_fit(self, basis_fit_value):
        self._basis_fit = basis_fit_value
        
    @mean_function.setter
    def mean_function(self, mean_function_value):
        self._mean_function = mean_function_value    
    
    @partial(jit, static_argnames=['self'])
    def Calc_Ks(self, params : PyTreeNode, X : jnp.ndarray):
        """Calculate K with given kernel expression and X"""
        K = self._kernel.kernel_sameX(params, X)
        Ks = jnp.squeeze(K)
        return Ks
    
    @partial(jit, static_argnames=['self'])
    def Calc_Kstars(self, params : PyTreeNode, X : jnp.ndarray, Xstar : jnp.ndarray):
        """Calculate K with given kernel expression and X and Xstar"""
        Kstar = self._kernel.kernel_diffX(params, X, Xstar)
        Kstars = jnp.squeeze(Kstar)
        return Kstars
    
    @partial(jit, static_argnames=['self'])
    def Calc_L(self, Ks : jnp.ndarray, SM : jnp.ndarray, epsilon_M : jnp.ndarray):
        """Calculate L by cholesky decomposition"""
        return jnp.linalg.cholesky(Ks + SM + epsilon_M)
    
    @partial(jit, static_argnames=['self'])
    def Calc_L_opt(self, Ks : jnp.ndarray, epsilon_M : jnp.ndarray):
        """Calculate L by cholesky decomposition"""
        return jnp.linalg.cholesky(Ks + epsilon_M)
    
    @partial(jit, static_argnames=['self'])
    def Calc_alpha(self, L : jnp.ndarray, y : jnp.ndarray):
        """Calculate α by cholesky decomposition"""
        return jnp.linalg.solve(L.T, jnp.linalg.solve(L, y))
    
    @partial(jit, static_argnames=['self'])
    def Calc_v(self, L : jnp.ndarray, Kstars : jnp.ndarray):
        """Calculate v"""
        return jnp.linalg.solve(L, Kstars)
    
    @partial(jit, static_argnames=['self'])
    def Calc_mean(self, Kstars : jnp.ndarray, alpha : jnp.ndarray):
        """Calculate mean"""
        return jnp.dot(Kstars.T, alpha)
    
    @partial(jit, static_argnames=['self'])
    def Calc_Sig(self, K2stars : jnp.ndarray, v : jnp.ndarray):
        """Calculate variance"""
        return K2stars - jnp.dot(v.T, v)
    
    @partial(jit, static_argnames=['self'])
    def Calc_Sig_opt(self, K2stars : jnp.ndarray, v : jnp.ndarray, SM : jnp.ndarray):
        """Calculate variance"""
        return K2stars - jnp.dot(v.T, v) + SM
    
    @partial(jit, static_argnames=['self'])
    def Calc_stddev(self, Sig : jnp.ndarray):
        """Calculate standard deviation"""
        return jnp.sqrt(jnp.diag(Sig))
    
    @partial(jit, static_argnames=['self'])
    def Predict_Mean_Variance(self, params : PyTreeNode, SM : jnp.ndarray, epsilon : jnp.float64, Xstar : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray):
        """Predict mean and variance with the given X, y and Xstar
        
        Keyword arguments:
        
        :param params: Params -- The hyperparameters for GP
        :param SM: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed. (would be multiplied with identity matrix)
        :param Xstar: jnp.ndarray -- X of the prediction; shape = (p, n)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        
        Returns:
        
        :return mu_pos: -- means at Xstar; shape = (p, )
        :return s: -- standard deviations at Xstar; shape = (p, )
        :return Sig: -- covariances at Xstar; shape = (p, p)
        """
        
        Ks = self.Calc_Ks(params, X)
        epsilon_M = epsilon * jnp.eye(SM.shape[0])
        L = self.Calc_L(Ks, SM, epsilon_M)
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        alpha = self.Calc_alpha(L, y_edited)
        
        Kstars = self.Calc_Kstars(params, X, Xstar)
        v = self.Calc_v(L, Kstars)
        
        tup_Xstar = make_tuple(self._n, Xstar)
        mu_pos = self.Calc_mean(Kstars, alpha) + self._mean_function[0](*tup_Xstar).reshape(Xstar.shape[0])
        
        K2stars = self.Calc_Ks(params, Xstar)
        Sig = self.Calc_Sig(K2stars, v)
        s = self.Calc_stddev(Sig)

        return mu_pos, s, Sig
    
    def Predict_Derivative_Mean_Variance_nD(self, params : PyTreeNode, SM : jnp.ndarray, epsilon : jnp.float64, Xstar : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, order : Tuple[Tuple[int,...], ...]):
        """Predict mean and variance of the derivatives with the given X, y and Xstar in nD case
        
        Keyword arguments:
        
        :param params: Params -- The hyperparameters for GP
        :param SM: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed. (would be multiplied with identity matrix)
        :param Xstar: jnp.ndarray -- X of the prediction; shape = (p, n)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        :param order: Tuple[Tuple[int,...], ...] -- derivative information, shape = (number_of_derivatives, n))
        
        Returns:
        
        :return mu_pos: -- means at Xstar; shape = (p, number_of_derivatives)
        :return s: -- standard deviations at Xstar; shape = (p, number_of_derivatives)
        :return Sig: -- covariances at Xstar; shape = (p * number_of_derivatives, p * number_of_derivatives)
        """
            
        Ks = self.Calc_Ks(params, X)
        epsilon_M = epsilon * jnp.eye(SM.shape[0])
        L = self.Calc_L(Ks, SM, epsilon_M)
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        alpha = self.Calc_alpha(L, y_edited)

        Kstar = self._kernel.kernel_diffX_derivative_2(params, X, Xstar, order)
        Kstars = jnp.squeeze(Kstar)
        v = self.Calc_v(L, Kstars)
        mu_pos = self.Calc_mean(Kstars, alpha)
        
        tup_Xstar = make_tuple(self._n, Xstar)
        
        add = self._mean_function[0](*tup_Xstar).reshape(Xstar.shape[0])
        for i in range(1, len(order)):
            add = jnp.concatenate((add, self._mean_function[i](*tup_Xstar).reshape(Xstar.shape[0])), axis = 0)

        mu_pos += add
        
        orderm = np.zeros((len(order), len(order), self._n + self._n), np.int64)
        for i in range(len(order)):
            for j in range(len(order)):
                for k in range(self._n):
                    orderm[i, j, k] = order[i][k]
                    orderm[i, j, k + self._n] = order[j][k]
        orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))
        
        K2star = self._kernel.kernel_sameX_derivative(params, Xstar, orderm)
        K2stars = jnp.squeeze(K2star)
        Sig = self.Calc_Sig(K2stars, v)
        s = self.Calc_stddev(Sig)

        return jnp.reshape(mu_pos, (Xstar.shape[0], len(order)), order='F'), jnp.reshape(s, (Xstar.shape[0], len(order)), order='F'), Sig
    
    
    @partial(jit, static_argnames=['self'])
    def minuslogLH(self, params : PyTreeNode, SM : jnp.ndarray, epsilon_M : jnp.ndarray, X : jnp.ndarray, y_edited : jnp.ndarray) -> jnp.ndarray:
        """Calculate minus of the log likelihood of the GP model with given parameters.
        
        Keyword arguments:
        
        :param params: Params -- The hyperparameters for GP
        :param SM: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon_M: jnp.ndarray -- The numerical artifact matrix to resolve the nan error in cholesky decomposition when it is needed.
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y_edited: jnp.ndarray -- y_edited of the dataset; shape = (m, )
        
        Returns:
        
        Log likelihood of the model
        """
        
        Ks = self.Calc_Ks(params, X)
        L = self.Calc_L(Ks, SM, epsilon_M)
        
        alpha = self.Calc_alpha(L, y_edited)
        
        Kstar = self._kernel.kernel_sameX(params, X)
        Kstars = jnp.squeeze(Kstar)
        v = self.Calc_v(L, Kstars)

        Sig = self.Calc_Sig(Kstars, v)

        return 0.5 * jnp.dot(y_edited.T, alpha) + jnp.sum(jnp.log(jnp.diag(L))) + 0.5 * X.shape[0] * jnp.log(2.0 * jnp.pi)
    
    @partial(jit, static_argnames=['self'])
    def minuslogLH_stdfit(self, params : PyTreeNode, SM : jnp.ndarray, epsilon_M : jnp.ndarray, X : jnp.ndarray, y_edited : jnp.ndarray) -> jnp.ndarray:
        """Calculate minus of the log likelihood of the GP model with given parameters considering the difference between the guessed covariance matrix and the given correlated covariance matrix.
        
        Keyword arguments:
        
        :param params: Params -- The hyperparameters for GP
        :param SM: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon_M: jnp.ndarray -- The numerical artifact matrix to resolve the nan error in cholesky decomposition when it is needed.
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y_edited: jnp.ndarray -- y_edited of the dataset; shape = (m, )
        
        Returns:
        
        Loss function that sum of Log likelihood of the model and the difference between the guessed covariance matrix and the given correlated covariance matrix.
        """
        
        Ks = self.Calc_Ks(params, X)
        L = self.Calc_L(Ks, SM, epsilon_M)
        
        alpha = self.Calc_alpha(L, y_edited)
        
        Kstar = self._kernel.kernel_sameX(params, X)
        Kstars = jnp.squeeze(Kstar)
        v = self.Calc_v(L, Kstars)

        Sig = self.Calc_Sig(Kstars, v)
        
        return 0.5 * jnp.dot(y_edited.T, alpha) + jnp.sum(jnp.log(jnp.diag(L))) + 0.5 * X.shape[0] * jnp.log(2.0 * jnp.pi) + jnp.sum((SM - Sig) * (SM - Sig))
    
    
    @partial(jit, static_argnames=['self'])
    def minuslogPS(self, params : PyTreeNode, SM : jnp.ndarray, epsilon_M : jnp.ndarray, X : jnp.ndarray, y_edited : jnp.ndarray, prior_coeff : jnp.float64) -> jnp.ndarray:
        """Calculate minus of the log Posterior of the GP model with given parameters and given priors."""
        
        prior_val = self._prior_info.Prior_Possibility(params)
        
        is_flat_prior = jnp.all(self._prior_info.params_type[0,:] == False) & \
                        jnp.all(self._prior_info.params_type[1,:] == False) & \
                        jnp.all(self._prior_info.params_type[2,:] == True)
        
        log_prior_val = jax.lax.cond(
            is_flat_prior,
            lambda _: jnp.array(0.0, dtype=jnp.float64),                         # no gradient path
            lambda _: jnp.log(prior_val),                                       # gradient preserved
            operand=None
        )

        return self.minuslogLH(params, SM, epsilon_M, X, y_edited) - prior_coeff * log_prior_val
    
    @partial(jit, static_argnames=['self'])
    def minuslogPS_stdfit(self, params : PyTreeNode, SM : jnp.ndarray, epsilon_M : jnp.ndarray, X : jnp.ndarray, y_edited : jnp.ndarray, prior_coeff : jnp.float64) -> jnp.ndarray:
        """Calculate minus of the log Posterior of the GP model with given parameters and given priors considering the difference between the guessed covariance matrix and the given correlated covariance matrix."""
        
        prior_val = self._prior_info.Prior_Possibility(params)
        
        is_flat_prior = jnp.all(self._prior_info.params_type[0,:] == False) & \
                        jnp.all(self._prior_info.params_type[1,:] == False) & \
                        jnp.all(self._prior_info.params_type[2,:] == True)

        log_prior_val = jax.lax.cond(
            is_flat_prior,
            lambda _: jnp.array(0.0, dtype=jnp.float64),                         # no gradient path
            lambda _: jnp.log(prior_val),                                       # gradient preserved
            operand=None
        )
        
        return self.minuslogLH_stdfit(params, SM, epsilon_M, X, y_edited) - prior_coeff * log_prior_val
    
    @partial(jit, static_argnames=['self'])
    def get_step_LH(self, step, opt_state, SM : jnp.ndarray, epsilon_M : jnp.ndarray, X: jnp.ndarray, y_edited : jnp.ndarray):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogLH)"""
        #loss, grads = value_and_grad(minuslogLH)(params, y, alpha, L, n)
        params = self.get_params(opt_state)
        
        loss, grads = value_and_grad(self.minuslogLH, 0)(params, SM, epsilon_M, X, y_edited)

        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads

    @partial(jit, static_argnames=['self'])
    def get_step_PS(self, step, opt_state, SM : jnp.ndarray, epsilon_M : jnp.ndarray, X: jnp.ndarray, y_edited : jnp.ndarray, prior_coeff : jnp.float64):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogPS)"""
        #loss, grads = value_and_grad(minuslogLH)(params, y, alpha, L, n)
        params = self.get_params(opt_state)
        
        loss, grads = value_and_grad(self.minuslogPS, 0)(params, SM, epsilon_M, X, y_edited, prior_coeff)

        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads
    
    @partial(jit, static_argnames=['self'])
    def get_step_LH_stdfit(self, step, opt_state, SM : jnp.ndarray, epsilon_M : jnp.ndarray, X: jnp.ndarray, y_edited : jnp.ndarray):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogLH_stdfit)"""
        #loss, grads = value_and_grad(minuslogLH)(params, y, alpha, L, n)   
        params = self.get_params(opt_state)
        
        loss, grads = value_and_grad(self.minuslogLH_stdfit, 0)(params, SM, epsilon_M, X, y_edited)

        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads
    
    @partial(jit, static_argnames=['self'])
    def get_step_PS_stdfit(self, step, opt_state, SM : jnp.ndarray, epsilon_M : jnp.ndarray, X: jnp.ndarray, y_edited : jnp.ndarray, prior_coeff : jnp.float64):
        """Update the parameter with the optimizer by automatic differentiation feature. (minuslogPS_stdfit)"""
        #loss, grads = value_and_grad(minuslogLH)(params, y, alpha, L, n)
        params = self.get_params(opt_state)
        
        loss, grads = value_and_grad(self.minuslogPS_stdfit, 0)(params, SM, epsilon_M, X, y_edited, prior_coeff)

        opt_state = self.opt_update(step, grads, opt_state)
        
        return loss, opt_state, grads
    
    def get_train_LH(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, SM : jnp.ndarray, epsilon : jnp.float64, X : jnp.ndarray, y : jnp.ndarray):
        """Train the GP model with the Maximum Likelihood Estimation(MLE). (minuslogLH)
        
        Keyword arguments:
        
        :param opt_init: -- The function from optimizers
        :param opt_update: -- The function from optimizers
        :param get_params: -- The function from optimizers
        :param init_params: Params -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the state
        :param SM: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed. (would be multiplied with identity matrix)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        
        Returns:
        
        :return loss array: -- sign-fliped likelihood for the steps.
        :return processed_unit: -- The final state of params, which would be lambda and sigma for RBF.
        :return opt_state: -- The final state of optimizer.
        """
        
        self.opt_init = opt_init
        self.opt_update = opt_update
        self.get_params = get_params
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)
        
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        epsilon_M = epsilon * jnp.eye(SM.shape[0])
        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_LH(i, opt_state, SM, epsilon_M, X, y_edited)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                print(grads)
                print()

        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        print(f"Minus log value = {value}, distance_factor = {processed_unit[0]}, kernel_coeff = {processed_unit[1]}")
        
        return loss_array, processed_unit, opt_state
    
    def get_train_PS(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, SM : jnp.ndarray, epsilon : jnp.float64, X : jnp.ndarray, y : jnp.ndarray, prior_coeff : jnp.float64):
        """Train the GP model with the Maximum A Posterior(MAP). (minuslogPS)
        
        Keyword arguments:
        
        :param opt_init: -- The function from optimizers
        :param opt_update: -- The function from optimizers
        :param get_params: -- The function from optimizers
        :param init_params: Params -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the state
        :param SM: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed. (would be multiplied with identity matrix)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        :param prior_coeff: jnp.float64 -- The coefficeint for the prior.
        
        Returns:
        
        :return loss array: -- sign-fliped posterior for the steps.
        :return processed_unit: -- The final state of params, which would be lambda and sigma for RBF.
        :return opt_state: -- The final state of optimizer.
        """
                
        self.opt_init = opt_init
        self.opt_update = opt_update
        self.get_params = get_params
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)
        
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        epsilon_M = epsilon * jnp.eye(SM.shape[0])
        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_PS(i, opt_state, SM, epsilon_M, X, y_edited, prior_coeff)
            loss_array[i] = value
            if i % num_steps_confirm == 0:
                print(i, value)
                print(grads)
                print()

        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        print(f"Minus log value = {value}, distance_factor = {processed_unit[0]}, kernel_coeff = {processed_unit[1]}")
        
        
        return loss_array, processed_unit, opt_state
    
    def get_train_LH_stdfit(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, SM : jnp.ndarray, epsilon : jnp.float64, X : jnp.ndarray, y : jnp.ndarray):
        """Train the GP model with the Loss Function. (minuslogLH_stdfit)
        
        Keyword arguments:
        
        :param opt_init: -- The function from optimizers
        :param opt_update: -- The function from optimizers
        :param get_params: -- The function from optimizers
        :param init_params: Params -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the state
        :param SM: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed. (would be multiplied with identity matrix)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        
        Returns:
        
        :return loss array: -- sign-fliped loss function for the steps.
        :return processed_unit: -- The final state of params, which would be lambda and sigma for RBF.
        :return opt_state: -- The final state of optimizer.
        """
        
        self.opt_init = opt_init
        self.opt_update = opt_update
        self.get_params = get_params
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)
        
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        epsilon_M = epsilon * jnp.eye(SM.shape[0])
        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_LH_stdfit(i, opt_state, SM, epsilon_M, X, y_edited)
            loss_array[i] = value
            if i % num_steps_confirm  == 0:
                print(i, value)
                print(grads)
                print()

        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        print(f"Minus log value = {value}, distance_factor = {processed_unit[0]}, kernel_coeff = {processed_unit[1]}")
        
        return loss_array, processed_unit, opt_state
    
    def get_train_PS_stdfit(self, opt_init, opt_update, get_params, init_params : PyTreeNode, num_steps : jnp.int64, num_steps_confirm : jnp.int64, SM : jnp.ndarray, epsilon : jnp.float64, X : jnp.ndarray, y : jnp.ndarray, prior_coeff : jnp.float64):
        """Train the GP model with the Loss Function. (minuslogPS_stdfit)
        
        Keyword arguments:
        
        :param opt_init: -- The function from optimizers
        :param opt_update: -- The function from optimizers
        :param get_params: -- The function from optimizers
        :param init_params: Params -- The initial hyperparameters for GP
        :param num_steps: jnp.int64 -- How much iteration for optimizing
        :param num_steps_confirm: jnp.int64 -- How much iteration for confirm the state
        :param SM: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed. (would be multiplied with identity matrix)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        :param prior_coeff: jnp.float64 -- The coefficeint for the prior.
        
        Returns:
        
        :return loss array: -- sign-fliped loss function for the steps.
        :return processed_unit: -- The final state of params, which would be lambda and sigma for RBF.
        :return opt_state: -- The final state of optimizer.
        """
                
        self.opt_init = opt_init
        self.opt_update = opt_update
        self.get_params = get_params
        
        loss_array = np.zeros(num_steps+1, np.float64)
        opt_state = self.opt_init(init_params)
        
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        epsilon_M = epsilon * jnp.eye(SM.shape[0])
        for i in range(num_steps + 1):
            value, opt_state, grads = self.get_step_PS_stdfit(i, opt_state, SM, epsilon_M, X, y_edited, prior_coeff)
            loss_array[i] = value
            if i % num_steps_confirm == 0:
                print(i, value)
                print(grads)
                print()
        
        params = self.get_params(opt_state)
        loss_array = jnp.array(loss_array)
        processed_unit = params.process_unit()

        print(f"Minus log value = {value}, distance_factor = {processed_unit[0]}, kernel_coeff = {processed_unit[1]}")
        
        
        return loss_array, processed_unit, opt_state
    
    def SampleGeneratorforDerivative_nD(self, params : PyTreeNode, SM : jnp.ndarray, epsilon : jnp.float64, Xstar : jnp.ndarray, X : jnp.ndarray, y : jnp.ndarray, order : Tuple[Tuple[int,...], ...], rng : jnp.ndarray, num_set : jnp.int32, epsilon_Generator = 1e-6):
        """Generate samples following the GP that trained in nD case
        
        Keyword arguments:
        
        :param params: Params -- The hyperparameters for GP
        :param SM: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed. (would be multiplied with identity matrix)
        :param Xstar: jnp.ndarray -- X of the prediction; shape = (p, n)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        :param order: Tuple[Tuple[int,...], ...] -- derivative information, shape = (number_of_derivatives, n))
        :param rng: jnp.random.PRNGKey -- PRNGkey information
        :param num_set: jnp.int32 -- The number of the samples.
        :param epsilon_Generator: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed for sample-generating process. (would be multiplied with identity matrix)
        
        Returns:
        
        :return f_post: -- samples at Xstar; shape = (p, number_of_derivatives, num_set)
        """
        
        Ks = self.Calc_Ks(params, X)
        epsilon_M = epsilon * jnp.eye(SM.shape[0])
        L = self.Calc_L(Ks, SM, epsilon_M)
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        alpha = self.Calc_alpha(L, y_edited)

        Kstar = self._kernel.kernel_diffX_derivative_2(params, X, Xstar, order)
        Kstars = jnp.squeeze(Kstar)
        v = self.Calc_v(L, Kstars)
        mu_pos = self.Calc_mean(Kstars, alpha)

        tup_Xstar = make_tuple(self._n, Xstar)
        
        add = self._mean_function[0](*tup_Xstar).reshape(Xstar.shape[0])
        for i in range(1, len(order)):
            add = jnp.concatenate((add, self._mean_function[i](*tup_Xstar).reshape(Xstar.shape[0])), axis = 0)
        
        mu_pos += add
        
        orderm = np.zeros((len(order), len(order), self._n + self._n), np.int64)
        for i in range(len(order)):
            for j in range(len(order)):
                for k in range(self._n):
                    orderm[i, j, k] = order[i][k]
                    orderm[i, j, k + self._n] = order[j][k]
        orderm = tuple(map(lambda x: tuple(map(tuple, x)), orderm))
        
        K2star = self._kernel.kernel_sameX_derivative(params, Xstar, orderm)
        K2stars = jnp.squeeze(K2star)
        
        # samples
        L = jnp.linalg.cholesky(K2stars + epsilon_Generator * jnp.eye(Xstar.shape[0] * len(order)) - jnp.dot(v.T, v))
        
        f_post = mu_pos.reshape(-1,1) + jnp.dot(L, random.normal(rng, shape=(Xstar.shape[0] * len(order), num_set)))

        return jnp.reshape(f_post, (Xstar.shape[0], len(order), num_set), order='F')

    #@partial(jit, static_argnames=['self'])
    def get_status(self, params : Params, SM : jnp.ndarray, epsilon : jnp.float64, X : jnp.ndarray, y : jnp.ndarray):
        """The status of the GP model with the likelihood. (minuslogLH)
        
        Keyword arguments:
        
        :param params: Params -- The hyperparameters for GP
        :param SM: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed. (would be multiplied with identity matrix)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        
        Returns:
        
        :return loss: sign-fliped likelihood for the current params
        :return processed_unit: The current state of params, which would be lambda and sigma for RBF.
        :return prior_in: The prior of the model
        :return self._mean_params: The coefficients for bases of the mean function
        :return self._basis_fit: The basis for the mean function
        """
        
        print(f"{self._n}-dimension model")
        
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        epsilon_M = epsilon * jnp.eye(SM.shape[0])
        loss = self.minuslogLH(params, SM, epsilon_M, X, y_edited)
        
        processed_unit = params.process_unit()
        prior_in = self._prior_info.get_prior_status()

        print(f"Minus log value = {loss}, distance_factor = {processed_unit[0]}, kernel_coeff = {processed_unit[1]}")
        print(f"Mean Function Coefficients from 0th degree term : {self._mean_params}")
        print(f"The fitting Basis Degree Information : {self._basis_fit}")
        
        return loss, processed_unit, prior_in, self._mean_params, self._basis_fit
    
    #@partial(jit, static_argnames=['self'])
    def get_status_stdfit(self, params : Params, SM : jnp.ndarray, epsilon : jnp.float64, X : jnp.ndarray, y : jnp.ndarray):
        """The status of the GP model with the loss function. (minuslogLH_stdfit)
        
        Keyword arguments:
        
        :param params: Params -- The hyperparameters for GP
        :param SM: jnp.ndarray -- The covariance matrix of the given dataset; shape = (m, m)
        :param epsilon: jnp.float64 -- The numerical artifact to resolve the nan error in cholesky decomposition when it is needed. (would be multiplied with identity matrix)
        :param X: jnp.ndarray -- X of the dataset; shape = (m, n)
        :param y: jnp.ndarray -- y of the dataset; shape = (m, )
        
        Returns:
        
        :return loss: sign-fliped loss function for the current params
        :return processed_unit: The current state of params, which would be lambda and sigma for RBF.
        :return prior_in: The prior of the model
        :return self._mean_params: The coefficients for bases of the mean function
        :return self._basis_fit: The basis for the mean function
        """
        
        print(f"{self._n}-dimension model")
        
        tup_X = make_tuple(self._n, X)
        y_edited = jnp.array(y - self._mean_function[0](*tup_X).reshape(y.shape))
        epsilon_M = epsilon * jnp.eye(SM.shape[0])
        loss = self.minuslogLH_stdfit(params, SM, epsilon_M, X, y_edited)
        
        processed_unit = params.process_unit()
        prior_in = self._prior_info.get_prior_status()

        print(f"Minus log value = {loss}, distance_factor = {processed_unit[0]}, kernel_coeff = {processed_unit[1]}")
        print(f"Mean Function Coefficients from 0th degree term : {self._mean_params}")
        print(f"The fitting Basis Degree Information : {self._basis_fit}")
        
        return loss, processed_unit, prior_in, self._mean_params, self._basis_fit
    
    def mean_function_expression_nD(self, order : Tuple[Tuple[int,...], ...]):
        """Assigning (predefined) mean function from the basis functions and the coefficients."""
        
        fstring = "0"
        
        for i in range(self._mean_params.shape[0]):
            if self._mean_params[i] == 0:
                continue
            else :
                if i == 0:
                    fstring = f"{self._mean_params[i]}"
                else:
                    fstring += f" + {self._mean_params[i]}"
                
                for j in range(self._n):
                    if self._basis_fit[i, j] != 0.0:
                        fstring += f" * x{j} ** {self._basis_fit[i, j]}"

        def func_0(*tup):
            return tup[0] * 0.0

        temp = []
        
        list_x = []
        for i in range(self._n):
            x = symbols(f"x{i}")
            list_x.append(x)

        for i in range(len(order)):
            eval_s = ""
            for j in range(self._n):
                eval_s += "".join(["Derivative("]*order[i][j])
            eval_s += "fstring"
            for j in range(self._n):
                eval_s += "".join([f", list_x[{j}]).doit()"]*order[i][j])
            temp.append(str(eval(eval_s)))
        
        eval_s = f"x{0}"
        for i in range(1, self._n):
            eval_s += f",x{i}"

        var = symbols(eval_s)
        
        mean_function = []

        for i in range(len(order)):
            #mean_function.append(lambdify(var, temp[i]))
            if temp[i] == '0':
                mean_function.append(func_0)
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
                else:
                    mean_function.append(lambdify(var, temp[i]))
        
        self._mean_function = mean_function
        
        return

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

def load_Prior(filename = 'model', Prior_type = 'Uniform'):
    """Load Priors."""
    if (Prior_type == 'Gaussian'):

        lamb_1 = np.load(f"{filename}_Prior_lamb_mean.npy")
        lamb_2 = np.load(f"{filename}_Prior_lamb_std.npy")
        sigma_1 = np.load(f"{filename}_Prior_sigma_mean.npy")
        sigma_2 = np.load(f"{filename}_Prior_sigma_std.npy")
        alpha_1 = np.load(f"{filename}_Prior_alpha_mean.npy")
        alpha_2 = np.load(f"{filename}_Prior_alpha_std.npy")
        
        return Gaussian_RBF_Prior(lamb_1, lamb_2, sigma_1, sigma_2, alpha_1, alpha_2)

    else:

        lamb_1 = np.load(f"{filename}_Prior_lamb_start.npy")
        lamb_2 = np.load(f"{filename}_Prior_lamb_end.npy")
        sigma_1 = np.load(f"{filename}_Prior_sigma_start.npy")
        sigma_2 = np.load(f"{filename}_Prior_sigma_end.npy")
        alpha_1 = np.load(f"{filename}_Prior_alpha_start.npy")
        alpha_2 = np.load(f"{filename}_Prior_alpha_end.npy")
        
        return Uniform_RBF_Prior(lamb_1, lamb_2, sigma_1, sigma_2, alpha_1, alpha_2)
    
def make_tuple(n, X : jnp.ndarray):
    """Make the dataset as tuple."""
    eval_str = "("
    for i in range(n - 1):
        eval_str += f"X[:, {i}], "
    eval_str += f"X[:, {n - 1}],)"

    return eval(eval_str)

def convert_to_array(params : RBFParams) -> jnp.ndarray:
        
    array = jnp.concatenate((params.loglamb2, params.logsigma2), axis=None)

    return array