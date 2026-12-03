"""Import JAX"""

import jax.numpy as jnp
import jax
from jax import grad, jit, vmap
from jax import config
from jax import tree_util
from abc import ABC, abstractmethod
from functools import cached_property
from dataclasses import dataclass, fields
import numpy as np

from typing import Any, Union, List, Tuple, Dict

def fmt_arr(arr, precision=6):
    arr = jnp.atleast_1d(arr)
    return "[" + ", ".join(f"{float(x):.{precision}g}" for x in arr) + "]"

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
        return tuple(getattr(self, name) for name in self._field_names), self._field_names
    
    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(**dict(zip(aux_data, children)))
    
    @classmethod
    def register(cls):
        tree_util.register_pytree_node_class(cls)

@dataclass(slots=True)
class NoParams(Params):
    """The parameters for FixedNoiseKernel
    
    
    """
    """State instance variables
    
    """
    
    empty: jnp.ndarray
        
    def __init__(self, empty):
        self.empty = empty
        self.__class__._field_names = tuple(f.name for f in fields(self))
    
    def process_unit(self):
        """Print the factors."""
        
        return None
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        return None
    
    def load_Params(self, filename = 'model'):
        """Load the paramter information"""
        return
    
    def print_Params(self):
        print(f"None")
        return

NoParams.register()

@dataclass(slots=True)
class LambdaParams(Params):
    """The parameters for Lambda Kernel (No sigma for RBF Kernel)
    
    
    """
    """State instance variables
    
    variables:
    :var loglamb: jnp.ndarray -- The log of length-scale factor. 
    """
    
    loglamb: jnp.ndarray
        
    def __init__(self, loglamb: jnp.ndarray):
        self.loglamb = loglamb
        self.__class__._field_names = tuple(f.name for f in fields(self))
    
    def process_unit(self):
        """Print the factors."""
        lamb = jnp.exp(self.loglamb)
        
        return lamb
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        np.save(f"{filename}_loglamb.npy", self.loglamb)
        return
    
    def load_Params(self, filename = 'model'):
        """Save the paramter information"""
        self.loglamb = np.load(f"{filename}_loglamb.npy")
        return
    
    def print_Params(self):
        print(f"Length Scale λ = {fmt_arr(jnp.exp(self.loglamb))}")
        return
    
LambdaParams.register()
    
def initialize_LambdaParams(n_value : jnp.int64) -> LambdaParams:
    """Pre-Initialization"""
    
    loglamb = jnp.ones(n_value) * jnp.log(2.0)
    
    return LambdaParams(loglamb)

@dataclass(slots=True)
class WhiteNoiseParams(Params):
    """The parameters for WhiteNoiseKernel
    
    
    """
    """State instance variables
    
    """
    
    lognoise: jnp.ndarray
        
    def __init__(self, lognoise: jnp.ndarray):
        self.lognoise = lognoise
        self.__class__._field_names = tuple(f.name for f in fields(self))
    
    def process_unit(self):
        """Print the factors."""
        noise = jnp.exp(self.lognoise) 
        
        return noise
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        np.save(f"{filename}_lognoise.npy", self.lognoise)
        return
    
    def load_Params(self, filename = 'model'):
        """Save the paramter information"""
        self.lognoise = np.load(f"{filename}_lognoise.npy")
        return
    
    def print_Params(self):
        print(f"White Noise σ = {fmt_arr(jnp.exp(self.lognoise))}")
        return

WhiteNoiseParams.register()

@dataclass(slots=True)
class MaternParams(Params):
    """The parameters for Matern Kernel
    
    
    """
    """State instance variables
    
    variables:
    :var loglamb: jnp.ndarray -- The log of length-scale factor. 
    :var logsigma: jnp.float64 -- The log of variance-scale factor. 
    """
    
    loglamb: jnp.ndarray
    logsigma: jnp.float64
        
    def __init__(self, loglamb: jnp.ndarray, logsigma: jnp.float64):
        self.loglamb = loglamb
        self.logsigma = logsigma
        self.__class__._field_names = tuple(f.name for f in fields(self))
    
    def process_unit(self):
        """Print the factors."""
        lamb = jnp.exp(self.loglamb)
        sigma = jnp.exp(self.logsigma)    
        
        return lamb, sigma
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        np.save(f"{filename}_loglamb.npy", self.loglamb)
        np.save(f"{filename}_logsigma.npy", self.logsigma)
        return
    
    def load_Params(self, filename = 'model'):
        """Save the paramter information"""
        self.loglamb = np.load(f"{filename}_loglamb.npy")
        self.logsigma = np.load(f"{filename}_logsigma.npy")
        return
    
    def print_Params(self):
        print(f"Length Scale λ = {fmt_arr(jnp.exp(self.loglamb))}, Signal Variance σ = {fmt_arr(jnp.exp(self.logsigma))}")
        return
    
MaternParams.register()

def initialize_MaternParams(n_value : jnp.int64) -> MaternParams:
    """Pre-Initialization"""
    
    loglamb = jnp.ones(n_value) * jnp.log(2.0)
    logsigma = jnp.ones(1) * jnp.log(2.0)
    
    return MaternParams(loglamb, logsigma)

@dataclass(slots=True)
class RBFParams(Params):
    """The parameters for RBF Kernel
    
    
    """
    """State instance variables
    
    variables:
    :var loglamb: jnp.ndarray -- The log of length-scale factor. 
    :var logsigma: jnp.ndarray -- The log of variance-scale factor. 
    """
    
    loglamb: jnp.ndarray
    logsigma: jnp.float64
        
    def __init__(self, loglamb: jnp.ndarray, logsigma: jnp.float64):
        self.loglamb = loglamb
        self.logsigma = logsigma
        self.__class__._field_names = tuple(f.name for f in fields(self))
    
    def process_unit(self):
        """Print the factors."""
        lamb = jnp.exp(self.loglamb)
        sigma = jnp.exp(self.logsigma)    
        
        return lamb, sigma
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        np.save(f"{filename}_loglamb.npy", self.loglamb)
        np.save(f"{filename}_logsigma.npy", self.logsigma)
        return
    
    def load_Params(self, filename = 'model'):
        """Save the paramter information"""
        self.loglamb = np.load(f"{filename}_loglamb.npy")
        self.logsigma = np.load(f"{filename}_logsigma.npy")
        return
    
    def print_Params(self):
        print(f"Length Scale λ = {fmt_arr(jnp.exp(self.loglamb))}, Signal Variance σ = {fmt_arr(jnp.exp(self.logsigma))}")
        return
    
RBFParams.register()

def initialize_RBFParams(n_value : jnp.int64) -> RBFParams:
    """Pre-Initialization"""
    
    loglamb = jnp.ones(n_value) * jnp.log(2.0)
    logsigma = jnp.ones(1) * jnp.log(2.0)
    
    return RBFParams(loglamb, logsigma)

@dataclass(slots=True)
class RQParams(Params):
    """The parameters for Rational Quadratic Kernel
    
    
    """
    """State instance variables
    
    variables:
    :var loglamb: jnp.ndarray -- The log of length-scale factor. 
    :var logsigma: jnp.ndarray -- The log of variance-scale factor. 
    :var logalpha: jnp.ndarray -- The log of other factor.
    """
    
    loglamb: jnp.ndarray
    logsigma: jnp.float64
    logalpha: jnp.float64
        
    def __init__(self, loglamb: jnp.ndarray, logsigma: jnp.float64, logalpha: jnp.float64):
        self.loglamb = loglamb
        self.logsigma = logsigma
        self.logalpha = logalpha
        self.__class__._field_names = tuple(f.name for f in fields(self))
    
    def process_unit(self):
        """Print the factors."""
        lamb = jnp.exp(self.loglamb)
        sigma = jnp.exp(self.logsigma)
        alpha = jnp.exp(self.logalpha)
        
        return lamb, sigma, alpha
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        np.save(f"{filename}_loglamb.npy", self.loglamb)
        np.save(f"{filename}_logsigma.npy", self.logsigma)
        np.save(f"{filename}_logalpha.npy", self.logalpha)
        
        return
    
    def load_Params(self, filename = 'model'):
        """Save the paramter information"""
        self.loglamb = np.load(f"{filename}_loglamb.npy")
        self.logsigma = np.load(f"{filename}_logsigma.npy")
        self.logalpha = np.load(f"{filename}_logalpha.npy")
        return
    
    def print_Params(self):
        print(f"Length Scale λ = {fmt_arr(jnp.exp(self.loglamb))}, Signal Variance σ = {fmt_arr(jnp.exp(self.logsigma))}, Shape Parameter α = {fmt_arr(jnp.exp(self.logalpha))}")
        return
    
RQParams.register()

def initialize_RQParams(n_value : jnp.int64) -> RQParams:
    """Pre-Initialization"""
    
    loglamb = jnp.ones(n_value) * jnp.log(2.0)
    logsigma = jnp.ones(1) * jnp.log(2.0)
    logalpha = jnp.ones(1) * jnp.log(2.0)
    
    return RQParams(loglamb, logsigma, logalpha)

@dataclass(slots=True)
class PolyParams(Params):
    """The parameters for Poly Kernel (Only one order(y=x^n), If you want to implement more general polynomial kernel, you can use multi_Kernel_Params(multi_sum_Kernel) with multiple PolyParams with different orders.)
    
    
    """
    """State instance variables
    
    variables:
    :var logcoeff: jnp.ndarray -- The log of coefficient factor.
    """
    
    logcoeff: jnp.float64
        
    def __init__(self, logcoeff: jnp.float64):
        self.logcoeff = logcoeff
        self.__class__._field_names = tuple(f.name for f in fields(self))
    
    def process_unit(self):
        """Print the factors."""
        coeff = jnp.exp(self.logcoeff)    
        
        return coeff
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        np.save(f"{filename}_logcoeff.npy", self.logcoeff)
        return
    
    def load_Params(self, filename = 'model'):
        """Save the paramter information"""
        self.logcoeff = np.load(f"{filename}_logcoeff.npy")
        return
    
    def print_Params(self):
        print(f"Coeff σ = {fmt_arr(jnp.exp(self.logcoeff))}")
        return
    
PolyParams.register()

def initialize_PolyParams(n_value : jnp.int64) -> PolyParams:
    """Pre-Initialization"""
    
    logcoeff = jnp.ones(n_value) * jnp.log(2.0)
    
    return PolyParams(logcoeff)

@dataclass(slots=True)
class PolyFeatureParams(Params):
    """Parameters for k_g(x, x') = g(x) * g(x').

    coeffs[j] is the signed coefficient of x**j,
    including coeffs[0] for the constant term.
    """

    coeffs: jnp.ndarray

    def __init__(self, coeffs: jnp.ndarray):
        self.coeffs = coeffs
        self.__class__._field_names = tuple(f.name for f in fields(self))

    def process_unit(self):
        """Return the polynomial coefficients."""
        return self.coeffs

    def save_Params(self, filename="model"):
        """Save the polynomial coefficients."""
        np.save(f"{filename}_coeffs.npy", np.asarray(self.coeffs))

    def load_Params(self, filename="model"):
        """Load the polynomial coefficients."""
        self.coeffs = jnp.asarray(np.load(f"{filename}_coeffs.npy", allow_pickle=False))

    def print_Params(self):
        print(f"Polynomial coefficients [a_0, ..., a_p] = {fmt_arr(self.coeffs)}")

PolyFeatureParams.register()

def initialize_PolyFeatureParams(
    order: int = 2,
) -> PolyFeatureParams:
    """Initialize with g(delta) = 1."""
    if order < 0:
        raise ValueError("order must be non-negative.")

    coeffs = jnp.zeros(order + 1, dtype=jnp.float64)
    coeffs = coeffs.at[0].set(1.0)

    return PolyFeatureParams(coeffs)

@dataclass(slots=True)
class Trainable_multi_Kernel_Params(PyTreeNode):
    """The parameters for trainable multi Kernel (For Deviation Kernel, and for training. After training, it can be converted to multi_Kernel_Params, especially sum of the kernels with constant weights.)
    
    
    """
    
    """State instance variables
    
    variables:
    :var params_list: List[Union['Params', 'multi_Kernel_Params']] -- List of the Params in multi_Params
    """
    params_list: List[Union['Params', 'multi_Kernel_Params']]
    coeff_list: jnp.ndarray
    _field_names = None
        
    def __init__(self, params_list: List[Union['Params', 'multi_Kernel_Params']], coeff_list: jnp.array):
        self.params_list = params_list
        self.coeff_list = coeff_list
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    def process_unit(self):
        """Print the factors."""
        tup_list = []
        for i in range(len(self.params_list)):
            tup_list.append(self.params_list[i].process_unit())
            
        return tup_list, jnp.exp(self.coeff_list)
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        for i in range(len(self.params_list)):
            self.params_list[i].save_Params(filename + f"_{i}th")
        
        np.save(f"{filename}_coeff_list.npy", self.coeff_list)
        return
    
    def load_Params(self, filename = 'model'):
        """Save the paramter information"""
        for i in range(len(self.params_list)):
            self.params_list[i].load_Params(filename + f"_{i}th")
        self.coeff_list = np.load(f"{filename}_coeff_list.npy")
        return
    
    def print_Params(self):
        for i in range(len(self.params_list)):
            print(f"{i}th Kernel")
            self.params_list[i].print_Params()
        print(f"Coefficients for Kernels = {fmt_arr(self.coeff_list)}")
        return

    def tree_flatten(self):
        return tuple(getattr(self, name) for name in self._field_names), self._field_names
    
    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(**dict(zip(aux_data, children)))

Trainable_multi_Kernel_Params.register()

@dataclass(slots=True)
class Trainable_dimension_specific_2D_polynomial_covariance_kernel_Params(PyTreeNode):
    """Only the trainable correlation-kernel parameters, in r_q order."""

    params_list: List[Union['Params', 'multi_Kernel_Params']]
    _field_names = None

    def __init__(self, params_list):
        self.params_list = list(params_list)
        self.__class__._field_names = tuple(f.name for f in fields(self))

    def process_unit(self):
        """Return the physical parameters for each correlation kernel."""
        return [params.process_unit() for params in self.params_list]

    def save_Params(self, filename='model'):
        """Save the trainable correlation-kernel parameters."""
        for i in range(len(self.params_list)):
            self.params_list[i].save_Params(filename + f"_{i}th")
        return

    def load_Params(self, filename='model'):
        """Load the trainable correlation-kernel parameters."""
        for i in range(len(self.params_list)):
            self.params_list[i].load_Params(filename + f"_{i}th")
        return

    def print_Params(self):
        for i in range(len(self.params_list)):
            print(f"{i}th Correlation Kernel")
            self.params_list[i].print_Params()
        return

    def tree_flatten(self):
        return tuple(getattr(self, name) for name in self._field_names), self._field_names

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(**dict(zip(aux_data, children)))

Trainable_dimension_specific_2D_polynomial_covariance_kernel_Params.register()

@dataclass(slots=True)
class multi_Kernel_Params(PyTreeNode):
    """The parameters for multi Kernel (sum or product of kernels)
    
    
    """
    
    """State instance variables
    
    variables:
    :var params_list: List[Union['Params', 'multi_Kernel_Params']] -- List of the Params in multi_Params
    """
    params_list: List[Union['Params', 'multi_Kernel_Params']]
    _field_names = None
        
    def __init__(self, params_list: List[Union['Params', 'multi_Kernel_Params']]):
        self.params_list = params_list
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    def process_unit(self):
        """Print the factors."""
        tup_list = []
        for i in range(len(self.params_list)):
            tup_list.append(self.params_list[i].process_unit())
            
        return tup_list
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        for i in range(len(self.params_list)):
            self.params_list[i].save_Params(filename + f"_{i}th")
            
        return
    
    def load_Params(self, filename = 'model'):
        """Save the paramter information"""
        for i in range(len(self.params_list)):
            self.params_list[i].load_Params(filename + f"_{i}th")
            
        return
    
    def print_Params(self):
        for i in range(len(self.params_list)):
            print(f"{i}th Kernel")
            self.params_list[i].print_Params()
        return

    def tree_flatten(self):
        return tuple(getattr(self, name) for name in self._field_names), self._field_names
    
    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(**dict(zip(aux_data, children)))

multi_Kernel_Params.register()

@dataclass(slots=True)
class multi_CS_Params(PyTreeNode):
    """The parameters for multi CS Kernel
    
    
    """
    
    """State instance variables
    
    variables:
    :var params_list: List[Union['Params', 'multi_Kernel_Params'] -- List of the Params in multi_Params
    """
    params_list: List[Union['Params', 'multi_Kernel_Params']]
    _field_names = None
        
    def __init__(self, params_list: List[Union['Params', 'multi_Kernel_Params']]):
        self.params_list = params_list
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    def process_unit(self):
        """Print the factors."""
        tup_list = []
        for i in range(len(self.params_list)):
            tup_list.append(self.params_list[i].process_unit())
            
        return tup_list
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        for i in range(len(self.params_list)):
            self.params_list[i].save_Params(filename + f"_{i}th")
            
        return
    
    def load_Params(self, filename = 'model'):
        """Save the paramter information"""
        for i in range(len(self.params_list)):
            self.params_list[i].load_Params(filename + f"_{i}th")
            
        return
    
    def print_Params(self):
        for i in range(len(self.params_list)):
            print(f"{i}th Kernel")
            self.params_list[i].print_Params()
        return

    def tree_flatten(self):
        return tuple(getattr(self, name) for name in self._field_names), self._field_names
    
    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(**dict(zip(aux_data, children)))

multi_CS_Params.register()

@dataclass(slots=True)
class multi_CS_flexible_Params(PyTreeNode):
    """The parameters for multi CS flexible Kernel
    
    
    """
    
    """State instance variables
    
    variables:
    :var params_list: List[Union['Params', 'multi_Kernel_Params']] -- List of the Params in multi_Params
    :var cent_points_list: jnp.ndarray -- The array of center points for the kernels.
    :var weight_list: jnp.ndarray -- The array of weights for the kernels.
    :var smearing_list: jnp.ndarray -- The array of smearing factors for the kernels.
    """
    params_list: List[Union['Params', 'multi_Kernel_Params']]
    cent_points_list: jnp.ndarray
    weight_list: jnp.ndarray
    smearing_list: jnp.ndarray

    _field_names = None
        
    def __init__(self, params_list: List[Union['Params', 'multi_Kernel_Params']], cent_points_list: jnp.ndarray, weight_list: jnp.ndarray, smearing_list: jnp.ndarray):
        self.params_list = params_list
        self.cent_points_list = cent_points_list
        self.weight_list = weight_list
        self.smearing_list = smearing_list
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    def process_unit(self):
        """Print the factors."""
        tup_list = []
        for i in range(len(self.params_list)):
            tup_list.append(self.params_list[i].process_unit())
        
        return tup_list, self.cent_points_list, jnp.exp(self.weight_list), jnp.exp(self.smearing_list)
    
    def save_Params(self, filename = 'model'):
        """Save the paramter information"""
        for i in range(len(self.params_list)):
            self.params_list[i].save_Params(filename + f"_{i}th")
        np.save(f"{filename}_cent_points_list.npy", self.cent_points_list)
        np.save(f"{filename}_weight_list.npy", self.weight_list)
        np.save(f"{filename}_smearing_list.npy", self.smearing_list)

        return
    
    def load_Params(self, filename = 'model'):
        """Save the paramter information"""
        for i in range(len(self.params_list)):
            self.params_list[i].load_Params(filename + f"_{i}th")
        self.cent_points_list = np.load(f"{filename}_cent_points_list.npy")
        self.weight_list = np.load(f"{filename}_weight_list.npy")
        self.smearing_list = np.load(f"{filename}_smearing_list.npy")

        return
    
    def print_Params(self):
        print(f"Center Points for Kernels = {fmt_arr(self.cent_points_list)}")
        print(f"Weight for Kernels = {fmt_arr(jnp.exp(self.weight_list))}")
        print(f"Smearings for Kernels = {fmt_arr(jnp.exp(self.smearing_list))}")

        for i in range(len(self.params_list)):
            print(f"{i}th Kernel")
            self.params_list[i].print_Params()
        return

    def tree_flatten(self):
        return tuple(getattr(self, name) for name in self._field_names), self._field_names
    
    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(**dict(zip(aux_data, children)))

multi_CS_flexible_Params.register()

CLASS_MAP = {
    "NoParams": NoParams,
    "LambdaParams": LambdaParams,
    "WhiteNoiseParams": WhiteNoiseParams,
    "MaternParams": MaternParams,
    "RBFParams": RBFParams,
    "RQParams": RQParams,
    "PolyParams": PolyParams,
    "PolyFeatureParams": PolyFeatureParams,
    "Trainable_multi_Kernel_Params": Trainable_multi_Kernel_Params,
    "Trainable_dimension_specific_2D_polynomial_covariance_kernel_Params": Trainable_dimension_specific_2D_polynomial_covariance_kernel_Params,
    "multi_Kernel_Params": multi_Kernel_Params,
    "multi_CS_Params": multi_CS_Params,
    "multi_CS_flexible_Params": multi_CS_flexible_Params
}

@jit
def restore_params(flat_array: jnp.ndarray, ex_params: Params):
    """When the information(flat_array) for the specific type of params(ex_params) is available, restore the params from the flat array."""    
    leaves, treedef = tree_util.tree_flatten(ex_params)

    sizes = [leaf.size if isinstance(leaf, (np.ndarray, jnp.ndarray)) else 1 for leaf in leaves]
    indices = np.cumsum([0] + sizes)

    new_leaves = []
    for i, orig_leaf in enumerate(leaves):
        start, end = indices[i], indices[i + 1]
        segment = flat_array[start:end]

        if isinstance(orig_leaf, (np.ndarray, jnp.ndarray)):
            new_leaves.append(segment.reshape(orig_leaf.shape))
        elif isinstance(orig_leaf, (float, int)):
            new_leaves.append(segment.item())
        else:
            raise TypeError(f"Unsupported leaf type: {type(orig_leaf)}")

    return tree_util.tree_unflatten(treedef, new_leaves)

def load_LambdaParams(filename = 'model'):
    """Load the saved paramters"""
    loglamb = np.load(f"{filename}_loglamb.npy")

    return LambdaParams(loglamb)

def load_MaternParams(filename = 'model'):
    """Load the saved paramters"""
    loglamb = np.load(f"{filename}_loglamb.npy")
    logsigma = np.load(f"{filename}_logsigma.npy")

    return MaternParams(loglamb, logsigma)

def load_RBFParams(filename = 'model'):
    """Load the saved paramters"""
    loglamb = np.load(f"{filename}_loglamb.npy")
    logsigma = np.load(f"{filename}_logsigma.npy")

    return RBFParams(loglamb, logsigma)

def load_RQParams(filename = 'model'):
    """Load the saved paramters"""
    loglamb = np.load(f"{filename}_loglamb.npy")
    logsigma = np.load(f"{filename}_logsigma.npy")
    logalpha = np.load(f"{filename}_logalpha.npy")

    return RQParams(loglamb, logsigma, logalpha)

def load_PolyParams(filename = 'model'):
    """Load the saved paramters"""
    logcoeff = np.load(f"{filename}_logcoeff.npy")

    return PolyParams(logcoeff)

def load_multi_Kernel_Params(n_Kernel, filename = 'model'):
    """Load the saved paramters"""
    params_list = []
    
    for i in range(n_Kernel):
        filename_temp = filename + f"_{i}th"
        loglamb = np.load(f"{filename_temp}_loglamb.npy")
        logsigma = np.load(f"{filename_temp}_logsigma.npy")
    
        params_list.append(RBFParams(loglamb, logsigma))

    return multi_Kernel_Params(params_list)

def load_multi_Kernel_FixedNoise_Params(n_Kernel, filename = 'model'):
    """Load the saved paramters"""
    params_list = []
    
    for i in range(n_Kernel - 1):
        filename_temp = filename + f"_{i}th"
        loglamb = np.load(f"{filename_temp}_loglamb.npy")
        logsigma = np.load(f"{filename_temp}_logsigma.npy")
    
        params_list.append(RBFParams(loglamb, logsigma))
        
    params_list.append(NoParams(None))

    return multi_Kernel_Params(params_list)