"""Import JAX"""

import numpy as np
import jax.numpy as jnp
import jax
from jax import tree_util
from jax import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from jax import config
from jax import jit

from typing import Any, Union, List, Tuple, Dict

"""For 64 bit calculation"""

config.update("jax_enable_x64", True)

"""Import NamedTuple"""

from typing import NamedTuple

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
        
class Prior_Info(PyTreeNode):
    """The parameters for the prior and the calculation of probability for each type of prior
    
    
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

@dataclass(slots=True)
class Gaussian_Prior(Prior_Info):
    """The Gaussian Prior for the Kernel
    
    
    """
    """State instance variables
    
    variables:
    
    :var loc: jnp.float64 -- The mean value for the factor. 
    :var scale: jnp.float64 -- The standard deviation value for the factor. 
    """
    
    loc: jnp.float64
    scale: jnp.float64
    
    def __init__(self, loc: jnp.float64, scale: jnp.float64):
        self.loc = loc
        self.scale = scale
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    @jit
    def Prior_Possibility(self, value : jnp.float64) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""
        const = 1.0 / jnp.sqrt(2.0 * jnp.pi)

        p = const * 1.0 / self.scale * jnp.exp(- 0.5 * (value - self.loc) * (value - self.loc) / (self.scale * self.scale))
        
        return p
    
    def Prior_Gen(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""
        
        return random.normal(key, shape) * self.scale + self.loc

@dataclass(slots=True)
class Uniform_Prior(Prior_Info):
    """The Uniform Prior for the Kernel
    
    This class defines a uniform prior with soft boundaries using a softplus penalty.
    """
    """
    
    State instance variables:
    
    :var start: jnp.float64 -- The start (minimum) value for the factor. 
    :var end: jnp.float64 -- The end (maximum) value for the factor.
    :var sharp: jnp.float64 -- The sharpness parameter for the softplus boundary penalty.
    :var power: jnp.float64 -- The exponent applied to the boundary penalty.
    :var margin: jnp.float64 -- The inner margin applied to the start and end boundaries.
    :var scale: jnp.float64 -- The scaling factor for the overall penalty before exponential.
    """
    
    start: jnp.float64
    end: jnp.float64
    sharp: jnp.float64
    power: jnp.float64
    margin: jnp.float64
    scale: jnp.float64
        
    def __init__(self, start: jnp.float64, end: jnp.float64, sharp: jnp.float64 = 100.0, power: jnp.float64 = 2.0, margin: jnp.float64 = 0.0, scale: jnp.float64 = 1.0):
        self.start = start
        self.end = end
        self.sharp = sharp
        self.power = power
        self.margin = margin
        self.scale = scale
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    @jit
    def Prior_Possibility(self, value : jnp.float64) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""

        a = self.start + self.margin
        b = self.end   - self.margin
        k = self.sharp

        left  = jax.nn.softplus(k * (a - value))
        right = jax.nn.softplus(k * (value - b))

        pen = jnp.power(left, self.power) + jnp.power(right, self.power)
        return jnp.exp(- self.scale * jnp.sum(pen))
    
    def Prior_Gen(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""
        
        return random.uniform(key, shape=shape, minval=self.start, maxval=self.end)
    
@dataclass(slots=True)
class Flat_Prior(Prior_Info):
    """The Flat Prior for the Kernel
    
    
    """
    """State instance variables
    
    variables:
    """
    
    def __init__(self):
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    @jit
    def Prior_Possibility(self, value : jnp.float64) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""
        
        return 1.0

    def Prior_Gen(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""
        
        return random.uniform(key, shape=shape, minval=-1e10, maxval=1e10)
    
@dataclass(slots=True)
class Half_Flat_Prior(Prior_Info):
    """The Half(Positive) Flat Prior for the Kernel
    
    
    """
    """State instance variables
    
    variables:
    """
    
    def __init__(self):
        self.__class__._field_names = tuple(f.name for f in fields(self))
        
    @jit
    def Prior_Possibility(self, value : jnp.float64) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""
        
        return value >= 0
    
    def Prior_Gen(self, key: jax.random.PRNGKey, shape : Union[int, Tuple[int, ...]] = ()) -> jnp.float64:
        """Calculate the probability of the parameters for given prior information"""
        
        return random.uniform(key, shape=shape, minval=0.0, maxval=1e10)

Gaussian_Prior.register()
Uniform_Prior.register()
Flat_Prior.register()
Half_Flat_Prior.register()