# GPDiff

Welcome to Github repository for GPDiff.

<p><img align="right" width="480" src="./figures/GPDiff_logo_white.png">

## <p style="text-align: center"> Implementation of Gaussian Process Regression(GPR) with JAX <p>

## About

GPDiff is a new package to help to train GP on the data with correlated errors, and getting arbitrary derivative information from the trained GP.
    
## <h1 style="text-align: right"> Author : Yoon Gyu Lee<br>Department of Physics and Astronomy<br><br>Supervisor : Prof. Christian Drischler<br><br>Collaborators : Dr. Jane Kim, Dr. Tianqi Zhao, Dr. Michael John Grosskopf<h1>
    
## Features
    
Training GP (Optimizing hyperparameters of GP) with correlated errors
Getting arbitrary derivative information from the Kernel
Checking the distribution of the hyperparameters with MCMC routines

Automatic Differentiation from JAX was used for the optimization and kernel differentiations.
    
## Documentation
    
See GPDiff's docs webpage [here](https://cuh113.github.io/GPDiff/).
    
## Prerequisites
    
Confirming python version.

    !python3 -V

JAX Installation (https://github.com/google/jax#installation)

In ubuntu environment,

<span style = "color:blue"> For cpu version, <span>

Installing Commands

    pip install --upgrade pip
    pip install --upgrade jax

<span style = "color:blue"> For gpu version, <span>

prerequisite = "NVIDIA Driver, CUDA >= 12.1, cuDNN >= 9.1, &lt; 10.0"

Installing Commands

For easier installation,
    
    pip install --upgrade pip
    pip install --upgrade "jax[cuda12]"
    
, or if you preinstalled copy of NVIDIA CUDA and cuDNN,
    
    pip install --upgrade pip
    pip install --upgrade "jax[cuda12_local]"

Check the installed version of CUDA version,

    !nvcc --version

and cuDNN version,
    
    !cat /usr/local/cuda/include/cudnn_version.h | grep CUDNN_MAJOR -A 2

## Installation

### 1. Environment Setup

	python3 -m venv env
	source env/bin/activate
	pip install --upgrade pip
	pip install numpy scipy emcee matplotlib jax jaxlib optax jupyter sympy tqdm pybind11 setuptool
	python3 -m pip install -r requirements.txt # alternatively

### 2. JAX Installation

Confirming python version.


	!python3 -V

CPU Version:

	pip install --upgrade pip
	pip install --upgrade jax

GPU Version (CUDA 12):

	pip install --upgrade pip
	pip install --upgrade "jax[cuda12]"

, or if you have local CUDA/cuDNN:

	pip install --upgrade pip
	pip install --upgrade "jax[cuda12_local]"

### 3. Building Custom C++ Extensions (Essential)

This project uses C++ extensions for high-performance Bessel function calculations. You must build these locally to match your specific Python version and Linux environment.

Ensure source/kv_cpu.cc, source/kv_pybind.cc, and setup.py are in the project root directory.

Run the following command:

	python setup_ffi.py build_ext --inplace
	
This creates a .so file (e.g., kv_ffi.cpython-3XX-x86_64-linux-gnu.so).

Note: If you switch Python versions (e.g., 3.10 to 3.11), you must delete the .so file and rebuild.

### 4. Installing GPDiff Package

	python3 -m pip install dist/gpdiff-1.0.0-py3-none-any.whl

## Optional: Register kernel for Jupyter

	python3 -m ipykernel install --user --name=GPDiff --display-name "Python (GPDiff-env)"

## References

https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-major-component-versions__table-cuda-toolkit-driver-versions

https://developer.nvidia.com/cuda-toolkit-archive

https://developer.nvidia.com/rdp/cudnn-archive (Need NVIDIA Developer Account to download)

https://docs.nvidia.com/deeplearning/cudnn/install-guide/index.html

## Citing GPDIff
    
If you have benefited from GPDiff, please cite our software using the following format:
    
    
and our explanatory paper:
    
    
## Contact
    
To contact the GPDiff team, please send e-mail to cuh113@gmail.com or yl518521@ohio.edu