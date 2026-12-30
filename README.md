# GPDiff: Gaussian process framework for constraining the nuclear equation of state from microscopic calculations with correlated uncertainties
 
<p><img align="right" width="320" src="./RBF_kernel/figures/GPDiff_logo_white.png">
This repository accompanies our paper "Gaussian process framework for constraining the nuclear equation of state from microscopic calculations with correlated uncertainties" by Lee, Kim, Zhao, and Drischler, <a href="https://doi.org/10.1103/zrv1-zb5b">Phys. Rev. C <b>114</b>, 064322 (2026)</a>, <a href="https://arxiv.org/abs/2608.09678">arXiv:2608.09678</a>. It contains all the software to reproduce (and extend) our results. This repository also includes documentation for `GPDiff`, our JAX-based Gaussian process (GP) library for uncertainty quantification of the equation of state (EOS).
 
`GPDiff` is a Python package containing an efficient implementation of GP regression with Google JAX. It was designed to train GPs on correlated EOS data and to obtain arbitrary derivative information from the trained GP.
 
**Important Notice on Python Compatibility**
We verified that the package runs stably on Python 3.10 and 3.11, so we highly recommend using only these two versions.
 
**Features:**
    
* Training GPs (optimizing the GP hyperparameters) with correlated errors
* Obtaining arbitrary derivative information from the kernel
* Automatic differentiation with JAX, used for optimization and kernel differentiation
* Checking the distribution of the hyperparameters with MCMC routines
 
**Overview:**
For each kernel, a separate document provides the code execution sequence and detailed descriptions of each notebook (including which figures in the paper they produce). Please refer to:
 
* **[RBF_kernel/Code_Run_Sequence.md](./RBF_kernel/Code_Run_Sequence.md)**
* **[CS_3_PNM_SNM_kernel/Code_Run_Sequence.md](./CS_3_PNM_SNM_kernel/Code_Run_Sequence.md)**
 
See GPDiff's [docs webpage](https://cuh113.github.io/GPDiff/) for the documentation.
    
## Prerequisites
    
Check your Python version:
 
    python3 -V
 
JAX installation (https://github.com/google/jax#installation)
 
On Ubuntu:
 
For the CPU version, run:
 
    pip install --upgrade pip
    pip install "jax==0.6.2" "jaxlib==0.6.2"
 
For the GPU version, the prerequisites are: NVIDIA driver, CUDA >= 12.1, and cuDNN >= 9.1, &lt; 10.0.
 
For easier installation, run:
    
	pip install --upgrade pip
    pip install "jax[cuda12]==0.6.2"
    
Or, if you have a preinstalled copy of NVIDIA CUDA and cuDNN:
    
	pip install --upgrade pip
    pip install "jax[cuda12_local]==0.6.2"
 
Check the installed CUDA version:
 
    nvcc --version
 
and the cuDNN version:
    
    cat /usr/local/cuda/include/cudnn_version.h | grep CUDNN_MAJOR -A 2
 
## Installation
 
### 1. Environment Setup
 
	python3 -m venv env
	source env/bin/activate
	pip install --upgrade pip
	pip install numpy==1.26.4 scipy==1.15.3 emcee==3.1.4 matplotlib==3.7.1 jax==0.6.2 jaxlib==0.6.2 optax==0.2.8 jupyter==1.0.0 sympy==1.9 tqdm==4.64.1 pybind11==3.0.1 setuptools==68.2.2
	python3 -m pip install -r requirements.txt # alternatively
    
For LaTeX support in Matplotlib on Ubuntu:
 
    sudo apt-get update
    sudo apt-get install texlive-full
    sudo apt-get install dvipng ghostscript cm-super
 
On macOS, install either BasicTeX or MacTeX, plus Ghostscript:
 
    brew install --cask basictex # lighter installation
    brew install --cask mactex # heavier installation
    brew install ghostscript
 
### 2. JAX Installation
 
Check your Python version:
 
	python3 -V
 
CPU version:
 
	pip install --upgrade pip
    pip install "jax==0.6.2" "jaxlib==0.6.2"
 
GPU version (CUDA 12):
 
	pip install --upgrade pip
    pip install "jax[cuda12]==0.6.2"
 
Or, if you have local CUDA/cuDNN:
 
	pip install --upgrade pip
    pip install "jax[cuda12_local]==0.6.2"
 
### 3. Building Custom C++ Extensions (Essential)
 
This project uses C++ extensions for high-performance Bessel function calculations. You must build these locally to match your specific Python version and operating system.
 
If you are compiling on macOS, you need the Boost library for the math functions. Install it before building:
    
    brew install boost
    export CFLAGS="-I/opt/homebrew/opt/boost/include"
    export CXXFLAGS="-I/opt/homebrew/opt/boost/include"
    export LDFLAGS="-L/opt/homebrew/opt/boost/lib"
 
(Note: Ubuntu/Linux users with the standard gcc can skip this step because the standard `<cmath>` is used.)
 
Run the following commands from the project root directory, which should contain `source/kv_cpu.cc`, `source/kv_pybind.cc`, and `setup_ffi.py`.
 
Build the extension:
 
	python setup_ffi.py build_ext --inplace
 
If the build fails or you have globally overridden your default C/C++ compilers in your environment, force the build to use the default Apple Clang compiler to ensure compatibility with JAX:
 
    CC=/usr/bin/clang CXX=/usr/bin/clang++ python setup_ffi.py build_ext --inplace
	
This creates a .so file (e.g., kv_ffi.cpython-3XX-x86_64-linux-gnu.so).
 
Note: If you switch Python versions (e.g., 3.10 to 3.11), you can delete the other .so file and rebuild.
 
### 4. Installing the GPDiff Package
 
	python3 -m pip install dist/gpdiff-1.0.0-py3-none-any.whl
 
## Optional: Register the Kernel for Jupyter
 
	python3 -m ipykernel install --user --name=GPDiff --display-name "Python (GPDiff-env)"
 
## Helpful technical references
 
* https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-major-component-versions__table-cuda-toolkit-driver-versions
* https://developer.nvidia.com/cuda-toolkit-archive
* https://developer.nvidia.com/rdp/cudnn-archive (Need NVIDIA Developer Account to download)
* https://docs.nvidia.com/deeplearning/cudnn/install-guide/index.html
 
## Citing GPDiff
    
If you use `GPDiff` in your research, please consider citing our paper:
    
```bibtex
@article{Lee:2026pci,
    author = "Lee, Y. G. and Kim, J. and Zhao, T. and Drischler, C.",
    title = "{Gaussian process framework for constraining the nuclear equation of state from microscopic calculations with correlated uncertainties}",
    eprint = "2608.09678",
    archivePrefix = "arXiv",
    primaryClass = "nucl-th",
    reportNumber = "N3AS-26-017, INT-PUB-26-029",
    doi = "10.1103/zrv1-zb5b",
    journal = "Phys. Rev. C",
    volume = "114",
    number = "6",
    pages = "064322",
    year = "2026"
}
```    
    
## Contact
 
To report an issue, please use GitHub's issue tracker. For all other inquiries, please contact:
 
Yoon Gyu Lee    
Email: <yl518521@ohio.edu>   
Ohio University   
 
Christian Drischler  
Email: <drischler@ohio.edu>   
Ohio University  
 
## Acknowledgments
 
This work was supported by the NSF (PHY-2339043 and 2020275) and by the U.S. Department of Energy, Office of Science, Office of Nuclear Physics (DE-AC02-06CH11357, DE-SC0013617, and DE-SC0026198), including the FRIB Theory Alliance, the STREAMLINE 2 Collaboration, and the DOE Early Career Research Program. See the paper for details. We also thank the N3AS collaboration for its encouragement and support.
 
