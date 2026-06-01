# setup_ffi.py
from setuptools import setup, Extension
from pathlib import Path
import pybind11, jaxlib

jaxlib_include = Path(jaxlib.__file__).parent / "include"

ext = Extension(
    "kv_ffi",
    sources=["source/kv_cpu.cc", "source/kv_pybind.cc"],
    include_dirs=[pybind11.get_include(), str(jaxlib_include)],
    language="c++",
    extra_compile_args=["-std=c++17"],
    libraries=["m"],
)

setup(
    name="kv_ffi",
    version="0.1",
    ext_modules=[ext],
)

