from setuptools import setup, find_packages

setup(
    name="GPDiff",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "jax",
        "scipy",
        "optax"
    ],
    author="Yoon Gyu Lee",
    author_email="cuh113@gmail.com",
    description="A package for Gaussian Process differentiation",
    url="https://github.com/cuh113/GPDiff/tree/JOSS",
    license="MIT",
)