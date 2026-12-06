from setuptools import setup, find_packages

setup(
    name="causal-machine",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "statsmodels",
    ],
    python_requires=">=3.9",
)
