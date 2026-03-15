from setuptools import setup, find_packages

setup(
    name="shard",
    version="0.1.0",
    description="EnvGreenAE - 温室环境多维时间序列异常检测",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
    ],
)
