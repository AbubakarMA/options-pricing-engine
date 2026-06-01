from setuptools import setup, find_packages
setup(
    name="options-pricing-engine",
    version="0.1.0",
    author="Abubakar Mamudu Alutiba",
    author_email="Alutiba04@gmail.com",
    description="Black-Scholes, Binomial Tree and Monte Carlo options pricing engine",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=["numpy>=1.24","scipy>=1.10","matplotlib>=3.7","pandas>=2.0"],
    extras_require={"dev": ["pytest>=7.4","jupyter"]},
)
