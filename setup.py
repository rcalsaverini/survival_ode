import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()

setuptools.setup(
    name="survival-ode",
    version="0.0.1",
    author="Rafael S. Calsaverini",
    author_email="rafael.calsaverini@gmail.com",
    description="Utilities for running Neural ODE based survival analysis models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/rcalsaverini/survival_ode",
    packages=setuptools.find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
