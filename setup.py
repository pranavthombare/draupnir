# setup.py

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="draupnir",
    version="0.1.1",
    author="Pranav Thombare",
    author_email="pranavthombare97@gmail.com",
    description="Create synthetic datasets from existing datasets using LLMs",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/pranavthombare/draupnir",
    project_urls={
        "Bug Tracker": "https://github.com/pranavthombare/draupnir/issues",
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "pandas",
        "openai",
        "tqdm",
        "numpy",
        "huggingface_hub",
        "tenacity",
    ],
    entry_points={
        "console_scripts": [
            "draupnir=draupnir.main:main",
        ],
    },
)
