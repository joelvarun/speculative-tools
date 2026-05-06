from setuptools import setup, find_packages

setup(
    name="speculative-tools",
    version="0.1.0",
    description="Speculative execution engine for LLM agent tool calls",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="joelvarun",
    url="https://github.com/joelvarun/speculative-tools",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[],
    extras_require={
        "openai": ["openai>=1.0"],
        "dev": ["pytest>=7.0", "pytest-asyncio>=0.21"],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
)
