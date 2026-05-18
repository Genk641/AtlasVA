from setuptools import setup, find_packages

setup(
    name="atlasva",
    version="26.2.5",
    packages=find_packages(),
    install_requires=[
        "gym-sokoban",
        "gymnasium",
        "gymnasium[toy-text]",
        "uvicorn<0.41",
    ],
    python_requires=">=3.10",
)
