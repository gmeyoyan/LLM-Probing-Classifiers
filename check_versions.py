"""Print installed versions of the project's third-party deps in pip-pin format."""
from importlib.metadata import version, PackageNotFoundError

PACKAGES = [
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "lightning",
    "numpy",
    "pandas",
    "scikit-learn",
    "pyarrow",
    "PyYAML",
    "tqdm",
]

for pkg in PACKAGES:
    try:
        print(f"{pkg}=={version(pkg)}")
    except PackageNotFoundError:
        print(f"# {pkg}: NOT INSTALLED")
