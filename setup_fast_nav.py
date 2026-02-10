from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np
import sys

extra_args = []
if sys.platform.startswith("win"):
    extra_args = ["/O2"]
else:
    extra_args = ["-O3"]

extensions = [
    Extension(
        "fast_nav",
        ["fast_nav.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=extra_args,
    )
]

setup(
    name="fast_nav",
    ext_modules=cythonize(extensions, language_level=3),
)
