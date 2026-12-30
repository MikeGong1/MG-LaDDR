from setuptools import Extension, setup
from Cython.Build import cythonize

# Keep FP64 reductions in the same order as libBigWig and NumPy.
kernel = Extension(
    "laddr._runs", ["src/laddr/_runs.pyx"],
    extra_compile_args=["-O3", "-fno-fast-math", "-ffp-contract=off"],
)
setup(ext_modules=cythonize([kernel], build_dir="build/cython", language_level=3))
