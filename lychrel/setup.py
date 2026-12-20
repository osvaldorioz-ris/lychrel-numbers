# Compilar en el sitio:  pip install pybind11 && python setup.py build_ext --inplace
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup
import sys

flags = ["/O2"] if sys.platform == "win32" else ["-O3"]
setup(
    name="lychrel_s2",
    version="0.1.0",
    ext_modules=[Pybind11Extension("lychrel_s2", ["src/lychrel_s2.cpp"], cxx_std=17, extra_compile_args=flags)],
    cmdclass={"build_ext": build_ext},
    py_modules=["system2"],
)
