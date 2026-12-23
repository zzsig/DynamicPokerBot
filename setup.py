"""Builds the solver's C part. Everything else about the package is in pyproject.toml."""

import platform

from setuptools import Extension, setup

FLAGS = ["-O3", "-std=c11", "-Wall"]
if platform.machine() in ("x86_64", "AMD64"):
    # The file is built on the computer that runs it, so it may use everything the processor has.
    # Other processors, such as Apple's, need no flag for this.
    FLAGS.append("-march=native")

setup(ext_modules=[Extension("pokerbot._solver", ["pokerbot/_solver.c"],
                             extra_compile_args=FLAGS,
                             optional=True)])  # without a compiler, the rest still works
