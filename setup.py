"""Builds the parts written in C. Everything else about the package is in pyproject.toml."""

import platform
from glob import glob

from setuptools import Extension, setup

FLAGS = ["-O3", "-std=c11", "-Wall"]
if platform.machine() in ("x86_64", "AMD64"):
    # The files are built on the computer that runs them, so they may use everything the processor
    # has. Other processors, such as Apple's, need no flag for this.
    FLAGS.append("-march=native")

setup(ext_modules=[Extension(f"pokerbot.{name}", [f"pokerbot/{name}.c"],
                             depends=glob("pokerbot/_*.h"),
                             extra_compile_args=FLAGS,
                             optional=True)  # without a compiler, the rest still works
                   for name in ("_all_hands", "_exact", "_flop", "_solver")])
