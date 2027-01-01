"""Builds the parts written in C. Everything else about the package is in pyproject.toml."""

import platform
from glob import glob

from setuptools import Extension, setup

FLAGS = ["-O3", "-std=c11", "-Wall"]
if platform.machine() in ("x86_64", "AMD64"):
    # The files are built on the computer that runs them, so they may use everything the processor
    # has. Other processors, such as Apple's, need no flag for this.
    FLAGS.append("-march=native")

PARTS = ("solving/_flop", "solving/_solver", "training/_all_hands", "training/_exact")

setup(ext_modules=[Extension(f"pokerbot.{part.replace('/', '.')}", [f"pokerbot/{part}.c"],
                             depends=glob("pokerbot/**/*.h", recursive=True),
                             extra_compile_args=FLAGS,
                             optional=True)  # without a compiler, the rest still works
                   for part in PARTS])
