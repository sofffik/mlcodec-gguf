"""Build hooks: compile the ggufq library into mlcodec_gguf/_lib during the build, and tag the wheel for the platform
(the library is native code, but it does not use the Python C API, so one wheel works for every Python 3).
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import os
import shutil
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:                       # older setuptools
    from wheel.bdist_wheel import bdist_wheel

HERE = os.path.dirname(os.path.abspath(__file__))


class BuildPyWithLib(build_py):
    def run(self):
        subprocess.check_call([sys.executable, os.path.join(HERE, 'build_lib.py')])
        stale = os.path.join(self.build_lib, 'mlcodec_gguf', '_lib')   # files left by an earlier build must not ship
        if os.path.isdir(stale):
            shutil.rmtree(stale)
        super().run()


class BinaryDistribution(Distribution):
    def has_ext_modules(self):            # native library inside: platform-specific, installed to platlib
        return True


class PlatformWheel(bdist_wheel):
    def get_tag(self):
        _python, _abi, plat = super().get_tag()
        return 'py3', 'none', plat


def pypi_readme():
    """README.md for PyPI: relative links become addresses of this version on GitHub, <picture> becomes its light picture"""
    import re
    with open(os.path.join(HERE, 'README.md'), encoding='utf-8') as f:
        text = f.read()
    with open(os.path.join(HERE, 'pyproject.toml'), encoding='utf-8') as f:
        tag = 'v' + re.search(r'^version = "([^"]+)"', f.read(), re.M).group(1)
    text = re.sub(r'<picture>.*?(<img [^>]*>).*?</picture>', r'\1', text, flags=re.S)
    text = re.sub(r'src="(?!https?:)', 'src="https://raw.githubusercontent.com/sofffik/mlcodec-gguf/%s/' % tag, text)
    return re.sub(r'\]\((?!https?:|#)', '](https://github.com/sofffik/mlcodec-gguf/blob/%s/' % tag, text)


setup(long_description=pypi_readme(), long_description_content_type='text/markdown', distclass=BinaryDistribution, cmdclass={'build_py': BuildPyWithLib, 'bdist_wheel': PlatformWheel})
