"""Build the C library of the package into mlcodec_gguf/_lib/: ggufq (src_c/ggufq.c), the quantiser search and the packing of the codes.
Floating point with -ffp-contract=off and no fast-math, so a container written on one machine is rebuilt on every other.
Compilers tried, in order: clang, then cc / gcc, then zig (pip install ziglang). On Windows only zig is tried (the code uses
GCC/Clang builtins, not MSVC). MLCODEC_ZIG_TARGET=<zig target> (e.g. x86_64-linux-gnu.2.17) cross-compiles with zig.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import os
import platform
import shlex
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
outdir = os.path.join(here, 'mlcodec_gguf', '_lib')
os.makedirs(outdir, exist_ok=True)
for old in os.listdir(outdir):                      # keep only the libraries themselves in the package
    os.remove(os.path.join(outdir, old))


target = os.environ.get('MLCODEC_ZIG_TARGET', '').strip()
system = sys.platform if not target else 'win32' if 'windows' in target else 'darwin' if 'macos' in target else 'linux'


def libname(base):
    return {'win32': base + '.dll', 'darwin': 'lib' + base + '.dylib'}.get(system, 'lib' + base + '.so')


# zig alone would use every instruction of the building machine, AVX-512 too; the library then dies on other processors.
# The code chooses AVX2 at run time where it helps.
zig = [sys.executable, '-m', 'ziglang', 'cc'] + ([] if target else ['-mcpu=baseline'])
arch = shlex.split(os.environ.get('ARCHFLAGS', '')) if sys.platform == 'darwin' and not target else []
if target:
    compilers = [zig + ['-target', target]]
elif sys.platform == 'darwin':
    compilers = [['clang'] + arch, ['cc'] + arch, zig]
elif sys.platform == 'win32':
    compilers = [zig]
else:
    compilers = [['clang'], ['cc'], ['gcc'], zig]


def fma_flags():
    """-mfma for x86-64 targets only (ARM64 always has fma); a universal macOS build passes it to the x86-64 half."""
    if 'x86_64' in arch and 'arm64' in arch:
        return ['-Xarch_x86_64', '-mfma']
    if arch:
        return ['-mfma'] if 'x86_64' in arch else []
    if target:
        return ['-mfma'] if target.startswith('x86_64') else []
    return ['-mfma'] if platform.machine().lower() in ('x86_64', 'amd64') else []


def build(src, base, opt):
    out = os.path.join(outdir, libname(base))
    flags = ['-shared', '-fvisibility=hidden'] + opt + ['-o', out, os.path.join(here, 'src_c', src)]
    if system != 'win32':
        flags = ['-fPIC', '-pthread'] + flags + ['-lm']      # named in the library itself: a C or Go program that links it needs no -lm
    for cc in compilers:
        try:
            r = subprocess.run(cc + flags, capture_output=True, text=True)
        except OSError:
            continue
        if r.returncode == 0 and os.path.exists(out):
            print('built', out, 'with', ' '.join(cc))
            return libname(base)
        print('compiler', ' '.join(cc), 'failed on', src + ':', (r.stderr or '')[:300])
    sys.exit('no working C compiler found for %s (install clang or gcc; or: pip install ziglang, and build with --no-build-isolation)' % src)


keep = {build('ggufq.c', 'ggufq', ['-O2', '-ffp-contract=off', '-fno-fast-math'] + fma_flags())}   # fma only where the source writes it
# the CUDA source of the GPU restore (mlcodec_gguf/_ggufq_gpu.py), cut from src_c/ggufq.c: an installed package has no C
# source, so the wheel carries this file. Standard-library module, loaded by path (no numpy needed at build time).
import importlib.util
_spec = importlib.util.spec_from_file_location('_gpu_source', os.path.join(here, 'mlcodec_gguf', '_gpu_source.py'))
_gs = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_gs)
with open(os.path.join(outdir, 'ggufq_gpu.cu'), 'w', newline='\n') as _f:
    _f.write(_gs.gpu_source(os.path.join(here, 'src_c', 'ggufq.c')))
keep.add('ggufq_gpu.cu'); print('wrote', os.path.join(outdir, 'ggufq_gpu.cu'))
for extra in os.listdir(outdir):                    # zig on Windows also writes .lib / .pdb
    if extra not in keep:
        os.remove(os.path.join(outdir, extra))
