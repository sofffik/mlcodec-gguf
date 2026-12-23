# Compatibility

Checked on 2026-12-23 on GitHub's hosted machines with small generated files, with this code as part of mlcodec 0.2.13.

## Systems and Python

| | Checked |
| --- | --- |
| Linux x86-64, Windows x86-64, macOS on Intel | Python 3.8 to 3.14: `verify`, `mirror`, pack and unpack |
| macOS on Apple silicon | Python 3.12, all tests |
| Docker | `python:3.12-slim` with GCC, `python:3.12-alpine` (musl) with GCC, `python:3.9-bullseye` |
| NumPy | 1.21 to 2.5. 1.19 was not tested |

- **Ready packages** are built and checked for Linux x86-64 and ARM64 (glibc 2.17 or newer), macOS on Intel and Apple silicon, and Windows
  x86-64. They need no compiler.
- **From the source** a C compiler is needed on Linux and macOS: Clang or GCC. This is also the way for Alpine Linux (musl). On Windows the
  build downloads Zig.
- **A wheel you build yourself** is for the machine that built it. On an older Linux it may fail with `GLIBC_... not found`.
- **The `gguf` package** from llama.cpp is not needed by mlcodec-gguf, only by its tests. It needs NumPy 1.23 or newer for some types.

## Next to the author's other packages

Installed together into one Python 3.12 environment with mlcodec-gguf, PyTorch 2.16, Transformers 4.57.6 and NumPy 2.5 on Linux, Windows and
Apple silicon. `pip check` finds no conflict, all of them can be imported in one program, and mlcodec-gguf's tests pass next to them.

| Package | Version | Its own tests in this environment |
| --- | --- | --- |
| mlcodec-replay | 1.4.0 | one test file, passes |
| dsc-core | 0.10.0 | one test file, passes |
| dcx, from ffmpeg-dcx | 1.4.0 | installed and imported on Linux and Windows; its own tests did not start in this setup |

## From other languages

The commands work from any language that can start a program. The C library `ggufq` in `mlcodec/_lib` can also be called directly. A block
decoder call gave the exact bytes from **C, C++, Rust, Go, Node.js (koffi) and C#** on Linux x86-64.

There is no public header, and the C functions are internal: they may change between versions. The stable interfaces are the
[commands](commands.md) and the [Python functions](python.md).
