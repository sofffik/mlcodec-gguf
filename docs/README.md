# Documentation

A GGUF quant such as `Q4_K_M` is computed from the original weights of a model. mlcodec-gguf stores the computation instead of
the result: a small recipe. When you need the file, it is rebuilt byte for byte and its SHA-256 is checked.

New here? Read [Getting started](getting-started.md), then pick a task from [How-to guides](how-to.md).

## Guides

| Page | What you learn |
| --- | --- |
| [Getting started](getting-started.md) | Install, pack, unpack and check a first file. Nothing is downloaded |
| [How-to guides](how-to.md) | Keep many quants, check a download, publish a recipe, build on demand, repeat an experiment |
| [How it works](how-it-works.md) | The idea in plain language |
| [Use cases](use-cases.md) | What was tried on real files, what was not, and what does not fit |
| [Limits](limits.md) | When not to use it |
| [Questions and problems](faq.md) | What a message means and what to do |

## Reference

| Page | Contents |
| --- | --- |
| [Commands](commands.md) | All nine commands, their options and exit codes |
| [Python](python.md) | The functions behind the commands |
| [Compatibility](compatibility.md) | Systems, Python and NumPy versions, other packages, other languages |
| [Sizes and speed](measurements.md) | Measurements with machines and files, credit and prior art |
| [What `verify` proves](verify.md) | The 24 files tried, and what an answer does not tell you |
| [Technical description](technical.md) | Container, search, rounding, restore pipeline, GPU |
| [Container format](format.md) | The byte layout |
| [Mathematics](mathematics.md) | Every prediction, with the reason why the rebuild is exact |

Small programs you can run: [examples](../examples/README.md).

The same commands are inside [mlcodec](https://github.com/sofffik/mlcodec) from version 0.2.13 as `mlcodec gguf-pack` and so on. The containers are the
same: each program reads the files of the other.

Developed independently by Sofia Budman. Prior art: ggufpacker, arXiv 2610.19498, ZipLLM. See
[credit and prior art](measurements.md#credit-and-prior-art).
