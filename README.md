# mlcodec-gguf

**Keep many GGUF quants of a model as one small recipe. Get every file back byte for byte. Check where a downloaded quant comes from.**

[![Licence: PolyForm Noncommercial](https://img.shields.io/badge/licence-PolyForm%20Noncommercial-blue.svg)](LICENSE.md)
[![tests](https://github.com/sofffik/mlcodec-gguf/actions/workflows/tests.yml/badge.svg)](https://github.com/sofffik/mlcodec-gguf/actions/workflows/tests.yml)
![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)
![Linux, macOS, Windows](https://img.shields.io/badge/system-Linux%20%7C%20macOS%20%7C%20Windows-blue.svg)

mlcodec-gguf is a command-line tool and Python package that stores quantised GGUF model files (llama.cpp) as a small recipe, for people who keep,
publish or check many quants of one model. If you have the original weights, a set of quants took under 4 % of its size in most repositories tested.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/gguf-overview-dark.svg">
  <img src="docs/images/gguf-overview-light.svg" width="880" alt="The file Q4_K_M is a row of numbers. The same numbers are calculated again from the original model, and only two come out differently. The recipe keeps those two. To get the file back, the numbers are calculated again and the two are put in: the same file, byte for byte. Real example: two files of 1829.5 MB become a recipe of 4.0 MB. The original model is needed and not counted.">
</picture>

## What it saves

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/gguf-storage-dark.svg">
  <img src="docs/images/gguf-storage-light.svg" width="880" alt="Llama-3.2-1B-Instruct. With the original weights and the matrix at hand, Q4_K_M and Q6_K go from 1829.5 MB to 4.0 MB, 0.22 percent. Without the weights, Q4_K_M, Q5_K_M and Q6_K together need 41.3 percent of 2.74 GB.">
</picture>

| You have | Measured on | Stored |
|---|---|---|
| Original weights and importance matrix | 7 whole repositories, 6.5-25.3 GB each | **0.03-0.15 %** |
| Original weights | 11 public repositories, 109 GB | **14.6 %** together: eight at 0.02-3.8 %, three at 34, 56 and 79 % |
| No original weights | three quants of each of three models | 41-44 % |

The original weights are not counted: you need them again to unpack. Every file of these runs came back identical.
Tables, machines and raw logs: [Sizes and speed](docs/measurements.md).

## When to use it, and when not to

| Use it | Do not use it |
|---|---|
| You keep the original weights and many quants of them | You have one quant and no original weights |
| You publish many quants and want to upload little | The original weights may change or disappear |
| You want to know whether a download was made from the published weights | You want to know whether a model is safe: the chat template and the tokenizer are not checked |
| You want to repeat an old experiment on exactly the same file | The file must open at once: rebuilding takes seconds to minutes |

## How it works

A quant such as `Q4_K_M` is not independent data. llama.cpp's quantiser computed it from the original weights of the model.

1. **Pack:** mlcodec-gguf contains its own version of that quantiser. It repeats the computation, compares the result with the real file, and
   stores only the settings and what differs.
2. **Unpack:** it computes the file again from the same weights, applies the differences and checks the SHA-256. A wrong file is never left on disk.
3. **Verify** is the same comparison. If nothing differs, the quant was made from these weights:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/gguf-verify-dark.svg">
  <img src="docs/images/gguf-verify-light.svg" width="880" alt="The command verify makes every tensor again from the published weights and the importance matrix and compares every byte. The answers are EXACT with exit code 0, DIFFERS with exit code 1 and INCOMPLETE with exit code 2. The metadata is not checked.">
</picture>

In plain words: [How it works](docs/how-it-works.md). In detail: [technical description](docs/technical.md), [mathematics](docs/mathematics.md).

## Install

```bash
pip install mlcodec-gguf
```

[On PyPI](https://pypi.org/project/mlcodec-gguf/) there are ready packages for Linux (x86-64, ARM64), macOS (Intel, Apple silicon) and Windows (x86-64). No
compiler is needed there. Other systems need Clang or GCC.

The same commands are also inside [mlcodec](https://github.com/sofffik/mlcodec): `pip install "mlcodec[gguf]"` gives you `mlcodec gguf-pack`,
`mlcodec gguf-verify` and so on.

## Quick start

```bash
mlcodec-gguf pack quants.fdlg model-Q4_K_M.gguf model-Q6_K.gguf --external original.safetensors --imatrix imatrix.dat
mlcodec-gguf unpack quants.fdlg restored --external original.safetensors
mlcodec-gguf verify restored/model-Q4_K_M.gguf --weights original.safetensors --imatrix imatrix.dat
```

Leave out `--imatrix` if the quants were made without an importance matrix. No model at hand?
[Getting started](docs/getting-started.md) makes a tiny one, nothing is downloaded.

| You want to | Command | Guide |
|---|---|---|
| Keep many quants of one model in little space | `pack`, `unpack`, `mirror` | [a](docs/how-to.md#a-keep-many-quants-of-one-model) |
| Check a downloaded file | `verify` | [b](docs/how-to.md#b-check-a-downloaded-file) |
| Publish a small folder on Hugging Face instead of large files | `recipe`, `pull` | [c](docs/how-to.md#c-publish-a-recipe-folder-on-hugging-face) |
| Build a quant on a server when somebody asks for it | `unpack --name` | [d](docs/how-to.md#d-build-a-quant-on-demand-on-a-server) |
| Repeat an old experiment on exactly the same file | `unpack` | [e](docs/how-to.md#e-repeat-an-old-experiment-exactly) |

The first two were run on real repositories, the others only in part: [use cases and their status](docs/use-cases.md).

<details>
<summary><b>From Python</b></summary>

```python
import mlcodec_gguf as mg

mg.pack(["model-Q4_K_M.gguf", "model-Q6_K.gguf"], "quants.fdlg", external=["original.safetensors"], imatrix="imatrix.dat")
mg.unpack("quants.fdlg", "restored", external=["original.safetensors"], overwrite=True)
report = mg.verify("model-Q4_K_M.gguf", ["original.safetensors"], imatrix="imatrix.dat")
print(report["verdict"])                 # exact, differs or incomplete
```

</details>

## Limitations

- **The original weights have to stay available,** exactly as they were. Without them there is little to gain.
- **`verify`** confirmed 24 of 24 real files, up to 7B parameters. Larger models were not tested. A file made with an importance matrix that is
  not available cannot be confirmed. `differs` is not proof of tampering.
- **IQ1-IQ3 quants are slow:** 1.7-5.2 MB of file a second on one thread of an EPYC 9V74. `--gpu` and `--hints` help.
- **Hugging Face:** `recipe` and `pull` were tested with the weights of real repositories, but not with a recipe uploaded to the live Hub.

More: [limits](docs/limits.md), [questions and problems](docs/faq.md).

## Documentation

| Read | For |
|---|---|
| [Getting started](docs/getting-started.md) | A first example, step by step |
| [How-to guides](docs/how-to.md) | Five tasks with commands and output |
| [Use cases](docs/use-cases.md) | What was tried on real files, what was not, and what does not fit |
| [How it works](docs/how-it-works.md) | The idea in plain words |
| [Questions and problems](docs/faq.md) | Comparison with other tools, error messages |
| [Commands](docs/commands.md), [Python](docs/python.md) | All options, exit codes and functions |
| [All pages](docs/README.md) | Compatibility, format, mathematics |
| [AGENTS.md](AGENTS.md), [llms.txt](llms.txt) | Coding agents |

## Credit and prior art

Developed independently by Sofia Budman. The idea of storing a recipe instead of each quant file was published before by
**ggufpacker** (2026-07); [arXiv 2610.19498](https://arxiv.org/abs/2610.19498) showed that quant files can be derived again bit for bit and is the closest
work to `verify`. What differs here: no uploader binary or recorded build is needed, the original weights can stay outside the container,
and a GPU restore gives the same bytes. [Details](docs/measurements.md#credit-and-prior-art).

## Related projects

- [mlcodec](https://github.com/sofffik/mlcodec): model weights, checkpoints and fine-tunes, bit for bit. mlcodec-gguf uses its number coder
- [mlcodec-replay](https://github.com/sofffik/mlcodec-replay): go back to any step of a PyTorch training run
- [All projects](https://github.com/sofffik) of the author

## Licence

Free for personal use, study, research and noncommercial organisations under
[PolyForm Noncommercial 1.0.0](LICENSE.md). Companies can evaluate it free for 60 days, without production use. Other
commercial use needs a paid licence: see [COMMERCIAL.md](COMMERCIAL.md).

Copyright © 2026 Sofia Budman. To cite it, use [CITATION.cff](CITATION.cff). Tables and quantisation routines in `src_c` come from or follow ggml (MIT).
Built with AI coding agents under my direction. Design, research questions and validation are mine.
