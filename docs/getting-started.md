# Getting started

This page takes a few minutes. It works on a tiny model that is made on your computer, so nothing is downloaded.

## Install

You need Python 3.8 or newer. The GGUF commands also need the package `zstandard`, which the extra `gguf` installs.

Install it:

```bash
python -m pip install "mlcodec-gguf"        # pack, unpack, verify
python -m pip install "mlcodec-gguf[hub]"    # also recipe and pull
python -m pip install "mlcodec-gguf[gpu]"    # also --gpu: CuPy for CUDA 12
```

There are ready packages for Linux, macOS and Windows. On other systems, such as Alpine Linux, `pip` compiles the C libraries and needs
Clang or GCC.

The `pip` commands were not run for this page. The example programs are in the repository, not in the package: clone it first. Every command below was run from a source checkout with the libraries already built.

## Make a small model

```bash
python examples/gguf/demo_model.py demo
```
```text
  11442112 bytes  demo/weights/model.safetensors
   3529088 bytes  demo/quants/Tiny-Q4_K_M.gguf
   4732928 bytes  demo/quants/Tiny-Q6_K.gguf
   3080064 bytes  demo/quants/Tiny-IQ4_XS.gguf
     57800 bytes  demo/quants/Tiny.imatrix
```

You now have the weights of a model, three quants made from them, and the importance matrix the quants were made with.

## Pack

```bash
mlcodec-gguf pack quants.fdlg demo/quants/*.gguf --external demo/weights/model.safetensors --imatrix demo/quants/Tiny.imatrix
```

The last line of the output:

```text
3 files, 11.3 MB -> 0.1 MB (0.64 %) in 1.8 s
```

`--external` names files that are read but **not stored**. You need the same weights file again to unpack. Most of this tiny
container is the matrix, which is kept inside.

In the Windows command prompt and in PowerShell, write the file names one by one. They do not expand `*.gguf`.

## Look inside

```bash
mlcodec-gguf info quants.fdlg
```
```text
format: GGUF repository container, version 7, 72227 bytes
  holds  Tiny-Q6_K.gguf         4732928 bytes  sha256 c3ee4048...
  holds  Tiny-Q4_K_M.gguf       3529088 bytes  sha256 7ff5222b...
  holds  Tiny-IQ4_XS.gguf       3080064 bytes  sha256 5073810e...
  needs  model.safetensors     11442112 bytes  sha256 e4d8a349...  (not stored: supply it with --external)
```

Here the spaces and the hashes are shortened. The real output shows them in full.

## Unpack

```bash
mlcodec-gguf unpack quants.fdlg restored --external demo/weights/model.safetensors
```
```text
  Tiny-Q6_K.gguf                           rebuilt EXACT
  Tiny-Q4_K_M.gguf                         rebuilt EXACT
  Tiny-IQ4_XS.gguf                         rebuilt EXACT
  rebuilt 3 files, 11 MB in 0.2 s (50 MB/s)
```

`EXACT` means that the SHA-256 of the rebuilt file is the one recorded when it was packed. A file that does not match is deleted
and reported as an error.

## Check where a quant comes from

```bash
mlcodec-gguf verify demo/quants/Tiny-Q4_K_M.gguf --weights demo/weights
```
```text
importance matrix found next to the file: Tiny.imatrix
Tiny-Q4_K_M.gguf: EXACT - 17 of 17 tensors re-derived exactly from model.safetensors
  not checked: the metadata (chat template, tokenizer, hyper-parameters)
```

## Words used in these pages

| Word | Meaning |
| --- | --- |
| Original weights | The model as its author published it, usually `.safetensors` files |
| Quantiser | The program that makes smaller files from the weights. For GGUF it is part of llama.cpp |
| Quant | A file the quantiser made, such as `model-Q4_K_M.gguf` |
| Importance matrix | A file with one number for every column of a tensor. It tells the quantiser what matters most. Also called imatrix |
| Container | One `.fdlg` file with the recipes of one or more quants |
| Recipe folder | A container and `mlcodec.json`, which says where to download the weights |
| Reference | A file that is needed to rebuild but is not stored, named with `--external` |

## Next

- A real task: [How-to guides](how-to.md)
- Is it worth it for you: [Limits](limits.md)
- What happens inside: [How it works](how-it-works.md)
