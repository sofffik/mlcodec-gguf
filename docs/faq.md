# Questions and problems

## Choosing a tool

### How can I store many GGUF quants of one model in less space?

Keep the original `.safetensors` weights and pack the quants against them: `mlcodec-gguf pack quants.fdlg *.gguf --external model.safetensors`. Seven
real repositories took 0.03-0.15 % of their size with the importance matrix; eleven public repositories took 14.6 % together without it. The weights are not counted.

### How can I check that a GGUF was made from the original model?

Run `mlcodec-gguf verify FILE.gguf --weights model.safetensors --imatrix imatrix.dat`. It makes every tensor again and compares the bytes. This says where the
numbers come from, not whether the model is safe.

### Can I compress a GGUF with zip or zstd?

It saves little. The numbers in one quant look almost random: any lossless method leaves 93-97 % of a single file (computed). The large saving comes from
knowing the original weights.

### How does it differ from ggufpacker?

Both store a recipe, and ggufpacker published the idea first. ggufpacker keeps the F16 file in its pack and rebuilds with the `llama-quantize` program, on the
machine and build the pack was made with, by its own statement. mlcodec-gguf has the search built in and can leave the weights outside. On two repositories
with the float file inside, ggufpacker took 11.26 and 9.51 %, this method 9.72 and 8.25 % ([logs](../benchmarks/ggufpacker)).

### How does it differ from Hugging Face Xet?

Xet stores equal pieces of files once and works by itself on the Hub. On 11 repositories it left 81.3 %, mlcodec-gguf 14.6 %. But mlcodec-gguf needs the original
weights and has to compute each file again, which takes seconds to minutes.

### Do I need mlcodec or mlcodec-gguf?

For GGUF files alone, mlcodec-gguf. For checkpoints and fine-tunes, [mlcodec](https://github.com/sofffik/mlcodec), which has the same GGUF commands.
Each reads the containers of the other.

### Do I need a GPU?

No. An NVIDIA card makes the rebuild about three times as fast (Tesla T4 with 8 vCPUs) and gives the same bytes.

### Is it free?

For personal use, study, research and noncommercial organisations, yes. Companies can evaluate it free for 60 days, without production use. Other commercial
use needs a paid licence, see [COMMERCIAL.md](../COMMERCIAL.md).

## General

### Is a rebuilt file really the same?

Yes, byte for byte. Its SHA-256 is compared with the one recorded when it was packed. A file that does not match is deleted and
reported.

### Do I need llama.cpp?

No. mlcodec-gguf contains its own version of the search. It does not start llama.cpp and does not need to know which build made the file.

### Can I run a model from a container?

No. Rebuild the `.gguf` first, then use it as always.

### Do I have to keep the original weights?

Yes, or know a place where exactly the same file will still be. The container names the weights by size and SHA-256. A new version of the
weights does not work.

### Can I delete my quants after packing?

Unpack the container first and compare the files. `mirror` makes this test by itself, unless you say `--no-verify`.

## verify says DIFFERS

It is not proof that someone changed the file. Go through the usual reasons in this order.

**1. The matrix is missing.** Tensors made with an importance matrix differ in nearly every block if you do not give the matrix. Look for
a file with `imatrix` in its name in the uploader's repository and pass it with `--imatrix`. If it was never published, the file cannot be
confirmed.

**2. The matrix was replaced.** Uploaders sometimes make a new matrix and leave the old quants online. Then only tensors made with the
matrix differ, and most of their blocks still agree. The report says so:

```text
  only tensors made with the importance matrix differ, and most of their blocks agree: this may not be the matrix the file was made with (uploaders replace it; see the repository's history)
```

A real case: the matrix of bartowski's Phi-3.5-mini was replaced 26 days after the quants were uploaded. With the new one 128 of 197 tensors
differ. With the first one, still in the history of the repository, every block is reproduced. On the Hub, open *Files*, then *History*, and
take the matrix from the day the quant was uploaded.

**3. Other weights.** If all tensors differ, the quant probably comes from another model: a fine-tune, or the base model instead of the
instruct model.

**4. An unknown quantiser.** A few blocks in a hundred thousand point to a build this version does not know. Please
[report it](../CONTRIBUTING.md) with the names of the files.

**5. A change in the file.** If one or a few tensors differ, and only in a few blocks, compare the SHA-256 of your file with the one
on the page where you got it. The download may be damaged.

### verify says INCOMPLETE

Some tensors could not be compared. The usual reason with Llama 3 and Phi-3 files: `config.json` is not next to the weights. A small
table in the GGUF is computed from it. The report names each tensor and the reason.

### Does EXACT mean the model is safe?

No. It means that the numbers come from the weights you named. The chat template, the tokenizer and the other metadata are not checked, and
the weights themselves are not judged.

## Packing

### The container is still large

| Reason | What you see | What to do |
| --- | --- | --- |
| No original weights | 41-44 % on real sets of three quants, more for a single file | Name the weights with `--external` |
| The wrong weights | The line `upstream weights:` pairs few tensors | Look for the model the quants were really made from. [`rank`](commands.md#rank) compares GGUF files |
| No matrix | A few percent instead of a fraction of one | Name it with `--imatrix` |
| Type not known | `rejected by the strict GGUF parser, stored whole` | Nothing. The file is kept, but saves next to nothing |

### I do not have the weights

Pack all quants of the model into one container without `--external`. Three quants of three real models then took 41.3-43.5 % of their
size. For a single quant it is not worth it.

### Packing is slow

It repeats the search of the quantiser. On a Linux cloud machine 1.83 GB took 131 s. The `IQ` types are the slowest. `--laws fast` helps
with the time and costs some size.

## Unpacking

### `this container needs the external file ...`

Name the file with `--external`. It must have the name shown in the message. If you renamed it, rename it back.

### `external file ... is not the one this container was packed against`

The name is right, the content is not. Compare the SHA-256 with `mlcodec-gguf info`. On the Hub, take the file from the older commit.

### `... is already there and is a different file`

The folder holds another file with that name. Choose an empty folder, or add `--overwrite` to replace it.

### `the container does not hold ...`

The name after `--name` is not in the container. The message lists the names it holds.

### `restore` says `missing reference file(s)`

The weights are not at the path they had when the mirror was made. Put them back, or unpack the container directly:
`mlcodec-gguf unpack mirror/NAME.fdlg out --external NEW/PATH/model.safetensors`.

### `gpu: not available`

CuPy or a CUDA device is missing. The processor does the work and the result is the same. Install the extra `gpu`. For a CUDA 13 driver
use `cupy-cuda13x` instead.

## Installing

### `mlcodec-gguf needs the zstandard package`

```bash
python -m pip install zstandard
```

It is normally installed together with mlcodec-gguf.

### `this command needs huggingface_hub`

```bash
python -m pip install huggingface_hub
```

### The installation takes long or fails

For your system there is no ready package, or you install from the source. Then `pip` compiles the C libraries on your computer. While it
does, it prints nothing.

- See what it does: `python -m pip install -v "mlcodec-gguf"`.
- An old `pip` may not find the ready package: `python -m pip install --upgrade pip`.
- Linux: install Clang or GCC first, for example `sudo apt install clang`. Clang is tried first.
- macOS: `xcode-select --install`.
- Windows: the build downloads the Zig compiler, a large package, once for each build. Visual C++ is not used.
- Several machines of the same kind: build once with `python -m pip wheel . --no-deps -w dist` and install the file from `dist` on the
  others.

These installation commands were not run for this page.
