# Sizes, speed and credit

*Author: Sofia Budman. Developed independently; prior art: ggufpacker and arXiv 2610.19498 (see
[Credit and prior art](#credit-and-prior-art)).*

This page holds the measurements. To use it, start with [Getting started](getting-started.md) and the
[how-to guides](how-to.md). The idea in plain language: [How it works](how-it-works.md). Format and code:
[technical description](technical.md).

## What it does

A GGUF model repository usually offers one model in many sizes: `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0` and so on. Each
of those files is made by one program, llama.cpp's quantiser, from the same original weights. So the files are not
really independent: given the original weights, each quant file is almost fully determined.

mlcodec-gguf uses that. Instead of storing each quant file, it stores a small **recipe**: what the quantiser
would have produced, plus the few places where the real file differs. To get the file back, mlcodec-gguf runs the same
search the quantiser ran and applies the stored differences. The result is the **same file, byte for byte**. mlcodec-gguf
checks this itself: every rebuilt file is compared with the SHA-256 hash recorded when it was packed, and a file
that does not match is deleted and reported as an error, never handed over.

## What it gives

Measured on 2026-12-19 on three public models, each a set of three quant files (`Q4_K_M`, `Q5_K_M`, `Q6_K`):
bartowski's Qwen2.5-1.5B-Instruct and Llama-3.2-1B-Instruct, and TheBloke's TinyLlama-1.1B-Chat. Every file was
rebuilt byte-identical.

| what you already have | what the three quant files cost | in other words |
|---|---|---|
| the model's original `.safetensors` weights (bf16) | **0.06-2.44 %** of their size (Qwen 2.44 %, Llama 2.16 %, TinyLlama 0.06 %) | 1.4-82 MB instead of 2.4-3.4 GB |
| nothing | **41.3-43.5 %** of their size (Qwen 42.2 %, Llama 41.3 %, TinyLlama 43.5 %) | about **2.4x less** to download or store |

For example, the Qwen2.5-1.5B set is 3.38 GB of quant files; at 2.44 % that is about 82 MB to store or download if
you already have the original weights, and at 42.2 % about 1.43 GB if you do not (computed from the measured
percentages).

**With the importance matrix too** the container gets smaller still. Measured on 2026-12-22 with bartowski's quants of
Llama-3.2-1B-Instruct, the original bf16 weights and his matrix; every file came back byte-identical:

| quants | size | container, matrix included | pack | unpack | machine |
|---|---|---|---|---|---|
| `Q4_K_M`, `Q6_K` | 1829.5 MB | **4.0 MB (0.22 %)** | 131 s | 26 s | Linux x86-64 cloud machine |
| the same | 1829.5 MB | the same size | 198 s | 33 s | macOS ARM64 cloud machine |
| `Q4_K_M`, `Q6_K`, `IQ4_XS` | 2573 MB | 0.16 % | 118 s | 25.9 s, the better of two runs | 4 cores, Intel Xeon 6975P-C |
| the same | 2573 MB | the same container | 128 s | 29.8 s, the better of two runs | 4 cores, ARM Neoverse-N2 |

Raw lines: [llama-3.2-1b](../benchmarks/llama-3.2-1b). The weights, 2471.6 MB, are not in these numbers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/gguf-storage-dark.svg">
  <img src="images/gguf-storage-light.svg" width="880" alt="Llama-3.2-1B-Instruct. With the original weights and the matrix at hand, Q4_K_M and Q6_K go from 1829.5 MB to 4.0 MB, 0.22 percent. Without the weights, Q4_K_M, Q5_K_M and Q6_K together need 41.3 percent of 2.74 GB.">
</picture>

Why the two rows of the first table are so different: with the original weights present, almost everything in the quant files can be
recomputed, so only the differences are stored. Without them, the finest quant file (`Q6_K` here) has to be stored
for real, and the other files are then predicted from it.

## Who it helps

- **Model hubs and mirrors** that keep many quantisations of the same model: one container per model folder
  instead of every file. The `mirror` command does a whole folder of models in one go.
- **Company model stores** that already keep the original weights and also want the GGUF builds: each extra quant
  costs a few percent of its size.
- **People on slow or metered connections** who already have the original weights: download a few tens of MB
  instead of several GB, then rebuild locally.

## What it costs

The speeds in this section were measured on 2026-12-19 and 2026-12-20, before the search on the processor became faster
(see [the table by type](technical.md#5-gpu-restore---gpu)).

- **Restoring takes CPU time.** On an 8-vCPU cloud machine (AMD EPYC 7B12), rebuilding a set of three quants took
  13.7-19.5 s without the weights (166-200 MB/s) and 15.5-21.4 s with them (150-159 MB/s). A simpler method, the
  one ZipLLM describes (identical tensors stored once, near-identical ones as an XOR difference, then zstd), restored
  the same sets in 4.3-6.3 s (532-551 MB/s) on the same machine. So mlcodec-gguf restores **about 2.6-3.2x slower**,
  because it re-runs the quantiser's search. On an older Intel Xeon machine (no SHA instructions) our restore was about 2x slower than that.
- **You must keep the reference.** A container made against the original weights can only be unpacked with those
  same weights. mlcodec-gguf checks their size and the SHA-256 of every rebuilt file, and with `--check-external first` also
  the SHA-256 of the weights before it starts; `info` lists what a container needs.
- **A GPU makes the restore about three times as fast.** With `--gpu` (same bytes, every file checked), measured on
  2026-12-19 on a Colab machine with a Tesla T4 and 8 vCPUs, the same three model sets: **308-315 MB/s instead of
  99-111 MB/s** without the original weights, **249-305 MB/s instead of 91-99 MB/s** with them (2.6-3.2x).
  **On the same T4 machine, the ZipLLM-method restore ran at 251-269 MB/s** (measured 2026-12-20; it also checks
  SHA-256, and it does not even write the files to disk). There, mlcodec-gguf with `--gpu` is about as fast:
  0.94-1.24x without the weights, 0.77-1.11x with them, slower only on TinyLlama. Without a GPU it is 2.4-3x slower,
  as on the AMD machine above. On that machine's CPU (Intel Xeon without SHA instructions) both are held back by
  SHA-256 itself: each file is one stream, 367 MB/s. The first `--gpu` run on a machine also spends about 80 s
  compiling the GPU code once (measured on the T4); it is cached for later runs.
- **The IQ types too.** mradermacher's i1 quants (IQ1_S ... IQ4_XS) are rebuilt by re-running ggml's codebook
  quantiser, the slow part of mlcodec-gguf. With `--gpu` that search runs on the GPU. Measured 2026-12-20 on the same
  T4 machine, the 11 IQ files of Llama-3.2-1B-Instruct-i1 (5.96 GB) against the upstream weights, all 11 exact:

  | | container | CPU | `--gpu` |
  |---|---|---|---|
  | packed without hints | 0.06 % | 7 MB/s | 28 MB/s |
  | packed with `--hints` | 1.79 % | 13 MB/s | 106 MB/s |

  Hints (the winning scale candidate of each sub-block) cost 1.7 % of the files and make the GPU restore 3.8x
  faster: worth it for a copy people download and rebuild, not for an archive.

**When it is not worth it:**

- You have a single quant file and not the original weights: there is nothing to predict it from.
- Bandwidth and disk are cheap for you and restore time matters: the simpler deduplication methods restore about
  3x faster.
- You cannot be sure the reference weights will stay available, byte for byte, for as long as the container.

## Install and use

Moved to their own pages: [Install](getting-started.md#install), [How-to guides](how-to.md),
[Commands](commands.md), [Python](python.md), [Questions and problems](faq.md).

## Whole repositories

A share of the original size, lower is better. Every file was rebuilt with the same SHA-256.

| what | result |
|---|---|
| 11 public Hub repositories, 109 GB, the original float weights named as the reference | 14.6 % of raw; Hugging Face Xet (its own tool) 81.3 % |
| seven importance-matrix repositories of three uploaders, 6.5-25.3 GB, original weights and matrix named | 0.03-0.15 % of raw; 12 whole-repository runs, 882 file rebuilds, all byte-identical ([the last run of each](../benchmarks/7-matrix-repositories.txt)) |
| ggufpacker's own showcase repository (bartowski/Llama-3.2-1B-Instruct-GGUF) and a second one (Qwen2.5-1.5B) | float file kept inside: ggufpacker 11.26 / 9.51 %, mlcodec **9.72 / 8.25 %** (12.21 / 10.36 % before 0.2.11 stored the float file more compactly). Original weights named outside: mlcodec 0.03 %. Rebuild 1.4-1.7x faster than ggufpacker ([raw logs](../benchmarks/ggufpacker)) |

The 11 repositories one by one:

| repository | GB | files | mlcodec | Xet |
|---|---|---|---|---|
| CompendiumLabs/bge-large-en-v1.5-gguf | 2.57 | 4 | 0.02 % | 81.43 % |
| handy-computer/Qwen3-ASR-1.7B-gguf | 14.89 | 6 | 0.03 % | 90.43 % |
| openbmb/MiniCPM5-2B-GGUF | 9.28 | 3 | 0.03 % | 99.91 % |
| Serveurperso/OmniVoice-GGUF | 6.40 | 8 | 0.28 % | 88.88 % |
| unsloth/Qwen3.5-0.8B-GGUF | 14.08 | 25 | 1.28 % | 47.94 % |
| Qwen/Qwen2.5-1.5B-Instruct-GGUF | 13.32 | 9 | 1.57 % | 80.70 % |
| peculiar-ragdoll/Sharp-Spark-X2.5-4B-GGUF | 9.54 | 4 | 1.89 % | 82.74 % |
| turintech/gemma-4-E2B-it-Artemis-GGUF | 10.46 | 8 | 3.78 % | 67.76 % |
| prism-ml/Ternary-Bonsai-2-9B-gguf | 12.77 | 7 | 33.91 % | 79.16 % |
| ccore/Qwen3.5-4B-3D-Coder | 7.87 | 3 | 55.72 % | 98.66 % |
| HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced | 7.81 | 3 | 78.83 % | 98.69 % |
| **together** | **108.99** | **80** | **14.55 %** | **81.27 %** |

Eight of them end at 0.02-3.8 %. Three do not: one is a ternary model, stored in packings of its own fork, and for two the original weights of exactly this
fine-tune were not named, only those of the base model. The original weights are not counted in the sizes, and no importance matrix was
used. The total is a sum over three runs of 2026-12-03 (nine repositories in the first, Qwen2.5-1.5B and Ternary-Bonsai in later
runs with newer code); it was not measured again with this package. Raw lines:
[gguf-11-repositories.txt](../benchmarks/11-repositories.txt).

## Credit and prior art

mlcodec-gguf, its exact rebuild and the GPU restore were developed by Sofia Budman, independently. Related work that
came before:

- **ggufpacker** (llama.cpp discussion 25354, 2026-07-06) published the idea of a recipe instead of each quant file: it keeps the F16 file once, a recipe per quant and a
  correction, and rebuilds with the `llama-quantize` program; its packs are tied to one machine and build, by its
  own statement.
- **arXiv 2610.19498** (2026-10-14), "What You Sign Is Not What You Run: The Verifiability Gap in Quantized LLM
  Supply Chains" is about checking where a file comes from, the closest work to `verify`: it re-derives quant files bit for bit once the floating-point contraction setting and the per-tensor
  recipe are known.
- **ZipLLM** (arXiv 2505.06252): deduplication and XOR differences across a model hub; the restore-speed baseline above
  re-implements its method.

What this work adds: a rebuild that needs no uploader binary and no recorded build (the quantiser's search is
re-implemented and the build's fused arithmetic is found per tensor), the measured sizes above, and a GPU restore
that gives the same bytes.

Copyright (c) 2026 Sofia Budman.
