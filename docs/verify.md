# Is this GGUF really made from those weights?

*Author: Sofia Budman. Developed independently; prior art: ggufpacker (`attest` / `verify-attestation`) and arXiv 2610.19498.*

You download `model-Q4_K_M.gguf` from someone. It says it is a quantised version of a published model. `verify` checks
that: it takes the published weights, runs llama.cpp's quantiser on them again and compares every byte of every tensor.

```bash
mlcodec-gguf verify model-Q4_K_M.gguf --weights model.safetensors --imatrix model.imatrix --json report.json
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/gguf-verify-dark.svg">
  <img src="images/gguf-verify-light.svg" width="880" alt="The command verify makes every tensor again from the published weights and the importance matrix and compares every byte. The answers are EXACT with exit code 0, DIFFERS with exit code 1 and INCOMPLETE with exit code 2. The metadata is not checked.">
</picture>

Step by step with examples: [Check a downloaded file](how-to.md#b-check-a-downloaded-file).

`--weights` takes the `.safetensors` files, a folder of them, or a float GGUF. A matrix lying next to the file is found by
itself. Keep the model's `config.json` next to the weights: Llama 3 files hold a small table computed from it.

**The uploader does not have to take part.** No proof file, compiler or build is needed: the type of each tensor is read from
the file, and how the uploader's build rounds is found by search. ggufpacker instead attests a file when it is made, and its
README says quants built before the llama.cpp fix it relies on cannot be checked.

| answer | exit code | meaning |
|---|---|---|
| `EXACT` | 0 | every tensor is the quantiser's output for its own tensor of the weights, byte for byte (codes multiplied by a zero scale may differ, they change no weight; such blocks are counted) |
| `DIFFERS` | 1 | some blocks are not reproduced, or a tensor sits where another belongs; each is named |
| `INCOMPLETE` | 2 | nothing contradicts the claim, but some tensors could not be checked; each is named |

Exit code 3 is an error: a file is missing or is not a GGUF file. For scripts, see [the note on exit codes](commands.md#verify).

## How far it has been tried

Measured 2026-12-22 on 4-core cloud machines, against the published `.safetensors`: **24 of 24 files answer `EXACT`**,
every tensor, 14-479 s a file.

| uploader | model | files |
|---|---|---|
| unsloth (2026) | Qwen3.5-0.8B | UD-IQ2_XXS, IQ4_XS, Q4_K_M, Q8_0 |
| mradermacher (2024, i1) | Llama-3.2-1B-Instruct | IQ3_S, IQ4_XS, Q4_K_M |
| bartowski (2024) | Llama-3.2-1B-Instruct | Q4_K_M, Q6_K, Q8_0, IQ4_XS |
| bartowski (2024) | Llama-3.2-3B-Instruct, SmolLM2-1.7B-Instruct | Q3_K_L; Q5_K_M |
| bartowski (2024) | Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct, Qwen2.5-Coder-1.5B-Instruct | Q4_K_M; Q4_K_M; Q5_K_M |
| bartowski (2024) | gemma-2-2b-it | Q4_K_M, IQ3_M |
| bartowski (2024) | Phi-3.5-mini-instruct, with the matrix of the day the file was made | Q4_K_M |
| TheBloke (2023) | Mistral-7B-v0.1 | Q4_K_M |
| TheBloke (2023) | TinyLlama-1.1B-Chat | Q4_K_M, Q5_K_M, Q6_K, Q8_0 |

In five of them (unsloth Q4_K_M, TheBloke's TinyLlama Q5_K_M and Q6_K, Qwen2.5-3B and -7B) 8 to 4,000 blocks hold codes that differ but
are multiplied by a zero scale: the weights are the same either way, and the report counts these blocks. Most of the rules were found
on these very files: Qwen2.5-3B, SmolLM2-1.7B and Phi-3.5-mini (names of its fused tensors) first gave a false `DIFFERS`, since fixed. Six files were right at the
first try (both gemma-2, Mistral-7B, Qwen2.5-7B, Llama-3.2-3B, Qwen2.5-Coder). Other uploaders, families and years may still need
something this version does not know. Nothing above 7B parameters has been tried.

The other way round, on bartowski's Llama-3.2-1B-Instruct Q4_K_M: one bit flipped in each of 40 tensors - all 40 found, one block
each, no other tensor named; two layers' `ffn_up` swapped - both named; the same file against the weights of the *base* model
instead of Instruct - `DIFFERS`, no tensor exact.

## What it does not tell you

- **`DIFFERS` is not proof of tampering.** The wrong matrix, a fine-tuned copy of the weights or a quantiser build this version
  does not know give the same answer. A few blocks in a hundred thousand point to a build or an input; whole tensors to other weights.
- **A quant made with an importance matrix that was never published cannot be proven**: its matrix-made tensors come out as `DIFFERS`.
- **The matrix has to be the one that was used.** bartowski replaced the matrix of Phi-3.5-mini 26 days after uploading the quants: with
  the new one 128 of 197 tensors differ, 2-6 % of their blocks; with the first one, still in the repository's history, every block is
  re-derived. The report points to this when only matrix-made tensors differ and most of their blocks agree.
- **The metadata is not checked**: the chat template, the tokenizer and the hyper-parameters. A harmful chat template passes.
- **The weights themselves are not judged**, only that the quant comes from them.
- Tensors are matched by content. The layer number always has to agree with the name; the role inside the layer is checked for
  the usual names (`q_proj`, `up_proj`, ...) and otherwise reported as not checked.
- Accepted besides a plain copy, because llama.cpp's converters do it: the head orders of Llama-style `attn_q` / `attn_k` and of
  Qwen3.5's V heads, norms stored as `1 + w`, `-exp(A_log)`, weights read through an F16 file. Any other order is reported.
