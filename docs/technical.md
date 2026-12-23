# Format, restore pipeline, GPU exactness, limits

*Author: Sofia Budman. Developed independently; prior art: ggufpacker (llama.cpp discussion 25354) and arXiv
2610.19498, see [section 7](#7-credit-and-prior-art).* Plain-language introduction: [gguf/how-it-works.md](how-it-works.md).
Measurements: [sizes and speed](measurements.md).
Formulas and proofs: [MATH.md](mathematics.md) section 13. Python signatures: [API.md](https://github.com/sofffik/mlcodec/blob/main/docs/API.md) section 11.

Code: `mlcodec/gguf_repo.py` (container, pack, unpack), `mlcodec/gguf_parse.py` (strict GGUF reader),
`src_c/ggufq.c` + `mlcodec/_ggufq.py` (prediction, law searches, code packing; the only CPU implementation),
`mlcodec/_ggufq_gpu.py` (the same C functions compiled for an NVIDIA GPU), `mlcodec/__main__.py` (the `gguf-*`
commands).

## 1. The idea

A quantised GGUF tensor is a list of blocks of 32 or 256 weights. Each block holds a **law** (the fp16 scale `d`,
for some types a minimum, and per-sub-block integer scales and mins) and one small integer **code** per weight; a
weight's value is `a * q + c`, with `a`, `c` taken from the law (MATH.md 13.2). llama.cpp computes both from the
float tensor: first a scale search per sub-block gives the law, then every code is `rint((x - c) / a)` clamped to
its range.

Repo mode re-runs that computation on a **reference** copy of the same weights and stores only how the file differs
from what came out:

- **law residual**: the file's law integers minus the law the search predicts (MATH.md 13.4);
- **code residual**: the file's codes minus `clamp(rint((ref - c) / a))` computed with the file's *own* law
  (MATH.md 13.3).

Both are zero almost everywhere when the reference is the float tensor the quantiser read, so they compress to a
fraction of a bit per weight. Whether they are zero only decides the **size**; the rebuild is exact either way,
because pack and unpack compute the same prediction with the same code.

## 2. Container

One file holds any number of GGUF files of one repository (`gguf_repo._manifest`, `_validate`):

```
["FDLGGUF1"][blobs ...][JSON file table][BLAKE2b-8 of the table][table length u64]["FDLGGUF2"]
```

(Versions 5 and 6 end with `[JSON file table][length u64]["FDLGGUF1"]` instead, without the checksum.)

Container versions 5-8 are read; `pack` writes 5 or 6 (6 when `external` is used), 7 (checksummed file table,
integer-coded residuals, law forms) or 8 (column orders, an outside file's header as the zstd dictionary). Each
GGUF file is a list of **segments** that together cover its bytes:

| segment | holds |
|---|---|
| header / gaps | the non-tensor bytes (metadata, tokenizer, padding), zstd with a reference header as raw dictionary |
| link | a tensor byte-identical to one already stored, in any file |
| seat | the **finest** occurrence of a tensor (name and element count) in the repository, stored on its own: a float with mlcodec-gguf's float coder, a quant with zstd; never predicted, so predictions never chain |
| `q` | a quantised tensor predicted from its seat or an external reference: law residual + code residual, each coded by the integer coder (`rc` / `lc` flags) or zstd, whichever is smaller; the fused-arithmetic mask `fz`; the search variant |
| `ext` | bytes of a file named with `--external`: not stored, read from the user's copy |

"Finest" follows `gguf_repo.FINE`: F32 > BF16 > F16 > Q8_0 > Q6_K > Q5_K > ... A tensor is never predicted from a
coarser one. External references may be another repository's GGUF files or the model's original `.safetensors`
(F32 / F16 / BF16); tensors are paired by a measured sample, not by name (MATH.md 13.8-13.9). Each external file is
recorded by size and SHA-256 and checked before use.

## 3. Law prediction: re-running ggml's search

`src_c/ggufq.c` contains a transcription of ggml's scale searches (`make_qkx2/3`, `make_qx_quants`,
`make_q3_quants`, `make_qp_quants`, the IQ4 searches) in float32 with ggml's order of operations, and
`nearest_int` as ggml writes it (round half to even through `1.5 * 2^23`). Three search variants exist, because
ggml runs different searches in different situations:

- the plain search (no importance matrix);
- the **importance-matrix search**, when the uploader quantised with an imatrix; the matrix is then stored in the
  container (`--imatrix`). The matrix file holds a sum and a count for each column. llama.cpp quantises with
  sum / count; the four unsloth/Qwen3.5-0.8B quants checked were made with **(sum + 1) / (count + 1)** instead (found
  2026-12-22: 77,646 of 7.6 million blocks missed with the first, 0 with the second; one repository checked). The
  packer tries both on a sample of the tensors with the smallest matrix values, where they differ. If the second fits
  better, the container keeps the matrix with 1 already added to every sum and count: the format does not change and
  older readers restore it (`imatrix.smoothed`, `_build_vote`, `tests/test_gguf_smoothing.py`);
- for the 32-weight types (Q4_0 / Q4_1 / Q5_0 / Q5_1) with a matrix, a search that also decides the codes.

The packer tries the candidates on a tensor's first chunk and records the one that reproduces it.

**Fused multiply-add sites.** ggml is normally compiled with floating-point contraction on, so in some places
`a * b + c` is rounded once (fused) instead of twice. Which places depends on the compiler and the build. A float
result that differs in its last bit can flip a `nearest_int` and with it a whole block's law, so this matters for
exactness. `ggufq.c` therefore writes every possibly-fused operation out as an explicit choice, and a 64-bit mask
`fz` selects, site by site, fused (`fmaf`) or not. The sites are listed above `ZB` in `ggufq.c` (the sum of x^2,
each `nearest_int`, each least-squares sum, ...). The packer tries `fz = 0` and the masks of the builds found so
far (`_ggufq.FZ_TRY`: plain arithmetic, `FZ_GCC`, `FZ_GCC_B`) and stores the winner per tensor. The C library itself
is built with `-ffp-contract=off -fno-fast-math` (`build_lib.py`), so the only fused operations are the ones the
mask asks for, and every machine computes the same bits. An AVX2 path evaluates 8 sub-blocks at once, operation for
operation as the scalar code (no reassociation), and is tested to give the same bits (`tests/test_ggufq_x8.py`).

**Conditioning on the file's own `d`.** If the predicted block scale `d` is wrong, every integer scale of that
block would come out wrong too. So `d` (and `dmin`) is predicted and stored first; for blocks where it differs,
the integer scales are re-derived against the `d` the file really holds. Both sides know which blocks those are,
so the choice costs no bits (MATH.md 13.4).

**Codebook types (IQ1 / IQ2 / IQ3).** These are re-quantised exactly by the ported ggml routine where a sample
shows that works (`_code_cbx`), and otherwise coded as signs and ranks of codebook rows against the reference
(`_code_cbook`). `--hints` stores the winning scale candidates of re-quantised codebook tensors for a faster rebuild
(see the limits).

## 4. Restore pipeline

`gguf_repo.unpack` (`_unpack`):

1. Read and validate the file table (the container is treated as untrusted: every offset, length, seat and flag is
   checked); check external files by size and SHA-256 (`--check-external first` does it before any work).
2. Create every output file at its final size and memory-map it.
3. **Pass 1**: segments stored on their own (headers, seats, zstd segments) are decoded, on threads.
4. **Pass 2**: predicted segments. Per chunk of up to 2^15 blocks: read the reference values (decode the seat or
   the external tensor, convert to float32), run the law search with the tensor's variant and `fz`, add the law
   residual, write the law into the blocks, predict the codes from that law and the reference, add the code
   residual, pack the codes into the blocks. A job waits only for its own reference segment, not for the whole
   of pass 1; the largest jobs start first, on a shared thread pool.
5. **Pass 3**: links (copies of bytes already written; a link target is never a link).
6. **SHA-256** of every file, computed while it is written, compared with the stored hash. A mismatch removes the
   file and raises `ValueError`; so does any other failure (a damaged container, a wrong external file, a full
   disk): no half-written file is left under a real name.

Measured (2026-12-19, three models with three quants each, AMD EPYC 7B12, 8 vCPU): the restore ran at 166-200 MB/s
without the original weights and 150-159 MB/s with them. A profile of the previous version on Qwen2.5-1.5B put
about 50 % of the thread-time in the law search, 25-30 % in the code decode, 6-8 % in reading reference values,
5-8 % in unpacking residuals and 4-5 % in SHA-256.

## 5. GPU restore (`--gpu`)

`unpack(gpu=True)` / `unpack --gpu` moves two parts of pass 2 to an NVIDIA GPU through CuPy:

- the law searches of Q2_K, Q3_K, Q4_K, Q5_K and Q6_K (plain, fused-mask and importance-matrix variants);
- the code decode of Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K.

Everything else (codebook types, IQ4, the 32-weight matrix search, zstd, the integer coder, SHA-256) stays on the
CPU, as does everything when CuPy or a device is missing.

**Why the GPU gives the same bytes.** The CUDA source is not a port. `_ggufq_gpu.gpu_source()` cuts the needed C
functions (`law_pred_sm`, `law_cheap_sm`, `law_pred_fz`, `law_pred_w`, `predict`, `predict_q`, `put_codes`,
`law_put` and what they call) **verbatim out of `src_c/ggufq.c`**, adds two small kernels and compiles them with
NVRTC and `--fmad=false -ftz=false -prec-div=true -prec-sqrt=true`:

- `--fmad=false` stops the CUDA compiler from fusing `a * b + c` on its own, the same rule as `-ffp-contract=off`
  in the C build; the `fmaf` calls that the `fz` mask selects stay fused, exactly as on the CPU;
- `-ftz=false`, `-prec-div=true`, `-prec-sqrt=true` keep denormals, division and square root IEEE-exact;
- the AVX2 helpers are replaced by stubs that send each block down the scalar path, which gives the same bits as
  the AVX2 path (`tests/test_ggufq_x8.py`).

One source for both, so they cannot drift apart. `tests/test_ggufq_gpu.py` compares the GPU with the C library on
every law search and decode type (passed on an RTX 4050 laptop GPU, 2026-12-19: "laws of 5 types, decode of 10
types"). And the final SHA-256 check still runs, so a GPU fault can only fail a restore, never return a wrong file.

**Speed** (measured 2026-12-19, Colab, Tesla T4 + 8 vCPUs, the three sets of section 1, two runs each, every file
EXACT): without weights 99-111 MB/s on the CPU, **308-315 MB/s** with `--gpu` (2.8-3.2x); with the original weights
91-99 MB/s on the CPU, **249-305 MB/s** with `--gpu` (2.6-3.3x).

A chunk of a K-type segment is rebuilt in one kernel (`k_full`, `Gpu.restore`): the law search, the stored law
difference added, the scales re-derived where d was not predicted right (`_lawfull`), the law bytes written, then
the codes. Nothing goes back to the CPU between those steps. Pass 2 runs the segments in file order, all files at
the same pace, so each file's SHA-256 (hashed in file order while the restore runs) follows the writes.

Profile of the GPU restore before these two changes (T4, the three sets): the final wait for SHA-256 was 25-32 % of
the time, the CPU scale re-derivation and its transfers up to half. After them the restore is 1.08-1.47x faster
(1.17-1.21x without weights). What is left is the SHA-256 itself: one sequential stream a file, about 300 MB/s on
that CPU (no SHA instructions), so the largest file (Qwen Q6_K, 1.27 GB) needs about 4.2 s of a 7.5 s restore.
Faster would need a CPU with SHA instructions or a container that checks pieces in parallel (a format change). The reference of a K-type segment goes to the GPU
as the file holds it (f32, f16 / bf16 bits, K-quant blocks) and is converted or dequantised there; copies go through
per-thread pinned buffers on per-thread streams. The first run on a machine compiles the CUDA code once (about 80 s on the T4;
CuPy caches it).

**Against the ZipLLM method on the same machine** (Colab T4 + 8 vCPU Intel Xeon @ 2.00 GHz, no SHA instructions,
2026-12-20; the re-implementation of section 6, which hashes in memory and writes nothing): ZipLLM-method 251-269
MB/s; mlcodec-gguf with `--gpu` 253-312 MB/s without weights (0.94-1.24x of it) and 208-281 MB/s with them
(0.77-1.11x); mlcodec-gguf on the CPU 88-107 MB/s. The 532-551 MB/s of section 6 was the AMD EPYC machine, whose CPU has
SHA instructions.

**Codebook types on the GPU.** `k_requant` (`Gpu.requant`) runs `cx_block`, `cx1_block` and `iq4_block`, cut verbatim
from `src_c/ggufq.c`, one thread a block; the quantiser tables the C library prepares (`gq_cbx_tables`) are copied to
the device once a type. `cx_best` takes its plain float search there (its fast path keeps doubles, slow on most GPUs):
the same bytes. The CUDA code is compiled through NVRTC directly (`compile_module`), not CuPy's `RawModule`, which adds
`-ftz=true` after the caller's options: a GPU that flushes subnormal floats got IQ3_S blocks with weights near 1e-22
wrong. Measured on the Llama-3.2-1B i1 set above: 7 -> 28 MB/s without hints, 13 -> 106 MB/s with them.

**Codebook types on the CPU (2026-12-22).** The search runs on AVX2 lanes; 64-bit ARM runs the same source on pairs of
NEON registers (`src_c/x8_neon.h`), which also moved the K types there off the scalar code.
- *Neighbour rows* (`cx_near_x8`): a level has 2 or 3 bits, so four 16-entry tables hold every possible term of a group's
  distance. Byte shuffles add them up for 32 rows at a time in 16-bit fixed point, and only rows within a proven
  margin of the smallest sum get ggml's own float distance: on real blocks one row is left in 97-99 % of the calls. The
  look-up technique is known from vector search (PQ fast-scan, Andre et al.). Lists of 16 rows at most are scored
  directly in ggml's arithmetic (`cx_short_x8`).
- *Scale candidates* (`cx_cands_x8`), the 16 trials of IQ4 and the splits of IQ1 run one a lane, each lane in the scalar order
  of operations, and are compared in ggml's order.

`tests/test_ggufq_lanes.py` compares lanes and scalar code: every type, the known builds and random fused-product masks, ties, zeros,
tiny and large values. One thread, real blocks, MB/s of quant file, before -> after:

| | EPYC 9V74 | with a hint | Neoverse-N2 | with a hint |
|---|---|---|---|---|
| IQ1_S | 1.3 -> 2.9 | | 1.1 -> 1.8 | |
| IQ1_M | 0.7 -> 1.7 | | 0.6 -> 1.1 | |
| IQ2_XXS | 1.6 -> 3.2 | 4.1 -> 9.4 | 0.9 -> 1.6 | 2.2 -> 5.6 |
| IQ2_XS | 1.3 -> 3.0 | 6.6 -> 13.6 | 0.7 -> 1.5 | 2.7 -> 8.8 |
| IQ2_S | 2.8 -> 5.2 | 13.5 -> 20.6 | 2.3 -> 2.5 | 9.6 -> 15.0 |
| IQ3_XXS | 1.2 -> 2.4 | 10.8 -> 18.8 | 1.0 -> 1.2 | 8.8 -> 13.8 |
| IQ3_S | 2.0 -> 4.0 | 12.0 -> 21.3 | 1.6 -> 2.1 | 9.4 -> 15.4 |
| IQ4_NL | 7.4 -> 53.4 | | 4.3 -> 18.3 | |
| IQ4_XS | 6.9 -> 50.2 | | 4.0 -> 17.3 | |
| Q2_K law, matrix | 3.7 -> 14.2 | | 2.4 -> 5.3 | |
| Q3_K law, matrix | 9.0 -> 43.7 | | 5.8 -> 19.3 | |
| Q4_K law, matrix | 26.2 -> 26.1 | | 3.4 -> 10.7 | |
| Q6_K law, matrix | 164 -> 165 | | 12.4 -> 57.2 | |

The GPU decodes only the K types: the 32-weight types
(Q4_0-Q8_0) decode at 0.5-3 GB/s on the CPU and need no law search, so moving their reference to the GPU only costs
(measured slower on SmolLM2-360M, whose 960 columns make llama.cpp write Q5_0 / Q8_0).

## 6. Limits

- **A container needs its references.** A container packed with `--external` restores only with the same files,
  byte for byte (checked by size and SHA-256). `mirror` records them in `MIRROR.json`.
- **Restore is CPU-heavy.** Measured on the same 8-vCPU machine: mlcodec-gguf 13.7-19.5 s per set of three quants
  without weights, against 4.3-6.3 s (532-551 MB/s) for a re-implementation of the ZipLLM method (tensor-level
  deduplication, XOR against the same-named tensor, zstd -19): about 2.6-3.2x slower. On an Intel Xeon machine
  without SHA instructions our restore was about 2x slower again.
- **Size depends on matching the uploader's quantiser.** A build whose fused sites match none of the stored masks,
  or a quantiser version whose search differs, leaves more non-zero residuals: the file is still rebuilt exactly,
  only the container grows. GGUF types the strict parser does not know are stored whole with zstd.
- **IQ3_S hints of containers packed before 0.2.13** were laid out by the packing machine's thread split and cannot
  be read back reliably: the reader ignores them and runs the full search (same bytes, slower). Fixed for new packs.
- **Format**: format 1 (frozen 2026-12-03) ends at `FDLGGUF1` version 7. Version 8 is format 2, not frozen, written
  only with `--format2` / `pack(format2=True)`, for stored column orders, an outside header or K types read through F16; a format-1
  reader refuses it.

## 7. Credit and prior art

mlcodec-gguf, the exact rebuild (law prediction with per-tensor fused-arithmetic masks, the importance-matrix and
codebook searches), the measured sizes, and the GPU restore were developed by **Sofia Budman**, independently.
Storing a recipe instead of each quant file was published before; this work is not the first:

- **ggufpacker** (MIT; llama.cpp discussion 25354, 2026-07-06): stores the F16 file once, a recipe per quant file
  and a zstd correction, and regenerates the quants by calling `llama-quantize`; by its own statement its packs
  are tied to a machine and build, and the F16 must be in the pack. The same author's llama.cpp PR 25353 identifies
  floating-point contraction as the cause of quant differences between builds.
- **arXiv 2610.19498** (2026-10-14), "What You Sign Is Not What You Run: The Verifiability Gap in Quantized LLM
  Supply Chains": about checking where a file comes from, not about storing recipes; the closest work to `verify`. With the contraction setting and the per-tensor recipe known, quant files re-derive bit for bit.
- **ZipLLM / BitX** (arXiv 2505.06252): tensor-level deduplication with XOR differences and zstd across a hub; used
  here as the restore-speed baseline (re-implemented, same machine).

What differs here: no uploader binary and no recorded build is needed (the search is re-implemented and the
build's fused sites are found per tensor by search and stored), the float source can stay outside the container
(the original `.safetensors`), and the restore can run on a GPU with the same bytes. See also
[PRIOR_ART.md](https://github.com/sofffik/mlcodec/blob/main/docs/PRIOR_ART.md).

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence
([LICENSE.md](../LICENSE.md)).
