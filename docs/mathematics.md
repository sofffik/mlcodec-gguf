# The mathematics of the GGUF recipes

The notation and the float coder are in [mlcodec's mathematics](https://github.com/sofffik/mlcodec/blob/main/docs/MATH.md); sections named here without a link are found there.

`src_c/ggufq.c`, `mlcodec/_ggufq.py`, `mlcodec/gguf_repo.py`, `mlcodec/gguf_parse.py`.

## 13.1 Problem

A GGUF quantiser repository holds the same weights many times: once in float (F32 / F16 / BF16) and in a dozen
block-quantised forms. Each quantised tensor is, up to the quantiser's choices, a function of the float tensor.
Store the float tensor once and each quantised tensor as its difference from a prediction made from the float
tensor.

## 13.2 The block law

A quantised tensor is a sequence of fixed-size blocks of 32 or 256 weights. Each block holds *codes* (one small
integer per weight) and a few header fields that say how codes become values. This document calls those fields
the **law** of the block. For the affine types (`law`, `ggufq.c:175-236`)

$$\text{value}_w = a_w\, q_w + c_w,$$

with $(a_w, c_w)$ derived from the law, for example:

| type | law fields | $a_w$ | $c_w$ |
|---|---|---|---|
| Q8_0 | $d$ (fp16) | $d$ | $0$ |
| Q4_0, Q5_0 | $d$ | $d$ | $-8d$, $-16d$ |
| Q4_1, Q5_1 | $d$, $m$ | $d$ | $m$ |
| Q4_K, Q5_K | $d$, $d_{\min}$, 8 six-bit scales $\sigma_j$ and mins $\mu_j$ | $d\,\sigma_j$ | $-d_{\min}\mu_j$ |
| Q6_K | $d$, 16 int8 scales | $d\,\sigma_j$ | $-32\,d\,\sigma_j$ |
| Q3_K | $d$, 16 six-bit scales | $d(\sigma_j-32)$ | $-4a_w$ |
| Q2_K | $d$, $d_{\min}$, 16 four-bit scales and mins | $d\,\sigma_j$ | $-d_{\min}\mu_j$ |

IQ4_NL and IQ4_XS use a fixed non-linear table: value $= a_w \cdot \text{KV4}[q_w]$ (`ggufq.c:22`, `323`). IQ3_S
uses 256 sign bits and 64 nine-bit indices into a 512-row grid of 4-vectors (`ggufq.c:228-234`, `324-328`).

## 13.3 Predicting the codes

`predict` (`ggufq.c:264-293`), given the block's own law and the reference values $\rho_w$ (float32):

$$p_w = \operatorname{clamp}\Bigl(\operatorname{rint}\Bigl(\frac{\rho_w - c_w}{a_w}\Bigr),\ \text{lo},\ \text{hi}\Bigr) \quad (a_w \ne 0), \qquad p_w = 0 \text{ otherwise};$$

for the IQ4 types $p_w = \arg\min_k \lvert \rho_w - a_w\,\text{KV4}[k]\rvert$; for IQ3_S the sign bit is
$[\rho_w<0]$ and the grid index is looked up from the nearest odd lattice point of $\lvert\rho\rvert/a$ in a
precomputed table of nearest grid rows (`lut3`, `ggufq.c:238-253`).

**Residual stored:** $e_w = q_w - p_w$ (`gq_encode`, `ggufq.c:295-304`), zigzagged (`gq_zig`, `_ggufq.zig`;
folded $e \mapsto (e \ll 1) \oplus (e \gg 15)$ as 16-bit; `src_c/ggufq.c:791-800`), $n_{\text{blk}} \cdot n_c$
values in all ($n_c$ = codes per block, `nc`; `nc = wpb` except 320 for IQ3_S, `NCODE`), as bytes (or 16-bit words
when any folded value exceeds 255; segment `wide`), then coded by `_res_pack` (`mlcodec/gguf_repo.py`,
`_code_quant`; `_res_unpack` reads it back):

- the **integer coder** `mlcodec.ints.encode(..., stride=0, threads=..., copy=False)` (`fdli`, section 15;
  `copy=False`: no search for repeated runs and no longer pieces, section 15.10, 15.14; a residual stream has no
  repeats worth it and the search costs time);
- a stream **under $2^{20}$ values is coded both ways and the smaller kept**: integer coder vs zstd -9
  (`zc_plain`) of the raw stream; a stream at or above $2^{20}$ values keeps the integer-coder output unless
  zstd is smaller when `both` is set (the law case; `_res_pack` `both`); an empty stream, or the `fdli` library
  being unavailable, falls back to zstd (`_res_pack`);
- segment flag **`rc`** marks an integer-coder stream; a `q` segment **without `rc` reads as zstd** (containers
  written before this change read as before; `_res_unpack` reads `coded`; code residuals `uint8`, or `uint16`
  when `wide`, `s["wide"]`; `_res_unpack` dtype).

**Why the integer coder wins on code residuals:** fractional bits a symbol and contexts, where zstd's byte coder
has a floor near one bit a byte unless it finds matches. Measured on synthetic residual streams
(laptop): at 95 % of codes exact **0.470** bits a weight against **0.747** for
zstd -9, encode **355** against **92** MB/s; at 99 % **0.124** against **0.206**; at 85 % **1.074** against
**1.524**. On the fake test files the code-residual part of a file fell **38-40 %** (**2.50 -> 1.55 %**,
**2.69 -> 1.61 %**, **1.57 -> 0.95 %** of the file; `tests/test_gguf_law.py`, fake files).

**Pack speed against a reference** (laptop, fake files of **38-55 MB**):
Q6_K **20.6 -> 31.9** MB/s, Q4_K **12.1 -> 15.7** MB/s. Before: zstd -9 of the residuals **26 %** of pack time,
numpy passes over the residuals **31 %**, law prediction **35 %**. After: the law prediction (the scale search and
the full law prediction) is **48-60 %** of pack time — that is what is left.

On the measured repositories the residual is zero for 94-100 % of the codes.

## 13.4 Predicting the law by re-running the quantiser's scale search

With codes at a fraction of a bit, the law bytes dominated: 86 % of what was left.
So the law itself is predicted: run ggml's own scale search on the *reference* values and store only the
difference (`ggufq.c:334-346`).

*Canonical law integers* (`nlaw`, `law_get`, `law_put`, `ggufq.c:347-467`): each law is unpacked to a vector of
uint16 (fp16 bit patterns of $d$, $d_{\min}$; the scale and min integers).

*The search* (`ggufq.c:469-581`), transcribed from ggml-quants.c, in float32 with a fixed order of operations.
For a sub-block $x_1..x_n$ with weights $w_i$ and $n_{\max}$ levels, `make_qkx2`:

- for each candidate inverse scale $\iota = (r_{\min} + r_\Delta\, k + n_{\max})/(\max - \min)$,
  $k = 0..n_{\text{step}}$: $l_i = \operatorname{clamp}(\operatorname{nearint}(\iota\,(x_i - \min)),\,0,\,n_{\max})$;
- weighted least squares for the scale and the minimum given the $l_i$:

$$D = \Sigma_w \Sigma_{wl^2} - \Sigma_{wl}^2, \qquad \text{scale} = \frac{\Sigma_w\Sigma_{wlx} - \Sigma_{wx}\Sigma_{wl}}{D}, \qquad \text{min} = \frac{\Sigma_{wl^2}\Sigma_{wx} - \Sigma_{wl}\Sigma_{wlx}}{D};$$

- keep the candidate with the smallest weighted error (squared, or absolute for Q2_K).

`make_qx` (Q6_K) and `make_q3_quants` (Q3_K) are the corresponding scale-only searches. `nearint` is ggml's
round-half-even through the constant $12582912 = 1.5\cdot 2^{23}$ (`ggufq.c:383-388`). The block's $d$ is then the
largest sub-block scale divided by the integer range, rounded to fp16 (`f2h`, `ggufq.c:360-377`), and each integer
scale is $\operatorname{nearint}(\text{range}\cdot\text{scale}_j/\text{scale}_{\max})$ (`law_pred`,
`ggufq.c:659-752`).

*Conditioning on the file's own $d$* (`law_cond`, `ggufq.c:618-657`; `_lawfull`,
`mlcodec/gguf_repo.py:199-213`). The first `nhead` law integers ($d$, and $d_{\min}$ where present) are predicted
and differenced on their own. For blocks where that head was predicted wrong, the scale integers are re-derived
against the head the file really holds, $\sigma_j = \operatorname{clamp}(\operatorname{nearint}(\text{scale}_j/d))$,
because one differing bit of $d$ otherwise moves every scale of the block. Both sides can compute which blocks
those are from the head alone, so the choice costs no bits.

**Law residual stored:** actual minus predicted law integers (int32 difference), zigzag (32-bit map
$d \mapsto (d \ll 1) \oplus (d \gg 31)$, truncated to 16 bits; `gguf_repo.py`, `_code_quant`), **one plane per
law integer** (`nl` planes, `nl * nblk` values; `nl` = `nlaw`, `gq_nlaw`, `_ggufq.nlaw`; 0 = law not predicted),
as bytes (or 16-bit words when the largest folded value exceeds 255; segment `lwide`; the attempt is made only
when that largest value is below $2^{16}$), then `_res_pack(..., both=True)`: **always coded both ways and the
smaller kept** — integer coder `mlcodec.ints.encode(..., stride=0, copy=False)` vs zstd -9; segment flag **`lc`**
marks an integer-coded law stream, a `q` segment without `lc` reads law residuals as zstd (`_res_unpack`;
containers written before read as before); or the **plain law bytes under zstd when that is smaller**
(segment `lawp` = 1 marks the law-residual form, 0 = plain law bytes); `_lawfull` conditioning (above) is
unchanged. (`gguf_repo.py`, `_code_quant`; `_res_pack`.)

**Why law residuals are always tried both ways, not decided by the integer coder alone.** The law residual stream
is several unlike components one after another, and the integer coder builds one set of tables per $2^{18}$
values, so on small tensors it mixes them; alone it was **up to 6x larger** than zstd there (**0.35 % -> 2.11 %**
of the file in `tests/test_gguf_law.py`, fake files); code residuals are one homogeneous stream. (`_res_pack`.)

## 13.5 Exact rebuild

**Claim.** `unpack` reproduces every file byte for byte.

*Proof sketch.* For a quantised tensor (`gguf_repo.py:683-717`): (1) the reader computes `lawpred(ref)`; adds the
stored differences of the head columns, obtaining the file's own head; (2) computes the same mask and the same
conditional re-derivation as the writer, since both depend only on (ref, head); adds the stored differences of the
remaining columns, obtaining the whole law, and writes it into the block (`law_put` is the inverse of `law_get` on
canonical integers); (3) computes $p$ from that law and the reference, exactly as the writer did, and sets
$q = p + e$; `put_codes` is the inverse of `get_codes`. Every step on the reader's side is the same C function on
the same inputs as on the writer's side, so a *wrong* prediction costs size, never exactness (`ggufq.c:338`). The
functions use only IEEE float32 operations in a fixed order and are built with `-ffp-contract=off` and no
fast-math (`build_lib.py:69`), so writer and reader may be different machines. Finally the SHA-256 of each rebuilt
file is compared with the stored one (`gguf_repo.py:734-739`), so a violation of any assumption is detected.
$\square$

I did not verify the transcription of ggml's search against ggml itself; that affects only how often the
prediction is right. Two things the determinism argument assumes and the code does not enforce: `rintf` rounds to
nearest-even only in the default rounding mode, and the lazy table `LUT3` must be initialised before threads start
(`gq_init`, `ggufq.c:255`; the Python wrapper calls it at load, `mlcodec/_ggufq.py:32`).

## 13.6 Seats, links, float files

`pack` (`mlcodec/gguf_repo.py:372-481`):

- **Seat.** Every tensor, identified by (name, element count), gets one reference seat: its finest occurrence
  anywhere in the repository, ranked by the table `FINE` (F32 above BF16 above F16 above Q8_0 above Q6_K ...),
  then float before quantised, then larger. A seat is stored on its own (a float seat as an fdl4 stream, a
  quantised seat under zstd) and never predicted, so references never chain. A seat per tensor rather than one
  reference file per repository handles repositories with several models or with no float file.
- **Link.** A tensor whose bytes equal (SHA-256) a tensor already stored is a pointer.
- **Float tensor against a float or quantised seat** (`fx`): the XOR of its bit pattern with the seat's values
  rounded to its type (`float_bits`, `gguf_repo.py:270-279`), under zstd; if fewer than half of the XOR words are
  zero and a plain fdl4 stream is smaller, that is used instead.
- **Quantised tensor against its seat** (`q`): sections 13.3-13.4; if fewer than half of the residuals are zero and
  plain zstd is smaller, plain zstd.
- **Repacked types** `Q4_0_4_4` etc. are de-interleaved to standard blocks first; the XOR constant (`0x88` or 0)
  the repacker applied is found by trying both (`gguf_repo.py:489-497`).
- **Everything else** (headers, metadata, padding, unknown types, files the strict parser rejects): zstd, with the
  first file's header as a raw dictionary for the other files' headers.

**Three-pass unpack** (`gguf_repo.py:609-746`): pass 1 writes every segment that is stored on its own, which
includes every seat; pass 2 writes dictionary-compressed gaps and every segment predicted from a seat (all seats
exist by now); pass 3 copies links (a link's target is never a link). Dependencies between files are closed
transitively before starting (`gguf_repo.py:623-632`). The manifest is validated as untrusted input
(`_validate`, `gguf_repo.py:565-606`).

## 13.7 Cost and limits

The entropy coder for residuals is the project's own integer coder `mlcodec.ints` (`fdli`, section 15,
`_res_pack`, section 13.3-13.4; `copy=False`), or zstd -9 when that is smaller; coded streams are marked `rc` /
`lc`, streams without those flags read as zstd. Everything else (header, metadata, padding, float XOR words,
plain law bytes, plain-zstd fallback tensors, seats stored on their own) is zstd.
Types with a code predictor: Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K..Q6_K, IQ4_NL, IQ4_XS, IQ3_S; with a law
predictor: all of those except the three IQ types (`nlaw`, `ggufq.c:347-356`). A quantised seat cannot be finer
than itself: a repository without float files stores its finest quant at zstd size.

## 13.8 References from another repository (container version 6)

`pack(paths, out_path, ..., external=...)` (`mlcodec/gguf_repo.py`; `external`: paths of GGUF files that are **named
in the container but not stored in it**, or **`.safetensors` files** (section 13.9); entries already in `paths`
are dropped; file names (basenames) must be unique across `paths + external`, and an external file may not share
a name with a packed one) takes tensors from **another repository** as prediction references. A reference still never chains within the stored part (section
13.6); external files add reference sources, they do not take local seats.

**Manifest version.** `manifest["version"] = 6 if external else 5`, decided **after** dropping `external`
entries that are in `paths`. **With no external file, a version-5 container is written, unchanged.** `_validate`
reads `version` 5, 6 and 7 (anything else -> `ValueError`); `"ext"` / `k: "ext"` require version 6; version-7 segments
(`rc`, `lc`, `lawp` 2, `pm` / `pc`) require version 7.

**What is stored for an external file** (a manifest `files` entry after all packed files, in the order given):

| field | meaning |
|---|---|
| `name` | basename of the external file |
| `size` | file size in bytes |
| `sha256` | SHA-256 of the whole external file (`_sha` over it), hex |
| `"ext": 1` | marks the entry as external; the file is not in the container |
| `segs` | the segment layout of the external file, for locating tensors: `[{"k": "ext", "len": n}, ...]`, one segment per gap and per tensor, lengths adding to `size`. **No blobs are stored.** The **segment kind `"ext"`** marks bytes not stored in this container; `_validate` requires every segment of an `ext` entry to be `k: "ext"`, and `k: "ext"` nowhere in a stored file; a `link` may target a `k: "ext"` segment, and `_seat_bytes` size checks apply to it |

**What is not stored:** the external file's bytes. The reader supplies the external files at unpack time. The file
is read while packing (memory-mapped; tensors read from it as reference values; `FINE`-ranked like any local
tensor for `xseat`), but nothing of it is written into the container.

**The three ways a tensor of a packed file can use an external tensor** (`xseat`: per tensor `(name, n)`, the
**finest external occurrence**, `_seat_key` ranking as section 13.6; `xs`):

1. **A link (same bytes).** Tensor not already linked to a stored tensor, same type and byte length as the
   external tensor (`xs[1][1] == ty`, `xs[1][4] == nb`), and same SHA-256: `k = "link"`, `f` = external file
   index, `s` = external segment index; nothing is stored. A local `seen` match inside the container is tried
   first. (If the **local seat itself** is byte-identical to an external tensor of the same type and size, the
   local seat is coded against the external one rather than stored on its own, or plain zstd; and a same-type
   same-size external tensor is preferred for prediction over the local seat.)
2. **A seat coded against the external tensor.** A tensor that is itself the chosen local seat (`is_seat`) is
   first tried **against the external tensor** (`predicted(xs[0], xs[1], ..., "outside")`); if `predicted`
   succeeds it is **not stored as a plain seat on its own**: a quantised seat is `q`, a float seat `fx`,
   referencing the external tensor (`rf` / `rs` / `rt`, `rf` pointing at `ext` segments); a float seat can
   instead be `mlc` stored on its own when that is smaller (then it is a seat stored on its own, not external).
   `_validate` explicitly permits a seat stored on its own (`z`, `mlc`, `ext`) or a `q` / `fx` segment whose own
   `rf` points at an external file ("a seat must be stored on its own, or coded against an external file"). (A
   seat with no external match is still stored on its own, section 13.6.)
3. **A non-seat quant coded against the external tensor.** A quantised tensor that is **not** a seat (not
   `is_seat`, not the byte-identical-link case above; `k = "q"`, type in `BLOCK`, both external and local
   reference usable) can be coded against the **external** tensor instead of the local seat. `_validate`
   `outside(seat)` allows it; `_seat_bytes` checks seat size. **The rule that chooses between the external tensor
   and the local seat:** both are tried on a
   **sample from the middle** of the tensor — `m = min(nblk, max(64, (1 << 18) // wpb))` **blocks**
   (`m * wpb` weights; `m * nc` codes; at least 64 blocks; `2^18 // wpb` = blocks in 2^18 weights; `wpb` = weights
   per block; `nc` = codes per block; `i0 = (nblk - m) // 2`, i.e. `m` blocks starting in the middle; `nblk` =
   blocks in tensor) — re-coding the same sample blocks against each reference with `gq_encode` (`GQ.encode(ty,
   smp, ref, threads)`); **the reference that predicts more codes exactly wins** (count of zero residuals; strict
   `hx > hs`, tie keeps the local seat; `hs` = against local seat, `hx` = against external). Only when the external
   wins is the tensor coded against it. Both references must be usable (`FLOAT` or supported quant type).
   **Cause this rule repairs** (measured on the fake files of `tests/test_gguf_repo.py`, cases after
   "references from ANOTHER repository"): with an external float file and a local Q5_K seat, the Q4_K went through
   the Q5_K (**85.0 %** of codes exact) instead of the float (**99.6 %**); always preferring the external tensor,
   or always the local seat, picks wrong on one side or the other; comparing on the middle sample picks the better.

**Unpack** (`unpack(container, out_dir, names=None, ..., external=())`, `_validate`, three passes section 13.5):

- `want` excludes external entries; an external file **cannot be asked for as output** (`ValueError`, "an external
  file is not stored in the container and cannot be asked for"), and is not in the rebuilt output set.
- The reader supplies external files with `external=...`; they are matched by **basename**; a missing one is
  refused (`ValueError`, naming it, its size and sha256); **each is checked by `size` and `sha256` before use**
  (`os.path.getsize` + `_sha_file` against the manifest); a different file under the same name is refused.
- **An external file is never written** (pass 1 and pass 2 skip it; output files are created only for packed
  files; nothing is written inside it), **never deleted** (helper-file cleanup `os.remove` skips `ext`; it is
  the reader's own file, `_validate` requires its name to be a plain basename), **never modified**, and **not
  copied**. Rebuilt outputs are checked by SHA-256 (section 13.5). Helper (non-requested) **packed** files pulled
  in are removed afterwards.
- **Order of rebuilding.** `need` is closed transitively (links, `rf`, dictionary `d`); external files join
  `need`. Pass 1: segments stored on their own (externals skipped). Pass 2 **files coded against an external
  file first**: phase 0 writes dictionary-compressed gaps (`d`) and `q` / `fx` segments whose referenced file is
  external; phase 1 writes `q` / `fx` against local seats; segments within a file by segment index; externals are
  only read (`rmap`). Then pass 3 links (externals skipped). Chaining external -> local float -> quants is
  supported (`_validate`, `outside(seat)`; test "chain external -> local float -> quants").

**`rank_external(path, candidates, threads=None, tensors=8)`.** Which candidate file (of another repository) is
the nearest relative of the quantised GGUF `path`? `path` must be a GGUF file the strict parser accepts
(`ValueError` otherwise). For the `tensors` **largest quantised tensors** of `path` (`t[1] in BLOCK` and supported;
`key = -n_bytes`), each candidate is read and, per tensor, on a **sample from the middle** — `m =
min(nblk, max(64, (1 << 18) // wpb))` blocks, `i0 = (nblk - m) // 2`, `m * wpb` weights — **the share of codes
predicted exactly** (`gq_encode` `[1]`; `hit / max(tot, 1)`, `tot = sum(m * nc)`, `nc` codes per block) is
measured; **a tensor a candidate lacks counts as nothing predicted** (adds to `tot`, not `hit`); a candidate
tensor must be `FLOAT` or supported. Returns `[(share, candidate)]`, **best first** (`sorted`, key `-share`).
Candidates are separate files, read but not modified. (Only a few MB of each file is read.) Candidate files need
not be externals of any container; `rank_external` does not pack anything.

**Warning: a model card's `base_model` is not a reliable guide.** Measured (specification of this task; share of
codes predicted exactly, sample; a fine-tune of a QAT checkpoint **names the plain base** as `base_model`, but
against the plain base its file costs **72 %** of its size, against a sibling fine-tune of the same QAT base
**7 %**; see the docstring, and `tests/test_gguf_repo.py`, `rank_external`, cases after "references from ANOTHER
repository"). Use `rank_external` to pick, not the card.

**Numbers caveat.** The figures **7.13 % / 18.45 % / 21.47 % / 72.26 % / 74.06 %** (container size as % of target,
for **five references of HauhauCS Gemma4-12B-QAT-Uncensored Q4_K_M**; sibling uncensored fine-tune float; QAT
base K-quant; QAT base Q4_0; plain base float; plain base Q4_K_M) were **measured by packing the reference and
the file TOGETHER and subtracting** (a pair measurement, reference stored in the pair), **not** measured for this
version-6 feature. **The run with the reference named and not stored (container version 6) is in progress; these
numbers are not presented as measured for the new feature.** The version-6 tests in `tests/test_gguf_repo.py`
check byte-identical rebuilding, size reduction, and the choice rule, on small fake files; they do not establish
size on real files.

## 13.9 The model's ORIGINAL safetensors weights as an external reference (upstream weights)

**External safetensors.** An external reference (`pack(..., external=...)`, section 13.8) need not be a GGUF
file: `_is_st(path)` is true when the path string, lower-cased, ends in `.safetensors`, and such a file is read
by `_st_tensors` instead of the strict GGUF parser; it is **named, not stored**, checked by size and sha256 at
unpack time (section 13.8), and [the Python page](python.md) describes the functions. A safetensors external file is **not** added to
`xseat` by name (`if _is_st(p): continue`); it is used **only** by content **pairing** (below).

**What `_st_tensors` reads.** A safetensors file: 8-byte little-endian u64 header length `n`, then `n` bytes of
JSON header. From the header it takes every entry that is a dict (`__metadata__` and non-dict entries are
skipped) with `dtype`, `shape`, `data_offsets`; **float tensors only — `F32`, `F16`, `BF16`** (`FLOAT`); other
dtypes (e.g. `F64`, `I64`, `I32`, `U8`, ...) are left out, **their bytes fall into gaps**. Each tensor is
returned in the `_tensors` form `(name, type, count, abs_offset, n_bytes, last dim)`, `count = prod(shape)`
(1 for a scalar / empty shape; `count <= 0` rejected), `abs_offset = 8 + n + data_offsets[0]`, `last dim =
shape[-1] if shape else 1`; output sorted by offset; data offset `8 + n + b <= size` required. (`_st_tensors`.)

**When it gives up** (`_st_tensors` returns `None`; `_tensors` returns `None`; the external file is then a single
opaque `ext` gap, **not** paired; an unreadable safetensors file is harmless — `pack` just finds no tensors;
`tests/test_gguf_repo.py`, "an unreadable safetensors file is harmless". If no entry is a kept float tensor,
`_st_tensors` returns an **empty list** — also not paired, also one `ext` gap):

- file shorter than 8 bytes;
- header length `n < 2` or `n > min(size - 8, 2^28)`;
- header bytes are not valid JSON;
- a tensor entry lacks `dtype` / `shape` / `data_offsets`, or they cannot be parsed (`KeyError`, `TypeError`,
  `ValueError`);
- for a kept float tensor: `count <= 0`; `data_offsets` length `!= count * (4 if F32 else 2)`; `a < 0`;
  `8 + n + b > size`;
- two kept tensors overlap (sorted by offset, `end > next start`).

**Pairing** (`_pair`, `mlcodec/gguf_repo.py`). Names differ between the two formats, so names are not used to
match. **Candidates:** upstream tensors of the same element count (`n`), from the safetensors external file(s)
(`pack`, `stx`, `bycount`; `_pair` `cands`); `first` / `rest` below. A tensor of a packed file is paired with an
upstream tensor of the same element count by a **measured sample**, then `xseat[(name, n)]` points at it
(`pack`; `_pair`):

- **order:** `num = re.findall(r"\d+", name)[:1]` (first number in the name); **tensors whose name has the same
  first number are tried first** (`first`, up to 32), **the others only if none of those passes** (`rest`, up to
  64) (`got is None` -> `rest`); on ties the first in order wins (`np.argmax`);
- **a float tensor** (`ty in FLOAT`): score = share of values **bit-equal after the cast** `float_bits(..., ty)
  == act`, on a sample of `m = min(n, 2^14)` values from the middle (`w0 = (n - m) // 2`, `w0..w0 + m`); **floor
  0.5**;
- **a quantised tensor** (`ty in BLOCK` and `GQ.supported(ty)`): score = share of **codes predicted exactly**
  (`GQ.encode(ty, act, ref, threads)[1] / (m * nc)`; count of zero residuals), on `m = min(nblk, max(16, 2^14 //
  wpb))` blocks from the middle (`i0 = (nblk - m) // 2`, `wpb` weights per block, `nc` codes per block, `nblk`
  blocks in tensor); **floor 0.3**; a tensor of another type is not paired (`_pair` returns `None`);
- a paired tensor is then coded against that upstream tensor exactly as section 13.8 prescribes (link, seat
  against external, non-seat quant against external; `rf` / `rs` / `rt`, plus `pm` / `pc` below); unpack needs no
  change: **every reference is a (file, segment, type) pointer in the manifest**.

**The cast** (`float_bits(ref32, ty)`, `mlcodec/gguf_repo.py`; upstream `_ref_values` yields float32; the
reference is converted to the tensor's own float type, raw bits, deterministic; reference output size 4 for F32,
2 for F16 / BF16):

- **F32:** kept — `ref32.view(uint32)`, unchanged bit pattern;
- **F16:** **round-to-nearest-even** — `ref32.astype(float16).view(uint16)`;
- **BF16:** `u = ref32.view(uint32)`, output `r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF` — **add
  0x7FFF plus the lowest kept bit** (bit 16, the least significant bit of the kept upper half) **and shift right
  16** (round-to-nearest-even; truncated to 16 bits); **NaN rule:** if `ref32` is NaN, output `(u >> 16) | 0x40`
  (keep the top half, set bit `0x40`, a quiet NaN) instead of `r`.

**A reference whose rows are in another order** (`_pair`, second half, from `c = t[5]`; `_ref_perm`; segment
keys `pm`, `pc`):

**When it is tried.** Only **after no candidate passed** (`got is None`, section above), for a **2-D tensor**,
with row length `c = t[5]` (GGUF `first_dim`; safetensors last dim; `t[5] != 0`), `n % c == 0`, number of rows
`rows = n // c` with **`1 < rows <= 2^16`**, and **`n <= 2^26`**.

**How the order is found.** Consider **48 evenly spaced columns** `cols = np.unique(np.linspace(0, c - 1,
min(c, 48)))`. Each row of the tensor (**dequantised if it is a quant**; converted to float32; `_ref_values`;
`mine`, float64) is matched to the **nearest upstream row in squared distance** (`theirs`, float64; upstream
float tensor). For row `i` of `mine`
and upstream row `j` of `theirs`, restricted to `cols`, in float64:

$$d(i, j) = \sum_{k \in cols} \bigl(\mathrm{mine}[i,k] - \mathrm{theirs}[j,k]\bigr)^2
    = m_2[i] + t_2[j] - 2\,\mathrm{mine}[i] \cdot \mathrm{theirs}[j],$$

with $m_2[i] = \sum_k \mathrm{mine}[i,k]^2$, $t_2[j] = \sum_k \mathrm{theirs}[j,k]^2$; `perm[i] = argmin_j
d(i, j)`; rows processed in blocks of 2048 (`np.argmin`, ties -> lowest index); candidate upstream tensors:
`(first or rest)[:8]`, upstream **float** type (`ct[1] in FLOAT`) with the **same row length `c`** and same
element count. If `perm == arange(rows)` (order already matches) the candidate is skipped; then the sample is
re-scored (`score`, the same floor 0.5 / 0.3 as above) with a synthetic reference `cand = ct[:6] + (perm,)`
(rows read in the order `perm`); **the order is accepted only if the sample then passes the same floor**.
(`mine = _ref_values(mm, t, 0, n).reshape(rows, c)[:, cols]`, `theirs = _ref_values(cm, ct, 0, n).reshape(rows,
c)[:, cols]`.)

**What is stored.** The order as **`rows * 4` bytes**: uint32 little-endian (`"<u4"`) `perm`, **zstd-compressed
(`zc_plain`, level 9)**, **once per reference tensor** (`pmblob`, key `(path, tensor offset)`); segment keys
**`pm`** = blob index and **`pc`** = row length `c` (`int(rtens[5])`), added to the `q` / `fx` segment's
reference. At unpack, `pm` is decompressed (`max_output_size` 4 MiB), `"<u4"`, `rinfo = (..., c, perm)`, applied
in `_ref_perm`, which **checks**:

- reference type is a float type (`ty in FLOAT`) and `c` (`not c` -> error);
- `perm.size == rows`, `rows * c * isz == nb`, `isz = 4 if F32 else 2`, `rows = nb // isz // c`;
- `perm.max() < rows` (when `rows` nonzero); (`perm` is uint32; `_ref_values` uses `_ref_perm` when
  `len(info) > 6 and info[6] is not None`.)

Applying it: `blk.reshape(rows, c)[perm[r0:r1]]` (`r0 = w0 // c`, `r1 = ceil(w1 / c)`, sliced back to `w0..w1`;
row `i` of the reference is upstream row `perm[i]`; the reference itself is read in full, `_ref_values(mm, t, 0,
n)`-equivalent). Rebuild is still byte-identical (SHA-256 checked, section 13.5).

**Why.** Converters of llama-architecture models **permute the rows of the attention q / k matrices**
(e.g. the measured SmolLM2-360M attention q matrices, 3.2 % equal, in the list below); without recovering the
order those tensors keep the old coding.

**Fake-file tests** (`tests/test_gguf_repo.py`, cases after "the model's ORIGINAL safetensors weights"; fake
files; rebuilds **byte-identical**):

- **external upstream (this subsection):** float file **0.20 %** of its size (container **229 937 -> 7 820
  bytes**); a **quant-only repository 74 041 -> 7 359 bytes**; **whole real repositories: not measured yet (a
  run is in progress)**;
- **rows in another order (this subsection):** float file **0.20 %** with permuted rows (**110 bytes more** than
  with rows in place); quant-only repository **74 041 -> 7 489 bytes**; **real files: not measured yet**.

**Measured, third-party conversions** (laptop, probe by **range
requests**; header + slices; "equal after the cast" = `float_bits(upstream slice) == tensor bits`; figures as
specified):

- a third-party conversion (**bartowski Qwen2.5-0.5B-Instruct f16**) against the published weights: **24
  tensors sampled, 100.0000 % of values bit-equal after the cast**; **float file cost 0.00 % against 84.7 % with
  the float coder**;
- a **llama-architecture model (SmolLM2-360M)**: the same, **except the attention q matrices (3.2 % equal:
  rows permuted by the converter)** — recovered by row order (above);
- the **GGUF that Qwen itself publishes for the same model does NOT match the published weights** (layer
  matrices **correlate 0.90-0.99** but **differ by 33-74 % in size: another checkpoint**); **such tensors keep
  the old coding**.

## 13.10 Codebook quant types (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M)

*Problem.* These types do not store one integer per weight. A block of 256 weights holds an fp16 scale $d$, a
small multiplier for each sub-block, signs, and for each *group* of $g$ weights (4 or 8) the index of a row of a
fixed codebook of magnitudes. Until 2026-12-03 only IQ3_S was predicted, and by a difference of indices; the
others were stored as they are. The survey of 299 repositories (57 TB) puts them at **12.7 % of the GGUF bytes**.

*Layouts* (`src_c/ggufq.c`, table `CB`, `cb_get` / `cb_put`, `iq1_get` / `iq1_put`; `mlcodec/gguf_repo.py`, `BLOCK`,
`CBLAW`):

| type | block bytes | group $g$ | codebook rows | levels | signs | sub-blocks | step of a sub-block |
|---|---|---|---|---|---|---|---|
| IQ2_XXS | 66 | 8 | 256 | 8, 25, 43 | 7 stored for 8 | 8 of 32 | $d\,(0.5+m)\cdot 0.25$ |
| IQ2_XS | 74 | 8 | 512 | 8, 25, 43 | 7 stored for 8 | 16 of 16 | $d\,(0.5+m)\cdot 0.25$ |
| IQ2_S | 82 | 8 | 1024 | 8, 25, 43 | 8 | 16 of 16 | $d\,(0.5+m)\cdot 0.25$ |
| IQ3_XXS | 98 | 4 | 256 | 4, 12, ..., 52, 62 | 7 stored for 8 | 8 of 32 | $d\,(0.5+m)\cdot 0.5$ |
| IQ3_S | 110 | 4 | 512 | 1, 3, ..., 15 | 8 | 8 of 32 | $d\,(1+2m)$ |
| IQ1_S | 50 | 8 | 2048 (signed: $-1,0,1$) | - | in the row | 8 of 32 | $d\,(2m+1)$, shift $\pm 1/8$ a sub-block |
| IQ1_M | 56 | 8 | 2048 (signed) | - | in the row | 16 of 16 | $d\,(2m+1)$, shift $\pm 1/8$ a group |

$m$ is the 4-bit multiplier (3 bits for the IQ1 types). A weight is $s\cdot\text{step}\cdot G[r][j]$ with sign $s$ and
codebook row $r$; for the IQ1 types $\text{step}\cdot(G[r][j]+\delta)$, $\delta=\pm\tfrac18$.

*Sign codes.* The predicted sign of a weight is the sign of the reference $x$. Where 7 signs are stored for 8
weights the quantiser keeps the number of negatives even: if it is odd, it flips the weight of least weighted
$x^2$ (ggml-quants.c, `quantize_row_iq2_xxs_impl`). The prediction does the same with equal weights (`cb_psign`).
The code is stored sign XOR predicted sign; the 8th sign is not coded, it is the parity of the other seven.

*Rank codes.* For a group, with the block's own step $\Delta$ and the **stored** signs $s_j$:

$$y_j = \operatorname{clamp}\!\Big(\operatorname{rint}\big(f\cdot \tfrac{s_j x_j}{\Delta}\big)\Big),\qquad f\in\{16,64\},\ |y_j|<8192 .$$

$y$ is rounded to the lattice of the codebook's levels; a table (`cb_prepare`) gives, for each lattice point, the
$K$ rows nearest to it ($K=16$ for $g=4$, $32$ for $g=8$, $64$ for the IQ1 types), nearest first, ties by row
number. The code of the stored row $r$ is

$$c = \#\{\,i : D_i < D_r \ \text{or}\ (D_i = D_r,\ i \text{ before } r)\,\},\qquad D_i=\sum_j (y_j - f\,G[i][j])^2 ,$$

its rank among the $K$ candidates, or $K + r$ when $r$ is not among them. $D$ is an integer: per group, four
tables of squared differences are built and a row costs four lookups (`cb_point`, macro `CBD`).

*Why any block comes back.* Given the reference and the law, the map (signs, rows) $\to$ codes is a bijection: the
sign code is an XOR with a function of the reference only; $(D_i, i)$ is a strict total order of the candidates,
so ranks are a permutation of $0..K-1$; rows outside the candidates have their own codes. The decoder computes the
same order from the same integers. Nothing depends on the order of float operations beyond one division and one
rounding per weight, which IEEE fixes.

*IQ1 types.* No sign codes; instead one *shift code* per sub-block (IQ1_S) or group (IQ1_M): stored shift XOR
predicted shift, the predicted one being the $\delta$ that leaves the smaller squared rounding error of the unit on
the lattice $-1,0,1$ (`iq1_pshift`). The rank uses the stored shift.

*The law* (`_cb_lawpred`, `_cb_fit`, law coding 3). ggml starts the scale search of a sub-block at
$\max|x|/\text{levels}$, so $\text{step}\approx c\cdot\max|x|$ over the sub-block:

$$\hat m = \operatorname{clip}\!\Big(\operatorname{rint}\Big(\frac{c\,\max|x|/(d f) - a_0}{\mu}\Big),0,m_{\max}\Big),\qquad \hat d = \operatorname{fp16}\Big(\frac{c\,\max_{\text{block}}|x|}{(a_0+m_{\max}\mu)\,f}\Big),$$

with the constants $(f, a_0, \mu)$ of the step formula. $c$ is fitted per tensor (median of step$/\max|x|$ on the
first chunk) and kept in the segment. Stored: $d-\hat d$ modulo $2^{16}$, and $m-\hat m\in[-15,15]$.

*Measured.* Real fixtures (8192 blocks of four tensors a type; laptop), share of the type's own size:

| type | reference | cost |
|---|---|---|
| IQ3_XXS | float (unsloth) | **9.93 %** (before: stored, ~98 %) |
| IQ2_XXS | float | **14.82 %** |
| IQ2_S | float | **9.41 %** |
| IQ3_S | float | **8.64 %** (the older coding: **43.0 %**) |
| IQ2_XS | Q6_K values | **18.95 %** |
| IQ1_S / IQ1_M | Q6_K values | **20.58 % / 23.59 %** |

Whole files, free 4-core runners, every file byte-identical (**140 files**): UD-IQ2_XXS file **36.30 -> 5.66 %**;
Falcon-H1 i1 repository (24 files, seat Q6_K) **25.49 -> 14.66 %**; Qwen2.5-Coder-0.5B i1 with the upstream float
**3.85 -> 2.16 %**. Speed of whole cases: pack **24-82 MB/s**, rebuild
**44-180 MB/s**.

*Limits.* The row choice of the quantiser is made with importance weights and at its search scale; the nearest
row under equal weights is the stored one for **82-92 %** of groups only. This coding does not rebuild the quantiser's choice; 13.12 does, for all seven types, when the float
tensor (and the matrix) the quantiser read are at hand.

## 13.11 Exact re-quantisation: the importance matrix, fused arithmetic, the unrounded scale

*Problem.* Against the true float weights, the K-type tensors of importance-matrix files still cost **3-12 %** of
themselves, and static ones **0.2-6 %**. A quantised tensor is a deterministic function of (float tensor, importance
matrix, quantiser binary). Three properties of that function were not copied.

**(a) With a matrix ggml runs another search** (ggml-quants.c, `quantize_row_*_impl`). With $q_c$ the importance
of column $c$ (one number per input column, `imatrix.dat`: sum of squared activations divided by the number of
calls) and $\sigma^2$ a mean of squares:

| type | weights | search | block scale |
|---|---|---|---|
| Q4_K, Q5_K | $w_i = q_{c(i)}\sqrt{\sigma^2+x_i^2}$, $\sigma^2 = 2\sum_{256}x^2/256$ | `make_qkx3` $(-0.9,\,0.05,\,36)$ | `make_qp_quants` (weighted fit, weights $\sum w$) |
| Q2_K | same, $\sigma^2=\sum_{256}x^2/256$ | `make_qkx3` $(-0.9,0.05,36)$, 4 levels | `make_qp_quants`, 4 bits |
| Q3_K | same, $\sigma^2 = 2\sum x^2/256$ | `make_qx_quants` with $w$ | `make_qx_quants` on the 16 scales |
| Q6_K | $w_i = q_{c(i)}$ alone | `make_qx_quants` | $-128/\text{max scale}$ |
| IQ4_NL, IQ4_XS | $w_i = q_{c(i)}\sqrt{\sigma^2+x_i^2}$, $\sigma^2$ over the block | 16 inverse scales, weighted fit of the 16 table values | $-\text{max scale}/32$, 6-bit integers |
| Q4_0, Q5_0 | same, $\sigma^2=\sum_{\text{row}}x^2/\text{columns}$ | `make_qx_quants`; **the codes are its integers** | - |
| Q4_1, Q5_1 | same (row $\sigma^2$) | `make_qkx3`; **the codes are its integers** | - |

Without a matrix the `_ref` functions run (13.4); `llama-quantize` always uses the 15-candidate search for
IQ4_NL, also without a matrix. The matrix file is kept in the container (`pack(..., imatrix=path)`,
`mlcodec/imatrix.py`); it is **1-2 MB** for the models measured.

**(b) Fused multiply-adds.** Builds of ggml with contraction compute $a\cdot b + c$ with one rounding where the
compiler chose to fuse, also inside `nearest_int`, whose first step is an addition. Which products are fused is a
property of the build. It is represented as a 64-bit mask $\phi$, one bit per site (listed in `ggufq.c` above
`z_qkx`); every fused product is written as `fmaf`, so the library compiles with contraction off and gives the same
bits with every compiler. The mask of a build is found by a greedy search over the bits that maximises the number
of blocks whose whole law is reproduced, on two real tensors, and checked on two others. The packer tries the known masks on a tensor's first chunk; the mask is a field of the
segment (`fz`).

**(c) The unrounded scale.** For Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 without a matrix, ggml rounds the codes with its
float scale $\iota = 1/d$, $d=\max/(-8)$ etc., and stores $\operatorname{fp16}(d)$:
$q = \min(q_{\max}, \lfloor x\,\iota + h\rfloor)$ ($h = 8.5,\ 16.5,\ 0.5$), Q8_0: $q=\operatorname{roundf}(x\,\iota)$.
Where the scale recomputed from the reference gives exactly the stored law, the block's codes are predicted with
that arithmetic (`predict_q`, segment field `cq`); elsewhere as in 13.3.

*Measured: the whole law of a block reproduced* (real tensors; 32 768 blocks a type unless noted):

| | plain copy | matrix search | + mask of the build |
|---|---|---|---|
| Q4_K, matrix file (mradermacher) | 0.0 % | 95.10 % | **99.99 %** |
| Q5_K | 0.0 % | 94.81 % | **99.99 %** |
| Q6_K | 0.0 % | 99.74 % | **100.000 %** |
| Q3_K | 0.0 % | 99.16 % | **100.000 %** |
| IQ4_NL (262 144 blocks) / IQ4_XS | 1.5 % / 0.1 % | 99.945 % / 99.954 % | **100.000 %** |
| Q4_0 / Q5_0 / Q5_1 / Q4_1 (law; codes) | 0.01-1.4 %; 99.6-99.9 % | 99.3-99.9 %; 99.99 % | **100.000 %; 100.0000 %** |
| Q4_K / Q5_K, second uploader (bartowski) | 0.0 % | 95.86 % / 95.70 % | **100.000 %** (one site apart) |
| Q4_K / Q5_K / Q6_K, STATIC file | 93.42 / 69.58 / 99.79 % | - | **100.000 %** |

Codes with the unrounded scale, static file, 8.4 million codes a type: Q8_0 **99.2116 -> 100.0000 %**, Q5_1
**99.7066 -> 100.0000 %**, Q5_0 **99.8635 -> 100.0000 %** (with the fused $x\iota+16.5$).

*Measured: cost of a tensor through the whole container*, byte-identical, share of the tensor's size:

| | before | now |
|---|---|---|
| Q4_K / Q5_K / Q6_K / Q3_K, matrix file | 4.74 / 2.97 / 7.99 / 12.43 % | **0.04 / 0.03 / 0.03 / 0.06 %** |
| IQ4_NL / IQ4_XS, matrix file | 9.26 / 5.86 % | **0.07 / 0.49 %** |
| Q4_0 / Q5_0 / Q5_1 / Q4_1, matrix file | 6.33 / 4.91 / 7.43 / 10.58 % | **0.04 / 0.03 / 0.03 / 0.04 %** |
| Q4_K / Q5_K / Q3_K, static file | 0.18 / 0.41 / 6.24 % | **0.04 / 0.03 / 0.13 %** |
| IQ4_NL / IQ4_XS, static file | 9.27 / 5.89 % | **0.09 / 0.52 %** |
| Q5_0 / Q5_1, static file | 0.31 / 0.56 % | **0.03 / 0.03 %** |
| Q8_0, static file | (0.9 % for the Q8_0 tensors of an i1 repository, whole-file run) | **0.02 %** |

*An old defect found on the way.* The law difference was coded only when every difference of a tensor fitted 16
bits; one block whose $d$ has the other sign sent the whole tensor's law back to raw bytes. It is now taken modulo
$2^{16}$; the reader always added modulo $2^{16}$, so the format is unchanged (static Q3_K: **6.24 -> 0.13 %**).

*Limits.* Two uploaders' builds, three models of 0.5-1.7 B parameters, x86. Another build needs its mask found once
(seconds on two tensors). Both matrix formats are read: llama.cpp's legacy binary one and the GGUF one (sums and counts as tensors), which all 14 matrix files found in 48 recently changed repositories use (survey of 2026-12-03). The
codebook types have matrix searches too: all seven are ported in 13.12. IQ4_XS codes are still predicted with the stored scale (0.5 %). The matrix search is
slower than the plain one: **22 against 30 MB/s** of quant bytes for the Q4_K law on 4 laptop threads, after
skipping search steps whose rounding did not change (bit-identical results).

## 13.12 Codebook types re-quantised exactly (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M)

*Problem.* With the float weights at hand a codebook tensor still cost **10-18 %** of itself (13.10): the quantiser
chooses its rows with importance weights and at its own search scale, which the rank code can only approximate. The
block is nevertheless a deterministic function of the 256 float weights, the 256 importance values and the build of
the quantiser. If that function is computed again, nothing of the block needs storing.

*The quantiser, for one sub-block* (16 or 32 weights $x_i$, importance $q_i$; ggml's `quantize_row_iq2_*_impl`,
`quantize_row_iq3_*_impl`). With $\sigma^2 = c\,\frac{1}{256}\sum x^2$ over the block ($c = 1$ for IQ2_XXS and
IQ2_XS, $2$ for the others):

$$w_i = q_i\sqrt{\sigma^2 + x_i^2}, \qquad \tilde w_i = \sqrt{w_i}, \qquad \hat x_i = |x_i|.$$

For the types that store 7 signs for 8 weights, a group with an odd number of negatives has the weight of smallest
$w_i x_i^2$ flipped: its $\hat x_i$ becomes negative. Then for the scales $s_k = d_0 / (2K - 1 + k\,\delta)$,
$k = -n \dots n$ ($K$ = number of levels, $d_0$ = the largest $\hat x$, or three times the scale of
`make_qp_quants` for IQ2_XXS; $(n, \delta)$ = (6, 0.1), (9, 0.1), (9, 0.1), (15, 0.2), (9, 0.2) for the five types):

1. round every weight to a level, $l_i = \mathrm{clamp}(\mathrm{round}(\tfrac12(\hat x_i / s_k - 1)), 0, K - 1)$;
2. a group whose levels are not a row of the codebook takes the row $r$, among the rows of the nearest two or three
   lattice distances, of smallest $\sum_i \tilde w_i\,(s_k (2 r_i + 1) - \hat x_i)^2$ (the first on a tie);
3. the candidate's score is $(\sum w \hat x\, g)^2 / \sum w g^2$ with $g_i = 2 l_i + 1$; the best candidate and its
   least-squares scale $\sum w \hat x g / \sum w g^2$ are kept.

A last pass rounds once more at the kept scale (all groups, or only those that were off the codebook, by type) and
refits the scale. The block's $d$ is the largest sub-block scale over 31 (times 0.9875, 1.0125 or 1.033 for IQ2_S,
IQ3_XXS, IQ3_S), and each sub-block stores $\mathrm{clamp}(\mathrm{round}(\tfrac12(s / d - 1)), 0, 15)$.
Without a matrix (llama-quantize allows it for IQ3_XXS and IQ3_S) the weights are $w_i = x_i^2$.

*IQ1_S and IQ1_M* (`quantize_row_iq1_s_impl`, `quantize_row_iq1_m_impl`) search differently. The 32 (16) weights of a
sub-block are sorted; every split of the sorted list into three runs gets the levels $-1, 0, +1$, shifted by
$\pm\tfrac18$ (IQ1_M: one shift for each half, four combinations), and is scored by
$(\sum w x g)^2 / \sum w g^2$; the best split gives the levels and the scale. Groups that are not codebook rows take
the neighbour row of smallest $\sum w (s g - x)^2$, and the scale is refitted. ggml sorts with `qsort` on the values
alone; equal values are kept in their first order here (what glibc's merge sort does) - on the real tensors that
reproduces every block. For IQ1_M the sums of a split are accumulated weight by weight in sorted order; the port
keeps the running sums of the first two runs between splits, which performs the same additions in the same order.

*IQ4_NL and IQ4_XS* take the same road, though they are not codebook types. Their law was already re-computed (13.11);
the codes were predicted with the stored fp16 scale, while the quantiser rounds each weight to the table value nearest
to $x / (d\,l)$ with its unrounded $d$ (IQ4_NL: $x / s$). Re-computing the whole block removes the difference:
**0 of 262 080** (IQ4_NL) and **0 of 32 756** (IQ4_XS) real blocks missed, for matrix-made files and for static files
(no matrix needed); tensor 0.49 -> **0.01 %** (IQ4_XS, with matrix), 0.52 -> 0.01 % (static), IQ4_NL 0.07-0.09 -> 0.00 %;
41-54 MB/s on 8 laptop threads.

*What is stored.* The segment names the search (`cx`: 1 with the container's matrix, 2 without), the build
(`fz`, `gz`, below) and whether the floats pass through fp16 (`h16`). Its only blob is a patch list: the number
$m$ of blocks where the re-computed bytes differ from the file, their indices, and for each the XOR of stored and
re-computed bytes. The reader re-computes every block and applies the patches, so any file is rebuilt exactly; a
wrong guess of the build costs bytes, never exactness. Each block is computed from its own weights alone, so the
split of the work among threads cannot change a byte.

*Three things had to be copied before the bytes agreed* (each found by tracing blocks that missed; 32 756 real
blocks a type, mradermacher's importance-matrix files of Qwen2.5-Coder-0.5B against the upstream float tensors):

| whole blocks byte-identical | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S |
|---|---|---|---|---|---|
| the routine as written, levels of the starting-scale search as int | 99.805 % | | | | |
| levels as unsigned bytes | 100.000 % | 100.000 % | 99.966 % | 99.997 % | 99.982 % |
| and the float tensor read through fp16 | 100.000 % | 100.000 % | 100.000 % | 100.000 % | 100.000 % |
| the same without any fused product | 99.979 % | 98.96 % | 98.10 % | 99.30 % | 99.90 % |

IQ1_S and IQ1_M: **100.000 %** of 32 756 blocks each with the fused build's sites (99.98 % without any fused
product). The two sums of an IQ1_S split, $a x_0 + b x_1 + c x_2$, are fused as
$\mathrm{fma}(c, x_2, \mathrm{fma}(b, x_1, a x_0))$ in that build - found by the search over the sites, not guessed.

1. *Unsigned levels.* `make_qp_quants` keeps its levels in `uint8_t`. The flipped weight of a group is negative, its
   level $-1$ is read back as 255, the starting error is inflated and another starting scale wins. In the missed
   blocks the file held a candidate that the first port scored 0.05-0.7 % lower: an input of the search differed,
   not a rounding.
2. *Fused products* of the build, as in 13.11. The routines have 13 fusable sites of their own (mask `gz`); the
   build measured on these tensors fuses all of them.
3. *Which float file the quantiser read.* The uploader quantised an F16 conversion of the model. A weight near
   $10^{-8}$ is $-0$ there, and $x \ge 0$ gives the sign "plus". The reference is therefore taken as
   $\mathrm{f32}(\mathrm{f16}(x))$ when that reproduces more blocks (0.02 % of the weights change).

One shortcut is *not* exact and is not used: skipping a candidate equal to the one of the step before without
comparing which of its groups were on the codebook changed **1-3 %** of the blocks (those flags decide the last pass).

*The neighbour search, faster, with the same bytes.* Step 2 costs most of the time. For a lattice point the sums
$Q_r = \sum \tilde w (2 r_i + 1)^2$ and $P_r = \sum \tilde w (2 r_i + 1) \hat x_i$ do not depend on the scale, and

$$\sum_i \tilde w_i\,(s\,(2 r_i + 1) - \hat x_i)^2 = s^2 Q_r - 2 s P_r + \mathrm{const}.$$

They are kept in double for the group's current lattice point. The float value ggml computes differs from the exact
one by at most $2^{-20} S$, $S = \sum \tilde w_i (s (2K - 1) + |\hat x_i|)^2$ (three rounded operations a term, eight
additions, all on numbers no larger than $S$). A neighbour more than $2^{-14} S$ above the smallest exact value can
therefore neither win nor tie in float. If one neighbour is left it is the answer; otherwise ggml's float sum is
computed for those left, in list order. Outside $10^{-18} < S < 10^{30}$ the plain search runs. Checked against
the plain search: **0 of 1 103 340** blocks differ (real tensors with three masks, random, heavy-tailed, tied, tiny,
huge and sparse inputs; the comparison is part of the tests).

*Measured, through the whole container, byte-identical* (% of the tensor; real tensors as above):

| | codebook coding of 13.10 | re-quantised |
|---|---|---|
| IQ2_XXS | 18.13 % | **0.01 %** |
| IQ3_XXS | 13.34 % | **0.01 %** |
| IQ2_S | 10.84 % | **0.01 %** |
| IQ3_S | 9.98 % | **0.01 %** |
| IQ2_XS | 17.28 % | **0.01 %** |
| IQ1_S | 20.45 % | **0.02 %** |
| IQ1_M | 23.49 % | **0.01 %** |

*Speed.* The quantiser runs again, at packing and at rebuilding: **5.0-10.5 MB/s** of the quant file on 8 laptop
threads (IQ2_XXS 6.6, IQ2_XS 5.0, IQ2_S 10.5, IQ3_XXS 5.0, IQ3_S 8.7; IQ1_S 4.6, IQ1_M 3.1), **1.1-3.0 MB/s** on one. The coding of
13.10 rebuilds the same files at 14-24 MB/s. `laws="fast"` does not use the re-quantiser. The expectation that the
kept coefficients would give a factor 3 failed (1.1-1.4): the neighbour lists are short (8-59 rows), so the fixed
work of a search is as large as what was saved.

*How the packer decides.* On the first 2048 blocks of a tensor it tries the builds (`fz`, `gz`) with and without
the matrix, with the reference as it is and through fp16; if at least 90 % of the blocks come back whole the tensor
is re-quantised, else it is coded as in 13.10. The fp16 question is asked again on the whole first chunk.

*Limits.* The IQ1 searches sort with `qsort`, whose order of equal values depends on the C library; a quantiser
built on another C library may order ties differently (those blocks then go to the patch list). Two model families,
three builds (two uploaders, 2024 and 2026), x86. A tensor quantised from another float than
the reference (a fine-tune, another conversion) is not reproduced and falls back to 13.10.
