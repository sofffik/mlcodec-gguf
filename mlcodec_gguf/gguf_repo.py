# Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""mlcodec-gguf: store every quant of one model against reference files, byte-exact.

A GGUF quantiser repo holds the same weights many times (F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, ...). Every tensor (name,
element count) gets ONE reference seat: its finest occurrence anywhere in the repo (a float before Q8_0 before Q6_K;
`FINE`), stored on its own, never predicted. Every other occurrence is predicted from its seat; byte-identical tensors
are links. Per stored file:
  - its non-tensor bytes (header, metadata, tokenizer, padding): zstd with the reference's header as a raw dictionary.
    The reference's OWN header is the remainder of a packed repo (18-32 % of the container, measured 2026-12-17);
    tokenizer tables are byte-identical across uploaders and across the sizes of one family, so if `external` names a
    file whose header codes it smaller, that header is the dictionary for it (`xdict` in the file table, segment
    "d": 2, container version 8),
  - tensors byte-identical to one already stored (any file): a link,
  - Q8_0 / Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / IQ4_XS / IQ3_S / IQ3_XXS / IQ2_S /
    IQ2_XS / IQ2_XXS / IQ1_M / IQ1_S tensors (and the
    repacked Q4_0_4_4 / _4_8 / _8_8 / IQ4_NL_4_4 / _4_8 / _8_8): the block law predicted from the seat's values with
    llama.cpp's own search and kept as a difference (`laws="predict"`; `laws="fast"` predicts the K-type law from the
    search's starting point), plus the integer codes as residuals against the prediction (`clip(rint((ref - b) / a))`
    from the block's own law), coded through the integer coder or zstd. The prediction is computed identically when
    packing and unpacking (`src_c/ggufq.c`, `mlcodec_gguf._ggufq`), so the rebuild is exact whatever quantiser wrote the
    file; how often the residual is 0 only decides the size.
  - anything else: zstd; a type the strict parser rejects is stored whole.
Every rebuilt file is checked against its sha256. `pack(..., external=...)` names files of another repository (not
stored); `unpack(..., external=...)` supplies them. Container versions 5, 6, 7, 8 (`FDLGGUF1`; see `_validate`).

usage: python -m mlcodec_gguf.gguf_repo pack OUT.fdlg FILE.gguf [FILE.gguf ...]
       python -m mlcodec_gguf.gguf_repo unpack OUT.fdlg DIR [NAME ...]
Needs: numpy, zstandard, and the bundled `ggufq` C library; `gguf` (reader + dequantisation) is NOT needed by
`pack` / `unpack` (a small strict reader `gguf_parse` + `ggufq.c` is used); `gguf` is only an optional extra for the
helpers `predict` / `_dequant` / `_predict_iq3s` / `_grid3` and for building test fixtures.
"""
import hashlib, io, json, os, struct, sys, time
import numpy as np

MAGIC = b"FDLGGUF1"
MAGIC2 = b"FDLGGUF2"                                               # trailer of a container whose file table is checksummed
CHUNK = 1 << 15                                                    # blocks per chunk
# block bytes, weights per block, law byte slices, code byte slice, code range (ggml struct layouts)
BLOCK = {
    "Q8_0": (34, 32, [slice(0, 2)], slice(2, 34), (-128, 127)),
    "Q4_0": (18, 32, [slice(0, 2)], slice(2, 18), (0, 15)),
    "Q4_1": (20, 32, [slice(0, 4)], slice(4, 20), (0, 15)),
    "Q5_0": (22, 32, [slice(0, 2)], slice(2, 22), (0, 31)),
    "Q5_1": (24, 32, [slice(0, 4)], slice(4, 24), (0, 31)),
    "IQ4_NL": (18, 32, [slice(0, 2)], slice(2, 18), (0, 15)),
    "Q2_K": (84, 256, [slice(0, 16), slice(80, 84)], slice(16, 80), (0, 3)),
    "Q3_K": (110, 256, [slice(96, 110)], slice(0, 96), (0, 7)),
    "Q4_K": (144, 256, [slice(0, 16)], slice(16, 144), (0, 15)),
    "Q5_K": (176, 256, [slice(0, 16)], slice(16, 176), (0, 31)),
    "Q6_K": (210, 256, [slice(192, 210)], slice(0, 192), (0, 63)),
    "IQ4_XS": (136, 256, [slice(0, 8)], slice(8, 136), (0, 15)),
    "IQ3_S": (110, 256, [slice(0, 2), slice(106, 110)], slice(2, 106), (0, 511)),
    # codebook types (CBOOK below): the law is the fp16 scale and the 4-bit multipliers of the sub-blocks; in the two XXS
    # types a multiplier is the high half of a byte whose low half holds sign bits (LAWMASK). The "code bytes" entry is
    # only the rest of the block: these types have no Python layout helpers, the C library is their one implementation
    "IQ2_XXS": (66, 256, [slice(0, 2)] + [slice(9 + 8 * i, 10 + 8 * i) for i in range(8)], slice(2, 66), (0, 287)),
    "IQ2_XS": (74, 256, [slice(0, 2), slice(66, 74)], slice(2, 66), (0, 543)),
    "IQ2_S": (82, 256, [slice(0, 2), slice(74, 82)], slice(2, 74), (0, 1055)),
    "IQ3_XXS": (98, 256, [slice(0, 2)] + [slice(69 + 4 * i, 70 + 4 * i) for i in range(8)], slice(2, 98), (0, 271)),
    # 1-bit codebook types: IQ1_S keeps a 3-bit multiplier in bits 4-6 of the high byte of each of its 8 words; IQ1_M keeps
    # 16 of them and the fp16 scale (its four nibbles on top of the four words) in its last 8 bytes
    "IQ1_S": (50, 256, [slice(0, 2)] + [slice(35 + 2 * i, 36 + 2 * i) for i in range(8)], slice(2, 50), (0, 2111)),
    "IQ1_M": (56, 256, [slice(48, 56)], slice(0, 48), (0, 2111)),
}
# how fine a type's values are, used only to choose the reference: a file may be predicted from one of its own
# fineness or finer, never from a coarser one (bits per weight, with the float types above every quant)
FINE = {"F32": 6.0, "BF16": 5.2, "F16": 5.0, "Q8_0": 4.0, "Q6_K": 3.0, "Q5_K": 2.6, "Q5_0": 2.5, "Q5_1": 2.5,
        "Q4_K": 2.2, "IQ4_XS": 2.1, "Q4_0": 2.0, "Q4_1": 2.0, "IQ4_NL": 2.0, "Q3_K": 1.5, "IQ3_S": 1.4, "IQ3_XXS": 1.3,
        "Q2_K": 1.0, "IQ2_S": 0.9, "IQ2_XS": 0.8, "IQ2_XXS": 0.7, "IQ1_M": 0.5, "IQ1_S": 0.4}
TABLE = {"IQ4_NL", "IQ4_XS"}                                       # non-linear codebook: predict the nearest code value
NCODE = {"IQ3_S": 320, "IQ2_XXS": 256, "IQ2_XS": 256, "IQ2_S": 288, "IQ3_XXS": 288, "IQ1_S": 40, "IQ1_M": 64}   # integer codes per block when not one per weight
# codebook types -> sign codes per block (the rest of the block's codes are one rank code per group of 4 or 8 weights).
# Coded by src_c/ggufq.c "codebook types": stored sign XOR predicted sign; rank of the stored codebook row among the
# rows nearest to the reference. Sign codes and rank codes are two separate streams of the segment ("sg", "res").
# IQ3_S is coded this way in every new container (segment flag "cb"); without the flag it is the older residual coding.
# IQ1_S / IQ1_M: the rows are signed, so there are no sign codes; their first codes are the shift codes (+-1/8 a
# sub-block / a group), kept in the same stream.
CBOOK = {"IQ2_XXS": 224, "IQ2_XS": 224, "IQ2_S": 256, "IQ3_XXS": 224, "IQ3_S": 256, "IQ1_S": 8, "IQ1_M": 32}
LAWMASK = {"IQ2_XXS": 0xF0, "IQ3_XXS": 0xF0, "IQ1_S": 0x70}         # one-byte law fields: only these bits are law
# The law of a codebook block: step of a sub-block = d * (a0 + m * multiplier) * f, d an fp16, multiplier 0..15.
# ty -> (sub-blocks, f, a0, m, c, largest multiplier). ggml starts its scale search of a sub-block at max|x| / (levels), so the step is
# close to c * max|x| of the sub-block: measured c the same within 0.3 % over the tensors of a model
#  The c here is only the fallback; the packer fits it per tensor ("lk").
CBLAW = {"IQ2_XXS": (8, 0.25, 0.5, 1.0, 0.0207, 15), "IQ2_XS": (16, 0.25, 0.5, 1.0, 0.0226, 15), "IQ2_S": (16, 0.25, 0.5, 1.0, 0.0226, 15),
         "IQ3_XXS": (8, 0.5, 0.5, 1.0, 0.0164, 15), "IQ3_S": (8, 1.0, 1.0, 2.0, 0.0679, 15),
         "IQ1_S": (8, 1.0, 1.0, 2.0, 0.65, 7), "IQ1_M": (16, 1.0, 1.0, 2.0, 0.73, 7)}
KV4 = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
MID4 = (KV4[1:] + KV4[:-1]) / np.float32(2)
# legacy repacked types (ggml ids 31-33, 36-38): base blocks of nr rows interleaved in chunks of bsi bytes
INTERLEAVED = {"Q4_0_4_4": ("Q4_0", 4, 4), "Q4_0_4_8": ("Q4_0", 4, 8), "Q4_0_8_8": ("Q4_0", 8, 8),
               "IQ4_NL_4_4": ("IQ4_NL", 4, 4), "IQ4_NL_4_8": ("IQ4_NL", 4, 8), "IQ4_NL_8_8": ("IQ4_NL", 8, 8)}
_GRID3 = []


def _grid3():
    if not _GRID3:
        from gguf import quants
        quants.IQ3_S.init_grid()
        g = np.asarray(quants.IQ3_S.grid, np.float32).reshape(512, 4)
        _GRID3.append(g)
    return _GRID3[0]


def _ilv_index(nr, bsi):
    i = np.arange(16 * nr)
    return (i % (nr * bsi)) // bsi, (i // (nr * bsi)) * bsi + i % bsi


def deinterleave(raw, ne0, nr, bsi, xor):
    """repacked bytes -> standard 18-byte blocks in weight order (rows x blocks per row)"""
    nbx = ne0 // 32; sb = raw.reshape(-1, nbx, 18 * nr); g = sb.shape[0]
    sid, soff = _ilv_index(nr, bsi)
    qs = np.empty((g, nbx, nr, 16), np.uint8); qs[:, :, sid, soff] = sb[:, :, 2 * nr:] ^ np.uint8(xor)
    out = np.empty((g, nr, nbx, 18), np.uint8)
    out[..., 0:2] = sb[:, :, :2 * nr].reshape(g, nbx, nr, 2).transpose(0, 2, 1, 3)
    out[..., 2:] = qs.transpose(0, 2, 1, 3)
    return out.reshape(-1, 18)


def interleave(blocks, ne0, nr, bsi, xor):
    nbx = ne0 // 32; b = blocks.reshape(-1, nr, nbx, 18).transpose(0, 2, 1, 3); g = b.shape[0]
    sid, soff = _ilv_index(nr, bsi)
    sb = np.empty((g, nbx, 18 * nr), np.uint8)
    sb[:, :, :2 * nr] = b[..., 0:2].reshape(g, nbx, 2 * nr)
    sb[:, :, 2 * nr:] = b[..., 2:][:, :, sid, soff] ^ np.uint8(xor)
    return sb.reshape(-1)
FLOAT = {"F16": np.float16, "F32": np.float32, "BF16": None}


def _zstd():
    try: import zstandard
    except ImportError:
        raise ImportError("mlcodec-gguf needs the zstandard package: pip install zstandard") from None
    return zstandard


# ---------------------------------------------------------------- integer codes <-> code bytes (llama.cpp layouts)
def codes_of(cb, ty):
    """code bytes (blocks, code bytes per block) -> integer code per weight (blocks, weights per block), int16"""
    n = cb.shape[0]
    if ty == "Q8_0":
        return cb.view(np.int8).astype(np.int16)
    if ty == "IQ3_S":                                                # [256 sign bits, 64 grid indices of 9 bits]
        bits = np.arange(8, dtype=np.uint8)
        hb = ((cb[:, 64:72, None] >> bits) & 1).reshape(n, 64).astype(np.int16)
        sg = ((cb[:, 72:104, None] >> bits) & 1).reshape(n, 256).astype(np.int16)
        return np.concatenate([sg, cb[:, 0:64].astype(np.int16) | (hb << 8)], axis=1)
    if ty in ("Q4_0", "Q4_1", "IQ4_NL", "Q5_0", "Q5_1"):
        qs = cb[:, -16:]; q = np.empty((n, 32), np.int16)
        q[:, 0:16] = qs & 15; q[:, 16:32] = qs >> 4
        if ty in ("Q5_0", "Q5_1"):
            qh = np.ascontiguousarray(cb[:, 0:4]).view("<u4").reshape(n, 1)
            q += (((qh >> np.arange(32, dtype=np.uint32)) & 1) << 4).astype(np.int16)
        return q
    if ty == "IQ4_XS":
        q = np.empty((n, 256), np.int16)
        for ib in range(8):
            s = cb[:, 16 * ib:16 * ib + 16]; q[:, 32 * ib:32 * ib + 16] = s & 15; q[:, 32 * ib + 16:32 * ib + 32] = s >> 4
        return q
    if ty in ("Q2_K", "Q3_K"):
        qs = cb[:, 0:64] if ty == "Q2_K" else cb[:, 32:96]; q = np.empty((n, 256), np.int16)
        for h in range(2):
            for j in range(4):
                v = ((qs[:, h * 32:(h + 1) * 32] >> (2 * j)) & 3).astype(np.int16)
                if ty == "Q3_K": v += (((cb[:, 0:32] >> (4 * h + j)) & 1) << 2).astype(np.int16)
                q[:, h * 128 + j * 32:h * 128 + (j + 1) * 32] = v
        return q
    if ty in ("Q4_K", "Q5_K"):
        qs = cb[:, 0:128] if ty == "Q4_K" else cb[:, 32:160]
        q = np.empty((n, 256), np.int16)
        for g in range(4):
            q[:, g * 64:g * 64 + 32] = qs[:, g * 32:(g + 1) * 32] & 15
            q[:, g * 64 + 32:(g + 1) * 64] = qs[:, g * 32:(g + 1) * 32] >> 4
        if ty == "Q5_K":
            qh = cb[:, 0:32]
            for g in range(8):
                q[:, g * 32:(g + 1) * 32] += (((qh >> g) & 1) << 4).astype(np.int16)
        return q
    if ty == "Q6_K":
        ql = cb[:, 0:128]; qh = cb[:, 128:192]; q = np.empty((n, 256), np.int16)
        for h in range(2):
            l = ql[:, h * 64:(h + 1) * 64]; g = qh[:, h * 32:(h + 1) * 32]
            for j in range(4):
                lo = (l[:, (j % 2) * 32:(j % 2) * 32 + 32] >> (4 * (j // 2))) & 15
                q[:, h * 128 + j * 32:h * 128 + (j + 1) * 32] = lo.astype(np.int16) + (((g >> (2 * j)) & 3).astype(np.int16) << 4)
        return q
    raise KeyError(ty)


def code_bytes(q, ty):
    """inverse of codes_of"""
    n = q.shape[0]
    if ty == "Q8_0":
        return q.astype(np.int8).view(np.uint8)
    if ty == "IQ3_S":
        w = (np.uint32(1) << np.arange(8, dtype=np.uint32))
        sg = ((q[:, 0:256] & 1).astype(np.uint32).reshape(n, 32, 8) * w).sum(axis=2).astype(np.uint8)
        idx = q[:, 256:320]
        hb = (((idx >> 8) & 1).astype(np.uint32).reshape(n, 8, 8) * w).sum(axis=2).astype(np.uint8)
        return np.concatenate([(idx & 255).astype(np.uint8), hb, sg], axis=1)
    if ty in ("Q4_0", "Q4_1", "IQ4_NL", "Q5_0", "Q5_1"):
        qs = ((q[:, 0:16] & 15) | ((q[:, 16:32] & 15) << 4)).astype(np.uint8)
        if ty not in ("Q5_0", "Q5_1"):
            return qs
        qh = ((((q >> 4) & 1).astype(np.uint32)) << np.arange(32, dtype=np.uint32)).sum(axis=1, dtype=np.uint32)
        return np.concatenate([qh.astype("<u4").view(np.uint8).reshape(n, 4), qs], axis=1)
    if ty == "IQ4_XS":
        out = np.empty((n, 128), np.uint8)
        for ib in range(8):
            out[:, 16 * ib:16 * ib + 16] = (q[:, 32 * ib:32 * ib + 16] & 15) | ((q[:, 32 * ib + 16:32 * ib + 32] & 15) << 4)
        return out
    if ty in ("Q2_K", "Q3_K"):
        qs = np.zeros((n, 64), np.uint8); hm = np.zeros((n, 32), np.uint8)
        for h in range(2):
            for j in range(4):
                v = q[:, h * 128 + j * 32:h * 128 + (j + 1) * 32]
                qs[:, h * 32:(h + 1) * 32] |= ((v & 3) << (2 * j)).astype(np.uint8)
                if ty == "Q3_K": hm |= (((v >> 2) & 1) << (4 * h + j)).astype(np.uint8)
        return qs if ty == "Q2_K" else np.concatenate([hm, qs], axis=1)
    if ty in ("Q4_K", "Q5_K"):
        qs = np.empty((n, 128), np.uint8)
        for g in range(4):
            qs[:, g * 32:(g + 1) * 32] = (q[:, g * 64:g * 64 + 32] & 15) | ((q[:, g * 64 + 32:(g + 1) * 64] & 15) << 4)
        if ty == "Q4_K":
            return qs
        qh = np.zeros((n, 32), np.uint8)
        for g in range(8):
            qh |= (((q[:, g * 32:(g + 1) * 32] >> 4) & 1) << g).astype(np.uint8)
        return np.concatenate([qh, qs], axis=1)
    if ty == "Q6_K":
        ql = np.zeros((n, 128), np.uint8); qh = np.zeros((n, 64), np.uint8)
        for h in range(2):
            for j in range(4):
                v = q[:, h * 128 + j * 32:h * 128 + (j + 1) * 32]
                ql[:, h * 64 + (j % 2) * 32:h * 64 + (j % 2) * 32 + 32] |= ((v & 15) << (4 * (j // 2))).astype(np.uint8)
                qh[:, h * 32:(h + 1) * 32] |= (((v >> 4) & 3) << (2 * j)).astype(np.uint8)
        return np.concatenate([ql, qh], axis=1)
    raise KeyError(ty)


# ---------------------------------------------------------------- the prediction (identical in pack and unpack)
def _lawfull(GQ, ty, ref, pr, head, nh, nl, threads, sm=None):
    """The predicted law, with the scales of any block whose d (or dmin) was NOT predicted right re-derived against the
    d the file itself holds. Where d is right, llama.cpp's own arithmetic is reproduced exactly and nothing is gained
    by conditioning (measured: conditioning every block made Q6_K worse, 1.24 -> 1.86 % of the file, because d / its
    own fp16 rounding is not bit-identical to the quantiser's iscale); where d is wrong, every scale of the block moves
    and conditioning is what saves it. Both sides compute the same mask from `head`, which the stored difference
    carries, so the choice costs no bits."""
    if nh >= nl:
        return pr
    m = (head != pr[:, :nh]).any(axis=1)
    k = int(m.sum())
    if k:
        v = np.concatenate([head[m], pr[m, nh:]], axis=1)
        if sm is not None: pr[m, nh:] = GQ.lawcond_sm(ty, np.ascontiguousarray(sm[m]), v, threads)[:, nh:]   # the search was done once already
        else: pr[m, nh:] = GQ.lawcond(ty, np.ascontiguousarray(ref[m]), v, threads)[:, nh:]
    return pr


def _dequant(blocks, ty):
    from gguf import quants
    from gguf.constants import GGMLQuantizationType as T
    return quants.dequantize(np.ascontiguousarray(blocks).reshape(-1), T[ty]).reshape(blocks.shape[0], -1).astype(np.float32)


def predict(law_blocks, ref, ty):
    """law_blocks: whole blocks whose code bytes are ignored; ref: float32 (blocks, weights). -> predicted codes int16"""
    bs, wpb, laws, cs, (lo, hi) = BLOCK[ty]
    n = law_blocks.shape[0]
    if ty == "IQ3_S":
        return _predict_iq3s(law_blocks, ref)
    if ty in TABLE:                                                  # value = step(w) * KV4[code]: nearest table entry
        z = law_blocks.copy(); z[:, cs] = code_bytes(np.zeros((n, wpb), np.int16), ty)
        o = law_blocks.copy(); o[:, cs] = code_bytes(np.ones((n, wpb), np.int16), ty)
        with np.errstate(all="ignore"):
            step = (_dequant(o, ty) - _dequant(z, ty)) / (KV4[1] - KV4[0])
            ok = np.isfinite(step) & (step != 0)
            t = np.where(ok, ref / np.where(ok, step, np.float32(1)), np.float32(0))
        p = np.searchsorted(MID4, np.nan_to_num(t, nan=0.0)).astype(np.int16)
        return np.where(ok, p, 0).astype(np.int16)
    z = law_blocks.copy(); z[:, cs] = code_bytes(np.zeros((n, wpb), np.int16), ty)
    o = law_blocks.copy(); o[:, cs] = code_bytes(np.ones((n, wpb), np.int16), ty)
    with np.errstate(all="ignore"):                                  # random law bytes may decode to inf / nan
        b = _dequant(z, ty); a = _dequant(o, ty) - b
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        p = np.rint((ref - b) / np.where(a != 0, a, np.float32(1)))
    p = np.nan_to_num(np.where(a != 0, p, 0), nan=0.0, posinf=hi, neginf=lo)
    return np.clip(p, lo, hi).astype(np.int16)


def _predict_iq3s(law_blocks, ref):
    """signs from the sign of the reference; grid index = nearest of the 512 grid points to |ref| / step under the
    stored scales. Elementwise float32 only (no BLAS), so the result is the same on every machine."""
    n = law_blocks.shape[0]; g = _grid3(); out = np.empty((n, 320), np.int16)
    with np.errstate(all="ignore"):
        d = np.ascontiguousarray(law_blocks[:, 0:2]).view(np.float16).astype(np.float32)
        sc = law_blocks[:, 106:110]
        s8 = np.stack([sc & 15, sc >> 4], axis=2).reshape(n, 8).astype(np.float32)
        db = d * (np.float32(1) + np.float32(2) * s8)
        ok = np.isfinite(db) & (db != 0)
        a = np.abs(ref).reshape(n, 8, 32) / np.where(ok, db, np.float32(1))[:, :, None]
        a = np.nan_to_num(np.where(ok[:, :, None], a, np.float32(0)), nan=0.0, posinf=0.0).reshape(n * 64, 4)
    out[:, 0:256] = (ref < 0).reshape(n, 256)
    idx = np.empty(n * 64, np.int16); step = 1 << 15
    for i in range(0, n * 64, step):
        av = a[i:i + step]; dist = np.zeros((av.shape[0], 512), np.float32)
        for j in range(4):
            df = av[:, j:j + 1] - g[None, :, j]; dist += df * df
        idx[i:i + step] = np.argmin(dist, axis=1)
    out[:, 256:320] = idx.reshape(n, 64)
    return out


def float_bits(ref32, ty):
    """the reference converted to the tensor's own float type, as raw bits (round to nearest even, deterministic)"""
    if ty == "F32":
        return ref32.view(np.uint32)
    if ty == "F16":
        with np.errstate(all="ignore"):
            return ref32.astype(np.float16).view(np.uint16)
    u = ref32.view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    return np.where(np.isnan(ref32), ((u >> np.uint32(16)) | np.uint32(0x40)).astype(np.uint16), r)


# ---------------------------------------------------------------- reading GGUF files
def _is_st(path):
    return str(path).lower().endswith(".safetensors")


def _st_tensors(path):
    """the float tensors of a safetensors file, in the same form as _tensors(): (name, type, n, offset, bytes, last dimension),
    ordered by offset; None when the header cannot be read. Other dtypes are left out (their bytes fall into gaps)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8: return None
        n = struct.unpack("<Q", head)[0]
        if n < 2 or n > min(size - 8, 1 << 28): return None
        try: h = json.loads(f.read(n))
        except ValueError: return None
    out = []
    for name, v in h.items():
        if name == "__metadata__" or not isinstance(v, dict): continue
        try:
            dt = v["dtype"]; shape = [int(x) for x in v["shape"]]; a, b = (int(x) for x in v["data_offsets"])
        except (KeyError, TypeError, ValueError): return None
        if dt not in FLOAT: continue
        cnt = int(np.prod(shape, dtype=np.int64)) if shape else 1
        if cnt <= 0 or b - a != cnt * (4 if dt == "F32" else 2) or a < 0 or 8 + n + b > size: return None
        out.append((name, dt, cnt, 8 + n + a, b - a, shape[-1] if shape else 1))
    out.sort(key=lambda x: x[3])
    if any(out[i][3] + out[i][4] > out[i + 1][3] for i in range(len(out) - 1)): return None
    return out


def _ilv_sample(mm, t):
    """the first rows of a repacked tensor (Q4_0_4_4 ...) as plain blocks, once for each XOR convention -> (base type, [blocks, blocks])"""
    name, ty, n, off, nb, ne0 = t[:6]; bty, nr, bsi = INTERLEAVED[ty]; grp = BLOCK[bty][0] * nr * (ne0 // 32)
    raw = np.frombuffer(mm, np.uint8, min(nb, grp * 64), off)
    return bty, [deinterleave(raw, ne0, nr, bsi, xr) for xr in (0x88, 0)]


def _orders(n):
    """the row / column orders llama.cpp's converters make, for n rows -> (kind, detail, order): 'rope', the head order of attn_q /
    attn_k of the Llama family (heads x 2 x half, swapped, or its inverse); 'heads', Qwen3.5's V heads (the first rows stay, then
    groups x heads x rows a head with the first two swapped, or its inverse)"""
    a = np.arange(n); yield "same", 0, a
    for h in range(1, n // 2 + 1):
        if n % (2 * h) == 0 and n // (2 * h) > 1:
            yield "rope", h, a.reshape(h, 2, -1).swapaxes(1, 2).reshape(-1); yield "rope", -h, a.reshape(h, -1, 2).swapaxes(1, 2).reshape(-1)
    for h in (32, 64, 96, 128, 160, 192, 256):
        for r in range(2, 65):
            for k in range(2, 65):
                pre = n - k * r * h
                if pre < 0: break
                yield "heads", (pre, k, r, h), np.concatenate([a[:pre], pre + np.arange(k * r * h).reshape(k, r, h).swapaxes(0, 1).reshape(-1)])


def _snap_order(pm, least=0.9, fits=None):
    """an order measured on rounded data has a few rows wrong; when one of the converters' orders agrees with at least `least` of
    it, that one is meant. fits(rows, from): does the content agree there? (rows that are nearly equal, or all zero, can be
    measured as each other). -> (order, (kind, detail) or None)"""
    if fits is None: fits = lambda r, o: o == pm[r]
    n = pm.size; best = (0.0, None, None)
    if n > 1 << 15: return pm, None
    probe = np.unique(np.linspace(0, n - 1, min(n, 64)).astype(np.int64)); every = np.arange(n)
    for kind, det, o in _orders(n):
        if fits(probe, o[probe]).mean() < least - 0.15: continue
        s = float(fits(every, o).mean())
        if s > best[0]: best = (s, o, (kind, det))
        if s == 1.0: break
    return (best[1].astype(np.uint32), best[2]) if best[0] >= least else (pm, None)


def _pair(GQ, mm, t, cands, threads):
    """the upstream tensor, among those with the same number of elements, that predicts tensor t best on a sample from its
    middle - or None when none does. cands: [(map, path, tensor)]. A float tensor is scored by the share of values that are
    bit-equal after the cast, a quantised one by the share of codes predicted exactly. Names are used only to try the
    tensors with the same first number (the layer) first; the choice is by measurement."""
    import re
    name, ty, n, off, nb = t[:5]; num = re.findall(r"\d+", name)[:1]
    first = [c for c in cands if re.findall(r"\d+", c[2][0])[:1] == num]; rest = [c for c in cands if re.findall(r"\d+", c[2][0])[:1] != num]
    if ty in FLOAT:
        isz = 4 if ty == "F32" else 2; m = min(n, 1 << 14); floor = 0.5
        def score_at(fr):                                           # the share of bit-equal values on a sample at fraction fr of the tensor
            w0 = int((n - m) * fr); act = np.frombuffer(mm, np.uint32 if ty == "F32" else np.uint16, m, off + isz * w0)
            return lambda cm, ct: float((float_bits(_ref_values(cm, ct, w0, w0 + m), ty) == act).mean())
    elif ty in BLOCK and GQ.supported(ty):
        bsz, wpb, nc = GQ.info(ty); nblk = nb // bsz; m = min(nblk, max(16, (1 << 14) // wpb)); floor = 0.3
        def score_at(fr):                                           # the share of codes predicted exactly, the same way
            i0 = int((nblk - m) * fr); act = np.frombuffer(mm, np.uint8, m * bsz, off + i0 * bsz).reshape(-1, bsz)
            def sc_(cm, ct):
                h, tot = _hits(GQ, ty, act, _ref_values(cm, ct, i0 * wpb, (i0 + m) * wpb).reshape(-1, wpb), threads)
                return h / max(tot, 1)
            return sc_
    else:
        return None
    score = score_at(0.5)
    def score3(cm, ct):                                              # format 2: also an eighth from each end - a tensor whose middle
        return min(score_at(f)(cm, ct) for f in (0.5, 0.125, 0.875))  # is in place can be reordered elsewhere (Qwen3.5's attn_qkv: V rows)
    got = None; gs = 0.0
    for group in (first[:32], rest[:64]):                            # the same layer first; the others only if none of those fits
        sc = [score(cm, ct) for cm, cp, ct in group]
        if sc and max(sc) >= floor: k = int(np.argmax(sc)); got = (group[k][1], group[k][2]); gs = max(sc); gcm = group[k][0]; break
    gs = score3(gcm, got[1]) if got is not None else 0.0
    c = t[5] if len(t) > 5 else 0
    if gs < 0.95 and c and 1 < n // c <= 1 << 16 and n % c == 0 and n <= 1 << 26:   # the same rows in another order? (also for a partial pair: Qwen3.5's V heads)
        rows = n // c; cols = np.unique(np.linspace(0, c - 1, min(c, 48)).astype(np.int64)); mine = None
        for cm, cp, ct in (first + rest)[:8]:                        # the same layer first, then the others
            if ct[1] not in FLOAT or (ct[5] if len(ct) > 5 else 0) != c: continue
            if mine is None:
                mine = _ref_values(mm, t, 0, n).reshape(rows, c)[:, cols].astype(np.float64); m2 = (mine * mine).sum(1)
            theirs = _ref_values(cm, ct, 0, n).reshape(rows, c)[:, cols].astype(np.float64); t2 = (theirs * theirs).sum(1)
            perm = np.empty(rows, np.uint32)
            for a in range(0, rows, 2048):
                perm[a:a + 2048] = np.argmin(m2[a:a + 2048, None] + t2[None, :] - 2.0 * (mine[a:a + 2048] @ theirs.T), axis=1)
            if np.array_equal(perm, np.arange(rows)): continue
            near = m2 + t2[perm] - 2.0 * (mine * theirs[perm]).sum(1)
            fits = lambda r, o: m2[r] + t2[o] - 2.0 * (mine[r] * theirs[o]).sum(1) <= 1.5 * near[r] + 1e-9 * (m2[r] + 1e-30)
            perm = _snap_order(perm, fits=fits)[0]
            if np.array_equal(perm, np.arange(rows)): continue       # only nearly equal rows had changed places
            cand = tuple(ct[:6]) + (perm,); s_ = score3(cm, cand)
            if s_ >= floor and s_ > gs: got = (cp, cand); gs = s_; break
        mine = theirs = None
    if gs < 0.95 and c and 1 < n // c and n % c == 0 and n <= 1 << 26 and c <= 1 << 16:   # the same COLUMNS in another order (Qwen3.5's ssm_out)
        rows = n // c; rsel = np.unique(np.linspace(0, rows - 1, min(rows, 48)).astype(np.int64)); mine = None
        for cm, cp, ct in (first + rest)[:8]:
            if ct[1] not in FLOAT or (ct[5] if len(ct) > 5 else 0) != c or (len(ct) > 6 and ct[6] is not None): continue
            if mine is None:
                mine = _ref_values(mm, t, 0, n).reshape(rows, c)[rsel].T.astype(np.float64); m2 = (mine * mine).sum(1)
            theirs = _ref_values(cm, ct, 0, n).reshape(rows, c)[rsel].T.astype(np.float64); t2 = (theirs * theirs).sum(1)
            perm = np.empty(c, np.uint32)
            for a in range(0, c, 2048):
                perm[a:a + 2048] = np.argmin(m2[a:a + 2048, None] + t2[None, :] - 2.0 * (mine[a:a + 2048] @ theirs.T), axis=1)
            if np.array_equal(perm, np.arange(c)): continue
            near = m2 + t2[perm] - 2.0 * (mine * theirs[perm]).sum(1)
            fits = lambda r, o: m2[r] + t2[o] - 2.0 * (mine[r] * theirs[o]).sum(1) <= 1.5 * near[r] + 1e-9 * (m2[r] + 1e-30)
            perm = _snap_order(perm, fits=fits)[0]
            if np.array_equal(perm, np.arange(c)): continue
            if np.unique(perm).size != c: continue
            cand = tuple(ct[:6]) + (None, None, None, perm); s_ = score3(cm, cand)
            if s_ >= floor and s_ > gs: got = (cp, cand); gs = s_; break
        mine = theirs = None
    if got is None and ty in FLOAT and c and n % c == 0 and n // c >= 2:          # the same weights with per-channel scales moved?
        got = _pair_scaled(mm, t, (first + rest)[:16], c)       # the same layer first, then the others
    act = score = None                                               # no view of the map may outlive this call
    return got


def _pair_scaled(mm, t, cands, c):
    """a float tensor that is a float reference times one factor a column (Qwen's own fp16 GGUF files: the published
    weights after an AWQ-style scale search). The factor of each column: the median ratio on up to 256 rows from the
    middle, then the float32 neighbour (+-8 steps) that gives most exact values there. -> (path, tensor + scales) when
    at least half the sampled values come back exactly, else None"""
    name, ty, n, off, nb = t[:5]; rows = n // c; mr = min(rows, 256); r0 = (rows - mr) // 2; w0, w1 = r0 * c, (r0 + mr) * c
    isz = 4 if ty == "F32" else 2
    act = np.frombuffer(mm, np.uint32 if ty == "F32" else np.uint16, w1 - w0, off + isz * w0).reshape(mr, c)
    gv = _ref_values(mm, (name, ty, n, off, nb), w0, w1).reshape(mr, c)
    for cm, cp, ct in cands:
        if ct[1] not in FLOAT or (ct[5] if len(ct) > 5 else 0) != c or (len(ct) > 6 and ct[6] is not None): continue
        u = _ref_values(cm, ct, w0, w1).reshape(mr, c)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(np.abs(u) > 1e-6, gv / u, np.nan)
            if np.isnan(r).all(axis=0).any(): continue
            c0 = np.nanmedian(r, axis=0).astype(np.float32)
        if not np.isfinite(c0).all() or (c0 == 0).any(): continue
        best = np.full(c, -1); cs = c0.copy()
        for k in range(-8, 9):
            cc = (c0.view(np.int32) + k).view(np.float32)
            with np.errstate(over="ignore", invalid="ignore"):
                hit = (float_bits((u * cc[None, :]).reshape(-1), ty).reshape(mr, c) == act).sum(0)
            up = hit > best; best = np.where(up, hit, best); cs = np.where(up, cc, cs)
        if best.sum() >= 0.5 * mr * c: return cp, tuple(ct[:6]) + (None, cs.astype(np.float32))
        got = _pair_two_sided(mm, t, cm, cp, ct, c, u, gv, act, mr, r0)
        if got is not None: return got
    return None


def _pair_two_sided(mm, t, cm, cp, ct, c, u, gv, act, mr, r0):
    """the reference times one factor a column AND one a row (a matrix whose input and output channels were both
    rescaled, e.g. ffn_up between ffn_norm and ffn_down). Column factors from the sample (log-ratio medians, then the
    best float32 neighbour per column), row factors for EVERY row of the tensor (each row's own median, then its best
    neighbour): the row factors cost one float32 a row. -> (path, tensor + both scales) or None"""
    name, ty, n, off, nb = t[:5]; rows = n // c
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.where((np.abs(u) > 1e-6) & (gv != 0), np.log(np.abs(gv / u)), np.nan)
        if np.isnan(lr).all(axis=0).any() or np.isnan(lr).all(axis=1).any(): return None
        rr = np.zeros(mr); cc = np.zeros(c)
        for _ in range(6):
            cc = np.nanmedian(lr - rr[:, None], axis=0); rr = np.nanmedian(lr - cc[None, :], axis=1)
    sg = np.sign(np.nanmedian(np.where(np.abs(u) > 1e-6, gv / np.where(u == 0, 1, u), np.nan), axis=0))
    cs0 = (np.exp(cc) * np.where(sg == 0, 1, sg)).astype(np.float32); rs_s = np.exp(rr).astype(np.float32)
    if not (np.isfinite(cs0).all() and np.isfinite(rs_s).all()): return None
    best = np.full(c, -1); cs = cs0.copy()
    for k in range(-8, 9):                                           # columns, rows of the sample held at their fit
        cc_ = (cs0.view(np.int32) + k).view(np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            hit = (float_bits(((u * cc_[None, :]) * rs_s[:, None]).reshape(-1), ty).reshape(mr, c) == act).sum(0)
        up = hit > best; best = np.where(up, hit, best); cs = np.where(up, cc_, cs)
    rs = np.empty(rows, np.float32); tot = 0; isz = 4 if ty == "F32" else 2
    for a in range(0, rows, 256):                                    # every row: its own factor
        b = min(rows, a + 256); w0, w1 = a * c, b * c
        g = _ref_values(mm, (name, ty, n, off, nb), w0, w1).reshape(b - a, c); uu = _ref_values(cm, ct, w0, w1).reshape(b - a, c) * cs[None, :]
        ac = np.frombuffer(mm, np.uint32 if ty == "F32" else np.uint16, w1 - w0, off + isz * w0).reshape(b - a, c)
        with np.errstate(divide="ignore", invalid="ignore"):
            r0_ = np.nanmedian(np.where(np.abs(uu) > 1e-6, g / uu, np.nan), axis=1).astype(np.float32)
        r0_ = np.where(np.isfinite(r0_), r0_, np.float32(1)); bh = np.full(b - a, -1); rb = r0_.copy()
        for k in range(-8, 9):
            rk = (r0_.view(np.int32) + k).view(np.float32)
            with np.errstate(over="ignore", invalid="ignore"):
                hit = (float_bits((uu * rk[:, None]).reshape(-1), ty).reshape(b - a, c) == ac).sum(1)
            up = hit > bh; bh = np.where(up, hit, bh); rb = np.where(up, rk, rb)
        rs[a:b] = rb; tot += int(bh.sum())
    if tot >= 0.5 * n: return cp, tuple(ct[:6]) + (None, cs.astype(np.float32), rs)
    return None


def _tensors(path):
    """[(name, type name, n elements, absolute data offset, n bytes)] in file order, or None for a file the strict
    parser rejects (it is then stored whole, as opaque bytes). A .safetensors file gives its float tensors."""
    if _is_st(path): return _st_tensors(path)
    import mmap
    from .gguf_parse import parse, Malformed
    with open(path, "rb") as f:
        if os.fstat(f.fileno()).st_size == 0: return None
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            return parse(mm)["tensors"]
        except Malformed:
            return None
        finally:
            mm.close()


def _f16_to_f32(src):
    """float16 -> float32, the conversion spread over the process's threads (numpy converts without the interpreter lock)"""
    n = src.size; out = np.empty(n, np.float32)
    if n < 1 << 20:
        out[:] = src; return out
    from . import _ggufq as GQ
    def run(ab): out[ab[0]:ab[1]] = src[ab[0]:ab[1]]
    k = os.cpu_count() or 1; st = -(-n // k)
    GQ._map(run, [(i, min(n, i + st)) for i in range(0, n, st)]); return out


def _sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as g:
        for c in iter(lambda: g.read(1 << 24), b""): h.update(c)
    return h.hexdigest()


class _PrefixHash:
    """sha256 of a file while it is being rebuilt: a thread hashes the segments in file order as soon as each one is
    written (mark), so the check at the end waits only for what was written last. Same digest as _sha_file."""
    def __init__(self, p, offs):
        import threading
        self.offs = [int(v) for v in offs]; self.done = bytearray(len(self.offs) - 1); self.cv = threading.Condition()
        self.stop = False; self.err = None; self.hex = None; self.g = open(p, "rb", buffering=0)   # unbuffered: a read-ahead
        # buffer would keep bytes read before they were written
        self.t = threading.Thread(target=self._run, daemon=True); self.t.start()

    def mark(self, si):
        with self.cv: self.done[si] = 1; self.cv.notify()

    def mark_all(self):
        with self.cv: self.done[:] = b"\x01" * len(self.done); self.cv.notify()

    def _run(self):
        try:
            h = hashlib.sha256(); k = 0; n = len(self.done)
            while k < n:
                with self.cv:
                    while not self.done[k] and not self.stop: self.cv.wait()
                    if self.stop: return
                    j = k
                    while j < n and self.done[j]: j += 1
                a, b = self.offs[k], self.offs[j]; self.g.seek(a)
                while a < b:
                    c = self.g.read(min(1 << 24, b - a))
                    if not c: raise ValueError("rebuilt file is shorter than its segments")
                    h.update(c); a += len(c)
                k = j
            for c in iter(lambda: self.g.read(1 << 24), b""): h.update(c)   # anything past the last segment
            self.hex = h.hexdigest()
        except Exception as e: self.err = e

    def result(self):
        self.mark_all(); self.t.join()
        if self.err is not None: raise self.err
        return self.hex

    def close(self):
        with self.cv: self.stop = True; self.cv.notify()
        self.t.join(); self.g.close()


def _ref_perm(mm, info, w0, w1):
    """the same for a float reference whose rows are taken in the order info[6] (row length info[5])"""
    name, ty, n, off, nb, c, perm = info[:7]
    if ty not in FLOAT or not c: raise ValueError("container: a row permutation needs a float reference")
    isz = 4 if ty == "F32" else 2; rows = nb // isz // c
    if perm.size != rows or rows * c * isz != nb or (rows and int(perm.max()) >= rows): raise ValueError("container: bad row permutation")
    r0 = w0 // c; r1 = -(-w1 // c)
    blk = np.frombuffer(mm, np.float32 if ty == "F32" else np.float16 if ty == "F16" else np.uint16, rows * c, off).reshape(rows, c)[perm[r0:r1]].reshape(-1)
    v = blk if ty == "F32" else _f16_to_f32(blk) if ty == "F16" else (blk.astype(np.uint32) << 16).view(np.float32)
    return v[w0 - r0 * c:w1 - r0 * c]


def _ref_values(mm, info, w0, w1):
    """float32 values of weights w0..w1 of a reference tensor; info[7], when there, is one float32 factor a column
    (row length info[5]) the values are multiplied by: the same weights with per-channel scales moved (AWQ-style)"""
    if len(info) > 9 and info[9] is not None:                       # the reference's columns in a stored order (format 2)
        c = int(info[5]); cp = info[9]
        if not c or cp.size != c or int(cp.max()) >= c: raise ValueError("container: bad column order")
        r0 = w0 // c; r1 = -(-w1 // c)
        v = _ref_values(mm, info[:9], r0 * c, r1 * c).reshape(r1 - r0, c)[:, cp].reshape(-1)
        return v[w0 - r0 * c:w1 - r0 * c]
    if len(info) > 7 and info[7] is not None:
        c = int(info[5]); cs = info[7]; rs = info[8] if len(info) > 8 else None
        if not c or cs.size != c: raise ValueError("container: bad column scales")
        ix = np.arange(w0, w1, dtype=np.int64); v = _ref_values(mm, info[:7], w0, w1) * cs[ix % c]
        if rs is not None:                                           # and one factor a row (scales moved on both sides)
            if int(ix[-1]) // c >= rs.size: raise ValueError("container: bad row scales")
            v = v * rs[ix // c]
        return v
    if len(info) > 6 and info[6] is not None: return _ref_perm(mm, info, w0, w1)
    name, ty, n, off, nb = info[:5]
    if ty == "F32":
        return np.frombuffer(mm, np.float32, w1 - w0, off + 4 * w0).copy()
    if ty == "F16":
        return _f16_to_f32(np.frombuffer(mm, np.float16, w1 - w0, off + 2 * w0))
    if ty == "BF16":
        from . import _ggufq as GQ
        return GQ.bf16(np.frombuffer(mm, np.uint16, w1 - w0, off + 2 * w0))
    from . import _ggufq as GQ
    if GQ.supported(ty):
        bs, wpb = GQ.info(ty)[:2]
        b0, b1 = w0 // wpb, -(-w1 // wpb)
        v = GQ.dequant(ty, np.frombuffer(mm, np.uint8, (b1 - b0) * bs, off + b0 * bs).reshape(-1, bs)).reshape(-1)
        return v[w0 - b0 * wpb:w1 - b0 * wpb]
    raise KeyError(ty)


def _cty(ty):
    """the C coder's name of a codebook type"""
    return "IQ3_S+" if ty == "IQ3_S" else ty


def _hits(GQ, ty, blk, ref, threads):
    """(codes predicted exactly, codes counted) on a sample of blocks. For the codebook types only the rank codes count:
    a sign code is right half the time against ANY reference, which would lift an unrelated one over the floors"""
    if ty in CBOOK:
        r = GQ.encode(_cty(ty), blk, ref, threads)[0][:, CBOOK[ty]:]
        return int((r == 0).sum()), r.size
    res, z = GQ.encode(ty, blk, ref, threads)
    return z, res.size


TERN = {"Q2_0": (64, 18), "PQ2_0": (128, 34), "PTQ1_0": (128, 28)}   # 2-bit and base-3 packings of one ternary code (fork source, commit 9470eb93)


def _tern_decode(ty, raw):
    """block bytes of a TERN type -> (codes uint8 one a weight, 0..3; fp16 bit pattern of the scale of each 64 weights)"""
    qk, bs = TERN[ty]; b = np.frombuffer(raw, np.uint8).reshape(-1, bs)
    if ty == "PTQ1_0":
        d = b[:, 26:28].copy().view(np.uint16).reshape(-1); c = np.empty((len(b), 128), np.uint8)
        for n, p3 in enumerate((1, 3, 9, 27, 81)):
            v = (((b[:, :24].astype(np.uint16) * p3) & 0xFF) * 3) >> 8
            c[:, n * 16:(n + 1) * 16] = v[:, :16]; c[:, 80 + n * 8:80 + (n + 1) * 8] = v[:, 16:24]
            if n < 4: c[:, 120 + n * 2:122 + n * 2] = ((((b[:, 24:26].astype(np.uint16) * p3) & 0xFF) * 3) >> 8)
    else:
        d = b[:, :2].copy().view(np.uint16).reshape(-1); q = b[:, 2:]
        c = np.stack([(q >> s_) & 3 for s_ in (0, 2, 4, 6)], axis=2).reshape(len(b), qk).astype(np.uint8)
    return c.reshape(-1), (np.repeat(d, 2) if qk == 128 else d)


def _tern_encode(ty, c, d64):
    """the inverse: codes and 64-weight scales -> block bytes of TERN type ty (the fork's own quantisers' packing)"""
    qk, bs = TERN[ty]; c = c.reshape(-1, qk).astype(np.uint16); out = np.zeros((len(c), bs), np.uint8)
    if ty == "Q2_0":
        z = (c == 1).all(1); d = np.where(z, np.uint16(0), d64)                    # an all-zero group has absmax 0
        out[:, :2] = d.astype("<u2").view(np.uint8).reshape(-1, 2)
        out[:, 2:] = (c[:, 0::4] | (c[:, 1::4] << 2) | (c[:, 2::4] << 4) | (c[:, 3::4] << 6)).astype(np.uint8)
        return out.tobytes()
    dh = d64.reshape(-1, 2); dv = dh.view(np.float16).astype(np.float32); d = np.where(dv[:, 0] >= dv[:, 1], dh[:, 0], dh[:, 1])   # absmax of 128 = the larger half
    if ty == "PQ2_0":
        out[:, :2] = d.astype("<u2").view(np.uint8).reshape(-1, 2)
        out[:, 2:] = (c[:, 0::4] | (c[:, 1::4] << 2) | (c[:, 2::4] << 4) | (c[:, 3::4] << 6)).astype(np.uint8)
        return out.tobytes()
    t = np.minimum(c, 2)                                             # PTQ1_0: 5 trits a byte, the first the most significant, stored as ceil(v * 256 / 243)
    for j, (a0, cc) in enumerate(((0, 16), (80, 8))):
        v = np.zeros((len(c), cc), np.uint16)
        for n in range(5): v = v * 3 + t[:, a0 + n * cc:a0 + (n + 1) * cc]
        out[:, (0, 16)[j]:(0, 16)[j] + cc] = ((v * 256 + 242) // 243).astype(np.uint8)
    v = np.zeros((len(c), 2), np.uint16)
    for m in range(4): v = v * 3 + t[:, 120 + m * 2:122 + m * 2]
    out[:, 24:26] = ((v * 3 * 256 + 242) // 243).astype(np.uint8); out[:, 26:28] = d.astype("<u2").view(np.uint8).reshape(-1, 2)
    return out.tobytes()


def _seat_key(GQ, t):
    """how good a reference this occurrence of a tensor is: finer first (FINE), then a float, then a larger dtype"""
    name, ty, n, off, nb = t[:5]
    usable = ty in FLOAT or GQ.supported(ty)
    return (FINE.get(ty, 0.0) if usable else -1.0, ty in FLOAT, nb)


def _layout(tl, size):
    """the segments a file is cut into: ('gap', a, b) for bytes between tensors, ('t', tensor) for each tensor"""
    out = []; pos = 0
    for t in tl:
        if t[3] > pos: out.append(("gap", pos, t[3]))
        out.append(("t", t)); pos = t[3] + t[4]
    if size > pos: out.append(("gap", pos, size))
    return out


def _variant(path):
    """one quant variant = all shards of it: 'M-Q4_K_M-00001-of-00003.gguf' -> 'M-Q4_K_M.gguf'"""
    import re
    return re.sub(r"-\d{5}-of-\d{5}(?=\.gguf$)", "", os.path.basename(path), flags=re.I)


def _header_dict(zs, mm, tl):
    first = min(t[3] for t in tl) if tl else len(mm)
    return zs.ZstdCompressionDict(bytes(mm[:first]) or bytes(1), dict_type=zs.DICT_TYPE_RAWCONTENT)


# ---------------------------------------------------------------- pack
class _Out:
    def __init__(self, f):
        self.f = f; self.pos = 0; self.blobs = []

    def put(self, data):
        data = bytes(data); self.f.write(data)
        self.blobs.append((self.pos, len(data))); self.pos += len(data)
        return len(self.blobs) - 1


def _sha(mm, off, n):
    h = hashlib.sha256(); step = 1 << 26
    for i in range(off, off + n, step):
        h.update(mm[i:min(off + n, i + step)])
    return h.hexdigest()


def _float_arr(mlcodec, mm, ty, off, nb):
    raw = np.frombuffer(mm, np.uint16 if ty != "F32" else np.float32, nb // (2 if ty != "F32" else 4), off)
    return mlcodec.as_bf16(raw.view(np.int16)) if ty == "BF16" else (raw.view(np.float16) if ty == "F16" else raw)


DT = {"F16": "float16", "BF16": "bfloat16", "F32": "float32"}


def pack(paths, out_path, threads=None, level=1, log=print, external=(), laws="predict", imatrix=None, hints=False, format2=False):
    """Every tensor (name, element count) gets ONE reference seat: its finest occurrence anywhere in the repo (FINE:
    a float before Q8_0 before Q6_K ..., so a finer tensor is never predicted from a coarser one; round 60b). The
    seat is stored on its own (floats with mlcodec, a quantised seat with zstd), never predicted, so references never
    chain. Every other occurrence is predicted from its seat: a float by rounding, a quantised tensor by its codes and
    its law against llama.cpp's own search on the seat's values. Byte-identical tensors are linked.
    One seat per TENSOR, not one reference FILE per repo: a repo with a vision projector, a second model (a voice
    tokenizer) or no float file at all still gets a reference for every model in it (run 3, 2026-12-01: ccore 94.1 %,
    HauhauCS 95.3 %, gemma-4-E2B 59.1 %, OmniVoice 50.4 %, Sharp-Spark 81.9 % under one reference file).
    format2: False (default) writes only the frozen format 1 (container version 7), which later versions keep reading; True may
    write version 8 (not frozen) where a column order, an outside header or a K-type read through fp16 makes it smaller
    imatrix: the importance-matrix file the quants were made with (llama.cpp's legacy format; many repositories ship
    it as imatrix.dat). It is kept inside the container. With it the law of a Q4_K / Q5_K / Q6_K tensor is predicted by
    the search ggml runs WHEN it has a matrix, which is another search than the plain one; measured on real files the
    law is then 95-99.7 % exact  Each tensor's first chunk decides which of
    the two searches predicts it."""
    here = os.path.realpath(out_path)
    for p in list(paths) + list(external or ()) + ([imatrix] if imatrix else []):
        if os.path.realpath(p) == here: raise ValueError("the container would overwrite one of its own inputs: %s" % p)
    part = "%s.%d.part" % (out_path, os.getpid())                    # an existing container is replaced only by a finished one
    try:
        res = _pack(paths, part, threads, level, log, external, laws, imatrix, hints, format2)
        os.replace(part, out_path)
        return res
    except BaseException as e:                                       # no half-written container is left behind
        import traceback
        traceback.clear_frames(e.__traceback__)                      # the failed frames hold the open maps and files
        import gc; gc.collect()
        try: os.remove(part)
        except OSError: pass
        raise


def _pack(paths, out_path, threads, level, log, external, laws, imatrix=None, hints=False, format2=False):
    import mmap
    import mlcodec
    from . import _ggufq as GQ
    if laws not in ("predict", "fast"): raise ValueError("laws must be 'predict' or 'fast'")
    # hints=True: for the IQ2 / IQ3 types re-quantised exactly, the scale candidate that won each sub-block is stored
    # (3-11 % of such a tensor), so the rebuild evaluates one candidate instead of all: 4-8x faster there. Off by default.
    # laws="predict" (default) re-runs llama.cpp's own search on the reference and keeps the difference;
    # laws="fast": the law of a K-type block (its scales and mins) is predicted from the STARTING point of the quantiser's
    # scale search (one pass a sub-block; `gq_lawcheap2` / `law_cheap_sm`) instead of by re-running the search (about
    # forty passes). The rebuild then never runs the search, which is nearly all of its time for K-types (measured on
    # real files: 11-21 MB/s with the search, 207 MB/s for a file whose law happened to be stored; see
    #). Price, measured on real tensors
    # : the law costs 3.47-3.54 / 1.87-1.91 / 2.63-2.75 % of a
    # Q4_K / Q5_K / Q6_K file instead of 2.89-3.10 / 1.70-1.78 / 2.17-2.43 % (stored as it is 7.22-7.33 / 5.89-5.99 /
    # 6.94-7.04 %); within 0.6 point of the full search; laws that cost nothing to predict (Q8_0, Q4_0, ...) are the
    # same either way. Container version 7 (`lawp` 2). unpack() needs no flag:
    # each segment says how its law was coded (lawp: 0 stored, 1 full search, 2 starting point).
    zs = _zstd(); threads = threads or os.cpu_count()
    paths = list(dict.fromkeys(paths)); external = [e for e in dict.fromkeys(external) if e not in paths]
    names = [os.path.basename(p) for p in paths + external]
    if len(set(names)) != len(names): raise ValueError("two files share the name %s" % next(x for x in names if names.count(x) > 1))
    tls = {}; sizes = {}
    for p in paths + external:
        tls[p] = _tensors(p); sizes[p] = os.path.getsize(p)
        if tls[p] is None: log("  %s: rejected by the strict GGUF parser, stored whole" % os.path.basename(p))
    seat = {}                                                        # (name, n) -> (path, tensor)
    for p in paths:
        for t in tls[p] or []:
            k = (t[0], t[2]); c = seat.get(k)
            if c is None or _seat_key(GQ, t) > _seat_key(GQ, c[1]): seat[k] = (p, t)
    held = {p: 0 for p in paths}
    for p, t in seat.values(): held[p] += t[4]
    order = sorted(paths, key=lambda p: -held[p])                    # the file holding most seats first (header dict)
    xseat = {}                                                       # (name, n) -> (external path, tensor): its finest external occurrence
    for p in external:
        if _is_st(p): continue                                       # paired by content below: its tensor names are not GGUF names
        for t in tls[p] or []:
            k = (t[0], t[2]); c = xseat.get(k)
            if c is None or _seat_key(GQ, t) > _seat_key(GQ, c[1]): xseat[k] = (p, t)
    fidx = {p: i for i, p in enumerate(order + external)}
    lay = {p: (_layout(tls[p], sizes[p]) if tls[p] is not None else [("gap", 0, sizes[p])]) for p in order + external}
    xsha = {}
    where = {}                                                       # (name, n) -> segment index of the seat
    for k, (p, t) in seat.items():
        where[k] = next(i for i, s in enumerate(lay[p]) if s[0] == "t" and s[1][3] == t[3])
    fhs = {p: open(p, "rb") for p in order + external}
    mms = {p: (mmap.mmap(fhs[p].fileno(), 0, access=mmap.ACCESS_READ) if sizes[p] else b"") for p in order + external}
    stx = [p for p in external if _is_st(p) and tls[p]]
    if stx:                                                          # upstream weights: pair each model tensor with one of theirs
        bycount = {}; npair = 0
        for p in stx:
            for t in tls[p]: bycount.setdefault(t[2], []).append((mms[p], p, t))
        for k, (sp, st0) in seat.items():
            if k in xseat or k[1] not in bycount: continue
            got = _pair(GQ, mms[sp], st0, bycount[k[1]], threads)
            if not format2 and got is not None and len(got[1]) > 9 and got[1][9] is not None: got = None      # a column order needs format 2
            if got is not None: xseat[k] = got; npair += 1
        log("  upstream weights: %d of %d tensors paired with a tensor of %s" % (npair, len(seat), ", ".join(os.path.basename(p) for p in stx)))
    xwhere = {k: next(i for i, s in enumerate(lay[p]) if s[0] == "t" and s[1][3] == t[3]) for k, (p, t) in xseat.items()}
    zdict = _header_dict(zs, mms[order[0]], tls[order[0]] or [])
    zc_plain = zs.ZstdCompressor(level=9, threads=-1); zc_dict = zs.ZstdCompressor(level=19, dict_data=zdict)
    # The header of the first stored file is the dictionary for every other file's header, but is itself stored on its
    # own, and is the remainder of a packed repo: 18-32 % of the container (measured 2026-12-17 on bartowski
    # Qwen2.5-1.5B and Llama-3.2-1B). Tokenizer tables are byte-identical across uploaders and across the sizes of one
    # family, so an outside file's header codes it to almost nothing. One outside header per container, chosen by what
    # it saves here; the segment is marked "d": 2 and the container is version 8.
    zc_xdict = None; xdict_fi = None; xdict_name = None
    if format2 and tls[order[0]] and any(not _is_st(p) and tls[p] for p in external):
        h0 = bytes(mms[order[0]][:min(t[3] for t in tls[order[0]])])
        if h0:
            base = best = len(zc_plain.compress(h0))
            for p in external:
                if _is_st(p) or not tls[p]: continue
                zx = zs.ZstdCompressor(level=19, dict_data=_header_dict(zs, mms[p], tls[p]))
                nb_ = len(zx.compress(h0))
                if nb_ < best: best = nb_; zc_xdict = zx; xdict_fi = fidx[p]; xdict_name = os.path.basename(p)
            if zc_xdict is not None:
                log("  header of %s: %.3f MB on its own -> %.3f MB against the header of %s"
                    % (os.path.basename(order[0]), base / 1e6, best / 1e6, xdict_name))
    seen = {}; pmblob = {}; fmt2 = [False]
    man = {"version": 6 if external else 5, "files": []}
    stats = []
    with open(out_path, "wb") as f:
        f.write(MAGIC); o = _Out(f); o.pos = len(MAGIC)
        imx = {}; build = {}                                         # build: file -> the fused products its quantiser's build is likeliest to have
        if imatrix:                                                  # kept whole in the container: 1 MB against gigabytes
            from . import imatrix as _imx
            with open(imatrix, "rb") as fi_: ib = fi_.read()
            imx = _imx.parse(ib)
            if imx is None: raise ValueError("%s is not an importance-matrix file (llama.cpp's GGUF or legacy format)" % imatrix)
            if laws == "predict":
                sb_ = _imx.smoothed(ib); vote, mn_ = _build_vote(GQ, lay, seat, xseat, mms, [imx] + ([_imx.parse(sb_)] if sb_ is not None else []), threads); rd = 0
                if sb_ is not None and vote:                         # which of the two readings were the quants made with?
                    mp_, ms_ = (sum(int(v[r].min()) for v in vote.values()) for r in (0, 1))
                    if ms_ < mp_:
                        rd = 1; ib = sb_; imx = _imx.parse(sb_)
                        log("  importance matrix read as (sum + 1) / (count + 1): %d of %d sampled blocks missed, %d with sum / count" % (ms_, mn_, mp_))
                build.update({p: GQ.CBX_TRY[int(v[rd].argmin())] for p, v in vote.items()})
            man["imatrix"] = {"name": os.path.basename(imatrix), "size": len(ib), "sha256": hashlib.sha256(ib).hexdigest(), "b": o.put(zc_plain.compress(ib))}
            log("  importance matrix %s: %d tensors, kept in the container (%.2f MB)" % (os.path.basename(imatrix), len(imx), o.blobs[man["imatrix"]["b"]][1] / 1e6))
        elif laws == "predict":
            build.update({p: GQ.CBX_TRY[int(v[0].argmin())] for p, v in _build_vote(GQ, lay, seat, xseat, mms, [None], threads)[0].items()})
        for fi, p in enumerate(order):
            t0 = time.time(); mm = mms[p]; size = sizes[p]; f16_ = laws == "predict" and tls[p] is not None and _via_f16(GQ, lay[p], mm, seat, xseat, mms, imx, build.get(p), threads)
            segs = []; cost = {}; linked = [0]
            def add(key, k):
                cost[key] = cost.get(key, 0) + o.blobs[k][1]
            for item in lay[p]:
                if item[0] == "gap":
                    a, b = item[1], item[2]; small = b - a <= 1 << 26            # a dictionary is for headers: a whole
                    dic = 2 if (fi == 0 and zc_xdict is not None and small) else (1 if (fi > 0 and small) else 0)
                    zc = zc_xdict if dic == 2 else (zc_dict if dic else zc_plain)  # rejected file goes through the threaded coder
                    k = o.put(zc.compress(bytes(mm[a:b]))); segs.append({"k": "z", "len": b - a, "b": k, "d": dic, "g": 1}); add("other", k)
                    continue
                t = item[1]; name, ty, n, off, nb, ne0 = t
                h = _sha(mm, off, nb)
                sp, st_ = seat[(name, n)]
                is_seat = sp == p and st_[3] == off                      # a seat is always stored, never a link to a local file
                xs = xseat.get((name, n))
                if xs is not None and xs[1][1] == ty and xs[1][4] == nb:  # the same type and size outside: perhaps the same bytes
                    xk = (xs[0], xs[1][3])
                    if xk not in xsha: xsha[xk] = _sha(mms[xs[0]], xs[1][3], nb)
                    if xsha[xk] == h:
                        segs.append({"k": "link", "len": nb, "f": fidx[xs[0]], "s": xwhere[(name, n)]}); linked[0] += nb; continue
                if h in seen and not is_seat:
                    segs.append({"k": "link", "len": nb, "f": seen[h][0], "s": seen[h][1]}); linked[0] += nb; continue
                seen.setdefault(h, (fi, len(segs)))

                def predicted(rp, rtens, rref, tag):
                    """this tensor against the reference tensor rtens of file rp; True when a segment was written"""
                    rt = rtens[1]; rmm = mms[rp]
                    if len(rtens) > 6 and rtens[6] is not None:      # its rows in another order: the order is stored once
                        pk = (rp, rtens[3])
                        if pk not in pmblob: pmblob[pk] = o.put(zc_plain.compress(rtens[6].astype("<u4").tobytes()))
                        rref = dict(rref, pm=pmblob[pk], pc=int(rtens[5]))
                    if len(rtens) > 9 and rtens[9] is not None:      # its columns in another order (format 2, container version 8)
                        rref = dict(rref, pq=o.put(zc_plain.compress(rtens[9].astype("<u4").tobytes())), pqc=int(rtens[5])); fmt2[0] = True
                    if len(rtens) > 7 and rtens[7] is not None:      # one factor a column on the reference (scales moved)
                        rref = dict(rref, cs=o.put(zc_plain.compress(rtens[7].astype("<f4").tobytes())), cc=int(rtens[5]))
                        if len(rtens) > 8 and rtens[8] is not None: rref = dict(rref, rsc=o.put(zc_plain.compress(rtens[8].astype("<f4").tobytes())))
                    usable = rt in FLOAT or GQ.supported(rt)
                    if usable and ty in FLOAT:
                        isz = 4 if ty == "F32" else 2; ut = np.uint32 if ty == "F32" else np.uint16
                        xb = io.BytesIO(); zero = 0; step = 1 << 24
                        for w0 in range(0, n, step):
                            w1 = min(n, w0 + step)
                            act = np.frombuffer(mm, ut, w1 - w0, off + isz * w0)
                            x = act ^ float_bits(_ref_values(rmm, rtens, w0, w1), ty)
                            zero += int((x == 0).sum()); xb.write(x.tobytes())
                        xz = zc_plain.compress(xb.getvalue()); xb = None
                        if zero < 0.5 * n:
                            mz = mlcodec.compress(_float_arr(mlcodec, mm, ty, off, nb), threads=threads, level=level)
                            if len(mz) < len(xz):
                                k = o.put(mz); segs.append({"k": "mlc", "len": nb, "b": k, "dt": DT[ty], "n": nb // isz}); add(("seat " if is_seat else "float ") + ty, k); return True
                        k = o.put(xz); segs.append(dict({"k": "fx", "len": nb, "b": k, "ty": ty, "name": name}, **rref)); add("float %s vs %s" % (ty, tag), k)
                        return True
                    if usable and ((ty in BLOCK and GQ.supported(ty)) or (ty in INTERLEAVED and ne0 % 32 == 0 and (n // ne0) % INTERLEAVED[ty][1] == 0)):
                        seg, parts = _code_quant(GQ, zc_plain, o, mm, t, rmm, rtens, threads, laws == "predict", imx.get(t[0]), hints, build.get(p), format2, f16_)
                        if seg is not None:
                            if seg.get("h16") and not seg.get("cx"): fmt2[0] = True
                            segs.append(dict(seg, **rref))
                            for key, v in parts.items():
                                if key.startswith("_"): cost.setdefault(key, np.zeros(3, np.int64)); cost[key] += v
                                else: cost[key] = cost.get(key, 0) + v
                            return True
                    return False

                if is_seat:
                    if xs is not None and predicted(xs[0], xs[1], {"rf": fidx[xs[0]], "rs": xwhere[(name, n)], "rt": xs[1][1]}, "outside"): continue
                    if ty in FLOAT:
                        k = o.put(mlcodec.compress(_float_arr(mlcodec, mm, ty, off, nb), threads=threads, level=level))
                        segs.append({"k": "mlc", "len": nb, "b": k, "dt": DT[ty], "n": nb // (4 if ty == "F32" else 2)}); add("seat " + ty, k)
                    else:
                        k = o.put(zc_plain.compress(bytes(mm[off:off + nb]))); segs.append({"k": "z", "len": nb, "b": k}); add("seat " + ty, k)
                    continue
                if xs is not None and xs[1][1] == st_[1] and xs[1][4] == st_[4]:   # is the local seat itself a link to the outside tensor?
                    xk = (xs[0], xs[1][3]); sk = (sp, st_[3])                      # then it is written last (links are), so refer to the outside one
                    if xk not in xsha: xsha[xk] = _sha(mms[xs[0]], xs[1][3], xs[1][4])
                    if sk not in xsha: xsha[sk] = _sha(mms[sp], st_[3], st_[4])
                    if xsha[xk] == xsha[sk]:
                        if predicted(xs[0], xs[1], {"rf": fidx[xs[0]], "rs": xwhere[(name, n)], "rt": xs[1][1]}, "outside"): continue
                        k = o.put(zc_plain.compress(bytes(mm[off:off + nb]))); segs.append({"k": "z", "len": nb, "b": k}); add("plain " + ty, k); continue
                if xs is not None and ty in BLOCK and GQ.supported(ty) and all(r[1] in FLOAT or GQ.supported(r[1]) for r in (xs[1], st_)):
                    bsz, wpb = BLOCK[ty][0], BLOCK[ty][1]; nblk = nb // bsz    # which reference is closer? measured on a sample from the middle
                    m = min(nblk, max(64, (1 << 18) // wpb)); i0 = (nblk - m) // 2
                    smp = np.frombuffer(mm, np.uint8, m * bsz, off + i0 * bsz).reshape(-1, bsz)
                    hx = _hits(GQ, ty, smp, _ref_values(mms[xs[0]], xs[1], i0 * wpb, (i0 + m) * wpb).reshape(-1, wpb), threads)[0]
                    hs = _hits(GQ, ty, smp, _ref_values(mms[sp], st_, i0 * wpb, (i0 + m) * wpb).reshape(-1, wpb), threads)[0]; smp = None
                    if hx > hs and predicted(xs[0], xs[1], {"rf": fidx[xs[0]], "rs": xwhere[(name, n)], "rt": xs[1][1]}, "outside"): continue
                if xs is not None and ty in INTERLEAVED and ne0 % 32 == 0 and (n // ne0) % INTERLEAVED[ty][1] == 0 and all(r[1] in FLOAT or GQ.supported(r[1]) for r in (xs[1], st_)):
                    bty_, smps = _ilv_sample(mm, t); m32 = smps[0].shape[0] * 32   # a repacked tensor: the same question on its first rows, put back in order
                    rx = _ref_values(mms[xs[0]], xs[1], 0, m32).reshape(-1, 32); rs_ = _ref_values(mms[sp], st_, 0, m32).reshape(-1, 32)
                    hx = max(_hits(GQ, bty_, a_, rx, threads)[0] for a_ in smps); hs = max(_hits(GQ, bty_, a_, rs_, threads)[0] for a_ in smps); smps = rx = rs_ = None
                    if hx > hs and predicted(xs[0], xs[1], {"rf": fidx[xs[0]], "rs": xwhere[(name, n)], "rt": xs[1][1]}, "outside"): continue
                if predicted(sp, st_, {"rf": fidx[sp], "rs": where[(name, n)], "rt": st_[1]}, "seat"): continue
                if ty in TERN and st_[1] in TERN and st_[2] == n and n % 128 == 0:     # the same ternary code in another packing
                    src = bytes(mms[sp][st_[3]:st_[3] + st_[4]]); c_, d_ = _tern_decode(st_[1], src)
                    x = np.frombuffer(mm, np.uint8, nb, off) ^ np.frombuffer(_tern_encode(ty, c_, d_), np.uint8); xz = zc_plain.compress(x.tobytes())
                    if len(xz) < 0.5 * nb:
                        k = o.put(xz); segs.append({"k": "tc", "len": nb, "b": k, "ty": ty, "rf": fidx[sp], "rs": where[(name, n)], "rt": st_[1]}); add("ternary repacked " + ty, k); continue
                k = o.put(zc_plain.compress(bytes(mm[off:off + nb]))); segs.append({"k": "z", "len": nb, "b": k}); add("plain " + ty, k)
            sha = _sha(mm, 0, size)
            act = x = None
            man["files"].append({"name": os.path.basename(p), "size": size, "sha256": sha, "segs": segs})
            hist = cost.pop("_hist", None); lhist = cost.pop("_lhist", None); stored = sum(v for v in cost.values())
            st = {"file": os.path.basename(p), "size": size, "stored": stored, "pct": 100.0 * stored / max(size, 1), "linked_pct": 100.0 * linked[0] / max(size, 1),
                  "sec": time.time() - t0, "parts": {k: 100.0 * v / max(size, 1) for k, v in sorted(cost.items())}}
            if hist is not None and hist[2]:
                st["residual_zero"] = hist[0] / hist[2]; st["residual_within1"] = (hist[0] + hist[1]) / hist[2]
            if lhist is not None and lhist[2]:
                st["law_zero"] = lhist[0] / lhist[2]; st["law_within1"] = lhist[1] / lhist[2]
            stats.append(st); log(_fmt(st))
        for p in external:                                           # named, not stored
            man["files"].append({"name": os.path.basename(p), "size": sizes[p], "sha256": _sha(mms[p], 0, sizes[p]), "ext": 1,
                                 "segs": [{"k": "ext", "len": s[1][4]} if s[0] == "t" else {"k": "ext", "len": s[2] - s[1], "g": 1} for s in lay[p]]})
        if xdict_fi is not None: man["xdict"] = xdict_fi             # the external file whose header codes the first file's header
        man["version"] = 8 if (fmt2[0] or xdict_fi is not None) else 7   # 7: the file table is checksummed (and may hold the newer segment codings); 8: format 2 (column orders, outside header)
        man["blobs"] = o.blobs
        mj = json.dumps(man).encode()
        f.write(mj); f.write(hashlib.blake2b(mj, digest_size=8).digest()); f.write(struct.pack("<Q", len(mj))); f.write(MAGIC2)
    for p in order + external:
        if hasattr(mms[p], "close"): mms[p].close()
        fhs[p].close()
    return {"files": stats, "total_in": sum(s["size"] for s in stats), "total_out": os.path.getsize(out_path)}


def rank_external(path, candidates, threads=None, tensors=8):
    """Which of the candidate files (of other repositories) is the nearest relative of the quantised file `path`?
    For the `tensors` largest quantised tensors of `path`: the middle 2^18 weights, the share of codes each candidate predicts exactly.
    -> [(share, candidate)], best first. A tensor a candidate lacks counts as nothing predicted. Reads a few MB of each file.
    The model card's base_model is not a reliable guide (measured: a fine-tune of the QAT checkpoint names the plain base)."""
    import mmap
    from . import _ggufq as GQ
    tl = _tensors(path)
    if tl is None: raise ValueError("%s: not a GGUF file the strict parser accepts" % os.path.basename(path))
    big = sorted((t for t in tl if t[1] in BLOCK and GQ.supported(t[1])), key=lambda t: -t[4])[:tensors]
    out = []
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for c in candidates:
                ctl = _tensors(c)
                if ctl is None or _is_st(c): raise ValueError("%s: a candidate has to be a GGUF file (a .safetensors file names its tensors differently)" % os.path.basename(c))
                by = {(t[0], t[2]): t for t in ctl or [] if t[1] in FLOAT or GQ.supported(t[1])}
                hit = tot = 0
                with open(c, "rb") as cf:
                    cm = mmap.mmap(cf.fileno(), 0, access=mmap.ACCESS_READ)
                    try:
                        for t in big:
                            name, ty, n, off, nb = t[:5]; bsz, wpb, nc = GQ.info(ty); nblk = nb // bsz
                            m = min(nblk, max(64, (1 << 18) // wpb)); i0 = (nblk - m) // 2; tot += m * (nc - CBOOK.get(ty, 0))
                            r = by.get((name, n))
                            if r is None: continue
                            smp = np.frombuffer(mm, np.uint8, m * bsz, off + i0 * bsz).reshape(-1, bsz)
                            hit += _hits(GQ, ty, smp, _ref_values(cm, r, i0 * wpb, (i0 + m) * wpb).reshape(-1, wpb), threads)[0]; smp = None
                    finally: cm.close()
                out.append((hit / max(tot, 1), c))
        finally: mm.close()
    return sorted(out, key=lambda x: -x[0])


def _res_pack(zc_plain, a, threads, both=False):
    """a residual stream (uint8 or uint16, mostly zero) -> (bytes, 1) through the integer coder: fractional bits a
    symbol and contexts, where zstd's byte coder cannot go under its match / Huffman floor. (bytes, 0) = zstd.
    both=True, and always for a short stream: code it both ways and keep the smaller. Measured need: the law
    residuals are several unlike components one after another, which the integer coder's tables (one set per 2^18
    values) mix - there zstd was up to 6x smaller on small tensors; code residuals are one homogeneous stream."""
    from mlcodec import ints
    if not (a.size and ints.available()):
        return zc_plain.compress(a.tobytes()), 0
    b = ints.encode(a, stride=0, threads=threads, copy=False)
    if both or a.size < 1 << 20:
        z = zc_plain.compress(a.tobytes())
        if len(z) < len(b): return z, 0
    return b, 1


def _res_unpack(zd, b, coded, dtype, n, threads):
    if coded:
        from mlcodec import ints
        return ints.decode(b, dtype, (n,), threads=threads)
    a = np.frombuffer(zd.decompress(b, max_output_size=n * np.dtype(dtype).itemsize), dtype)
    if a.size != n: raise ValueError("container: a residual stream has the wrong length")
    return a


IMXLAW = ("Q4_K", "Q5_K", "Q6_K", "Q3_K", "Q2_K", "IQ4_NL", "IQ4_XS")                                    # types whose importance-matrix search is built (gq_lawpred_w)


def _qw_tile(qwv, ne0, w0, w1):
    """the importance of weights w0..w1 of a tensor whose rows have ne0 columns: the matrix row, tiled"""
    off = w0 % ne0; n = w1 - w0                                       # copies of the row, not a gather: same values,
    return np.tile(qwv[:ne0], -(-(off + n) // ne0))[off:off + n]      # several times faster (it was 22-38 % of an IQ restore)


def _w32_sig(GQ, rmm, rinfo, ne0, i0, i1, fz):
    """sigma2 of the row each of the 32-weight blocks i0..i1 lies in (ggml's matrix search of Q4_0 / Q5_0 / Q4_1 / Q5_1)"""
    r0 = (i0 * 32) // ne0; r1 = -(-(i1 * 32) // ne0)
    rs = GQ.rowsig(_ref_values(rmm, rinfo, r0 * ne0, r1 * ne0).reshape(-1, ne0), fz)
    return rs[(np.arange(i0, i1, dtype=np.int64) * 32) // ne0 - r0]


def _build_vote(GQ, lay, seat, xseat, mms, readings, threads, tensors=12, blocks=2048):
    """a file's tensors were all quantised by one build with one matrix, so they vote together: on a sample, how many blocks
    ggml's quantiser misses for each file, reading of the matrix and build (GQ.CBX_TRY). A single tensor often cannot tell
    two builds apart (they differ in 1 block of 200-1000), a file can. The sample is the tensors with the smallest matrix
    values: the two readings differ by about 1 / count, which shows only there. readings: [{name: values}], or [None] for
    quants made without a matrix. -> ({file: misses[reading][build]}, blocks)"""
    out = {}; tot = 0
    for p, items in lay.items():
        cand = []
        for it in items:
            if it[0] == "gap": continue
            t = it[1]; name, ty, n, off, nb, ne0 = t[:6]; k = (name, n)
            if ne0 <= 0 or n % ne0 or (k not in xseat and k not in seat): continue
            if ty not in GQ.CBX and not GQ.nlaw(ty): continue
            if readings[0] is None: ok = ty in GQ.CBX_STATIC or ty in GQ.FZ_PLAIN; key = 0.0
            else:
                q = readings[0].get(name); ok = q is not None and q.size == ne0 and (ty in GQ.CBX or ty in IMXLAW); key = float(np.median(q)) if ok else 0.0
            sp, st_ = xseat[k] if k in xseat else seat[k]
            if ok and st_[1] in FLOAT: cand.append((key, len(cand), t, sp, st_))
        if not cand: continue
        cand.sort(key=lambda c: c[:2]); miss = np.zeros((len(readings), len(GQ.CBX_TRY)), np.int64)
        for _, _i, t, sp, st_ in cand[:tensors]:
            name, ty, n, off, nb, ne0 = t[:6]; bs, wpb = GQ.info(ty)[:2]; nblk = n // wpb; m = min(nblk, blocks); i0 = (nblk - m) // 2
            blk = np.frombuffer(mms[p], np.uint8, m * bs, off + i0 * bs).reshape(m, bs); ref = _ref_values(mms[sp], st_, i0 * wpb, (i0 + m) * wpb).reshape(-1, wpb); tot += m
            for r, imx in enumerate(readings):
                qw = _qw_tile(imx[name], ne0, i0 * wpb, (i0 + m) * wpb).reshape(-1, wpb) if imx is not None else None
                def missed(x, fz, gz):
                    try:
                        if ty in GQ.CBX: bad = (GQ.requant(ty, x, qw, threads, fz, gz) != blk).any(axis=1)
                        elif qw is not None: bad = (GQ.lawpred_w(ty, x, qw, threads, fz)[0] != GQ.lawget(ty, blk)).any(axis=1)
                        else: bad = (GQ.lawpred_fz(ty, x, threads, fz=fz)[0] != GQ.lawget(ty, blk)).any(axis=1)
                        return int(bad.sum())
                    except ValueError: return m
                got = [missed(ref, *b) for b in GQ.CBX_TRY]
                if min(got):                        # the quantiser may have read an F16 file of the model (_h16)
                    rh = _h16(ref); got = [min(g, missed(rh, *b)) for g, b in zip(got, GQ.CBX_TRY)]
                miss[r] += got
        out[p] = miss
    return out, tot


def _via_f16(GQ, items, mm, seat, xseat, mms, imx, build, threads, tensors=16, blocks=1024):
    """was the whole file quantised from an F16 file of the model? Only blocks holding a weight that F16 rounds can tell, so those
    are the sample, wherever in the tensor they are. -> True when that reading misses fewer of them"""
    raw = via = 0; seen = 0; fz, gz = build or GQ.CBX_TRY[0]
    for it in items:
        if it[0] == "gap" or seen >= tensors: continue
        t = it[1]; name, ty, n, off, nb, ne0 = t[:6]; k = (name, n)
        if ty not in BLOCK or not GQ.supported(ty) or ty in GQ.W32 and ty != "Q8_0" or (k not in xseat and k not in seat) or ne0 <= 0 or n > 1 << 27 or (ty not in GQ.CBX and not GQ.nlaw(ty)): continue
        sp, st_ = xseat[k] if k in xseat else seat[k]; q = (imx or {}).get(name); q = q if q is not None and q.size == ne0 else None
        if st_[1] not in ("F32", "BF16") or (ty in GQ.CBX and q is None and ty not in GQ.CBX_STATIC): continue
        bs, wpb = GQ.info(ty)[:2]; nblk = n // wpb; got = []; have = 0; step = 1 << 14
        for i0 in np.random.default_rng(0).permutation(range(0, nblk, step))[:24]:
            i1 = min(nblk, i0 + step); ref = _ref_values(mms[sp], st_, i0 * wpb, i1 * wpb).reshape(-1, wpb); rh = _h16(ref)
            b = np.flatnonzero((rh.view(np.uint32) != ref.view(np.uint32)).any(1))
            if b.size: got.append((b + i0, ref[b], rh[b])); have += b.size
            if have >= blocks: break
        if not got: continue
        idx, ref, rh = (np.concatenate(v)[:blocks] for v in zip(*got)); blk = np.frombuffer(mm, np.uint8, nb, off).reshape(-1, bs)[idx]; seen += 1
        qw = q[(idx[:, None] * wpb + np.arange(wpb)) % ne0] if q is not None else None
        def missed(x):
            try:
                if ty in GQ.CBX: return int((GQ.requant(ty, x, qw, threads, fz, gz) != blk).any(1).sum())
                law = GQ.lawpred_w(ty, x, qw, threads, fz)[0] if qw is not None and ty in IMXLAW else GQ.lawpred_fz(ty, x, threads, fz=fz)[0] if fz and ty in GQ.FZ_PLAIN else GQ.lawpred(ty, x, threads)
                bad = (law != GQ.lawget(ty, blk)).any(1)              # and the codes: a coarse fp16 scale (Q8_0) often hides the difference
                return min(int((bad | (GQ.encode(ty, blk, x, threads, cq=c)[0].reshape(len(blk), -1) != 0).any(1)).sum()) for c in (0,) + (tuple(GQ.CQ_TRY) if ty in GQ.CQ_TYPES else ()))
            except ValueError: return 0
        a, b = missed(ref), missed(rh)
        if min(a, b) < len(idx) // 2: raw += a; via += b
    return via < raw


def _better_reading(rmm, rinfo, blocks_of, nblk, wpb, missed, bad, h16):
    """a tensor was coded with one reading of its float source (h16: through fp16) and blocks came out wrong, maybe far behind the first
    chunk, where the reading was chosen. bad: (their indices). If the other reading repairs one of them, all blocks fp16 rounds decide.
    missed(values, indices, stored blocks) -> how many come out wrong. -> the reading to use"""
    def rows(idx): return np.concatenate([_ref_values(rmm, rinfo, int(a) * wpb, (int(a) + 1) * wpb) for a in idx]).reshape(-1, wpb)
    bad = bad[:4096]; r = rows(bad); h = _h16(r); c = (r.view(np.uint32) != h.view(np.uint32)).any(1)
    if not c.any(): return h16
    bad = bad[c]; b = np.stack([blocks_of(int(i), int(i) + 1)[0] for i in bad])
    if missed((r if h16 else h)[c], bad, b) == len(bad): return h16
    wrong = [0, 0]
    for i0 in range(0, nblk, CHUNK):
        i1 = min(nblk, i0 + CHUNK); r = _ref_values(rmm, rinfo, i0 * wpb, i1 * wpb).reshape(-1, wpb); h = _h16(r)
        idx = np.flatnonzero((r.view(np.uint32) != h.view(np.uint32)).any(1))
        if idx.size:
            b = blocks_of(i0, i1)[idx]; wrong[0] += missed(r[idx], idx + i0, b); wrong[1] += missed(h[idx], idx + i0, b)
    return h16 if wrong[h16] <= wrong[1 - h16] else 1 - h16


def _code_quant(GQ, zc_plain, o, mm, t, rmm, rinfo, threads, search=True, qwv=None, hints=False, build=None, via16=False, f16=False, force16=None):
    """one quantised tensor against its seat: codes as residuals, the law against llama.cpp's own search.
    -> (segment without the seat pointer, cost parts) or (None, None) when plain zstd is smaller"""
    name, ty, n, off, nb, ne0 = t
    if ty in CBOOK:
        if search and ty in GQ.CBX:                                # ggml's own quantiser, run again: nearly nothing is left to store
            seg, parts = _code_cbx(GQ, zc_plain, o, mm, t, rmm, rinfo, threads, qwv, hints, build, f16)
            if seg is not None: return seg, parts
        return _code_cbook(GQ, zc_plain, o, mm, t, rmm, rinfo, threads)
    ilv = None; src = None; bty = ty; parts = {}
    if ty in INTERLEAVED:
        bty, nr, bsi = INTERLEAVED[ty]; rawt = np.frombuffer(mm, np.uint8, nb, off)
        best = None
        for xr in (0x88, 0):                                         # which XOR the repacker applied
            sb = deinterleave(rawt[:min(nb, 18 * nr * (ne0 // 32) * 64)], ne0, nr, bsi, xr)
            rv = _ref_values(rmm, rinfo, 0, sb.shape[0] * 32).reshape(-1, 32)
            hit = GQ.encode(bty, sb, rv, threads)[1]
            if best is None or hit > best[0]: best = (hit, xr)
        ilv = [nr, bsi, best[1]]; src = deinterleave(rawt, ne0, nr, bsi, best[1])
    if search and ilv is None and ty in GQ.CBX:                    # IQ4_NL / IQ4_XS: ggml's quantiser run again gives the whole block
        xseg, xparts = _code_cbx(GQ, zc_plain, o, mm, t, rmm, rinfo, threads, qwv, build=build, f16=f16)
        if xseg is not None: return xseg, xparts
    bs, wpb, laws, cs, _ = BLOCK[bty]; nblk = nb // bs
    law = io.BytesIO(); rparts = []; hist = np.zeros(3, np.int64); wide = False
    nl = GQ.nlaw(bty); nh = GQ.nhead(bty); lparts = []; lhist = np.zeros(3, np.int64); lmax = 0
    cheap = not search and nh < nl                                 # a law that needs the scale search: predicted from its starting point
    w32 = qwv is not None and bty in GQ.W32 and ne0 > 0 and ne0 % 32 == 0 and qwv.size == ne0 and n % ne0 == 0   # 32-weight types: the matrix search gives the codes too
    wcand = qwv is not None and qwv.size == ne0 and ne0 > 0 and ((ilv is None and bty in IMXLAW) or w32); usew = False; wfz = 0; lkind = "p"; cq = 0; cw = 0; h16 = 0
    for i0 in range(0, nblk, CHUNK):
        i1 = min(nblk, i0 + CHUNK)
        blk = src[i0:i1] if src is not None else np.frombuffer(mm, np.uint8, (i1 - i0) * bs, off + i0 * bs).reshape(-1, bs)
        ref = _ref_values(rmm, rinfo, i0 * wpb, i1 * wpb).reshape(-1, wpb)
        if i0 == 0 and force16: h16 = 1
        if h16: ref = _h16(ref)
        for s in laws: law.write(np.ascontiguousarray(blk[:, s]).tobytes())
        sigs = {}
        def sig_of(fz):                                            # row sigma2 of this chunk's blocks, for one build mask
            if fz not in sigs: sigs[fz] = _w32_sig(GQ, rmm, rinfo, ne0, i0, i1, fz)
            return sigs[fz]
        if nl:
            act = GQ.lawget(bty, blk)
            def law_by(kind, fz):                                  # "p" the plain search, "f" the same with a build's fused products, "w" ggml's matrix search
                if kind == "w" and w32: return GQ.lawpred_w32(bty, ref, _qw_tile(qwv, ne0, i0 * wpb, i1 * wpb).reshape(-1, wpb), sig_of(fz), threads, fz)
                if kind == "w": return GQ.lawpred_w(bty, ref, _qw_tile(qwv, ne0, i0 * wpb, i1 * wpb).reshape(-1, wpb), threads, fz=fz)
                if kind == "f": return GQ.lawpred_fz(bty, ref, threads, fz=fz)
                return GQ.lawpred(bty, ref, threads, keep=True, cheap=cheap)
            if i0 == 0:                                            # which search made this tensor, compiled how? the first chunk decides
                fzs = sorted(GQ.FZ_TRY, key=lambda f: build is None or f != build[0])      # the file's likeliest build first: it wins a tie
                cands = [("p", 0)] + ([("f", fz) for fz in fzs if fz] if search and bty in GQ.FZ_PLAIN else []) + ([("w", fz) for fz in fzs] if wcand else [])
                hit = -1
                for kind, fz in cands:
                    p1, s1 = law_by(kind, fz); h1 = int((p1 == act).sum())
                    if h1 > hit: pr, sm, hit, lkind, wfz = p1, s1, h1, kind, fz
                if force16 is None and via16 and (f16 or hit < act.size) and rinfo[1] in ("F32", "BF16") and not w32:      # quantised from an F16 file of the model? (weights below 2^-14 lose bits there)
                    raw_ = ref; ref = _h16(raw_); h16 = 0
                    if not np.array_equal(ref.view(np.uint32), raw_.view(np.uint32)):
                        for kind, fz in cands:                       # law_by reads this ref
                            p1, s1 = law_by(kind, fz); h1 = int((p1 == act).sum())
                            if h1 > hit or (f16 and h1 == hit and not h16 and (kind, fz) == (lkind, wfz)): pr, sm, hit, lkind, wfz, h16 = p1, s1, h1, kind, fz, 1
                    elif f16: h16 = 1                               # nothing to round in this chunk: the file's answer stands for the later ones
                    if not h16: ref = raw_
                usew = lkind == "w"
            else: pr, sm = law_by(lkind, wfz)
            if force16 is None and via16 and not cheap and not w32 and ilv is None and rinfo[1] in ("F32", "BF16"):
                off_ = np.flatnonzero((pr != act).any(1))
                if off_.size:                                      # wrong blocks: is it the reading of the float file? (asked once a tensor)
                    def missed(x, idx, b):
                        qw = qwv[(idx[:, None] * wpb + np.arange(wpb)) % ne0] if lkind == "w" else None
                        p_ = GQ.lawpred_w(bty, x, qw, threads, fz=wfz)[0] if lkind == "w" else GQ.lawpred_fz(bty, x, threads, fz=wfz)[0] if lkind == "f" else GQ.lawpred(bty, x, threads)
                        return int((p_ != GQ.lawget(bty, np.ascontiguousarray(b))).any(1).sum())
                    force16 = _better_reading(rmm, rinfo, lambda a, b: np.frombuffer(mm, np.uint8, (b - a) * bs, off + a * bs).reshape(-1, bs), nblk, wpb, missed, off_ + i0, h16)
                    if force16 != h16: return _code_quant(GQ, zc_plain, o, mm, t, rmm, rinfo, threads, search, qwv, hints, build, via16, f16, force16)
            pr = _lawfull(GQ, bty, ref, pr, act[:, :nh], nh, nl, threads, sm)
            dl = ((act.astype(np.int32) - pr.astype(np.int32) + 32768) & 0xFFFF) - 32768    # modulo 2^16 (the reader adds modulo 2^16): one block whose d
            # has the other sign no longer pushes the difference past 16 bits and the whole tensor's law back to raw bytes
            # (measured on a static Q3_K file: law right for 96 % of blocks, yet stored raw at 6.2 % of the tensor)
            zl = ((dl << 1) ^ (dl >> 31)).astype(np.uint32)
            lmax = max(lmax, int(zl.max(initial=0)))
            lparts.append(zl.astype(np.uint16).T.copy())
            lhist += [int((dl == 0).sum()), int((np.abs(dl) <= 1).sum()), dl.size]
        # the codes, after the law: which arithmetic rounded them? the first chunk decides
        w32c = lambda: GQ.encode_w32(bty, blk, ref, _qw_tile(qwv, ne0, i0 * wpb, i1 * wpb).reshape(-1, wpb), sig_of(wfz), threads, wfz)
        if i0 == 0:
            r0, zb = GQ.encode(bty, blk, ref, threads)                 # with the stored fp16 scale,
            for c in (GQ.CQ_TRY if bty in GQ.CQ_TYPES else ()):        # with the quantiser's own unrounded one (and was x * id + c fused),
                r1, z1_ = GQ.encode(bty, blk, ref, threads, cq=c)
                if z1_ > zb: r0, zb, cq = r1, z1_, c
            if w32 and lkind == "w":                                   # or as the integers of ggml's matrix search
                r1, z1_ = w32c()
                if z1_ > zb: r0, zb, cq, cw = r1, z1_, 0, 1
        elif cw: r0 = w32c()[0]
        else: r0 = GQ.encode(bty, blk, ref, threads, cq=cq)[0]
        zz, z0, z1, zmax = GQ.zig(r0, threads); r0 = None             # fold and count in one pass in C
        wide |= zmax > 255; rparts.append(zz)
        hist += [z0, z1, zz.size]
    blk = src = rawt = None
    rz = np.concatenate(rparts) if rparts else np.zeros(0, np.uint16); rparts = None
    rz = rz.astype(np.uint8) if not wide else rz
    rzz, rc = _res_pack(zc_plain, rz, threads)
    lz = zc_plain.compress(law.getvalue())
    lawp = 0; lwide = False; lc = 0
    if nl and lmax < 65536:
        lr = np.concatenate(lparts, axis=1) if lparts else np.zeros((nl, 0), np.uint16)
        lwide = lmax > 255
        lrz, lcc = _res_pack(zc_plain, np.ascontiguousarray(lr if lwide else lr.astype(np.uint8)).reshape(-1), threads, both=True)
        if len(lrz) < len(lz): lz = lrz; lawp = {"w": 4, "f": 5}.get(lkind, 2 if cheap else 1); lc = lcc    # 4: ggml's matrix search with the container's matrix; 5: the plain search of a build with fused products
    if hist[0] < 0.5 * hist[2]:
        if len(zc_plain.compress(bytes(mm[off:off + nb]))) < len(lz) + len(rzz):
            return None, None
    kl = o.put(lz); kr = o.put(rzz)
    parts[("law vs seat " if lawp else "law ") + ty] = o.blobs[kl][1]
    parts["codes " + ty] = o.blobs[kr][1]
    parts["_hist"] = hist
    if nl and lawp: parts["_lhist"] = lhist
    seg = {"k": "q", "len": nb, "ty": bty, "name": name, "law": kl, "res": kr, "wide": wide, "ilv": ilv, "ne0": ne0, "lawp": lawp, "lwide": lwide}
    if lawp in (4, 5) and wfz: seg["fz"] = format(wfz, "x")            # the fused products of the quantiser's build (hex mask, src_c/ggufq.c)
    if h16: seg["h16"] = 1                                             # the reference is read through fp16 (format 2 for these types)
    if cq: seg["cq"] = format(cq, "x")                                 # the codes are predicted the quantiser's own way (src_c/ggufq.c predict_q)
    if cw: seg["cw"] = 1                                               # the codes are predicted as the integers of ggml's matrix search (W32 types)
    if rc: seg["rc"] = 1                                               # the code residuals are an integer-coder stream, not zstd
    if lc: seg["lc"] = 1                                               # the same for the law residuals
    return seg, parts


def _h16(v):
    """float32 values as a quantiser that read an F16 conversion of the model saw them (float32 -> fp16 -> float32)"""
    with np.errstate(over="ignore", invalid="ignore"): return v.astype(np.float16).astype(np.float32)


CBX_FIRST = 256                                                     # blocks of the first look
CBX_SAMPLE = 2048                                                   # blocks that decide which build re-quantises a tensor exactly
CBX_MIN = 0.9                                                       # share of them that must come back whole


def _code_cbx(GQ, zc_plain, o, mm, t, rmm, rinfo, threads, qwv, hints=False, build=None, f16=False, force16=None):
    """one tensor of a codebook type as "what ggml's quantiser gives for this float tensor (and importance matrix)"
    plus the blocks where that is not what the file holds (their index and stored XOR predicted bytes).
    -> (segment, cost parts), or (None, None) when the quantiser's output does not match (another float, another
    matrix, an unknown build): the caller then codes the tensor the older way."""
    name, ty, n, off, nb, ne0 = t
    bs, wpb = BLOCK[ty][0], BLOCK[ty][1]; nblk = nb // bs
    if nblk == 0: return None, None
    mat = qwv is not None and ne0 > 0 and qwv.size == ne0
    tries = sorted(GQ.CBX_TRY, key=lambda b: b != build)              # the file's likeliest build first: it wins a tie on the sample
    cands = ([(1, fz, gz) for fz, gz in tries] if mat else []) + ([(2, fz, gz) for fz, gz in tries] if ty in GQ.CBX_STATIC else [])
    if not cands: return None, None
    qw_of = lambda i0, i1: _qw_tile(qwv, ne0, i0 * wpb, i1 * wpb).reshape(-1, wpb)
    changed = lambda a, b: not np.array_equal(a.view(np.uint32), b.view(np.uint32))
    memo = {}                                                        # (search, build, float reading) -> its blocks from block 0 on, already re-quantised
    def lead(key, src, n1, qw):                                      # the first n1 blocks under key: only those not yet made are computed
        have = memo.get(key); k0 = 0 if have is None else min(len(have), n1)      # (a block depends on its own weights only: tests/test_ggufq_c.py)
        if k0 < n1:
            new = GQ.requant(ty, src[k0:n1], None if qw is None else qw[k0:n1], threads, key[1], key[2])
            have = new if k0 == 0 else np.concatenate([have[:k0], new]); memo[key] = have
        return have[:n1]
    def sample(ns, cs):                                              # blocks of the first ns that come back whole, for each (search, build, float reading) of cs
        blk = np.frombuffer(mm, np.uint8, ns * bs, off).reshape(-1, bs); ref = _ref_values(rmm, rinfo, 0, ns * wpb).reshape(-1, wpb); rh = _h16(ref); out = []
        for m, fz, gz, h in cs:
            if h and not changed(rh, ref): continue
            out.append((int((lead((m, fz, gz, h), rh if h else ref, ns, qw_of(0, ns) if m == 1 else None) == blk).all(1).sum()), m, fz, gz, h))
            if out[-1][0] == ns: break
        return out
    n0 = min(nblk, CBX_FIRST)                                        # a small sample first: a tensor made from another float is dropped at once
    got = [c for c in sample(n0, [c + (h,) for h in ((1, 0) if f16 else (0, 1)) for c in cands]) if c[0] >= CBX_MIN * n0]
    if not got: return None, None
    if nblk > n0:                                                    # which search, compiled how, reading which float file? the larger sample decides
        ns = min(nblk, CBX_SAMPLE); got = [c for c in sample(ns, [c[1:] for c in sorted(got, key=lambda c: -c[0])]) if c[0] >= CBX_MIN * ns]
        if not got: return None, None
    best = max(got, key=lambda c: (c[0], c[2:4] == build, c[4] == int(f16)))
    _, m, fz, gz, h16 = best; idx = []; xors = []
    if force16 is not None: h16 = force16
    hint = hints and ty in GQ.HINT; hs = []
    for i0 in range(0, nblk, CHUNK):
        i1 = min(nblk, i0 + CHUNK)
        blk = np.frombuffer(mm, np.uint8, (i1 - i0) * bs, off + i0 * bs).reshape(-1, bs)
        ref = _ref_values(rmm, rinfo, i0 * wpb, i1 * wpb).reshape(-1, wpb); qw = qw_of(i0, i1) if m == 1 else None
        if i0 == 0:                                                  # the F16 question once more on the whole first chunk (few weights differ, a sample can miss them)
            rh = _h16(ref); pr = lead((m, fz, gz, h16), rh if h16 else ref, i1, qw)      # the sampled blocks are not made again
            if force16 is not None: pass
            elif not (pr == blk).all() and changed(rh, ref):
                po = lead((m, fz, gz, 1 - h16), ref if h16 else rh, i1, qw)
                if int((po == blk).all(1).sum()) > int((pr == blk).all(1).sum()): pr = po; h16 = 1 - h16
            elif f16 and not h16:                                    # no block of this chunk tells: the file's answer stands, if it holds here
                po = lead((m, fz, gz, 1), rh, i1, qw)
                if (po == blk).all(1).sum() >= (pr == blk).all(1).sum(): pr = po; h16 = 1
            memo.clear()
        else: pr = None if hint else GQ.requant(ty, _h16(ref) if h16 else ref, qw, threads, fz, gz)
        if hint:                                                     # the winning candidates, and a hinted rebuild of this chunk that must give the same bytes
            src = _h16(ref) if h16 else ref; full, h = GQ.requant_h(ty, src, qw, threads, fz, gz)
            if pr is not None and not np.array_equal(full, pr): hint = False
            pr = full
            if hint and not np.array_equal(GQ.requant_h(ty, src, qw, threads, fz, gz, hint=h)[0], full): hint = False
            if hint: hs.append(h)
        bad = np.flatnonzero((pr != blk).any(1))
        if bad.size: idx.append((bad + i0).astype("<u4")); xors.append(blk[bad] ^ pr[bad])
    nbad = int(sum(a.size for a in idx))
    if nbad and force16 is None and rinfo[1] in ("F32", "BF16"):     # is it the reading of the float file?
        def missed(x, at, b): return int((GQ.requant(ty, x, qwv[(at[:, None] * wpb + np.arange(wpb)) % ne0] if m == 1 else None, threads, fz, gz) != b).any(1).sum())
        want = _better_reading(rmm, rinfo, lambda a, b: np.frombuffer(mm, np.uint8, (b - a) * bs, off + a * bs).reshape(-1, bs), nblk, wpb, missed, np.concatenate(idx).astype(np.int64), int(h16))
        if want != h16: return _code_cbx(GQ, zc_plain, o, mm, t, rmm, rinfo, threads, qwv, hints, build, f16, want)
    raw = nbad.to_bytes(4, "little") + b"".join(a.tobytes() for a in idx) + b"".join(a.tobytes() for a in xors)
    kr = o.put(zc_plain.compress(raw)); nc = NCODE.get(ty, wpb)
    parts = {"codes " + ty + " (re-quantised)": o.blobs[kr][1], "_hist": np.array([(nblk - nbad) * nc, 0, nblk * nc], np.int64)}
    seg = {"k": "q", "len": nb, "ty": ty, "name": name, "res": kr, "wide": False, "ilv": None, "ne0": ne0, "lawp": 0, "lwide": False, "cx": m}
    if fz: seg["fz"] = format(fz, "x")
    if gz: seg["gz"] = format(gz, "x")
    if h16: seg["h16"] = 1
    if hint:
        kh = o.put(zc_plain.compress(np.concatenate(hs).tobytes())); seg["hint"] = kh; parts["hint " + ty] = o.blobs[kh][1]
    return seg, parts


def _cb_d(ty, blk):
    """the fp16 scale of each block as its bit pattern, uint16 (blocks,)"""
    if ty == "IQ1_M":                                                # four nibbles, on top of the four 16-bit scale words
        s = np.ascontiguousarray(blk[:, 48:56]).view(np.uint16)
        return ((s[:, 0] >> 12) | ((s[:, 1] >> 12) << 4) | ((s[:, 2] >> 12) << 8) | ((s[:, 3] >> 12) << 12)).astype(np.uint16)
    return np.ascontiguousarray(blk[:, 0:2]).view(np.uint16).reshape(-1)


def _cb_law_put(ty, blk, dbits, mu):
    """write the law (scale bit pattern, multipliers) into blocks whose law bits are zero"""
    if ty == "IQ1_M":
        m = mu.astype(np.uint16).reshape(blk.shape[0], 4, 4); d = dbits.astype(np.uint16)
        w = m[:, :, 0] | (m[:, :, 1] << 3) | (m[:, :, 2] << 6) | (m[:, :, 3] << 9)
        for i in range(4): w[:, i] |= ((d >> (4 * i)) & 15) << 12
        blk[:, 48:56] = np.ascontiguousarray(w).view(np.uint8).reshape(blk.shape[0], 8)
        return
    blk[:, 0:2] = np.ascontiguousarray(dbits, np.uint16).view(np.uint8).reshape(blk.shape[0], 2)
    _cb_mult_put(ty, blk, mu)


def _cb_mult(ty, blk):
    """the multipliers of the sub-blocks (4 bits; 3 bits for the IQ1 types), uint8 (blocks, sub-blocks)"""
    if ty == "IQ2_XXS": return blk[:, 9:66:8] >> 4
    if ty == "IQ3_XXS": return blk[:, 69:98:4] >> 4
    if ty == "IQ1_S": return (blk[:, 35:50:2] >> 4) & 7
    if ty == "IQ1_M":
        s = np.ascontiguousarray(blk[:, 48:56]).view(np.uint16)
        return ((s[:, :, None] >> np.array([0, 3, 6, 9], np.uint16)) & 7).reshape(blk.shape[0], 16).astype(np.uint8)
    sc = blk[:, BLOCK[ty][2][1]]
    return np.stack([sc & 15, sc >> 4], axis=2).reshape(blk.shape[0], -1)


def _cb_mult_put(ty, blk, mu):
    """inverse of _cb_mult on blocks whose other bits of those bytes are zero; mu uint8 (blocks, sub-blocks), 0..15"""
    if ty == "IQ2_XXS": blk[:, 9:66:8] = mu << 4
    elif ty == "IQ3_XXS": blk[:, 69:98:4] = mu << 4
    elif ty == "IQ1_S": blk[:, 35:50:2] = mu << 4
    else: blk[:, BLOCK[ty][2][1]] = mu[:, 0::2] | (mu[:, 1::2] << 4)


def _cb_max(ty, ref):
    """max |x| of each sub-block of the reference, float32 (blocks, sub-blocks); not-a-number and infinity count as 0"""
    ns = CBLAW[ty][0]; r = ref.reshape(ref.shape[0], ns, 256 // ns)
    with np.errstate(all="ignore"):
        return np.nan_to_num(np.maximum(r.max(axis=2), -r.min(axis=2)), nan=0.0, posinf=0.0)


def _cb_lawpred(ty, M, c, dbits=None):
    """the predicted law of codebook blocks from the sub-block maxima M of the reference (_cb_max) and the constant c:
    dbits None -> the fp16 bit pattern of the predicted d, uint16 (blocks,): the largest sub-block maximum gets the
    largest multiplier; dbits given (the stored d) -> the predicted multipliers, int32 (blocks, sub-blocks).
    Single float32 operations one at a time (no BLAS, no fused multiply-add): the same on every machine."""
    ns, f, a0, m, _, top = CBLAW[ty]; c = np.float32(c); f = np.float32(f); a0 = np.float32(a0); m = np.float32(m)
    with np.errstate(all="ignore"):
        if dbits is None:
            t = (c * M.max(axis=1)) / ((a0 + np.float32(top) * m) * f)
            return np.nan_to_num(t, nan=0.0, posinf=0.0).astype(np.float16).view(np.uint16)
        d = np.ascontiguousarray(dbits, np.uint16).view(np.float16).astype(np.float32)[:, None]
        t = (((c * M) / (d * f)) - a0) / m
        return np.clip(np.rint(np.nan_to_num(t, nan=0.0, posinf=float(top), neginf=0.0)), 0, top).astype(np.int32)


def _cb_fit(ty, blk, ref):
    """the constant c of a tensor: median of step / max|x| over the sub-blocks of a sample (float32, kept in the segment)"""
    ns, f, a0, m, c0, _ = CBLAW[ty]; n = blk.shape[0]
    with np.errstate(all="ignore"):
        d = _cb_d(ty, blk).view(np.float16).astype(np.float32)[:, None]
        db = d * (np.float32(a0) + np.float32(m) * _cb_mult(ty, blk).astype(np.float32)) * np.float32(f)
        r = db / _cb_max(ty, ref)
        r = r[np.isfinite(r) & (r > 0)]
    c = float(np.float32(np.median(r))) if r.size else c0
    return c if np.isfinite(c) and 0 < c < 1e30 else c0


def _code_cbook(GQ, zc_plain, o, mm, t, rmm, rinfo, threads):
    """one tensor of a codebook type (CBOOK) against its seat: sign codes and rank codes as two streams, the law bytes
    (scale and sub-block multipliers) as they are. -> (segment, cost parts) or (None, None) when plain zstd is smaller"""
    name, ty, n, off, nb, ne0 = t
    cty = _cty(ty); bs, wpb, laws, cs, _ = BLOCK[ty]; nblk = nb // bs; nsg = CBOOK[ty]
    law = io.BytesIO(); sparts = []; iparts = []; hist = np.zeros(3, np.int64); dparts = []; mparts = []; lhist = np.zeros(3, np.int64); lk = None
    for i0 in range(0, nblk, CHUNK):
        i1 = min(nblk, i0 + CHUNK)
        blk = np.frombuffer(mm, np.uint8, (i1 - i0) * bs, off + i0 * bs).reshape(-1, bs)
        ref = _ref_values(rmm, rinfo, i0 * wpb, i1 * wpb).reshape(-1, wpb)
        res = GQ.encode(cty, blk, ref, threads)[0]
        if lk is None: lk = _cb_fit(ty, blk, ref)                      # fitted on the first chunk, used for the whole tensor
        db = _cb_d(ty, blk)
        M = _cb_max(ty, ref)
        dd = ((db.astype(np.int32) - _cb_lawpred(ty, M, lk).astype(np.int32) + 32768) & 0xFFFF) - 32768     # modulo 2^16: any d comes back
        dm = _cb_mult(ty, blk).astype(np.int32) - _cb_lawpred(ty, M, lk, db)
        dparts.append(((dd << 1) ^ (dd >> 31)).astype(np.uint16)); mparts.append(((dm << 1) ^ (dm >> 31)).astype(np.uint8))
        lhist += [int((dm == 0).sum()) + int((dd == 0).sum()), int((np.abs(dm) == 1).sum()) + int((np.abs(dd) == 1).sum()), dm.size + dd.size]
        ref = None
        sparts.append(res[:, :nsg].astype(np.uint8)); iparts.append(res[:, nsg:].astype(np.uint16))
        for s in laws:
            lb = np.ascontiguousarray(blk[:, s])
            law.write((lb & LAWMASK[ty] if ty in LAWMASK and s.stop - s.start == 1 else lb).tobytes())
        hist += [int((res == 0).sum()), int((res == 1).sum()), res.size]
    blk = res = None
    sg = np.concatenate(sparts).reshape(-1) if sparts else np.zeros(0, np.uint8); sparts = None
    ix = np.concatenate(iparts).reshape(-1) if iparts else np.zeros(0, np.uint16); iparts = None
    wide = bool(ix.size and int(ix.max()) > 255)
    if not wide: ix = ix.astype(np.uint8)
    szz, sc = _res_pack(zc_plain, sg, threads); rzz, rc = _res_pack(zc_plain, ix, threads); lz = zc_plain.compress(law.getvalue())
    lawp = 0; lc = ldc = 0; dz = None
    if dparts:                                                          # the law against its prediction, when that is smaller
        dzz, dcc = _res_pack(zc_plain, np.concatenate(dparts), threads, both=True)
        mzz, mcc = _res_pack(zc_plain, np.concatenate(mparts).reshape(-1), threads, both=True)
        if len(dzz) + len(mzz) < len(lz): lz = mzz; dz = dzz; lawp = 3; lc = mcc; ldc = dcc
    dparts = mparts = None
    if hist[0] < 0.5 * hist[2]:
        if len(zc_plain.compress(bytes(mm[off:off + nb]))) < len(lz) + len(rzz) + len(szz) + (len(dz) if dz else 0):
            return None, None
    kl = o.put(lz); kr = o.put(rzz); ks = o.put(szz)
    parts = {("law vs seat " if lawp else "law ") + ty: o.blobs[kl][1], "codes " + ty: o.blobs[kr][1] + o.blobs[ks][1], "_hist": hist}
    seg = {"k": "q", "len": nb, "ty": ty, "name": name, "law": kl, "res": kr, "sg": ks, "wide": wide, "ilv": None, "ne0": ne0, "lawp": lawp, "lwide": False, "cb": 1}
    if lawp:                                                            # law coding 3: d and the multipliers against _cb_lawpred with the constant "lk"
        kd = o.put(dz); parts["law vs seat " + ty] += o.blobs[kd][1]; parts["_lhist"] = lhist
        seg["ld"] = kd; seg["lk"] = lk
        if lc: seg["lc"] = 1
        if ldc: seg["ldc"] = 1
    if rc: seg["rc"] = 1
    if sc: seg["sc"] = 1                                               # the sign codes are an integer-coder stream, not zstd
    return seg, parts


def _fmt(st):
    s = "  %-40s %9.1f MB -> %6.2f %% (%.0f s) | %.1f %% of the file linked" % (st["file"], st["size"] / 1e6, st["pct"], st["sec"], st["linked_pct"])
    if "residual_zero" in st:
        s += " | codes exact %.2f %%, within 1 %.2f %%" % (100 * st["residual_zero"], 100 * st["residual_within1"])
    if "law_zero" in st:
        s += " | law exact %.2f %%, within 1 %.2f %%" % (100 * st["law_zero"], 100 * st["law_within1"])
    return s + " | " + ", ".join("%s %.2f" % kv for kv in st["parts"].items())


# ---------------------------------------------------------------- unpack
def _manifest(f):
    """the file table of a container. A version-7 container (trailer FDLGGUF2) carries a checksum of the table: one
    damaged byte in a name, a size or an offset is refused here instead of producing a file under another name."""
    f.seek(0, 2); end = f.tell()
    if end < 24: raise ValueError("not an FDLGGUF1 container")
    f.seek(end - 16); n, magic = struct.unpack("<Q8s", f.read(16))
    if magic == MAGIC2:
        if n > end - 32: raise ValueError("container: damaged trailer")
        f.seek(end - 24 - n); mj = f.read(n); dg = f.read(8)
        if hashlib.blake2b(mj, digest_size=8).digest() != dg: raise ValueError("container: the file table is damaged (checksum mismatch)")
        man = json.loads(mj)
        if not isinstance(man, dict) or man.get("version", 0) < 7: raise ValueError("container: a checksummed trailer on an older version")
        return man
    if magic != MAGIC: raise ValueError("not an FDLGGUF1 container")
    if n > end - 24: raise ValueError("container: damaged trailer")
    f.seek(end - 16 - n); man = json.loads(f.read(n))
    if isinstance(man, dict) and man.get("version", 0) >= 7: raise ValueError("container: version 7 needs the checksummed trailer")
    return man


def _seat_bytes(rt, n):
    from . import _ggufq as GQ
    if rt in FLOAT: return n * (4 if rt == "F32" else 2)
    if not GQ.supported(rt): return None
    bs, wpb = GQ.info(rt)[:2]
    return None if n % wpb else n // wpb * bs


def _validate(man, csize):
    """the container is untrusted too: every blob inside the file, every segment index, length and seat consistent"""
    if man.get("version") not in (5, 6, 7, 8): raise ValueError("container: format version %r, this build reads 5, 6, 7 and 8" % man.get("version"))
    bl = man.get("blobs"); fs = man.get("files")
    if not isinstance(bl, list) or not isinstance(fs, list) or not fs: raise ValueError("container: bad manifest")
    im = man.get("imatrix")
    if im is not None and not (isinstance(im, dict) and man["version"] >= 7 and isinstance(im.get("b"), int) and not isinstance(im.get("b"), bool) and 0 <= im["b"] < len(bl)
                               and isinstance(im.get("size"), int) and 0 < im["size"] <= 1 << 31 and isinstance(im.get("sha256"), str)): raise ValueError("container: bad importance-matrix entry")
    xd = man.get("xdict")                                            # the outside file whose header is a dictionary here
    if xd is not None and not (isinstance(xd, int) and not isinstance(xd, bool) and 0 <= xd < len(fs)
                               and fs[xd].get("ext") and man["version"] >= 8): raise ValueError("container: bad outside-header entry")
    for a, n in bl:
        if not (isinstance(a, int) and isinstance(n, int) and 0 <= a and 0 <= n and a + n <= csize): raise ValueError("container: blob out of range")
    names = set()
    for fi, x in enumerate(fs):
        nm = x["name"]
        if os.path.basename(nm) != nm or nm in ("", ".", "..") or nm in names: raise ValueError("container: bad file name %r" % nm)
        names.add(nm)
        if sum(sg["len"] for sg in x["segs"]) != x["size"]: raise ValueError("container: segments of %s do not add up" % nm)
        if x.get("ext") and (man["version"] < 6 or any(sg["k"] != "ext" for sg in x["segs"])): raise ValueError("container: bad external file entry")
        if man["version"] < 7 and any(sg.get("rc") or sg.get("lc") or sg.get("lawp") in (2, 3, 4, 5) or "pm" in sg or "cs" in sg or "cq" in sg or "cw" in sg or "cx" in sg for sg in x["segs"]): raise ValueError("container: a version-7 segment in an older container")
        if not x.get("ext") and any(sg["k"] == "ext" for sg in x["segs"]): raise ValueError("container: an external segment in a stored file")
        for si, sg in enumerate(x["segs"]):
            if sg["len"] < 0: raise ValueError("container: negative length")
            if sg.get("d") == 2 and (xd is None or sg["k"] != "z"): raise ValueError("container: a gap coded against an outside header this container does not name")
            if "cs" in sg and (sg["k"] != "fx" or not isinstance(sg.get("cc"), int) or isinstance(sg.get("cc"), bool) or sg["cc"] <= 0 or ("pc" in sg and sg["pc"] != sg["cc"])): raise ValueError("container: bad column scales")
            if "rsc" in sg and "cs" not in sg: raise ValueError("container: row scales without column scales")
            if "pq" in sg and (man["version"] < 8 or sg["k"] not in ("q", "fx") or not isinstance(sg.get("pqc"), int) or isinstance(sg.get("pqc"), bool) or sg["pqc"] <= 0 or "cs" in sg): raise ValueError("container: bad column order")
            for key in ("b", "law", "res", "sg", "ld", "hint", "cs", "pm", "rsc", "pq"):
                if key in sg and (not isinstance(sg[key], int) or isinstance(sg[key], bool) or not 0 <= sg[key] < len(bl)): raise ValueError("container: blob index out of range")
            if sg["k"] == "link":
                if not (isinstance(sg["f"], int) and 0 <= sg["f"] < len(fs)) or not (sg["f"] <= fi or fs[sg["f"]].get("ext")) or not 0 <= sg["s"] < len(fs[sg["f"]]["segs"]) or (sg["f"] == fi and sg["s"] >= si):
                    raise ValueError("container: bad link")
                tg = fs[sg["f"]]["segs"][sg["s"]]
                if tg["len"] != sg["len"] or tg["k"] == "link": raise ValueError("container: bad link target")
            if sg["k"] not in ("z", "mlc", "q", "fx", "link", "ext", "tc"): raise ValueError("container: unknown segment kind %r" % sg["k"])
            if sg["k"] == "tc":                                          # a ternary packing of another file's tensor
                rf, rs = sg.get("rf"), sg.get("rs")
                if not (isinstance(rf, int) and 0 <= rf < len(fs) and isinstance(rs, int) and 0 <= rs < len(fs[rf]["segs"]) and (rf, rs) != (fi, si)) or man["version"] < 7: raise ValueError("container: bad seat pointer")
                seat = fs[rf]["segs"][rs]
                if seat["k"] != "z" or sg.get("ty") not in TERN or sg.get("rt") not in TERN or sg["len"] % TERN[sg["ty"]][1] or seat["len"] % TERN[sg["rt"]][1] \
                        or sg["len"] // TERN[sg["ty"]][1] * TERN[sg["ty"]][0] != seat["len"] // TERN[sg["rt"]][1] * TERN[sg["rt"]][0] or (sg["len"] // TERN[sg["ty"]][1] * TERN[sg["ty"]][0]) % 128: raise ValueError("container: bad ternary segment")
            if sg["k"] in ("q", "fx"):
                rf, rs, rt = sg.get("rf"), sg.get("rs"), sg.get("rt")
                if not (isinstance(rf, int) and 0 <= rf < len(fs) and isinstance(rs, int) and 0 <= rs < len(fs[rf]["segs"])):
                    raise ValueError("container: bad seat pointer")
                seat = fs[rf]["segs"][rs]
                outside = lambda q: q["k"] in ("q", "fx") and isinstance(q.get("rf"), int) and 0 <= q["rf"] < len(fs) and bool(fs[q["rf"]].get("ext"))
                if not (seat["k"] in ("z", "mlc", "ext") or (outside(seat) and not fs[fi].get("ext"))): raise ValueError("container: a seat must be stored on its own, or coded against an external file")
                if seat["k"] == "ext" and not fs[rf].get("ext"): raise ValueError("container: bad external seat")
                n = sg["len"] // (4 if sg.get("ty") == "F32" else 2) if sg["k"] == "fx" else None
                if sg["k"] == "q":
                    from . import _ggufq as _GQ
                    if sg["ty"] not in BLOCK or sg["len"] % BLOCK[sg["ty"]][0]: raise ValueError("container: bad quant segment")
                    if sg.get("cb"):
                        if sg["ty"] not in CBOOK or "sg" not in sg or sg.get("lawp") not in (None, 0, 3) or sg.get("ilv") or man["version"] < 7: raise ValueError("container: bad codebook segment")
                        if sg.get("lawp") == 3:
                            lk = sg.get("lk")
                            if "ld" not in sg or isinstance(lk, bool) or not isinstance(lk, (int, float)) or not 0 < lk < 1e30: raise ValueError("container: bad codebook law")
                        elif "ld" in sg: raise ValueError("container: bad codebook law")
                    elif "cx" in sg:                                 # re-quantised exactly: only the patch list is stored
                        hexok = lambda v: isinstance(v, str) and 0 < len(v) <= 16 and all(c in "0123456789abcdef" for c in v)
                        if (sg["cx"] not in (1, 2) or isinstance(sg["cx"], bool) or sg["ty"] not in _GQ.CBX or man["version"] < 7 or "res" not in sg or sg.get("ilv") or sg.get("lawp")
                                or any(k in sg for k in ("law", "sg", "ld", "cq", "cw", "rc", "lc")) or sg.get("wide") or sg.get("lwide")
                                or ("fz" in sg and not hexok(sg["fz"])) or ("gz" in sg and not hexok(sg["gz"])) or sg.get("h16") not in (None, 1) or isinstance(sg.get("h16"), bool)
                                or ("hint" in sg and (sg["ty"] not in _GQ.HINT or not isinstance(sg["hint"], int) or isinstance(sg["hint"], bool) or not 0 <= sg["hint"] < len(bl)))):
                            raise ValueError("container: bad re-quantised segment")
                        if sg["cx"] == 1 and (not isinstance(man.get("imatrix"), dict) or not isinstance(sg.get("ne0"), int) or isinstance(sg.get("ne0"), bool) or sg["ne0"] <= 0): raise ValueError("container: bad re-quantised segment")
                        if sg["cx"] == 2 and sg["ty"] not in _GQ.CBX_STATIC: raise ValueError("container: bad re-quantised segment")
                    elif (sg["ty"] in CBOOK and sg["ty"] != "IQ3_S") or "sg" in sg or "ld" in sg or sg.get("lawp") == 3: raise ValueError("container: bad quant segment")
                    if "cx" not in sg and ("gz" in sg or ("h16" in sg and man["version"] < 8)): raise ValueError("container: bad quant segment")
                    if "cx" not in sg and ("law" not in sg or "res" not in sg): raise ValueError("container: bad quant segment")
                    n = sg["len"] // BLOCK[sg["ty"]][0] * BLOCK[sg["ty"]][1]
                    if sg.get("lawp") and sg.get("lawp") != 3 and not _GQ.nlaw(sg["ty"]): raise ValueError("container: %s has no predicted law" % sg["ty"])
                    if sg.get("lawp") not in (None, 0, 1, 2, 3, 4, 5, False, True): raise ValueError("container: unknown law coding %r" % sg.get("lawp"))
                    if "cw" in sg and not (sg.get("lawp") == 4 and sg["ty"] in _GQ.W32 and not sg.get("cb") and "cq" not in sg): raise ValueError("container: bad matrix-code field")
                    if "cq" in sg:
                        cqv = sg["cq"]
                        if sg.get("cb") or sg["ty"] not in _GQ.CQ_TYPES or not isinstance(cqv, str) or not 0 < len(cqv) <= 16 or any(c not in "0123456789abcdef" for c in cqv): raise ValueError("container: bad code-prediction field")
                    if sg.get("lawp") in (4, 5) and sg.get("lawp") is not True:
                        im = man.get("imatrix")
                        if sg["lawp"] == 4 and (not isinstance(im, dict) or not isinstance(sg.get("ne0"), int) or sg["ne0"] <= 0 or not (
                                (sg["ty"] in IMXLAW and not sg.get("ilv")) or (sg["ty"] in _GQ.W32 and sg["ne0"] % 32 == 0))): raise ValueError("container: bad importance-matrix law")
                        if sg["lawp"] == 5 and sg["ty"] not in _GQ.FZ_PLAIN: raise ValueError("container: %s has no fused plain law" % sg["ty"])
                        fz = sg.get("fz", "0")
                        if not isinstance(fz, str) or not 0 < len(fz) <= 16 or any(c not in "0123456789abcdef" for c in fz): raise ValueError("container: bad fused-product mask")
                    elif "fz" in sg and "cx" not in sg: raise ValueError("container: bad quant segment")
                    if sg.get("ilv"):
                        nr, bsi, xr = sg["ilv"]; ne0 = sg.get("ne0")
                        if nr not in (4, 8) or bsi not in (4, 8) or xr not in (0, 0x88) or not isinstance(ne0, int) or ne0 <= 0 or ne0 % 32 or sg["len"] % (ne0 // 32 * 18 * nr):
                            raise ValueError("container: bad interleave parameters")
                elif sg.get("ty") not in FLOAT or sg["len"] % (4 if sg["ty"] == "F32" else 2):
                    raise ValueError("container: bad float residual segment")
                if _seat_bytes(rt, n) != seat["len"]: raise ValueError("container: seat size does not match")
            if sg["k"] == "mlc" and sg["n"] * (4 if sg["dt"] == "float32" else 2) != sg["len"]: raise ValueError("container: bad float segment")


def unpack(container, out_dir, names=None, threads=None, log=print, external=(), check_external="after", gpu=False, overwrite=False):
    """Rebuild files from a container (see _unpack for the steps). If anything fails - a damaged container, a wrong
    outside file, a full disk - every file this call had started to write is removed before the error is raised.
    The files are built in a temporary folder inside out_dir and get their names only after their sha256 was checked: no
    file that was not asked for is touched. A different file that already has the name of a wanted one is an error (FileExistsError)
    before any work starts; overwrite=True replaces it, but only after the new one was checked. gpu=True: the law searches and the code decode of the K-quant and
    32-weight types run on an NVIDIA GPU through CuPy (_ggufq_gpu, the same bytes); without CuPy or a device, the CPU."""
    import shutil, tempfile
    made = []; opened = []
    if not overwrite:
        with open(container, "rb") as f: man = _manifest(f)
        for x in man["files"]:
            old = os.path.join(out_dir, os.path.basename(str(x["name"])))
            if x.get("ext") or (names and x["name"] not in names) or not os.path.lexists(old): continue
            if not os.path.isfile(old) or os.path.getsize(old) != x["size"] or _sha_file(old) != x["sha256"]:
                raise FileExistsError("%s is already there and is a different file; choose another folder or allow overwriting (--overwrite, overwrite=True)" % old)
    os.makedirs(out_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".mlcodec-", dir=out_dir)
    try:
        done = []
        for q in _unpack(container, tmp, names, threads, log, external, check_external, made, opened, gpu):
            done.append(os.path.join(out_dir, os.path.basename(q))); os.replace(q, done[-1])
        return done
    except BaseException as e:
        import traceback
        traceback.clear_frames(e.__traceback__)                      # the failed frames hold views of the maps; drop them so the maps can close
        for o in reversed(opened):
            try: o.close()
            except Exception: pass
        for q in made:
            try: os.remove(q)
            except OSError: pass
        if isinstance(e, Exception) and external and check_external != "first":
            bad = _external_mismatch(container, external)           # a wrong outside file can stop the decoding before its
            if bad: raise ValueError("external file %s is not the one this container was packed against" % bad) from e   # own check runs
        raise
    finally: shutil.rmtree(tmp, ignore_errors=True)


def _external_mismatch(container, external):
    """name of the first outside file whose bytes are not the ones the container was packed against, or None"""
    try:
        with open(container, "rb") as f: man = _manifest(f)
        given = {os.path.basename(p): p for p in external}
        for x in man["files"]:
            if x.get("ext") and x["name"] in given and (os.path.getsize(given[x["name"]]) != x["size"] or _sha_file(given[x["name"]]) != x["sha256"]): return x["name"]
    except Exception:
        pass
    return None


def _unpack(container, out_dir, names, threads, log, external, check_external, made, opened, gpu=False):
    """Three passes over files of their final size: segments stored on their own (seats among them), then segments
    predicted from a seat (every seat is already written), then links (their targets are never links)."""
    import mmap
    import mlcodec
    zs = _zstd(); threads = threads or os.cpu_count()
    from . import _ggufq as GQ
    G = None
    from . import _ggufq_gpu
    if gpu:
        G = _ggufq_gpu.get()
        log("gpu: %s" % (G.name if G else "not available (CuPy or a CUDA device missing), the CPU does it"))
    GL = G or GQ                                                     # the law searches: the GPU's where it has them
    os.makedirs(out_dir, exist_ok=True)
    cf = open(container, "rb"); opened.append(cf); man = _manifest(cf); blobs = man["blobs"]
    import threading
    _blk = threading.Lock()
    def blob(k):                                                     # one shared handle: seek + read under a lock
        a, n = blobs[k]
        with _blk: cf.seek(a); return cf.read(n)
    _validate(man, os.path.getsize(container))
    imx = {}
    if man.get("imatrix"):                                           # the importance matrix the quants were made with, kept in the container
        from . import imatrix as _imx
        ib = zs.ZstdDecompressor().decompress(blob(man["imatrix"]["b"]), max_output_size=man["imatrix"]["size"])
        if len(ib) != man["imatrix"]["size"] or hashlib.sha256(ib).hexdigest() != man["imatrix"]["sha256"]: raise ValueError("container: the importance matrix is damaged")
        imx = _imx.parse(ib)
        if imx is None: raise ValueError("container: the importance matrix cannot be read")
    files = man["files"]; want = set(names) if names else {x["name"] for x in files if not x.get("ext")}
    lost = sorted(want - {x["name"] for x in files})
    if lost: raise ValueError("the container does not hold %s; it holds %s" % (", ".join(lost), ", ".join(x["name"] for x in files if not x.get("ext"))))
    if any(x.get("ext") and x["name"] in want for x in files): raise ValueError("an external file is not stored in the container and cannot be asked for")
    given = {os.path.basename(e): e for e in (external or ())}
    need = {i for i, x in enumerate(files) if x["name"] in want}
    while True:                                                      # files the wanted ones depend on
        more = set()
        for i in need:
            for s in files[i]["segs"]:
                if s["k"] == "link": more.add(s["f"])
                if s["k"] in ("q", "fx", "tc"): more.add(s["rf"])
                if s["k"] == "z" and s.get("d"): more.add(man["xdict"] if s["d"] == 2 else 0)
        if more <= need: break
        need |= more
    need = sorted(need)
    offs = {i: np.concatenate([[0], np.cumsum([s["len"] for s in files[i]["segs"]])]).astype(np.int64) for i in need}
    path = {i: os.path.join(out_dir, files[i]["name"]) for i in need}
    for i in need:                                                   # external files: the reader's own, checked, never written
        x = files[i]
        if not x.get("ext"): continue
        if x["name"] not in given: raise ValueError("this container needs the external file %s (%d bytes, sha256 %s)" % (x["name"], x["size"], x["sha256"]))
        if os.path.getsize(given[x["name"]]) != x["size"] or (check_external == "first" and _sha_file(given[x["name"]]) != x["sha256"]):
            raise ValueError("external file %s is not the one this container was packed against" % x["name"])
        path[i] = given[x["name"]]
    t0 = time.time()
    hdr = None
    import collections
    from concurrent.futures import ThreadPoolExecutor as _TPE
    p1w = max(1, min(threads, 8)) if threads > 1 else 1
    def stored(s):                                                   # the bytes of a segment stored on its own
        if s["k"] == "z": return zs.ZstdDecompressor().decompress(blob(s["b"]), max_output_size=s["len"])
        a = mlcodec.decompress(blob(s["b"]), s["dt"], (s["n"],), threads=max(1, threads // p1w))
        if hasattr(a, "numpy"):
            import torch
            a = (a.view(torch.int16) if a.dtype == torch.bfloat16 else a).numpy()
        else:
            a = np.asarray(a)
        return a.view(np.uint8).tobytes()
    hz = {}                                                          # the wanted files' sha256, computed as they are written
    def mark(i, si):
        if i in hz: hz[i].mark(si)
    for i in need:                                                   # pass 1: everything stored on its own
        x = files[i]
        if x.get("ext"): continue
        made.append(path[i])
        with open(path[i], "wb") as f:                               # no pre-sizing: on Windows truncate() writes the zeros
            todo = [(si, s) for si, s in enumerate(x["segs"]) if (s["k"] == "z" and not s.get("d")) or s["k"] == "mlc"]
            if p1w == 1 or len(todo) < 2:
                for si, s in todo: f.seek(int(offs[i][si])); f.write(stored(s))
            else:                                                    # decoded on threads, written here in file order
                with _TPE(p1w) as ex:
                    ahead = collections.deque()
                    for si, s in todo:
                        ahead.append((si, ex.submit(stored, s)))
                        if len(ahead) >= 2 * p1w:
                            sj, r = ahead.popleft(); f.seek(int(offs[i][sj])); f.write(r.result())
                    while ahead:
                        sj, r = ahead.popleft(); f.seek(int(offs[i][sj])); f.write(r.result())
            f.seek(0, 2)
            if f.tell() < x["size"]: f.truncate(x["size"])           # only the tail a later pass fills
        if x["name"] in want:
            hz[i] = _PrefixHash(path[i], offs[i]); opened.append(hz[i])
            for si, s in enumerate(x["segs"]):
                if (s["k"] == "z" and not s.get("d")) or s["k"] == "mlc": mark(i, si)
    xd = man.get("xdict")                                            # pass 1b: gaps coded against an outside file's header.
    if xd is not None and xd in need:                                # Written before the next step, because the first
        with open(path[xd], "rb") as g: mx = g.read(_first_tensor_offset(files[xd]))   # file's own header is a dictionary
        zd_x = zs.ZstdDecompressor(dict_data=zs.ZstdCompressionDict(mx or bytes(1), dict_type=zs.DICT_TYPE_RAWCONTENT))
        for i in need:
            x = files[i]
            if x.get("ext") or not any(s["k"] == "z" and s.get("d") == 2 for s in x["segs"]): continue
            with open(path[i], "r+b") as f:
                for si, s in enumerate(x["segs"]):
                    if s["k"] == "z" and s.get("d") == 2:
                        f.seek(int(offs[i][si])); f.write(zd_x.decompress(blob(s["b"]), max_output_size=s["len"]))
            for si, s in enumerate(x["segs"]):
                if s["k"] == "z" and s.get("d") == 2: mark(i, si)
    elif any(s["k"] == "z" and s.get("d") == 2 for i in need for s in files[i]["segs"]):
        raise ValueError("container: the outside header it is coded against was not read")
    zdict = None
    if 0 in need:                                                    # the header of the first file is the dictionary
        with open(path[0], "rb") as g: m0 = g.read(_first_tensor_offset(files[0]))
        zdict = zs.ZstdCompressionDict(m0 or bytes(1), dict_type=zs.DICT_TYPE_RAWCONTENT)
    fhs = {}; mms = {}
    def rmap(i):
        if i not in mms:
            fhs[i] = open(path[i], "rb"); opened.append(fhs[i])
            mms[i] = mmap.mmap(fhs[i].fileno(), 0, access=mmap.ACCESS_READ) if files[i]["size"] else b""
            if files[i]["size"]: opened.append(mms[i])
        return mms[i]
    zd_plain = zs.ZstdDecompressor(); zd_dict = zs.ZstdDecompressor(dict_data=zdict) if zdict else None
    def job(i, si, s, threads):                                      # one tc / q / fx segment, on its own file handle and
        zd_plain = zs.ZstdDecompressor()                             # decompressor: within a phase no segment reads another's output
        with open(path[i], "r+b") as f:
            if s["k"] == "tc":
                    src = rmap(s["rf"])[int(offs[s["rf"]][s["rs"]]):int(offs[s["rf"]][s["rs"]]) + files[s["rf"]]["segs"][s["rs"]]["len"]]
                    c_, d_ = _tern_decode(s["rt"], bytes(src)); xr = np.frombuffer(zd_plain.decompress(blob(s["b"]), max_output_size=s["len"]), np.uint8)
                    if xr.size != s["len"]: raise ValueError("container: ternary residual has the wrong length")
                    f.seek(int(offs[i][si])); f.write((np.frombuffer(_tern_encode(s["ty"], c_, d_), np.uint8) ^ xr).tobytes()); return
            rf, rs, rt = s["rf"], s["rs"], s["rt"]
            rinfo = (s.get("name", ""), rt, None, int(offs[rf][rs]), files[rf]["segs"][rs]["len"])
            if "pm" in s:                                        # the reference's rows in a stored order
                pm = np.frombuffer(zd_plain.decompress(blob(s["pm"]), max_output_size=4 << 20), "<u4")
                rinfo = rinfo + (int(s["pc"]), pm)
            if "pq" in s:                                        # the reference's columns in a stored order
                cpv = np.frombuffer(zd_plain.decompress(blob(s["pq"]), max_output_size=4 << 20), "<u4")
                if cpv.size != s["pqc"]: raise ValueError("container: bad column order")
                base = list(rinfo) + [None] * (9 - len(rinfo))
                if base[5] is None: base[5] = int(s["pqc"])
                rinfo = tuple(base[:9]) + (cpv,)
            if "cs" in s:                                        # one factor a column on the reference
                cs = np.frombuffer(zd_plain.decompress(blob(s["cs"]), max_output_size=4 << 22), "<f4")
                if cs.size != s["cc"]: raise ValueError("container: bad column scales")
                rinfo = (rinfo if len(rinfo) > 5 else rinfo + (int(s["cc"]), None)) + (cs,)
                if "rsc" in s:                                   # and one factor a row
                    rsv = np.frombuffer(zd_plain.decompress(blob(s["rsc"]), max_output_size=4 << 24), "<f4")
                    if rsv.size * int(s["cc"]) * (4 if s.get("ty") == "F32" else 2) != s["len"]: raise ValueError("container: bad row scales")
                    rinfo = rinfo + (rsv,)
            rmm = rmap(rf); f.seek(int(offs[i][si]))
            if s["k"] == "fx":
                ty = s["ty"]; isz = 4 if ty == "F32" else 2; ut = np.uint32 if ty == "F32" else np.uint16; n = s["len"] // isz
                xr = np.frombuffer(zd_plain.decompress(blob(s["b"]), max_output_size=s["len"]), ut)
                if xr.size != n: raise ValueError("container: float residual has the wrong length")
                step = 1 << 24
                for w0 in range(0, n, step):
                    w1 = min(n, w0 + step)
                    f.write((xr[w0:w1] ^ float_bits(_ref_values(rmm, rinfo, w0, w1), ty)).tobytes())
                return
            ty = s["ty"]; bs, wpb, laws, cs, _ = BLOCK[ty]; nblk = s["len"] // bs; nc = NCODE.get(ty, wpb)
            if "cx" in s:                                              # ggml's quantiser run again, then the listed blocks patched
                raw = zd_plain.decompress(blob(s["res"]), max_output_size=4 + nblk * (4 + bs))
                nbad = int.from_bytes(raw[:4], "little") if len(raw) >= 4 else -1
                if nbad < 0 or nbad > nblk or len(raw) != 4 + nbad * (4 + bs): raise ValueError("container: bad patch list")
                bidx = np.frombuffer(raw, "<u4", nbad, 4).astype(np.int64); bx = np.frombuffer(raw, np.uint8, nbad * bs, 4 + 4 * nbad).reshape(nbad, bs)
                if nbad and (int(bidx[-1]) >= nblk or (nbad > 1 and bool((np.diff(bidx) <= 0).any()))): raise ValueError("container: bad patch list")
                qwv = None
                if s["cx"] == 1:
                    qwv = imx.get(s.get("name"))
                    if qwv is None or qwv.size != s["ne0"]: raise ValueError("container: no importance weights for %s" % s.get("name"))
                fzv = int(s.get("fz", "0"), 16); gzv = int(s.get("gz", "0"), 16); hv = None
                if "hint" in s:                                            # the winning candidate of each sub-block: one evaluated instead of all
                    nsb = GQ.HINT[ty]; nold = GQ.HINT_OLD.get(ty, nsb)
                    hv = np.frombuffer(zd_plain.decompress(blob(s["hint"]), max_output_size=nblk * max(nsb, nold)), np.int8)
                    if hv.size == nblk * nsb: hv = hv.reshape(nblk, nsb)
                    elif hv.size == nblk * nold: hv = None                 # an IQ3_S hint of an older pack: its layout followed that pack's thread split, so the full search runs (same bytes, slower)
                    else: raise ValueError("container: rebuild hint has the wrong length")
                gq = G is not None and ty in _ggufq_gpu.CBX               # the quantiser re-run on the GPU (Gpu.requant)
                for i0 in range(0, nblk, CHUNK):
                    i1 = min(nblk, i0 + CHUNK)
                    host = lambda a=i0, b=i1: _ref_values(rmm, rinfo, a * wpb, b * wpb).reshape(-1, wpb)
                    if s.get("h16"): ref = _h16(host())
                    elif gq: ref = G.dev_ref(rmm, rinfo, i0 * wpb, i1 * wpb, wpb, host)
                    else: ref = host()
                    qwc = _qw_tile(qwv, s["ne0"], i0 * wpb, i1 * wpb).reshape(-1, wpb) if qwv is not None else None
                    if gq:
                        blk = G.requant(ty, ref, qwc, fzv, gzv, hint=None if hv is None else hv[i0:i1]); G.release()
                    else: blk = GQ.requant(ty, ref, qwc, threads, fzv, gzv) if hv is None else GQ.requant_h(ty, ref, qwc, threads, fzv, gzv, hint=hv[i0:i1])[0]
                    a, b = (int(v) for v in np.searchsorted(bidx, [i0, i1]))
                    if b > a: blk[bidx[a:b] - i0] ^= bx[a:b]
                    f.write(blk.tobytes())
                return
            cbl = s.get("lawp") == 3                                   # a codebook law against its prediction
            nl = GQ.nlaw(ty) if s.get("lawp") and not cbl else 0
            nh = GQ.nhead(ty) if nl else 0
            if cbl:
                nsb = CBLAW[ty][0]
                lmr = _res_unpack(zd_plain, blob(s["law"]), s.get("lc"), np.uint8, nblk * nsb, threads).reshape(nblk, nsb)
                ldr = _res_unpack(zd_plain, blob(s["ld"]), s.get("ldc"), np.uint16, nblk, threads)
            elif nl:
                lw = _res_unpack(zd_plain, blob(s["law"]), s.get("lc"), np.uint16 if s.get("lwide") else np.uint8, nblk * nl, threads)
                lawb = lw.reshape(nl, nblk)
            else:
                lawb = np.frombuffer(zd_plain.decompress(blob(s["law"]), max_output_size=nblk * bs), np.uint8)
                if lawb.size != nblk * sum(sl.stop - sl.start for sl in laws): raise ValueError("container: law bytes have the wrong length")
            cb = bool(s.get("cb")); nsg = CBOOK[ty] if cb else 0
            if cb: sgn = _res_unpack(zd_plain, blob(s["sg"]), s.get("sc"), np.uint8, nblk * nsg, threads).reshape(nblk, nsg)
            res = _res_unpack(zd_plain, blob(s["res"]), s.get("rc"), np.uint16 if s["wide"] else np.uint8, nblk * (nc - nsg), threads)
            if cb: res = res.reshape(nblk, nc - nsg)
            ilv = s.get("ilv"); parts = []; lp = 0
            gdev = G is not None and ty in _ggufq_gpu.DEC and not cb and not cbl and not s.get("cw")   # the GPU does all of this segment
            fused = gdev and bool(nl) and ty in _ggufq_gpu.LAW                 # ... in one kernel a chunk (Gpu.restore)
            for i0 in range(0, nblk, CHUNK):
                i1 = min(nblk, i0 + CHUNK); m = i1 - i0
                blk = np.zeros((m, bs), np.uint8)
                if s.get("h16"): ref = _h16(_ref_values(rmm, rinfo, i0 * wpb, i1 * wpb).reshape(-1, wpb))
                elif G is not None and gdev:                           # made on the GPU from the file's bytes
                    ref = G.dev_ref(rmm, rinfo, i0 * wpb, i1 * wpb, wpb, lambda a=i0, b=i1: _ref_values(rmm, rinfo, a * wpb, b * wpb).reshape(-1, wpb))
                else: ref = _ref_values(rmm, rinfo, i0 * wpb, i1 * wpb).reshape(-1, wpb)
                if cbl:
                    M = _cb_max(ty, ref)
                    zd_ = ldr[i0:i1].astype(np.int32); db = ((_cb_lawpred(ty, M, s["lk"]).astype(np.int32) + ((zd_ >> 1) ^ -(zd_ & 1))) & 0xFFFF).astype(np.uint16)
                    zm = lmr[i0:i1].astype(np.int32); mu = _cb_lawpred(ty, M, s["lk"], db) + ((zm >> 1) ^ -(zm & 1))
                    if mu.size and (int(mu.min()) < 0 or int(mu.max()) > CBLAW[ty][5]): raise ValueError("container: a codebook multiplier out of range")
                    _cb_law_put(ty, blk, db, mu.astype(np.uint8))
                elif nl:
                    zl = lawb[:, i0:i1].astype(np.int32).T
                    dl = (zl >> 1) ^ -(zl & 1)
                    lp_ = s.get("lawp")
                    if fused:
                        kind = 3 if lp_ == 4 and lp_ is not True else 2 if lp_ == 5 and lp_ is not True else 1 if lp_ == 2 else 0
                        fzv = int(s.get("fz", "0"), 16) if kind >= 2 else 0; qwc = None
                        if kind == 3:
                            qwv = imx.get(s.get("name"))
                            if qwv is None or qwv.size != s["ne0"]: raise ValueError("container: no importance weights for %s" % s.get("name"))
                            qwc = _qw_tile(qwv, s["ne0"], i0 * wpb, i1 * wpb).reshape(-1, wpb)
                        G.restore(kind, ty, blk, ref, qwc, fzv, (dl & 0xFFFF).astype(np.uint16), res[i0 * nc:i1 * nc], cq=int(s.get("cq", "0"), 16))
                    else:
                        if s.get("lawp") == 4 and s.get("lawp") is not True:
                            qwv = imx.get(s.get("name"))
                            if qwv is None or qwv.size != s["ne0"]: raise ValueError("container: no importance weights for %s" % s.get("name"))
                            fzv = int(s.get("fz", "0"), 16); qwc = _qw_tile(qwv, s["ne0"], i0 * wpb, i1 * wpb).reshape(-1, wpb)
                            if ty in GQ.W32:
                                sigc = _w32_sig(GQ, rmm, rinfo, s["ne0"], i0, i1, fzv); pr, sm = GQ.lawpred_w32(ty, ref, qwc, sigc, threads, fzv)
                            else: pr, sm = GL.lawpred_w(ty, ref, qwc, threads, fz=fzv)
                        elif s.get("lawp") == 5 and s.get("lawp") is not True: pr, sm = GL.lawpred_fz(ty, ref, threads, fz=int(s.get("fz", "0"), 16))
                        else: pr, sm = GL.lawpred(ty, ref, threads, keep=True, cheap=s.get("lawp") == 2)
                        head = ((pr[:, :nh].astype(np.int32) + dl[:, :nh]) & 0xFFFF).astype(np.uint16)
                        pr = _lawfull(GQ, ty, ref, pr, head, nh, nl, threads, sm)
                        GQ.lawput(ty, blk, ((pr.astype(np.int32) + dl) & 0xFFFF).astype(np.uint16))
                else:
                    for sl in laws:
                        w = sl.stop - sl.start
                        blk[:, sl] = lawb[lp:lp + m * w].reshape(m, w); lp += m * w
                if cb:
                    r = np.empty((m, nc), np.int16); r[:, :nsg] = sgn[i0:i1]; r[:, nsg:] = np.minimum(res[i0:i1].astype(np.int32), 32767)
                    GQ.decode(_cty(ty), blk, ref, r, threads)
                elif fused: pass                                       # Gpu.restore wrote the codes too
                else:
                    if s.get("cw"): GQ.decode_w32(ty, blk, ref, qwc, sigc, GQ.unzig(res[i0 * nc:i1 * nc], threads).reshape(m, nc), threads, fzv)
                    elif G is not None: G.decode_z(ty, blk, ref, res[i0 * nc:i1 * nc], threads, cq=int(s.get("cq", "0"), 16))
                    else: GQ.decode(ty, blk, ref, GQ.unzig(res[i0 * nc:i1 * nc], threads).reshape(m, nc), threads, cq=int(s.get("cq", "0"), 16))
                if G is not None: G.release()
                if ilv: parts.append(blk)
                else: f.write(blk.tobytes())
            if ilv:
                f.write(interleave(np.concatenate(parts), s["ne0"], ilv[0], ilv[1], ilv[2]).tobytes())
    nw = max(1, min(threads, 8)) if threads > 1 else 1
    jobs = ([], [])                                                  # pass 2: dictionary gaps, then the predicted segments -
    for i in need:                                                   # those coded against an external file (0), then the
        x = files[i]                                                 # rest (1)
        if x.get("ext"): continue
        with open(path[i], "r+b") as f:
            for si, s in enumerate(x["segs"]):
                if s["k"] == "z" and s.get("d") == 1:
                    f.seek(int(offs[i][si])); f.write(zd_dict.decompress(blob(s["b"]), max_output_size=s["len"]))
        for si, s in enumerate(x["segs"]):
            if s["k"] == "z" and s.get("d") == 1: mark(i, si)
            elif s["k"] == "tc": jobs[1].append((i, si, s))
            elif s["k"] in ("q", "fx"): jobs[0 if files[s["rf"]].get("ext") else 1].append((i, si, s))
    def job_m(i, si, s, th, dep=None):
        if dep is not None: dep.result()                             # the segment it is predicted from is written
        job(i, si, s, th); mark(i, si)                               # its file handle is closed: the bytes are visible
    for j in jobs[0] + jobs[1]: rmap(j[2]["rf"])                     # maps made here, not raced for in the workers
    if nw == 1 or len(jobs[0]) + len(jobs[1]) < 2:
        for j in jobs[0] + jobs[1]: job_m(*j, threads)
    else:
        # in file order, every file at the same pace: each file's sha256 (_PrefixHash, file order) then follows the
        # writes instead of waiting for an early segment until the end (measured: 25-32 % of a GPU restore was that wait).
        # A long job starting late costs little: its C work goes to the shared pool, where idle cores help.
        big = lambda j: (int(offs[j[0]][j[1]]) / max(1, files[j[0]]["size"]), j[0], j[1])
        k1 = {(j[0], j[1]) for j in jobs[1]}
        chained = not any((j[2]["rf"], j[2]["rs"]) in k1 for j in jobs[1])   # no segment of (1) reads another of (1)
        with _TPE(nw) as ex:                                         # each job hands its C work to the shared pool, so
            fut = {(j[0], j[1]): ex.submit(job_m, *j, threads) for j in sorted(jobs[0], key=big)}   # cores idle at the end help
            if not chained:
                for r in fut.values(): r.result()
            # (1) waits only for its own reference segment, not for all of (0): a job of (1) leaves the queue after every
            # job of (0) has started, so the wait always ends
            rest = [ex.submit(job_m, *j, threads, fut.get((j[2]["rf"], j[2]["rs"])) if chained else None) for j in sorted(jobs[1], key=big)]
            for r in list(fut.values()) + rest: r.result()
    for i in need:                                                   # pass 3: links
        x = files[i]
        if x.get("ext"): continue
        with open(path[i], "r+b") as f:
            for si, s in enumerate(x["segs"]):
                if s["k"] != "link": continue
                src = rmap(s["f"]); a = int(offs[s["f"]][s["s"]])
                f.seek(int(offs[i][si]))
                for c in range(a, a + s["len"], 1 << 26):
                    f.write(src[c:min(a + s["len"], c + (1 << 26))])
        for si, s in enumerate(x["segs"]):
            if s["k"] == "link": mark(i, si)
    for m in mms.values():
        if hasattr(m, "close"): m.close()
    for g in fhs.values(): g.close()
    done = []
    wanted = [i for i in need if files[i]["name"] in want and not files[i].get("ext")]
    digest = {i: hz[i].result() for i in wanted}                     # every segment is written: each hash finishes its tail
    for i in wanted: hz[i].close()
    for i in wanted:
        x = files[i]
        ok = digest[i] == x["sha256"]
        log("  %-40s rebuilt %s" % (x["name"], "EXACT" if ok else "MISMATCH"))
        if not ok:
            for j in wanted:                                         # no file that failed its check may stay under the real name
                if digest[j] != files[j]["sha256"] and os.path.exists(path[j]): os.remove(path[j])
            for j in need:                                           # was it an outside file? say which one
                if files[j].get("ext") and _sha_file(path[j]) != files[j]["sha256"]:
                    raise ValueError("external file %s is not the one this container was packed against" % files[j]["name"])
            raise ValueError("rebuilt %s does not match its sha256" % x["name"])
        done.append(path[i])
    tot = sum(files[i]["size"] for i in wanted)
    log("  rebuilt %d files, %.0f MB in %.1f s (%.0f MB/s)" % (len(wanted), tot / 1e6, time.time() - t0, tot / 1e6 / max(time.time() - t0, 1e-9)))
    for i in need:                                                   # helper files the wanted ones needed
        if files[i]["name"] not in want and not files[i].get("ext"): os.remove(path[i])   # never an external file: it is the reader's own
    cf.close()
    return done


def _first_tensor_offset(x):
    """where the first tensor segment starts: the bytes before it are the header the dictionary is made of"""
    pos = 0
    for s in x["segs"]:
        if not s.get("g"): return pos
        pos += s["len"]
    return pos


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "pack":
        r = pack(sys.argv[3:], sys.argv[2])
        print("total %.1f MB -> %.1f MB = %.2f %%" % (r["total_in"] / 1e6, r["total_out"] / 1e6, 100.0 * r["total_out"] / r["total_in"]))
    elif len(sys.argv) >= 4 and sys.argv[1] == "unpack":
        unpack(sys.argv[2], sys.argv[3], sys.argv[4:] or None)
    else:
        print(__doc__)
