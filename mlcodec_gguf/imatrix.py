# Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""Reader of llama.cpp importance-matrix files, both formats:

legacy binary (`imatrix.dat`, older `*.imatrix`): int32 entries; for each: int32 name length, name, int32 calls,
int32 values, float32 sums of squared activations. The quantiser uses sum / calls.

GGUF (`*.imatrix.gguf`, `*-imatrix.gguf`, llama.cpp's default since 2025; every matrix file of the repositories
surveyed on 2026-12-03 is one): for each tensor two F32 tensors, `<name>.in_sum2` (sums of squared activations) and
`<name>.counts` (how many activations each sum holds; one number, or one for each slice of the sums). The quantiser
uses sum / count, or 1 where the count is not positive (llama.cpp tools/quantize/quantize.cpp, load_imatrix).

Either way the result is one number for each input column of the tensor (ggml-quants.c, quantize_row_*_impl). The
mlcodec-gguf keeps the file inside the container and re-runs ggml's importance-matrix search with these weights
(`gguf_repo.pack(..., imatrix=path)`)."""
import struct
import numpy as np


def _parse_gguf(b):
    from .gguf_parse import parse as gparse, Malformed
    try: g = gparse(b)
    except Malformed: return None
    sums = {}; counts = {}
    for name, ty, n, off, nb, ne0 in g["tensors"]:
        if name.endswith(".in_sum2"): sums[name[:-8]] = (ty, n, off)
        elif name.endswith(".counts"): counts[name[:-7]] = (ty, n, off)
    out = {}
    for name, (ty, n, off) in sums.items():
        if name not in counts or ty != "F32" or counts[name][0] != "F32": return None      # llama.cpp refuses such a file
        cn = counts[name][1]
        if n == 0 or cn == 0 or n % cn: continue
        s = np.frombuffer(b, "<f4", n, off); c = np.frombuffer(b, "<f4", cn, counts[name][2]).astype(np.float64)
        with np.errstate(invalid="ignore", over="ignore"):
            c = (np.sign(c) * np.floor(np.abs(c) + 0.5)).astype(np.int64).astype(np.float32)                 # std::lround, then (float)
        v = np.ones(n, np.float32); ne0 = n // cn
        for j in range(cn):
            if c[j] > 0: v[j * ne0:(j + 1) * ne0] = s[j * ne0:(j + 1) * ne0] / c[j]                           # the quantiser's own division, in float32
        out[name] = v
    return out or None


def smoothed(b):
    """the same GGUF matrix file with 1 added to every sum and to every positive count, so that its plain reading gives
    (sum + 1) / (count + 1): the values unsloth's quants are made with (found 2026-12-22 on Qwen3.5-0.8B: 0 of 7.6 M
    blocks missed, 77,646 with sum / count). None for the legacy format or a file parse() refuses"""
    if bytes(b[:4]) != b"GGUF" or _parse_gguf(b) is None: return None
    from .gguf_parse import parse as gparse
    T = {t[0]: t for t in gparse(b)["tensors"]}; out = bytearray(b)
    for name, t in T.items():
        if not name.endswith(".in_sum2"): continue
        ct = T.get(name[:-8] + ".counts")
        if ct is None or t[2] == 0 or ct[2] == 0 or t[2] % ct[2]: continue      # the entries _parse_gguf skips
        s = np.frombuffer(b, "<f4", t[2], t[3]).reshape(ct[2], -1); c = np.frombuffer(b, "<f4", ct[2], ct[3])
        on = c > 0                                                   # no activations seen: the value stays 1
        s2 = np.where(on[:, None], s + np.float32(1), s).astype("<f4"); c2 = np.where(on, np.floor(c + np.float32(0.5)) + np.float32(1), c).astype("<f4")
        out[t[3]:t[3] + 4 * t[2]] = s2.tobytes(); out[ct[3]:ct[3] + 4 * ct[2]] = c2.tobytes()
    return bytes(out)


def parse(b):
    """bytes -> {tensor name: float32 array, one importance value a column}; None when the bytes are not such a file"""
    if bytes(b[:4]) == b"GGUF": return _parse_gguf(b)
    try:
        n = struct.unpack_from("<i", b, 0)[0]; o = 4
        if not 0 < n < 1 << 20: return None
        out = {}
        for _ in range(n):
            ln = struct.unpack_from("<i", b, o)[0]; o += 4
            if not 0 < ln < 4096 or o + ln > len(b): return None
            name = bytes(b[o:o + ln]).decode("utf-8"); o += ln
            ncall, nval = struct.unpack_from("<ii", b, o); o += 8
            if nval < 0 or o + 4 * nval > len(b): return None
            v = np.frombuffer(b, "<f4", nval, o).astype(np.float32); o += 4 * nval
            out[name] = v / np.float32(ncall) if ncall > 0 else v       # the quantiser's own division, in float32
        return out
    except (struct.error, UnicodeDecodeError):
        return None
