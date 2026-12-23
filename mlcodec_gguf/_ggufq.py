# Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""ctypes wrapper of src_c/ggufq.c (mlcodec-gguf's prediction and code packing), split across threads.
The C library is the only implementation of the prediction, so packing and unpacking agree on every machine."""
import ctypes, os, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .gguf_parse import TYPES

TID = {v[0]: k for k, v in TYPES.items()}
TID["IQ3_S+"] = 121                       # IQ3_S coded the codebook way (rank codes); a coder id, not a GGUF type
CBOOK = ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S+", "IQ1_S", "IQ1_M")
_PREP = threading.Lock()
_here = os.path.dirname(os.path.abspath(__file__))
_lib = None
_info = {}


def _load():
    names = ["ggufq.dll"] if os.name == "nt" else ["libggufq.so", "libggufq.dylib"]
    for d in (os.environ.get("FDL4_LIB_DIR", ""), os.path.join(_here, "_lib"), _here):
        for nm in names:
            p = os.path.join(d, nm)
            if d and os.path.exists(p):
                lib = ctypes.CDLL(p); P = ctypes.c_void_p; I = ctypes.c_int; L = ctypes.c_int64
                lib.gq_info.argtypes = [I, P]; lib.gq_info.restype = I
                lib.gq_encode.argtypes = [I, P, L, P, P]; lib.gq_encode.restype = L
                lib.gq_decode.argtypes = [I, P, L, P, P]; lib.gq_decode.restype = I
                lib.gq_encode_q.argtypes = [I, P, L, P, P, ctypes.c_uint64]; lib.gq_encode_q.restype = L
                lib.gq_decode_q.argtypes = [I, P, L, P, P, ctypes.c_uint64]; lib.gq_decode_q.restype = I
                lib.gq_dequant.argtypes = [I, P, L, P]; lib.gq_dequant.restype = I
                lib.gq_nlaw.argtypes = [I]; lib.gq_nlaw.restype = I
                lib.gq_cb_prepare.argtypes = [I]; lib.gq_cb_prepare.restype = I
                lib.gq_unzig.argtypes = [P, I, L, P]; lib.gq_unzig.restype = I
                lib.gq_zig.argtypes = [P, L, P, P]; lib.gq_zig.restype = I
                lib.gq_lawget.argtypes = [I, P, L, P]; lib.gq_lawget.restype = I
                lib.gq_lawput.argtypes = [I, P, L, P]; lib.gq_lawput.restype = I
                lib.gq_lawpred.argtypes = [I, P, L, P]; lib.gq_lawpred.restype = I
                lib.gq_lawcond.argtypes = [I, P, L, P]; lib.gq_lawcond.restype = I
                lib.gq_lawpred2.argtypes = [I, P, L, P, P]; lib.gq_lawpred2.restype = I
                lib.gq_lawpred_w.argtypes = [I, P, L, P, ctypes.c_uint64, P, P]; lib.gq_lawpred_w.restype = I
                lib.gq_lawpred_fz.argtypes = [I, P, L, ctypes.c_uint64, P, P]; lib.gq_lawpred_fz.restype = I
                lib.gq_simd.argtypes = [I]; lib.gq_simd.restype = I
                U = ctypes.c_uint64
                lib.gq_rowsig.argtypes = [P, L, L, U, P]; lib.gq_rowsig.restype = I
                lib.gq_lawpred_w32.argtypes = [I, P, L, P, P, U, P]; lib.gq_lawpred_w32.restype = I
                lib.gq_encode_w32.argtypes = [I, P, L, P, P, P, U, P]; lib.gq_encode_w32.restype = L
                lib.gq_decode_w32.argtypes = [I, P, L, P, P, P, U, P]; lib.gq_decode_w32.restype = I
                lib.gq_cbx_prepare.argtypes = [I]; lib.gq_cbx_prepare.restype = I
                lib.gq_cbx_tables.argtypes = [I, P, P, P]; lib.gq_cbx_tables.restype = I
                lib.gq_cbx_requant.argtypes = [I, P, L, P, U, U, P]; lib.gq_cbx_requant.restype = I
                lib.gq_cbx_requant_h.argtypes = [I, P, L, P, U, U, P, P, I]; lib.gq_cbx_requant_h.restype = I
                lib.gq_lawcond2.argtypes = [I, P, L, P]; lib.gq_lawcond2.restype = I
                lib.gq_lawcheap2.argtypes = [I, P, L, P, P]; lib.gq_lawcheap2.restype = I
                lib.gq_bf16.argtypes = [P, L, P]; lib.gq_bf16.restype = None
                lib.gq_nhead.argtypes = [I]; lib.gq_nhead.restype = I
                lib.gq_init.argtypes = []; lib.gq_init.restype = None
                lib.gq_init()
                return lib
    raise OSError("mlcodec_gguf: the ggufq library was not found next to the package; reinstall, or run build_lib.py")


def lib():
    global _lib
    if _lib is None: _lib = _load()
    return _lib


def supported(ty):
    return ty in TID and info(ty) is not None


def info(ty):
    """(block bytes, weights per block, integer codes per block) or None"""
    if ty not in _info:
        o = np.zeros(4, np.int32)
        if ty in CBOOK:                                # the candidate table is built once, before any thread uses it
            with _PREP:
                if lib().gq_cb_prepare(TID[ty]): raise MemoryError("ggufq: no memory for the codebook table")
        _info[ty] = None if ty not in TID or lib().gq_info(TID[ty], o.ctypes.data) else (int(o[0]), int(o[1]), int(o[2]))
    return _info[ty]


_POOL = None


def _map(run, parts):
    """run over the parts on the process's one thread pool (a single part runs in the caller's thread)"""
    global _POOL
    if len(parts) == 1: return [run(parts[0])]
    if _POOL is None: _POOL = ThreadPoolExecutor(os.cpu_count() or 1)
    return list(_POOL.map(run, parts))


def zig(r, threads=None):
    """residuals int16 -> (folded uint16 (r << 1) ^ (r >> 15), count of zeros, count of size one, largest folded value), in C on threads"""
    r = np.ascontiguousarray(r, np.int16).reshape(-1); out = np.empty(r.size, np.uint16); L = lib()
    k = max(1, min(threads or os.cpu_count() or 1, r.size // 65536 or 1)); st = -(-r.size // k) if r.size else 1
    cuts = [(i, min(r.size, i + st)) for i in range(0, r.size, st)] or [(0, 0)]; stats = np.zeros((len(cuts), 3), np.uint64)
    def run(j):
        a, b = cuts[j]
        return L.gq_zig(r.ctypes.data + 2 * a, b - a, out.ctypes.data + 2 * a, stats[j].ctypes.data)
    _map(run, list(range(len(cuts))))
    return out, int(stats[:, 0].sum()), int(stats[:, 1].sum()), int(stats[:, 2].max(initial=0))


def simd(mode=-1):
    """the K-quant law search on 8 SIMD lanes (one a sub-block): mode -1 asks, 0 switches it off, 1 on where the
    processor has AVX2 + FMA. Returns the mode in force (1 = lanes). Same bytes either way."""
    return lib().gq_simd(int(mode))


def unzig(z, threads=None):
    """folded residuals uint8 / uint16 -> int16, (z >> 1) ^ -(z & 1), in C on threads"""
    z = np.ascontiguousarray(z); assert z.dtype in (np.uint8, np.uint16)
    out = np.empty(z.size, np.int16); L = lib(); wide = int(z.dtype == np.uint16); zf = z.reshape(-1); step = z.dtype.itemsize
    def run(ab):
        a, b = ab
        return L.gq_unzig(zf.ctypes.data + a * step, wide, b - a, out.ctypes.data + 2 * a)
    k = max(1, min(threads or os.cpu_count() or 1, z.size // 65536 or 1)); st = -(-z.size // k) if z.size else 1
    _map(run, [(i, min(z.size, i + st)) for i in range(0, z.size, st)] or [(0, 0)])
    return out


def bf16(u):
    """bfloat16 bit patterns (uint16) -> float32, in one pass"""
    if not u.flags.c_contiguous: u = np.ascontiguousarray(u)
    out = np.empty(u.size, np.float32); lib().gq_bf16(u.ctypes.data, u.size, out.ctypes.data)
    return out


def _parts(n, threads):
    k = max(1, min(threads or os.cpu_count() or 1, n // 256 or 1))
    step = -(-n // k)
    return [(i, min(n, i + step)) for i in range(0, n, step)]


CQ_TYPES = ("Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1")     # types whose codes can be predicted with the quantiser's own unrounded scale
CQ_TRY = (1 << 63, 1 << 63 | 1 << 62)                  # that arithmetic, without and with the fused x * id + c


def encode(ty, blocks, ref, threads=None, cq=0):
    """blocks uint8 (n, block bytes), ref float32 (n, weights) -> residuals int16 (n, codes), count of zeros.
    cq (CQ_TYPES only): predict the codes as ggml's quantiser computed them where the block's law is reproduced."""
    bs, wpb, nc = info(ty); n = blocks.shape[0]
    blocks = np.ascontiguousarray(blocks, np.uint8); ref = np.ascontiguousarray(ref, np.float32)
    assert blocks.shape == (n, bs) and ref.shape == (n, wpb)
    res = np.empty((n, nc), np.int16); t = TID[ty]; L = lib()
    def run(ab):
        a, b = ab
        if cq: return L.gq_encode_q(t, blocks[a:b].ctypes.data, b - a, ref[a:b].ctypes.data, res[a:b].ctypes.data, int(cq))
        return L.gq_encode(t, blocks[a:b].ctypes.data, b - a, ref[a:b].ctypes.data, res[a:b].ctypes.data)
    zeros = sum(_map(run, _parts(n, threads)))
    return res, int(zeros)


def decode(ty, blocks, ref, res, threads=None, cq=0):
    """blocks uint8 (n, block bytes) holding the law bytes; writes the code bytes in place"""
    bs, wpb, nc = info(ty); n = blocks.shape[0]
    assert blocks.flags.c_contiguous and blocks.dtype == np.uint8 and blocks.shape == (n, bs)
    ref = np.ascontiguousarray(ref, np.float32); res = np.ascontiguousarray(res, np.int16)
    assert ref.shape == (n, wpb) and res.shape == (n, nc)
    t = TID[ty]; L = lib()
    def run(ab):
        a, b = ab
        if cq: return L.gq_decode_q(t, blocks[a:b].ctypes.data, b - a, ref[a:b].ctypes.data, res[a:b].ctypes.data, int(cq))
        return L.gq_decode(t, blocks[a:b].ctypes.data, b - a, ref[a:b].ctypes.data, res[a:b].ctypes.data)
    if any(_map(run, _parts(n, threads))): raise ValueError("container: a quant code that no encoder writes")
    return blocks


def nlaw(ty):
    """how many canonical law integers a block of this type has, 0 if its law is not predicted"""
    return 0 if ty not in TID else int(lib().gq_nlaw(TID[ty]))


def lawget(ty, blocks):
    """blocks uint8 (n, block bytes) -> the law as canonical integers, uint16 (n, nlaw)"""
    nl = nlaw(ty); n = blocks.shape[0]
    blocks = np.ascontiguousarray(blocks, np.uint8)
    out = np.empty((n, nl), np.uint16)
    if lib().gq_lawget(TID[ty], blocks.ctypes.data, n, out.ctypes.data): raise ValueError("no law for %s" % ty)
    return out


def lawput(ty, blocks, v):
    """writes the canonical law integers into the blocks in place (the code bytes are left alone)"""
    nl = nlaw(ty); n = blocks.shape[0]
    assert blocks.flags.c_contiguous and blocks.dtype == np.uint8
    v = np.ascontiguousarray(v, np.uint16); assert v.shape == (n, nl)
    if lib().gq_lawput(TID[ty], blocks.ctypes.data, n, v.ctypes.data): raise ValueError("no law for %s" % ty)
    return blocks


def nhead(ty):
    """how many law integers come before the scales (d, dmin): those are predicted on their own, the scales are
    predicted against whatever d the file itself holds"""
    return 0 if ty not in TID else int(lib().gq_nhead(TID[ty]))


def lawcond(ty, ref, v, threads=None):
    """v: (n, nlaw) uint16 whose first nhead columns are the FILE's own d (and dmin); fills in the scale columns"""
    nl = nlaw(ty); n = ref.shape[0]
    bs, wpb, nc = info(ty)
    ref = np.ascontiguousarray(ref, np.float32); assert ref.shape == (n, wpb)
    v = np.ascontiguousarray(v, np.uint16); assert v.shape == (n, nl)
    t = TID[ty]; L = lib()
    def run(ab):
        a, b = ab
        return L.gq_lawcond(t, ref[a:b].ctypes.data, b - a, v[a:b].ctypes.data)
    if any(_map(run, _parts(n, threads))): raise ValueError("no law for %s" % ty)
    return v


def lawpred(ty, ref, threads=None, keep=False, cheap=False):
    """ref float32 (n, weights) -> the law llama.cpp's own search would write for those values, uint16 (n, nlaw).
    keep=True: -> (law, sm) with sm float32 (n, 32) = the sub-block scales and mins the search found, for lawcond_sm
    (None for a type without sub-blocks): the search is then not run a second time.
    cheap=True (with keep): the law from the STARTING point of each search, one pass a sub-block instead of the search."""
    bs, wpb, nc = info(ty); nl = nlaw(ty); n = ref.shape[0]
    ref = np.ascontiguousarray(ref, np.float32); assert ref.shape == (n, wpb)
    out = np.empty((n, nl), np.uint16); t = TID[ty]; L = lib()
    sm = np.empty((n, 32), np.float32) if keep and nhead(ty) < nl else None
    def run(ab):
        a, b = ab
        if sm is not None: return (L.gq_lawcheap2 if cheap else L.gq_lawpred2)(t, ref[a:b].ctypes.data, b - a, out[a:b].ctypes.data, sm[a:b].ctypes.data)
        return L.gq_lawpred(t, ref[a:b].ctypes.data, b - a, out[a:b].ctypes.data)
    if any(_map(run, _parts(n, threads))): raise ValueError("no law for %s" % ty)
    return (out, sm) if keep else out


# the fused products of the build that made mradermacher's i1 files (found by search on real tensors
# PREDICTION_imxlaw.md): with it the whole law of a block is reproduced for 99.99 % (Q4_K, Q5_K) and 100.000 % (Q6_K, Q3_K)
# of 32 768 blocks a type, and for 100.000 % of 262 144 IQ4_NL / 32 768 IQ4_XS blocks. Sites 0-7, 9-11, 14, 15, 17-32,
# 48-52, 55, 58-60 of src_c/ggufq.c; and sites 33-35 of the plain search: on a STATIC file of the same uploader (no matrix)
# the whole law of a block goes from 93.4 / 69.6 / 99.8 % (Q4_K / Q5_K / Q6_K) to 100.000 % of 32 768 blocks a type.
FZ_GCC = 0x3c9f000ffffeceff
# a second build, one site apart (site 2, sum_x of the first loop, not fused): reproduces bartowski's Q4_K / Q5_K laws for
# 100.000 % of 32 768 blocks a type (his files with FZ_GCC: 99.15 %; mradermacher's with this one: 99.29 %). Q6_K and Q3_K:
# 100.000 % for both uploaders with either mask.
FZ_GCC_B = 0x3c9f000ffffecefb
FZ_TRY = (0, FZ_GCC, FZ_GCC_B)            # the builds the packer tries on a tensor's first chunk


W32 = ("Q4_0", "Q5_0", "Q4_1", "Q5_1")     # 32-weight types whose importance-matrix search also gives the codes


def rowsig(ref_rows, fz=0):
    """sigma2 of each row (float32 (rows, columns)) as ggml's matrix search of the W32 types uses it: sum(x^2) / columns"""
    r = np.ascontiguousarray(ref_rows, np.float32); out = np.empty(r.shape[0], np.float32)
    lib().gq_rowsig(r.ctypes.data, r.shape[0], r.shape[1], int(fz), out.ctypes.data)
    return out


def lawpred_w32(ty, ref, qw, sig, threads=None, fz=0):
    """the law of W32 blocks as ggml's matrix search writes it: ref (n, 32), qw (n, 32) or None, sig float32 (n,) = sigma2
    of the row each block lies in. -> (law uint16 (n, nlaw), None)"""
    n = ref.shape[0]; ref = np.ascontiguousarray(ref, np.float32); sig = np.ascontiguousarray(sig, np.float32); assert ref.shape == (n, 32) and sig.shape == (n,)
    if qw is not None: qw = np.ascontiguousarray(qw, np.float32); assert qw.shape == (n, 32)
    out = np.empty((n, nlaw(ty)), np.uint16); t = TID[ty]; L = lib()
    def run(ab):
        a, b = ab
        return L.gq_lawpred_w32(t, ref[a:b].ctypes.data, b - a, qw[a:b].ctypes.data if qw is not None else None, sig[a:b].ctypes.data, int(fz), out[a:b].ctypes.data)
    if any(_map(run, _parts(n, threads))): raise ValueError("no importance-matrix law for %s" % ty)
    return out, None


def encode_w32(ty, blocks, ref, qw, sig, threads=None, fz=0):
    """residuals of W32 codes against the integers of ggml's matrix search (where it reproduces the block's law) -> (res, zeros)"""
    n = blocks.shape[0]; blocks = np.ascontiguousarray(blocks, np.uint8); ref = np.ascontiguousarray(ref, np.float32); sig = np.ascontiguousarray(sig, np.float32)
    if qw is not None: qw = np.ascontiguousarray(qw, np.float32)
    res = np.empty((n, 32), np.int16); t = TID[ty]; L = lib()
    def run(ab):
        a, b = ab
        return L.gq_encode_w32(t, blocks[a:b].ctypes.data, b - a, ref[a:b].ctypes.data, qw[a:b].ctypes.data if qw is not None else None, sig[a:b].ctypes.data, int(fz), res[a:b].ctypes.data)
    z = _map(run, _parts(n, threads))
    if any(v < 0 for v in z): raise ValueError("no importance-matrix codes for %s" % ty)
    return res, int(sum(z))


def decode_w32(ty, blocks, ref, qw, sig, res, threads=None, fz=0):
    n = blocks.shape[0]; assert blocks.flags.c_contiguous and blocks.dtype == np.uint8
    ref = np.ascontiguousarray(ref, np.float32); sig = np.ascontiguousarray(sig, np.float32); res = np.ascontiguousarray(res, np.int16)
    if qw is not None: qw = np.ascontiguousarray(qw, np.float32)
    t = TID[ty]; L = lib()
    def run(ab):
        a, b = ab
        return L.gq_decode_w32(t, blocks[a:b].ctypes.data, b - a, ref[a:b].ctypes.data, qw[a:b].ctypes.data if qw is not None else None, sig[a:b].ctypes.data, int(fz), res[a:b].ctypes.data)
    if any(_map(run, _parts(n, threads))): raise ValueError("no importance-matrix codes for %s" % ty)
    return blocks


CBX = ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_NL", "IQ4_XS")   # types whose ggml quantiser is ported whole (gq_cbx_requant)
CBX_STATIC = ("IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS")      # those llama-quantize also makes without an importance matrix
GZ_ALL = 0x7ff51fff                                        # the products of those routines as the fused build found on real files has them
                                                           # (sites 0-12 the IQ2 / IQ3 routines, 16-30 the IQ1 ones; src_c/ggufq.c)
CBX_TRY = ((FZ_GCC, GZ_ALL), (FZ_GCC_B, GZ_ALL), (0, 0))   # (shared sites, own sites) the packer tries on a tensor
_cbx_ready = set()


HINT = {"IQ2_XXS": 8, "IQ2_XS": 16, "IQ2_S": 16, "IQ3_XXS": 8, "IQ3_S": 8}      # types with a rebuild hint -> sub-blocks a block
                                                                                  # (256 / sb of the C table CX: the stride gq_cbx_requant_h reads the hint by)
HINT_OLD = {"IQ3_S": 16}   # packs before the fix stored IQ3_S hints as 16 a block, laid out by the pack's own thread split: not readable, dropped


def requant_h(ty, ref, qw=None, threads=None, fz=0, gz=0, hint=None):
    """requant() for a type in HINT, with the rebuild hint: hint None runs the whole search and returns
    (blocks, hint int8 (n, sub-blocks)); a hint given evaluates only the recorded scale candidate of each sub-block and
    returns (blocks, hint). Same bytes as requant() when the hint was recorded on the same input and build."""
    bs, wpb = info(ty)[:2]; n = ref.shape[0]; t = TID[ty]; L = lib(); nsb = HINT[ty]
    ref = np.ascontiguousarray(ref, np.float32); assert ref.shape == (n, wpb)
    if qw is not None: qw = np.ascontiguousarray(qw, np.float32); assert qw.shape == (n, wpb)
    mode = 1 if hint is None else 2
    hint = np.empty((n, nsb), np.int8) if hint is None else np.ascontiguousarray(hint, np.int8)
    assert hint.shape == (n, nsb)
    if ty not in _cbx_ready:
        with _PREP:
            if L.gq_cbx_prepare(t): raise MemoryError("ggufq: no memory for the quantiser tables of %s" % ty)
            _cbx_ready.add(ty)
    out = np.empty((n, bs), np.uint8)
    def run(ab):
        a, b = ab
        return L.gq_cbx_requant_h(t, ref[a:b].ctypes.data, b - a, qw[a:b].ctypes.data if qw is not None else None, int(fz), int(gz), out[a:b].ctypes.data, hint[a:b].ctypes.data, mode)
    if any(_map(run, _parts(n, threads))): raise ValueError("no exact re-quantisation with a hint for %s" % ty)
    return out, hint


def cbx_tables(ty):
    """the quantiser tables of a codebook type (prepared here once), as numpy copies: g, map, nb, nq, qpos, nmax - for
    the GPU's copy (mlcodec_gguf/_ggufq_gpu.py)"""
    import ctypes
    t = TID[ty]; L = lib()
    if ty not in _cbx_ready:
        with _PREP:
            if L.gq_cbx_prepare(t): raise MemoryError("ggufq: no memory for the quantiser tables of %s" % ty)
            _cbx_ready.add(ty)
    p = (ctypes.c_void_p * 5)(); n = (ctypes.c_int64 * 5)(); nm = ctypes.c_int()
    if L.gq_cbx_tables(t, p, n, ctypes.byref(nm)): raise ValueError("no quantiser tables for %s" % ty)
    out = []
    for k, dt in enumerate((np.int8, np.int32, np.uint16, np.int8, np.uint32)):
        it = np.dtype(dt).itemsize
        out.append(np.frombuffer(ctypes.string_at(p[k], n[k] * it), dt).copy() if n[k] else np.zeros(1, dt))
    return out + [nm.value]


def requant(ty, ref, qw=None, threads=None, fz=0, gz=0):
    """the block bytes ggml's quantiser writes for a codebook type in CBX: ref float32 (n, 256) = the weights the
    quantiser read, qw float32 (n, 256) = the importance of each weight's column, or None = quantised without a
    matrix (CBX_STATIC only). fz / gz: which products the quantiser's build fused (src_c/ggufq.c). -> uint8 (n, block
    bytes). Each block depends on its own weights only (256, or 32 for IQ4_NL), so the split among threads cannot change
    the result."""
    bs, wpb = info(ty)[:2]; n = ref.shape[0]; t = TID[ty]; L = lib()
    ref = np.ascontiguousarray(ref, np.float32); assert ref.shape == (n, wpb)
    if qw is not None: qw = np.ascontiguousarray(qw, np.float32); assert qw.shape == (n, wpb)
    if ty not in _cbx_ready:
        with _PREP:
            if L.gq_cbx_prepare(t): raise MemoryError("ggufq: no memory for the quantiser tables of %s" % ty)
            _cbx_ready.add(ty)
    out = np.empty((n, bs), np.uint8)
    def run(ab):
        a, b = ab
        return L.gq_cbx_requant(t, ref[a:b].ctypes.data, b - a, qw[a:b].ctypes.data if qw is not None else None, int(fz), int(gz), out[a:b].ctypes.data)
    if any(_map(run, _parts(n, threads))): raise ValueError("no exact re-quantisation for %s" % ty)
    return out


FZ_PLAIN = ("Q4_K", "Q5_K", "Q6_K", "Q2_K", "IQ4_NL", "IQ4_XS")   # types whose plain search has a fused form (gq_lawpred_fz)


def lawpred_fz(ty, ref, threads=None, fz=0):
    """the plain search (no importance matrix) as a build with fused products computes it; -> (law, sm) as lawpred(keep=True)"""
    bs, wpb, nc = info(ty); nl = nlaw(ty); n = ref.shape[0]
    if not nl: raise ValueError("no law for %s" % ty)               # never an empty array for the C side to write into
    ref = np.ascontiguousarray(ref, np.float32); assert ref.shape == (n, wpb) and ty in FZ_PLAIN
    out = np.empty((n, nl), np.uint16); sm = np.empty((n, 32), np.float32); t = TID[ty]; L = lib()
    def run(ab):
        a, b = ab
        return L.gq_lawpred_fz(t, ref[a:b].ctypes.data, b - a, int(fz), out[a:b].ctypes.data, sm[a:b].ctypes.data)
    if any(_map(run, _parts(n, threads))): raise ValueError("no fused plain law for %s" % ty)
    return out, (sm if nhead(ty) < nl else None)


def lawpred_w(ty, ref, qw=None, threads=None, fz=0):
    """the law the IMPORTANCE-MATRIX path of ggml's quantiser would write (Q4_K, Q5_K, Q6_K): ref float32 (n, 256),
    qw float32 (n, 256) = the importance of each weight's column, or None = all equal. -> (law uint16 (n, nlaw),
    sm float32 (n, 32)) as lawpred(keep=True). fz: which products the quantiser's build fused, a bit mask of the sites
    listed in src_c/ggufq.c (0 = none; FZ_GCC = the set found on real files). Every fused operation is written out in the
    C source, so the result does not depend on the compiler of this library."""
    bs, wpb, nc = info(ty); nl = nlaw(ty); n = ref.shape[0]
    if not nl: raise ValueError("no law for %s" % ty)               # never an empty array for the C side to write into
    ref = np.ascontiguousarray(ref, np.float32); assert ref.shape == (n, wpb)
    if qw is not None: qw = np.ascontiguousarray(qw, np.float32); assert qw.shape == (n, wpb)
    out = np.empty((n, nl), np.uint16); sm = np.empty((n, 32), np.float32); t = TID[ty]; L = lib()
    def run(ab):
        a, b = ab
        return L.gq_lawpred_w(t, ref[a:b].ctypes.data, b - a, qw[a:b].ctypes.data if qw is not None else None, int(fz), out[a:b].ctypes.data, sm[a:b].ctypes.data)
    if any(_map(run, _parts(n, threads))): raise ValueError("no importance-matrix law for %s" % ty)
    return out, sm


def lawcond_sm(ty, sm, v, threads=None):
    """as lawcond, from the search results lawpred(keep=True) returned for the same blocks"""
    nl = nlaw(ty); n = sm.shape[0]
    sm = np.ascontiguousarray(sm, np.float32); assert sm.shape == (n, 32)
    v = np.ascontiguousarray(v, np.uint16); assert v.shape == (n, nl)
    t = TID[ty]; L = lib()
    def run(ab):
        a, b = ab
        return L.gq_lawcond2(t, sm[a:b].ctypes.data, b - a, v[a:b].ctypes.data)
    if any(_map(run, _parts(n, threads))): raise ValueError("no law for %s" % ty)
    return v


def dequant(ty, blocks, threads=None):
    bs, wpb, nc = info(ty); n = blocks.shape[0]
    blocks = np.ascontiguousarray(blocks, np.uint8); out = np.empty((n, wpb), np.float32); t = TID[ty]; L = lib()
    def run(ab):
        a, b = ab
        return L.gq_dequant(t, blocks[a:b].ctypes.data, b - a, out[a:b].ctypes.data)
    _map(run, _parts(n, threads))
    return out
