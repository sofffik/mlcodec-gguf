# Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""Strict GGUF reader for untrusted files: every length, count and offset is bounds-checked before it is used, and a
file that breaks any rule raises Malformed instead of being read out of range. Returns only what the repo mode needs:
the tensor directory (name, type, element count, absolute data offset, byte length) and where the data section starts.
No numpy views escape; nothing is allocated from a size read out of the file before that size is checked against the
bytes that actually remain. Spec: ggml docs/gguf.md (versions 2 and 3, little-endian)."""
import struct

# ggml type id -> (name, weights per block, bytes per block); snapshot of ggml's table (gguf-py GGML_QUANT_SIZES)
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
         7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 40), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
         12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
         16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
         20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
         24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
         29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 31: ("Q4_0_4_4", 32, 18), 32: ("Q4_0_4_8", 32, 18),
         33: ("Q4_0_8_8", 32, 18), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 36: ("IQ4_NL_4_4", 32, 18),
         37: ("IQ4_NL_4_8", 32, 18), 38: ("IQ4_NL_8_8", 32, 18),
         39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18),
         142: ("PQ2_0", 128, 34), 143: ("PTQ1_0", 128, 28)}      # 142, 143: the PrismML fork's ternary packings (PrismML-Eng/llama.cpp)
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}   # value type -> bytes
STRING, ARRAY = 8, 9
MAX_TENSORS = 1 << 20; MAX_KV = 1 << 20; MAX_DIMS = 4; MAX_NAME = 1 << 16; MAX_DEPTH = 4


class Malformed(ValueError):
    pass


class _Cur:
    def __init__(self, buf):
        self.b = buf; self.n = len(buf); self.p = 0

    def take(self, k, what):
        if k < 0 or k > self.n - self.p:
            raise Malformed("%s: needs %d bytes at %d, file has %d" % (what, k, self.p, self.n))
        p = self.p; self.p += k; return p

    def u(self, fmt, what):
        p = self.take(struct.calcsize(fmt), what); return struct.unpack_from(fmt, self.b, p)[0]

    def string(self, what, limit=None):
        k = self.u("<Q", what + " length")
        if limit is not None and k > limit: raise Malformed("%s: length %d over limit %d" % (what, k, limit))
        p = self.take(k, what)
        return bytes(self.b[p:p + k])

    def skip_value(self, vt, what, depth=0):
        if vt in SCALAR: self.take(SCALAR[vt], what); return
        if vt == STRING: k = self.u("<Q", what); self.take(k, what); return
        if vt == ARRAY:
            if depth >= MAX_DEPTH: raise Malformed("%s: arrays nested deeper than %d" % (what, MAX_DEPTH))
            et = self.u("<I", what + " element type"); cnt = self.u("<Q", what + " count")
            if et in SCALAR:
                if cnt > (self.n - self.p) // SCALAR[et]: raise Malformed("%s: %d elements do not fit" % (what, cnt))
                self.take(cnt * SCALAR[et], what); return
            if et not in (STRING, ARRAY): raise Malformed("%s: unknown element type %d" % (what, et))
            if cnt > (self.n - self.p) // 8: raise Malformed("%s: %d elements do not fit" % (what, cnt))
            for _ in range(cnt): self.skip_value(et, what, depth + 1)
            return
        raise Malformed("%s: unknown value type %d" % (what, vt))


def parse(buf):
    """buf: bytes / mmap / memoryview of a whole file. -> dict(version, alignment, data_start, tensors=[(name, type,
    n_elements, abs_offset, n_bytes)] sorted by offset). Raises Malformed on any violation."""
    c = _Cur(buf)
    if c.n < 24 or bytes(buf[0:4]) != b"GGUF": raise Malformed("no GGUF magic")
    c.p = 4
    ver = c.u("<I", "version")
    if ver not in (2, 3): raise Malformed("unsupported version %d" % ver)
    nt = c.u("<Q", "tensor count"); nkv = c.u("<Q", "kv count")
    if nt > MAX_TENSORS or nkv > MAX_KV: raise Malformed("counts too large: %d tensors, %d kv" % (nt, nkv))
    align = 32
    for i in range(nkv):
        key = c.string("kv key %d" % i, MAX_NAME); vt = c.u("<I", "kv type %d" % i)
        if key == b"general.alignment":
            if vt != 4: raise Malformed("general.alignment has type %d, not u32" % vt)
            align = c.u("<I", "alignment")
            if align == 0 or align & (align - 1) or align > 1 << 16: raise Malformed("bad alignment %d" % align)
        else:
            c.skip_value(vt, "kv value %r" % key[:40])
    infos = []; names = set()
    for i in range(nt):
        name = c.string("tensor name %d" % i, MAX_NAME)
        if name in names: raise Malformed("duplicate tensor name %r" % name[:40])
        names.add(name)
        nd = c.u("<I", "n_dims")
        if not 1 <= nd <= MAX_DIMS: raise Malformed("tensor %r: %d dims" % (name[:40], nd))
        dims = [c.u("<Q", "dim") for _ in range(nd)]
        ty = c.u("<I", "type"); off = c.u("<Q", "offset")
        n = 1
        for d in dims:
            if d == 0 or d > 1 << 40: raise Malformed("tensor %r: dim %d" % (name[:40], d))
            n *= d
            if n > 1 << 50: raise Malformed("tensor %r: too many elements" % name[:40])
        if off % align: raise Malformed("tensor %r: offset %d not aligned to %d" % (name[:40], off, align))
        if ty in TYPES:
            tn, bw, bb = TYPES[ty]
            if dims[0] % bw: raise Malformed("tensor %r: row of %d not a multiple of block %d" % (name[:40], dims[0], bw))
            nb = n // bw * bb
        else:                       # a type this table does not know (a fork's own quant): its length is bounded below
            if ty > 1 << 16: raise Malformed("tensor %r: type id %d" % (name[:40], ty))
            tn = "T%d" % ty; nb = None
        infos.append((name.decode("utf-8", "replace"), tn, n, off, nb, dims[0]))
    data_start = -(-c.p // align) * align
    if data_start > c.n: raise Malformed("data section starts past the end of the file")
    infos.sort(key=lambda x: x[3])
    for i, t in enumerate(infos):   # unknown type: it runs to the next tensor's data, the last one to the end of the file
        if t[4] is None:
            nxt = data_start + infos[i + 1][3] if i + 1 < len(infos) else c.n
            infos[i] = t[:4] + (nxt - (data_start + t[3]),) + t[5:]
    out = []; end = data_start
    for name, tn, n, off, nb, ne0 in infos:
        a = data_start + off
        if a < end or nb < 0: raise Malformed("tensor %r overlaps the previous one" % name[:40])
        if nb > c.n - a: raise Malformed("tensor %r runs past the end of the file" % name[:40])
        out.append((name, tn, n, a, nb, ne0)); end = a + nb
    return {"version": ver, "alignment": align, "data_start": data_start, "tensors": out}
