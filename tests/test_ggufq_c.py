"""Direct test: python tests/test_ggufq_c.py. The C hot path of the GGUF repo mode (src_c/ggufq.c):
1. its dequantisation equals gguf-py's for every supported type (law and code layout both right), on random blocks
   with sane scales (skipped without the optional gguf package);
2. encode -> decode rebuilds random blocks byte for byte (law bytes kept, code bytes rebuilt), also with garbage laws;
3. a reference equal to the block's own values gives residual 0 almost everywhere (the prediction is the inverse of
   the law), the property the repo mode lives on."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mlcodec_gguf import _ggufq as C
from mlcodec_gguf import gguf_repo as G

rng = np.random.default_rng(3); FAILS = []
def check(name, ok):
    print("[%s] %s" % ("PASS" if ok else "FAIL", name)); ok or FAILS.append(name)

TYPES = ["Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "IQ4_NL", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "IQ3_S"]
F16 = lambda v, n: np.frombuffer(np.float16([v] * n).tobytes(), np.uint8).reshape(n, 2)

def sane(ty, n):
    """random blocks whose fp16 scale fields hold small finite numbers"""
    bs, wpb, laws, cs, _ = G.BLOCK[ty]; b = rng.integers(0, 256, (n, bs), dtype=np.uint8)
    pos = {"Q8_0": [0], "Q4_0": [0], "IQ4_NL": [0], "Q5_0": [0], "Q4_1": [0, 2], "Q5_1": [0, 2], "Q2_K": [80, 82],
           "Q3_K": [108], "Q4_K": [0, 2], "Q5_K": [0, 2], "Q6_K": [208], "IQ4_XS": [0], "IQ3_S": [0]}[ty]
    for p in pos: b[:, p:p + 2] = F16(0.01, n)
    return b

try:
    import gguf  # noqa
    have_gguf = True
except ImportError:
    have_gguf = False
    print("SKIP dequant comparison: gguf package not installed")

for ty in TYPES:
    bs, wpb, nc = C.info(ty); n = 512
    b = sane(ty, n)
    v = C.dequant(ty, b)
    if have_gguf:
        g = G._dequant(b, ty)
        check("C dequant == gguf dequant %s" % ty, np.allclose(v, g, rtol=1e-5, atol=1e-7))
    # 3. own values as reference -> residual 0
    res, zeros = C.encode(ty, b, v)
    if ty == "IQ3_S":
        ident = np.ones(res.shape, bool)
    else:                                   # a weight whose step is 0 decodes the same for every code: not identifiable
        bs_, wpb_, laws_, cs_, _ = G.BLOCK[ty]
        z = b.copy(); z[:, cs_] = G.code_bytes(np.zeros((n, wpb_), np.int16), ty)
        o = b.copy(); o[:, cs_] = G.code_bytes(np.ones((n, wpb_), np.int16), ty)
        ident = C.dequant(ty, z) != C.dequant(ty, o)
    rate = float((res[ident] == 0).mean())
    check("own values predict own codes %s (%.3f %% of identifiable codes exact, %.1f %% identifiable)" % (ty, 100 * rate, 100 * ident.mean()), rate >= 0.999)
    # 2. round trip with a noisy reference and with garbage laws
    for label, blocks, ref in (("noisy ref", b, v + rng.standard_normal(v.shape).astype(np.float32) * 0.003),
                               ("garbage law", rng.integers(0, 256, (n, bs), dtype=np.uint8), rng.standard_normal((n, wpb)).astype(np.float32))):
        res, _ = C.encode(ty, blocks, ref)
        out = np.zeros_like(blocks)
        for s in G.BLOCK[ty][2]: out[:, s] = blocks[:, s]
        C.decode(ty, out, ref, res)
        check("encode -> decode byte-identical %s, %s" % (ty, label), np.array_equal(out, blocks))
# ---- codebook types (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, and IQ3_S coded the same way under the coder name "IQ3_S+"):
# sign codes + one rank code a group. Any block bytes must come back; the law (scale, sub-block multipliers) is given.
CB = {"IQ2_XXS": [0, 1] + [9 + 8 * i for i in range(8)], "IQ2_XS": [0, 1] + list(range(66, 74)), "IQ2_S": [0, 1] + list(range(74, 82)),
      "IQ3_XXS": [0, 1] + [69 + 4 * i for i in range(8)], "IQ3_S+": [0, 1] + list(range(106, 110)),
      "IQ1_S": [0, 1] + [35 + 2 * i for i in range(8)], "IQ1_M": list(range(48, 56))}      # the 1-bit types: shift codes instead of sign codes
for cty, lawpos in CB.items():
    ty = cty.rstrip("+"); bs, wpb, nc = C.info(cty); n = 512; nsg = G.CBOOK[ty]
    b = rng.integers(0, 256, (n, bs), dtype=np.uint8); b[:, 0:2] = F16(0.01, n)
    if ty == "IQ1_M":                                    # its fp16 scale is the top nibbles of the four scale words
        sw = np.ascontiguousarray(b[:, 48:56]).view(np.uint16); bits = int(np.float16(0.01).view(np.uint16))
        for i in range(4): sw[:, i] = (sw[:, i] & 0x0FFF) | (((bits >> (4 * i)) & 15) << 12)
        b[:, 48:56] = sw.view(np.uint8).reshape(n, 8)
    v = C.dequant(cty, b)
    if have_gguf: check("C dequant == gguf dequant %s (codebook coder)" % cty, np.array_equal(v, G._dequant(b, ty)))
    res, zeros = C.encode(cty, b, v)
    check("own values give code 0 everywhere %s" % cty, res.shape == (n, nc) and not res.any() and zeros == res.size)
    def back(blocks, ref, res):
        out = np.zeros_like(blocks); law = blocks[:, lawpos].copy()
        if ty in G.LAWMASK: law[:, 2:] &= G.LAWMASK[ty]  # what the container keeps: only the law bits of the shared byte
        out[:, lawpos] = law; C.decode(cty, out, ref, res); return out
    wild = rng.standard_normal((n, wpb)).astype(np.float32); wild[::7, ::5] = np.nan; wild[1::7, ::3] = np.inf; wild[2::7] = 0.0; wild[3::7] *= 1e30
    gl = rng.integers(0, 256, (n, bs), dtype=np.uint8)
    for label, blocks, ref in (("noisy ref", b, v * (1 + 0.2 * rng.standard_normal(v.shape).astype(np.float32))), ("unrelated ref", b, rng.standard_normal((n, wpb)).astype(np.float32)),
                               ("garbage law", gl, rng.standard_normal((n, wpb)).astype(np.float32)), ("nan / inf / zero / huge ref", gl, wild)):
        res, _ = C.encode(cty, blocks, ref)
        check("encode -> decode byte-identical %s, %s" % (cty, label), np.array_equal(back(blocks, ref, res), blocks) and res.min() >= 0)
        if label == "noisy ref":
            rk = res[:, nsg:]; check("a near reference gives small ranks %s (rank 0: %.1f %%, sign codes 0: %.1f %%)" % (cty, 100 * (rk == 0).mean(), 100 * (res[:, :nsg] == 0).mean()), (rk == 0).mean() > 0.4 and (res[:, :nsg] == 0).mean() > (0.55 if ty.startswith("IQ1") else 0.95))
    res, _ = C.encode(cty, b, v)
    for label, col, val in (("sign code 2", 0, 2), ("rank code past the codebook", nc - 1, 30000), ("negative code", nc - 1, -1)):
        bad = res.copy(); bad[5, col] = val
        try: back(b, v, bad); ok = False
        except ValueError: ok = True
        check("decode refuses a %s %s" % (label, cty), ok)
    one = C.encode(cty, b, v, threads=1)[0]; many = C.encode(cty, b, v, threads=4)[0]
    check("threads do not change the codes %s" % cty, np.array_equal(one, many))
# ---- codes predicted the quantiser's own way (its unrounded scale; optionally the fused x * id + c): any block must still
# come back, and blocks made by an independent quantiser (gguf-py) from the same values must give code 0 everywhere
for ty in C.CQ_TYPES:
    bs, wpb, nc = C.info(ty); n = 2048; lawn = 4 if ty.endswith("_1") else 2
    wv = (rng.standard_normal((n, wpb)) * rng.uniform(0.002, 0.2, (n, 1))).astype(np.float32); wv[0] = 0.0; wv[1] = 1e-9; wv[2] = 3e4
    wild = wv.copy(); wild[::9, ::5] = np.nan; wild[1::9, ::3] = np.inf
    garb = rng.integers(0, 256, (n, bs), dtype=np.uint8)
    ok = True
    for cq in (0,) + C.CQ_TRY:
        for blocks, ref in ((garb, wv), (garb, wild)):
            res, _ = C.encode(ty, blocks, ref, cq=cq); out = np.zeros_like(blocks); out[:, :lawn] = blocks[:, :lawn]; C.decode(ty, out, ref, res, cq=cq)
            ok &= bool(np.array_equal(out, blocks))
    check("encode -> decode byte-identical with the quantiser's own rounding %s (garbage blocks, nan / inf reference)" % ty, ok)
    if have_gguf:
        from gguf import quants as _Q
        from gguf.constants import GGMLQuantizationType as _T
        made = np.ascontiguousarray(_Q.quantize(wv, _T[ty])).reshape(n, bs)
        z0 = C.encode(ty, made, wv)[1]; z1 = max(C.encode(ty, made, wv, cq=c)[1] for c in C.CQ_TRY)
        check("codes of gguf-py's own %s quantisation exact with the quantiser's rounding (%.3f %% -> %.3f %%)" % (ty, 100.0 * z0 / (n * nc), 100.0 * z1 / (n * nc)), z1 >= z0 and z1 >= 0.999 * n * nc)
# the law prediction with the search results kept (one search a block) must give the law of the two-pass path, bit for bit
for ty in ("Q4_K", "Q5_K", "Q2_K", "Q6_K", "Q3_K", "Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1"):
    if not C.supported(ty) or not C.nlaw(ty): continue
    bs, wpb, nc = C.info(ty); n = 6000; nh = C.nhead(ty)
    ref = (rng.standard_normal((n, wpb)) * rng.choice([1e-3, 0.02, 1.0], (n, 1))).astype(np.float32); ref[::97] = 0; ref[5::131, :16] = 0
    one = C.lawpred(ty, ref); two, sm = C.lawpred(ty, ref, keep=True); ok = np.array_equal(one, two)
    if sm is not None:
        v = one.copy(); v[:, :nh] = (v[:, :nh] + rng.integers(0, 3, (n, nh))).astype(np.uint16)
        ok &= np.array_equal(C.lawcond(ty, ref, v.copy()), C.lawcond_sm(ty, sm, v.copy()))
    check("law with the search done once equals the two-pass law %s" % ty, ok)
# ---- the exact re-quantiser of the codebook types: its fast neighbour search against the plain one (gz bit 62), byte for byte
PL = 1 << 62; r5 = np.random.default_rng(5); n5 = 1500; diff = 0; blocks = 0
sets = [(r5.standard_normal((n5, 256)) * 0.02).astype(np.float32), (r5.standard_cauchy((n5, 256)) * 0.01).astype(np.float32),
        (r5.integers(-3, 4, (n5, 256)) * 0.0078125).astype(np.float32), (r5.standard_normal((n5, 256)) * 1e-9).astype(np.float32),
        (r5.standard_normal((n5, 256)) * 0.02 * (r5.random((n5, 256)) < 0.1)).astype(np.float32)]
wts = [np.exp(r5.standard_normal((n5, 256)) * 3).astype(np.float32), np.ones((n5, 256), np.float32), (np.exp(r5.standard_normal((n5, 256))) * (r5.random((n5, 256)) < 0.7)).astype(np.float32)]
for ty in C.CBX:
    for xr in sets:
        for qr in wts + ([None] if ty in C.CBX_STATIC else []):
            for fz, gz in ((C.FZ_GCC, C.GZ_ALL), (0, 0)):
                sh = (-1, C.info(ty)[1]); xs_ = xr.reshape(sh); qs_ = qr.reshape(sh) if qr is not None else None            # 256 weights a block, 32 for IQ4_NL
                a = C.requant(ty, xs_, qs_, None, fz, gz); b = C.requant(ty, xs_, qs_, 1, fz, gz | PL); diff += int((a != b).any(1).sum()); blocks += len(a)
check("exact re-quantiser: fast and plain neighbour search give the same bytes, with any thread count (%d blocks, gaussian, heavy-tailed, tied, tiny, sparse; three kinds of weights)" % blocks, diff == 0)
x5 = sets[0][:64]; q5 = wts[0][:64]
def refuses(ty):
    try: C.requant(ty, x5.reshape(-1, C.info(ty)[1]), None); return False
    except ValueError: return True
check("exact re-quantiser: every block depends on its own weights only (a block alone = the block in a batch), and a type without a no-matrix path is refused",
      all(np.array_equal(C.requant(ty, x5.reshape(-1, C.info(ty)[1]), q5.reshape(-1, C.info(ty)[1]), None, C.FZ_GCC, C.GZ_ALL)[17],
                         C.requant(ty, x5.reshape(-1, C.info(ty)[1])[17:18], q5.reshape(-1, C.info(ty)[1])[17:18], 1, C.FZ_GCC, C.GZ_ALL)[0]) for ty in C.CBX)
      and refuses("IQ2_XXS") and refuses("IQ2_XS"))
print("ggufq C tests %s" % ("passed" if not FAILS else "FAILED: " + ", ".join(FAILS)))
sys.exit(1 if FAILS else 0)
