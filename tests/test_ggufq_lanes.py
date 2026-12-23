"""Direct test: python tests/test_ggufq_lanes.py [seed]. The re-quantisation of the IQ types on AVX2 lanes writes the same bytes, and
records the same hints, as the scalar code: every type, the known builds and random masks of fused sites, plain and awkward inputs."""
import os, sys, zlib
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mlcodec_gguf import _ggufq as GQ

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
TYPES = ("IQ4_NL", "IQ4_XS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M")


def inputs(rng, n):
    """name -> (weights, importance) of n x 256"""
    g = lambda s=0.02: (rng.standard_normal((n, 256)) * s).astype(np.float32)
    q = (rng.random((n, 256)) ** 4 * 3 + 1e-4).astype(np.float32); one = np.ones((n, 256), np.float32)
    yield "normal", g(), q
    yield "long tails", (rng.standard_t(2, (n, 256)) * 0.01).astype(np.float32), q
    yield "ties: few whole values", rng.integers(-3, 4, (n, 256)).astype(np.float32), one
    yield "ties: fp16 grid", np.round(g() * 256) / 256, one
    x = g(); x[:, ::3] = 0; x[: n // 4] = 0; x[n // 4: n // 2, :128] = 0; yield "zeros", x, q
    x = g(); x[:, 7::32] *= 60; yield "one large weight a group", x, q
    yield "one sign", np.abs(g()), q
    yield "all equal", np.full((n, 256), 0.25, np.float32) * np.sign(g()), one
    yield "tiny", g(1e-12), q
    yield "very tiny", g(1e-22), q
    yield "large", g(1e8), q
    w = q.copy(); w[:, ::2] = 0; yield "importance half zero", g(), w
    yield "importance over 12 decades", g(), (10.0 ** rng.uniform(-9, 3, (n, 256))).astype(np.float32)


def run(ty, x, q, fz, gz, mode):
    GQ.simd(mode)
    try:
        a = GQ.requant(ty, x, q, 2, fz, gz)
        if ty not in GQ.HINT or q is None: return a, None, None
        b, h = GQ.requant_h(ty, x, q, 2, fz, gz); c, _ = GQ.requant_h(ty, x, q, 2, fz, gz, h); return a, h, (b, c)
    finally: GQ.simd(1)


def main():
    if not GQ.simd(1): print("no lanes on this processor: nothing to compare"); return
    bad = blocks = 0
    for ty in TYPES:
        rng = np.random.default_rng([SEED, zlib.crc32(ty.encode())]); W = GQ.info(ty)[1]
        builds = [(0, 0), (GQ.FZ_GCC, GQ.GZ_ALL), (GQ.FZ_GCC_B, GQ.GZ_ALL)] + [tuple(int(v) & ~(1 << 62) for v in rng.integers(0, 1 << 63, 2)) for _ in range(5)]
        for name, x, q in inputs(rng, 12):
            x = np.ascontiguousarray(x, np.float32).reshape(-1, W); q = q.reshape(-1, W)
            for fz, gz in builds:
                for w in (q, None):
                    if w is None and ty in ("IQ2_XXS", "IQ2_XS", "IQ1_S"): continue          # ggml quantises these with a matrix only
                    a, h, bc = run(ty, x, w, fz, gz, 0); a2, h2, bc2 = run(ty, x, w, fz, gz, 1); blocks += len(x)
                    ok = np.array_equal(a, a2) and (h is None or (np.array_equal(h, h2) and all(np.array_equal(v, a) for v in bc + bc2)))
                    if not ok: bad += 1; print("[FAIL] %s, %s, fz %x gz %x, %s matrix: %d of %d blocks differ" % (ty, name, fz, gz, "with" if w is not None else "no", (a != a2).any(1).sum(), len(a)))
        print("[%s] %s" % ("PASS" if not bad else "FAIL", ty), flush=True)
    rng = np.random.default_rng([SEED, 77])                      # the scales and mins of the K types, with a matrix and without
    masks = [0, GQ.FZ_GCC, GQ.FZ_GCC_B] + [int(v) for v in rng.integers(0, 1 << 63, 6)]
    for ty in ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"):
        for name, x, q in inputs(rng, 16):
            x = np.ascontiguousarray(x, np.float32)
            for fz in masks:
                for what, f in (("matrix", lambda: GQ.lawpred_w(ty, x, q, 2, fz)), ("unit weights", lambda: GQ.lawpred_w(ty, x, None, 2, fz)), ("static", lambda: GQ.lawpred_fz(ty, x, 2, fz) if ty in GQ.FZ_PLAIN else None)):
                    GQ.simd(0); a = f(); GQ.simd(1); b = f(); blocks += len(x)
                    if a is not None and not np.array_equal(a[0], b[0]): bad += 1; print("[FAIL] %s %s, %s, fz %x: %d of %d laws differ" % (ty, what, name, fz, (a[0] != b[0]).any(1).sum(), len(x)))
        print("[%s] %s laws" % ("PASS" if not bad else "FAIL", ty), flush=True)
    u = rng.integers(0, 65536, 100003).astype(np.uint16)
    if GQ.bf16(u).tobytes() != (u.astype(np.uint32) << 16).tobytes() or GQ.bf16(u[::3]).tobytes() != (u[::3].astype(np.uint32) << 16).tobytes(): bad += 1; print("[FAIL] bf16")
    if bad: sys.exit("%d cases differ" % bad)
    print("ggufq lanes tests passed (%d blocks)" % blocks)


main()
