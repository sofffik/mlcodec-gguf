"""The K-quant law search on 8 SIMD lanes gives the scalar search's law and scales/mins bit for bit (Q4_K, Q5_K, Q6_K;
plain, with sm, fused-product masks, importance weights), on ordinary and on awkward blocks."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from mlcodec_gguf import _ggufq as GQ


def blocks(n, seed):
    r = np.random.default_rng(seed); out = []
    g = r.standard_normal((n, 256)).astype(np.float32) * 0.02; out.append(g)
    out.append((r.standard_t(2, (n, 256)) * 0.01).astype(np.float32))                    # heavy tails
    out.append(np.abs(g)); out.append(-np.abs(g))                                        # one-signed sub-blocks
    c = g.copy(); c[:, 32:64] = 0.0; c[:, 64:96] = 0.25; c[:, 96:128] = -1e-3; out.append(c)   # constant sub-blocks
    s = g.copy(); s[r.random(s.shape) < 0.7] = 0.0; out.append(s)                        # sparse
    d = (g * 1e-37).astype(np.float32); out.append(d)                                    # denormals
    out.append(g.astype(np.float16).astype(np.float32))                                  # fp16 grid: ties
    m = g.copy(); m *= np.repeat(10.0 ** r.uniform(-4, 2, (n, 8)), 32, 1).astype(np.float32); out.append(m)  # mixed scales
    q = (np.round(g * 400) / 400).astype(np.float32); out.append(q)                      # coarse grid
    e = g.copy(); e[:, 0:16] = 1e-15; e[:, 16:32] = 9.9e-16; e[:, 48:64] *= 1e-13; e[:, 128:144] = -1e-15; out.append(e)   # Q6_K's zero threshold
    return np.ascontiguousarray(np.concatenate(out), np.float32)


def runs(ty, ref, qw):
    out = {}
    for th in (1,):
        out["plain"] = GQ.lawpred(ty, ref, th)
        a, b = GQ.lawpred(ty, ref, th, keep=True); out["sm"] = (a, b)
        for fz in (0, GQ.FZ_GCC, getattr(GQ, "FZ_GCC_B", 0), (1 << 40) | GQ.FZ_GCC, 0x1FFFFFF | (1 << 40), (1 << 41) | GQ.FZ_GCC):
            out["fz%x" % fz] = GQ.lawpred_fz(ty, ref, th, fz=fz)
            out["w%x" % fz] = GQ.lawpred_w(ty, ref, qw, th, fz=fz)
            out["w1%x" % fz] = GQ.lawpred_w(ty, ref, None, th, fz=fz)
    return out


def flat(v):
    if isinstance(v, tuple): return b"".join(flat(x) for x in v if x is not None)
    return np.ascontiguousarray(v).tobytes()


def main():
    if GQ.simd(1) != 1: print("no AVX2 lanes on this processor: nothing to compare"); return
    bad = 0; nb = 0
    for seed in range(3):
        ref = blocks(400, seed); nb += ref.shape[0]
        qw = np.random.default_rng(100 + seed).random(ref.shape).astype(np.float32) ** 3
        for ty in ("Q4_K", "Q5_K", "Q6_K"):
            GQ.simd(1); a = runs(ty, ref, qw)
            GQ.simd(0); b = runs(ty, ref, qw)
            for k in a:
                if flat(a[k]) != flat(b[k]):
                    bad += 1; print("MISMATCH", ty, k, "seed", seed)
    GQ.simd(1)
    print("%d blocks x 3 types x %d searches: %s" % (nb, len(a), "all bit-exact" if not bad else "%d mismatches" % bad))
    assert not bad
    codes()


def codes():
    """the code predictor on 8 lanes against the scalar one: random law bytes (any fp16 d: zero, subnormal, inf, NaN)
    and references with NaN, inf, -0, huge values and exact ties (a block's own dequantised values)"""
    rng = np.random.default_rng(7); bad = 0; n = 6000
    for ty in ("Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"):
        bs, wpb, nc = GQ.info(ty)
        blk = rng.integers(0, 256, (n, bs), dtype=np.uint8)
        ref = rng.standard_normal((n, wpb)).astype(np.float32) * rng.choice([1e-3, 0.05, 1, 300], (n, 1)).astype(np.float32)
        k = rng.random((n, wpb))
        with np.errstate(all="ignore"):
            ref[(k > 0.5) & (k < 0.7)] = GQ.dequant(ty, blk).reshape(n, wpb)[(k > 0.5) & (k < 0.7)]
        ref[k < 0.01] = np.nan; ref[(k > 0.01) & (k < 0.02)] = np.inf; ref[(k > 0.02) & (k < 0.03)] = -0.0; ref[(k > 0.03) & (k < 0.04)] = 1e30
        with np.errstate(all="ignore"):
            GQ.simd(0); r0 = GQ.encode(ty, blk, ref, 1)[0]; b0 = GQ.decode(ty, blk.copy(), ref, r0, 1)
            GQ.simd(1); r1 = GQ.encode(ty, blk, ref, 1)[0]; b1 = GQ.decode(ty, blk.copy(), ref, r0, 1)
        if r0.tobytes() != r1.tobytes() or b0.tobytes() != b1.tobytes(): bad += 1; print("MISMATCH codes", ty)
    print("code predictor: %d blocks x 10 types: %s" % (n, "bit-exact on lanes" if not bad else "%d mismatches" % bad))
    assert not bad


if __name__ == "__main__":
    main()
