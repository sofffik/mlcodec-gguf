"""mlcodec_gguf._ggufq_gpu against the C library: every law search and the code decode give the same bytes (skipped without
CuPy or a CUDA device). Run: python tests/test_ggufq_gpu.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mlcodec_gguf import _ggufq as GQ, _ggufq_gpu as GG


def data(rng, n, wpb):
    x = (rng.standard_normal((n, wpb)) * rng.choice([1e-3, 0.02, 1.0], (n, 1))).astype(np.float32)
    x[::37] = 0; x[5::41] = 0.5; x[7::43, : wpb // 2] = 0; x[9::47] *= np.float32(1e-20); x[13::59] = np.abs(x[13::59])
    x[11::53] = np.round(x[11::53] * 64) / 64
    return x


def main():
    G = GG.get()
    if G is None: print("test_ggufq_gpu: SKIPPED (no CuPy or CUDA device)"); return
    rng = np.random.default_rng(11); n = 20000; bad = 0
    x = data(rng, n, 256); qw = np.abs(data(rng, n, 256)) + np.float32(1e-3)
    def same(a, b):                                  # (law, sm) pairs; the GPU's sm stays on the device (_Lazy)
        for u, v in zip(a, b):
            if u is None or v is None:
                if (u is None) != (v is None): return False
                continue
            if isinstance(v, GG._Lazy): v = v[np.ones(u.shape[0], bool)]
            if u.tobytes() != v.tobytes(): return False
        return True
    for ty in GG.LAW:
        cases = [("plain", lambda g: g.lawpred(ty, x, 8, keep=True)), ("cheap", lambda g: g.lawpred(ty, x, 8, keep=True, cheap=True)),
                 ("w0", lambda g: g.lawpred_w(ty, x, qw, 8, 0)), ("w", lambda g: g.lawpred_w(ty, x, qw, 8, GQ.FZ_GCC)), ("w-noqw", lambda g: g.lawpred_w(ty, x, None, 8, GQ.FZ_GCC_B))]
        if ty in GQ.FZ_PLAIN: cases += [("fz%d" % i, (lambda f: lambda g: g.lawpred_fz(ty, x, 8, f))(f)) for i, f in enumerate(GQ.FZ_TRY)]
        for name, f in cases:
            try: c = f(GQ)
            except ValueError: continue
            ok = same(c, f(G)); bad += not ok
            if not ok: print("MISMATCH law", ty, name)
    for ty in GG.DEC_ALL:
        bs, wpb, nc = GQ.info(ty); m = n * 256 // wpb; xs = data(rng, m, wpb)
        blocks = np.zeros((m, bs), np.uint8); GQ.lawput(ty, blocks, GQ.lawpred(ty, xs, 8)); GQ.decode(ty, blocks, xs, np.zeros((m, nc), np.int16), 8)
        ref = (xs * (1 + 4e-3 * rng.standard_normal(xs.shape))).astype(np.float32)
        for cq in [0] + (list(GQ.CQ_TRY) if ty in GQ.CQ_TYPES else []):
            res = GQ.encode(ty, blocks, ref, 8, cq)[0]
            for wide in (0, 1):
                zz = GQ.zig(res, 8)[0]
                if not wide:
                    if zz.max(initial=0) > 255: continue
                    zz = zz.astype(np.uint8)
                law = np.zeros_like(blocks); GQ.lawput(ty, law, GQ.lawget(ty, blocks)) if GQ.nlaw(ty) else None
                if not GQ.nlaw(ty): continue
                G.release(); out = G.decode_z(ty, law, ref, zz, 8, cq, force=True); ok = out.tobytes() == blocks.tobytes(); bad += not ok
                if not ok: print("MISMATCH decode", ty, "cq %x wide %d" % (cq, wide))
    # a whole chunk in one kernel (Gpu.restore) == lawpred(keep) + gguf_repo._lawfull + lawput + decode on the CPU, for
    # every law kind, with law differences that hit the head (scales re-derived) and code residuals both widths
    from mlcodec_gguf import gguf_repo as R
    m = 4096
    for ty in GG.LAW:
        bs, wpb, nc = GQ.info(ty); nl = GQ.nlaw(ty); nh = GQ.nhead(ty); xs = data(rng, m, 256); qx = np.abs(data(rng, m, 256)) + np.float32(1e-3)
        kinds = [(0, 0, None), (1, 0, None), (3, 0, qx), (3, GQ.FZ_GCC, qx)] + ([(2, f, None) for f in GQ.FZ_TRY] if ty in GQ.FZ_PLAIN else [])
        for kind, fz, qwk in kinds:
            try:
                if kind == 0: pr, sm = GQ.lawpred(ty, xs, 8, keep=True)
                elif kind == 1: pr, sm = GQ.lawpred(ty, xs, 8, keep=True, cheap=True)
                elif kind == 2: pr, sm = GQ.lawpred_fz(ty, xs, 8, fz)
                else: pr, sm = GQ.lawpred_w(ty, xs, qwk, 8, fz)
            except ValueError: continue
            dl = np.zeros((m, nl), np.int32); hit = rng.random(m) < 0.1
            dl[hit, :max(nh, 1)] = rng.integers(-3, 4, (int(hit.sum()), max(nh, 1))); dl[rng.random((m, nl)) < 0.02] += 1
            for cq in [0] + (list(GQ.CQ_TRY[:1]) if ty in GQ.CQ_TYPES else []):
                for wide in (0, 1):
                    z = rng.integers(0, 6 if not wide else 600, (m, nc)).astype(np.uint16 if wide else np.uint8) * (rng.random((m, nc)) < 0.2)
                    z = z.astype(np.uint16 if wide else np.uint8)
                    head = ((pr[:, :nh].astype(np.int32) + dl[:, :nh]) & 0xFFFF).astype(np.uint16)
                    want = np.zeros((m, bs), np.uint8)
                    try:
                        pf = R._lawfull(GQ, ty, xs, pr.copy(), head, nh, nl, 8, sm)
                        GQ.lawput(ty, want, ((pf.astype(np.int32) + dl) & 0xFFFF).astype(np.uint16))
                        GQ.decode(ty, want, xs, GQ.unzig(z.reshape(-1), 8).reshape(m, nc), 8, cq=cq)
                    except ValueError: continue
                    got = np.zeros((m, bs), np.uint8)
                    G.release(); G.restore(kind, ty, got, xs, qwk, fz, (dl & 0xFFFF).astype(np.uint16), z.reshape(-1), cq)
                    ok = got.tobytes() == want.tobytes(); bad += not ok
                    if not ok: print("MISMATCH restore", ty, "kind %d fz %x cq %x wide %d" % (kind, fz, cq, wide))
    # the codebook types re-quantised whole (Gpu.requant) == GQ.requant / GQ.requant_h, every type, the builds' fused
    # sites, with and without a matrix, with a rebuild hint. data() has blocks near 1e-20: their sums of squares are
    # subnormal, which a GPU that flushes subnormals gets wrong (IQ3_S; CuPy's RawModule forced that, see compile_module)
    for ty in GG.CBX:
        bs, wpb = GQ.info(ty)[:2]; m = 512 * 256 // wpb; xs = data(rng, m, wpb); qx = np.abs(data(rng, m, wpb)) + np.float32(1e-3)
        for fz, gz in GQ.CBX_TRY:
            for qk in (qx, None):
                try: want = GQ.requant(ty, xs, qk, 8, fz, gz)
                except ValueError: continue
                G.release(); ok = G.requant(ty, xs, qk, fz, gz).tobytes() == want.tobytes(); bad += not ok
                if not ok: print("MISMATCH requant", ty, "fz %x gz %x qw %d" % (fz, gz, qk is not None))
                if ty in GQ.HINT and qk is not None:
                    w2, h = GQ.requant_h(ty, xs, qk, 8, fz, gz); G.release()
                    ok = G.requant(ty, xs, qk, fz, gz, hint=h).tobytes() == w2.tobytes(); bad += not ok
                    if not ok: print("MISMATCH requant hint", ty, "fz %x gz %x" % (fz, gz))
    # the reference made on the GPU from a file's bytes == gguf_repo._ref_values, for every source type and odd ranges
    wpb = 256; nw = 64 * 1024
    xs = data(rng, nw // wpb, wpb).reshape(-1)
    srcs = {"F32": xs.tobytes(), "F16": xs.astype(np.float16).tobytes(), "BF16": (xs.view(np.uint32) >> 16).astype(np.uint16).tobytes()}
    xs[::101] = np.float32(np.inf); xs[7::211] = np.float32(np.nan)
    srcs["F16-special"] = xs.astype(np.float16).tobytes()
    for qt in ("Q6_K", "Q4_K", "Q5_K", "Q2_K", "Q3_K"):
        bs = GQ.info(qt)[0]; nb = nw // 256; blk = np.zeros((nb, bs), np.uint8); x2 = data(rng, nb, 256)
        GQ.lawput(qt, blk, GQ.lawpred(qt, x2, 8)); GQ.decode(qt, blk, x2, np.zeros((nb, GQ.info(qt)[2]), np.int16), 8); srcs[qt] = blk.tobytes()
    for name, raw in srcs.items():
        ty = name.split("-")[0]; mm = b"\0" * 64 + raw; info = ("t", ty, nw, 64, len(raw))
        for w0, w1 in ((0, nw), (256, 4096), (512, nw - 256)):
            host = lambda: R._ref_values(mm, info, w0, w1).reshape(-1, wpb)
            d = G.dev_ref(mm, info, w0, w1, wpb, host)
            ok = G.cp.asnumpy(d.dev).tobytes() == host().tobytes() and np.asarray(d).tobytes() == host().tobytes(); bad += not ok
            if not ok: print("MISMATCH reference", name, w0, w1)
    G.release()
    assert not bad, "%d GPU results differ from the C library" % bad
    print("test_ggufq_gpu: OK on %s (laws of %d types, decode of %d types, re-quantisation of %d codebook types)" % (G.name, len(GG.LAW), len(GG.DEC_ALL), len(GG.CBX)))


if __name__ == "__main__":
    main()
