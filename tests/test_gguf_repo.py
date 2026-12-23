"""Direct test: python tests/test_gguf_repo.py. Needs gguf + zstandard. Builds a tiny fake quantiser repo
(F16 reference, Q8_0, K-quant files with codes near the prediction, a file of random K blocks, a duplicated tensor)
and checks: code layouts invert exactly, every file rebuilds byte-identical, near-predicted codes cost little."""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mlcodec_gguf import gguf_repo as G

try:                                        # gguf_repo dequantises through the gguf package; without it nothing here can run
    import gguf                             # noqa: F401
except ImportError:
    print("[SKIP] gguf repo tests: the optional 'gguf' package is not installed (pip install gguf)")
    raise SystemExit(0)

rng = np.random.default_rng(0)
FAILS = []
def check(name, ok):
    print("[%s] %s" % ("PASS" if ok else "FAIL", name)); ok or FAILS.append(name)

# 1. code layouts: bytes -> codes -> bytes is the identity on random bytes (every bit of the code region is used)
for ty, (bs, wpb, laws, cs, _) in G.BLOCK.items():
    cb = rng.integers(0, 256, (64, cs.stop - cs.start), dtype=np.uint8)
    if ty in G.CBOOK and ty != "IQ3_S": continue      # codebook types: no Python layout helpers, covered by tests/test_ggufq_c.py
    check("layout round trip %s" % ty, np.array_equal(G.code_bytes(G.codes_of(cb, ty), ty), cb))
    if ty == "IQ3_S": continue              # 320 codes per block, not one per weight: covered by tests/test_ggufq_c.py
    # weight order agrees with gguf's own dequantisation: value(w) == value of a block whose every code is code(w)
    blk = rng.integers(0, 256, (64, bs), dtype=np.uint8)
    if ty != "Q8_0":
        for s in laws:
            if s.stop - s.start >= 2: blk[:, s.stop - 2:s.stop] = np.frombuffer(np.float16([0.01] * 64).tobytes(), np.uint8).reshape(64, 2)
        if ty in ("Q4_K", "Q5_K", "Q2_K"): blk[:, 2:4] = np.frombuffer(np.float16([0.003] * 64).tobytes(), np.uint8).reshape(64, 2) if ty != "Q2_K" else blk[:, 2:4]
    else:
        blk[:, 0:2] = np.frombuffer(np.float16([0.01] * 64).tobytes(), np.uint8).reshape(64, 2)
    v = G._dequant(blk, ty); q = G.codes_of(np.ascontiguousarray(blk[:, cs]), ty); lo, hi = G.BLOCK[ty][4]
    ok = True
    for c in range(lo, hi + 1):
        t = blk.copy(); t[:, cs] = G.code_bytes(np.full((64, wpb), c, np.int16), ty)
        m = q == c
        if m.any(): ok &= bool(np.allclose(G._dequant(t, ty)[m], v[m], equal_nan=True))
    check("weight order matches gguf dequant %s" % ty, ok)

def write(path, tensors):
    import gguf
    from gguf.constants import GGMLQuantizationType as T
    w = gguf.GGUFWriter(path, "llama"); w.add_name("fake"); w.add_tokenizer_model("gpt2")
    w.add_token_list(["tok%d" % i for i in range(300)])
    for name, arr, ty, shape in tensors:
        if ty is None: w.add_tensor(name, arr)
        else: w.add_tensor(name, np.ascontiguousarray(arr).view(np.uint8).reshape(shape[0], -1), raw_dtype=T[ty])
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def near(ref, ty, noise):
    """K-quant blocks with a random law and codes = the prediction from ref, a share `noise` of codes moved by 1"""
    bs, wpb, laws, cs, (lo, hi) = G.BLOCK[ty]; n = ref.size // wpb
    blk = rng.integers(0, 256, (n, bs), dtype=np.uint8)
    if ty in ("Q4_K", "Q5_K"): blk[:, 0:4] = np.frombuffer(np.float16([0.01, 0.005] * n).tobytes(), np.uint8).reshape(n, 4)
    if ty == "Q6_K": blk[:, 208:210] = np.frombuffer(np.float16([0.003] * n).tobytes(), np.uint8).reshape(n, 2)
    q = G.predict(blk, ref.reshape(n, wpb), ty).astype(np.int32)
    q += (rng.random(q.shape) < noise) * rng.choice([-1, 1], q.shape)
    blk[:, cs] = G.code_bytes(np.clip(q, lo, hi).astype(np.int16), ty)
    return blk.reshape(-1)

try:                                        # the repo cases need the optional gguf module to build the fake files
    import gguf
    from gguf.constants import GGMLQuantizationType as T
except ImportError:
    print("[SKIP] repo pack / rebuild cases: the optional 'gguf' module is not installed")
    print("gguf repo tests %s" % ("passed (layouts only)" if not FAILS else "FAILED: " + ", ".join(FAILS)))
    sys.exit(1 if FAILS else 0)

with tempfile.TemporaryDirectory() as d:
    rows, cols = 64, 1024
    wa = (rng.standard_normal((rows, cols)) * 0.02).astype(np.float16)
    wb = (rng.standard_normal((rows, cols)) * 0.05).astype(np.float16)
    norm = np.ones(cols, np.float32)
    f16 = os.path.join(d, "m-f16.gguf"); write(f16, [("a.weight", wa, None, None), ("b.weight", wb, None, None), ("norm", norm, None, None)])
    q8 = os.path.join(d, "m-q8_0.gguf")
    write(q8, [("a.weight", gguf.quants.quantize(wa.astype(np.float32), T.Q8_0), "Q8_0", (rows, cols)),
               ("b.weight", gguf.quants.quantize(wb.astype(np.float32), T.Q8_0), "Q8_0", (rows, cols)), ("norm", norm, None, None)])
    k = os.path.join(d, "m-q4_k_m.gguf"); q6b = near(wb.astype(np.float32).reshape(-1), "Q6_K", 0.0)
    write(k, [("a.weight", near(wa.astype(np.float32).reshape(-1), "Q4_K", 0.01), "Q4_K", (rows, cols)), ("b.weight", q6b, "Q6_K", (rows, cols)), ("norm", norm, None, None)])
    k5 = os.path.join(d, "m-q5_k_m.gguf")
    write(k5, [("a.weight", near(wa.astype(np.float32).reshape(-1), "Q5_K", 0.0), "Q5_K", (rows, cols)), ("b.weight", q6b, "Q6_K", (rows, cols)), ("norm", norm, None, None)])
    junk = os.path.join(d, "m-junk.gguf")
    write(junk, [("a.weight", rng.integers(0, 256, rows * cols // 256 * 144, dtype=np.uint8), "Q4_K", (rows, cols)),
                 ("b.weight", rng.integers(0, 256, rows * cols // 256 * 210, dtype=np.uint8), "Q6_K", (rows, cols)), ("norm", norm, None, None)])
    out = os.path.join(d, "repo.fdlg")
    r = G.pack([q8, k, junk, f16, k5], out, log=lambda s: print(s))
    check("reference is the F16 file", r["files"][0]["file"] == "m-f16.gguf")
    by = {x["file"]: x for x in r["files"]}
    check("near-predicted Q4_K/Q6_K file stored small (%.1f %%)" % by["m-q4_k_m.gguf"]["pct"], by["m-q4_k_m.gguf"]["pct"] < 25)
    check("Q6_K tensor shared between two files is a link", by["m-q5_k_m.gguf"]["pct"] < by["m-q4_k_m.gguf"]["pct"])
    rb = os.path.join(d, "rebuilt")
    G.unpack(out, rb, log=lambda s: print(s))
    for p in (f16, q8, k, k5, junk):
        check("byte-identical %s" % os.path.basename(p), open(p, "rb").read() == open(os.path.join(rb, os.path.basename(p)), "rb").read())
    rb2 = os.path.join(d, "one")
    G.unpack(out, rb2, ["m-q5_k_m.gguf"], log=lambda s: None)
    check("single-file unpack", open(k5, "rb").read() == open(os.path.join(rb2, "m-q5_k_m.gguf"), "rb").read())
    # sharded repo: the F16 and the Q4_K_M are each split in two files; the reference must be BOTH F16 shards
    s1 = os.path.join(d, "s-F16-00001-of-00002.gguf"); s2 = os.path.join(d, "s-F16-00002-of-00002.gguf")
    write(s1, [("a.weight", wa, None, None)]); write(s2, [("b.weight", wb, None, None), ("norm", norm, None, None)])
    t1 = os.path.join(d, "s-Q4_K_M-00001-of-00002.gguf"); t2 = os.path.join(d, "s-Q4_K_M-00002-of-00002.gguf")
    write(t1, [("b.weight", q6b, "Q6_K", (rows, cols))])
    write(t2, [("a.weight", near(wa.astype(np.float32).reshape(-1), "Q4_K", 0.01), "Q4_K", (rows, cols)), ("norm", norm, None, None)])
    box2 = os.path.join(d, "shards.fdlg"); r2 = G.pack([t2, s2, t1, s1], box2, log=lambda s: print(s))
    # a fork's own quant type (Ternary-Bonsai's PQ2_0 etc.): unknown id, length bounded by the next tensor; the file
    # parses, the unknown tensor is kept whole, the rest of the file is still served by the repo
    import struct
    pu = os.path.join(d, "u-T99.gguf")
    write(pu, [("a.weight", gguf.quants.quantize(wa.astype(np.float32), T.Q8_0), "Q8_0", (rows, cols)), ("b.weight", wb, None, None), ("norm", norm, None, None)])
    raw = bytearray(open(pu, "rb").read()); at = raw.find(b"a.weight") + len(b"a.weight") + 4 + 16
    assert struct.unpack_from("<I", raw, at)[0] == 8; struct.pack_into("<I", raw, at, 99); open(pu, "wb").write(bytes(raw))
    from mlcodec_gguf.gguf_parse import parse
    tu = {t[0]: t for t in parse(bytes(raw))["tensors"]}
    check("unknown type id parses, bounded by the next tensor", tu["a.weight"][1] == "T99" and tu["a.weight"][3] + tu["a.weight"][4] <= tu["b.weight"][3]
          and tu["a.weight"][4] >= rows * cols // 32 * 34)
    pf = os.path.join(d, "u-F16.gguf"); write(pf, [("b.weight", wb, None, None), ("norm", norm, None, None)])
    box7 = os.path.join(d, "u.fdlg"); r7 = G.pack([pf, pu], box7, log=lambda s: print(s)); by7 = {x["file"]: x for x in r7["files"]}
    check("the file with an unknown type is no longer stored whole (%.1f %%, %.1f %% linked)" % (by7["u-T99.gguf"]["pct"], by7["u-T99.gguf"]["linked_pct"]),
          by7["u-T99.gguf"]["linked_pct"] > 30)
    rb8 = os.path.join(d, "u"); G.unpack(box7, rb8, log=lambda s: None)
    check("unknown-type repo byte-identical", all(open(p, "rb").read() == open(os.path.join(rb8, os.path.basename(p)), "rb").read() for p in (pf, pu)))
    check("reference = both F16 shards", {x["file"] for x in r2["files"][:2]} == {"s-F16-00001-of-00002.gguf", "s-F16-00002-of-00002.gguf"})
    # run 3's failures: the only float file is a projector (other tensors), and a second model sits in the same repo.
    # Every tensor gets its own seat: the main model's Q4_K is predicted from its own Q8_0, the tokenizer's Q8_0 from
    # its F32, the projector stands alone.
    proj = (rng.standard_normal((64, 512)) * 0.02).astype(np.float16)
    tk = (rng.standard_normal((32, 1024)) * 0.05).astype(np.float32)
    m_pj = os.path.join(d, "mm-mmproj-F16.gguf"); write(m_pj, [("v.proj", proj, None, None)])
    m_q8 = os.path.join(d, "mm-model-Q8_0.gguf")
    write(m_q8, [("a.weight", gguf.quants.quantize(wa.astype(np.float32), T.Q8_0), "Q8_0", (rows, cols)), ("norm", norm, None, None)])
    q8v = G._ref_values(open(m_q8, "rb").read(), [t for t in __import__("mlcodec_gguf.gguf_parse", fromlist=["parse"]).parse(open(m_q8, "rb").read())["tensors"] if t[0] == "a.weight"][0], 0, wa.size)
    m_q4 = os.path.join(d, "mm-model-Q4_K.gguf"); write(m_q4, [("a.weight", near(q8v, "Q4_K", 0.0), "Q4_K", (rows, cols)), ("norm", norm, None, None)])
    m_tf = os.path.join(d, "mm-tok-F32.gguf"); write(m_tf, [("t.weight", tk, None, None)])
    m_tq = os.path.join(d, "mm-tok-Q8_0.gguf"); write(m_tq, [("t.weight", gguf.quants.quantize(tk, T.Q8_0), "Q8_0", (32, 1024))])
    box6 = os.path.join(d, "mm.fdlg"); r6 = G.pack([m_pj, m_q8, m_q4, m_tf, m_tq], box6, log=lambda s: print(s)); by6 = {x["file"]: x for x in r6["files"]}
    check("model without float file: Q4_K served by its own Q8_0 (%.1f %%)" % by6["mm-model-Q4_K.gguf"]["pct"], by6["mm-model-Q4_K.gguf"]["pct"] < 25)
    check("second model: its Q8_0 served by its own F32 (%.1f %%)" % by6["mm-tok-Q8_0.gguf"]["pct"], by6["mm-tok-Q8_0.gguf"]["pct"] < 25)
    rb6 = os.path.join(d, "mm"); G.unpack(box6, rb6, log=lambda s: None)
    check("multi-model repo byte-identical", all(open(p, "rb").read() == open(os.path.join(rb6, os.path.basename(p)), "rb").read() for p in (m_pj, m_q8, m_q4, m_tf, m_tq)))
    rb7 = os.path.join(d, "mm1"); got = G.unpack(box6, rb7, ["mm-model-Q4_K.gguf"], log=lambda s: None)
    check("single file whose seat is in another file: rebuilt, helper files removed", [os.path.basename(g) for g in got] == ["mm-model-Q4_K.gguf"] and sorted(os.listdir(rb7)) == ["mm-model-Q4_K.gguf"]
          and open(m_q4, "rb").read() == open(os.path.join(rb7, "mm-model-Q4_K.gguf"), "rb").read())
    by2 = {x["file"]: x for x in r2["files"]}
    check("quant shards predicted across reference shards (%.1f / %.1f %%)" % (by2["s-Q4_K_M-00001-of-00002.gguf"]["pct"], by2["s-Q4_K_M-00002-of-00002.gguf"]["pct"]),
          by2["s-Q4_K_M-00001-of-00002.gguf"]["pct"] < 25 and by2["s-Q4_K_M-00002-of-00002.gguf"]["pct"] < 25)
    rb3 = os.path.join(d, "shards"); G.unpack(box2, rb3, log=lambda s: None)
    # legacy repacked types 31-33 (ARM-interleaved Q4_0, nibbles XOR 0x88): written as Q4_0, then bytes and type id patched
    import struct
    ilv_files = []
    for tid, (nm, nr, bsi) in {31: ("Q4_0_4_4", 4, 4), 32: ("Q4_0_4_8", 4, 8), 33: ("Q4_0_8_8", 8, 8)}.items():
        pth = os.path.join(d, "i-%s.gguf" % nm); q40 = near(wa.astype(np.float32).reshape(-1), "Q4_0", 0.01)
        write(pth, [("a.weight", q40, "Q4_0", (rows, cols)), ("norm", norm, None, None)])
        raw = bytearray(open(pth, "rb").read())
        from mlcodec_gguf.gguf_parse import parse
        t = [x for x in parse(bytes(raw))["tensors"] if x[0] == "a.weight"][0]
        raw[t[3]:t[3] + t[4]] = G.interleave(q40.reshape(-1, 18), cols, nr, bsi, 0x88).tobytes()
        at = raw.find(b"a.weight") + len(b"a.weight") + 4 + 16
        assert struct.unpack_from("<I", raw, at)[0] == 2; struct.pack_into("<I", raw, at, tid)
        open(pth, "wb").write(bytes(raw)); ilv_files.append(pth)
    f16b = os.path.join(d, "i-f16.gguf"); write(f16b, [("a.weight", wa, None, None), ("norm", norm, None, None)])
    box3 = os.path.join(d, "ilv.fdlg"); r3 = G.pack([f16b] + ilv_files, box3, log=lambda s: print(s))
    by3 = {x["file"]: x for x in r3["files"]}
    check("repacked types 31-33 predicted (%s)" % ", ".join("%.1f %%" % by3[os.path.basename(p)]["pct"] for p in ilv_files),
          all(by3[os.path.basename(p)]["pct"] < 25 for p in ilv_files))
    rb4 = os.path.join(d, "ilv"); G.unpack(box3, rb4, log=lambda s: None)
    check("repacked types byte-identical", all(open(p, "rb").read() == open(os.path.join(rb4, os.path.basename(p)), "rb").read() for p in ilv_files))
    # BF16 reference + an F16 file of the same weights: the F16 is predicted by rounding the BF16 (residual ~0)
    f32 = wa.astype(np.float32); u = f32.view(np.uint32)
    bf = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    pb = os.path.join(d, "b-BF16.gguf"); write(pb, [("a.weight", bf.view(np.uint8).reshape(rows, -1), "BF16", (rows, cols)), ("norm", norm, None, None)])
    ph = os.path.join(d, "b-F16.gguf"); write(ph, [("a.weight", (bf.astype(np.uint32) << 16).view(np.float32).astype(np.float16), None, None), ("norm", norm, None, None)])
    pq = os.path.join(d, "b-Q4_K.gguf"); write(pq, [("a.weight", near((bf.astype(np.uint32) << 16).view(np.float32).reshape(-1), "Q4_K", 0.01), "Q4_K", (rows, cols)), ("norm", norm, None, None)])
    box5 = os.path.join(d, "bf.fdlg"); r5 = G.pack([ph, pq, pb], box5, log=lambda s: print(s)); by5 = {x["file"]: x for x in r5["files"]}
    check("BF16 is the reference", r5["files"][0]["file"] == "b-BF16.gguf")
    check("F16 predicted from the BF16 (%.2f %%)" % by5["b-F16.gguf"]["pct"], by5["b-F16.gguf"]["pct"] < 5)
    rb5 = os.path.join(d, "bf"); G.unpack(box5, rb5, log=lambda s: None)
    check("BF16 repo byte-identical", all(open(p, "rb").read() == open(os.path.join(rb5, os.path.basename(p)), "rb").read() for p in (pb, ph, pq)))
    check("sharded repo byte-identical", all(open(p, "rb").read() == open(os.path.join(rb3, os.path.basename(p)), "rb").read() for p in (s1, s2, t1, t2)))
    # references from ANOTHER repository (container version 6): the base model's file is named, not stored
    xd = os.path.join(d, "base"); os.makedirs(xd); xf = os.path.join(xd, "base-f16.gguf")
    write(xf, [("a.weight", wa, None, None), ("b.weight", wb, None, None), ("norm", norm, None, None)])
    e4 = os.path.join(d, "e-q4_k_m.gguf"); e5 = os.path.join(d, "e-q5_k_m.gguf")
    write(e4, [("a.weight", near(wa.astype(np.float32).reshape(-1), "Q4_K", 0.01), "Q4_K", (rows, cols)), ("b.weight", q6b, "Q6_K", (rows, cols)), ("norm", norm, None, None)])
    write(e5, [("a.weight", near(wa.astype(np.float32).reshape(-1), "Q5_K", 0.0), "Q5_K", (rows, cols)), ("b.weight", q6b, "Q6_K", (rows, cols)), ("norm", norm, None, None)])
    def ver(path):
        with open(path, "rb") as f: return G._manifest(f)["version"]
    alone = os.path.join(d, "alone.fdlg"); ra = G.pack([e4, e5], alone, log=lambda s: None)
    boxx = os.path.join(d, "ext.fdlg"); xsha = G._sha_file(xf); rx = G.pack([e4, e5], boxx, log=lambda s: print(s), external=[xf])
    byx = {x["file"]: x for x in rx["files"]}
    check("external reference: container %d bytes against %d alone" % (os.path.getsize(boxx), os.path.getsize(alone)), os.path.getsize(boxx) < 0.6 * os.path.getsize(alone))
    check("external reference is not stored", os.path.getsize(boxx) < os.path.getsize(xf) and "base-f16.gguf" not in byx or byx["base-f16.gguf"].get("stored", 0) == 0)
    check("container version: 7 when the new residual coding is used, 8 with an outside header (%d, %d); 5 or 6 are still read" % (ver(alone), ver(boxx)), ver(alone) in (5, 7) and ver(boxx) in (6, 7, 8))
    rbx = os.path.join(d, "ext"); G.unpack(boxx, rbx, log=lambda s: None, external=[xf])
    check("external reference: byte-identical", all(open(p, "rb").read() == open(os.path.join(rbx, os.path.basename(p)), "rb").read() for p in (e4, e5)))
    check("external file neither copied nor removed nor changed", not os.path.exists(os.path.join(rbx, "base-f16.gguf")) and G._sha_file(xf) == xsha)
    rbo = os.path.join(d, "ext1"); G.unpack(boxx, rbo, ["e-q5_k_m.gguf"], log=lambda s: None, external=[xf])
    check("external reference: single-file unpack", open(e5, "rb").read() == open(os.path.join(rbo, "e-q5_k_m.gguf"), "rb").read() and os.listdir(rbo) == ["e-q5_k_m.gguf"])
    def refused(fn, word):
        try: fn()
        except ValueError as e: return word in str(e)
        return False
    check("unpack without the external file is refused, naming it", refused(lambda: G.unpack(boxx, os.path.join(d, "no"), log=lambda s: None), "base-f16.gguf"))
    wd = os.path.join(d, "wrong"); os.makedirs(wd); wf = os.path.join(wd, "base-f16.gguf"); raw = bytearray(open(xf, "rb").read()); raw[-5] ^= 1; open(wf, "wb").write(bytes(raw))
    check("a different file under the same name is refused", refused(lambda: G.unpack(boxx, os.path.join(d, "no2"), log=lambda s: None, external=[wf]), "not the one"))
    check("... and no wrongly rebuilt file is left behind", not any(f.endswith(".gguf") for f in (os.listdir(os.path.join(d, "no2")) if os.path.isdir(os.path.join(d, "no2")) else [])))
    check("the same with the reference checked first", refused(lambda: G.unpack(boxx, os.path.join(d, "no2b"), log=lambda s: None, external=[wf], check_external="first"), "not the one"))
    check("asking for the external file itself is refused", refused(lambda: G.unpack(boxx, os.path.join(d, "no3"), ["base-f16.gguf"], log=lambda s: None, external=[xf]), "external"))
    # the external reference may itself be a quantised file (no float file of the base exists anywhere)
    xq = os.path.join(xd, "base-q8_0.gguf")
    write(xq, [("a.weight", gguf.quants.quantize(wa.astype(np.float32), T.Q8_0), "Q8_0", (rows, cols)), ("b.weight", gguf.quants.quantize(wb.astype(np.float32), T.Q8_0), "Q8_0", (rows, cols)), ("norm", norm, None, None)])
    boxq = os.path.join(d, "extq.fdlg"); rq = G.pack([e4, e5], boxq, log=lambda s: print(s), external=[xq])
    check("quantised external reference: container %d bytes against %d alone" % (os.path.getsize(boxq), os.path.getsize(alone)), os.path.getsize(boxq) < 0.8 * os.path.getsize(alone))
    rbq = os.path.join(d, "extq"); G.unpack(boxq, rbq, log=lambda s: None, external=[xq])
    check("quantised external reference: byte-identical", all(open(p, "rb").read() == open(os.path.join(rbq, os.path.basename(p)), "rb").read() for p in (e4, e5)))
    # a local float file AND an external one: the local file is coded against the external one, the quants against the local one
    lf = os.path.join(d, "e-f16.gguf"); wl = wa.copy(); wl[::7] = np.nextafter(wl[::7], np.float16(1))
    write(lf, [("a.weight", wl, None, None), ("b.weight", wb, None, None), ("norm", norm, None, None)])
    boxl = os.path.join(d, "extl.fdlg"); onl = os.path.join(d, "onl.fdlg"); G.pack([lf, e4, e5], onl, log=lambda s: None); G.pack([lf, e4, e5], boxl, log=lambda s: print(s), external=[xf])
    check("local float file coded against the external one: %d bytes against %d" % (os.path.getsize(boxl), os.path.getsize(onl)), os.path.getsize(boxl) < 0.7 * os.path.getsize(onl))
    rbl = os.path.join(d, "extl"); G.unpack(boxl, rbl, log=lambda s: None, external=[xf])
    check("chain external -> local float -> quants: byte-identical", all(open(p, "rb").read() == open(os.path.join(rbl, os.path.basename(p)), "rb").read() for p in (lf, e4, e5)))
    rbl1 = os.path.join(d, "extl1"); G.unpack(boxl, rbl1, ["e-q4_k_m.gguf"], log=lambda s: None, external=[xf])
    check("chain: single-file unpack leaves only the asked file", open(e4, "rb").read() == open(os.path.join(rbl1, "e-q4_k_m.gguf"), "rb").read() and os.listdir(rbl1) == ["e-q4_k_m.gguf"])
    # the nearest relative among candidate outside files: the true base first, the quantised base second, a stranger last
    xs_ = os.path.join(xd, "stranger-f16.gguf"); write(xs_, [("a.weight", wb, None, None), ("b.weight", wa, None, None), ("norm", norm, None, None)])
    rk = G.rank_external(e4, [xs_, xq, xf])
    check("nearest relative: %s" % ", ".join("%s %.3f" % (os.path.basename(c), s) for s, c in rk), [os.path.basename(c) for s, c in rk] == ["base-f16.gguf", "base-q8_0.gguf", "stranger-f16.gguf"] and rk[0][0] > 0.9 and rk[2][0] < rk[1][0] - 0.1)   # random laws clip many codes whatever the reference: the stranger still scores high
    # the model's ORIGINAL safetensors weights as the external reference: other tensor names, another float type
    def write_st(path, tensors):
        import json as J, struct as S
        head = {}; pos = 0; blobs = []
        for name, arr, dt in tensors:
            raw = np.ascontiguousarray(arr).tobytes(); head[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [pos, pos + len(raw)]}; pos += len(raw); blobs.append(raw)
        hj = J.dumps(head).encode(); hj += b" " * (-len(hj) % 8)
        with open(path, "wb") as f: f.write(S.pack("<Q", len(hj))); f.write(hj); [f.write(b) for b in blobs]
    def to_bf16(a32): u = a32.view(np.uint32); return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    ua = (rng.standard_normal((rows, cols)) * 0.02).astype(np.float32); ub = (rng.standard_normal((rows, cols)) * 0.05).astype(np.float32)
    ba, bb = to_bf16(ua), to_bf16(ub); fa = (ba.astype(np.uint32) << 16).view(np.float32); fb = (bb.astype(np.uint32) << 16).view(np.float32)   # what the upstream file holds
    stf = os.path.join(xd, "model.safetensors")
    write_st(stf, [("model.embed.ids", np.arange(10, dtype=np.int64), "I64"), ("model.layers.0.mlp.up_proj.weight", bb, "BF16"), ("model.layers.0.mlp.down_proj.weight", ba, "BF16"),
                   ("model.norm.weight", to_bf16(norm), "BF16"), ("model.stranger", to_bf16((rng.standard_normal((rows, cols)) * 0.02).astype(np.float32)), "BF16")])
    g16 = os.path.join(d, "u-f16.gguf"); write(g16, [("a.weight", fa.astype(np.float16), None, None), ("b.weight", fb.astype(np.float16), None, None), ("norm", norm, None, None)])
    gq4 = os.path.join(d, "u-q4_k_m.gguf"); write(gq4, [("a.weight", near(fa.astype(np.float16).astype(np.float32).reshape(-1), "Q4_K", 0.01), "Q4_K", (rows, cols)), ("norm", norm, None, None)])
    gq8 = os.path.join(d, "u-q8_0.gguf"); write(gq8, [("a.weight", gguf.quants.quantize(fa.astype(np.float16).astype(np.float32), T.Q8_0), "Q8_0", (rows, cols)), ("norm", norm, None, None)])
    bn = os.path.join(d, "u-none.fdlg"); G.pack([g16, gq4, gq8], bn, log=lambda s: None)
    bs_ = os.path.join(d, "u-st.fdlg"); rs_ = G.pack([g16, gq4, gq8], bs_, log=lambda s: print(s), external=[stf]); bys = {x["file"]: x for x in rs_["files"]}
    check("upstream safetensors: the float file costs %.2f %% (without it %d bytes, with it %d)" % (bys["u-f16.gguf"]["pct"], os.path.getsize(bn), os.path.getsize(bs_)), bys["u-f16.gguf"]["pct"] < 3 and os.path.getsize(bs_) < 0.3 * os.path.getsize(bn))
    ru = os.path.join(d, "u-rb"); G.unpack(bs_, ru, log=lambda s: None, external=[stf])
    check("upstream safetensors: byte-identical", all(open(p, "rb").read() == open(os.path.join(ru, os.path.basename(p)), "rb").read() for p in (g16, gq4, gq8)) and sorted(os.listdir(ru)) == ["u-f16.gguf", "u-q4_k_m.gguf", "u-q8_0.gguf"])
    bq_ = os.path.join(d, "u-q.fdlg"); bqn = os.path.join(d, "u-qn.fdlg"); G.pack([gq4, gq8], bqn, log=lambda s: None); rq_ = G.pack([gq4, gq8], bq_, log=lambda s: print(s), external=[stf])
    check("quant-only repository against upstream safetensors: %d bytes against %d" % (os.path.getsize(bq_), os.path.getsize(bqn)), os.path.getsize(bq_) < 0.5 * os.path.getsize(bqn))
    rq2 = os.path.join(d, "u-rq"); G.unpack(bq_, rq2, log=lambda s: None, external=[stf])
    check("quant-only repository against upstream safetensors: byte-identical", all(open(p, "rb").read() == open(os.path.join(rq2, os.path.basename(p)), "rb").read() for p in (gq4, gq8)))
    # the converter permuted the ROWS of a matrix (llama-architecture q / k): found from the data, stored, undone
    pr = rng.permutation(rows); stp = os.path.join(xd, "perm.safetensors")
    write_st(stp, [("model.layers.0.self_attn.q_proj.weight", ba[np.argsort(pr)], "BF16"), ("model.layers.0.mlp.up_proj.weight", bb, "BF16"), ("model.norm.weight", to_bf16(norm), "BF16")])
    bp_ = os.path.join(d, "u-perm.fdlg"); rp_ = G.pack([g16, gq4, gq8], bp_, log=lambda s: print(s), external=[stp]); byp = {x["file"]: x for x in rp_["files"]}
    check("rows in another order: the float file costs %.2f %% (%d bytes; with rows in place %d)" % (byp["u-f16.gguf"]["pct"], os.path.getsize(bp_), os.path.getsize(bs_)), byp["u-f16.gguf"]["pct"] < 3 and os.path.getsize(bp_) < os.path.getsize(bs_) + 2000)
    rpd = os.path.join(d, "u-rperm"); G.unpack(bp_, rpd, log=lambda s: None, external=[stp])
    check("rows in another order: byte-identical", all(open(p, "rb").read() == open(os.path.join(rpd, os.path.basename(p)), "rb").read() for p in (g16, gq4, gq8)))
    bpq = os.path.join(d, "u-permq.fdlg"); G.pack([gq4, gq8], bpq, log=lambda s: print(s), external=[stp])
    check("rows in another order, quant-only repository: %d bytes against %d alone" % (os.path.getsize(bpq), os.path.getsize(bqn)), os.path.getsize(bpq) < 0.5 * os.path.getsize(bqn))
    rpq = os.path.join(d, "u-rpermq"); G.unpack(bpq, rpq, log=lambda s: None, external=[stp])
    check("rows in another order, quant-only repository: byte-identical", all(open(p, "rb").read() == open(os.path.join(rpq, os.path.basename(p)), "rb").read() for p in (gq4, gq8)))
    # per-channel scales moved before export (Qwen's own fp16 GGUF files: an AWQ-style scale search): one factor a column
    csc = np.exp(rng.uniform(np.log(0.45), np.log(2.2), cols)).astype(np.float32)
    g16s = os.path.join(d, "s-f16.gguf"); write(g16s, [("a.weight", (fa * csc[None, :]).astype(np.float16), None, None), ("b.weight", fb.astype(np.float16), None, None), ("norm", norm, None, None)])
    bsn = os.path.join(d, "s-none.fdlg"); G.pack([g16s], bsn, log=lambda s: None)
    bss = os.path.join(d, "s-st.fdlg"); rss = G.pack([g16s], bss, log=lambda s: None, external=[stf])
    with open(bss, "rb") as fh: mss = G._manifest(fh)
    scs = [sg for x in mss["files"] for sg in x["segs"] if "cs" in sg]
    rsd = os.path.join(d, "s-rb"); G.unpack(bss, rsd, log=lambda s: None, external=[stf])
    check("column-scaled float against upstream: one tensor carries the scales, %d bytes against %d alone, byte-identical" % (os.path.getsize(bss), os.path.getsize(bsn)),
          len(scs) == 1 and scs[0]["cc"] == cols and os.path.getsize(bss) < 0.3 * os.path.getsize(bsn) and open(g16s, "rb").read() == open(os.path.join(rsd, "s-f16.gguf"), "rb").read())
    rsc = np.exp(rng.uniform(np.log(0.5), np.log(2.0), rows)).astype(np.float32)          # both sides rescaled (ffn_up between two scaled layers)
    g16t = os.path.join(d, "t-f16.gguf"); write(g16t, [("a.weight", ((fa * csc[None, :]) * rsc[:, None]).astype(np.float16), None, None), ("norm", norm, None, None)])
    btn = os.path.join(d, "t-none.fdlg"); G.pack([g16t], btn, log=lambda s: None); bts = os.path.join(d, "t-st.fdlg"); G.pack([g16t], bts, log=lambda s: None, external=[stf])
    with open(bts, "rb") as fh: mts = G._manifest(fh)
    tcs = [sg for x in mts["files"] for sg in x["segs"] if "rsc" in sg]; rtd = os.path.join(d, "t-rb"); G.unpack(bts, rtd, log=lambda s: None, external=[stf])
    check("row- and column-scaled float against upstream: row scales stored, %d bytes against %d alone, byte-identical" % (os.path.getsize(bts), os.path.getsize(btn)),
          len(tcs) == 1 and os.path.getsize(bts) < 0.3 * os.path.getsize(btn) and open(g16t, "rb").read() == open(os.path.join(rtd, "t-f16.gguf"), "rb").read())
    # Qwen3.5's converter reorders the V heads: the COLUMNS of ssm_out in head-sized blocks, the rows of attn_qkv's V part
    nbk = cols // 128; bperm = rng.permutation(nbk); cperm = (bperm[:, None] * 128 + np.arange(128)[None, :]).reshape(-1)
    rperm = np.arange(rows); h_ = rows // 2; rperm[h_:] = h_ + rng.permutation(rows - h_)                  # half the rows in place
    g16v = os.path.join(d, "v-f16.gguf"); write(g16v, [("a.weight", fa[:, cperm].astype(np.float16), None, None), ("b.weight", fb[rperm].astype(np.float16), None, None), ("norm", norm, None, None)])
    bvn = os.path.join(d, "v-none.fdlg"); G.pack([g16v], bvn, log=lambda s: None); bvs = os.path.join(d, "v-st.fdlg"); G.pack([g16v], bvs, log=lambda s: None, external=[stf], format2=True); bv7 = os.path.join(d, "v-7.fdlg"); G.pack([g16v], bv7, log=lambda s: None, external=[stf])
    with open(bvs, "rb") as fh: mvs = G._manifest(fh)
    sv = {sg.get("name"): sg for x in mvs["files"] for sg in x["segs"] if sg["k"] == "fx"}
    rvd = os.path.join(d, "v-rb"); G.unpack(bvs, rvd, log=lambda s: None, external=[stf])
    check("columns in another order and rows partly in another order: orders stored, container version %d, %d bytes against %d alone, byte-identical" % (mvs["version"], os.path.getsize(bvs), os.path.getsize(bvn)),
          "pq" in sv.get("a.weight", {}) and "pm" in sv.get("b.weight", {}) and mvs["version"] == 8 and os.path.getsize(bvs) < 0.2 * os.path.getsize(bvn)
          and open(g16v, "rb").read() == open(os.path.join(rvd, "v-f16.gguf"), "rb").read())
    rv7 = os.path.join(d, "v-7rb"); G.unpack(bv7, rv7, log=lambda s: None, external=[stf])
    with open(bv7, "rb") as fh: check("the same without format2=True: the frozen container version 7, byte-identical", G._manifest(fh)["version"] == 7 and open(g16v, "rb").read() == open(os.path.join(rv7, "v-f16.gguf"), "rb").read())
    with open(bvs, "rb") as fh: m7 = G._manifest(fh)
    m7["version"] = 7
    try: G._validate(m7, os.path.getsize(bvs)); ok7 = False
    except ValueError: ok7 = True
    check("a column order in a version-7 container is refused (it is format 2)", ok7)
    def refused_cs(change):
        with open(bss, "rb") as fh: man = G._manifest(fh)
        q = [g for x in man["files"] for g in x["segs"] if "cs" in g]; change(q)
        try: G._validate(man, os.path.getsize(bss)); return False
        except ValueError: return True
    check("column scales with a bad length field, a bad blob index or on a quantised segment are refused",
          refused_cs(lambda q: q[0].update(cc=0)) and refused_cs(lambda q: q[0].update(cs="x")) and refused_cs(lambda q: q[0].update(k="q")) and not refused_cs(lambda q: None))
    # laws="fast": K-type laws stored instead of predicted - a larger container, the same bytes back, no scale search on rebuild
    bfa = os.path.join(d, "u-fast.fdlg"); rfa = G.pack([g16, gq4, gq8], bfa, log=lambda s: None, external=[stf], laws="fast")
    with open(bfa, "rb") as fh: mfa = G._manifest(fh)
    check("laws='fast': no K-type law uses the full search (lawp 1), cheap laws still are predicted", all(sg.get("lawp") in (0, 2) for x in mfa["files"] for sg in x["segs"] if sg["k"] == "q" and sg["ty"] in ("Q4_K", "Q5_K", "Q6_K", "Q2_K", "Q3_K")) and any(sg.get("lawp") for x in mfa["files"] for sg in x["segs"] if sg["k"] == "q" and sg["ty"] == "Q8_0"))
    rfd = os.path.join(d, "u-rfast"); G.unpack(bfa, rfd, log=lambda s: None, external=[stf])
    check("laws='fast': byte-identical (%d bytes against %d with predicted laws)" % (os.path.getsize(bfa), os.path.getsize(bs_)), all(open(p, "rb").read() == open(os.path.join(rfd, os.path.basename(p)), "rb").read() for p in (g16, gq4, gq8)))
    try: G.pack([gq4], os.path.join(d, "u-x.fdlg"), log=lambda s: None, laws="quick"); check("an unknown laws value is refused", False)
    except ValueError: check("an unknown laws value is refused", True)
    bad = os.path.join(xd, "bad.safetensors"); open(bad, "wb").write(b"\x10\x00\x00\x00\x00\x00\x00\x00not json at all!")
    bb_ = os.path.join(d, "u-bad.fdlg"); G.pack([gq4, gq8], bb_, log=lambda s: None, external=[bad]); rb_ = os.path.join(d, "u-rbad"); G.unpack(bb_, rb_, log=lambda s: None, external=[bad])
    check("an unreadable safetensors file is harmless", all(open(p, "rb").read() == open(os.path.join(rb_, os.path.basename(p)), "rb").read() for p in (gq4, gq8)))
    check("an external file with a stored file's name is refused", refused(lambda: G.pack([e4, os.path.join(xd, "..", "e-q5_k_m.gguf")], os.path.join(d, "c.fdlg"), log=lambda s: None, external=[os.path.join(d, "ext", "e-q5_k_m.gguf")]), "name"))
# a pack that fails leaves no container behind
with tempfile.TemporaryDirectory() as d:
    LEGD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "legacy")
    if os.path.isdir(LEGD):
        def boom(s):
            if "l-q4_k" in str(s): raise RuntimeError("stop in the middle")
        bx = os.path.join(d, "half.fdlg")
        try: G.pack([os.path.join(LEGD, n) for n in ("l-f16.gguf", "l-q8_0.gguf", "l-q4_k.gguf")], bx, log=boom); failed = False
        except RuntimeError: failed = True
        check("a pack that fails leaves no half-written container", failed and not os.path.exists(bx))
# the command line: pack with an outside file, list, rank, rebuild
with tempfile.TemporaryDirectory() as d:
    import io, contextlib
    from mlcodec_gguf.__main__ import main as cli
    LEGD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "legacy"); f16, q8, q4 = (os.path.join(LEGD, n) for n in ("l-f16.gguf", "l-q8_0.gguf", "l-q4_k.gguf"))
    if os.path.isdir(LEGD):
        box = os.path.join(d, "c.fdlg"); buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli(["pack", box, q8, q4, "--external", f16, "--laws", "fast"]); cli(["info", box]); cli(["rank", q4, q8, f16]); cli(["unpack", box, os.path.join(d, "o"), "--external", f16])
        txt = buf.getvalue()
        check("command line: pack, info, rank, unpack", "needs  l-f16.gguf" in txt and "holds  l-q4_k.gguf" in txt and all(open(os.path.join(d, "o", os.path.basename(p)), "rb").read() == open(p, "rb").read() for p in (q8, q4)))
        try:
            with contextlib.redirect_stderr(io.StringIO()): cli(["unpack", box, os.path.join(d, "o2")]); code = 0
        except SystemExit as e: code = e.code
        check("command line: a missing outside file gives exit code 1", code == 1)
# containers written by the code before the file table had a checksum (trailer FDLGGUF1, versions 5 and 6) are still read
LEG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "legacy")
if os.path.isdir(LEG):
    with tempfile.TemporaryDirectory() as d:
        names = ("l-f16.gguf", "l-q8_0.gguf", "l-q4_k.gguf"); same = lambda od, ns: all(open(os.path.join(od, n), "rb").read() == open(os.path.join(LEG, n), "rb").read() for n in ns)
        o5 = os.path.join(d, "o5"); G.unpack(os.path.join(LEG, "v5.fdlg"), o5, log=lambda s: None)
        check("a version-5 container of the earlier format is rebuilt byte-identical", same(o5, names))
        o6 = os.path.join(d, "o6"); G.unpack(os.path.join(LEG, "v6.fdlg"), o6, log=lambda s: None, external=[os.path.join(LEG, "l-f16.gguf")])
        check("a version-6 container of the earlier format (outside file) is rebuilt byte-identical", same(o6, names[1:]) and sorted(os.listdir(o6)) == sorted(names[1:]))
else:
    print("[SKIP] legacy containers: tests/data/legacy is not in this copy")
# ---- codebook types in a repository: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S and IQ1_M next to the float file they came from
def near_cb(ref, ty, flip):
    """blocks of a codebook type that a quantiser could have made from ref: the coder's own choice for a random scale,
    a share `flip` of the rank codes moved to the second-nearest row"""
    from mlcodec_gguf import _ggufq as GQ
    cty = G._cty(ty); bs, wpb, nc = GQ.info(cty); n = ref.size // wpb; nsg = G.CBOOK[ty]; ns, f, a0, m, c, top = G.CBLAW[ty]; R = ref.reshape(n, wpb)
    blk = np.zeros((n, bs), np.uint8); M = G._cb_max(ty, R); db = G._cb_lawpred(ty, M, c)      # the law a quantiser would give,
    mu = G._cb_lawpred(ty, M, c, db) + (rng.random((n, ns)) < 0.3) * rng.choice([-1, 1], (n, ns))                      # a third of the multipliers one off
    G._cb_law_put(ty, blk, db, np.clip(mu, 0, top).astype(np.uint8))
    res = np.zeros((n, nc), np.int16); res[:, nsg:] = rng.random((n, nc - nsg)) < flip
    return GQ.decode(cty, blk, ref.reshape(n, wpb), res).reshape(-1)

with tempfile.TemporaryDirectory() as d:
    rows, cols = 32, 1024; names = ["IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M"]
    W = {ty: (rng.standard_normal((rows, cols)) * 0.02).astype(np.float32) for ty in names}
    f32 = os.path.join(d, "c-f32.gguf"); write(f32, [("%s.weight" % ty.lower(), W[ty], None, None) for ty in names])
    iq = os.path.join(d, "c-iq.gguf"); write(iq, [("%s.weight" % ty.lower(), near_cb(W[ty].reshape(-1), ty, 0.1), ty, (rows, cols)) for ty in names])
    jk = os.path.join(d, "c-junk.gguf"); write(jk, [("%s.weight" % ty.lower(), rng.integers(0, 256, rows * cols // 256 * G.BLOCK[ty][0], dtype=np.uint8), ty, (rows, cols)) for ty in names])
    box = os.path.join(d, "cb.fdlg"); r = G.pack([iq, jk, f32], box, log=lambda s: print(s)); by = {x["file"]: x for x in r["files"]}
    check("codebook-type file predicted from the float file (%.1f %% of its size)" % by["c-iq.gguf"]["pct"], by["c-iq.gguf"]["pct"] < 25)
    with open(box, "rb") as fh: cbs = [sg for x in G._manifest(fh)["files"] for sg in x["segs"] if sg.get("cb")]
    check("the law of all seven codebook tensors is coded against its prediction (law coding 3)", len(cbs) == 7 and all(sg.get("lawp") == 3 for sg in cbs))
    rb = os.path.join(d, "rb"); G.unpack(box, rb, log=lambda s: None)
    check("codebook-type repository rebuilt byte-identical (also random blocks)", all(open(p, "rb").read() == open(os.path.join(rb, os.path.basename(p)), "rb").read() for p in (f32, iq, jk)))
    # the codebook file alone, the float file named as an outside reference
    box2 = os.path.join(d, "cbx.fdlg"); r2 = G.pack([iq], box2, log=lambda s: None, external=[f32])
    rb2 = os.path.join(d, "rb2"); G.unpack(box2, rb2, external=[f32], log=lambda s: None)
    check("codebook-type file against an outside float file (%.1f %%), rebuilt byte-identical" % r2["files"][-1]["pct"],
          r2["files"][-1]["pct"] < 25 and open(iq, "rb").read() == open(os.path.join(rb2, "c-iq.gguf"), "rb").read())
    # an IQ3_S segment written the older way (residuals, no "cb" flag) is still read
    only = os.path.join(d, "c-iq3s.gguf"); write(only, [("iq3_s.weight", near_cb(W["IQ3_S"].reshape(-1), "IQ3_S", 0.1), "IQ3_S", (rows, cols))])
    f3 = os.path.join(d, "c3-f32.gguf"); write(f3, [("iq3_s.weight", W["IQ3_S"], None, None)])
    keep = dict(G.CBOOK); G.CBOOK.pop("IQ3_S")
    try:
        box3 = os.path.join(d, "old.fdlg"); r3 = G.pack([only, f3], box3, log=lambda s: None)
    finally:
        G.CBOOK.clear(); G.CBOOK.update(keep)
    rb3 = os.path.join(d, "rb3"); G.unpack(box3, rb3, log=lambda s: None)
    box4 = os.path.join(d, "new.fdlg"); r4 = G.pack([only, f3], box4, log=lambda s: None)
    check("IQ3_S coded the older way is still rebuilt byte-identical; the new coding is smaller (%.1f %% -> %.1f %%)" % (r3["files"][-1]["pct"], r4["files"][-1]["pct"]),
          open(only, "rb").read() == open(os.path.join(rb3, "c-iq3s.gguf"), "rb").read() and r4["files"][-1]["pct"] < r3["files"][-1]["pct"])
# ---- importance-matrix quants: the law predicted by ggml's matrix search, the matrix kept in the container
with tempfile.TemporaryDirectory() as d:
    import struct
    from mlcodec_gguf import _ggufq as GQ, imatrix as IMX
    rows, cols = 32, 1024; names = ["Q4_K", "Q5_K", "Q6_K", "Q3_K", "Q2_K"]
    W = {ty: (rng.standard_normal((rows, cols)) * 0.02).astype(np.float32) for ty in names}
    def matrix_file(path, seed):                # llama.cpp's legacy format: one positive number a column, a wide spread
        r2 = np.random.default_rng(seed)
        with open(path, "wb") as fh:
            fh.write(struct.pack("<i", len(names)))
            for ty in names:
                kb = ("%s.weight" % ty.lower()).encode(); v = (np.exp(r2.standard_normal(cols) * 2) * 7).astype(np.float32)
                fh.write(struct.pack("<i", len(kb)) + kb + struct.pack("<ii", 7, cols) + v.tobytes())
        return IMX.parse(open(path, "rb").read())
    mp = os.path.join(d, "imatrix.dat"); imx = matrix_file(mp, 11)
    check("importance-matrix file parsed (5 tensors, sum / calls)", imx is not None and sorted(imx) == sorted("%s.weight" % ty.lower() for ty in names) and imx["q4_k.weight"].shape == (cols,))
    check("other bytes are not taken for a matrix file", IMX.parse(b"GGUF" + bytes(64)) is None and IMX.parse(b"") is None)
    def near_w(ref, ty, qw, fz=0):              # blocks as ggml's matrix path makes them: its law, then the codes that law gives
        bs, wpb, laws, cs, (lo, hi) = G.BLOCK[ty]; n = ref.size // wpb; R = ref.reshape(n, wpb); blk = np.zeros((n, bs), np.uint8)
        GQ.lawput(ty, blk, GQ.lawpred_w(ty, R, G._qw_tile(qw, cols, 0, ref.size).reshape(n, wpb), fz=fz)[0])
        blk[:, cs] = G.code_bytes(G.predict(blk, R, ty), ty); return blk.reshape(-1)
    f32 = os.path.join(d, "w-f32.gguf"); write(f32, [("%s.weight" % ty.lower(), W[ty], None, None) for ty in names])
    wq = os.path.join(d, "w-q.gguf"); write(wq, [("%s.weight" % ty.lower(), near_w(W[ty].reshape(-1), ty, imx["%s.weight" % ty.lower()]), ty, (rows, cols)) for ty in names])
    plain = G.pack([wq, f32], os.path.join(d, "plain.fdlg"), log=lambda s: None)
    box = os.path.join(d, "imx.fdlg"); r = G.pack([wq, f32], box, log=lambda s: print(s), imatrix=mp)
    with open(box, "rb") as fh: man = G._manifest(fh)
    qs = [sg for x in man["files"] for sg in x["segs"] if sg.get("k") == "q"]
    by = {x["file"]: x for x in r["files"]}; bp = {x["file"]: x for x in plain["files"]}
    check("all five tensors take the matrix search (law coding 4), the matrix is in the container", len(qs) == 5 and all(sg.get("lawp") == 4 for sg in qs) and man["imatrix"]["name"] == "imatrix.dat")
    check("with the matrix the quant file is smaller (%.2f %% -> %.2f %%), its law exact for %.1f %% of the fields" % (bp["w-q.gguf"]["pct"], by["w-q.gguf"]["pct"], 100 * by["w-q.gguf"].get("law_zero", 0)),
          by["w-q.gguf"]["pct"] < 0.7 * bp["w-q.gguf"]["pct"] and by["w-q.gguf"].get("law_zero", 0) > 0.99)
    rb = os.path.join(d, "rb"); G.unpack(box, rb, log=lambda s: None)
    check("importance-matrix container rebuilt byte-identical", all(open(p, "rb").read() == open(os.path.join(rb, os.path.basename(p)), "rb").read() for p in (wq, f32)))
    # the same tensors as a build with fused multiply-adds makes them: the packer must find that build (its mask is kept)
    wz = os.path.join(d, "z-q.gguf"); write(wz, [("%s.weight" % ty.lower(), near_w(W[ty].reshape(-1), ty, imx["%s.weight" % ty.lower()], GQ.FZ_GCC), ty, (rows, cols)) for ty in names])
    boxz = os.path.join(d, "imxz.fdlg"); rz = G.pack([wz, f32], boxz, log=lambda s: None, imatrix=mp)
    with open(boxz, "rb") as fh: qz = [sg for x in G._manifest(fh)["files"] for sg in x["segs"] if sg.get("k") == "q"]
    differ = sum(open(wz, "rb").read()[i] != open(wq, "rb").read()[i] for i in range(0, os.path.getsize(wq), 7))
    rbz = os.path.join(d, "rbz"); G.unpack(boxz, rbz, log=lambda s: None)
    print("   fused-build masks kept per tensor: %s" % ", ".join("%s %s" % (sg["ty"], sg.get("fz", "none (both builds agree on it)")) for sg in qz))
    check("a fused-multiply-add build gives other laws (%d sampled bytes differ) and is recognised (mask kept), law exact %.1f %%, rebuilt byte-identical" % (differ, 100 * {x["file"]: x for x in rz["files"]}["z-q.gguf"].get("law_zero", 0)),
          differ > 0 and all(sg.get("lawp") == 4 for sg in qz) and sum(sg.get("fz") == format(GQ.FZ_GCC, "x") for sg in qz) >= 2 and {x["file"]: x for x in rz["files"]}["z-q.gguf"].get("law_zero", 0) > 0.99
          and open(wz, "rb").read() == open(os.path.join(rbz, "z-q.gguf"), "rb").read())
    # 32-weight types made with a matrix (Q4_0, Q5_0, Q4_1, Q5_1): the law AND the codes are those of ggml's matrix search,
    # whose weights use the sum of squares of the whole ROW; also the same Q4_0 blocks as a repacked (interleaved) file
    w32n = ["Q4_0", "Q5_0", "Q4_1", "Q5_1"]; W2 = {ty: (rng.standard_normal((rows, cols)) * 0.02).astype(np.float32) for ty in w32n}
    mp3 = os.path.join(d, "imatrix32.dat"); r3 = np.random.default_rng(13)
    with open(mp3, "wb") as fh:
        fh.write(struct.pack("<i", len(w32n)))
        for ty in w32n:
            kb = ("%s.weight" % ty.lower()).encode(); v = (np.exp(r3.standard_normal(cols) * 2) * 7).astype(np.float32)
            fh.write(struct.pack("<i", len(kb)) + kb + struct.pack("<ii", 5, cols) + v.tobytes())
    imx3 = IMX.parse(open(mp3, "rb").read())
    def near_w32(ref2d, ty, qw, fz):
        n = ref2d.size // 32; R = np.ascontiguousarray(ref2d.reshape(n, 32)); sig = GQ.rowsig(ref2d, fz)[np.arange(n) * 32 // cols]
        qt = G._qw_tile(qw, cols, 0, ref2d.size).reshape(n, 32); blk = np.zeros((n, G.BLOCK[ty][0]), np.uint8)
        GQ.lawput(ty, blk, GQ.lawpred_w32(ty, R, qt, sig, fz=fz)[0]); GQ.decode_w32(ty, blk, R, qt, sig, np.zeros((n, 32), np.int16), fz=fz)
        return blk
    made = {ty: near_w32(W2[ty], ty, imx3["%s.weight" % ty.lower()], GQ.FZ_GCC) for ty in w32n}
    f32w = os.path.join(d, "v-f32.gguf"); write(f32w, [("%s.weight" % ty.lower(), W2[ty], None, None) for ty in w32n])
    vq = os.path.join(d, "v-q.gguf"); write(vq, [("%s.weight" % ty.lower(), made[ty].reshape(-1), ty, (rows, cols)) for ty in w32n])
    vr = os.path.join(d, "v-q4_0_4_4.gguf"); write(vr, [("q4_0.weight", made["Q4_0"].reshape(-1), "Q4_0", (rows, cols))])
    raw = bytearray(open(vr, "rb").read())
    from mlcodec_gguf.gguf_parse import parse as _parse
    tq = [x for x in _parse(bytes(raw))["tensors"] if x[0] == "q4_0.weight"][0]
    raw[tq[3]:tq[3] + tq[4]] = G.interleave(made["Q4_0"], cols, 4, 4, 0x88).tobytes()
    at = raw.find(b"q4_0.weight") + len(b"q4_0.weight") + 4 + 16
    assert struct.unpack_from("<I", raw, at)[0] == 2; struct.pack_into("<I", raw, at, 31); open(vr, "wb").write(bytes(raw))
    pl32 = G.pack([vq, vr, f32w], os.path.join(d, "p32.fdlg"), log=lambda s: None)
    box32 = os.path.join(d, "m32.fdlg"); r32 = G.pack([vq, vr, f32w], box32, log=lambda s: None, imatrix=mp3)
    with open(box32, "rb") as fh: q32 = [sg for x in G._manifest(fh)["files"] for sg in x["segs"] if sg.get("k") == "q"]
    b32 = {x["file"]: x for x in r32["files"]}; p32 = {x["file"]: x for x in pl32["files"]}
    rb32 = os.path.join(d, "rb32"); G.unpack(box32, rb32, log=lambda s: None)
    check("32-weight types made with a matrix: law and codes from ggml's matrix search (%d segments, file %.2f %% -> %.2f %%, repacked file %.2f %% -> %.2f %%), rebuilt byte-identical"
          % (len(q32), p32["v-q.gguf"]["pct"], b32["v-q.gguf"]["pct"], p32["v-q4_0_4_4.gguf"]["pct"], b32["v-q4_0_4_4.gguf"]["pct"]),
          len(q32) == 5 and all(sg.get("lawp") == 4 and sg.get("cw") == 1 for sg in q32) and b32["v-q.gguf"]["pct"] < 0.3 * p32["v-q.gguf"]["pct"]
          and b32["v-q4_0_4_4.gguf"]["pct"] < 0.3 * p32["v-q4_0_4_4.gguf"]["pct"]
          and all(open(pp, "rb").read() == open(os.path.join(rb32, os.path.basename(pp)), "rb").read() for pp in (vq, vr, f32w)))
    # a repacked file in a repository WITHOUT a float file (its seat inside is a Q8_0 quant), the float named outside:
    # the repacked tensor must take the outside float too, or the matrix search cannot be used for it
    import gguf as _g2
    from gguf.constants import GGMLQuantizationType as _T2
    uq8 = os.path.join(d, "u-q8.gguf"); write(uq8, [("q4_0.weight", _g2.quants.quantize(W2["Q4_0"], _T2.Q8_0).reshape(-1), "Q8_0", (rows, cols))])
    ust = os.path.join(d, "up.safetensors"); write_st(ust, [("model.layers.0.q.weight", W2["Q4_0"], "F32")])
    boxu = os.path.join(d, "u.fdlg"); ru = G.pack([uq8, vr], boxu, log=lambda s: None, external=[ust], imatrix=mp3)
    with open(boxu, "rb") as fh: manu = G._manifest(fh)
    su = [sg for x in manu["files"] if x["name"] == "v-q4_0_4_4.gguf" for sg in x["segs"] if sg.get("k") == "q"]
    rbu = os.path.join(d, "rbu"); G.unpack(boxu, rbu, log=lambda s: None, external=[ust])
    check("a repacked tensor whose repository has no float takes the outside float and the matrix search (file %.2f %% of its size), rebuilt byte-identical" % {x["file"]: x for x in ru["files"]}["v-q4_0_4_4.gguf"]["pct"],
          len(su) == 1 and su[0].get("cw") == 1 and bool(manu["files"][su[0]["rf"]].get("ext")) and {x["file"]: x for x in ru["files"]}["v-q4_0_4_4.gguf"]["pct"] < 1.0
          and all(open(pp, "rb").read() == open(os.path.join(rbu, os.path.basename(pp)), "rb").read() for pp in (uq8, vr)))
    mp2 = os.path.join(d, "other.dat"); matrix_file(mp2, 12)                  # the matrix of another model: must not be used, must not hurt
    box2 = os.path.join(d, "imx2.fdlg"); r2 = G.pack([wq, f32], box2, log=lambda s: None, imatrix=mp2)
    with open(box2, "rb") as fh: q2 = [sg for x in G._manifest(fh)["files"] for sg in x["segs"] if sg.get("k") == "q"]
    rb2 = os.path.join(d, "rb2"); G.unpack(box2, rb2, log=lambda s: None)
    check("a wrong matrix is not used and nothing breaks", all(sg.get("lawp") != 4 for sg in q2) and open(wq, "rb").read() == open(os.path.join(rb2, "w-q.gguf"), "rb").read())
    # the same matrix in llama.cpp's GGUF format (sums and a count as two tensors): the same weights, the same container choices
    import gguf as _gg
    mg = os.path.join(d, "w.imatrix.gguf"); wr = _gg.GGUFWriter(mg, "imatrix"); r4 = np.random.default_rng(11)
    for ty in names:
        v = (np.exp(r4.standard_normal(cols) * 2) * 7).astype(np.float32)          # the sums written to the legacy file above (same seed)
        wr.add_tensor("%s.weight.in_sum2" % ty.lower(), v); wr.add_tensor("%s.weight.counts" % ty.lower(), np.array([7.0], np.float32))
    wr.add_tensor("empty.weight.in_sum2", np.ones(8, np.float32)); wr.add_tensor("empty.weight.counts", np.array([0.0], np.float32))
    wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_tensors_to_file(); wr.close()
    ig = IMX.parse(open(mg, "rb").read())
    check("a matrix file in GGUF format gives the same weights as the legacy file (sum / count in float32; count 0 -> 1)",
          ig is not None and all(np.array_equal(ig[k], imx[k]) for k in imx) and np.array_equal(ig["empty.weight"], np.ones(8, np.float32)))
    boxg = os.path.join(d, "imxg.fdlg"); rg = G.pack([wq, f32], boxg, log=lambda s: None, imatrix=mg)
    with open(boxg, "rb") as fh: mang = G._manifest(fh)
    rbg = os.path.join(d, "rbg"); G.unpack(boxg, rbg, log=lambda s: None)
    check("packed with the GGUF-format matrix: the matrix search is taken for all five tensors, rebuilt byte-identical",
          all(sg.get("lawp") == 4 for x in mang["files"] for sg in x["segs"] if sg.get("k") == "q") and mang["imatrix"]["name"] == "w.imatrix.gguf"
          and all(open(pp, "rb").read() == open(os.path.join(rbg, os.path.basename(pp)), "rb").read() for pp in (wq, f32)))
    try: G.pack([wq, f32], os.path.join(d, "bad.fdlg"), log=lambda s: None, imatrix=f32); ok = False
    except ValueError: ok = not os.path.exists(os.path.join(d, "bad.fdlg"))
    check("a file that is not a matrix is refused, no container left", ok)
    raw = bytearray(open(box, "rb").read()); a0, n0 = man["blobs"][man["imatrix"]["b"]]; raw[a0 + n0 // 2] ^= 0x10
    open(os.path.join(d, "dmg.fdlg"), "wb").write(raw); od = os.path.join(d, "od")
    try: G.unpack(os.path.join(d, "dmg.fdlg"), od, log=lambda s: None); ok = False
    except Exception: ok = not [x for x in (os.listdir(od) if os.path.isdir(od) else []) if x.endswith(".gguf")]
    check("a damaged matrix inside the container: refused, no file left", ok)
# ---- codebook types as ggml's quantiser makes them: the tensor is re-quantised exactly, only a patch list is stored
with tempfile.TemporaryDirectory() as d:
    import struct
    from mlcodec_gguf import _ggufq as GQ, imatrix as IMX
    rows, cols = 16, 1024; cx = list(GQ.CBX); st = list(GQ.CBX_STATIC); key = lambda ty: "%s.weight" % ty.lower()
    W = {ty: (rng.standard_normal((rows, cols)) * 0.02).astype(np.float32) for ty in cx + ["s" + ty for ty in st]}
    for a in W.values(): a.reshape(-1)[::97] = -2e-8      # an F16 file of the model holds -0 here: the stored sign tells which file the quantiser read
    mp = os.path.join(d, "imatrix.dat"); r2 = np.random.default_rng(21)
    with open(mp, "wb") as fh:
        fh.write(struct.pack("<i", len(cx)))
        for ty in cx:
            kb = key(ty).encode(); v = (np.exp(r2.standard_normal(cols) * 2) * 7).astype(np.float32)
            fh.write(struct.pack("<i", len(kb)) + kb + struct.pack("<ii", 7, cols) + v.tobytes())
    imx = IMX.parse(open(mp, "rb").read())
    wpb = lambda ty: G.BLOCK[ty][1]                        # 256 weights a block, 32 for IQ4_NL
    tile = lambda ty: G._qw_tile(imx[key(ty)], cols, 0, rows * cols).reshape(-1, wpb(ty))
    made = {ty: GQ.requant(ty, G._h16(W[ty]).reshape(-1, wpb(ty)), tile(ty), None, GQ.FZ_GCC, GQ.GZ_ALL) for ty in cx}      # a fused build reading an F16 file
    made["IQ2_S"] = made["IQ2_S"].copy(); made["IQ2_S"][[3, 17, 40]] = rng.integers(0, 256, (3, made["IQ2_S"].shape[1]), dtype=np.uint8)   # three blocks no quantiser wrote
    stat = {ty: GQ.requant(ty, W["s" + ty].reshape(-1, wpb(ty)), None, None, 0, 0) for ty in st}                              # a plain build, no matrix
    f32 = os.path.join(d, "x-f32.gguf"); write(f32, [(key(ty), W[ty], None, None) for ty in cx] + [("s" + key(ty), W["s" + ty], None, None) for ty in st])
    xq = os.path.join(d, "x-q.gguf"); write(xq, [(key(ty), made[ty].reshape(-1), ty, (rows, cols)) for ty in cx])
    xs = os.path.join(d, "x-s.gguf"); write(xs, [("s" + key(ty), stat[ty].reshape(-1), ty, (rows, cols)) for ty in st])
    files = [xq, xs, f32]; same = lambda out: all(open(pp, "rb").read() == open(os.path.join(out, os.path.basename(pp)), "rb").read() for pp in files)
    segs_of = lambda box: {sg["name"]: sg for x in G._manifest(open(box, "rb"))["files"] for sg in x["segs"] if sg.get("k") == "q"}
    box = os.path.join(d, "cx.fdlg"); r = G.pack(files, box, log=lambda s: None, imatrix=mp); sg = segs_of(box); by = {x["file"]: x for x in r["files"]}
    check("all nine matrix-made tensors of the re-quantised types are rebuilt by the quantiser: the build mask and the F16 reading are found (file %.3f %% of its size)" % by["x-q.gguf"]["pct"],
          all(sg[key(ty)].get("cx") == 1 and sg[key(ty)].get("fz") == format(GQ.FZ_GCC, "x") and sg[key(ty)].get("gz") == format(GQ.GZ_ALL, "x") and sg[key(ty)].get("h16") == 1 for ty in cx)
          and by["x-q.gguf"]["pct"] < 2.0)       # the three foreign blocks are most of what is left
    check("codebook tensors quantised without a matrix are re-quantised exactly too (file %.3f %% of its size)" % by["x-s.gguf"]["pct"],
          all(sg["s" + key(ty)].get("cx") == 2 and "h16" not in sg["s" + key(ty)] for ty in st) and by["x-s.gguf"]["pct"] < 0.5)
    rb = os.path.join(d, "rb"); G.unpack(box, rb, log=lambda s: None)
    rb1 = os.path.join(d, "rb1"); G.unpack(box, rb1, log=lambda s: None, threads=1)
    check("re-quantised container rebuilt byte-identical, with any number of threads, also the three blocks no quantiser wrote", same(rb) and same(rb1))
    box2 = os.path.join(d, "nomx.fdlg"); r2_ = G.pack(files, box2, log=lambda s: None); sg2 = segs_of(box2); rb2 = os.path.join(d, "rb2"); G.unpack(box2, rb2, log=lambda s: None)
    check("without the matrix those tensors are coded the older way (file %.1f %%), the no-matrix ones still exactly; rebuilt byte-identical" % {x["file"]: x for x in r2_["files"]}["x-q.gguf"]["pct"],
          all("cx" not in sg2[key(ty)] and (bool(sg2[key(ty)].get("cb")) == (ty in G.CBOOK)) for ty in cx) and all(sg2["s" + key(ty)].get("cx") == 2 for ty in st) and same(rb2))
    box3 = os.path.join(d, "fast.fdlg"); G.pack(files, box3, log=lambda s: None, imatrix=mp, laws="fast"); sg3 = segs_of(box3); rb3 = os.path.join(d, "rb3"); G.unpack(box3, rb3, log=lambda s: None)
    check('laws="fast" does not run the quantiser again, rebuilt byte-identical', all("cx" not in v for v in sg3.values()) and same(rb3))
    # the outside float with its ROWS in another order (some upstream files are like that): the row order is stored once
    # and the tensor is still re-quantised (found on a real repository: the reader's own check refused such a segment)
    perm = rng.permutation(rows); pst = os.path.join(d, "perm.safetensors"); write_st(pst, [("model.layers.0.s.weight", np.ascontiguousarray(W["sIQ3_S"][perm]), "F32")])
    xp = os.path.join(d, "x-p.gguf"); write(xp, [("s" + key("IQ3_S"), stat["IQ3_S"].reshape(-1), "IQ3_S", (rows, cols))])
    boxp = os.path.join(d, "perm.fdlg"); G.pack([xp], boxp, log=lambda s: None, external=[pst]); sgp = segs_of(boxp)["s" + key("IQ3_S")]
    rbp = os.path.join(d, "rbp"); G.unpack(boxp, rbp, log=lambda s: None, external=[pst])
    check("a tensor whose outside float has its rows in another order is still re-quantised (row order kept), rebuilt byte-identical",
          sgp.get("cx") == 2 and "pm" in sgp and open(xp, "rb").read() == open(os.path.join(rbp, "x-p.gguf"), "rb").read())
    def refused(change):
        with open(box, "rb") as fh: man = G._manifest(fh)
        q = [g for x in man["files"] for g in x["segs"] if g.get("cx")]; change(q)
        try: G._validate(man, os.path.getsize(box)); return False
        except ValueError: return True
    check("a re-quantised segment with an unknown kind, a bad mask, another type or law fields is refused",
          refused(lambda q: q[0].update(cx=3)) and refused(lambda q: q[0].update(gz="xyz")) and refused(lambda q: q[0].update(ty="Q4_K")) and refused(lambda q: q[0].update(law=0))
          and refused(lambda q: q[0].update(h16=2)) and refused(lambda q: [g for g in q if g["cx"] == 2][0].update(ty="IQ2_XS")) and not refused(lambda q: None))
    # the rebuild hint (pack(hints=True)): the IQ2 / IQ3 tensors carry the winning scale candidates, the rest is unchanged
    boxh = os.path.join(d, "hint.fdlg"); G.pack(files, boxh, log=lambda s: None, imatrix=mp, hints=True); sgh = segs_of(boxh)
    rbh = os.path.join(d, "rbh"); G.unpack(boxh, rbh, log=lambda s: None); rbh1 = os.path.join(d, "rbh1"); G.unpack(boxh, rbh1, log=lambda s: None, threads=1)
    hinted = sorted(n for n, v in sgh.items() if "hint" in v); want = sorted([key(ty) for ty in cx if ty in GQ.HINT] + ["s" + key(ty) for ty in st if ty in GQ.HINT])
    check("hints=True: exactly the IQ2 / IQ3 re-quantised tensors carry a hint (%d), the container is larger (%d -> %d bytes), rebuilt byte-identical with any number of threads"
          % (len(hinted), os.path.getsize(box), os.path.getsize(boxh)), hinted == want and os.path.getsize(boxh) > os.path.getsize(box) and same(rbh) and same(rbh1))
    def refused_h(change):
        with open(boxh, "rb") as fh: man = G._manifest(fh)
        q = [g for x in man["files"] for g in x["segs"] if "hint" in g]; change(q)
        try: G._validate(man, os.path.getsize(boxh)); return False
        except ValueError: return True
    check("a hint on a type without one, a hint that is no blob index, or one out of range is refused",
          refused_h(lambda q: q[0].update(ty="IQ4_XS")) and refused_h(lambda q: q[0].update(hint="x")) and refused_h(lambda q: q[0].update(hint=10 ** 6)) and not refused_h(lambda q: None))
    # a container of an older pack: its IQ3_S hints are 16 a block (the C routine strides 8), laid out by that pack's thread
    # split; the reader drops them and runs the full search (made here the way those packs made them: HINT said 16)
    GQ.HINT["IQ3_S"] = 16
    try: boxo = os.path.join(d, "hint-old.fdlg"); G.pack(files, boxo, log=lambda s: None, imatrix=mp, hints=True)
    finally: GQ.HINT["IQ3_S"] = 8
    sgo = segs_of(boxo); rbo = os.path.join(d, "rbo"); G.unpack(boxo, rbo, log=lambda s: None); rbo1 = os.path.join(d, "rbo1"); G.unpack(boxo, rbo1, log=lambda s: None, threads=1)
    check("an older pack's IQ3_S hint (16 a block) is still read: dropped, the full search runs, rebuilt byte-identical with any number of threads",
          "hint" in sgo["s" + key("IQ3_S")] and same(rbo) and same(rbo1))
# ---- the PrismML fork's ternary packings (Q2_0 id 42, PQ2_0 id 142, PTQ1_0 id 143): one code, three files
def write_raw(path, tensors, align=32):
    """a minimal GGUF v3 file with raw tensors of any type id: [(name, dims, type id, bytes)]"""
    import struct as S
    def st(b): return S.pack("<Q", len(b)) + b
    head = b"GGUF" + S.pack("<IQQ", 3, len(tensors), 1) + st(b"general.architecture") + S.pack("<I", 8) + st(b"llama"); off = 0; offs = []
    for name, dims, tid, raw in tensors:
        offs.append(off); head += st(name.encode()) + S.pack("<I", len(dims)) + S.pack("<%dQ" % len(dims), *dims) + S.pack("<IQ", tid, off); off += -(-len(raw) // align) * align
    head += b"\0" * (-len(head) % align)
    with open(path, "wb") as f:
        f.write(head)
        for (name, dims, tid, raw) in tensors: f.write(raw + b"\0" * (-len(raw) % align))
with tempfile.TemporaryDirectory() as d:
    r_ = np.random.default_rng(31); rows, cols = 24, 512
    codes = r_.choice([0, 1, 2], size=rows * cols, p=[0.3, 0.4, 0.3]).astype(np.uint8); codes[: 2 * 64] = 1       # two all-zero 64-groups
    d64 = np.repeat(np.abs(r_.standard_normal(rows * cols // 128) * 0.02 + 0.01).astype(np.float16).view(np.uint16), 2)
    raws = {ty: G._tern_encode(ty, codes, d64) for ty in G.TERN}
    raws2 = {ty: G._tern_encode(ty, np.roll(codes, 777), np.roll(d64, 6)) for ty in G.TERN}      # a second, different tensor
    rt = {ty: G._tern_decode(ty, raws[ty]) for ty in G.TERN}
    check("ternary packings: every type decodes to the codes it was made from",
          all(np.array_equal(rt[ty][0], codes) for ty in G.TERN) and np.array_equal(rt["PTQ1_0"][1], rt["PQ2_0"][1]))
    files = []
    for ty, tid in (("Q2_0", 42), ("PQ2_0", 142), ("PTQ1_0", 143)):
        p_ = os.path.join(d, "t-%s.gguf" % ty.lower()); write_raw(p_, [("blk.0.ffn_up.weight", (cols, rows), tid, raws[ty]), ("blk.0.attn_q.weight", (cols, rows), tid, raws2[ty])]); files.append(p_)
    bz = os.path.join(d, "tern-zstd.fdlg"); bx = os.path.join(d, "tern.fdlg")
    import zstandard as zs_; alone = sum(len(zs_.ZstdCompressor(level=9).compress(open(p_, "rb").read())) for p_ in files)
    G.pack(files, bx, log=lambda s: None); rb = os.path.join(d, "tern-rb"); G.unpack(bx, rb, log=lambda s: None)
    with open(bx, "rb") as fh: man = G._manifest(fh)
    ntc = sum(1 for x in man["files"] for sg in x["segs"] if sg["k"] == "tc")
    check("ternary packings: two of three files repacked from the third (%d segments), %d bytes against %d with zstd, byte-identical" % (ntc, os.path.getsize(bx), alone),
          ntc == 4 and os.path.getsize(bx) < 0.6 * alone and all(open(p_, "rb").read() == open(os.path.join(rb, os.path.basename(p_)), "rb").read() for p_ in files))
    rb1 = os.path.join(d, "tern-rb1"); want = [os.path.basename(p_) for p_ in files if "ptq1" in p_][0]; G.unpack(bx, rb1, names=[want], log=lambda s: None)
    check("ternary packings: a repacked file alone is rebuilt with its source", os.listdir(rb1) == [want] and open(os.path.join(rb1, want), "rb").read() == open(os.path.join(d, want), "rb").read())
    def refused_t(change):
        with open(bx, "rb") as fh: m_ = G._manifest(fh)
        q = [g for x in m_["files"] for g in x["segs"] if g["k"] == "tc"]; change(q, m_)
        try: G._validate(m_, os.path.getsize(bx)); return False
        except ValueError: return True
    check("ternary packings: an unknown segment kind, a bad type or a seat pointer to itself is refused",
          refused_t(lambda q, m_: q[0].update(k="zz")) and refused_t(lambda q, m_: q[0].update(ty="Q4_K")) and refused_t(lambda q, m_: q[0].update(rt="F16")) and not refused_t(lambda q, m_: None))
    # an outside file's header as the dictionary for the first file's own header (container version 8). A real repo's
    # remainder is its reference header, 18-32 % of a packed container, nearly all of it the tokenizer tables, which
    # are byte-identical across uploaders and across the sizes of one family (measured 2026-12-17).
    def write_tok(path, tensors, ntok, seed):
        import gguf
        from gguf.constants import GGMLQuantizationType as T
        r_ = np.random.default_rng(seed)
        toks = ["tok%06d%s" % (i, "".join(chr(97 + c) for c in r_.integers(0, 26, 6))) for i in range(ntok)]
        w = gguf.GGUFWriter(path, "llama"); w.add_name("fake"); w.add_tokenizer_model("gpt2")
        w.add_token_list(toks); w.add_token_merges(["%s %s" % (toks[i], toks[i + 1]) for i in range(0, ntok - 1, 2)])
        w.add_token_types([1] * ntok)
        for name, arr, ty, shape in tensors:
            if ty is None: w.add_tensor(name, arr)
            else: w.add_tensor(name, np.ascontiguousarray(arr).view(np.uint8).reshape(shape[0], -1), raw_dtype=T[ty])
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    hd = os.path.join(d, "hdr"); os.makedirs(hd)
    hrows, hcols = 8, 1024
    hwa = rng.standard_normal((hrows, hcols)).astype(np.float16); hnorm = rng.standard_normal(hcols).astype(np.float32)
    hq4 = near(hwa.astype(np.float32).reshape(-1), "Q4_K", 0.01); hq5 = near(hwa.astype(np.float32).reshape(-1), "Q5_K", 0.0)
    hx = os.path.join(hd, "base-tok-f16.gguf")                       # the outside file: the same tokenizer, 20000 tokens
    write_tok(hx, [("a.weight", hwa, None, None), ("norm", hnorm, None, None)], 20000, 7)
    h4 = os.path.join(d, "h-q4_k_m.gguf"); h5 = os.path.join(d, "h-q5_k_m.gguf")
    write_tok(h4, [("a.weight", hq4, "Q4_K", (hrows, hcols)), ("norm", hnorm, None, None)], 20000, 7)
    write_tok(h5, [("a.weight", hq5, "Q5_K", (hrows, hcols)), ("norm", hnorm, None, None)], 20000, 7)
    hdr_bytes = min(t[3] for t in G._tensors(h4))
    bh_n = os.path.join(d, "hdr-none.fdlg"); bh_x = os.path.join(d, "hdr-ext.fdlg")
    rh_n = G.pack([h4, h5], bh_n, log=lambda s_: None); rh_x = G.pack([h4, h5], bh_x, log=lambda s_: print(s_), external=[hx], format2=True)
    on = rh_n["files"][0]["parts"].get("other", 0) * rh_n["files"][0]["size"] / 100.0
    ox = rh_x["files"][0]["parts"].get("other", 0) * rh_x["files"][0]["size"] / 100.0
    with open(bh_x, "rb") as fh_: mh = G._manifest(fh_)
    check("outside header: the first file's %d-byte header costs %.0f bytes against %.0f on its own" % (hdr_bytes, ox, on), ox < 0.2 * on)
    check("outside header: named in the file table, container version %d" % mh["version"],
          mh["version"] == 8 and mh["files"][mh["xdict"]]["name"] == "base-tok-f16.gguf" and mh["files"][mh["xdict"]].get("ext")
          and any(g.get("d") == 2 for g in mh["files"][0]["segs"]))
    rbh = os.path.join(d, "hdr-rb"); G.unpack(bh_x, rbh, log=lambda s_: None, external=[hx])
    check("outside header: byte-identical", all(open(p_, "rb").read() == open(os.path.join(rbh, os.path.basename(p_)), "rb").read() for p_ in (h4, h5)))
    rbh1 = os.path.join(d, "hdr-rb1"); G.unpack(bh_x, rbh1, ["h-q5_k_m.gguf"], log=lambda s_: None, external=[hx], check_external="first")
    check("outside header: the second file alone, whose own header dictionary is the first file's",
          os.listdir(rbh1) == ["h-q5_k_m.gguf"] and open(h5, "rb").read() == open(os.path.join(rbh1, "h-q5_k_m.gguf"), "rb").read())
    def refused_h(fn, word):
        try: fn(); return False
        except ValueError as e_: return word in str(e_)
    check("outside header: unpacking without that file is refused, naming it",
          refused_h(lambda: G.unpack(bh_x, os.path.join(d, "hdr-no"), log=lambda s_: None), "base-tok-f16.gguf"))
    with open(bh_x, "rb") as fh_: mbad = G._manifest(fh_)
    mbad["xdict"] = None
    check("outside header: a gap coded against a header the container does not name is refused",
          refused_h(lambda: G._validate(mbad, os.path.getsize(bh_x)), "outside header"))
print("gguf repo tests %s" % ("passed" if not FAILS else "FAILED: " + ", ".join(FAILS)))
sys.exit(1 if FAILS else 0)
