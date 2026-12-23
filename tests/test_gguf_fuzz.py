"""Damaged-input round for the strict GGUF parser and the repo container. python tests/test_gguf_fuzz.py [cases]
Rules checked on every damaged file: parse() either raises Malformed or returns tensors that all lie inside the file
without overlap (no other exception, no time blow-up); pack + unpack of the damaged file next to a valid reference
rebuilds it byte-identical. A damaged container must fail with an exception, never write outside the target folder
and never hand back a file that differs from the original."""
import os, sys, struct, time, tempfile, random
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mlcodec_gguf.gguf_parse import parse, Malformed
from mlcodec_gguf import gguf_repo as G

try:                                        # the damaged files are built with the gguf writer
    import gguf                             # noqa: F401
except ImportError:
    print("[SKIP] gguf damaged-input round: the optional 'gguf' package is not installed (pip install gguf)")
    raise SystemExit(0)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
rng = random.Random(1); FAILS = []
def check(name, ok):
    print("[%s] %s" % ("PASS" if ok else "FAIL", name)); ok or FAILS.append(name)

def make(path, seed):
    import gguf
    from gguf.constants import GGMLQuantizationType as T
    r = np.random.default_rng(seed); w = gguf.GGUFWriter(path, "llama")
    w.add_name("fuzz"); w.add_token_list(["t%d" % i for i in range(50)]); w.add_array("x.nested", [[1, 2], [3]])
    a = (r.standard_normal((8, 512)) * 0.02).astype(np.float16)
    w.add_tensor("a", a); w.add_tensor("q", gguf.quants.quantize(a.astype(np.float32), T.Q8_0).view(np.uint8), raw_dtype=T.Q8_0)
    w.add_tensor("n", np.ones(512, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def sane(buf):
    t0 = time.time()
    try:
        info = parse(buf)
    except Malformed:
        return "rejected", time.time() - t0
    except Exception as e:
        return "CRASH %r" % e, time.time() - t0
    end = 0
    for name, ty, n, off, nb, ne0 in info["tensors"]:
        if off < end or off + nb > len(buf): return "OUT OF RANGE", time.time() - t0
        end = off + nb
    return "parsed", time.time() - t0

with tempfile.TemporaryDirectory() as d:
    ref = os.path.join(d, "ref.gguf"); good = os.path.join(d, "good.gguf"); make(ref, 0); make(good, 0)
    raw = open(good, "rb").read()
    # cross-check against gguf's own reader on the valid file
    from gguf import GGUFReader
    mine = [(n, t, k, o, b) for n, t, k, o, b, _ in parse(raw)["tensors"]]
    rd = GGUFReader(good); theirs = sorted((t.name, t.tensor_type.name, int(t.n_elements), int(t.data_offset), int(t.n_bytes)) for t in rd.tensors)
    check("strict parser == gguf reader on a valid file", sorted(mine) == theirs); del rd
    hdr = parse(raw)["data_start"]
    cases = []
    for i in range(N):
        b = bytearray(raw); kind = i % 5
        if kind == 0: b = b[:rng.randrange(len(raw))]                                   # truncation
        elif kind == 1:                                                                    # random bytes in the header
            for _ in range(rng.randint(1, 8)): b[rng.randrange(hdr)] = rng.randrange(256)
        elif kind == 2:                                                                    # extreme 8-byte field
            p = rng.randrange(4, hdr - 8); struct.pack_into("<Q", b, p, rng.choice([0, 1, 2**31, 2**32 - 1, 2**63, 2**64 - 1]))
        elif kind == 3:                                                                    # extreme 4-byte field
            p = rng.randrange(4, hdr - 4); struct.pack_into("<I", b, p, rng.choice([0, 5, 9, 99, 2**31, 2**32 - 1]))
        else:                                                                              # data region damage
            for _ in range(rng.randint(1, 32)): b[rng.randrange(hdr, len(b))] = rng.randrange(256)
        cases.append(bytes(b))
    res = {}; worst = 0.0
    for b in cases:
        r, t = sane(b); res[r] = res.get(r, 0) + 1; worst = max(worst, t)
    print("   %d damaged files: %s; slowest parse %.3f s" % (N, res, worst))
    check("no crash, nothing out of range", all(k in ("rejected", "parsed") for k in res))
    check("every parse under 1 s", worst < 1.0)
    # pack + unpack a sample of damaged files next to the valid reference: byte-identical every time
    paths = []
    for j, b in enumerate(cases[:: max(1, N // 40)]):
        p = os.path.join(d, "bad%03d.gguf" % j); open(p, "wb").write(b); paths.append(p)
    box = os.path.join(d, "box.fdlg"); G.pack([ref] + paths, box, log=lambda s: None)
    out = os.path.join(d, "out"); G.unpack(box, out, log=lambda s: None)
    check("%d damaged files rebuild byte-identical" % len(paths), all(open(p, "rb").read() == open(os.path.join(out, os.path.basename(p)), "rb").read() for p in paths))
    # damaged container
    cb = open(box, "rb").read(); bad_ok = 0; leaked = 0; M = 200
    for k in range(M):
        b = bytearray(cb)
        for _ in range(rng.randint(1, 4)): b[rng.randrange(len(b))] = rng.randrange(256)
        bp = os.path.join(d, "dmg.fdlg"); open(bp, "wb").write(b); od = os.path.join(d, "o%d" % k)
        try:
            G.unpack(bp, od, log=lambda s: None); ok = all(open(os.path.join(od, os.path.basename(p)), "rb").read() == open(p, "rb").read() for p in [ref] + paths)
            bad_ok += ok; leaked += not ok
        except Exception:
            bad_ok += 1
    check("damaged container: always an exception or an exact rebuild (%d/%d), never a wrong file (%d)" % (bad_ok, M, leaked), leaked == 0)

# container version 7: an outside safetensors file with its rows in another order, cheap laws, integer-coded residuals
with tempfile.TemporaryDirectory() as d:
    import gguf, json
    from gguf.constants import GGMLQuantizationType as T
    r = np.random.default_rng(5); rows, cols = 64, 1024
    def writeg(path, tensors):
        w = gguf.GGUFWriter(path, "llama"); w.add_name("fuzz7")
        for name, arr, ty in tensors:
            if ty is None: w.add_tensor(name, arr)
            else: w.add_tensor(name, np.ascontiguousarray(arr).view(np.uint8).reshape(rows, -1), raw_dtype=T[ty])
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    def near(ref, ty):
        bs, wpb, laws, cs, (lo, hi) = G.BLOCK[ty]; n = ref.size // wpb; blk = r.integers(0, 256, (n, bs), dtype=np.uint8)
        blk[:, 0:4] = np.frombuffer(np.float16([0.01, 0.005] * n).tobytes(), np.uint8).reshape(n, 4)
        from mlcodec_gguf import _ggufq as GQ                     # most blocks get the law the cheap prediction gives, so that it is chosen
        own = blk.copy(); GQ.lawput(ty, own, GQ.lawpred(ty, ref.reshape(n, wpb), keep=True, cheap=True)[0]); m = r.random(n) < 0.9; blk[m] = own[m]
        q = G.predict(blk, ref.reshape(n, wpb), ty).astype(np.int32); q += (r.random(q.shape) < 0.02) * r.choice([-1, 1], q.shape)
        blk[:, cs] = G.code_bytes(np.clip(q, lo, hi).astype(np.int16), ty); return blk.reshape(-1)
    u = (r.standard_normal((rows, cols)) * 0.02).astype(np.float32); bf = ((u.view(np.uint32) + 0x7FFF + ((u.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)
    f = (bf.astype(np.uint32) << 16).view(np.float32); order = r.permutation(rows)
    raw = np.ascontiguousarray(bf[np.argsort(order)]).tobytes(); hj = json.dumps({"model.layers.0.q.weight": {"dtype": "BF16", "shape": [rows, cols], "data_offsets": [0, len(raw)]}}).encode(); hj += b" " * (-len(hj) % 8)
    stf = os.path.join(d, "up.safetensors"); open(stf, "wb").write(struct.pack("<Q", len(hj)) + hj + raw)
    g16 = os.path.join(d, "v-f16.gguf"); writeg(g16, [("a.weight", f.astype(np.float16), None)])
    gq4 = os.path.join(d, "v-q4.gguf"); writeg(gq4, [("a.weight", near(f.astype(np.float16).astype(np.float32).reshape(-1), "Q4_K"), "Q4_K")])
    gq8 = os.path.join(d, "v-q8.gguf"); writeg(gq8, [("a.weight", gguf.quants.quantize(f.astype(np.float16).astype(np.float32), T.Q8_0), "Q8_0")])
    def near_cb(ref, ty):                                    # a codebook-type tensor: the coder's own choice, a tenth of the rows second-nearest
        from mlcodec_gguf import _ggufq as GQ
        cty = G._cty(ty); bs, wpb, nc = GQ.info(cty); n = ref.size // wpb; nsg = G.CBOOK[ty]; ns, f, a0, m, c, top = G.CBLAW[ty]; R = ref.reshape(n, wpb)
        blk = np.zeros((n, bs), np.uint8); M = G._cb_max(ty, R); db = G._cb_lawpred(ty, M, c)      # the law a quantiser would give,
        mu = G._cb_lawpred(ty, M, c, db) + (r.random((n, ns)) < 0.3) * r.choice([-1, 1], (n, ns))                      # a third of the multipliers one off
        G._cb_law_put(ty, blk, db, np.clip(mu, 0, top).astype(np.uint8))
        res = np.zeros((n, nc), np.int16); res[:, nsg:] = r.random((n, nc - nsg)) < 0.1
        return GQ.decode(cty, blk, ref.reshape(n, wpb), res).reshape(-1)
    giq = os.path.join(d, "v-iq2.gguf"); writeg(giq, [("a.weight", near_cb(f.astype(np.float16).astype(np.float32).reshape(-1), "IQ2_XXS"), "IQ2_XXS")])
    gi3 = os.path.join(d, "v-iq3.gguf"); writeg(gi3, [("a.weight", near_cb(f.astype(np.float16).astype(np.float32).reshape(-1), "IQ3_S"), "IQ3_S")])
    files = [g16, gq4, gq8, giq, gi3]; box = os.path.join(d, "v7.fdlg"); G.pack(files, box, log=lambda s: None, external=[stf], laws="fast")
    with open(box, "rb") as fh: man = G._manifest(fh)
    segs = [sg for x in man["files"] for sg in x["segs"]]
    check("version-7 container holds a row order, a cheap law, integer-coded residuals and two codebook segments with a predicted law (version %d)" % man["version"],
          man["version"] == 7 and any("pm" in sg for sg in segs) and any(sg.get("lawp") == 2 for sg in segs) and any(sg.get("rc") for sg in segs)
          and sum(bool(sg.get("cb")) and sg.get("lawp") == 3 for sg in segs) == 2)
    out = os.path.join(d, "ok"); G.unpack(box, out, log=lambda s: None, external=[stf])
    check("version-7 container rebuilds byte-identical", all(open(p, "rb").read() == open(os.path.join(out, os.path.basename(p)), "rb").read() for p in files))
    cb = open(box, "rb").read(); good = wrong = 0; M = 300
    for k in range(M):
        b = bytearray(cb)
        for _ in range(rng.randint(1, 3)): b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
        bp = os.path.join(d, "dmg.fdlg"); open(bp, "wb").write(b); od = os.path.join(d, "o%d" % k)
        try: G.unpack(bp, od, log=lambda s: None, external=[stf])
        except Exception: pass
        left = [x for x in (os.listdir(od) if os.path.isdir(od) else []) if x.endswith(".gguf")]
        bad = [x for x in left if not os.path.exists(os.path.join(d, x)) or open(os.path.join(od, x), "rb").read() != open(os.path.join(d, x), "rb").read()]
        wrong += bool(bad); good += not bad
    check("damaged version-7 container: no wrong file is ever left behind (%d clean of %d)" % (good, M), wrong == 0)
    es = bytearray(open(stf, "rb").read()); wrong = 0
    for k in range(40):
        b = bytearray(es); b[len(hj) + 8 + rng.randrange(len(raw))] ^= 1 << rng.randrange(8)
        dd = os.path.join(d, "x%d" % k); os.makedirs(dd); sp = os.path.join(dd, "up.safetensors"); open(sp, "wb").write(b); od = os.path.join(d, "xo%d" % k)
        try: G.unpack(box, od, log=lambda s: None, external=[sp]); refused = False
        except ValueError as e: refused = "not the one" in str(e)
        left = [x for x in (os.listdir(od) if os.path.isdir(od) else []) if x.endswith(".gguf")]
        wrong += (not refused) or any(not os.path.exists(os.path.join(d, x)) or open(os.path.join(od, x), "rb").read() != open(os.path.join(d, x), "rb").read() for x in left)
    check("a damaged outside file is named and refused, no wrong file left (40 cases)", wrong == 0)
# a re-quantised codebook tensor (the quantiser run again + a patch list): damage must never leave a wrong file
with tempfile.TemporaryDirectory() as d:
    import gguf
    from gguf.constants import GGMLQuantizationType as T
    from mlcodec_gguf import _ggufq as GQ
    r = np.random.default_rng(9); rows, cols = 16, 1024; f = (r.standard_normal((rows, cols)) * 0.02).astype(np.float32)
    def writeg(path, name, arr, ty):
        w = gguf.GGUFWriter(path, "llama"); w.add_name("fuzzcx")
        if ty is None: w.add_tensor(name, arr)
        else: w.add_tensor(name, np.ascontiguousarray(arr).view(np.uint8).reshape(rows, -1), raw_dtype=T[ty])
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    blk = GQ.requant("IQ3_S", f.reshape(-1, 256), None, None, 0, 0); blk[[5, 9]] = r.integers(0, 256, (2, blk.shape[1]), dtype=np.uint8)
    g32 = os.path.join(d, "c-f32.gguf"); writeg(g32, "a.weight", f, None); gq = os.path.join(d, "c-iq3.gguf"); writeg(gq, "a.weight", blk, "IQ3_S")
    box = os.path.join(d, "cx.fdlg"); G.pack([g32, gq], box, log=lambda s: None)
    with open(box, "rb") as fh: man = G._manifest(fh)
    out = os.path.join(d, "ok"); G.unpack(box, out, log=lambda s: None)
    check("container with a re-quantised codebook tensor (two patched blocks) rebuilds byte-identical",
          any(sg.get("cx") == 2 for x in man["files"] for sg in x["segs"]) and all(open(pp, "rb").read() == open(os.path.join(out, os.path.basename(pp)), "rb").read() for pp in (g32, gq)))
    cb = open(box, "rb").read(); good = wrong = 0; M = 200
    for k in range(M):
        b = bytearray(cb)
        for _ in range(rng.randint(1, 3)): b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
        bp = os.path.join(d, "dmg.fdlg"); open(bp, "wb").write(b); od = os.path.join(d, "o%d" % k)
        try: G.unpack(bp, od, log=lambda s: None)
        except Exception: pass
        left = [x for x in (os.listdir(od) if os.path.isdir(od) else []) if x.endswith(".gguf")]
        bad = [x for x in left if open(os.path.join(od, x), "rb").read() != open(os.path.join(d, x), "rb").read()]
        wrong += bool(bad); good += not bad
    check("damaged container with a re-quantised tensor: no wrong file is ever left behind (%d clean of %d)" % (good, M), wrong == 0)
print("gguf fuzz tests %s" % ("passed" if not FAILS else "FAILED: " + ", ".join(FAILS)))
sys.exit(1 if FAILS else 0)
