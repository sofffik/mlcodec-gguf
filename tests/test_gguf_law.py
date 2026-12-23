"""Direct test: python tests/test_gguf_law.py. The GGUF block law predicted from the reference.

Until the law residual existed, a quant's law bytes (d, dmin, the packed scales and mins) were stored as they are, and
once the codes cost ~0.08 bits the law was ~86 % of what a quant cost. This checks the replacement:
  1. the canonical law integers invert exactly (law bytes -> integers -> law bytes) for every predicted type,
  2. the search reproduces llama.cpp's own law bit for bit wherever an independent implementation exists
     (gguf-py quantises the legacy types in Python; the K-quants have no Python quantiser, so they are covered by
     the reconstruction-error order below and by the real-repo benchmark),
  3. the error of the predicted law follows the published order of the quant types,
  4. a repo whose quants carry a real quantiser law stores that law as a small difference, rebuilds byte for byte, and
     is smaller than the same repo packed without the law prediction,
  5. a law the prediction cannot explain (random law bytes) falls back to storing it, and is still exact,
  6. a damaged container is refused instead of being read.
Needs numpy + zstandard. The gguf package is optional (only step 2 uses it).
"""
import hashlib, os, struct, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mlcodec_gguf import _ggufq as GQ
from mlcodec_gguf import gguf_repo as G

try:
    import zstandard                        # noqa: F401
except ImportError:
    print("[SKIP] gguf law tests: the optional 'zstandard' package is not installed")
    raise SystemExit(0)

PRED = ["Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"]
TID = {"F32": 0, "F16": 1, "Q4_0": 2, "Q4_1": 3, "Q5_0": 6, "Q5_1": 7, "Q8_0": 8, "Q2_K": 10, "Q3_K": 11,
       "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ4_NL": 20}
rng = np.random.default_rng(0)
FAILS = []


def check(name, ok, note=""):
    print("[%s] %s%s" % ("PASS" if ok else "FAIL", name, (" " + note) if note else ""))
    ok or FAILS.append(name)


# ---------------------------------------------------------------- 1. canonical law integers invert exactly
for ty in PRED:
    bs, wpb, nc = GQ.info(ty)
    blk = rng.integers(0, 256, (97, bs), dtype=np.uint8)
    v = GQ.lawget(ty, blk)
    out = blk.copy(); GQ.lawput(ty, out, v)
    same = all(np.array_equal(blk[:, s], out[:, s]) for s in G.BLOCK[ty][2])
    check("law integers invert %s" % ty, same and v.shape == (97, GQ.nlaw(ty)))
for ty in ("IQ4_NL", "IQ4_XS"):             # their law is predicted too since 2026-12-03 (d; d and 8 six-bit scales)
    bs, wpb, nc = GQ.info(ty); blk = rng.integers(0, 256, (97, bs), dtype=np.uint8); v = GQ.lawget(ty, blk); out = blk.copy(); out[:, G.BLOCK[ty][2][0]] = 0; GQ.lawput(ty, out, v)
    check("law integers invert %s" % ty, np.array_equal(out, blk) and v.shape == (97, GQ.nlaw(ty)) and GQ.nlaw(ty) == (1 if ty == "IQ4_NL" else 9))
for ty in ("IQ3_S",):                        # no predicted law of this kind: the codebook types code theirs another way
    check("no predicted law for %s" % ty, GQ.nlaw(ty) == 0)

# ---------------------------------------------------------------- 2. the same law as an independent implementation
try:
    from gguf import quants
    from gguf.constants import GGMLQuantizationType as T
except ImportError:
    print("[SKIP] law identical to gguf-py's own quantiser: the optional 'gguf' package is not installed")
else:
    w = (rng.standard_normal((400, 32)) * rng.uniform(0.002, 0.2, (400, 1))).astype(np.float32)
    w[0] = 0.0; w[1] = 1e-8; w[2] = 70000.0; w[3] = -70000.0        # all zero, far below fp16, past its range
    w[4] = 6e-5                                                      # fp16 subnormal territory
    with np.errstate(all="ignore"):
        for ty in ("Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1"):
            bs = GQ.info(ty)[0]
            blk = np.ascontiguousarray(quants.quantize(w.reshape(-1), T[ty])).reshape(-1, bs)
            eq = GQ.lawget(ty, blk) == GQ.lawpred(ty, w)
            check("law identical to gguf-py's quantiser %s" % ty, bool(eq.all()), "(%.2f %% of fields)" % (100 * eq.mean()))

# ---------------------------------------------------------------- 3. the predicted law quantises as well as its type should
err = {}
w = (rng.standard_normal((512, 256)) * 0.02).astype(np.float32)
for ty in PRED:
    bs, wpb, nc = GQ.info(ty); n = w.size // wpb
    x = w.reshape(n, wpb)
    blk = np.zeros((n, bs), np.uint8)
    GQ.lawput(ty, blk, GQ.lawpred(ty, x))
    GQ.decode(ty, blk, x, np.zeros((n, nc), np.int16))               # codes = the prediction from the same values
    err[ty] = float(np.sqrt(((GQ.dequant(ty, blk) - x) ** 2).mean()) / x.std())
order = ["Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q3_K", "Q2_K"]
check("error order of the predicted law", all(err[a] < err[b] for a, b in zip(order, order[1:])),
      "(" + ", ".join("%s %.3f" % (t, err[t]) for t in order) + ")")
# a min/max law is what was measured WORSE on real files; the search must beat it on its own ground
x = w.reshape(-1, 256); n = x.shape[0]
blk = np.zeros((n, 144), np.uint8); GQ.lawput("Q4_K", blk, GQ.lawpred("Q4_K", x))
mm = np.zeros((n, 144), np.uint8)                                    # d / dmin from min and max, all scales at 63
sub = x.reshape(n, 8, 32)
d = ((sub.max(axis=2) - np.minimum(sub.min(axis=2), 0)).max(axis=1) / 15 / 63).astype(np.float16)
dmin = ((-np.minimum(sub.min(axis=2), 0)).max(axis=1) / 63).astype(np.float16)
v = np.zeros((n, 18), np.uint16)
v[:, 0] = d.view(np.uint16); v[:, 1] = dmin.view(np.uint16); v[:, 2:] = 63
GQ.lawput("Q4_K", mm, v)
for b in (blk, mm): GQ.decode("Q4_K", b, x, np.zeros((n, 256), np.int16))
e_search = np.sqrt(((GQ.dequant("Q4_K", blk) - x) ** 2).mean()); e_mm = np.sqrt(((GQ.dequant("Q4_K", mm) - x) ** 2).mean())
check("the search beats a min/max law (Q4_K)", e_search < e_mm, "(%.5f vs %.5f)" % (e_search, e_mm))


# ---------------------------------------------------------------- 4-5. a whole repo, packed and rebuilt
def gguf_write(path, tensors, align=32):
    """tensors: [(name, type name, dims as (ne0, rows), raw bytes)]; a minimal writer, so this test needs no gguf"""
    def st(b): return struct.pack("<Q", len(b)) + b
    kv = st(b"general.architecture") + struct.pack("<I", 8) + st(b"llama")
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), 1) + kv
    infos = b""; off = 0; blobs = []
    for name, ty, dims, data in tensors:
        infos += (st(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
                  + struct.pack("<I", TID[ty]) + struct.pack("<Q", off))
        pad = -len(data) % align
        blobs.append(data + b"\0" * pad); off += len(data) + pad
    pre = head + infos
    with open(path, "wb") as f:
        f.write(pre + b"\0" * (-len(pre) % align) + b"".join(blobs))


def real_law(ty, x, noise, law_of=None):
    """blocks whose law is the one llama.cpp's search writes for `law_of` (x by default), and codes that follow it
    against x (a share `noise` of them off by one). law_of = other data gives a law the prediction cannot explain."""
    bs, wpb, nc = GQ.info(ty); n = x.size // wpb; xb = x.reshape(n, wpb)
    blk = np.zeros((n, bs), np.uint8)
    GQ.lawput(ty, blk, GQ.lawpred(ty, xb if law_of is None else law_of.reshape(n, wpb)))
    GQ.decode(ty, blk, xb, np.zeros((n, nc), np.int16))
    q = G.codes_of(np.ascontiguousarray(blk[:, G.BLOCK[ty][3]]), ty).astype(np.int32)
    lo, hi = G.BLOCK[ty][4]
    q += (rng.random(q.shape) < noise) * rng.choice([-1, 1], q.shape)
    blk[:, G.BLOCK[ty][3]] = G.code_bytes(np.clip(q, lo, hi).astype(np.int16), ty)
    return blk.reshape(-1).tobytes()


NAMES = ["blk.0.attn_q.weight", "blk.0.ffn_down.weight", "token_embd.weight"]
SHAPE = {"blk.0.attn_q.weight": (512, 24), "blk.0.ffn_down.weight": (256, 32), "token_embd.weight": (512, 16)}
W = {nm: (rng.standard_normal(SHAPE[nm][::-1]) * rng.uniform(0.004, 0.04, (SHAPE[nm][1], 1))).astype(np.float32)
     for nm in NAMES}
REF = {nm: W[nm].astype(np.float16).astype(np.float32) for nm in NAMES}   # what the reference file actually holds


def build(tmp, kinds, noise=0.004, junk=False, tag=""):
    paths = [os.path.join(tmp, "m%s-F16.gguf" % tag)]
    gguf_write(paths[0], [(nm, "F16", SHAPE[nm], W[nm].astype(np.float16).tobytes()) for nm in NAMES])
    for ty in kinds:
        p = os.path.join(tmp, "m%s-%s.gguf" % (tag, ty)); paths.append(p)
        ts = []
        for nm in NAMES:
            if junk:                                             # a real law, but of other data: unpredictable
                data = real_law(ty, W[nm], noise, law_of=np.roll(W[nm], 1, axis=0) * np.float32(3.0))
            else:
                data = real_law(ty, W[nm], noise)                     # the law of the ORIGINAL weights, as llama.cpp would
            ts.append((nm, ty, SHAPE[nm], data))
        gguf_write(p, ts)
    return paths


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def run(tmp, paths, predict_law=True, tag=""):
    out = os.path.join(tmp, "repo%s%s.fdlg" % (tag, "" if predict_law else "-nolaw"))
    keep = GQ.nlaw
    if not predict_law: GQ.nlaw = lambda ty: 0
    try:
        st = G.pack(paths, out, threads=2, log=lambda *a: None)
    finally:
        GQ.nlaw = keep
    return out, st


with tempfile.TemporaryDirectory() as tmp:
    kinds = ["Q8_0", "Q4_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"]
    paths = build(tmp, kinds)
    want = {os.path.basename(p): sha(p) for p in paths}
    out, st = run(tmp, paths)
    out2, st2 = run(tmp, paths, predict_law=False)
    back = os.path.join(tmp, "back"); G.unpack(out, back, threads=2, log=lambda *a: None)
    got = {nm: sha(os.path.join(back, nm)) for nm in want}
    check("every file of the repo rebuilt byte for byte", got == want,
          "(%d files)" % len(want))
    check("the law prediction makes the container smaller",
          os.path.getsize(out) < os.path.getsize(out2),
          "(%.1f kB vs %.1f kB, %.0f %% of it)" % (os.path.getsize(out) / 1e3, os.path.getsize(out2) / 1e3,
                                                   100.0 * os.path.getsize(out) / os.path.getsize(out2)))
    rows = {s["file"]: s for s in st["files"]}; rows2 = {s["file"]: s for s in st2["files"]}
    for ty in kinds:
        nm = "m-%s.gguf" % ty
        a = sum(v for k, v in rows[nm]["parts"].items() if k.startswith("law")); b = sum(v for k, v in rows2[nm]["parts"].items() if k.startswith("law"))
        check("law stored as a difference %s" % ty, a < 0.5 * b and "law_zero" in rows[nm],
              "(%.2f %% -> %.2f %% of the file, fields exact %.1f %%)" % (b, a, 100 * rows[nm].get("law_zero", 0)))

    # 5. a law the prediction cannot explain: fall back, stay exact
    jp = build(tmp, ["Q4_K"], junk=True, tag="j")
    jwant = {os.path.basename(p): sha(p) for p in jp}
    jout, jst = run(tmp, jp, tag="j")
    jback = os.path.join(tmp, "jback"); G.unpack(jout, jback, threads=2, log=lambda *a: None)
    jgot = {nm: sha(os.path.join(jback, nm)) for nm in jwant}
    jrow = [s for s in jst["files"] if s["file"] == "mj-Q4_K.gguf"][0]
    check("a law of other data falls back to being stored, and is exact",
          jgot == jwant and "law_zero" not in jrow and any(k.startswith("law Q4_K") for k in jrow["parts"]),
          "(" + ", ".join("%s %.2f" % kv for kv in jrow["parts"].items()) + ")")

    # 6. the container is untrusted: a claim the build cannot honour, and a short law stream, are both refused
    import json
    def broken(fix):
        p = os.path.join(tmp, "bad.fdlg")
        with open(out, "rb") as f: raw = f.read()
        n, = struct.unpack("<Q", raw[-16:-8]); assert raw[-8:] == G.MAGIC2     # the file table with its checksum (version 7)
        man = json.loads(raw[-24 - n:-24]); fix(man)
        mj = json.dumps(man).encode(); import hashlib
        with open(p, "wb") as f: f.write(raw[:-24 - n] + mj + hashlib.blake2b(mj, digest_size=8).digest() + struct.pack("<Q", len(mj)) + G.MAGIC2)
        return p
    def first_q(man):
        for x in man["files"]:
            for s in x["segs"]:
                if s["k"] == "q": return s
    def no_law(man):
        s = first_q(man); s["ty"] = "IQ3_S"; s["lawp"] = 1
    def short(man):
        s = first_q(man); man["blobs"][s["law"]] = [man["blobs"][s["law"]][0], max(0, man["blobs"][s["law"]][1] - 40)]
    for name, fix in (("a predicted law on a type that has none", no_law), ("a truncated law stream", short)):
        p = broken(fix); ok = False
        try:
            G.unpack(p, os.path.join(tmp, "bad%s" % abs(hash(name))), threads=2, log=lambda *a: None)
        except Exception:
            ok = True
        check("refused: %s" % name, ok)


# ---------------------------------------------------------------- 7. the reference must be the file that serves the others
# A repo whose only float file is a vision projector: the projector shares no tensor with the weights, so taking it as
# the reference left every real tensor without one (measured on the Hub 2026-12-01: ccore/Qwen3.5-4B-3D-Coder 94.1 %).
with tempfile.TemporaryDirectory() as tmp:
    pw = (rng.standard_normal((8, 256)) * 0.02).astype(np.float32)
    paths = [os.path.join(tmp, "p-mmproj-BF16.gguf")]
    gguf_write(paths[0], [("mm.0.weight", "F16", (256, 8), pw.astype(np.float16).tobytes())])
    for ty in ("Q8_0", "Q4_K"):
        p = os.path.join(tmp, "p-%s.gguf" % ty); paths.append(p)
        gguf_write(p, [(nm, ty, SHAPE[nm], real_law(ty, W[nm], 0.004)) for nm in NAMES])
    out, st = G.pack(paths, os.path.join(tmp, "p.fdlg"), threads=2, log=lambda *a: None), None
    with open(os.path.join(tmp, "p.fdlg"), "rb") as f:
        man = G._manifest(f)
    pct = 100.0 * sum(s["stored"] for s in out["files"]) / out["total_in"]
    # container v5: one seat per tensor; every predicted segment of the Q4_K file must point at the Q8_0 file
    fnames = [x["name"] for x in man["files"]]
    q4 = man["files"][fnames.index("p-Q4_K.gguf")]
    seats = {fnames[s["rf"]] for s in q4["segs"] if s["k"] in ("q", "fx")}
    check("the reference is the file that serves the others, not the projector",
          seats == {"p-Q8_0.gguf"} and pct < 70, "(seats %s, repo stored %.1f %%)" % (sorted(seats), pct))
    back = os.path.join(tmp, "pback"); G.unpack(os.path.join(tmp, "p.fdlg"), back, threads=2, log=lambda *a: None)
    check("that repo rebuilt byte for byte",
          all(sha(os.path.join(back, os.path.basename(p))) == sha(p) for p in paths))

print("gguf law tests " + ("FAILED: " + ", ".join(FAILS) if FAILS else "passed"))
raise SystemExit(1 if FAILS else 0)
