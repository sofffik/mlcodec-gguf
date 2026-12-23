"""Direct test: python tests/test_gguf_smoothing.py. Quants made with matrix values (sum + 1) / (count + 1) (unsloth's) and with
llama.cpp's own sum / count: the packer tells them apart on a sample, and the container restores both byte for byte."""
import hashlib, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try: import gguf, zstandard  # noqa: F401
except ImportError: print("test_gguf_smoothing: SKIPPED (needs gguf and zstandard)"); sys.exit(0)
from mlcodec_gguf import _ggufq as GQ, gguf_repo as G, imatrix as IM

fails = 0
def check(name, ok):
    global fails; fails += not ok; print("[%s] %s" % ("PASS" if ok else "FAIL", name))

def write(path, tensors, arch="llama"):
    w = gguf.GGUFWriter(path, arch)
    for name, a, ty in tensors: w.add_tensor(name, a, raw_dtype=ty)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

with tempfile.TemporaryDirectory() as d:
    rng = np.random.default_rng(5); rows, cols, cnt = 96, 512, 50021.0; T = gguf.GGMLQuantizationType; f4 = np.float32
    types = ("IQ2_XXS", "IQ3_S", "IQ4_XS", "Q4_K", "Q6_K"); W = {}; S = {}
    for ty in types:
        W[ty] = (rng.standard_normal((rows, cols)) * 0.02).astype(f4); S[ty] = (np.exp(rng.standard_normal(cols)) * 1e-3 * cnt).astype(f4)
    f32 = os.path.join(d, "w-f32.gguf"); write(f32, [(t.lower() + ".weight", W[t], T.F32) for t in types])
    mat = os.path.join(d, "w.imatrix.gguf")
    write(mat, [x for t in types for x in ((t.lower() + ".weight.in_sum2", S[t], T.F32), (t.lower() + ".weight.counts", np.array([cnt], f4), T.F32))]
          + [("empty.weight.in_sum2", np.full(8, 3, f4), T.F32), ("empty.weight.counts", np.zeros(1, f4), T.F32)], "imatrix")
    raw = open(mat, "rb").read(); sm = IM.smoothed(raw); a, b = IM.parse(raw), IM.parse(sm)
    check("smoothed file reads as (sum + 1) / (count + 1) in float32; a tensor never seen keeps its ones",
          all(np.array_equal(b[t.lower() + ".weight"], (S[t] + f4(1)) / (f4(cnt) + f4(1))) for t in types) and np.array_equal(b["empty.weight"], np.ones(8, f4)) and len(sm) == len(raw))
    check("the legacy format has no smoothed form", IM.smoothed(b"\x01\0\0\0" + bytes(64)) is None)
    for label, M in (("smoothed", b), ("plain", a)):
        out = []
        for t in types:                                              # the quantiser itself, with this reading of the matrix
            x = W[t].reshape(-1, 256); q = np.tile(M[t.lower() + ".weight"], rows).reshape(-1, 256)
            if t in GQ.CBX: blk = GQ.requant(t, x, q, 4, 0, 0)
            else:
                bs, _w, nc = GQ.info(t); blk = np.zeros((x.shape[0], bs), np.uint8); GQ.lawput(t, blk, GQ.lawpred_w(t, x, q, 4, 0)[0]); GQ.decode(t, blk, x, np.zeros((x.shape[0], nc), np.int16), 4)
            out.append((t.lower() + ".weight", blk.reshape(rows, -1), getattr(T, t if t[0] == "I" else t)))
        qf = os.path.join(d, "w-%s.gguf" % label); write(qf, out); box = os.path.join(d, label + ".fdlg"); log = []
        G.pack([qf, f32], box, log=log.append, imatrix=mat)
        with open(box, "rb") as f: man = G._manifest(f)
        kept = man["imatrix"]["sha256"] == hashlib.sha256(raw).hexdigest(); said = any("(sum + 1) / (count + 1)" in s for s in log)
        check("%s quants: the packer %s" % (label, "takes the smoothed reading" if label == "smoothed" else "keeps the matrix file as it is"), (not kept and said) if label == "smoothed" else (kept and not said))
        back = os.path.join(d, "r-" + label); G.unpack(box, back, log=lambda s: None)
        check("%s quants: restored byte for byte" % label, all(open(p, "rb").read() == open(os.path.join(back, os.path.basename(p)), "rb").read() for p in (qf, f32)))
        cx = [s for x in man["files"] for s in x["segs"] if s.get("cx")]
        check("%s quants: all three codebook tensors re-quantised" % label, len(cx) == 3)
        if label == "smoothed": sys.stdout.flush(); keep = os.environ.get("KEEP_SMOOTHED"); keep and __import__("shutil").copy(box, keep) and __import__("shutil").copy(qf, keep + ".gguf")
    # gguf-mirror takes a matrix that lies next to the quants by itself, whatever the uploader's naming
    import json, shutil
    from mlcodec_gguf.__main__ import main, _find_matrix
    src, out, back = (os.path.join(d, n) for n in ("models", "mirror", "mback")); os.makedirs(os.path.join(src, "w")); os.makedirs(os.path.join(src, "none"))
    for p, n in ((os.path.join(d, "w-smoothed.gguf"), "w-q.gguf"), (f32, "w-f32.gguf"), (mat, "imatrix_unsloth.gguf_file")): shutil.copy(p, os.path.join(src, "w", n))
    with open(os.path.join(src, "w", "notes-imatrix.txt"), "w") as f: f.write("not a matrix")
    check("the matrix is found, a text file with imatrix in its name is not taken", os.path.basename(_find_matrix(os.path.join(src, "w"))) == "imatrix_unsloth.gguf_file" and _find_matrix(os.path.join(src, "none")) is None)
    rc = main(["mirror", src, out]); rep_ = json.load(open(os.path.join(out, "MIRROR.json")))["repos"]["w"]
    with open(os.path.join(out, rep_["container"]), "rb") as f: man = G._manifest(f)
    check("gguf-mirror: matrix used, all three codebook tensors re-quantised, verified", not rc and rep_["verified"] and "imatrix" in man and sum(bool(s.get("cx")) for x in man["files"] for s in x["segs"]) == 3)
    # K types quantised from an F16 file of the model, the reference being its bf16-like float32: read through fp16 (container version 8)
    w = (rng.standard_normal((rows, cols)) * 0.02).astype(f4); w[rng.random(w.shape) < 0.3] *= f4(1e-3); x16 = G._h16(w); g32 = os.path.join(d, "k-f32.gguf"); write(g32, [("k.weight", w, T.F32), ("j.weight", w * f4(1.5), T.F32)])
    kq = lambda ty, a: (lambda x, b: GQ.decode(ty, GQ.lawput(ty, b, GQ.lawpred(ty, x, 4)), x, np.zeros((len(x), GQ.info(ty)[2]), np.int16), 4))(a.reshape(-1, 256), np.zeros((a.size // 256, GQ.info(ty)[0]), np.uint8)).reshape(rows, -1)
    q16 = os.path.join(d, "k-q.gguf"); write(q16, [("k.weight", kq("Q4_K", x16), T.Q4_K), ("j.weight", kq("Q6_K", G._h16(w * f4(1.5))), T.Q6_K)]); raw_ = not np.array_equal(kq("Q4_K", x16), kq("Q4_K", w)); res = {}
    for f2 in (True, False):
        box = os.path.join(d, "k%d.fdlg" % f2); G.pack([q16], box, log=lambda s: None, external=[g32], format2=f2); out = os.path.join(d, "kb%d" % f2); G.unpack(box, out, external=[g32], log=lambda s: None)
        with open(box, "rb") as f: m = G._manifest(f)
        res[f2] = (m["version"], sum(bool(s.get("h16")) for x in m["files"] for s in x["segs"]), open(os.path.join(out, "k-q.gguf"), "rb").read() == open(q16, "rb").read(), os.path.getsize(box))
    check("K types made from an F16 file: version 8 with the fp16 reading, version 7 without it, both byte for byte %s" % (res,), raw_ and res[True][:3] == (8, 2, True) and res[False][:3] == (7, 0, True) and res[True][3] < res[False][3])
    # the same with the only weights fp16 rounds far behind the first chunk, where the reading is chosen (SmolLM2-1.7B, 1 block of 65,536)
    old = G.CHUNK; G.CHUNK = 64
    try:
        w = (rng.standard_normal((rows, cols)) * 0.02).astype(f4); w = np.where(np.abs(w) < 2e-3, f4(2e-3), w); w = G._h16(w); w[-1, -512:] *= f4(3.0001e-4); x16 = G._h16(w)
        g32 = os.path.join(d, "l-f32.gguf"); write(g32, [("k.weight", w, T.F32), ("i.weight", w, T.F32)]); iq = GQ.requant("IQ4_NL", x16.reshape(-1, 32), None, 4, 0, 0).reshape(rows, -1); iqw = GQ.requant("IQ4_NL", w.reshape(-1, 32), None, 4, 0, 0).reshape(rows, -1)
        ql = os.path.join(d, "l-q.gguf"); write(ql, [("k.weight", kq("Q4_K", x16), T.Q4_K), ("i.weight", iq, T.IQ4_NL)])
        box = os.path.join(d, "l.fdlg"); vf = G._via_f16; G._via_f16 = lambda *a, **k: False        # the file-wide vote saw nothing
        try: G.pack([ql], box, log=lambda s: None, external=[g32], format2=True)
        finally: G._via_f16 = vf
        out = os.path.join(d, "lb"); G.unpack(box, out, external=[g32], log=lambda s: None)
        with open(box, "rb") as f: m = G._manifest(f)
        sg = [s for x in m["files"] for s in x["segs"] if s["k"] == "q"]
        check("weights fp16 rounds only in the last blocks: both tensors read through fp16 all the same (%s), byte for byte" % [s.get("h16") for s in sg], rows * cols // 256 > 64 and not np.array_equal(iq, iqw) and not np.array_equal(kq("Q4_K", x16), kq("Q4_K", w)) and [s.get("h16") for s in sg] == [1, 1] and open(os.path.join(out, "l-q.gguf"), "rb").read() == open(ql, "rb").read())
    finally: G.CHUNK = old
print("gguf smoothing tests passed" if not fails else "%d FAILED" % fails); sys.exit(bool(fails))
