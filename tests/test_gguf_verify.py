"""Direct test: python tests/test_gguf_verify.py. gguf-verify: honest quants are exact; one changed bit, a swapped layer, foreign
weights and a permuted table are each found. gguf-recipe / gguf-pull: rebuilt byte for byte, a dishonest mlcodec.json refused. No network."""
import json, os, shutil, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try: import gguf, zstandard  # noqa: F401
except ImportError: print("test_gguf_verify: SKIPPED (needs gguf and zstandard)"); sys.exit(0)
from mlcodec_gguf import _ggufq as GQ, gguf_hub as H, gguf_verify as V
from mlcodec_gguf.gguf_parse import parse

fails = 0; f4 = np.float32; T = gguf.GGMLQuantizationType; quiet = lambda s: None
def check(name, ok):
    global fails; fails += not ok; print("[%s] %s" % ("PASS" if ok else "FAIL", name))

def st(path, tensors):
    h = {}; o = 0
    for k, a in tensors.items(): h[k] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [o, o + a.nbytes]}; o += a.nbytes
    j = json.dumps(h).encode(); j += b" " * (-len(j) % 8)
    with open(path, "wb") as f: f.write(len(j).to_bytes(8, "little") + j + b"".join(a.tobytes() for a in tensors.values()))

def quant(ty, w, q):
    x = w.reshape(-1, 256)
    if ty in GQ.CBX: return GQ.requant(ty, x, None if q is None else np.tile(q, w.shape[0]).reshape(-1, 256), 4, 0, 0)
    bs, _w, nc = GQ.info(ty); b = np.zeros((x.shape[0], bs), np.uint8)
    GQ.lawput(ty, b, GQ.lawpred(ty, x, 4) if q is None else GQ.lawpred_w(ty, x, np.tile(q, w.shape[0]).reshape(-1, 256), 4, 0)[0])
    return GQ.decode(ty, b, x, np.zeros((x.shape[0], nc), np.int16), 4)

def write(path, items):
    w = gguf.GGUFWriter(path, "llama")
    for n, a, ty in items: w.add_tensor(n, a, raw_dtype=ty)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

with tempfile.TemporaryDirectory() as d:
    rng = np.random.default_rng(3); R, C, HD = 64, 512, 4; P = lambda n: os.path.join(d, n)
    ROLE = (("attn_q", "self_attn.q_proj", "Q4_K"), ("attn_k", "self_attn.k_proj", "Q6_K"), ("ffn_down", "mlp.down_proj", "IQ2_XXS"), ("ffn_up", "mlp.up_proj", "Q5_K"), ("attn_output", "self_attn.o_proj", "IQ4_XS"))
    W = {}; G_ = []; M = []; rope = lambda a: a.reshape(HD, 2, R // HD // 2, C).swapaxes(1, 2).reshape(R, C)
    for l in range(2):
        for g, h, ty in ROLE:
            w = (rng.standard_normal((R, C)) * 0.02).astype(f4); W["model.layers.%d.%s.weight" % (l, h)] = w; a = rope(w) if g in ("attn_q", "attn_k") else w
            q = np.exp(rng.standard_normal(C)).astype(f4); M += [("blk.%d.%s.weight.in_sum2" % (l, g), q * f4(64), T.F32), ("blk.%d.%s.weight.counts" % (l, g), np.array([64], f4), T.F32)]
            G_.append(["blk.%d.%s.weight" % (l, g), quant(ty, a, q).reshape(R, -1), T[ty]])
        v = rng.standard_normal(C).astype(f4); W["model.layers.%d.input_layernorm.weight" % l] = v; G_.append(["blk.%d.attn_norm.weight" % l, v, T.F32])
    e = (rng.standard_normal((300, C)) * 0.02).astype(f4); W["model.embed_tokens.weight"] = e; G_.append(["token_embd.weight", quant("Q4_K", e, None).reshape(300, -1), T.Q4_K])
    st(P("model.safetensors"), W); write(P("ok.gguf"), G_); write(P("m.gguf"), M); os.rename(P("m.gguf"), P("imatrix.dat"))
    ver = lambda f, w="model.safetensors", m="imatrix.dat": V.verify(P(f), [P(w)], imatrix=m and P(m), log=quiet)
    by = lambda r: {t["name"]: t for t in r["tensors"]}
    r = ver("ok.gguf")
    check("an honest file: every tensor exact, every role checked, head order recognised (%s)" % r["counts"], r["verdict"] == "exact" and r["counts"] == {"exact": 13} and not r["roles_not_checked"] and "order" in by(r)["blk.1.attn_q.weight"])
    raw = bytearray(open(P("ok.gguf"), "rb").read()); off = {t[0]: t for t in parse(bytes(raw))["tensors"]}; hit = True
    for n in ("blk.0.attn_q.weight", "blk.1.ffn_down.weight", "blk.0.attn_output.weight", "blk.1.attn_norm.weight", "token_embd.weight"):
        for frac in (0.0, 0.37, 0.93):
            b = bytearray(raw); b[off[n][3] + int(frac * off[n][4])] ^= 1; open(P("bit.gguf"), "wb").write(b); x = ver("bit.gguf"); t = by(x)[n]
            if not (x["verdict"] == "differs" and t["status"] == "differs" and t["not_reproduced"] == 1 and x["counts"]["differs"] == 1): hit = False; print("   missed", n, frac, x["counts"], t)
    check("one flipped bit anywhere in five kinds of tensors: that tensor differs, by one block, and no other", hit)
    mp = open(P("imatrix.dat"), "rb").read(); M2 = [[n, v * (f4(1) + f4(0.002) * rng.standard_normal(v.shape).astype(f4)) if n.endswith("in_sum2") else v, t] for n, v, t in M]; write(P("m2.gguf"), M2); r = ver("ok.gguf", m="m2.gguf")
    check("another matrix of the same model: differs, and the report says it may be the matrix (%s)" % r["counts"], r["verdict"] == "differs" and r.get("hint") == "matrix" and mp == open(P("imatrix.dat"), "rb").read())
    fl = np.linspace(1, 60, 48).astype(f4); json.dump({"rope_scaling": {"type": "longrope", "long_factor": [float(v) for v in fl], "short_factor": [1.0] * 48}}, open(P("config.json"), "w"))
    write(P("rf.gguf"), G_ + [["rope_factors_long.weight", fl, T.F32], ["rope_factors_short.weight", np.full(48, 1.5, f4), T.F32]]); r = ver("rf.gguf"); t = by(r)
    check("rope factor tables: from config.json, a wrong one is named", t["rope_factors_long.weight"]["status"] == "exact" and t["rope_factors_short.weight"]["status"] == "differs" and r["counts"]["differs"] == 1); os.remove(P("config.json"))
    # codes under a zero scale change no weight: counted, not an alarm; the same codes under another scale are one
    for ty in ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"):
        k0, nsb, zero = V.ZERO_SCALE[ty]; w_ = (np.random.default_rng(5).standard_normal((512, C)) * 0.02).astype(f4); wv = w_.reshape(-1, 256); wv[7, :256 // nsb] = 0; wv[7, 256 // nsb] = 0.5
        st(P("z.safetensors"), {"model.layers.0.mlp.up_proj.weight": w_}); qz = np.ascontiguousarray(quant(ty, w_, None)).reshape(-1, GQ.info(ty)[0]); lw = GQ.lawget(ty, qz); idle = lw[7, k0] == zero
        code = np.zeros((len(qz), GQ.info(ty)[2]), np.int16); code[7, :3] = 1; z1 = GQ.decode(ty, qz.copy(), wv, code, 2); code[:] = 0; code[7, 256 // nsb + 5] = 1; z2 = GQ.decode(ty, qz.copy(), wv, code, 2)
        got = []
        for z in (qz, z1, z2): write(P("z.gguf"), [["blk.0.ffn_up.weight", np.ascontiguousarray(z).reshape(512, -1), T[ty]]]); x = ver("z.gguf", "z.safetensors", None); got.append((x["verdict"], x["tensors"][0].get("no_effect", 0)))
        check("%s: other codes under a zero scale: exact, one block counted; under a scale: differs %s" % (ty, got), idle and not np.array_equal(z1, qz) and got[0][0] == "exact" and got[1] == ("exact", 1) and got[2][0] == "differs")
    s = [list(x) for x in G_]; ix = {x[0]: i for i, x in enumerate(s)}; a, b = ix["blk.0.ffn_down.weight"], ix["blk.1.ffn_down.weight"]; s[a][1], s[b][1] = s[b][1], s[a][1]
    write(P("swap.gguf"), s); r = ver("swap.gguf", m=None); w2 = by(r)
    check("two layers swapped: not exact", r["verdict"] != "exact" and w2["blk.0.ffn_down.weight"]["status"] != "exact")
    s = [list(x) for x in G_]; a, b = ix["blk.0.attn_norm.weight"], ix["blk.1.attn_norm.weight"]; s[a][1], s[b][1] = s[b][1], s[a][1]; write(P("swap2.gguf"), s); r = ver("swap2.gguf")
    check("two float tensors swapped: both misplaced, naming the layer they come from", r["verdict"] == "differs" and [by(r)["blk.%d.attn_norm.weight" % l]["status"] for l in (0, 1)] == ["misplaced"] * 2)
    s = [list(x) for x in G_]; s[ix["token_embd.weight"]][1] = quant("Q4_K", e[np.random.default_rng(1).permutation(300)], None).reshape(300, -1); write(P("perm.gguf"), s); r = ver("perm.gguf")
    check("the embedding table's rows permuted: not exact (%s)" % by(r)["token_embd.weight"]["status"], r["verdict"] != "exact" and by(r)["token_embd.weight"]["status"] in ("reordered", "differs", "unchecked"))
    st(P("other.safetensors"), {k: (v + rng.standard_normal(v.shape).astype(f4) * f4(2e-3)) for k, v in W.items()}); r = ver("ok.gguf", "other.safetensors")
    check("weights of a fine-tuned sibling: not exact (%s)" % r["counts"], r["verdict"] != "exact" and r["counts"].get("exact", 0) == 0)
    r = ver("ok.gguf", m=None); check("without its matrix an honest file is not called exact (%s)" % r["counts"], r["verdict"] != "exact")
    check("name table: layers and roles", V.placed("blk.3.ffn_up.weight", "model.layers.3.mlp.up_proj.weight") is True and V.placed("blk.3.ffn_up.weight", "model.layers.3.mlp.gate_proj.weight") is False
          and V.placed("blk.3.ffn_up.weight", "model.layers.13.mlp.up_proj.weight") is False and V.placed("blk.3.ssm_out.weight", "model.layers.3.x.weight") is None and V.placed("output.weight", "model.layers.0.mlp.up_proj.weight") is False
          and V.placed("blk.3.ffn_up.weight", "model.layers.3.mlp.gate_up_proj.weight") is True and V.placed("blk.3.ffn_gate.weight", "model.layers.3.mlp.gate_up_proj.weight") is False and V.placed("blk.3.attn_qkv.weight", "model.layers.3.self_attn.qkv_proj.weight") is True)

    # recipe and pull, the Hub replaced by a folder
    hub = {("org/model", "model.safetensors", "a" * 40): P("model.safetensors")}; seen = []
    H._weights_of = lambda repo, rev=None: ("a" * 40, ["model.safetensors"]); H._fetch = lambda repo, path, rev=None: (seen.append((repo, path, rev)), hub[repo, path, rev])[1]
    H.recipe(P("rec"), [P("ok.gguf")], "org/model", imatrix=P("imatrix.dat"), log=quiet); H.pull(P("rec"), P("got"), log=quiet)
    check("recipe -> pull: byte for byte, weights asked by commit", open(P("got/ok.gguf"), "rb").read() == bytes(raw) and set(seen) == {("org/model", "model.safetensors", "a" * 40)})
    good = json.load(open(P("rec/mlcodec.json"))); refused = 0; evil = []
    for k, v in (("path", "../../x.safetensors"), ("path", "pytorch_model.bin"), ("path", "C:\\x.safetensors"), ("repo", "../x"), ("revision", "main"), ("sha256", "0" * 64)):
        m = json.loads(json.dumps(good)); m["needs"][0][k] = v; evil.append(m)
    for k, v in (("container", "../model.fdlg"), ("sha256", "0" * 64), ("version", 2), ("format", "x"), ("needs", None)): evil.append(dict(good, **{k: v}))
    for m in evil:
        json.dump(m, open(P("rec/mlcodec.json"), "w")); shutil.rmtree(P("bad"), ignore_errors=True)
        try: H.pull(P("rec"), P("bad"), log=quiet)
        except ValueError: refused += not os.path.exists(P("bad/ok.gguf"))
    check("%d dishonest manifests, all refused, nothing written" % len(evil), refused == len(evil))
print("gguf verify tests passed" if not fails else "%d FAILED" % fails); sys.exit(bool(fails))
