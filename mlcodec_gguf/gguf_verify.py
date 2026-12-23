# Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""Is this GGUF quant what llama.cpp's quantiser makes of those float weights?

verify() re-derives every tensor of the file from the published weights (and the importance matrix, if one was used) and
compares byte for byte. Nothing is needed from the uploader: the type of each tensor is read from the file, and the
arithmetic of the quantiser's build is found by search. It is the packer's own work read as a verdict: the packer stores
only what the re-derivation gets wrong, so a tensor with nothing stored is an exact derivation.

A tensor is
  exact      its bytes are the quantiser's output for its tensor of the weights (or the float values themselves)
  differs    some blocks are not reproduced; how many and which ones is reported
  misplaced  it re-derives, but from a tensor that belongs elsewhere (another layer or role)
  reordered  it re-derives only after a row / column order or scale factors taken from the file under test
  unchecked  no tensor of the weights matches it, or its scales could not be re-derived
What is NOT checked: the metadata (chat template, tokenizer, hyper-parameters) and whether the weights themselves are
trustworthy. A 'differs' is not proof of tampering: an unknown quantiser build gives the same picture."""
import hashlib, json, os, re, tempfile

import numpy as np

ROLES = {"attn_q": ("q_proj",), "attn_k": ("k_proj",), "attn_v": ("v_proj",), "attn_output": ("o_proj", "out_proj"), "attn_qkv": ("qkv_proj",),
         "ffn_gate": ("gate_proj",), "ffn_up": ("up_proj", "gate_up_proj"), "ffn_down": ("down_proj",), "attn_norm": ("input_layernorm",),
         "ffn_norm": ("post_attention_layernorm", "pre_feedforward_layernorm"), "attn_q_norm": ("q_norm",), "attn_k_norm": ("k_norm",),
         "post_attention_norm": ("post_attention_layernorm",), "post_ffw_norm": ("post_feedforward_layernorm",),
         "token_embd": ("embed_tokens", "wte"), "output": ("lm_head", "embed_tokens", "wte"), "output_norm": ("norm", "ln_f")}


def placed(gname, wname):
    """does the weights' tensor wname belong where gname sits? True / False, None when the role is not in ROLES. The layer
    number always has to agree. GGUF against GGUF: the names must be equal"""
    if wname == gname: return True
    g = re.match(r"blk\.(\d+)\.(.+?)\.(weight|bias)$", gname); w = re.findall(r"\.(\d+)\.", "." + wname)
    if g:
        if not w or g.group(1) not in w[:1]: return False
        role, end = g.group(2), g.group(3)
    else:
        m = re.match(r"(.+)\.(weight|bias)$", gname)
        if not m: return None
        role, end = m.groups()
        if w: return False if role in ROLES else None
    if role not in ROLES: return None
    parts = wname.split(".")
    return parts[-1] == end and len(parts) > 1 and parts[-2] in ROLES[role]


def _converted(name, x, W):
    """float tensors the converter computes instead of copying: norms stored as 1 + w (Qwen3-Next, Qwen3.5, Gemma), ssm_a = -exp(A_log).
    W: [(weights tensor name, float32 values)] of the same size. -> (weights tensor, rule) or None"""
    for wn, w in W:
        if name.endswith("norm.weight") and wn.endswith("norm.weight") and np.array_equal(x, w + np.float32(1)): return wn, "1 + w"
        if name.endswith("ssm_a") and wn.endswith("A_log"):
            e = -np.exp(w)                                           # the converter's exp and ours may round the last bit differently
            if np.all(np.abs(x.view(np.int32).astype(np.int64) - e.view(np.int32).astype(np.int64)) <= 2): return wn, "-exp(w)"
    return None


def _rope_freqs(weights, n):
    """rope_freqs.weight of a Llama 3.x GGUF, computed from the config.json next to the weights as the converter does, or None"""
    for w in weights:
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(w)), "config.json"), encoding="utf-8") as f: c = json.load(f)
            c = c.get("text_config") or c; r = c.get("rope_scaling") or c.get("rope_parameters") or {}
            if (r.get("rope_type") or r.get("type")) != "llama3": continue
            dim = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]; old = r.get("original_max_position_embeddings", 8192)
            fr = 1.0 / (float(r.get("rope_theta") or c.get("rope_theta", 10000.0)) ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)))
            lo, hi, fac = float(r.get("low_freq_factor", 1.0)), float(r.get("high_freq_factor", 4.0)), float(r.get("factor", 8.0)); out = []
            for v in fr.astype(np.float32):
                wl = 2 * np.pi / float(v)
                if wl < old / hi: out.append(1.0)
                elif wl > old / lo: out.append(fac)
                else: s = (old / wl - lo) / (hi - lo); out.append(1 / ((1 - s) / fac + s))
            if len(out) == n: return np.array(out, np.float32)
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError): continue
    return None


def _rope_factors(weights, which, n):
    """Phi-3's tables of long / short rope factors, as config.json next to the weights lists them"""
    for w in weights:
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(w)), "config.json"), encoding="utf-8") as f: c = json.load(f)
            v = np.array((c.get("rope_scaling") or c.get("rope_parameters") or {})[which + "_factor"], np.float32)
            if v.shape == (n,): return v
        except (OSError, ValueError, KeyError, TypeError): continue
    return None


def verify(path, weights, imatrix=None, threads=None, log=print):
    """path: the GGUF under test; weights: its float weights (.safetensors shards, or a float GGUF); imatrix: the importance-matrix
    file. -> a report dict: verdict 'exact' | 'differs' | 'incomplete', per-tensor results, sha256 of every input"""
    from . import gguf_repo as G, _ggufq as GQ, __version__
    zs = G._zstd(); weights = list(weights)
    if G._tensors(path) is None: raise ValueError("%s is not a GGUF file the strict parser accepts" % path)
    with tempfile.TemporaryDirectory(prefix="mlcverify") as d:
        box = os.path.join(d, "v.fdlg"); G.pack([path], box, threads=threads, external=weights, imatrix=imatrix, log=lambda s: None, format2=True)
        with open(box, "rb") as f:
            man = G._manifest(f)
            def blob(k): a, n = man["blobs"][k]; f.seek(a); return f.read(n)
            res = _judge(G, GQ, zs, man, blob, path, weights, threads or os.cpu_count())
    counts = {}
    for r in res: counts[r["status"]] = counts.get(r["status"], 0) + 1
    unk = sum(1 for r in res if r["status"] == "exact" and r.get("role") == "not checked")
    verdict = "differs" if counts.get("differs") or counts.get("misplaced") else "exact" if set(counts) <= {"exact"} and res else "incomplete"
    sha = {os.path.basename(p): G._sha_file(p) for p in [path] + weights + ([imatrix] if imatrix else [])}
    rep = {"tool": "mlcodec-gguf verify", "version": __version__, "file": os.path.basename(path), "weights": [os.path.basename(w) for w in weights],
           "imatrix": imatrix and os.path.basename(imatrix), "sha256": sha, "verdict": verdict, "counts": counts, "roles_not_checked": unk,
           "not_checked": "metadata (chat template, tokenizer, hyper-parameters)", "tensors": res}
    for r in res:
        if r["status"] != "exact": log("  %-10s %-40s %-8s %s" % (r["status"], r["name"], r["type"], r.get("why", "")))
    log("%s: %s - %s of %d tensors re-derived exactly from %s" % (os.path.basename(path), verdict.upper(), counts.get("exact", 0), len(res), ", ".join(rep["weights"])))
    dead = sum(r.get("no_effect", 0) for r in res)
    if dead: log("  %d blocks hold other codes, but their scale is zero: every weight in them is the same either way" % dead)
    if unk: log("  %d of them: the layer agrees, the role inside the layer is not in the name table (named in the report)" % unk)
    off = [r for r in res if r["status"] == "differs"]
    if len(off) > 1 and imatrix and all(" matrix" in r.get("build", "") and r.get("not_reproduced", 0) < 0.5 * r.get("of", 0) for r in off):
        rep["hint"] = "matrix"; log("  only tensors made with the importance matrix differ, and most of their blocks agree: this may not be the matrix the file was made with (uploaders replace it; see the repository's history)")
    log("  not checked: the metadata (chat template, tokenizer, hyper-parameters)")
    return rep


# type -> where the sub-block scales are in GQ.lawget's answer, how many, the stored value that means zero
ZERO_SCALE = {"Q2_K": (2, 16, 0), "Q3_K": (1, 16, 32), "Q4_K": (2, 8, 0), "Q5_K": (2, 8, 0), "Q6_K": (1, 16, 128)}


def _judge(G, GQ, zs, man, blob, path, weights, threads):
    import mmap; maps = {}
    def mm_of(p):
        if p not in maps:
            with open(p, "rb") as f_: maps[p] = mmap.mmap(f_.fileno(), 0, access=mmap.ACCESS_READ)
        return maps[p]
    zd = zs.ZstdDecompressor(); files = man["files"]; me = next(x for x in files if x["name"] == os.path.basename(path)); out = []
    lay = {x["name"]: x for x in files}; names = {}
    for w in weights:                                                # segment index -> tensor name of each weights file
        tl = G._tensors(w); names[os.path.basename(w)] = [i[1][0] if i[0] == "t" else None for i in G._layout(tl, os.path.getsize(w))] if tl else []
    mine = G._layout(G._tensors(path), os.path.getsize(path)); assert len(mine) == len(me["segs"]) and lay
    for item, s in zip(mine, me["segs"]):
        if item[0] != "t": continue
        name, ty, n = item[1][:3]; r = {"name": name, "type": ty, "status": "unchecked"}; out.append(r)
        ref = s.get("rf", s.get("f") if s["k"] == "link" else None)
        if ref is None or not files[ref].get("ext"):
            c = _converted(name, np.frombuffer(mm_of(path), np.float32, n, item[1][3]), [(f"{os.path.basename(w)}:{t[0]}", G._ref_values(mm_of(w), t, 0, n)) for w in weights for t in G._tensors(w) if t[2] == n]) if ty == "F32" and n < 1 << 20 else None
            if c and placed(name, c[0].split(":", 1)[1]) is not False: r.update(status="exact", **{"from": c[0], "rule": c[1]}); continue
            if name in ("rope_factors_long.weight", "rope_factors_short.weight") and ty == "F32":
                f = _rope_factors(weights, name[13:-7], n)
                if f is None: r["why"] = "computed by the converter from config.json, which is not next to the weights"; continue
                same = np.frombuffer(mm_of(path), np.float32, n, item[1][3]).tobytes() == f.tobytes()
                r.update(status="exact", rule="from config.json") if same else r.update(status="differs", why="not what config.json gives"); continue
            if name == "rope_freqs.weight" and ty == "F32":
                f = _rope_freqs(weights, n)
                if f is None: r["why"] = "computed by the converter from config.json, which is not next to the weights"; continue
                if np.all(np.abs(np.frombuffer(mm_of(path), np.float32, n, item[1][3]) - f) <= 1e-5 * f): r.update(status="exact", rule="from config.json"); continue
                r.update(status="differs", why="not what config.json gives"); continue
            r["why"] = "no tensor of the weights matches it"; continue
        fn = files[ref]["name"]; src = names[fn][s["rs"] if "rs" in s else s["s"]]; r["from"] = "%s:%s" % (fn, src)
        nbad = None; total = None
        if s["k"] == "link": nbad = 0
        elif s["k"] == "fx":
            nb = s["len"]; x = np.frombuffer(zd.decompress(blob(s["b"]), max_output_size=nb), np.uint32 if ty == "F32" else np.uint16)
            nbad, total = int(np.count_nonzero(x)), int(x.size); r["unit"] = "values"
        elif s["k"] == "q" and s.get("cx"):
            raw = zd.decompress(blob(s["res"]), max_output_size=1 << 31); nbad = int.from_bytes(raw[:4], "little"); bs, wpb = GQ.info(ty)[:2]; total = n // wpb
            r["build"] = "fz %s gz %s%s%s" % (s.get("fz", "0"), s.get("gz", "0"), " matrix" if s["cx"] == 1 else "", " via f16" if s.get("h16") else "")
            if nbad: r["blocks"] = np.frombuffer(raw, "<u4", nbad, 4)[:100].tolist()
        elif s["k"] == "q" and s.get("lawp") in (1, 4, 5):
            bs, wpb, nc = GQ.info(s["ty"]); total = n // wpb; nl = GQ.nlaw(s["ty"])
            c = G._res_unpack(zd, blob(s["res"]), s.get("rc"), np.uint16 if s["wide"] else np.uint8, total * nc, threads).reshape(total, nc)
            l = G._res_unpack(zd, blob(s["law"]), s.get("lc"), np.uint16 if s.get("lwide") else np.uint8, total * nl, threads).reshape(nl, total)
            bad = np.flatnonzero((c != 0).any(1) | (l != 0).any(0)); nbad = int(bad.size)
            r["build"] = "fz %s cq %s%s%s" % (s.get("fz", "0"), s.get("cq", "0"), " matrix" if s["lawp"] == 4 else "", " via f16" if s.get("h16") else "")
            if nbad and not s.get("ilv") and s["ty"][-2:] == "_K":             # blocks where only codes differ: do they matter? A code under a zero scale is multiplied by zero
                blk = np.frombuffer(mm_of(path), np.uint8, total * bs, item[1][3]).reshape(total, bs)[bad]; v = GQ.lawget(s["ty"], np.ascontiguousarray(blk))
                k0, nsb, zero = ZERO_SCALE[s["ty"]]; idle = (v[:, k0:k0 + nsb] == zero) | ((v[:, :1] & 0x7FFF) == 0)      # sub-blocks whose scale is zero
                dead = (l[:, bad] == 0).all(0) & ~((c[bad].reshape(len(bad), nsb, -1) != 0).any(2) & ~idle).any(1)
                if dead.any(): r["no_effect"] = int(dead.sum()); bad = bad[~dead]; nbad = int(bad.size)
            if nbad: r["blocks"] = bad[:100].tolist()
        else: r["why"] = "its block scales could not be re-derived"; continue
        if nbad:
            r.update(status="differs", not_reproduced=nbad, of=total, why="%d of %d %s are not reproduced" % (nbad, total, r.get("unit", "blocks"))); continue
        at = placed(name, src or "")
        if at is False: r.update(status="misplaced", why="it is the quantised %s" % src); continue
        if at is None: r["role"] = "not checked"
        odd = ["scale factors"] if "cs" in s else []
        for key, what, kinds in (("pm", "row", {"rope": r"\.attn_[qk]\.", "heads": r"\.attn_qkv\."}), ("pq", "column", {"heads": r"\.ssm_out\."})):
            if key not in s: continue
            k = G._snap_order(np.frombuffer(zd.decompress(blob(s[key]), max_output_size=1 << 30), "<u4"), least=1.0)[1]
            if k and k[0] in kinds and re.search(kinds[k[0]], name): r["order"] = "the converter's %s order: %s %s" % (what, k[0], k[1])
            else: odd.append("a %s order" % what)
        if odd: r.update(status="reordered", why="exact only after %s stored from the file itself" % " and ".join(odd)); continue
        r["status"] = "exact"
    return out


def main_verify(a):
    from .__main__ import _find_matrix
    import glob
    w = []
    for p in a.weights:
        w += sorted(glob.glob(os.path.join(p, "*.safetensors"))) if os.path.isdir(p) else [p]
    if not w: raise ValueError("no .safetensors files in %s" % ", ".join(a.weights))
    imx = a.imatrix or _find_matrix(os.path.dirname(os.path.abspath(a.file)))
    if imx and not a.imatrix: print("importance matrix found next to the file: %s" % os.path.basename(imx))
    rep = verify(a.file, w, imatrix=imx, threads=a.threads)
    if a.json:
        with open(a.json, "w") as f: json.dump(rep, f, indent=1)
    return {"exact": 0, "differs": 1, "incomplete": 2}[rep["verdict"]]
