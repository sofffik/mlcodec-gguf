# Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""mlcodec-gguf mirror / gguf-restore: a whole folder of models, one container per model folder.
Checks the folder walk, the per-folder container, the recorded reference files, and - the point of the tool -
that every file comes back byte for byte AFTER the originals are gone."""
import hashlib, json, os, shutil, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mlcodec_gguf import gguf_repo as G
rng = np.random.default_rng(7)

def write(path, tensors):
    """a small real GGUF: a tokenizer, then the given tensors (quantised ones as raw bytes)"""
    import gguf
    from gguf.constants import GGMLQuantizationType as T
    w = gguf.GGUFWriter(path, "llama"); w.add_name("fake"); w.add_tokenizer_model("gpt2")
    w.add_token_list(["tok%d" % i for i in range(300)])
    for name, arr, ty, shape in tensors:
        if ty is None: w.add_tensor(name, arr)
        else: w.add_tensor(name, np.ascontiguousarray(arr).view(np.uint8).reshape(shape[0], -1), raw_dtype=T[ty])
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def near(ref, ty, noise):
    """K-quant blocks whose codes are the prediction from ref, a share `noise` of them moved by one"""
    bs, wpb, laws, cs, (lo, hi) = G.BLOCK[ty]; n = ref.size // wpb
    blk = rng.integers(0, 256, (n, bs), dtype=np.uint8)
    if ty in ("Q4_K", "Q5_K"): blk[:, 0:4] = np.frombuffer(np.float16([0.01, 0.005] * n).tobytes(), np.uint8).reshape(n, 4)
    if ty == "Q6_K": blk[:, 208:210] = np.frombuffer(np.float16([0.003] * n).tobytes(), np.uint8).reshape(n, 2)
    q = G.predict(blk, ref.reshape(n, wpb), ty).astype(np.int32)
    q += (rng.random(q.shape) < noise) * rng.choice([-1, 1], q.shape)
    blk[:, cs] = G.code_bytes(np.clip(q, lo, hi).astype(np.int16), ty)
    return blk.reshape(-1)

FAIL = [0]
def check(name, ok):
    print(("PASS  " if ok else "FAIL  ") + name)
    if not ok: FAIL[0] += 1

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def mlc(*args):
    r = subprocess.run([sys.executable, "-m", "mlcodec_gguf"] + list(args), capture_output=True, text=True,
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return r.returncode, r.stdout + r.stderr

def write_st(path, name, arr):
    """a minimal real .safetensors: 8-byte header length, the JSON header, then the raw tensor bytes"""
    import struct
    a = np.ascontiguousarray(arr, dtype=np.float32)
    hdr = json.dumps({name: {"dtype": "F32", "shape": list(a.shape), "data_offsets": [0, a.nbytes]}}).encode()
    pad = (-len(hdr)) % 8
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr) + pad)); f.write(hdr); f.write(b" " * pad); f.write(a.tobytes())


def main_cache():
    """the real Hugging Face cache shape: a quant folder and its base model side by side under different names"""
    root = tempfile.mkdtemp(prefix="mirror_hub")
    hub = os.path.join(root, "hub"); out = os.path.join(root, "mirror"); back = os.path.join(root, "back")
    sha1 = "a" * 40; sha2 = "b" * 40
    qd = os.path.join(hub, "models--someone--Tiny-Instruct-GGUF", "snapshots", sha1)
    wd = os.path.join(hub, "models--theorg--Tiny-Instruct", "snapshots", sha2)
    os.makedirs(qd); os.makedirs(wd)
    rows, cols = 8, 512
    ref = rng.standard_normal(rows * cols).astype(np.float32).reshape(rows, cols)
    write(os.path.join(qd, "Tiny-Instruct-Q4_K.gguf"), [("blk.0.attn_q.weight", near(ref.reshape(-1), "Q4_K", 0.0), "Q4_K", (rows, cols))])
    write_st(os.path.join(wd, "model.safetensors"), "blk.0.attn_q.weight", ref)
    want = {f: sha(os.path.join(qd, f)) for f in sorted(os.listdir(qd))}

    rc, log = mlc("mirror", hub, out)
    check("cache layout: exit 0", rc == 0)
    check("cache layout: the base model's weights are found one folder away",
          "float weights found in" in log and "models--theorg--Tiny-Instruct" in log)
    man = json.load(open(os.path.join(out, "MIRROR.json")))
    v = next(iter(man["repos"].values()))
    check("cache layout: the weights are recorded as needed, not stored", len(v["needs"]) == 1)
    check("cache layout: the container is a small share of the quant", v["stored"] < 0.25 * v["raw"])
    rc, log = mlc("restore", out, "--to", back)
    got = {f: sha(os.path.join(back, f)) for f in sorted(os.listdir(back))} if os.path.isdir(back) else {}
    check("cache layout: rebuilt byte for byte with the outside weights", rc == 0 and got == want)
    print("   container %d of %d bytes (%.2f %%)" % (v["stored"], v["raw"], 100.0 * v["stored"] / v["raw"]))

    rc, log = mlc("mirror", hub, os.path.join(root, "m2"), "--no-find-weights")
    man2 = json.load(open(os.path.join(root, "m2", "MIRROR.json")))
    v2 = next(iter(man2["repos"].values()))
    check("--no-find-weights leaves the container larger and needing nothing",
          rc == 0 and not v2["needs"] and v2["stored"] > v["stored"])
    print("   without the weights: %d bytes (%.2f %%), with them: %d (%.2f %%)"
          % (v2["stored"], 100.0 * v2["stored"] / v2["raw"], v["stored"], 100.0 * v["stored"] / v["raw"]))
    shutil.rmtree(root, ignore_errors=True)


def main():
    root = tempfile.mkdtemp(prefix="mirror_test")
    models = os.path.join(root, "models"); out = os.path.join(root, "mirror"); back = os.path.join(root, "back")
    want = {}
    for mdl, n in (("alpha", 4096), ("beta", 2048)):
        d = os.path.join(models, mdl); os.makedirs(d)
        rows, cols = 8, n // 8
        ref = rng.standard_normal(n).astype(np.float32).reshape(rows, cols)
        write(os.path.join(d, mdl + "-f32.gguf"), [("blk.0.attn_q.weight", ref, None, None)])
        for ty, noise in (("Q4_K", 0.02), ("Q6_K", 0.01)):
            blk = near(ref.reshape(-1), ty, noise)
            write(os.path.join(d, "%s-%s.gguf" % (mdl, ty)), [("blk.0.attn_q.weight", blk, ty, (rows, cols))])
        for f in sorted(os.listdir(d)): want[f] = sha(os.path.join(d, f))
    check("fixture: two model folders, three files each", len(want) == 6)

    rc, log = mlc("mirror", models, out)
    check("gguf-mirror exit 0", rc == 0)
    check("gguf-mirror names both folders", "alpha" in log and "beta" in log)
    check("gguf-mirror says the originals were not touched", "not touched or deleted" in log)
    man = json.load(open(os.path.join(out, "MIRROR.json")))
    check("MIRROR.json lists both model folders", sorted(man["repos"]) == ["alpha", "beta"])
    check("one container per model folder", all(os.path.exists(os.path.join(out, v["container"])) for v in man["repos"].values()))
    check("every container verified at pack time", all(v["verified"] for v in man["repos"].values()))
    check("each folder's three files are recorded", all(len(v["files"]) == 3 for v in man["repos"].values()))

    shutil.rmtree(models)                                  # the lab deletes the originals
    rc, log = mlc("restore", out, "--to", back)
    check("gguf-restore exit 0 after the originals are gone", rc == 0)
    got = {f: sha(os.path.join(back, f)) for f in sorted(os.listdir(back))} if os.path.isdir(back) else {}
    check("every file came back", sorted(got) == sorted(want))
    check("every file is byte for byte the original", got == want)

    one = os.path.join(root, "one")
    rc, log = mlc("restore", out, "--to", one, "--repo", "alpha", "--name", "alpha-Q4_K.gguf")
    check("one named file alone, from one folder", rc == 0 and os.path.isdir(one) and
          sha(os.path.join(one, "alpha-Q4_K.gguf")) == want["alpha-Q4_K.gguf"])

    rc, log = mlc("restore", out, "--to", one, "--repo", "nosuch")
    check("an unknown model folder is refused by name", rc == 1 and "nosuch" in log)
    two = os.path.join(root, "two"); rc, log = mlc("restore", out, "--to", two, "--name", "alpha-Q4_K.gguf")
    check("one named file without naming its folder", rc == 0 and os.listdir(two) == ["alpha-Q4_K.gguf"])
    rc, log = mlc("restore", out, "--to", two, "--name", "nosuch.gguf")
    check("a name the mirror does not hold is refused", rc == 1 and "nosuch.gguf" in log)
    box = os.path.join(out, man["repos"]["alpha"]["container"]); need = [n["path"] for n in man["repos"]["alpha"]["needs"]]
    ext = ["--external"] + need if need else []; q4 = os.path.join(two, "alpha-Q4_K.gguf"); junk = os.path.join(root, "junk.fdlg")
    with open(junk, "wb") as f: f.write(b"x" * 100)
    rc, log = mlc("unpack", box, two, "--name", "nosuch.gguf", *ext)
    check("gguf-unpack refuses a name the container does not hold", rc == 1 and "does not hold nosuch.gguf" in log and "Traceback" not in log)
    rc, log = mlc("unpack", box, two, "--name", "alpha-Q4_K.gguf", *ext)
    check("gguf-unpack counts only the files asked for", rc == 0 and "rebuilt 1 files" in log)
    for what, args, code in (("a damaged container", ("info", junk), 1), ("a missing container", ("unpack", junk + "x", two), 1), ("a missing file to pack", ("pack", junk + "y", junk + "x"), 1),
                             ("a .safetensors candidate", ("rank", q4, os.path.join(root, "w.safetensors")), 1), ("gguf-verify without weights in the folder", ("verify", q4, "--weights", root), 3),
                             ("gguf-verify with a wrong option", ("verify", q4, "--nosuch"), 3)):
        if what.startswith("a .safe"):
            with open(args[2], "wb") as f: f.write((2).to_bytes(8, "little") + b"{}")
        rc, log = mlc(*args); check("%s: one line and exit code %d" % (what, code), rc == code and "error" in log and "Traceback" not in log)
        if what.startswith("a .safe"): os.remove(args[2])
    rc, log = mlc("mirror", os.path.join(root, "empty_nothing"), out)
    check("a folder with no gguf files is refused", rc == 1)

    shutil.rmtree(root, ignore_errors=True)
    main_cache()
    print("gguf mirror tests " + ("passed" if not FAIL[0] else "FAILED %d" % FAIL[0]))
    return 1 if FAIL[0] else 0

if __name__ == "__main__":
    sys.exit(main())
