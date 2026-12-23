"""Direct test: python tests/test_gguf_no_loss.py. Packing and unpacking never lose a file of the user: a failed pack keeps the old
container, a pack over one of its inputs is refused, unpacking touches only the files asked for, and a failed unpack changes nothing."""
import os, shutil, subprocess, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R)
try: import zstandard  # noqa: F401
except ImportError: print("test_gguf_no_loss: SKIPPED (needs zstandard)"); sys.exit(0)
DEMO = os.path.join(R, "examples", "demo_model.py")
if not os.path.exists(DEMO): print("test_gguf_no_loss: SKIPPED (no examples folder)"); sys.exit(0)
from mlcodec_gguf import gguf_repo as G
FAIL = [0]
def check(name, ok):
    print(("PASS  " if ok else "FAIL  ") + name); FAIL[0] += not ok
def quiet(s): pass
def rd(p):
    if not os.path.exists(p): return None
    with open(p, "rb") as f: return f.read()
def wr(p, b):
    with open(p, "wb") as f: f.write(b)
def fails(*a, **k):
    try: G_call(*a, **k)
    except Exception as e: return str(e) or type(e).__name__
    return None
def G_call(fn, *a, **k): return fn(*a, log=quiet, **k)

def main():
    subprocess.run([sys.executable, DEMO], check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, PYTHONPATH=os.pathsep.join([R] + os.environ.get("PYTHONPATH", "").split(os.pathsep))))
    qs = sorted("demo/quants/" + f for f in os.listdir("demo/quants") if f.endswith(".gguf")); W = "demo/weights/model.safetensors"
    G.pack(qs, "a.fdlg", external=[W], log=quiet); G.pack(qs, "n.fdlg", log=quiet); old = rd("a.fdlg")
    real, n = G._res_pack, [0]
    def boom(*a, **k):
        n[0] += 1
        if n[0] > 3: raise OSError("disk full")
        return real(*a, **k)
    G._res_pack = boom
    try: err = fails(G.pack, qs, "a.fdlg", external=[W])
    finally: G._res_pack = real
    check("a pack that fails midway keeps the old container", err == "disk full" and rd("a.fdlg") == old)
    check("and leaves no unfinished file", not [x for x in os.listdir(".") if x.endswith(".part")])
    for p in (qs[0], W):
        keep = rd(p); err = fails(G.pack, qs, p, external=[W])
        check("a pack over its own input %s is refused" % os.path.basename(p), bool(err) and "own inputs" in err and rd(p) == keep)
    for box, ext in (("a.fdlg", [W]), ("n.fdlg", [])):
        ok = True
        for q in qs:
            me = os.path.basename(q); d = "out-%s-%s" % (box[0], me); os.makedirs(d)
            for x in qs: wr(os.path.join(d, os.path.basename(x)), b"mine")
            ok &= "already there" in (fails(G.unpack, box, d, names=[me], external=ext) or "") and rd(os.path.join(d, me)) == b"mine"
            got = G.unpack(box, d, names=[me], external=ext, log=quiet, overwrite=True)
            ok &= fails(G.unpack, box, d, names=[me], external=ext) is None      # the same file again is no conflict
            ok &= got == [os.path.join(d, me)] and rd(got[0]) == rd(q) and sorted(os.listdir(d)) == sorted(os.path.basename(x) for x in qs)
            ok &= all(rd(os.path.join(d, os.path.basename(x))) == b"mine" for x in qs if x != q)
        check("unpacking replaces a different file only when told to, and leaves the others alone, %s weights" % ("with" if ext else "without"), ok)
    bad = bytearray(old); bad[len(bad) // 3] ^= 255; wr("bad.fdlg", bad); os.makedirs("o3"); mine = os.path.join("o3", os.path.basename(qs[0])); wr(mine, b"mine")
    err = fails(G.unpack, "bad.fdlg", "o3", external=[W], overwrite=True)
    check("a damaged container changes nothing in the folder", bool(err) and rd(mine) == b"mine" and len(os.listdir("o3")) == 1)

if __name__ == "__main__":
    home = os.getcwd(); tmp = tempfile.mkdtemp(prefix="gguf_no_loss"); os.chdir(tmp)
    try: main()
    finally: os.chdir(home); shutil.rmtree(tmp, ignore_errors=True)
    print("gguf no-loss tests " + ("passed" if not FAIL[0] else "FAILED %d" % FAIL[0])); sys.exit(1 if FAIL[0] else 0)
