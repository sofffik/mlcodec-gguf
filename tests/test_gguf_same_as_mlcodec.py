"""Direct test: python tests/test_gguf_same_as_mlcodec.py. mlcodec 0.2.13 holds the same commands: both write the same container bytes and
read each other's containers. Skipped when the installed mlcodec has no GGUF part."""
import os, shutil, subprocess, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R)
try: from mlcodec import gguf_repo as OLD
except ImportError: print("test_gguf_same_as_mlcodec: SKIPPED (this mlcodec has no gguf_repo)"); sys.exit(0)
from mlcodec_gguf import gguf_repo as NEW
def quiet(s): pass
def rd(p):
    with open(p, "rb") as f: return f.read()

def main():
    path = os.pathsep.join([R] + os.environ.get("PYTHONPATH", "").split(os.pathsep))
    subprocess.run([sys.executable, os.path.join(R, "examples", "demo_model.py")], check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, PYTHONPATH=path))
    qs = sorted("demo/quants/" + f for f in os.listdir("demo/quants") if f.endswith(".gguf")); W = "demo/weights/model.safetensors"; bad = 0
    for tag, k in (("weights and matrix", dict(external=[W], imatrix="demo/quants/Tiny.imatrix")), ("weights", dict(external=[W])), ("nothing", {}), ("hints", dict(external=[W], hints=True)), ("fast", dict(external=[W], laws="fast"))):
        OLD.pack(qs, "old.fdlg", log=quiet, **k); NEW.pack(qs, "new.fdlg", log=quiet, **k); same = rd("old.fdlg") == rd("new.fdlg"); ext = k.get("external", ())
        for M, box, d in ((NEW, "old.fdlg", "a"), (OLD, "new.fdlg", "b")):
            M.unpack(box, d, external=ext, log=quiet); same &= all(rd(os.path.join(d, os.path.basename(q))) == rd(q) for q in qs); shutil.rmtree(d)
        print(("PASS  " if same else "FAIL  ") + "same container, read by both, with " + tag); bad += not same
    return bad

if __name__ == "__main__":
    home = os.getcwd(); tmp = tempfile.mkdtemp(prefix="gguf_same"); os.chdir(tmp)
    try: bad = main()
    finally: os.chdir(home); shutil.rmtree(tmp, ignore_errors=True)
    print("same-as-mlcodec tests " + ("passed" if not bad else "FAILED %d" % bad)); sys.exit(1 if bad else 0)
