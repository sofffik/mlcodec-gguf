"""Direct test: python tests/test_docs.py. The documentation: every relative link, heading and image exists, the diagrams are
well-formed SVG with a title and a description, the option lists of docs/commands.md are those of the program, and the
examples run. Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md)."""
import inspect, os, re, shutil, subprocess, sys, tempfile
import xml.etree.ElementTree as ET
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
DOCS = os.path.join(ROOT, "docs")
if not os.path.isdir(DOCS): print("test_docs: SKIPPED (no docs folder)"); sys.exit(0)
fails = 0
def check(name, bad):
    global fails; fails += bool(bad); print("[%s] %s%s" % ("FAIL" if bad else "PASS", name, "".join("\n    " + str(b) for b in bad)))
def read(p):
    with open(p, encoding="utf-8") as f: return f.read()
def plain(t): return re.sub(r"^```.*?^```", "", t, flags=re.S | re.M)
def heads(p):
    """the anchors GitHub makes from the headings of a page"""
    seen, out = {}, set()
    for h in re.findall(r"^#+ (.*)$", plain(read(p)), re.M):
        h = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", h.strip()); s = re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-"); n = seen.get(s, 0); seen[s] = n + 1
        out.add(s if not n else "%s-%d" % (s, n))
    return out

pages = [os.path.join(d, n) for d, dirs, names in os.walk(ROOT) for n in names if n.endswith(".md") or n == "llms.txt"
         if not {".git", "research", "build", "node_modules"} & set(os.path.relpath(d, ROOT).split(os.sep))]
bad = []                                                                               # paths written in commands and text
for p in pages:
    for x in re.findall(r"(?<![\w./-])((?:examples|tests|tools|benchmarks|docs|src_c)/[\w./-]*\w)", re.sub(r"\]\([^)]*\)|https?:\S+", "", read(p))):
        if not os.path.exists(os.path.join(ROOT, x)): bad.append("%s: %s" % (os.path.relpath(p, ROOT), x))
check("paths named in the text", sorted(set(bad)))
bad, images = [], set()
for p in pages:
    t = re.sub(r"`[^`\n]*`", "", plain(read(p)))
    links = re.findall(r"(!?)\[[^\]]*\]\(([^)\s]+)\)", t) + [("!", x) for x in re.findall(r'(?:src|srcset)="([^"]+)"', t)]
    links += [("", x) for x in re.findall(r"\]\(([^)\s]+)\)", t)]                       # an image inside a link
    for img, x in links:
        if re.match(r"[a-z]+:", x): continue
        path, _, anchor = x.partition("#"); q = os.path.normpath(os.path.join(os.path.dirname(p), path)) if path else p
        if not os.path.exists(q): bad.append("%s -> %s" % (os.path.relpath(p, ROOT), x))
        elif anchor and q.endswith(".md") and anchor not in heads(q): bad.append("%s -> no heading %s" % (os.path.relpath(p, ROOT), x))
        if img and q.endswith(".svg"): images.add(q)
check("links, headings and images of %d pages" % len(pages), sorted(set(bad)))

bad = []; svg = os.path.join(ROOT, "docs", "images")
for n in sorted(os.listdir(svg)):
    if n == "src": continue
    x = ET.fromstring(read(os.path.join(svg, n))); ns = "{http://www.w3.org/2000/svg}"
    if not (x.findtext(ns + "title") and x.findtext(ns + "desc")): bad.append(n + ": no title or desc")
    if re.search(r"<script|<foreignObject|@import|href=\"http", read(os.path.join(svg, n))): bad.append(n + ": outside content")
    if os.path.join(svg, n) not in images: bad.append(n + ": not used")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import diagrams
for n in sorted(os.listdir(os.path.join(svg, "src"))):
    for dark, tag in enumerate(("light", "dark")):
        q = "%s-%s.svg" % (n[:-4], tag)
        if not os.path.exists(os.path.join(svg, q)) or read(os.path.join(svg, q)) != diagrams.build(n[:-4], dark): bad.append(q + ": run tools/diagrams.py")
check("diagrams", bad)
check("every page is in the index", [n for n in os.listdir(DOCS) if n.endswith(".md") and n != "README.md" and "(%s)" % n not in read(os.path.join(DOCS, "README.md"))])

env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT] + os.environ.get("PYTHONPATH", "").split(os.pathsep)), PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
def run(args, cwd): return subprocess.run(args, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
bad = []; sections = dict(re.findall(r"^## (pack|unpack|info|rank|verify|recipe|pull|mirror|restore)\n(.*?)(?=^## |\Z)", read(os.path.join(DOCS, "commands.md")), re.S | re.M))
code = re.findall(r'cmd == "(\w+)"', read(os.path.join(ROOT, "mlcodec_gguf", "__main__.py")))
if sorted(set(code)) != sorted(sections): bad.append("commands in the code %s, on the page %s" % (sorted(set(code)), sorted(sections)))
for c, body in sections.items():
    real = set(re.findall(r"(--[a-z][\w-]*)", run([sys.executable, "-m", "mlcodec_gguf", c, "-h"], ROOT).stdout)) - {"--help", "--threads"}
    usage = set(re.findall(r"(--[a-z][\w-]*)", re.search(r"^```text\n(.*?)^```", body, re.S | re.M).group(1))); table = set(re.findall(r"^\| `(--[a-z][\w-]*)", body, re.M))
    if usage != real or table != real: bad.append("%s: code %s, usage line %s, table %s" % (c, sorted(real), sorted(usage), sorted(table)))
check("options of the nine commands", bad)

try: import zstandard  # noqa: F401
except ImportError: print("examples: SKIPPED (need zstandard)"); sys.exit(bool(fails))
from mlcodec_gguf import gguf_hub, gguf_repo, gguf_verify
page = read(os.path.join(DOCS, "python.md")); bad = []
for f in (gguf_repo.pack, gguf_repo.unpack, gguf_repo.rank_external, gguf_verify.verify, gguf_hub.recipe, gguf_hub.pull):
    s = (f.__name__ + str(inspect.signature(f))).replace("<built-in function print>", "print").replace("'", '"')
    if s not in page: bad.append(s)
check("signatures on the Python page", bad)

with tempfile.TemporaryDirectory() as d:
    ex = os.path.join(d, "gguf"); shutil.copytree(os.path.join(ROOT, "examples"), ex, ignore=shutil.ignore_patterns("demo", "demo-*", "__pycache__"))
    bad = []
    for n in ("publish_recipe.py", "build_on_demand.py", "repeat_experiment.py"):
        r = run([sys.executable, n], ex)
        if r.returncode: bad.append(n + ": " + r.stdout[-1500:])
        for x in os.listdir(ex):
            if x.startswith("demo-"): shutil.rmtree(os.path.join(ex, x), ignore_errors=True)
    check("the example programs", bad)
    r = run([sys.executable, "-c", "\n".join(re.findall(r"^```python\n(.*?)^```", page, re.S | re.M))], ex)
    check("the blocks of the Python page", [] if r.returncode == 0 and "exact {'exact': 17}" in r.stdout and "needs the external file" in r.stdout else [r.stdout[-1500:]])
    # the first pages' commands, one after another, with the program instead of the word mlcodec-gguf
    m = [sys.executable, "-m", "mlcodec_gguf"]; q = ["demo/quants/Tiny-%s.gguf" % x for x in ("Q4_K_M", "Q6_K", "IQ4_XS")]; w = ["demo/weights/model.safetensors"]; i = ["--imatrix", "demo/quants/Tiny.imatrix"]
    steps = [(["pack", "q.fdlg"] + q + ["--external"] + w + i, 0, "(0.64 %)"), (["info", "q.fdlg"], 0, "needs  model.safetensors"),
             (["unpack", "q.fdlg", "r", "--external"] + w, 0, "rebuilt EXACT"), (["verify", q[0], "--weights", "demo/weights"], 0, "EXACT - 17 of 17"),
             (["verify", q[0], "--weights", "nothing.safetensors"], 3, "error:"), (["unpack", "q.fdlg", "r2"], 1, "this container needs the external file")]
    bad = []
    for a, code, text in steps:
        r = run(m + a, ex)
        if r.returncode != code or text not in r.stdout: bad.append("%s: exit code %d, %s" % (a, r.returncode, r.stdout[-400:]))
    check("the commands of Getting started and their exit codes", bad)
print("docs tests passed" if not fails else "%d FAILED" % fails); sys.exit(bool(fails))
