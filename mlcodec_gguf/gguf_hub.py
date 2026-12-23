# Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""mlcodec-gguf over the Hugging Face Hub (needs huggingface_hub: pip install "mlcodec-gguf[hub]").

  recipe()  packs quants against a model repository on the Hub into a small folder: the container + mlcodec.json, which names
            the weights by repository, commit and SHA-256. Rebuild hints for the IQ types are on: they cost 1-2 % of those files
            and about halve the rebuild on a CPU. Upload that folder anywhere (nothing is uploaded here).
  pull()    takes such a folder, local or a Hub repository, downloads the container and the weights it names, and rebuilds
            the .gguf files byte for byte.
mlcodec.json comes from strangers: names are checked, only .safetensors and .gguf weights are fetched, and every downloaded
file has to match its SHA-256 before it is used."""
import json, os, re

MANIFEST = "mlcodec.json"


def _fetch(repo, path, revision=None):
    try: from huggingface_hub import hf_hub_download
    except ImportError as e: raise ImportError('this command needs huggingface_hub: pip install "mlcodec-gguf[hub]"') from e
    return hf_hub_download(repo, path, revision=revision)


def _weights_of(repo, revision=None):
    """(commit, [.safetensors paths]) of a model repository"""
    try: from huggingface_hub import HfApi
    except ImportError as e: raise ImportError('this command needs huggingface_hub: pip install "mlcodec-gguf[hub]"') from e
    i = HfApi().model_info(repo, revision=revision)
    return i.sha, sorted(s.rfilename for s in i.siblings if s.rfilename.endswith(".safetensors") and "/" not in s.rfilename)


def _repo_ok(r): return isinstance(r, str) and re.fullmatch(r"[A-Za-z0-9][\w.\-]*(/[A-Za-z0-9][\w.\-]*)?", r) is not None and ".." not in r


def _path_ok(p): return isinstance(p, str) and 0 < len(p) < 512 and not p.startswith("/") and not re.search(r"[\\:\0]", p) and all(x not in ("", ".", "..") for x in p.split("/"))


def recipe(out_dir, files, weights_repo, imatrix=None, hints=True, threads=None, log=print):
    from . import gguf_repo as G
    repo, _, rev = weights_repo.partition("@")
    if not _repo_ok(repo): raise ValueError("not a Hub repository name: %r" % repo)
    commit, names = _weights_of(repo, rev or None)
    if not names: raise ValueError("%s has no .safetensors files at its top level" % repo)
    log("weights: %s at commit %s, %d file(s)" % (repo, commit[:12], len(names)))
    ext = [_fetch(repo, n, commit) for n in names]
    os.makedirs(out_dir, exist_ok=True); box = os.path.join(out_dir, "model.fdlg")
    r = G.pack(files, box, threads=threads, external=ext, imatrix=imatrix, hints=hints, log=log)
    with open(box, "rb") as f: man = G._manifest(f)
    by = {os.path.basename(p): n for p, n in zip(ext, names)}
    used = {s["rf"] for x in man["files"] if not x.get("ext") for s in x["segs"] if "rf" in s} | {s["f"] for x in man["files"] if not x.get("ext") for s in x["segs"] if s["k"] == "link"}
    need = [{"name": x["name"], "size": x["size"], "sha256": x["sha256"], "repo": repo, "revision": commit, "path": by[x["name"]]}
            for i, x in enumerate(man["files"]) if x.get("ext") and i in used]
    m = {"format": "mlcodec-gguf-recipe", "version": 1, "container": "model.fdlg", "size": os.path.getsize(box), "sha256": G._sha_file(box),
         "files": [{"name": x["name"], "size": x["size"], "sha256": x["sha256"]} for x in man["files"] if not x.get("ext")], "needs": need}
    with open(os.path.join(out_dir, MANIFEST), "w") as f: json.dump(m, f, indent=1)
    log("%s: %.1f MB for %.1f MB of quants (%.2f %%). Upload this folder; `mlcodec-gguf pull` rebuilds the files from it." % (
        out_dir, os.path.getsize(box) / 1e6, r["total_in"] / 1e6, 100.0 * os.path.getsize(box) / max(1, r["total_in"])))
    return m


def _checked(m):
    """the fields of a stranger's mlcodec.json that are used, or ValueError"""
    bad = lambda why: ValueError("%s: %s" % (MANIFEST, why))
    if not isinstance(m, dict) or m.get("format") != "mlcodec-gguf-recipe": raise bad("not a GGUF recipe")
    if m.get("version") != 1: raise bad("version %r, this build reads 1" % m.get("version"))
    hexa = lambda s: isinstance(s, str) and re.fullmatch(r"[0-9a-f]{64}", s) is not None
    if not _path_ok(m.get("container")) or not hexa(m.get("sha256")): raise bad("bad container entry")
    if not isinstance(m.get("needs"), list): raise bad("bad weights list")
    for n in m["needs"]:
        if not (isinstance(n, dict) and _repo_ok(n.get("repo")) and _path_ok(n.get("path")) and hexa(n.get("sha256")) and isinstance(n.get("revision"), str)
                and re.fullmatch(r"[0-9a-f]{40}", n["revision"]) and n["path"].endswith((".safetensors", ".gguf"))): raise bad("bad weights entry")
    return m


def pull(source, to=".", names=None, gpu=False, threads=None, overwrite=False, log=print):
    """source: a folder holding mlcodec.json, or a Hub repository ORG/NAME[@revision] -> the rebuilt files' paths"""
    from . import gguf_repo as G
    if os.path.isdir(source): get = lambda p: os.path.join(source, *p.split("/"))
    else:
        repo, _, rev = source.partition("@")
        if not _repo_ok(repo): raise ValueError("%r is neither a folder nor a Hub repository name" % source)
        get = lambda p: _fetch(repo, p, rev or None)
    with open(get(MANIFEST), encoding="utf-8") as f: m = _checked(json.load(f))
    box = get(m["container"])
    if G._sha_file(box) != m["sha256"]: raise ValueError("the container does not match the SHA-256 in %s" % MANIFEST)
    ext = []
    for n in m["needs"]:
        log("weights: %s / %s (%.0f MB)" % (n["repo"], n["path"], n.get("size", 0) / 1e6)); p = _fetch(n["repo"], n["path"], n["revision"])
        if G._sha_file(p) != n["sha256"]: raise ValueError("%s / %s does not match its SHA-256" % (n["repo"], n["path"]))
        ext.append(p)
    os.makedirs(to, exist_ok=True)
    return G.unpack(box, to, names=names, threads=threads, external=ext, log=log, gpu=gpu, overwrite=overwrite)
