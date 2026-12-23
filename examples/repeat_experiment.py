"""Run an old experiment again on exactly the same model file, without having kept the file.

    python repeat_experiment.py          works in ./demo-experiment

record() writes the container and a note with the SHA-256 of the quant, of the container and of the weights. bring_back()
rebuilds the quant and compares it with the note. Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md)."""
import hashlib
import json
import os
import shutil

import mlcodec_gguf
from demo_model import make
from mlcodec_gguf import gguf_repo


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""): h.update(block)
    return h.hexdigest()


def record(folder, quant, weights, imatrix=None, **settings):
    """settings: whatever else the experiment needs to be repeated (prompt, seed, the version of the program)"""
    os.makedirs(folder, exist_ok=True)
    container = os.path.join(folder, "model.fdlg")
    gguf_repo.pack([quant], container, external=[weights], imatrix=imatrix, log=lambda line: None)
    note = {"quant": os.path.basename(quant), "sha256": sha256(quant), "container_sha256": sha256(container),
            "weights": os.path.basename(weights), "weights_sha256": sha256(weights), "mlcodec-gguf": mlcodec_gguf.__version__, "settings": settings}
    with open(os.path.join(folder, "experiment.json"), "w") as f: json.dump(note, f, indent=1)
    return note


def bring_back(folder, weights, to):
    with open(os.path.join(folder, "experiment.json")) as f: note = json.load(f)
    container = os.path.join(folder, "model.fdlg")
    if sha256(container) != note["container_sha256"]: raise ValueError("the container is not the recorded one")
    path, = gguf_repo.unpack(container, to, external=[weights], check_external="first", log=lambda line: None)
    if sha256(path) != note["sha256"]: raise ValueError("the rebuilt file is not the recorded one")
    return path, note


if __name__ == "__main__":
    shutil.rmtree("demo-experiment", ignore_errors=True)
    weights, quants, matrix = make("demo-experiment/demo")
    note = record("demo-experiment/run-017", quants[0], weights, matrix, seed=17, prompt="Hello")
    print(json.dumps(note, indent=1))
    size = os.path.getsize(quants[0])
    os.remove(quants[0])                                           # years pass, the disk was needed

    path, note = bring_back("demo-experiment/run-017", weights, "demo-experiment/again")
    print("\n%s is back: %d bytes, SHA-256 as recorded, settings %s" % (os.path.basename(path), size, note["settings"]))
