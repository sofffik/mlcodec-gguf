"""A small folder instead of the quants: what gguf-recipe writes and how gguf-pull rebuilds the files from it.

    python publish_recipe.py             works in ./demo-publish, downloads and uploads nothing

The two commands normally talk to the Hugging Face Hub. Here two functions of mlcodec_gguf.gguf_hub are replaced, so that a local
file plays the part of the weights repository "example/Tiny". Everything else is the real code.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md)."""
import filecmp
import json
import os
import shutil

from demo_model import make
from mlcodec_gguf import gguf_hub

COMMIT = "0123456789abcdef0123456789abcdef01234567"          # a real repository gives its own commit

shutil.rmtree("demo-publish", ignore_errors=True)
weights, quants, matrix = make("demo-publish/demo")

# the pretended Hub
gguf_hub._weights_of = lambda repo, revision=None: (COMMIT, ["model.safetensors"])
gguf_hub._fetch = lambda repo, path, revision=None: weights

# the uploader: mlcodec-gguf recipe demo-publish/recipe ... --weights-repo example/Tiny --imatrix ...
gguf_hub.recipe("demo-publish/recipe", quants, "example/Tiny", imatrix=matrix, log=print)
print("\nthe folder to upload:")
for name in sorted(os.listdir("demo-publish/recipe")):
    print("%10d bytes  %s" % (os.path.getsize("demo-publish/recipe/" + name), name))
print("\nthe weights it names:")
print(json.dumps(json.load(open("demo-publish/recipe/mlcodec.json"))["needs"], indent=1))

# the reader: mlcodec-gguf pull demo-publish/recipe --to demo-publish/rebuilt
print()
gguf_hub.pull("demo-publish/recipe", "demo-publish/rebuilt", log=print)
same = all(filecmp.cmp(q, "demo-publish/rebuilt/" + os.path.basename(q), shallow=False) for q in quants)
print("all files identical:", same)
raise SystemExit(0 if same else 1)
