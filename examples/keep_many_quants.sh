#!/bin/sh
# Keep many quants of one model as one small container, then get them back.
#   sh keep_many_quants.sh          works in ./demo-keep, downloads nothing
# Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
set -e
here=$(cd "$(dirname "$0")" && pwd)
rm -rf demo-keep && mkdir demo-keep && cd demo-keep
python "$here/demo_model.py" demo

echo "== pack: the weights and the matrix are read, the weights are not stored"
mlcodec-gguf pack quants.fdlg demo/quants/*.gguf --external demo/weights/model.safetensors --imatrix demo/quants/Tiny.imatrix

echo "== what the container holds and needs"
mlcodec-gguf info quants.fdlg

echo "== unpack one file, then all"
mlcodec-gguf unpack quants.fdlg one --external demo/weights/model.safetensors --name Tiny-Q6_K.gguf
mlcodec-gguf unpack quants.fdlg all --external demo/weights/model.safetensors

echo "== compare with the originals"
for f in demo/quants/*.gguf; do cmp "$f" "all/$(basename "$f")" && echo "identical: $(basename "$f")"; done
