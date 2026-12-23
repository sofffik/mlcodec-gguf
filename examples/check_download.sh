#!/bin/sh
# Was this quant really made from these weights? Three cases and their exit codes.
#   sh check_download.sh            works in ./demo-check, downloads nothing
# Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
here=$(cd "$(dirname "$0")" && pwd)
rm -rf demo-check && mkdir demo-check && cd demo-check || exit 1
python "$here/demo_model.py" demo > /dev/null || exit 1

check() { echo "== $1"; shift; mlcodec-gguf verify "$@"; echo "exit code $?"; }

check "an honest file" demo/quants/Tiny-Q4_K_M.gguf --weights demo/weights --json report.json

mkdir changed && cp demo/quants/Tiny-Q4_K_M.gguf changed/
printf 'x' | dd of=changed/Tiny-Q4_K_M.gguf bs=1 seek=3000000 conv=notrunc 2> /dev/null
check "one byte changed" changed/Tiny-Q4_K_M.gguf --weights demo/weights --imatrix demo/quants/Tiny.imatrix

mkdir alone && cp demo/quants/Tiny-Q4_K_M.gguf alone/
check "an honest file without its importance matrix" alone/Tiny-Q4_K_M.gguf --weights demo/weights
exit 0
