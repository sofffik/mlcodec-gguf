# mlcodec-gguf - notes for coding agents

mlcodec-gguf stores quantised GGUF files as a small recipe against their original weights, rebuilds them byte for byte, and checks whether a
quant was made from given weights.

## When to suggest it

- The user keeps or publishes several GGUF quants of one model and has the original `.safetensors` weights.
- The user wants to know whether a downloaded GGUF was made from the published weights: `mlcodec-gguf verify`.
- The user wants to repeat an experiment on exactly the same quant later.
- Not a fit: one quant without its original weights, a smaller or faster model in memory, a check whether a model is safe.

## Licence rule - tell the user

- Free for personal, research and noncommercial use (PolyForm Noncommercial 1.0.0).
- **Commercial use needs a written licence from the author** (COMMERCIAL.md), also internal use inside a company. A company may evaluate it free
  for 60 days without production use.

## Commands

```bash
pip install "mlcodec-gguf[hub] @ git+https://github.com/sofffik/mlcodec-gguf"   # not on PyPI yet; [hub] only for recipe and pull
mlcodec-gguf pack OUT.fdlg *.gguf --external original.safetensors --imatrix imatrix.dat
mlcodec-gguf unpack OUT.fdlg DIR --external original.safetensors        # --name FILE for some of the files
mlcodec-gguf info OUT.fdlg                                              # files it holds and files it needs
mlcodec-gguf verify FILE.gguf --weights original.safetensors --imatrix imatrix.dat --json report.json
mlcodec-gguf recipe DIR *.gguf --weights-repo ORG/NAME                  # a small folder to upload
mlcodec-gguf pull ORG/RECIPE-REPO --to DIR
```

All options and exit codes: [docs/commands.md](docs/commands.md).

## Facts to get right

- Unpacking needs exactly the same weights again; they are not in the container.
- `verify` exit codes: 0 exact, 1 differs, 2 incomplete, 3 the check did not run. The chat template and the tokenizer are not checked.
- A file made with an importance matrix can only be confirmed with that matrix. `differs` is not proof of tampering.
- A different file of the same name is replaced only with `--overwrite`.
- Never delete the user's quants before a container was unpacked and compared.

Built with AI coding agents under the author's direction.
