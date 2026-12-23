# Security

## Supported versions

Fixes go into the latest version.

## Report a problem

Please do not describe a vulnerability in public. Open [an issue](https://github.com/sofffik/mlcodec-gguf/issues) that only says that you found a
security problem and in which part. The author answers there and agrees with you on a private way to send the details.

## What to know before you open files from others

- Files written by `mlcodec compress` and GGUF containers hold data, not programs. Reading them runs no code from them.
- PyTorch checkpoints: metadata is JSON by default. Use `allow_pickle=True` only for files you trust, because pickle can run code.
- Checksums and SHA-256 inside a file find damage and mistakes. They do **not** protect from someone who changes a file and its hash on
  purpose. To be sure, compare the SHA-256 with one from a source you trust.
- `pull` reads `mlcodec.json`, which may come from a stranger. It accepts plain repository and file names only, fetches only
  `.safetensors` and `.gguf` files, and checks the SHA-256 of the container and of the weights.
- A rebuilt GGUF file is as safe as the original was. mlcodec does not look for harmful content.
- `verify` shows that the tensors come from certain weights. It does **not** check the chat template, the tokenizer and the other
  metadata, and it does not judge the weights. It is not a virus scanner.
- `MIRROR.json`, written by `mirror`, holds full paths of your folders.
