# Changelog

## 0.1.0 (unreleased)

First version as a package of its own. The code is the GGUF part of [mlcodec 0.2.13](https://github.com/sofffik/mlcodec/blob/main/CHANGELOG.md):

- Commands `pack`, `unpack`, `info`, `rank`, `verify`, `recipe`, `pull`, `mirror`, `restore`. The names used inside mlcodec, such as
  `gguf-pack`, work too.
- The container format is the same. mlcodec and mlcodec-gguf read each other's containers.
- `docs/use-cases.md` says which uses were tried on real files.
- The number coder comes from mlcodec, which is installed with it.
