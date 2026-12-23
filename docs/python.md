# Python

The commands are thin covers over three modules.

| Module | Functions |
| --- | --- |
| `mlcodec_gguf.gguf_repo` | `pack`, `unpack`, `rank_external` |
| `mlcodec_gguf.gguf_verify` | `verify` |
| `mlcodec_gguf.gguf_hub` | `recipe`, `pull` |

The blocks on this page run one after another, in the folder `examples/gguf`.

```python
from demo_model import make                       # tiny files, nothing is downloaded
weights, quants, matrix = make("demo")
```

## Pack and unpack

```python
from mlcodec_gguf import gguf_repo

result = gguf_repo.pack(quants, "quants.fdlg", external=[weights], imatrix=matrix, log=lambda line: None)
print("%.2f %%" % (100 * result["total_out"] / result["total_in"]))          # 0.64 %

paths = gguf_repo.unpack("quants.fdlg", "restored", names=["Tiny-Q6_K.gguf"], external=[weights], log=lambda line: None)
assert open(paths[0], "rb").read() == open("demo/quants/Tiny-Q6_K.gguf", "rb").read()
```

```text
pack(paths, out_path, threads=None, level=1, log=print, external=(), laws="predict", imatrix=None, hints=False, format2=False)
unpack(container, out_dir, names=None, threads=None, log=print, external=(), check_external="after", gpu=False, overwrite=False)
rank_external(path, candidates, threads=None, tensors=8)
```

- `pack` returns a dictionary with `files`, `total_in` and `total_out`, the last two in bytes.
- `unpack` returns the paths it wrote. Names that are not in the container are ignored, so compare the length of the list.
- `rank_external` returns `[(share, candidate), ...]`, best first.
- `log` gets one line of text at a time.

## Check a file

```python
from mlcodec_gguf import gguf_verify

report = gguf_verify.verify(quants[0], [weights], imatrix=matrix, log=lambda line: None)
print(report["verdict"], report["counts"])         # exact {'exact': 17}
for tensor in report["tensors"]:
    if tensor["status"] != "exact": print(tensor["name"], tensor.get("why"))
```

```text
verify(path, weights, imatrix=None, threads=None, log=print)
```

`weights` is a list of files. Unlike the command, the function does not open folders and does not look for a matrix.

### The report

| Field | Contents |
| --- | --- |
| `verdict` | `exact`, `differs` or `incomplete` |
| `counts` | How many tensors have which status |
| `tensors` | One entry a tensor: `name`, `type`, `status`, `from` (the tensor of the weights) and, if there is something to say, `why`, `not_reproduced`, `of`, `blocks` |
| `sha256` | SHA-256 of the quant, the weights and the matrix |
| `hint` | `matrix` if the result looks as if another matrix was used |
| `not_checked` | What the check does not cover |
| `file`, `weights`, `imatrix`, `tool`, `version` | What was checked, and with what |

| Status | Meaning |
| --- | --- |
| `exact` | Every byte is reproduced |
| `differs` | Some blocks are not |
| `misplaced` | It is a correct quant, but of another tensor |
| `reordered` | It is only reproduced after an order or factors taken from the file itself |
| `unchecked` | No tensor of the weights fits, or its scales could not be found |

## Hugging Face Hub

These need a network and the extra `hub`. The block is not run for this page. [publish_recipe.py](../examples/publish_recipe.py) runs
both functions with a pretended Hub.

```py
from mlcodec_gguf import gguf_hub

gguf_hub.recipe("recipe", ["model-Q4_K_M.gguf"], "ORG/MODEL", imatrix="model.imatrix")      # writes a folder, uploads nothing
gguf_hub.pull("YOUR-NAME/MODEL-recipe", "models", names=["model-Q4_K_M.gguf"])              # or a local folder
```

```text
recipe(out_dir, files, weights_repo, imatrix=None, hints=True, threads=None, log=print)
pull(source, to=".", names=None, gpu=False, threads=None, overwrite=False, log=print)
```

## Errors

| Exception | When |
| --- | --- |
| `ValueError` | A damaged container, a missing or wrong reference, a rebuilt file with the wrong SHA-256, not a GGUF file |
| `OSError` | A file is missing or cannot be written |
| `ImportError` | `zstandard` or `huggingface_hub` is not installed |

If `unpack` raises, it has deleted the files it started to write.

```python
try:
    gguf_repo.unpack("quants.fdlg", "restored", log=lambda line: None)       # the weights are not named
except ValueError as error:
    print(error)          # this container needs the external file model.safetensors (11442112 bytes, sha256 ...)
```

The full reference with internals: [API.md](https://github.com/sofffik/mlcodec/blob/main/docs/API.md#11-gguf-repo-mode).
