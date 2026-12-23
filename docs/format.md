# The container format

## `FDLGGUF1` — GGUF repository container (`mlcodec_gguf.gguf_repo`, `src_c/ggufq.c`)

```text
"FDLGGUF1" | blobs... | JSON manifest | uint64 LE manifest_len | "FDLGGUF1"
```

One seat per tensor (name, element count); byte-identical tensors are links; non-tensor bytes zstd; a rejected
quant type is stored whole. Container `version`:

| version | adds |
|---|---|
| 5 | the base form; one seat per tensor; predicted block law (`lawp` 0 stored, 1 full search); `q` segments; `rc`/`lc` absent = zstd; read |
| 6 | external references from another repository: manifest `files` entry `ext` 1, segments kind `ext`, `name`/`size`/`sha256`, named not stored; written when `external=` non-empty; read |
| 7 | integer-coder residuals: `q` segments may carry `rc` / `lc`, `lawp` 2 (law from the search starting point, `laws="fast"`), `pm` / `pc` (permuted reference rows); rejected in older containers; read. **The last version of format 1** (tag `format-v1`) |
| 8 | **format 2, not frozen**: stored column orders of a reference (`pq` / `pqc`, `fx` segments only) an outside header (`"d": 2`), and `h16` on a `q` segment without `cx` (the reference values pass through fp16 before anything is predicted from them); written only when a tensor needs one of them, otherwise `pack` still writes 7; a format-1 reader refuses it (version check), never misreads it; read |

`pack(..., laws="predict" | "fast")`: `predict` (default) re-runs llama.cpp's own search on the reference and keeps
the difference; `fast` predicts the K-type law from the search's starting point (one pass a sub-block;
`gq_lawcheap2` / `law_cheap_sm`); `unpack` needs no flag. Block-law prediction `gq_lawpred2` / `gq_lawcond2`: the
sub-block scale search is done once a block (`gq_lawpred2` also returns `sm`, `gq_lawcond2` re-derives scales from
it without a second search; `lawp` 1 / 2); the law is bit for bit the same as `gq_lawpred`. Manifest validated on
read (`_validate` reads 5, 6, 7, 8). `gq_init` fills tables once at load.
