# Limits

## When not to use it

| Your case | Why not | Better |
| --- | --- | --- |
| One quant and no original weights | There is nothing to predict it from. Any lossless method leaves 93-97 % of such a file (computed) | Keep the file |
| You do not keep the weights and only want to save disk space | The weights must stay. For Llama-3.2-1B they take 2.47 GB, more than the 1.83 GB of the two quants in the example | Keep the quants, or [pack them together without the weights](how-to.md#without-the-original-weights) |
| The file has to be ready at once | Rebuilding runs the search again. It takes seconds to minutes | Keep the files you use often |
| Storage is cheap and speed matters | A simpler deduplication restored about 2.6-3.2 times faster on the same machine | Deduplication, for example the ZipLLM method |
| You want a smaller model in memory | A rebuilt file has its full size. mlcodec-gguf is not a serving engine | A smaller quant |
| The weights may disappear or change | Without exactly the same weights the container is useless | Store the weights yourself |

## What decides the size

| You have | Three quants cost | Measured on |
| --- | --- | --- |
| Original weights | 0.06-2.44 % of their size | Qwen2.5-1.5B, Llama-3.2-1B, TinyLlama-1.1B: `Q4_K_M`, `Q5_K_M`, `Q6_K` |
| Original weights and the importance matrix | 0.16 % | Llama-3.2-1B: `Q4_K_M`, `Q6_K`, `IQ4_XS` |
| Nothing else | 41.3-43.5 % | the same three models as in the first row |

A quantiser that mlcodec-gguf does not know makes the container larger. The file still comes back exactly.

## What `verify` does not do

- It does **not** check the metadata: the chat template, the tokenizer, the hyper-parameters. A harmful chat template passes.
- It does **not** judge the weights. It only says that the quant comes from them.
- `DIFFERS` is not proof of tampering. Another matrix, a fine-tuned copy of the weights or an unknown quantiser give the same answer.
- Without the author's importance matrix, a file that was made with one cannot be confirmed.
- 24 of 24 real files were confirmed, up to 7B parameters. Larger models were not tested.

## Technical limits

- **Speed.** The codebook types are the slow part. One thread on an EPYC 9V74 searches IQ1-IQ3 at 1.7-5.2 MB of file per second, IQ4
  at 50-53. `--gpu` and `--hints` help. See the [table](technical.md#5-gpu-restore---gpu).
- **GPU.** `--gpu` needs an NVIDIA card and CuPy. The first run on a machine compiles for about 80 s (measured on a T4).
- **Same file names.** Two files with the same name cannot be in one container, not even in different folders.
- **Unknown tensor types.** A GGUF file the strict reader does not understand is stored whole and saves next to nothing.
- **Weights on the Hub.** `recipe` uses the `.safetensors` files at the top level of the repository. It cannot use weights that
  exist only as `.bin` files or in a subfolder.
- **`mirror`** records absolute paths. If you move the weights, `restore` does not find them. `unpack` with
  `--external` still works.
