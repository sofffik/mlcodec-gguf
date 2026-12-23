# How-to guides

| Task | Start here |
| --- | --- |
| Keep many quants of one model in little space | [a](#a-keep-many-quants-of-one-model) |
| Check a file you downloaded | [b](#b-check-a-downloaded-file) |
| Publish a small folder instead of large files | [c](#c-publish-a-recipe-folder-on-hugging-face) |
| Build a quant only when somebody asks for it | [d](#d-build-a-quant-on-demand-on-a-server) |
| Run an old experiment on exactly the same file | [e](#e-repeat-an-old-experiment-exactly) |

Every task has a small program in [examples/gguf](../examples/README.md) that makes its own files. The outputs below come from
those programs. Long lines are shortened with `...`.

## a. Keep many quants of one model

You keep the original weights anyway and want several quants next to them.

**1. Pack** all quants of the model into one container.

```bash
mlcodec-gguf pack quants.fdlg demo/quants/*.gguf --external demo/weights/model.safetensors --imatrix demo/quants/Tiny.imatrix
```
```text
  upstream weights: 17 of 17 tensors paired with a tensor of model.safetensors
  importance matrix Tiny.imatrix: 14 tensors, kept in the container (0.05 MB)
  Tiny-Q6_K.gguf        4.7 MB ->   0.10 % (1 s) | ...
  Tiny-Q4_K_M.gguf      3.5 MB ->   0.03 % (1 s) | ...
  Tiny-IQ4_XS.gguf      3.1 MB ->   0.01 % (0 s) | ...
3 files, 11.3 MB -> 0.1 MB (0.64 %) in 1.8 s
```

If the weights are split into several files, name all of them after `--external`.

**2. Test the container before you delete anything.** Unpack it and compare.

```bash
mlcodec-gguf unpack quants.fdlg all --external demo/weights/model.safetensors
cmp demo/quants/Tiny-Q6_K.gguf all/Tiny-Q6_K.gguf && echo identical
```

**3. Later, take out one file.**

```bash
mlcodec-gguf unpack quants.fdlg one --external demo/weights/model.safetensors --name Tiny-Q6_K.gguf
```

Keep the weights file under its name. mlcodec-gguf finds it by name and then checks its SHA-256.

Program: [keep_many_quants.sh](../examples/keep_many_quants.sh).

### A real model

Llama-3.2-1B-Instruct, `Q4_K_M` and `Q6_K` by bartowski, original weights and matrix at hand:

| | |
| --- | --- |
| Quants | 1829.5 MB |
| Container | 4.0 MB (0.22 %), the matrix included |
| Weights, not stored | 2471.6 MB |
| Packing | 131 s |
| Unpacking | 26 s |

Linux x86-64 cloud machine, 2026-12-22, both files identical. The container written on an Apple ARM machine had the same size. Raw lines:
[pack_unpack_recipe_pull.txt](../benchmarks/llama-3.2-1b/pack_unpack_recipe_pull.txt).

### Without the original weights

Put all quants into one container and leave out `--external`. The finest file is stored almost in full and helps to predict the others.
On the demo model this gives 46.94 % instead of 0.64 %. On three real models it gave 41.3-43.5 %.

```bash
mlcodec-gguf pack alone.fdlg demo/quants/*.gguf
```

### A whole folder of models

`mirror` makes one container for every model folder, rebuilds it as a test, and finds weights and matrices by itself. It works on a
Hugging Face cache too. Your files are not changed.

```bash
mlcodec-gguf mirror models mirror
```
```text
model folder                             raw MB    container       %   pack s  check s
   Tiny: float weights found in Tiny (1 file(s))
   Tiny-GGUF: importance matrix Tiny.imatrix
...
Tiny-GGUF                                  11.3          0.1   0.64%      1.9      0.3

1 model folders, 11.3 MB -> 0.1 MB (0.64 %)
KEEP THESE 1 reference files, or the containers cannot be unpacked (they are NOT stored inside):
   .../models/Tiny/model.safetensors
Your .gguf files were not touched or deleted. Delete them only after you have restored and checked a container yourself.
```

Here the quants are in `models/Tiny-GGUF` and the weights in `models/Tiny`. To get everything back:

```bash
mlcodec-gguf restore mirror --to restored
```

`mirror/MIRROR.json` holds the full paths of your folders. Look at it before you give it to someone.

## b. Check a downloaded file

You downloaded `model-Q4_K_M.gguf` and want to know whether it was made from the published weights.

**1. Get three things** from the places you trust:

- the published weights, all `.safetensors` files, and `config.json` in the same folder;
- the importance matrix of the uploader, if the file was made with one. It is often in the same repository, with `imatrix` in its name;
- the quant itself.

**2. Run the check.** A matrix next to the quant is found by itself.

```bash
mlcodec-gguf verify demo/quants/Tiny-Q4_K_M.gguf --weights demo/weights --json report.json
```
```text
importance matrix found next to the file: Tiny.imatrix
Tiny-Q4_K_M.gguf: EXACT - 17 of 17 tensors re-derived exactly from model.safetensors
  not checked: the metadata (chat template, tokenizer, hyper-parameters)
```

**3. Read the answer.**

| Answer | Exit code | What to do |
| --- | --- | --- |
| `EXACT` | 0 | The tensors come from these weights. Look at the chat template yourself, it is not checked |
| `DIFFERS` | 1 | Read which tensors differ and how much, then see [the questions](faq.md#verify-says-differs) |
| `INCOMPLETE` | 2 | Nothing contradicts the claim, but some tensors could not be checked. Each is named |

With one changed byte in the file:

```text
  differs    blk.1.attn_output.weight                 Q4_K     1 of 1024 blocks are not reproduced
Tiny-Q4_K_M.gguf: DIFFERS - 16 of 17 tensors re-derived exactly from model.safetensors
```

The same honest file without its matrix: every tensor made with the matrix differs, in every block.

```text
  differs    blk.0.attn_q.weight                      Q4_K     1024 of 1024 blocks are not reproduced
  ...
Tiny-Q4_K_M.gguf: DIFFERS - 3 of 17 tensors re-derived exactly from model.safetensors
```

**In a script,** use the exit code: 0 exact, 1 differs, 2 incomplete, 3 the check did not run. [Details](commands.md#verify).

The two files of the real example above took 102 s together, on the same machine. Program:
[check_download.sh](../examples/check_download.sh). Background: [What `verify` proves](verify.md).

## c. Publish a recipe folder on Hugging Face

You made quants of a model whose weights are on the Hub. Instead of the quants you upload a small folder. Readers download it and the
weights, and rebuild the files.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/gguf-publish-pull-dark.svg">
  <img src="images/gguf-publish-pull-light.svg" width="880" alt="The uploader runs recipe on the quant files and names the weights repository. The small folder goes to the Hugging Face Hub. The reader runs pull, which downloads the folder and the weights, checks them by SHA-256 and rebuilds the files.">
</picture>

**1. Make the folder.** This downloads the weights if they are not in your Hugging Face cache. It uploads nothing.

```bash
mlcodec-gguf recipe recipe model-Q4_K_M.gguf model-IQ4_XS.gguf --weights-repo ORG/MODEL --imatrix model.imatrix
```

The folder has two files. From the demo:

```text
the folder to upload:
       915 bytes  mlcodec.json
     72227 bytes  model.fdlg
```

`mlcodec.json` names every weights file by repository, commit and SHA-256, so later changes of the weights repository do no harm:

```json
{
  "name": "model.safetensors",
  "size": 11442112,
  "sha256": "e4d8a349d816c434cfd7d6a7fc6d15004252e08b2b588f60edd7f95e494ecdbc",
  "repo": "example/Tiny",
  "revision": "0123456789abcdef0123456789abcdef01234567",
  "path": "model.safetensors"
}
```

**2. Test the folder** before you upload it.

```bash
mlcodec-gguf pull recipe --to test
```

**3. Upload it** with the tools of Hugging Face. Say in the model card that readers need `mlcodec-gguf pull`.

```bash
hf upload YOUR-NAME/MODEL-recipe recipe .
```

**4. Readers** run one command:

```bash
mlcodec-gguf pull YOUR-NAME/MODEL-recipe --to models --name model-Q4_K_M.gguf
```

> [!NOTE]
> What was run: steps 1 and 2 with real weights from the Hub, on two cloud machines
> ([raw lines](../benchmarks/llama-3.2-1b/pack_unpack_recipe_pull.txt)). The upload in step 3 and the pull from an uploaded
> recipe in step 4 were not run for this page.

A measured example: unsloth's Qwen3.5-0.8B `IQ4_XS`, a file of 493 MB, becomes a folder of 3.8 MB.

Before you publish, check that the licence of the model allows it. A company that uses the
[60-day evaluation](../COMMERCIAL.md) may not give recipe folders to others.

Program without a network, with a pretended Hub: [publish_recipe.py](../examples/publish_recipe.py).

## d. Build a quant on demand on a server

A server keeps the weights and small recipes. It builds a quant when the first request comes and then keeps the finished file in a cache.

- **Use one container for each quant.** Files in a common container can lean on each other, so taking out one may rebuild parts of
  others. With one container each, a request needs only the weights. The price: the matrix is stored in every container.
- **Build once.** Take a lock, so that two requests for one file do not build it twice.
- **Build in a temporary folder and rename.** Nobody sees a half-built file.
- **Use `--hints`** for `IQ2` and `IQ3` files. The container grows a little and the rebuild is faster.

The core of the program:

```python
def path(self, name):
    done = os.path.join(self.cache, name)
    with self.lock:
        if not os.path.exists(done):
            with tempfile.TemporaryDirectory(dir=self.folder) as work:
                built = gguf_repo.unpack(os.path.join(self.folder, name + ".fdlg"), work, external=self.weights)
                os.replace(built[0], done)
    return done
```
```text
Tiny-Q4_K_M.gguf      3529088 bytes ->  61536 bytes kept
Tiny-Q6_K.gguf        4732928 bytes ->  61536 bytes kept
Tiny-IQ4_XS.gguf      3080064 bytes ->  60470 bytes kept
GET /Tiny-Q6_K.gguf        263 ms  identical: True
GET /Tiny-Q6_K.gguf         25 ms  identical: True
GET /Tiny-IQ4_XS.gguf      176 ms  identical: True
```

The second request finds the file in the cache. Program: [build_on_demand.py](../examples/build_on_demand.py).

What to expect for a real model: `Q4_K_M`, `Q6_K` and `IQ4_XS` of Llama-3.2-1B, 2.57 GB together, were rebuilt in 25.9 s on four cores of an
Intel Xeon 6975P-C and in 29.8 s on four cores of an ARM Neoverse-N2 (better of two runs, 2026-12-22,
[raw lines](../benchmarks/llama-3.2-1b/restore_speed.txt)). A user who waits for the first download will notice this.

Offering this to others for a fee, or inside a company, needs a [commercial licence](../COMMERCIAL.md).

## e. Repeat an old experiment exactly

You measured something with a certain quant. A year later you want to repeat it, but the uploader has replaced the file.

**1. When you run the experiment,** save the container and write down the hashes with your settings. The matrix is inside the container,
so it does not matter if the uploader replaces that too.

```text
{
 "quant": "Tiny-Q4_K_M.gguf",
 "sha256": "7ff5222bb37bc85240a83fc0c1970ed4577083072f19e2786d16b8b3ae352260",
 "container_sha256": "84518ea31f808b1576876bc6ca63ceaa97d9d487c894fd0b32d68f8b0da77a7e",
 "weights": "model.safetensors",
 "weights_sha256": "e4d8a349d816c434cfd7d6a7fc6d15004252e08b2b588f60edd7f95e494ecdbc",
 "mlcodec-gguf": "0.1.0",
 "settings": {
  "seed": 17,
  "prompt": "Hello"
 }
}
```

**2. When you repeat it,** rebuild the file and compare the hashes. `--check-external first` checks the weights before any work.

```bash
mlcodec-gguf unpack model.fdlg again --external model.safetensors --check-external first
```

**3. Keep or pin the weights.** Write down the repository and the commit, or keep a copy. Without the same weights nothing can be rebuilt.

mlcodec-gguf gives you the same model file. The same answers also need the same program, settings and hardware.
Program: [repeat_experiment.py](../examples/repeat_experiment.py).
