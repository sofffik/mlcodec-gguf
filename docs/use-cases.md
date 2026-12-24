# Use cases

What was run on real files, what should work but was not tried, and what this package is the wrong tool for.

| Status | Meaning |
| --- | --- |
| **Verified** | Run on real files of this kind. The result is linked |
| **Plausible** | There is a technical reason to expect it to work, but it was not tried on real files or in real use |
| **Not suitable** | Use something else |

| Domain | Who needs it | Problem | How to use this | Status | Evidence |
| --- | --- | --- | --- | --- | --- |
| Making quants | People who publish many quants of one model | Each model takes 6-25 GB in quants | [`pack`](commands.md#pack) with the weights and the importance matrix | **Verified** | Seven repositories of three uploaders at 0.03-0.15 %: [log](../benchmarks/7-matrix-repositories.txt) |
| Model archives | Teams that keep original weights and quants | Quants repeat what the weights already say | [`pack`](commands.md#pack) with the weights | **Verified** | 11 public repositories, 109 GB, at 14.6 % together, three of them at 34-79 %: [log](../benchmarks/11-repositories.txt) |
| Checking downloads | Anyone who runs a quant from a stranger | Was it made from the published weights? | [`verify`](commands.md#verify) | **Verified** | 24 of 24 real files, up to 7B parameters: [list](verify.md) |
| Publishing on Hugging Face | Uploaders with a slow connection | Uploading every quant takes long | [`recipe` and `pull`](how-to.md#c-publish-a-recipe-folder-on-hugging-face) | **Plausible** | Tried with the weights of real repositories, but no recipe was uploaded to the live Hub |
| Serving downloads | Someone who runs a model server | Rarely used quants fill the disk | [Build on demand](how-to.md#d-build-a-quant-on-demand-on-a-server) | **Plausible** | The [example server](../examples/build_on_demand.py) was run only with a tiny generated model |
| Research | Anyone who has to repeat an evaluation | The quant used last year is gone or was replaced | [Notes and a container](how-to.md#e-repeat-an-old-experiment-exactly) | **Plausible** | Rebuilds of real files are exact. The whole procedure was run only with a tiny generated model |
| Security review | Anyone who asks whether a model is safe | A harmful chat template or harmful weights | Do not use `verify` for this | **Not suitable** | It does not check the chat template or the tokenizer. Read the template and use a scanner made for model files |
| One file, no weights | Someone with a single downloaded quant | It should take less space | Keep the file, or take a smaller quant | **Not suitable** | There is nothing to predict it from: [limits](limits.md) |
| Running models | Anyone short of memory | The model does not fit | Take a smaller quant | **Not suitable** | A rebuilt file has its full size |

Used it for something that is not in the table? [Tell us](https://github.com/sofffik/mlcodec-gguf/issues), also when it did not work.
