# GGUF examples

Each program makes a tiny model by itself, works in its own `demo-...` folder and ends within a few seconds. Nothing is downloaded or
uploaded. You need mlcodec-gguf, see [Getting started](../docs/getting-started.md#install).

| Program | Shows | Guide |
| --- | --- | --- |
| [demo_model.py](../examples/demo_model.py) | Makes weights, three quants and an importance matrix | [Getting started](../docs/getting-started.md) |
| [keep_many_quants.sh](../examples/keep_many_quants.sh) | Pack, look inside, unpack one or all | [a](../docs/how-to.md#a-keep-many-quants-of-one-model) |
| [check_download.sh](../examples/check_download.sh) | An honest file, a changed one, one without its matrix, and the exit codes | [b](../docs/how-to.md#b-check-a-downloaded-file) |
| [publish_recipe.py](../examples/publish_recipe.py) | A recipe folder and its way back, with a pretended Hub | [c](../docs/how-to.md#c-publish-a-recipe-folder-on-hugging-face) |
| [build_on_demand.py](../examples/build_on_demand.py) | A small web server that builds a quant at the first request | [d](../docs/how-to.md#d-build-a-quant-on-demand-on-a-server) |
| [repeat_experiment.py](../examples/repeat_experiment.py) | Notes that bring back exactly the same model file | [e](../docs/how-to.md#e-repeat-an-old-experiment-exactly) |

```bash
sh examples/gguf/keep_many_quants.sh
python examples/gguf/publish_recipe.py
```

The demo weights are random numbers. Sizes and times of the demo say nothing about real models. Those are in
[Sizes and speed](../docs/measurements.md).
