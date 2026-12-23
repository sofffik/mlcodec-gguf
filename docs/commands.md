# Commands

`mlcodec-gguf COMMAND -h` shows the options. `python -m mlcodec_gguf` does the same as `mlcodec-gguf`.

| Command | What it does |
| --- | --- |
| [`pack`](#pack) | Stores quants as one container |
| [`unpack`](#unpack) | Rebuilds files from a container |
| [`info`](#info) | Shows what a container holds and needs |
| [`rank`](#rank) | Finds the nearest relative of a file |
| [`verify`](#verify) | Checks that a quant was made from certain weights |
| [`recipe`](#recipe) | Makes a small folder to upload |
| [`pull`](#pull) | Rebuilds the files from such a folder |
| [`mirror`](#mirror) | Packs a whole folder of models |
| [`restore`](#restore) | Rebuilds files from a mirror |

**All commands** know `-h`, `--help` and `-t N`, `--threads N` for the number of threads. By default all processor cores are used.
`info` accepts `-t` but does not need it.

**Exit codes,** if a command has no table of its own:

| Code | Meaning |
| --- | --- |
| 0 | Done |
| 1 | It failed. The reason is on the error output, in one line |
| 2 | Wrong options, or an unknown command |

## pack

```text
mlcodec-gguf pack OUT.fdlg FILE.gguf [FILE.gguf ...] [--external FILE ...] [--imatrix FILE]
                  [--laws predict|fast] [--hints] [--format2] [-t N]
```

| Option | Meaning |
| --- | --- |
| `--external FILE ...` | Reference files: the original `.safetensors`, or a GGUF file of a related model. They are read and named, not stored. You need the same files to unpack |
| `--imatrix FILE` | The importance matrix the quants were made with, in llama.cpp's GGUF or older binary format. It is kept in the container |
| `--laws predict` | Default. Repeats the full search. The smallest container |
| `--laws fast` | Skips the scale search. A larger container that is faster to rebuild |
| `--hints` | For `IQ2` and `IQ3` tensors: stores which scale won the search. Costs 3-11 % of those tensors, and they rebuild 4-8 times faster |
| `--format2` | Allows container version 8. It can be a little smaller, but the format is **not frozen**. Do not use it for an archive |

Put the output first. File names in one container must be different, whatever their folder.

On the demo model: 0.64 % with weights and matrix, 1.67 % with `--laws fast`, 2.45 % without the matrix, 46.94 % without weights.

## unpack

```text
mlcodec-gguf unpack IN.fdlg OUT_DIR [--name FILE ...] [--external FILE ...] [--overwrite]
                    [--check-external after|first] [--gpu] [-t N]
```

| Option | Meaning |
| --- | --- |
| `--name FILE ...` | Only these files. Without it, all. A name that is not in the container is an error |
| `--overwrite` | Replaces a different file that has the same name, after the new one was checked. Without it that is an error, and nothing is changed |
| `--external FILE ...` | The reference files. They are found by file name and checked by size and SHA-256 |
| `--check-external after` | Default. The SHA-256 of the references is looked at only if a rebuilt file is wrong |
| `--check-external first` | Checks the references before any work. Slower to start, better when you are not sure about them |
| `--gpu` | Runs the search on an NVIDIA GPU with CuPy. The same bytes. Without a usable GPU the processor does the work |

Every rebuilt file is compared with its SHA-256. On any error, the files this run started to write are deleted.

## info

```text
mlcodec-gguf info IN.fdlg [-t N]
```

Prints the format version and one line for every file: `holds` for files you can take out, `needs` for references you have to supply.

## rank

```text
mlcodec-gguf rank FILE.gguf CANDIDATE.gguf [CANDIDATE.gguf ...] [-t N]
```

Which candidate predicts the file best? Useful when the original weights are not published and you look for another reference. The model
card is not always right about the base model. Best first, from 0 to 1:

```text
0.9832  demo/quants/Tiny-Q6_K.gguf
0.5491  demo/quants/Tiny-IQ4_XS.gguf
```

The candidates have to be GGUF files with the same tensor names. A `.safetensors` file names its tensors
differently and is refused. This says nothing about whether it is the right source.

## verify

```text
mlcodec-gguf verify FILE.gguf --weights FILE_OR_FOLDER [...] [--imatrix FILE] [--json FILE] [-t N]
```

| Option | Meaning |
| --- | --- |
| `--weights ...` | Required. The `.safetensors` files, a folder with them, or a float GGUF. Keep `config.json` in the same folder |
| `--imatrix FILE` | The importance matrix. Default: a file next to the quant with `imatrix` in its name |
| `--json FILE` | Writes the full report, see [the fields](python.md#the-report) |

| Code | Answer | Meaning |
| --- | --- | --- |
| 0 | `EXACT` | Every tensor is what the quantiser makes of these weights |
| 1 | `DIFFERS` | Some blocks are not reproduced, or a tensor is in the wrong place. Each is named |
| 2 | `INCOMPLETE` | Nothing contradicts the claim, but some tensors could not be checked |
| 3 | error | The check did not run: a missing or unreadable file, no weights in the folder, a missing package or a wrong option |

In a script the exit code is enough. For the details, write a report with `--json` and read `verdict`: `exact`, `differs` or `incomplete`.

## recipe

```text
mlcodec-gguf recipe OUT_DIR FILE.gguf [FILE.gguf ...] --weights-repo ORG/NAME[@REVISION]
                    [--imatrix FILE] [--no-hints] [-t N]
```

| Option | Meaning |
| --- | --- |
| `--weights-repo ORG/NAME[@REVISION]` | Required. The model repository on the Hugging Face Hub with the original weights. The commit is recorded |
| `--imatrix FILE` | The importance matrix. It is not looked for by itself here |
| `--no-hints` | Leaves out the hints for `IQ2` and `IQ3`. A smaller container, about half as fast to rebuild |

Writes `model.fdlg` and `mlcodec.json` into `OUT_DIR`. Downloads the weights, uploads nothing. Needs the extra `hub`.

## pull

```text
mlcodec-gguf pull ORG/NAME[@REVISION] | FOLDER [--to DIR] [--name FILE ...] [--gpu] [--overwrite] [-t N]
```

| Option | Meaning |
| --- | --- |
| `--to DIR` | Where the files go. Default: the current folder |
| `--name FILE ...` | Only these files |
| `--overwrite` | As in `unpack` |
| `--gpu` | As in `unpack` |

Downloads the recipe and the weights it names, checks their SHA-256 and rebuilds the files. Needs the extra `hub`.
`mlcodec.json` from a stranger can only make it fetch `.safetensors` and `.gguf` files from the Hub.

## mirror

```text
mlcodec-gguf mirror MODELS_DIR OUT_DIR [--weights-dir DIR] [--laws predict|fast] [--no-verify]
                    [--no-find-weights] [--format2] [-t N]
```

| Option | Meaning |
| --- | --- |
| `--weights-dir DIR` | The weights are in `DIR/<model folder>/` |
| `--laws predict\|fast` | As in `pack` |
| `--no-verify` | Skips the test that rebuilds every file. Faster, and you do not know whether it works |
| `--no-find-weights` | Does not look for weights elsewhere in `MODELS_DIR` |
| `--format2` | As in `pack` |

One container for every folder with `.gguf` files, and `MIRROR.json` with the paths and hashes of the references. Without
`--no-find-weights` it looks for a folder with the same model name, with or without `-GGUF` at the end. A matrix next to the quants is
used by itself. Exit code 1 if there are no `.gguf` files or if a folder could not be packed and rebuilt.

## restore

```text
mlcodec-gguf restore OUT_DIR --to DIR [--repo FOLDER] [--name FILE ...] [--overwrite] [-t N]
```

| Option | Meaning |
| --- | --- |
| `--to DIR` | Required. Where the files go |
| `--repo FOLDER` | Only this model folder, as named in `MIRROR.json` |
| `--name FILE ...` | Only these files |
| `--overwrite` | As in `unpack` |

`OUT_DIR` is the folder `mirror` wrote. Exit code 1 if a reference file is not at its recorded path or if a file could not be rebuilt.
Use `--repo` when two models have files with the same name, because all files go into one folder.
