# How it works

## A cake and its recipe

Suppose you want to give a friend a cake. You can send the cake. Or, if your friend has the same flour and the same kind of oven,
you can send the recipe: a small note.

One problem remains. Two ovens never bake exactly alike. So you bake the recipe yourself, compare the result with the real cake,
and add a line to the note: "the left corner is one millimetre higher". Now your friend gets the same cake, not a similar one.

| In the story | Here |
| --- | --- |
| Cake | The quant, for example `model-Q4_K_M.gguf` |
| Flour | The original weights |
| Oven | llama.cpp's quantiser, whose search mlcodec-gguf contains |
| Settings of the oven | How the program that made the file rounds numbers |
| The extra line | The stored differences |
| Weighing the finished cake | SHA-256 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/gguf-overview-dark.svg">
  <img src="images/gguf-overview-light.svg" width="880" alt="The file Q4_K_M is a row of numbers. The same numbers are calculated again from the original model, and only two come out differently. The recipe keeps those two. To get the file back, the numbers are calculated again and the two are put in: the same file, byte for byte. Real example: two files of 1829.5 MB become a recipe of 4.0 MB. The original model is needed and not counted.">
</picture>

## Step by step

1. **A quant is a calculation.** The quantiser cuts every tensor into blocks of 32 or 256 numbers. For each block it searches a good
   scale and then writes each number as a small whole number. The same input and the same arithmetic always give the same output.
2. **mlcodec-gguf repeats the calculation.** It contains its own version of that search. It does not start llama.cpp, and you do not need
   the program that made the file.
3. **It finds out how the other program rounded.** Compilers may round `a * b + c` once or twice. This changes the last digit and,
   now and then, a block. mlcodec-gguf tries the known variants on a sample and writes down the one that fits.
4. **It stores what is still different.** If the calculation gives the real file, almost nothing is left to store. If the maker used an
   unknown variant, the container is larger. The rebuilt file is exact in both cases.
5. **To rebuild,** it repeats the calculation, adds the differences, and compares the SHA-256 of the whole file.

## With and without the original weights

The recipe is short only when the flour is there.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/gguf-storage-dark.svg">
  <img src="images/gguf-storage-light.svg" width="880" alt="Llama-3.2-1B-Instruct. With the original weights and the matrix at hand, Q4_K_M and Q6_K go from 1829.5 MB to 4.0 MB, 0.22 percent. Without the weights, Q4_K_M, Q5_K_M and Q6_K together need 41.3 percent of 2.74 GB.">
</picture>

Without the weights, mlcodec-gguf stores the finest quant you give it almost in full and predicts the coarser ones from it. A single quant
without weights has nothing to be predicted from. The conditions of both measurements are in [Sizes and speed](measurements.md).

## Checking a file is the same calculation

`verify` packs the file under test against the weights you name and looks at what was left to store. If nothing was, the file is
what the quantiser makes of these weights.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/gguf-verify-dark.svg">
  <img src="images/gguf-verify-light.svg" width="880" alt="The command verify makes every tensor again from the published weights and the importance matrix and compares every byte. The answers are EXACT with exit code 0, DIFFERS with exit code 1 and INCOMPLETE with exit code 2. The metadata is not checked.">
</picture>

## Why you can rely on the result

- Every rebuilt file is compared with the SHA-256 recorded when it was packed. A wrong file is never left on disk.
- References are checked by size and SHA-256.
- The arithmetic is written out step by step in C, so x86-64, ARM64 and the GPU compute the same bits.
- A container from a stranger is treated as untrusted: offsets, lengths and names are checked. See
  [SECURITY.md](../SECURITY.md) for what this does not cover.

More detail: [technical description](technical.md), [mathematics](mathematics.md) section 13.
