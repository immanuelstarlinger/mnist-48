# 95.94% on MNIST in 48 bytes of λM

`mnist48.lm` got 9,594 of 10,000 test images right. It corrected 143 mistakes made by the published 48-byte model and introduced 84 new mistakes. This gives a net gain of 59 correct digits at the same size.

**Size convention.** The [λM language](https://github.com/Gabfuwak/lambda-m/tree/bb0a6a674c2f5fc9f206421bfd073004d4244909) has a specific primitive for handwritten digit recognition. Its standard interpreter implements the image features, weight expansion and scoring. One `M` byte and 47 printable parameter bytes make up the entire program. This size excludes the interpreter and the evaluation and training scripts. A comparison with Jelly or Python should disclose the built-in classifier.

## Results

I compiled the unmodified upstream C interpreter and used its batch mode on both programs. The test data went in as raw images, with no labels or image indices.

| Evaluation | Original printable.lm | New mnist48.lm | Net correct |
|---|---:|---:|---:|
| MNIST test | 9,535 / 10,000 | **9,594 / 10,000** | +59 |
| QMNIST extra | 47,629 / 50,000 | **47,736 / 50,000** | +107 |
| One-pixel shifts | 38,141 / 40,000 | **38,371 / 40,000** | +230 |
| MNIST training | 57,136 / 60,000 | **57,286 / 60,000** | +150 |

The [QMNIST check](https://github.com/facebookresearch/qmnist) excludes the first 10,000 positions that correspond to the standard MNIST test digits. The shift check moves each original test digit one pixel in each cardinal direction and zero-fills the exposed edge.

**Closest competitor.** [SanderGi's 48-byte λM program](https://github.com/SanderGi/MNIST-Golf/tree/main/lambda48), published earlier on 29 December 2026, also starts from the csgbwk example. The two are practically tied:

| Evaluation | This program | SanderGi |
|---|---:|---:|
| MNIST test | **9,594 / 10,000** | 9,585 / 10,000 |
| One-pixel shifts | **38,371 / 40,000** | 38,338 / 40,000 |
| QMNIST extra | 47,736 / 50,000 | **47,797 / 50,000** |
| MNIST training | 57,286 / 60,000 | **57,423 / 60,000** |

SanderGi's QMNIST count is the published one. The other counts were measured with the same interpreter. Smaller learned files exist in other formats, such as [Ink at 15 bytes and 95.38%](https://github.com/jolle-ag/ink-mnist), so this is not the smallest model above 95%.

**Robustness limitation.** On an additional MNIST-C mirror check, the new program scored about 70.47% versus 70.58% for the original. The mirror has one missing image. This is a separate, approximate robustness comparison. See the reproduction note below.

## Reproduce

Use Python 3.12 with NumPy and a C11 compiler. The original run used Linux x86-64, GCC 14.2 and NumPy 2.3.5.

```sh
python -m pip install numpy==2.3.5
python verify.py
python verify.py --all
```

The first verification command checks the official MNIST test set. The second also checks training images, shifted images and the extra QMNIST digits. The scripts download the Keras archive and QMNIST data as needed, verifying SHA-256 digests. To reuse local files, pass `--dataset /path/to/mnist.npz` and `--q-dir /path/to/qmnist`. Both files in the QMNIST directory must retain their original names.

For an individual 28 × 28 image, provide exactly 784 unsigned bytes in row-major order, white ink on black, without a header.

```sh
cc -std=c11 -Os -ffp-contract=off upstream/lambda-m.c -lm -o lambda-m
./lambda-m mnist48.lm digit.raw
```

## How the weights were selected

The starting point was csgbwk's published example in [Gabfuwak/lambda-m](https://github.com/Gabfuwak/lambda-m). I used ChatGPT Codex, NumPy, SciPy and C++ to search the allowed printable values. The selected path used eight coordinate sweeps on the first 50,000 training examples and then a simulated annealing search with random subsets of the 60,000 training images. The final choice used accuracy and score margins across all 60,000 training examples. No MNIST test images, QMNIST images, shifted test data or MNIST-C images entered the weight search.

The broader search explored several seeds and search methods. I compared 224 distinct saved λM candidates by training metrics, including the starting point. I picked the best candidate using a weighted sum of correct predictions, two scores that reward margins between the right label and its closest competitor, and a penalty for negative margins. In the selected run this was the checkpoint after 60 rounds, with 213 distinct candidates considered up to that point. The replay follows that path. The original weight vector and the frozen finalist were the only λM programs evaluated on the official test set. I had already seen public test scores and evaluated other approaches, including Jelly variants. This project did not have a previously unseen MNIST test set.

The weight offsets below are zero-based, excluding the initial M. Byte values are decimal ASCII codes.

| Offset | Original | New |
|---:|---:|---:|
| 0 | 32 | 99 |
| 12 | 106 | 122 |
| 20 | 103 | 82 |
| 22 | 95 | 81 |
| 25 | 117 | 106 |
| 27 | 89 | 57 |
| 33 | 73 | 45 |

## Replay the selected training path

The replay requires GCC, G++ and SciPy in addition to the verification dependencies. It loads only the training split, obtains features from the original C source and checks all 48 output bytes against the distributed program. The search uses native floating-point operations. Different CPU instruction sets, compilers and math libraries can alter the trajectory.

```sh
python -m pip install scipy==1.17.0
python replay.py --output rebuilt.lm
```

## Optional robustness check

The main Zenodo download was unavailable during evaluation. I used [Depshad's MNIST-C mirror](https://huggingface.co/datasets/Depshad/ood_mnist_c) and checked the identity block against all 10,000 original test images after alignment. The mirror starts one image late and ends in a blank placeholder. Excluding that placeholder and the identity block leaves 149,999 corrupted digits. The script checks the exact file digest, alignment and counts. The local mirror is about 1 GB.

```sh
python robustness.py /path/to/test_images_mnist_c.npy
```

## Attribution

Preserve the program as binary data, with no trailing newline. The included interpreter and original program are unchanged from revision `bb0a6a674c2f5fc9f206421bfd073004d4244909`. The updated program derives from its weights. Retain the accompanying copyright and license notices when sharing the project.

Copyright (c) 2026 Lambda M contributors. SPDX-License-Identifier `LicenseRef-MITNC-1.1`. See [LICENSE](LICENSE) for the full source-available MIT + No Capture License and its conditions.
