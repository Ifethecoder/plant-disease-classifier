# How much did ImageNet pretraining help?

On the same 10,709 held-out leaf photographs, the randomly initialized
ResNet-18 made 1,048 errors. Starting from ImageNet weights reduced that
count to 386. Adding random affine augmentation to fine-tuning produced
482 errors. All three runs used the same data and training budget.

| Run | Best epoch | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 | Training time |
|---|---:|---:|---:|---:|---:|---:|
| A · Random | 11 | 90.80% | 0.8810 | 90.21% | 0.8697 | 28m 03s |
| B · ImageNet | 10 | 96.97% | 0.9592 | 96.40% | 0.9508 | 28m 34s |
| C · ImageNet with affine augmentation | 15 | 95.30% | 0.9381 | 95.50% | 0.9395 | 33m 09s |

The [validation records](validation_comparison.csv) and [test records](test_comparison.csv)
identify each checkpoint by SHA-256. The hashes match across the two stages.
Model B was selected using validation accuracy before test evaluation.

## What changed between runs?

Each model used a 38-output linear layer on ResNet-18. A started from random
weights. B and C started with ImageNet features and updated every layer,
allowing the network to adapt those features to leaf texture and disease markings.
By epoch 3, B reached 92.91% validation accuracy, above A's best 90.80%.
The three runs used Adam at 0.001, batch size 32 and cross-entropy on logits.

| A · Random | B · ImageNet | C · ImageNet with affine augmentation |
|---|---|---|
| [![A training and validation curves](figures/A_random.png)](figures/A_random.png) | [![B training and validation curves](figures/B_pretrained.png)](figures/B_pretrained.png) | [![C training and validation curves](figures/C_affine.png)](figures/C_affine.png) |

All inputs were resized to 224 × 224 RGB and normalized with ImageNet statistics.
Run C randomly rotated training images by up to 20°, translated them by up to
10% along each axis, scaled them by 0.85–1.15 and applied up to 10° of shear.
Bilinear interpolation and gray fill produced the borders visible below.

![Original training leaves above their affine transformations](figures/affine.png)

The aim was to preserve symptoms while varying orientation and position.
Some leaf edges were cropped. C's test accuracy was 0.90 percentage points
below B's. This single-seed comparison cannot establish why or whether the
transforms would help on field photographs. Evaluation used clean inputs.

## How the comparison was kept separate from testing

The [split audit](dataset_audit.md) explains why 290 training images were
excluded. With seed 42, sampling 30% of eligible leaf groups within each class
gave 10,530 training images. The same 8,646 validation images guided checkpoint
selection for each model, with lower validation loss breaking accuracy ties.
Macro F1 gives equal weight to each of the 38 labels, including rare classes.
The [run settings](settings.json) record the software and hardware used.

## Where the selected model failed

![Six validation errors with reference and predicted labels](figures/mistakes.png)

These are the first six validation mistakes in manifest order, so similar
examples appear together. Across the full test prediction file, three recurring
errors were particularly informative.

| True label | Predicted label | Errors of this kind | Total images of true class |
|---|---|---:|---:|
| Corn · Northern leaf blight | Corn · Gray leaf spot | 20 | 220 |
| Raspberry · Healthy | Grape · Black rot | 18 | 162 |
| Tomato · Early blight | Tomato · Target spot | 18 | 215 |

The corn and tomato examples show the difficulty of distinguishing conditions
on the same crop. The raspberry errors show that the classifier can also assign
a diseased label to a healthy leaf of another species. PlantVillage's controlled
backgrounds limit how far these findings extend. The demo asks for a single
well-lit leaf against a plain background and should not guide treatment.

Leaf photographs from [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage)
by Hughes and Salathé, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
Figures include resized, annotated and transformed examples.
