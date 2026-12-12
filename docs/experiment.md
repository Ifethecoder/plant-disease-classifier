# Classifying plant diseases from a single leaf photograph

A healthy raspberry leaf was one of the easiest examples to demonstrate in my app. The model gave it a score of 99.98%. Yet on the held-out test set, the same model classified 18 healthy raspberry images as grape leaves with black rot. In those cases it got both the crop and the condition wrong.

I built a small application to explore how well a neural network can recognize a crop and its condition from one photograph. I wanted to know how much a model could learn from a limited set of labeled leaf images, how much it would gain from prior training on ImageNet, and whether changing the position and orientation of leaves during training would help.

**The best model correctly classified 10,323 of 10,709 test images (96.40%).** ImageNet pretraining reduced the number of errors by 662 compared with training from scratch. Adding random affine transformations to fine-tuning produced 96 more errors on the same test set.

[Try the application](../README.md#try-the-classifier-on-a-laptop) · [Open the training notebook](../notebooks/final_experiments.ipynb) · [Download the trained model](https://github.com/Ifethecoder/plant-disease-classifier/releases/tag/v1.0.0)

## From a photograph to a prediction

The app takes a JPEG or PNG and returns a crop, a condition and a model score. Someone without a leaf handy can use **Try leaf** on any of four examples or download the photo and upload it themselves.

<details>
<summary>View the application and sample gallery</summary>

![Local classifier with an upload area, prediction panel and four downloadable leaf photographs](figures/application.png)

</details>

The model makes one decision among 38 [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) labels. Each label pairs a crop with a condition, which can include healthy. For example, the model chooses the single label `Apple___Apple_scab`. The app splits it into two fields for display.

| Example from the app | Predicted crop | Predicted condition | Model score |
|---|---|---|---:|
| [Apple leaf](../samples/Apple___Apple_scab.jpg) | Apple | Apple scab | 98.02% |
| [Raspberry leaf](../samples/Raspberry___healthy.jpg) | Raspberry | Healthy | 99.98% |

These are validation examples for demonstrating the interface. The score is the largest softmax output among the 38 classes. It has no calibration against the likelihood of a correct diagnosis. Even if someone uploads an unfamiliar crop, the model still chooses one of those classes.

The [local app](../app.py) downloads the selected checkpoint on first use, checks its SHA-256 fingerprint and loads it once on the CPU. It restores the class order and image size saved during training. The [prediction function](../src/models.py) uses the same preprocessing as evaluation and runs with the model in evaluation mode and gradient tracking disabled. After setup, the app works offline.

## Dataset preparation and splitting

PlantVillage can include several photographs of the same physical leaf. If one photograph appears in training and another in validation, a network might recognize that particular leaf. I wanted the evaluation to measure how well it handled different leaves.

I downloaded the color version of [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) in Colab using the Hugging Face Hub Python library. Before extracting photos from the archive, I compared the published training and test file lists using the dataset’s leaf map. When the map could not identify a leaf, the loader grouped photos using an identifier derived from the filename.

All 227 identifiers shared across the published splits came from these filename matches. For example, the loader grouped filenames ending in `RS_GLSp 4620.JPG` and `RS_GLSp 4620 copy.jpg` together. The names alone cannot confirm that the photos show the same leaf. To reduce the risk of leakage, I excluded all 290 matching training images before creating the validation set and kept the published test set intact.

Within each class, I shuffled the leaf groups using seed 42 and reserved about 20% for validation. To keep training feasible on a free Colab GPU, I selected 30% of the remaining groups in each class. Because groups can contain different numbers of photos, that worked out to 30.38% of the available training images.

| Stage | Images |
|---|---:|
| All color images in the published file lists | 54,305 |
| Published training set | 43,596 |
| Training images excluded for potential overlap | 290 |
| Validation set | 8,646 |
| Training pool after exclusions and validation | 34,660 |
| Training subset used by each model | 10,530 |
| Held-out test set | 10,709 |

I saved the exact image indices in `splits.json` and used the same splits for all three models. Each split included all 38 classes. Training images drove weight updates, validation results determined which checkpoints to keep, and test images were reserved for final evaluation. The [dataset audit](dataset_audit.md) explains what the grouping checks could verify.

## What the network learned from ImageNet

I used PyTorch and torchvision to build three versions of ResNet-18.

**A** started with random weights. **B** and **C** started with torchvision’s ImageNet weights. The idea behind transfer learning is that features learned for one task can help with another. For example, edges and textures useful in ordinary photographs may also help distinguish leaf margins or patterns of spots.

I replaced the final layer with a linear layer that produces 38 raw scores, called logits. During training, multiclass cross-entropy penalized the network when it assigned little probability to the correct label. In B and C, the optimizer updated every layer, so fine-tuning could adapt the earlier features as well as the new classifier.

All three runs used Adam with a learning rate of 0.001, batches of 32 and 15 epochs. I converted each photo to RGB, resized it to 224 × 224 pixels and normalized each color channel using ImageNet statistics. Keeping those choices fixed made it possible to compare A with B for pretraining and B with C for augmentation.

## Would changing the leaf’s position help?

In response to feedback on the progress demo, I added random affine transformations to C. A spot on a leaf should still carry useful information if the leaf is tilted or shifted. Varying the geometry during training gave the network opportunities to recognize the same condition in different positions.

![Four original training leaves above their randomly transformed versions](figures/affine.png)

*The spots on the first leaf remain visible after transformation, although part of its edge falls outside the frame. The gray corners on the third image show where rotation exposed empty space.*

On each training load, the transform could rotate a leaf up to 20°, shift it up to 10% along either axis, scale it by 0.85–1.15 and shear it by up to 10°. I used bilinear interpolation and neutral gray fill. Validation, testing and application inference all used deterministic preprocessing.

## Selecting the model before testing

After each epoch, I saved the weights if validation accuracy improved, using lower validation loss to break ties. The curves show why saving the best epoch mattered.

| A · Random | B · ImageNet | C · ImageNet with affine augmentation |
|---|---|---|
| [![Training and validation curves for A](figures/A_random.png)](figures/A_random.png) | [![Training and validation curves for B](figures/B_pretrained.png)](figures/B_pretrained.png) | [![Training and validation curves for C](figures/C_affine.png)](figures/C_affine.png) |

By epoch 3, B had reached 92.91% validation accuracy, already above A’s best result of 90.80%. B peaked at 96.97% in epoch 10 and ended at 95.88% in epoch 15. C’s validation accuracy dropped to 56.43% in epoch 2, recovered to 91.01% in epoch 3 and peaked in the final epoch.

I selected **B at epoch 10** for the app and froze the three checkpoint choices before evaluating the published test set. The checkpoint fingerprints in the [validation records](validation_comparison.csv) and [test records](test_comparison.csv) match for all three models.

## Results on unseen photographs

Accuracy gives every photograph equal weight. Some classes have many more photographs than others, so I also calculated macro F1. For each class, F1 combines precision (how often predictions of that class are correct) and recall (how many actual examples of that class the model finds). Macro F1 averages those 38 scores equally.

| Model | Selected epoch | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 | Training time |
|---|---:|---:|---:|---:|---:|---:|
| A · Random | 11 | 90.80% | 0.8810 | 90.21% | 0.8697 | 28m 03s |
| **B · ImageNet** | **10** | **96.97%** | **0.9592** | **96.40%** | **0.9508** | 28m 34s |
| C · ImageNet with affine augmentation | 15 | 95.30% | 0.9381 | 95.50% | 0.9395 | 33m 09s |

**Pretraining helped on both metrics.** Compared with A, B gained 6.18 percentage points of test accuracy and 0.0811 macro F1. The two runs took about the same time on the Tesla T4. That comparison covers the training I ran in Colab and excludes the original cost of pretraining on ImageNet.

**Augmentation changed which images the model got right.** I matched predictions by image path. C correctly classified 207 images that B missed, while B correctly classified 303 that C missed. Both got 10,020 right and both missed 179. The net result was a 0.90 percentage point drop in accuracy for C, with macro F1 falling by 0.0113.

This was one run per configuration with a single seed. The comparison measures performance on the original PlantVillage test images. It leaves open whether augmentation would help on deliberately rotated photographs or on leaves photographed outdoors.

## What the errors mean for someone using the app

![First six validation errors in dataset order with actual and predicted labels](figures/mistakes.png)

*The first six validation mistakes appear in dataset order, which groups similar examples together. The table below counts particular errors across the full held-out test set.*

| Actual label | Predicted label | Times this happened | Images with the actual label |
|---|---|---:|---:|
| Corn · Northern leaf blight | Corn · Gray leaf spot | 20 | 220 |
| Raspberry · Healthy | Grape · Black rot | 18 | 162 |
| Tomato · Early blight | Tomato · Target spot | 18 | 215 |

Of B’s 386 errors, 213 involved the correct crop with the wrong condition. In the other 173 cases the crop itself was wrong. The raspberry example illustrates why the app displays the crop prominently. Someone who knows they photographed a raspberry leaf can immediately spot a problem with a grape prediction.

PlantVillage photographs typically show isolated leaves against controlled backgrounds. [Mohanty, Hughes and Salathé](https://doi.org/10.3389/fpls.2016.01419) also reported a substantial drop in performance when they tested their PlantVillage models on external images. My evaluation did not include field photographs. The app therefore asks users to photograph one whole leaf in good light against a plain, neutral background. It is an educational prototype and should not guide treatment.

A useful follow-up would be to photograph the same leaves against plain and cluttered backgrounds, keeping the camera angle and lighting fixed. Comparing predictions within each pair would help isolate the effect of the background. A later experiment could test whether training with leaves composited onto varied backgrounds reduces those errors.

## Reproducing the work

The [archived Colab notebook](../notebooks/final_experiments_executed.ipynb) shows all 45 epochs, validation plots, checkpoint selection and final test scores. You can inspect the saved outputs without connecting Google Drive or starting a GPU session.

The [three training runs](settings.json) took about 90 minutes combined on a Colab Tesla T4, excluding setup, dataset downloads and final testing. The [README](../README.md) covers the laptop demo, offline software tests and full GPU workflow. The [October pilot](../notebooks/progress_demo.ipynb) used only 3,615 training images and five epochs. Its scores reflect a different training budget and are excluded from the comparison above.

**Data and images.** Leaf photographs from [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) by Hughes and Salathé, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Figures include resized, annotated and transformed examples.

**AI assistance.** I was responsible for defining the project scope, selecting the dataset and model architecture, designing the evaluation methodology, conducting training runs, and interpreting the results. I also made decisions about how to incorporate my professor's feedback, improve the application, and address its limitations while working within the available computational resources.

I used ChatGPT and Codex to assist with brainstorming, understanding deep learning concepts, implementing and debugging code. Throughout the project, I guided the implementation, reviewed technical decisions, and worked to understand the underlying code, methodology, and results.
