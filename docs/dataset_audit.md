# Dataset audit

The audit covered the Hugging Face dataset card, loading script, color manifests
and leaf map before split implementation. Metadata checks included counts,
duplicate paths, class labels and overlapping leaf identifiers. The saved Colab
run reproduces these metadata checks and includes a training-image gallery for
visual inspection before training. Displaying the gallery does not establish
disease-label correctness. The final run used test images only after checkpoint selection.

Dataset: [mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage).
Revision: `9e97599868962bd0079b8db4b7f1efa9185fa1e7`.

The card describes image, image_path, label, crop, disease and leaf_id fields.
Image records are built from the published file lists rather than executing
`plant_village.py`, the dataset's custom Python loading script. These records retain
image path, label, leaf identifier and original training
index; crop and disease names come from the class label. The sorted class order
matches the 38 classes in the original audit. Neither published split contains
duplicate paths.

| Metadata check | Count |
|---|---:|
| Published training images | 43,596 |
| Published test images | 10,709 |
| Identical image paths across published splits | 0 |
| Shared identifiers resolved through the leaf map | 0 |
| Shared filename-based fallback identifiers | 227 |
| Training images excluded for overlap | 290 |
| Fixed validation images, seed 42 | 8,646 |
| Eligible training pool after validation | 34,660 |

| Training group fraction | Selected images, seed 42 |
|---|---:|
| 1% | 467 |
| 3% | 1,193 |
| 10% | 3,615 |
| 30% | 10,530 |

Preserving whole leaf groups gives the nominal 10% subset an actual image fraction
of 10.43%. The groups are nested across fractions, and validation stays fixed for
a given seed. Each experiment saves the class mapping and exact selected indices.

The upstream rules use filename fallbacks for 10,518 training and 2,676 test images.
All 227 shared identifiers came from these fallbacks. For example, the
[loader](../src/dataset.py) strips the unique prefix, extension and copy suffix
from two corn image names ending in `RS_GLSp 4620.JPG` and `RS_GLSp 4620 copy.jpg`.
Both resolve to `fallback_RS_GLSp 4620`. A filename match can flag a possible
duplicate, but it cannot establish that two photos show the same physical leaf.
Different fallback names could also conceal a shared leaf.

Regenerating the final 30% split from cached metadata with seed 42 reproduced
the saved Colab `splits.json` exactly. All 290 excluded training records matched
shared fallback identifiers. The selected training, validation and test sets
had no resolved identifiers in common across any pair and each covered all 38 classes.

The notebook includes executable metadata-audit cells before the image download.
They print counts and shared identifiers, then check leaf-ID separation and class
coverage in the selected splits. These checks can be rerun independently of training.
