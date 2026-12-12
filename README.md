# Plant disease classification

A ResNet-18 classifier predicts one of 38 crop and condition labels from a single
leaf photo. The selected ImageNet model classified **10,323 of 10,709 held-out
PlantVillage images correctly** (96.40% accuracy, 0.9508 macro F1).

[Review the experiment and failure cases](docs/experiment.md) ·
[View the executed Colab notebook](notebooks/final_experiments_executed.ipynb) ·
[Inspect the split audit](docs/dataset_audit.md)

## Try the classifier on a laptop

The local demo runs on CPU. It needs one trained checkpoint and no PlantVillage
download, GPU or Google account. Use Python 3.12 from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the app to download the [v1.0.0 checkpoint](https://github.com/Ifethecoder/plant-disease-classifier/releases/download/v1.0.0/best.pt)
from GitHub on first launch (about 43 MB). It verifies the SHA-256 digest
and reuses `weights/best.pt` offline on subsequent launches.

```bash
python app.py
```

For manual setup, save the linked file as `weights/best.pt`. To use your own
trusted checkpoint, run `python app.py --checkpoint /path/to/best.pt`.
The recorded model is `B_pretrained/best.pt` from epoch 10. The release
file's SHA-256 is `ce6068c77b64032456dce6f4b0ea9331bbd52423cbef04ecc03645a13b005d89`.

Open [the local demo](http://127.0.0.1:7860). Under **No leaf handy?**, choose
**Try leaf** to classify one of four [validation samples](samples/README.md)
or **Download** to save its JPEG. For your own photo, choose a JPEG or PNG
(up to 10 MB and 25 megapixels) and click **Classify leaf**. Stop with Ctrl+C.

Use one well-lit leaf against a neutral background. The model always picks a
trained class, even for unknown crops. Its softmax score is uncalibrated.
This educational prototype has not been validated for field diagnosis.

## Quick offline check

After installation, run `python -m pytest -q`. The suite includes a tiny
two-epoch CPU training run on synthetic images, checkpoint reload, metrics,
split checks, and local HTTP uploads. It needs no trained weights or GPU.
It verifies the software and cannot reproduce the full model's accuracy.

## Reproduce the full comparison

[![Open final experiments in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ifethecoder/plant-disease-classifier/blob/main/notebooks/final_experiments.ipynb)

1. Open the [final notebook](notebooks/final_experiments.ipynb) in a GPU runtime.
   Section 1 checks Python 3.11–3.13 and the GPU, then retrieves training code
   at commit `a775e82`. Restart and rerun setup if prompted.
2. Section 2 saves to temporary storage by default. Set `USE_DRIVE = True`
   to preserve results in your own Google Drive, or download the run folder
   before disconnecting. Leave the historical checkpoint check disabled.
3. Run sections 3–5 to verify splits, download the 2.18 GB
   [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage)
   archive, inspect augmentation and time a few batches.
4. Set `TRAIN = True` in section 6 and run it once. The three 15-epoch runs
   took about 90 minutes combined on a Tesla T4, excluding setup, downloads
   and final scoring. Each model saves its best checkpoint and history.
5. Review validation results and mistakes in section 7. Set `FREEZE = True`
   in section 8 once selection is complete. Only then enable `FINAL_TEST`
   in section 9 for one held-out evaluation of the frozen models.

The [recorded environment](docs/settings.json) used Python 3.13.18 in Colab.
Package versions and hardware can affect results. Local dependencies are
pinned separately in `requirements.txt` and `requirements-lock.txt`.
The [October progress notebook](notebooks/progress_demo.ipynb) documents an
earlier five-epoch pilot with fewer images.
