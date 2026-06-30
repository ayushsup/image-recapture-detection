# Spot the Fake Photo

**Winner:** fused model `PCA50+manual_LogReg_C1.0` with **Accuracy 96.25%** -


beating the manual-only baseline `Manual_RandForest` at **87.71%**. Final train
accuracy for the winner was **1.0000**.

The trained model is saved to `cnn_model.pkl` and its metadata to
`model_meta.pkl`. See `NOTE.md` for the full approach, latency, and cost
breakdown.

Classifies an image as a **real photo** (0) or a **photo of a screen /
recapture** (1).

## Setup

```
pip install -r requirements.txt
```

Requires Python 3.9+.

## Usage

```
python predict.py path/to/image.jpg
```

Prints a single number from 0 to 1 (0 = real, 1 = screen/recapture).

To also see per-image latency:

```
python predict.py path/to/image.jpg --benchmark
```

## Files

| File | Purpose |
|---|---|
| `predict.py` | One-line predictor: `python predict.py image.jpg` -> score |
| `features.py` | 14 hand-crafted physical/forensic features (FFT, glare, chroma misalignment, etc.) |
| `cnn_features.py` | Frozen MobileNetV3-Small embedding extractor (576-dim) |
| `model_utils.py` | Shared `CNNBlockPCA` transformer used by training and inference, kept in its own module so the saved model can be unpickled correctly from any entry-point script |
| `train_cnn.py` | Trains and cross-validates manual-only vs. fused (CNN+manual) models, saves the winner to `cnn_model.pkl` / `model_meta.pkl` |
| `find_bad_photos.py` | Runs cross-validated predictions on the training set and prints which images the model gets wrong, to help catch mislabeled/ambiguous photos |
| `label_test_images.py` | Batch-labels every image in a folder (default `test/`) using the trained model, optionally writing a CSV |
| `cnn_model.pkl` | The trained model (required for `predict.py`) |
| `model_meta.pkl` | Records whether the saved model is manual-only or fused, so `predict.py` knows whether to skip CNN extraction |

## Retraining

Put real photos in `real/` and screen/recapture photos in `screen/`, then:

```
python train_cnn.py
```

This re-extracts features, cross-validates several classifier configs, and
overwrites `cnn_model.pkl` / `model_meta.pkl` with whichever generalizes
best. Re-run this any time the dataset changes — `predict.py` always reads
whatever is currently saved in those two files.
