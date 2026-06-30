"""
find_bad_photos.py
-------------------
Runs cross_val_predict with the SAME model family as the winning fused
config in train_cnn.py (PCA-compressed CNN block + raw manual features +
L2 logistic regression), and prints every image whose out-of-fold
prediction disagrees with its label.

On a small dataset (~139 images), a handful of mislabeled or genuinely
ambiguous photos (blurry "real" shots, a "screen" photo taken at an angle
that looks unusually natural, etc.) can cap your CV accuracy more than any
model tuning will. Run this after train_cnn.py and manually open the
flagged images.
"""

import glob
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from cnn_features import extract_cnn_features
from features import extract_features as extract_manual_features, FEATURE_NAMES
from model_utils import CNNBlockPCA

N_MANUAL = len(FEATURE_NAMES)


def load_dataset():
    paths, labels = [], []
    for p in sorted(glob.glob(os.path.join("real", "*"))):
        if p.lower().endswith((".jpg", ".jpeg", ".png")):
            paths.append((p, 0))
    for p in sorted(glob.glob(os.path.join("screen", "*"))):
        if p.lower().endswith((".jpg", ".jpeg", ".png")):
            paths.append((p, 1))
    return paths


def main():
    dataset = load_dataset()
    paths = [item[0] for item in dataset]
    y = np.array([item[1] for item in dataset])

    print("Extracting features to find the problem photos...")
    X = []
    for p in paths:
        try:
            manual = extract_manual_features(p)
        except Exception:
            manual = np.zeros(N_MANUAL)
        cnn = extract_cnn_features(p)
        X.append(np.concatenate([cnn, manual]))

    X = np.array(X)

    model = Pipeline([
        ("reduce", CNNBlockPCA(n_components=20)),
        ("clf", LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")),
    ])

    print("\nRunning cross-validation to catch misclassifications...")
    preds = cross_val_predict(model, X, y, cv=5)

    print("\n--- THE PROBLEM PHOTOS ---")
    print("Open these and check: is the label wrong, or is the photo genuinely ambiguous?\n")

    error_count = 0
    for i, (path, true_label) in enumerate(zip(paths, y)):
        if preds[i] != true_label:
            error_count += 1
            true_name = "REAL" if true_label == 0 else "SCREEN"
            pred_name = "SCREEN" if preds[i] == 1 else "REAL"
            print(f"\u274c {path} (Actually {true_name}, but model guessed {pred_name})")

    print(f"\nTotal errors dragging your score down: {error_count} / {len(paths)}")


if __name__ == "__main__":
    main()