"""
predict.py
----------
Usage:
    python predict.py some_image.jpg
    python predict.py some_image.jpg --benchmark   # also prints per-image latency (ms)

Prints ONE number from 0 to 1:
    0 = real photo,  1 = photo of a screen (recapture / fraud)

This script auto-detects, via model_meta.pkl (written by train_cnn.py),
whether the saved model was trained on manual-only features (14 dims, no
CNN -- faster) or fused features (576 CNN + 14 manual). If model_meta.pkl
is missing, it assumes fused mode for backward compatibility.
"""

import os
import pickle
import sys
import time
import numpy as np

from features import extract_features as extract_manual_features, FEATURE_NAMES
from model_utils import CNNBlockPCA  # noqa: F401 -- required so pickle.load can resolve the class

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cnn_model.pkl")
META_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_meta.pkl")
N_MANUAL = len(FEATURE_NAMES)


def _load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Ensure cnn_model.pkl is in the same directory."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


def _load_meta(path=META_PATH):
    if not os.path.exists(path):
        # Backward compatible default: assume the older fused-feature model.
        return {"manual_only": False, "n_manual": N_MANUAL}
    with open(path, "rb") as f:
        return pickle.load(f)


def extract_fused(image_path: str, meta: dict) -> np.ndarray:
    """Builds the feature vector matching whatever the saved model expects."""
    try:
        manual_feats = extract_manual_features(image_path)
    except Exception:
        # Fallback to zeros if the manual extractor fails on an edge-case image
        manual_feats = np.zeros(N_MANUAL)

    if meta.get("manual_only", False):
        return manual_feats.reshape(1, -1)

    # Fused mode: lazy-import the CNN extractor only when actually needed,
    # so manual-only models never pay the cost of loading MobileNet.
    from cnn_features import extract_cnn_features
    cnn_feats = extract_cnn_features(image_path)
    return np.concatenate([cnn_feats, manual_feats]).reshape(1, -1)


def predict(image_path: str) -> float:
    clf = _load_model()
    meta = _load_meta()
    feats = extract_fused(image_path, meta)
    proba = clf.predict_proba(feats)[0]

    # Class order: 0 = real, 1 = screen
    screen_idx = list(clf.classes_).index(1)
    return float(proba[screen_idx])


def _benchmark(image_path: str, n_runs: int = 10) -> float:
    """Warm-run feature extraction + inference n_runs times, return median ms/image."""
    clf = _load_model()
    meta = _load_meta()
    _ = clf.predict_proba(extract_fused(image_path, meta))

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        clf.predict_proba(extract_fused(image_path, meta))
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return times[len(times) // 2]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py some_image.jpg [--benchmark]", file=sys.stderr)
        sys.exit(1)

    image_path = sys.argv[1]

    # Print exactly ONE number as requested by the assignment
    print(round(predict(image_path), 4))

    if "--benchmark" in sys.argv:
        median_ms = _benchmark(image_path)
        print(f"median latency: {median_ms:.1f} ms/image (warm, single core, this CPU)", file=sys.stderr)