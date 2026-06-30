"""
train_cnn.py
------------
FEATURE FUSION: Combines 14 hand-crafted image processing features
with 576 MobileNetV3 CNN embeddings.

WHY THIS VERSION IS DIFFERENT:
The previous SelectKBest(f_classif) version actually made things WORSE
(93.1% vs the original 93.95%), because univariate feature selection picks
columns independently by correlation with the label -- on 139 samples with
576 noisy CNN dims, that's a coin flip about which redundant CNN columns
get kept, and it can throw away your physically-meaningful manual features
in favor of noise. Two changes here:

  1. Manual features (14 dims, hand-engineered, low-dimensional) are NEVER
     selected away -- they always go into the model untouched.
  2. The CNN block (576 dims) is compressed with PCA instead, which finds
     the directions of maximum *variance* across the whole 576-dim block
     (not picked per-column against the label), so it's less prone to
     overfitting validation noise on a small sample.
  3. We sweep PCA component counts, and ALSO keep your original
     "no reduction, raw 590-dim, C=1.0" config as one of the candidates,
     so we can never silently regress below your 93.95% baseline.
  4. We still compare against manual-only, since it's cheaper/faster, but
     don't force a reduction strategy on it (it's already low-dim).

This still won't fix a fundamental data-quantity ceiling -- with ~139
images, expect the printed CV number to genuinely vary by a few points
between reruns. Run find_bad_photos.py after this to check for label noise,
which is usually the next biggest lever once model search plateaus.
"""

import glob
import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline

from cnn_features import extract_cnn_features
from features import extract_features as extract_manual_features, FEATURE_NAMES
from model_utils import CNNBlockPCA, N_CNN

N_MANUAL = len(FEATURE_NAMES)


def load_dataset(real_dir="real", screen_dir="screen"):
    paths, labels = [], []
    for p in sorted(glob.glob(os.path.join(real_dir, "*"))):
        if p.lower().endswith((".jpg", ".jpeg", ".png")):
            paths.append(p)
            labels.append(0)
    for p in sorted(glob.glob(os.path.join(screen_dir, "*"))):
        if p.lower().endswith((".jpg", ".jpeg", ".png")):
            paths.append(p)
            labels.append(1)

    suspicious = ("screenshot", "screen_shot", "screen-shot", "scrnshot")
    clean_paths, clean_labels = [], []
    for p, y in zip(paths, labels):
        if y == 0 and any(h in os.path.basename(p).lower() for h in suspicious):
            continue
        clean_paths.append(p)
        clean_labels.append(y)

    return clean_paths, np.array(clean_labels)


def extract_all(paths):
    """Returns (X_fused, X_manual_only). Fused layout is ALWAYS
    [cnn(576) | manual(14)] so column slicing below stays correct."""
    X_fused, X_manual = [], []
    for i, p in enumerate(paths):
        cnn_feats = extract_cnn_features(p)
        try:
            manual_feats = extract_manual_features(p)
        except Exception as e:
            print(f"  [Warning] Failed manual extraction on {p}, using zeros. Error: {e}")
            manual_feats = np.zeros(N_MANUAL)

        X_fused.append(np.concatenate([cnn_feats, manual_feats]))
        X_manual.append(manual_feats)

        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(paths)} images")

    return np.array(X_fused), np.array(X_manual)


def build_fused_candidates():
    candidates = {}

    # Baseline: your ORIGINAL config (raw 590 dims, no reduction at all).
    # Keeping this guarantees we never report a "winner" worse than before.
    candidates["Baseline_LogReg_L1_C1.0_raw590"] = make_pipeline(
        StandardScaler(),
        LogisticRegression(penalty="l1", solver="liblinear", C=1.0,
                            max_iter=2000, class_weight="balanced"),
    )

    for n_comp in (10, 20, 30, 50):
        for C in (0.3, 1.0, 3.0):
            name = f"PCA{n_comp}+manual_LogReg_C{C}"
            candidates[name] = Pipeline([
                ("reduce", CNNBlockPCA(n_components=n_comp)),
                ("clf", LogisticRegression(penalty="l2", C=C, max_iter=2000,
                                            class_weight="balanced")),
            ])

    candidates["PCA20+manual_RandForest"] = Pipeline([
        ("reduce", CNNBlockPCA(n_components=20)),
        ("clf", RandomForestClassifier(n_estimators=500, max_features="sqrt",
                                        max_depth=6, class_weight="balanced",
                                        random_state=42)),
    ])

    candidates["HistGradientBoost_raw590"] = HistGradientBoostingClassifier(
        max_iter=300, max_depth=4, learning_rate=0.05,
        l2_regularization=0.3, random_state=42,
    )

    return candidates


def build_manual_only_candidates():
    candidates = {}
    for C in (0.1, 0.3, 1.0, 3.0):
        candidates[f"Manual_LogReg_L1_C{C}"] = make_pipeline(
            StandardScaler(),
            LogisticRegression(penalty="l1", solver="liblinear", C=C,
                                max_iter=2000, class_weight="balanced"),
        )
    candidates["Manual_RandForest"] = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=500, max_features="sqrt",
                                max_depth=5, class_weight="balanced",
                                random_state=42),
    )
    return candidates


def evaluate_candidates(X, y, candidates, label):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    print(f"\n--- Cross-Validating: {label} ({X.shape[1]} input dims, {len(candidates)} configs) ---")
    best_score, best_name, best_model = 0.0, "", None
    for name, model in candidates.items():
        scores = cross_val_score(model, X, y, cv=cv)
        mean_score = float(scores.mean())
        if mean_score > best_score:
            best_score, best_name, best_model = mean_score, name, model
            print(f"{name:<32s} : {mean_score:.4f} +/- {scores.std():.4f}  <- new best")
        else:
            print(f"{name:<32s} : {mean_score:.4f} +/- {scores.std():.4f}")
    return best_name, best_score, best_model


def main():
    paths, y = load_dataset()
    print(f"Found {sum(y == 0)} real photos, {sum(y == 1)} screen photos.")

    print("\nExtracting features (CNN + manual) ...")
    X_fused, X_manual = extract_all(paths)

    manual_name, manual_score, manual_model = evaluate_candidates(
        X_manual, y, build_manual_only_candidates(), "MANUAL-ONLY (14 dims)")
    fused_name, fused_score, fused_model = evaluate_candidates(
        X_fused, y, build_fused_candidates(), "FUSED (576 CNN + 14 manual)")

    print("\n--- SUMMARY ---")
    print(f"Best manual-only : {manual_name:<32s} CV acc = {manual_score:.4f}")
    print(f"Best fused        : {fused_name:<32s} CV acc = {fused_score:.4f}")

    if manual_score >= fused_score:
        print(f"\n🏆 WINNER: manual-only model '{manual_name}' "
              f"(CV {manual_score:.4f} >= fused CV {fused_score:.4f})")
        winner_uses_manual_only = True
        best_model, best_X = manual_model, X_manual
    else:
        print(f"\n🏆 WINNER: fused model '{fused_name}' "
              f"(CV {fused_score:.4f} > manual-only CV {manual_score:.4f})")
        winner_uses_manual_only = False
        best_model, best_X = fused_model, X_fused

    best_model.fit(best_X, y)
    print(f"Final Train Accuracy (Winner): {best_model.score(best_X, y):.4f}")

    with open("cnn_model.pkl", "wb") as f:
        pickle.dump(best_model, f)

    with open("model_meta.pkl", "wb") as f:
        pickle.dump({"manual_only": winner_uses_manual_only, "n_manual": N_MANUAL}, f)

    print("\nSaved model to cnn_model.pkl and metadata to model_meta.pkl.")
    print("\nIf this CV score is still below your target, the model search has")
    print("likely plateaued for this dataset size -- run find_bad_photos.py next")
    print("to check for mislabeled/ambiguous training images, and consider adding")
    print("more real/screen photos (more variety in lighting, angle, screen type).")


if __name__ == "__main__":
    main()