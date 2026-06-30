"""
model_utils.py
---------------
Shared transformer classes used by both train_cnn.py and predict.py /
find_bad_photos.py.

IMPORTANT: this class must live in its own importable module (not be
defined inline inside a script run as `python train_cnn.py`). If it were
defined in train_cnn.py and you ran that file directly, Python would record
its location as `__main__`, and any OTHER script unpickling the saved model
(like predict.py, which has its own different `__main__`) would fail with:

    AttributeError: Can't get attribute 'CNNBlockPCA' on <module '__main__'>

Importing it from a real module name (model_utils) fixes that, since the
pickle then references `model_utils.CNNBlockPCA`, which exists no matter
which script is the entry point.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

N_CNN = 576  # MobileNetV3-Small classifier-stripped output width


class CNNBlockPCA(BaseEstimator, TransformerMixin):
    """
    Scales+PCA-compresses ONLY the first N_CNN columns (the CNN embedding
    block), and scales-but-otherwise-passes-through the remaining manual
    feature columns. Fits cleanly inside an sklearn Pipeline / cross_val_score
    (PCA is refit per training fold, no leakage).
    """

    def __init__(self, n_components=20):
        self.n_components = n_components

    def fit(self, X, y=None):
        X = np.asarray(X)
        self.cnn_scaler_ = StandardScaler().fit(X[:, :N_CNN])
        cnn_scaled = self.cnn_scaler_.transform(X[:, :N_CNN])
        n_comp = min(self.n_components, cnn_scaled.shape[0] - 1, cnn_scaled.shape[1])
        self.pca_ = PCA(n_components=n_comp, random_state=42).fit(cnn_scaled)
        self.manual_scaler_ = StandardScaler().fit(X[:, N_CNN:])
        return self

    def transform(self, X):
        X = np.asarray(X)
        cnn_scaled = self.cnn_scaler_.transform(X[:, :N_CNN])
        cnn_reduced = self.pca_.transform(cnn_scaled)
        manual_scaled = self.manual_scaler_.transform(X[:, N_CNN:])
        return np.concatenate([cnn_reduced, manual_scaled], axis=1)