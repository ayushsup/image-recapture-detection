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