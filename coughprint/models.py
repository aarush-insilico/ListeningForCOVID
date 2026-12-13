"""Classifiers named in the article: classical ML on hand-crafted features and a
small CNN on mel-spectrograms (the deep-feature route)."""
import numpy as np
import torch
import torch.nn as nn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


def classical_models(seed=42):
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, C=1.0),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "SVM": SVC(C=1.0, kernel="rbf", probability=True, random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                                 random_state=seed, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(n_estimators=300, random_state=seed),
    }


def make_pipeline(clf, smote=True, seed=42):
    """Impute -> z-normalise -> (SMOTE on training folds only) -> classifier."""
    steps = [("impute", SimpleImputer(strategy="median")), ("z", StandardScaler())]
    if smote:
        steps.append(("smote", SMOTE(random_state=seed, k_neighbors=3)))
    steps.append(("clf", clf))
    return Pipeline(steps)


class MelCNN(nn.Module):
    """Four conv blocks on a 1 x n_mels x T mel-spectrogram, global pooling, linear head.
    The pooled 128-d vector is the 'deep feature' of Fig. 3."""

    def __init__(self, n_classes=2):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 128),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_classes))

    def embed(self, x):
        return self.features(x)

    def forward(self, x):
        return self.head(self.features(x))


def fixed_length(M, frames):
    """Crop or zero-pad a (n_mels, T) array to `frames` columns."""
    if M.shape[1] >= frames:
        start = (M.shape[1] - frames) // 2
        return M[:, start:start + frames]
    out = np.full((M.shape[0], frames), M.min(), dtype=M.dtype)
    out[:, :M.shape[1]] = M
    return out


def to_tensor_batch(mels, frames=128):
    arr = np.stack([fixed_length(m, frames) for m in mels]).astype(np.float32)
    arr = (arr - arr.mean(axis=(1, 2), keepdims=True)) / (arr.std(axis=(1, 2), keepdims=True) + 1e-6)
    return torch.from_numpy(arr).unsqueeze(1)
