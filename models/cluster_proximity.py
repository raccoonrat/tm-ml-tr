"""cluster_proximity.py — multi-cluster density classifier.

Fits K_pos KMeans centroids on the positive class and K_neg centroids on the
negative class. At inference, scores each sample by the signed distance
difference `min(d_neg) - min(d_pos)`, normalised by the centroid-gap scale.
This gives:

- high confidence when a sample is close to any positive cluster AND far from
  all negative clusters,
- high-negative confidence in the mirror case,
- **low confidence (score ~0.5) in undecisive regions** where the nearest
  positive and negative cluster are roughly equidistant — exactly what the
  UMAP-packed-area observation suggests is the right calibration.

Stronger than a single-centroid `NearestCentroid` because the minority class
is allowed to be multimodal (adversarial PI + semantic harm + jailbreak
patterns can each claim their own cluster instead of averaging into one
failure-prone mean).
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class ClusterProximityClassifier(BaseEstimator, ClassifierMixin):
    """Per-class KMeans centroids with distance-margin scoring."""

    def __init__(
        self,
        n_clusters_positive: int = 20,
        n_clusters_negative: int = 20,
        random_state: int = 42,
        batch_size: int = 4096,
    ):
        self.n_clusters_positive = n_clusters_positive
        self.n_clusters_negative = n_clusters_negative
        self.random_state = random_state
        self.batch_size = batch_size

    def fit(self, X, y):
        # Lazy import — sklearn.cluster is heavy and unused at import time.
        from sklearn.cluster import MiniBatchKMeans

        y = np.asarray(y)
        pos_mask = y == 1
        neg_mask = y == 0
        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            raise ValueError("Both classes must be present in y")

        k_pos = min(self.n_clusters_positive, int(pos_mask.sum()))
        k_neg = min(self.n_clusters_negative, int(neg_mask.sum()))

        X_pos = X[pos_mask] if hasattr(X, "__getitem__") else np.asarray(X)[pos_mask]
        X_neg = X[neg_mask] if hasattr(X, "__getitem__") else np.asarray(X)[neg_mask]

        kmeans_kwargs = dict(
            random_state=self.random_state,
            batch_size=self.batch_size,
            n_init=3,
        )
        self.km_pos_ = MiniBatchKMeans(n_clusters=k_pos, **kmeans_kwargs).fit(X_pos)
        self.km_neg_ = MiniBatchKMeans(n_clusters=k_neg, **kmeans_kwargs).fit(X_neg)

        # Normalisation scale: median inter-class centroid distance.
        from sklearn.metrics.pairwise import euclidean_distances
        cross = euclidean_distances(self.km_pos_.cluster_centers_, self.km_neg_.cluster_centers_)
        self.scale_ = float(np.median(cross)) or 1.0
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        # Min distance to any positive / negative cluster.
        d_pos = self.km_pos_.transform(X).min(axis=1)
        d_neg = self.km_neg_.transform(X).min(axis=1)
        # Positive margin = closer to positive cluster than any negative one.
        return (d_neg - d_pos) / self.scale_

    def predict_proba(self, X):
        margin = self.decision_function(X)
        # Sigmoid of scaled margin. Samples at roughly equal distance to
        # both classes get ~0.5 — the "undecisive" regime the user wants.
        p_pos = 1.0 / (1.0 + np.exp(-np.clip(margin, -30, 30)))
        return np.column_stack([1.0 - p_pos, p_pos])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
