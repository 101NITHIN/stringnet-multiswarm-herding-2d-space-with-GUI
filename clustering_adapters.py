"""
clustering_adapters.py — Pluggable clustering for seeking-phase split detection.

All adapters expose the same API as dbscan.detect_clusters(ra) -> (labels, n_clusters).
"""
from __future__ import annotations

import numpy as np

from config import Na

# Paper-derived DBSCAN defaults (recomputed when Na changes via set_clustering_method)
from dbscan import (
    detect_clusters as dbscan_detect_clusters,
    DBSCAN_MIN_SAMPLES,
    RHO_BAR_AC,
)

_ACTIVE_METHOD = "DBSCAN"


def _dbscan_eps() -> float:
    return RHO_BAR_AC * (DBSCAN_MIN_SAMPLES - 1) / max(Na - 1, 1)


def detect_clusters_dbscan(ra: np.ndarray) -> tuple[np.ndarray, int]:
    return dbscan_detect_clusters(ra)


def detect_clusters_kmeans(ra: np.ndarray) -> tuple[np.ndarray, int]:
    from sklearn.cluster import KMeans

    n = len(ra)
    if n < 2:
        return np.zeros(n, dtype=int), 1

    k = min(3, max(2, n // 4))
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(ra)
    return labels.astype(int), int(len(np.unique(labels)))


def detect_clusters_birch(ra: np.ndarray) -> tuple[np.ndarray, int]:
    from sklearn.cluster import Birch

    n = len(ra)
    if n < 2:
        return np.zeros(n, dtype=int), 1

    eps = _dbscan_eps()
    model = Birch(threshold=eps * 0.5, branching_factor=50, n_clusters=None)
    labels = model.fit_predict(ra)
    unique = set(labels)
    if -1 in unique:
        unique.remove(-1)
    if not unique:
        return np.zeros(n, dtype=int), 1
    return labels.astype(int), len(unique)


def detect_clusters_optics(ra: np.ndarray) -> tuple[np.ndarray, int]:
    from sklearn.cluster import OPTICS

    n = len(ra)
    if n < 2:
        return np.zeros(n, dtype=int), 1

    eps = _dbscan_eps()
    labels = OPTICS(min_samples=DBSCAN_MIN_SAMPLES, max_eps=eps).fit_predict(ra)
    unique = set(labels)
    if -1 in unique:
        unique.remove(-1)
    n_clusters = len(unique)
    if n_clusters == 0:
        return np.zeros(n, dtype=int), 1
    return labels.astype(int), n_clusters


_METHOD_MAP = {
    "DBSCAN": detect_clusters_dbscan,
    "K-Means": detect_clusters_kmeans,
    "BIRCH": detect_clusters_birch,
    "OPTICS": detect_clusters_optics,
}


def set_clustering_method(name: str) -> None:
    """Select active clustering algorithm (called by GUI before simulation start)."""
    global _ACTIVE_METHOD
    if name not in _METHOD_MAP:
        raise ValueError(f"Unknown clustering method: {name}")
    _ACTIVE_METHOD = name


def get_clustering_method() -> str:
    return _ACTIVE_METHOD


def detect_clusters(ra: np.ndarray) -> tuple[np.ndarray, int]:
    """Dispatch to the active clustering adapter."""
    return _METHOD_MAP[_ACTIVE_METHOD](ra)


def patch_seeking_module() -> None:
    """Replace seeking.detect_clusters with the active adapter."""
    import seeking
    seeking.detect_clusters = detect_clusters
