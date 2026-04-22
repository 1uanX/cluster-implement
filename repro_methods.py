from __future__ import annotations

from dataclasses import dataclass, field
import math
from time import perf_counter
from typing import Callable

import numpy as np
from sklearn.cluster import DBSCAN, OPTICS, HDBSCAN
from sklearn.metrics import adjusted_rand_score

from repro_dataset import AOA_RANGE_DEG, PW_RANGE_US, RF_RANGE_MHZ, SceneData


FEATURE_SCALES = {
    "rf_pw": np.asarray([12.0, 0.8], dtype=np.float64),
    "aoa_pw": np.asarray([5.0, 0.8], dtype=np.float64),
}
FEATURE_RANGES = {
    "rf_pw": np.asarray([[RF_RANGE_MHZ[0], RF_RANGE_MHZ[1]], [PW_RANGE_US[0], PW_RANGE_US[1]]], dtype=np.float64),
    "aoa_pw": np.asarray([[AOA_RANGE_DEG[0], AOA_RANGE_DEG[1]], [PW_RANGE_US[0], PW_RANGE_US[1]]], dtype=np.float64),
}


@dataclass
class ClusterState:
    cluster_id: int
    center: np.ndarray
    count: int
    first_toa_s: float
    last_toa_s: float
    pulse_indices: list[int] = field(default_factory=list)


def scene_features(scene: SceneData, mode: str) -> np.ndarray:
    if mode == "rf_pw":
        features = np.column_stack([scene.rf_mhz, scene.pw_us])
    elif mode == "aoa_pw":
        features = np.column_stack([scene.aoa_deg, scene.pw_us])
    else:
        raise ValueError(f"Unsupported feature mode: {mode}")
    return features.astype(np.float64)


def scaled_features(scene: SceneData, mode: str) -> np.ndarray:
    return scene_features(scene, mode) / FEATURE_SCALES[mode]


def normalized_features(scene: SceneData, mode: str) -> np.ndarray:
    features = scene_features(scene, mode)
    ranges = FEATURE_RANGES[mode]
    mins = ranges[:, 0]
    spans = np.maximum(1e-9, ranges[:, 1] - ranges[:, 0])
    normalized = (features - mins) / spans
    return np.clip(normalized, 0.0, 1.0)


def balanced_ari(
    truth_labels: np.ndarray,
    predicted_labels: np.ndarray,
    seed: int = 0,
    repeats: int = 24,
) -> float:
    rng = np.random.default_rng(seed)
    emitters = [label for label in np.unique(truth_labels) if label >= 0]
    if not emitters:
        return 0.0
    min_count = min(int(np.sum(truth_labels == label)) for label in emitters)
    values: list[float] = []
    for _ in range(repeats):
        chosen_indices: list[np.ndarray] = []
        for label in emitters:
            label_indices = np.where(truth_labels == label)[0]
            chosen_indices.append(rng.choice(label_indices, size=min_count, replace=False))
        chosen = np.concatenate(chosen_indices)
        values.append(float(adjusted_rand_score(truth_labels[chosen], predicted_labels[chosen])))
    return float(np.mean(values))


def run_nonincremental_dbscan(scene: SceneData, mode: str, eps: float = 2.0, min_samples: int = 6) -> np.ndarray:
    model = DBSCAN(eps=eps, min_samples=min_samples)
    return model.fit_predict(scaled_features(scene, mode))


def run_nonincremental_optics(scene: SceneData, mode: str, eps: float = 2.0, min_samples: int = 6) -> np.ndarray:
    model = OPTICS(max_eps=eps, min_samples=min_samples, cluster_method="dbscan", eps=eps)
    return model.fit_predict(scaled_features(scene, mode))


def run_nonincremental_hdbscan(scene: SceneData, mode: str, min_cluster_size: int = 6) -> np.ndarray:
    model = HDBSCAN(min_cluster_size=min_cluster_size, allow_single_cluster=False)
    return model.fit_predict(scaled_features(scene, mode))


def _prune_small_clusters(
    active_clusters: dict[int, ClusterState],
    current_toa_s: float,
    min_cluster_size: int,
    prune_after_s: float,
    labels: np.ndarray,
) -> None:
    to_remove: list[int] = []
    for cluster_id, cluster in active_clusters.items():
        if cluster.count >= min_cluster_size:
            continue
        if current_toa_s - cluster.first_toa_s > prune_after_s:
            labels[cluster.pulse_indices] = -1
            to_remove.append(cluster_id)
    for cluster_id in to_remove:
        active_clusters.pop(cluster_id, None)


def run_incremental_dbscan(scene: SceneData, mode: str, eps: float = 2.0, min_pts: int = 6) -> np.ndarray:
    features = scaled_features(scene, mode)
    labels = np.full(scene.labels.size, -1, dtype=np.int32)
    next_cluster_id = 0
    for index in range(features.shape[0]):
        if index == 0:
            continue
        distances = np.linalg.norm(features[:index] - features[index], axis=1)
        neighbors = np.where(distances <= eps)[0]
        if neighbors.size < min_pts:
            labels[index] = -1
            continue
        neighbor_labels = labels[neighbors]
        nonnoise = neighbor_labels[neighbor_labels >= 0]
        if nonnoise.size == 0:
            labels[index] = next_cluster_id
            next_cluster_id += 1
        else:
            unique_labels, counts = np.unique(nonnoise, return_counts=True)
            labels[index] = int(unique_labels[np.argmax(counts)])
    return labels


def run_incremental_leader(
    scene: SceneData,
    mode: str,
    eps: float = 2.0,
    alpha: float = 0.2,
    min_cluster_size: int = 6,
    prune_after_s: float = 0.05,
) -> np.ndarray:
    features = scaled_features(scene, mode)
    labels = np.full(scene.labels.size, -1, dtype=np.int32)
    active_clusters: dict[int, ClusterState] = {}
    next_cluster_id = 0
    for index, (point, toa_s) in enumerate(zip(features, scene.toa_s)):
        _prune_small_clusters(active_clusters, float(toa_s), min_cluster_size, prune_after_s, labels)
        if not active_clusters:
            cluster = ClusterState(next_cluster_id, point.copy(), 1, float(toa_s), float(toa_s), [index])
            active_clusters[next_cluster_id] = cluster
            labels[index] = next_cluster_id
            next_cluster_id += 1
            continue
        cluster_ids = list(active_clusters)
        centers = np.vstack([active_clusters[cluster_id].center for cluster_id in cluster_ids])
        distances = np.linalg.norm(centers - point, axis=1)
        best_idx = int(np.argmin(distances))
        best_distance = float(distances[best_idx])
        if best_distance <= eps:
            cluster_id = cluster_ids[best_idx]
            cluster = active_clusters[cluster_id]
            cluster.center = (1.0 - alpha) * cluster.center + alpha * point
            cluster.count += 1
            cluster.last_toa_s = float(toa_s)
            cluster.pulse_indices.append(index)
            labels[index] = cluster_id
        else:
            cluster = ClusterState(next_cluster_id, point.copy(), 1, float(toa_s), float(toa_s), [index])
            active_clusters[next_cluster_id] = cluster
            labels[index] = next_cluster_id
            next_cluster_id += 1
    _prune_small_clusters(active_clusters, float(scene.toa_s[-1] + prune_after_s), min_cluster_size, prune_after_s, labels)
    return labels


def _complement_code(point: np.ndarray) -> np.ndarray:
    return np.concatenate([point, 1.0 - point])


def run_incremental_fart(
    scene: SceneData,
    mode: str,
    vigilance: float = 0.99,
    learning_rate: float = 0.1,
    choice_alpha: float = 0.01,
    min_cluster_size: int = 6,
    prune_after_s: float = 0.05,
) -> np.ndarray:
    features = normalized_features(scene, mode)
    labels = np.full(scene.labels.size, -1, dtype=np.int32)
    active_clusters: dict[int, ClusterState] = {}
    weights: dict[int, np.ndarray] = {}
    next_cluster_id = 0
    for index, (point, toa_s) in enumerate(zip(features, scene.toa_s)):
        _prune_small_clusters(active_clusters, float(toa_s), min_cluster_size, prune_after_s, labels)
        coded = _complement_code(point)
        if not active_clusters:
            weights[next_cluster_id] = coded.copy()
            active_clusters[next_cluster_id] = ClusterState(next_cluster_id, point.copy(), 1, float(toa_s), float(toa_s), [index])
            labels[index] = next_cluster_id
            next_cluster_id += 1
            continue

        candidate_ids = list(active_clusters)
        choice_values = {}
        for cluster_id in candidate_ids:
            weight = weights[cluster_id]
            choice_values[cluster_id] = float(np.minimum(coded, weight).sum() / (choice_alpha + np.sum(weight)))

        accepted_cluster_id: int | None = None
        while choice_values:
            cluster_id = max(choice_values, key=choice_values.get)
            weight = weights[cluster_id]
            resonance = float(np.minimum(coded, weight).sum() / max(1e-9, np.sum(coded)))
            if resonance >= vigilance:
                accepted_cluster_id = cluster_id
                break
            choice_values.pop(cluster_id)

        if accepted_cluster_id is None:
            weights[next_cluster_id] = coded.copy()
            active_clusters[next_cluster_id] = ClusterState(next_cluster_id, point.copy(), 1, float(toa_s), float(toa_s), [index])
            labels[index] = next_cluster_id
            next_cluster_id += 1
        else:
            cluster = active_clusters[accepted_cluster_id]
            beta = learning_rate
            weights[accepted_cluster_id] = beta * np.minimum(coded, weights[accepted_cluster_id]) + (1.0 - beta) * weights[accepted_cluster_id]
            cluster.center = np.minimum(point, cluster.center) + 0.5 * (point - np.minimum(point, cluster.center))
            cluster.count += 1
            cluster.last_toa_s = float(toa_s)
            cluster.pulse_indices.append(index)
            labels[index] = accepted_cluster_id
    _prune_small_clusters(active_clusters, float(scene.toa_s[-1] + prune_after_s), min_cluster_size, prune_after_s, labels)
    return labels


METHOD_REGISTRY: dict[str, Callable[..., np.ndarray]] = {
    "dbscan": run_nonincremental_dbscan,
    "optics": run_nonincremental_optics,
    "hdbscan": run_nonincremental_hdbscan,
    "incremental_dbscan": run_incremental_dbscan,
    "leader": run_incremental_leader,
    "fart": run_incremental_fart,
}


DEFAULT_PARAMETERS = {
    "dbscan": {"eps": 2.0, "min_samples": 6},
    "optics": {"eps": 2.0, "min_samples": 6},
    "hdbscan": {"min_cluster_size": 6},
    "incremental_dbscan": {"eps": 2.0, "min_pts": 6},
    "leader": {"eps": 2.0, "alpha": 0.2},
    "fart": {"vigilance": 0.99, "learning_rate": 0.1, "choice_alpha": 0.01},
}


def run_method(scene: SceneData, method_name: str, mode: str, parameters: dict[str, float] | None = None) -> np.ndarray:
    if method_name not in METHOD_REGISTRY:
        raise ValueError(f"Unsupported method: {method_name}")
    kwargs = dict(DEFAULT_PARAMETERS.get(method_name, {}))
    if parameters:
        kwargs.update(parameters)
    return METHOD_REGISTRY[method_name](scene, mode, **kwargs)


def method_score(scene: SceneData, method_name: str, mode: str, seed: int = 0, parameters: dict[str, float] | None = None) -> float:
    predictions = run_method(scene, method_name, mode, parameters)
    return balanced_ari(scene.labels, predictions, seed=seed)


def measure_incremental_runtime(scene: SceneData, method_name: str, mode: str, parameters: dict[str, float] | None = None) -> float:
    if method_name not in {"incremental_dbscan", "leader", "fart"}:
        raise ValueError("Runtime measurement is only implemented for incremental methods.")
    start = perf_counter()
    run_method(scene, method_name, mode, parameters)
    elapsed_s = perf_counter() - start
    if scene.labels.size == 0:
        return 0.0
    return elapsed_s * 1000.0 / scene.labels.size
