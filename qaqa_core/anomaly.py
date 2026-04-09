from typing import Dict, Iterable, Optional, Tuple

import numpy as np

try:
    from sklearn.cluster import DBSCAN  # type: ignore
    from sklearn.neighbors import NearestNeighbors  # type: ignore
except Exception:  # pragma: no cover
    DBSCAN = None
    NearestNeighbors = None


def acceleration_sequence(
    kp: np.ndarray,
    time: float,
    joints_subset: Optional[Iterable[int]] = None,
) -> np.ndarray:
    """
    Paper-style acceleration using frame i and i+2:
    acc[i] = ed(KP[i+2]-KP[i]) / time^2
    """
    x = np.asarray(kp, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"Expected [T,J,C], got {x.shape}")
    T, J, _ = x.shape
    if joints_subset is None:
        joints_subset = range(J)
    joints = np.array(list(joints_subset), dtype=int)
    joints = joints[(joints >= 0) & (joints < J)]
    if len(joints) == 0:
        joints = np.arange(J, dtype=int)

    out = []
    dt2 = max(time * time, 1e-8)
    for i in range(max(0, T - 2)):
        d = x[i + 2, joints, :] - x[i, joints, :]
        ed = np.linalg.norm(d, axis=1)
        out.append(ed / dt2)
    if not out:
        return np.zeros((0, len(joints)), dtype=np.float64)
    return np.asarray(out, dtype=np.float64)


def kdist(values: np.ndarray, k: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] <= k:
        return np.zeros((0,), dtype=np.float64)

    if NearestNeighbors is not None:
        nn = NearestNeighbors(n_neighbors=k)
        nn.fit(arr)
        d, _ = nn.kneighbors(arr)
        kth = d[:, -1]
    else:
        # Brute-force fallback
        dm = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=2)
        dm.sort(axis=1)
        kth = dm[:, min(k, dm.shape[1] - 1)]
    return np.sort(kth)


def select_epsilon_by_max_slope(dists: np.ndarray) -> float:
    d = np.asarray(dists, dtype=np.float64)
    if d.size < 2:
        return 1e-3
    slopes = np.diff(d)
    idx = int(np.argmax(slopes))
    return float(max(d[min(idx + 1, d.size - 1)], 1e-8))


def dbscan_outliers(values: np.ndarray, eps: float, min_samples: int) -> Tuple[int, np.ndarray]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] == 0:
        return 0, np.zeros((0,), dtype=int)

    if DBSCAN is None:
        # Fallback: flag high-tail points as outliers
        mag = np.linalg.norm(arr, axis=1)
        thr = np.quantile(mag, 0.95) if mag.size else 0.0
        labels = np.zeros((arr.shape[0],), dtype=int)
        labels[mag > thr] = -1
        return int(np.sum(labels == -1)), labels

    model = DBSCAN(eps=float(eps), min_samples=int(min_samples))
    labels = model.fit_predict(arr)
    return int(np.sum(labels == -1)), labels.astype(int)


def compute_t(o1: int, o2: int) -> Tuple[float, float]:
    """
    Discrete bins from paper:
    ratio = |o1-o2|/o1
    """
    o1 = int(o1)
    o2 = int(o2)
    if o1 <= 0:
        # Degenerate denominator case. Treat equal-zero as ratio 0 (max penalty in paper logic),
        # otherwise force lowest threshold.
        if o2 <= 0:
            return 1.0, 0.0
        return 0.1, 1.0
    ratio = abs(o1 - o2) / float(o1)
    if ratio == 0:
        return 1.0, ratio
    if 0 < ratio <= 0.3:
        return 0.2, ratio
    if 0.3 < ratio <= 0.5:
        return 0.15, ratio
    return 0.1, ratio


def anomaly_stats_for_pair(
    kp_template: np.ndarray,
    kp_test: np.ndarray,
    min_samples: int = 5,
    dt: float = 1.0 / 30.0,
    joints_subset: Optional[Iterable[int]] = None,
) -> Dict[str, float]:
    acc_t = acceleration_sequence(kp_template, time=dt, joints_subset=joints_subset)
    acc_s = acceleration_sequence(kp_test, time=dt, joints_subset=joints_subset)

    kd_t = kdist(acc_t, k=min_samples)
    kd_s = kdist(acc_s, k=min_samples)
    eps_t = select_epsilon_by_max_slope(kd_t) if kd_t.size else 1e-3
    eps_s = select_epsilon_by_max_slope(kd_s) if kd_s.size else 1e-3

    o_t, _ = dbscan_outliers(acc_t, eps=eps_t, min_samples=min_samples)
    o_s, _ = dbscan_outliers(acc_s, eps=eps_s, min_samples=min_samples)
    t, ratio = compute_t(o_t, o_s)

    return {
        "eps_t": float(eps_t),
        "eps_s": float(eps_s),
        "outliers_t": int(o_t),
        "outliers_s": int(o_s),
        "ratio": float(ratio),
        "t": float(t),
    }
