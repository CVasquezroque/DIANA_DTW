from typing import Optional

import numpy as np


def vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)


def norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(v, dtype=np.float64)))


def unit(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n < eps:
        return np.zeros_like(v, dtype=np.float64)
    return v / n


def angle(u: np.ndarray, v: np.ndarray, eps: float = 1e-8) -> float:
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)
    den = nu * nv + eps
    cosv = float(np.dot(u, v) / den)
    cosv = float(np.clip(cosv, -1.0, 1.0))
    return float(np.arccos(cosv))


def dist(a: np.ndarray, b: np.ndarray) -> float:
    return norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))


def midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.asarray(a, dtype=np.float64) + np.asarray(b, dtype=np.float64)) / 2.0


def safe_get(x: np.ndarray, idx: Optional[int], fallback: Optional[np.ndarray] = None) -> np.ndarray:
    if idx is None or idx < 0 or idx >= x.shape[0]:
        if fallback is None:
            return np.zeros((x.shape[-1],), dtype=np.float64)
        return np.asarray(fallback, dtype=np.float64)
    return np.asarray(x[idx], dtype=np.float64)

