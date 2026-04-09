from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


def _local_med(a: np.ndarray, b: np.ndarray, metric: str = "l2") -> float:
    if metric == "l1":
        return float(np.sum(np.abs(a - b)))
    return float(np.linalg.norm(a - b))


def acdtw(
    f1: np.ndarray,
    f2: np.ndarray,
    window: Optional[Iterable[Tuple[int, int]]] = None,
    metric: str = "l2",
) -> Tuple[float, List[Tuple[int, int]], List[float], List[float]]:
    """
    ACDTW with penalty C = 2*max(a,b)/(a+b), where a,b are sequence lengths.
    """
    x = np.asarray(f1, dtype=np.float64)
    y = np.asarray(f2, dtype=np.float64)
    n, m = x.shape[0], y.shape[0]
    if n == 0 or m == 0:
        return float("inf"), [], [], []

    penalty = 2.0 * max(n, m) / float(n + m)
    D = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    D[0, 0] = 0.0
    prev = np.full((n + 1, m + 1, 2), -1, dtype=np.int32)

    if window is None:
        cells = [(i, j) for i in range(1, n + 1) for j in range(1, m + 1)]
    else:
        cells = sorted([(i + 1, j + 1) for i, j in window if 0 <= i < n and 0 <= j < m])

    for i, j in cells:
        med = _local_med(x[i - 1], y[j - 1], metric=metric)
        cands = (
            (D[i - 1, j - 1] + med, (i - 1, j - 1)),
            (D[i - 1, j] + penalty * med, (i - 1, j)),
            (D[i, j - 1] + penalty * med, (i, j - 1)),
        )
        best_val, best_prev = min(cands, key=lambda z: z[0])
        D[i, j] = best_val
        prev[i, j] = best_prev

    if not np.isfinite(D[n, m]):
        return float("inf"), [], [], []

    path: List[Tuple[int, int]] = []
    med_path: List[float] = []
    sim_path: List[float] = []
    i, j = n, m
    while i > 0 or j > 0:
        pi, pj = int(prev[i, j, 0]), int(prev[i, j, 1])
        if pi < 0 or pj < 0:
            break
        if i - 1 >= 0 and j - 1 >= 0:
            med = _local_med(x[i - 1], y[j - 1], metric=metric)
            med_path.append(med)
            sim_path.append(float(np.exp(-med)))
            path.append((i - 1, j - 1))
        i, j = pi, pj
    path.reverse()
    med_path.reverse()
    sim_path.reverse()
    return float(D[n, m]), path, med_path, sim_path


def _coarse(f: np.ndarray) -> np.ndarray:
    out = []
    n = f.shape[0]
    i = 0
    while i < n:
        if i + 1 < n:
            out.append((f[i + 1] + f[i]) / 2.0)
        else:
            out.append(f[i])
        i += 2
    return np.asarray(out, dtype=np.float64)


def expand_windows(path: List[Tuple[int, int]], lenx: int, leny: int, r: int) -> List[Tuple[int, int]]:
    """
    Algorithm 3 style expansion:
    1) offsets [-r, r]
    2) project to children cells
    3) ordered sparse window with start_j/new_j
    """
    path_add = set()
    for i, j in path:
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                path_add.add((i + di, j + dj))

    high = set()
    for i, j in path_add:
        high.add((i * 2, j * 2))
        high.add((i * 2, j * 2 + 1))
        high.add((i * 2 + 1, j * 2))
        high.add((i * 2 + 1, j * 2 + 1))

    win: List[Tuple[int, int]] = []
    start_j = 0
    for i in range(lenx):
        new_j = None
        for j in range(start_j, leny):
            if (i, j) in high and (0 <= i < lenx) and (0 <= j < leny):
                win.append((i, j))
                if new_j is None:
                    new_j = j
            elif new_j is not None:
                break
        if new_j is not None:
            start_j = new_j
    return win


def qaqa(
    f1: np.ndarray,
    f2: np.ndarray,
    r: int,
    min_len: int,
    metric: str = "l2",
) -> Tuple[float, List[Tuple[int, int]], List[float], List[float]]:
    x = np.asarray(f1, dtype=np.float64)
    y = np.asarray(f2, dtype=np.float64)
    if x.shape[0] <= min_len or y.shape[0] <= min_len:
        return acdtw(x, y, metric=metric)

    xc = _coarse(x)
    yc = _coarse(y)
    _, pathc, _, _ = qaqa(xc, yc, r=r, min_len=min_len, metric=metric)
    window = expand_windows(pathc, lenx=x.shape[0], leny=y.shape[0], r=r)
    return acdtw(x, y, window=window, metric=metric)


def dtw_simple(f1: np.ndarray, f2: np.ndarray, metric: str = "l2") -> Tuple[float, List[Tuple[int, int]], List[float]]:
    x = np.asarray(f1, dtype=np.float64)
    y = np.asarray(f2, dtype=np.float64)
    n, m = x.shape[0], y.shape[0]
    if n == 0 or m == 0:
        return float("inf"), [], []
    D = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    D[0, 0] = 0.0
    prev = np.full((n + 1, m + 1, 2), -1, dtype=np.int32)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            med = _local_med(x[i - 1], y[j - 1], metric=metric)
            cands = (
                (D[i - 1, j - 1] + med, (i - 1, j - 1)),
                (D[i - 1, j] + med, (i - 1, j)),
                (D[i, j - 1] + med, (i, j - 1)),
            )
            best_val, best_prev = min(cands, key=lambda z: z[0])
            D[i, j] = best_val
            prev[i, j] = best_prev
    path: List[Tuple[int, int]] = []
    med_path: List[float] = []
    i, j = n, m
    while i > 0 or j > 0:
        pi, pj = int(prev[i, j, 0]), int(prev[i, j, 1])
        if pi < 0 or pj < 0:
            break
        med = _local_med(x[i - 1], y[j - 1], metric=metric)
        med_path.append(med)
        path.append((i - 1, j - 1))
        i, j = pi, pj
    path.reverse()
    med_path.reverse()
    return float(D[n, m]), path, med_path

