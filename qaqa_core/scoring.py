from typing import Dict, List, Tuple

import numpy as np


def compute_score(
    f_test: np.ndarray,
    f_temp: np.ndarray,
    path: List[Tuple[int, int]],
    t: float,
    alpha: float = 1.0,
    eps: float = 1e-8,
) -> Tuple[float, Dict[str, float]]:
    """
    Paper-style anomaly-aware path scoring.
    """
    x = np.asarray(f_test, dtype=np.float64)
    y = np.asarray(f_temp, dtype=np.float64)
    if not path:
        return 0.0, {"n": 0, "avg_med": float("inf")}

    svals = []
    meds = []
    for i, j in path:
        med = float(np.linalg.norm(x[i] - y[j]))
        base = float(np.exp(-alpha * med))
        q = float(np.mean(np.abs(x[i] - y[j]) / (np.abs(x[i]) + eps)))

        if t == 1.0:
            sij = 0.0
        elif q <= t:
            sij = base
        elif q <= 1.0:
            sij = base * (1.0 - q + t)
        else:
            sij = 0.0

        svals.append(float(sij))
        meds.append(med)

    score = float(np.sum(svals) / max(len(svals), 1))
    return score, {"n": len(svals), "avg_med": float(np.mean(meds) if meds else np.inf)}

