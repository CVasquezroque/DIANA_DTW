from typing import Dict, Optional, Tuple

import numpy as np

try:
    from scipy.signal import savgol_filter  # type: ignore
except Exception:  # pragma: no cover
    savgol_filter = None

from .geometry import midpoint


def interpolate_missing(
    keypoints: np.ndarray,
    conf: Optional[np.ndarray] = None,
    max_gap: int = 8,
    conf_thr: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Interpolate short gaps only. Long gaps stay invalid in mask.
    """
    kp = np.asarray(keypoints, dtype=np.float32).copy()
    T, J, C = kp.shape
    if conf is None:
        valid = np.isfinite(kp).all(axis=2) & (np.linalg.norm(kp, axis=2) > 0)
    else:
        valid = (np.asarray(conf) >= conf_thr) & np.isfinite(kp).all(axis=2)

    for j in range(J):
        for c in range(C):
            y = kp[:, j, c]
            v = valid[:, j]
            idx = np.where(v)[0]
            if len(idx) < 2:
                continue
            # Interpolate across full timeline then keep only short gaps.
            full_x = np.arange(T)
            interp = np.interp(full_x, idx, y[idx])
            miss = ~v
            if np.any(miss):
                start = None
                for t in range(T):
                    if miss[t] and start is None:
                        start = t
                    if (not miss[t] or t == T - 1) and start is not None:
                        end = t if not miss[t] else t + 1
                        gap = end - start
                        if gap <= max_gap:
                            kp[start:end, j, c] = interp[start:end]
                            valid[start:end, j] = True
                        start = None
    return kp, valid


def smooth_series(
    keypoints: np.ndarray,
    method: str = "movavg",
    window: int = 5,
    polyorder: int = 2,
) -> np.ndarray:
    kp = np.asarray(keypoints, dtype=np.float32).copy()
    if window < 3:
        return kp
    if window % 2 == 0:
        window += 1

    if method == "savgol" and savgol_filter is not None and kp.shape[0] >= window:
        for j in range(kp.shape[1]):
            for c in range(kp.shape[2]):
                kp[:, j, c] = savgol_filter(kp[:, j, c], window_length=window, polyorder=polyorder, mode="interp")
        return kp

    # Moving average fallback
    pad = window // 2
    for j in range(kp.shape[1]):
        for c in range(kp.shape[2]):
            y = kp[:, j, c]
            yp = np.pad(y, (pad, pad), mode="edge")
            kernel = np.ones((window,), dtype=np.float32) / float(window)
            kp[:, j, c] = np.convolve(yp, kernel, mode="valid")
    return kp


def normalize_root_scale(
    keypoints: np.ndarray,
    root_joint: int,
    scale_pair: Tuple[int, int],
    rotate_align_shoulders: bool = False,
) -> np.ndarray:
    kp = np.asarray(keypoints, dtype=np.float32).copy()
    T, J, C = kp.shape

    # Root to origin
    root = kp[:, root_joint : root_joint + 1, :]
    kp = kp - root

    # Stable scale from shoulder/hip width temporal average
    a, b = scale_pair
    d = np.linalg.norm(kp[:, a, : min(2, C)] - kp[:, b, : min(2, C)], axis=1)
    scale = float(np.nanmean(d[d > 1e-6])) if np.any(d > 1e-6) else 1.0
    kp /= max(scale, 1e-6)

    if rotate_align_shoulders and C >= 2:
        # Align shoulder axis to x axis (2D only for rotation)
        v = kp[:, a, :2] - kp[:, b, :2]
        ang = np.arctan2(v[:, 1], v[:, 0] + 1e-8)
        for t in range(T):
            ca = np.cos(-ang[t])
            sa = np.sin(-ang[t])
            x = kp[t, :, 0].copy()
            y = kp[t, :, 1].copy()
            kp[t, :, 0] = ca * x - sa * y
            kp[t, :, 1] = sa * x + ca * y
    return kp


def mark_invalid_frames(conf: Optional[np.ndarray], min_valid_ratio: float = 0.4, conf_thr: float = 0.05) -> np.ndarray:
    if conf is None:
        return np.ones((0,), dtype=bool)
    valid = conf >= conf_thr
    frame_ratio = valid.mean(axis=1)
    return frame_ratio >= min_valid_ratio


def infer_root_scale_joints(joint_names: Dict[str, int]) -> Tuple[int, Tuple[int, int]]:
    neck = joint_names.get("Neck", joint_names.get("neck", 1))
    ls = joint_names.get("LShoulder", joint_names.get("left_shoulder", 5))
    rs = joint_names.get("RShoulder", joint_names.get("right_shoulder", 2))
    if ls is None or rs is None:
        lh = joint_names.get("LHip", 12)
        rh = joint_names.get("RHip", 9)
        return int(neck), (int(lh), int(rh))
    return int(neck), (int(ls), int(rs))

