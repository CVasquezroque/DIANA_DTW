import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


def _stable_id(sample_id: str) -> str:
    if sample_id:
        return sample_id
    return hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:16]


def _heuristic_lift_2d_to_3d(kp2d: np.ndarray, conf: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Deterministic weak-perspective heuristic lifting.
    z is estimated from vertical displacement and temporal speed.
    """
    x = np.asarray(kp2d, dtype=np.float64)
    T, J, _ = x.shape
    z = np.zeros((T, J), dtype=np.float64)

    y = x[:, :, 1]
    y0 = y - np.nanmean(y, axis=0, keepdims=True)
    sp = np.linalg.norm(np.diff(x, axis=0, prepend=x[:1]), axis=2)
    sp = (sp - np.nanmean(sp, axis=0, keepdims=True)) / (np.nanstd(sp, axis=0, keepdims=True) + 1e-6)
    z = -0.6 * y0 + 0.4 * sp
    z = z / (np.nanstd(z) + 1e-6)
    if conf is not None:
        z = z * np.clip(conf, 0.0, 1.0)
    kp3d = np.concatenate([x, z[:, :, None]], axis=2).astype(np.float32)
    return kp3d


def _try_videopose3d(kp2d: np.ndarray, conf: Optional[np.ndarray] = None) -> Tuple[np.ndarray, str]:
    """
    Optional integration hook.
    If a local wrapper exists, use it. Otherwise raise with explicit reason.
    """
    # Convention: user can provide a local wrapper module `videopose3d_wrapper.py`
    # exposing `lift(kp2d, conf=None) -> kp3d`.
    try:
        import importlib

        wrapper = importlib.import_module("videopose3d_wrapper")
        kp3d = wrapper.lift(kp2d, conf=conf)
        kp3d = np.asarray(kp3d, dtype=np.float32)
        if kp3d.shape[:2] != kp2d.shape[:2] or kp3d.shape[2] != 3:
            raise ValueError(f"Invalid VideoPose3D output shape {kp3d.shape}, expected [T,J,3]")
        return kp3d, "videopose3d_wrapper"
    except Exception as e:
        raise RuntimeError(
            f"VideoPose3D backend not available in this environment ({e}). "
            "Provide videopose3d_wrapper.py or use --lift3d_model other."
        ) from e


def lift_keypoints(
    keypoints: np.ndarray,
    conf: Optional[np.ndarray],
    sample_id: str,
    cache_dir: str,
    mode: str = "auto",
    model: str = "videopose3d",
) -> Tuple[np.ndarray, Dict[str, str]]:
    """
    Returns (kp3d, metadata).
    mode:
    - off: skip
    - on: force attempt, fallback to 2D if fails
    - auto: attempt only when C==2
    """
    kp = np.asarray(keypoints, dtype=np.float32)
    sid = _stable_id(sample_id)
    out_meta = {
        "lift_attempted": "false",
        "lift_success": "false",
        "lift_model": model,
        "lift_reason": "",
        "cache_hit": "false",
    }
    c = kp.shape[2]
    if mode == "off":
        out_meta["lift_reason"] = "lift3d off"
        return kp, out_meta
    if c == 3:
        out_meta["lift_reason"] = "input already 3D"
        return kp, out_meta
    if c != 2:
        out_meta["lift_reason"] = f"unsupported channels C={c}"
        return kp, out_meta

    out_meta["lift_attempted"] = "true"
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    cpath = cdir / f"{sid}.npy"
    mpath = cdir / f"{sid}.json"

    if cpath.exists():
        arr = np.load(cpath)
        if arr.shape[:2] == kp.shape[:2] and arr.shape[2] == 3:
            out_meta["lift_success"] = "true"
            out_meta["cache_hit"] = "true"
            out_meta["lift_reason"] = "loaded from cache"
            return arr.astype(np.float32), out_meta

    try:
        if model == "videopose3d":
            kp3d, backend = _try_videopose3d(kp, conf=conf)
            out_meta["lift_reason"] = f"lifted with {backend}"
        else:
            kp3d = _heuristic_lift_2d_to_3d(kp, conf=conf)
            out_meta["lift_reason"] = "lifted with heuristic temporal depth model"

        np.save(cpath, kp3d)
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(out_meta, f, indent=2)
        out_meta["lift_success"] = "true"
        return kp3d.astype(np.float32), out_meta
    except Exception as e:
        out_meta["lift_reason"] = f"lifting failed: {e}"
        # fallback to 2D
        return kp, out_meta

