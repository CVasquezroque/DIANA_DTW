from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from dhlab22.adapter import detect_schema

from .features import build_joint_mapping, extract_features
from .preprocess import (
    infer_root_scale_joints,
    interpolate_missing,
    normalize_root_scale,
    smooth_series,
)
from .template_builder import temporal_resample


MEDOID_FEATURE_NAMES = (
    [f"theta_{i}" for i in range(1, 12)]
    + [f"P_{i}" for i in range(1, 5)]
    + [f"alpha_{i}" for i in range(1, 5)]
    + [f"beta_{i}" for i in range(1, 5)]
    + [f"gamma_{i}" for i in range(1, 5)]
)


def load_action_mapping(data_root: str, age: str, act: int) -> Dict[str, int]:
    probe = Path(data_root) / "eval_raw" / age / str(act) / "train"
    files = sorted(probe.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No JSON files found under {probe}")
    schema = detect_schema(str(files[0]))
    return build_joint_mapping(schema)


def preprocess_keypoints_2d(
    keypoints: np.ndarray,
    conf: Optional[np.ndarray],
    mapping: Dict[str, int],
    max_gap: int = 8,
    smooth_window: int = 5,
) -> np.ndarray:
    """
    Shared 2D preprocessing used by the current medoid_full pipeline.

    Shapes:
    - input: [T, J, C]
    - output: [T, J, 2]
    """
    x = np.asarray(keypoints, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected [T,J,C], got {x.shape}")
    if x.shape[2] > 2:
        x = x[:, :, :2]
    x, _ = interpolate_missing(x, conf=conf, max_gap=max_gap)
    x = smooth_series(x, method="movavg", window=smooth_window)
    root_joint, scale_pair = infer_root_scale_joints(mapping)
    x = normalize_root_scale(
        x,
        root_joint=root_joint,
        scale_pair=scale_pair,
        rotate_align_shoulders=True,
    )
    return x


def extract_medoid_feature_sequence(
    keypoints: np.ndarray,
    conf: Optional[np.ndarray],
    mapping: Dict[str, int],
    resample_len: Optional[int] = None,
) -> np.ndarray:
    """
    Reproduce the current medoid_full representation:
    preprocess -> 27D feature sequence -> optional temporal resampling.
    """
    kp_norm = preprocess_keypoints_2d(keypoints, conf, mapping)
    feat = extract_features(kp_norm, mapping=mapping, use_3d_if_available=False)
    if resample_len is not None:
        feat = temporal_resample(feat, int(resample_len))
    return np.asarray(feat, dtype=np.float32)


def flatten_keypoints(keypoints: np.ndarray) -> np.ndarray:
    x = np.asarray(keypoints, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected [T,J,C], got {x.shape}")
    return x.reshape(x.shape[0], -1)


def unflatten_keypoints(flat: np.ndarray, num_joints: int, num_channels: int = 2) -> np.ndarray:
    x = np.asarray(flat, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected [T,D], got {x.shape}")
    return x.reshape(x.shape[0], int(num_joints), int(num_channels))


def feature_block_stability_stats(feature_cube: np.ndarray) -> Dict[str, object]:
    """
    Basic numeric audit for the cached 27D medoid_full feature cube [N, L, D].
    """
    arr = np.asarray(feature_cube, dtype=np.float64)
    abs_arr = np.abs(arr)
    max_abs = np.max(abs_arr, axis=(0, 1))
    p99_abs = np.quantile(abs_arr, 0.99, axis=(0, 1))
    unstable = []
    for idx, (mx, p99) in enumerate(zip(max_abs.tolist(), p99_abs.tolist())):
        if float(mx) > 1e6 or float(p99) > 1e3:
            unstable.append(
                {
                    "index": int(idx),
                    "name": MEDOID_FEATURE_NAMES[idx],
                    "max_abs": float(mx),
                    "p99_abs": float(p99),
                }
            )
    return {
        "max_abs": [float(x) for x in max_abs.tolist()],
        "p99_abs": [float(x) for x in p99_abs.tolist()],
        "unstable_dims": unstable,
    }


def save_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
