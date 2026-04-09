import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


BODY25_NAMES = [
    "Nose",
    "Neck",
    "RShoulder",
    "RElbow",
    "RWrist",
    "LShoulder",
    "LElbow",
    "LWrist",
    "MidHip",
    "RHip",
    "RKnee",
    "RAnkle",
    "LHip",
    "LKnee",
    "LAnkle",
    "LEye",
    "REye",
    "LEar",
    "REar",
    "LBigToe",
    "LSmallToe",
    "LHeel",
    "RBigToe",
    "RSmallToe",
    "RHeel",
]


@dataclass
class SchemaInfo:
    source_type: str
    keys: List[str]
    keypoints_shape: Tuple[int, ...]
    keypoints_layout: str
    keypoints_channels: int
    has_confidence: bool
    confidence_key: Optional[str]
    joints_mapping: Dict[str, int]
    note: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_type": self.source_type,
            "keys": self.keys,
            "keypoints_shape": list(self.keypoints_shape),
            "keypoints_layout": self.keypoints_layout,
            "keypoints_channels": self.keypoints_channels,
            "has_confidence": self.has_confidence,
            "confidence_key": self.confidence_key,
            "joints_mapping": self.joints_mapping,
            "note": self.note,
        }


def _safe_load_pickle(path: Path) -> Any:
    with open(path, "rb") as f:
        try:
            return pickle.load(f)
        except Exception:
            f.seek(0)
            return pickle.load(f, encoding="latin1")


def _infer_conf_channel(arr: np.ndarray) -> bool:
    if arr.ndim < 3:
        return False
    c = arr.shape[1]
    if c < 3:
        return False
    ch = arr[:, 2]
    finite = np.isfinite(ch)
    if not np.any(finite):
        return False
    vals = ch[finite]
    in_01 = float(np.mean((vals >= -1e-6) & (vals <= 1.000001)))
    return in_01 > 0.9


def detect_schema(one_json_path: str) -> Dict[str, Any]:
    """
    Detect schema for either:
    - raw JSON sample from eval_raw
    - split NPY tensor from 22ActionRecognitionTool
    """
    p = Path(one_json_path)
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {one_json_path}")

    if p.suffix.lower() == ".json":
        with open(p, "r", encoding="utf-8") as f:
            obj = json.load(f)
        keys = list(obj.keys())
        frames = obj.get("data", [])
        if frames and "skeleton" in frames[0] and frames[0]["skeleton"]:
            pose = frames[0]["skeleton"][0].get("pose", [])
            score = frames[0]["skeleton"][0].get("score", [])
            joints = len(pose) // 2 if pose else len(score)
            shape = (len(frames), joints, 2)
            return SchemaInfo(
                source_type="json_raw",
                keys=keys,
                keypoints_shape=shape,
                keypoints_layout="T,J,C",
                keypoints_channels=2,
                has_confidence=bool(score),
                confidence_key="score" if score else None,
                joints_mapping={n: i for i, n in enumerate(BODY25_NAMES[:joints])},
                note="Raw JSON (pose as flat 2D, confidence in score).",
            ).to_dict()
        raise ValueError(f"Unsupported JSON schema: {one_json_path}")

    if p.suffix.lower() == ".npy":
        arr = np.load(p, mmap_mode="r")
        if arr.ndim != 5:
            raise ValueError(f"Expected N,C,T,V,M tensor, got shape {arr.shape}")
        has_conf = _infer_conf_channel(arr)
        eff_c = 2 if has_conf else arr.shape[1]
        note = "Split tensor N,C,T,V,M. C=3 interpreted as x,y,conf." if has_conf else "Split tensor N,C,T,V,M."
        return SchemaInfo(
            source_type="npy_split",
            keys=["tensor"],
            keypoints_shape=(arr.shape[2], arr.shape[3], eff_c),
            keypoints_layout="N,C,T,V,M -> T,V,C",
            keypoints_channels=eff_c,
            has_confidence=has_conf,
            confidence_key="channel_2" if has_conf else None,
            joints_mapping={n: i for i, n in enumerate(BODY25_NAMES[: arr.shape[3]])},
            note=note,
        ).to_dict()

    raise ValueError(f"Unsupported extension: {p.suffix}")


def _load_from_split(data_root: Path, age: str, act: int, split: str) -> List[Dict[str, Any]]:
    base = data_root / "evaluation" / age / str(act)
    npy_path = base / f"{split}_data_joint.npy"
    pkl_path = base / f"{split}_label.pkl"
    if not npy_path.exists() or not pkl_path.exists():
        raise FileNotFoundError(f"Missing split files at {base}")

    data = np.load(npy_path)
    label_obj = _safe_load_pickle(pkl_path)
    if not (isinstance(label_obj, (list, tuple)) and len(label_obj) == 2):
        raise ValueError(f"Unexpected label.pkl format in {pkl_path}")
    sample_names, labels = label_obj

    has_conf = _infer_conf_channel(data)
    samples: List[Dict[str, Any]] = []
    for i in range(data.shape[0]):
        # data: N,C,T,V,M -> T,V,C (first person)
        seq = np.transpose(data[i, :, :, :, 0], (1, 2, 0))
        conf = None
        if has_conf and seq.shape[-1] >= 3:
            conf = seq[:, :, 2].astype(np.float32)
            kps = seq[:, :, :2].astype(np.float32)
        else:
            kps = seq.astype(np.float32)

        sid = str(sample_names[i]) if i < len(sample_names) else f"{age}_{act}_{split}_{i:06d}"
        label_index = int(labels[i]) if i < len(labels) else -1
        samples.append(
            {
                "id": sid,
                "keypoints": kps,
                "conf": conf,
                "label_index": label_index,
                "label": str(label_index),
                "meta": {
                    "age": age,
                    "act": int(act),
                    "split": split,
                    "source": "evaluation_split",
                    "joint_names": BODY25_NAMES[: kps.shape[1]],
                    "shape": list(kps.shape),
                },
            }
        )
    return samples


def _iter_json_samples(folder: Path) -> List[Path]:
    return sorted(folder.glob("*.json"))


def _parse_raw_json_sample(path: Path, age: str, act: int, split: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    frames = obj.get("data", [])
    T = len(frames)
    J = 25
    keypoints = np.zeros((T, J, 2), dtype=np.float32)
    conf = np.zeros((T, J), dtype=np.float32)
    for t, fr in enumerate(frames):
        sk = fr.get("skeleton", [])
        if not sk:
            continue
        pose = sk[0].get("pose", [])
        score = sk[0].get("score", [])
        if pose:
            arr = np.asarray(pose, dtype=np.float32).reshape(-1, 2)
            n = min(arr.shape[0], J)
            keypoints[t, :n] = arr[:n]
        if score:
            scr = np.asarray(score, dtype=np.float32)
            n = min(scr.shape[0], J)
            conf[t, :n] = scr[:n]
    return {
        "id": path.stem,
        "keypoints": keypoints,
        "conf": conf,
        "label_index": int(obj.get("label_index", -1)),
        "label": str(obj.get("label", obj.get("label_index", ""))),
        "meta": {
            "age": age,
            "act": int(act),
            "split": split,
            "source": "eval_raw_json",
            "path": str(path),
            "joint_names": BODY25_NAMES[: keypoints.shape[1]],
            "shape": list(keypoints.shape),
        },
    }


def _load_from_eval_raw(data_root: Path, age: str, act: int, split: str) -> List[Dict[str, Any]]:
    folder = data_root / "eval_raw" / age / str(act) / split
    if not folder.exists():
        raise FileNotFoundError(f"Raw folder not found: {folder}")
    files = _iter_json_samples(folder)
    return [_parse_raw_json_sample(p, age, act, split) for p in files]


def load_samples(data_root: str, age: str, act: int, split: str) -> List[Dict[str, Any]]:
    """
    Returns list of samples:
    {id, keypoints, conf(optional), label_index, label, meta}
    """
    root = Path(data_root)
    try:
        return _load_from_split(root, age, act, split)
    except Exception:
        return _load_from_eval_raw(root, age, act, split)

