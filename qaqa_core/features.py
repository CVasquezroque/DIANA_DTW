from typing import Dict, List, Optional, Tuple

import numpy as np

from .geometry import angle, midpoint, safe_get, vec


CANONICAL_BODY25 = {
    "Nose": 0,
    "Neck": 1,
    "RShoulder": 2,
    "RElbow": 3,
    "RWrist": 4,
    "LShoulder": 5,
    "LElbow": 6,
    "LWrist": 7,
    "MidHip": 8,
    "RHip": 9,
    "RKnee": 10,
    "RAnkle": 11,
    "LHip": 12,
    "LKnee": 13,
    "LAnkle": 14,
}


def build_joint_mapping(schema: Dict) -> Dict[str, int]:
    mapping = schema.get("joints_mapping") or {}
    if mapping:
        return {str(k): int(v) for k, v in mapping.items()}
    return dict(CANONICAL_BODY25)


def _angle_at_triplet(frame: np.ndarray, A: int, B: int, C: int) -> float:
    a = safe_get(frame, A)
    b = safe_get(frame, B)
    c = safe_get(frame, C)
    return angle(vec(b, a), vec(b, c))


def _canonical_index_map(m: Dict[str, int], frame: np.ndarray) -> Dict[int, np.ndarray]:
    rs = safe_get(frame, m.get("RShoulder"))
    ls = safe_get(frame, m.get("LShoulder"))
    re = safe_get(frame, m.get("RElbow"))
    le = safe_get(frame, m.get("LElbow"))
    rw = safe_get(frame, m.get("RWrist"))
    lw = safe_get(frame, m.get("LWrist"))
    rh = safe_get(frame, m.get("RHip"))
    lh = safe_get(frame, m.get("LHip"))
    rk = safe_get(frame, m.get("RKnee"))
    lk = safe_get(frame, m.get("LKnee"))
    ra = safe_get(frame, m.get("RAnkle"))
    la = safe_get(frame, m.get("LAnkle"))
    neck = safe_get(frame, m.get("Neck"), fallback=midpoint(ls, rs))
    midhip = safe_get(frame, m.get("MidHip"), fallback=midpoint(lh, rh))
    thorax = midpoint(ls, rs)

    # Paper-like IDs projected to available Body-25 semantics
    return {
        0: midhip,
        1: lh,
        2: lk,
        3: la,
        4: rh,
        5: rk,
        6: ra,
        8: thorax,
        9: neck,
        11: rs,
        12: re,
        13: rw,
        14: ls,
        15: le,
        16: lw,
    }


def _feature_frame(frame: np.ndarray, mapping: Dict[str, int], cdim: int) -> np.ndarray:
    idx2p = _canonical_index_map(mapping, frame)

    def get(i: int) -> np.ndarray:
        return np.asarray(idx2p.get(i, np.zeros((cdim,), dtype=np.float64)), dtype=np.float64)

    # 11 limb angles (paper table IDs)
    triplets = [
        (8, 9, 14),
        (8, 0, 14),
        (14, 8, 15),
        (15, 14, 16),
        (11, 9, 12),
        (12, 11, 13),
        (0, 8, 1),
        (1, 0, 2),
        (2, 1, 3),
        (4, 0, 5),
        (5, 4, 6),
    ]
    theta = [angle(vec(get(B), get(A)), vec(get(B), get(C))) for A, B, C in triplets]

    neck = get(9)
    midhip = get(0)
    shoulder_width = np.linalg.norm(get(14)[:2] - get(11)[:2]) + 1e-8

    blocks = {
        "left_arm": [8, 14, 15, 16],
        "right_arm": [8, 11, 12, 13],
        "left_leg": [0, 1, 2, 3],
        "right_leg": [0, 4, 5, 6],
    }
    centers: List[np.ndarray] = []
    P: List[float] = []
    alpha_vals: List[float] = []
    M = vec(neck, midhip)
    for _, ids in blocks.items():
        pts = np.stack([get(k) for k in ids], axis=0)
        p0 = pts.mean(axis=0)
        centers.append(p0)
        op0 = vec(neck, p0)
        P.append(float(np.linalg.norm(op0) / shoulder_width))
        alpha_vals.append(float(angle(M, op0)))

    # beta1, beta2 orientation (discrete)
    ls, rs = get(14), get(11)
    lh, rh = get(1), get(4)
    beta1 = 1.5 * np.pi if (ls[0] - rs[0]) > 0 else 0.5 * np.pi
    beta2 = 1.5 * np.pi if (lh[0] - rh[0]) > 0 else 0.5 * np.pi

    # beta3 feet opening, beta4 hands opening
    beta3 = 1.5 * np.pi if np.linalg.norm(get(3)[:2] - get(6)[:2]) > 0.5 * shoulder_width else 0.5 * np.pi
    beta4 = 1.5 * np.pi if np.linalg.norm(get(16)[:2] - get(13)[:2]) > 1.5 * shoulder_width else 0.5 * np.pi
    beta = [beta1, beta2, beta3, beta4]

    # gamma contralateral pairs (4 values)
    gamma = [
        angle(vec(get(15), get(16)), vec(get(2), get(3))),
        angle(vec(get(12), get(13)), vec(get(5), get(6))),
        angle(vec(get(14), get(15)), vec(get(4), get(5))),
        angle(vec(get(11), get(12)), vec(get(1), get(2))),
    ]

    feat = np.asarray(theta + P + alpha_vals + beta + gamma, dtype=np.float32)
    if feat.shape[0] != 27:
        raise RuntimeError(f"Expected 27 features, got {feat.shape[0]}")
    return feat


def extract_features(
    kp: np.ndarray,
    mapping: Dict[str, int],
    use_3d_if_available: bool = True,
) -> np.ndarray:
    x = np.asarray(kp, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"Expected [T,J,C], got {x.shape}")
    c = x.shape[2]
    if (not use_3d_if_available) and c > 2:
        x = x[:, :, :2]
        c = 2

    out = []
    for t in range(x.shape[0]):
        out.append(_feature_frame(x[t], mapping, c))
    return np.asarray(out, dtype=np.float32)

