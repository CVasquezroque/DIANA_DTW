import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dhlab22.adapter import detect_schema, load_samples
from qaqa_core.dtw import dtw_simple
from qaqa_core.features import build_joint_mapping, extract_features
from qaqa_core.preprocess import (
    infer_root_scale_joints,
    interpolate_missing,
    normalize_root_scale,
    smooth_series,
)
from qaqa_core.template_builder import dba_barycenter, temporal_resample


FEATURE_NAMES = [
    *[f"theta_{i}" for i in range(1, 12)],
    *[f"P_{i}" for i in range(1, 5)],
    *[f"alpha_{i}" for i in range(1, 5)],
    *[f"beta_{i}" for i in range(1, 5)],
    *[f"gamma_{i}" for i in range(1, 5)],
]

AGES = ("A", "B", "C")
ACTS = (1, 2, 3, 4)
SPLIT = "train"
FEATURE_VARIANT = "clip_robust_iqr"

_PAIRWISE_FEATS: Dict[str, np.ndarray] = {}
_PAIRWISE_IDS: Tuple[str, ...] = ()


def format_duration(seconds: float) -> str:
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class ProgressLogger:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("", encoding="utf-8")

    def log(self, msg: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def progress(self, label: str, done: int, total: int, start: float) -> None:
        elapsed = time.perf_counter() - start
        rate = done / elapsed if elapsed > 0 else 0.0
        remain = (total - done) / rate if rate > 0 else 0.0
        self.log(f"{label}: {done}/{total} elapsed={format_duration(elapsed)} eta={format_duration(remain)}")


def parse_ages(value: str) -> List[str]:
    if str(value).strip().lower() == "all":
        return list(AGES)
    out = [x.strip().upper() for x in str(value).split(",") if x.strip()]
    bad = [x for x in out if x not in AGES]
    if bad:
        raise ValueError(f"Unsupported age values: {bad}")
    return out


def parse_acts(value: str) -> List[int]:
    if str(value).strip().lower() == "all":
        return list(ACTS)
    out = [int(x.strip()) for x in str(value).split(",") if x.strip()]
    bad = [x for x in out if x not in ACTS]
    if bad:
        raise ValueError(f"Unsupported action values: {bad}")
    return out


def parse_label_pools(value: str) -> List[str]:
    allowed = {"good_perfect", "perfect_only"}
    pools = [x.strip() for x in str(value).split(",") if x.strip()]
    bad = [x for x in pools if x not in allowed]
    if bad:
        raise ValueError(f"Unsupported label_pool values: {bad}")
    return pools


def str2bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def timestamped_default_out_dir() -> str:
    return f"results/medoid_qc_robust_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def valid_coord(kp: np.ndarray) -> np.ndarray:
    return np.isfinite(kp).all(axis=2) & (np.linalg.norm(kp, axis=2) > 0)


def valid_with_conf(kp: np.ndarray, conf: Optional[np.ndarray], conf_thr: float) -> np.ndarray:
    vc = valid_coord(kp)
    if conf is None:
        return vc
    c = np.asarray(conf, dtype=np.float32)
    return vc & np.isfinite(c) & (c >= conf_thr)


def max_false_gap(mask: np.ndarray) -> int:
    best = 0
    cur = 0
    for value in mask:
        if bool(value):
            cur = 0
        else:
            cur += 1
            best = max(best, cur)
    return int(best)


def joint_idx(mapping: Dict[str, int], name: str, fallback: int) -> int:
    return int(mapping.get(name, fallback))


def sample_subject(sample_id: str) -> str:
    return str(sample_id).split("_GMS")[0]


def frame_jump_metrics(kp: np.ndarray, valid: np.ndarray, scale: float) -> np.ndarray:
    t_len = kp.shape[0]
    jumps = np.full((t_len,), np.nan, dtype=np.float64)
    denom = max(float(scale), 1e-6)
    for t in range(1, t_len):
        both = valid[t] & valid[t - 1]
        if not np.any(both):
            continue
        d = np.linalg.norm(kp[t, both, :2] - kp[t - 1, both, :2], axis=1)
        jumps[t] = float(np.nanmedian(d) / denom)
    return jumps


def qc_thresholds(relaxed: bool = False) -> Dict[str, float]:
    if relaxed:
        return {
            "missing_keypoint_pct": 0.15,
            "low_confidence_keypoint_pct": 0.35,
            "shoulder_width_below_safe_pct": 0.10,
            "root_neck_missing_rate": 0.10,
            "shoulder_missing_rate": 0.10,
            "hip_missing_rate": 0.20,
            "invalid_or_collapsed_pose_pct": 0.10,
            "max_interpolation_gap": 12.0,
            "robust_p_abs_max": 12.0,
            "extreme_jump_frame_ratio": 0.10,
            "extreme_jump_min_frames": 5.0,
        }
    return {
        "missing_keypoint_pct": 0.10,
        "low_confidence_keypoint_pct": 0.25,
        "shoulder_width_below_safe_pct": 0.05,
        "root_neck_missing_rate": 0.05,
        "shoulder_missing_rate": 0.05,
        "hip_missing_rate": 0.10,
        "invalid_or_collapsed_pose_pct": 0.05,
        "max_interpolation_gap": 8.0,
        "robust_p_abs_max": 8.0,
        "extreme_jump_frame_ratio": 0.05,
        "extreme_jump_min_frames": 3.0,
    }


def v3_moderate_qc_thresholds() -> Dict[str, float]:
    # TODO: Replace the single global gap gate with separate
    # max_interpolation_gap_any_joint, max_interpolation_gap_core_joints,
    # max_interpolation_gap_shoulders_hips_root, and total_interpolated_pct.
    return {
        "missing_keypoint_pct": 0.30,
        "low_confidence_keypoint_pct": 0.60,
        "shoulder_width_below_safe_pct": 0.25,
        "root_neck_missing_rate": 0.25,
        "shoulder_missing_rate": 0.25,
        "hip_missing_rate": 0.35,
        "invalid_or_collapsed_pose_pct": 0.25,
        "max_interpolation_gap": 48.0,
        "robust_p_abs_max": 30.0,
        "extreme_jump_frame_ratio": 0.25,
        "extreme_jump_min_frames": 12.0,
    }


def pose_quality_for_sample(
    sample: Dict[str, Any],
    mapping: Dict[str, int],
    age: str,
    act: int,
    conf_thr: float = 0.05,
    low_conf_thr: float = 0.20,
    shoulder_safe_px: float = 5.0,
    extreme_jump_thr: float = 3.0,
    min_valid_ratio: float = 0.40,
) -> Dict[str, Any]:
    sid = str(sample["id"])
    kp = np.asarray(sample["keypoints"], dtype=np.float32)
    conf = sample.get("conf")
    if conf is not None:
        conf = np.asarray(conf, dtype=np.float32)

    t_len, n_joints, _ = kp.shape
    coord_valid = valid_coord(kp)
    valid = valid_with_conf(kp, conf, conf_thr=conf_thr)
    low_conf = np.zeros((t_len, n_joints), dtype=bool) if conf is None else (conf < low_conf_thr)

    neck = joint_idx(mapping, "Neck", 1)
    midhip = joint_idx(mapping, "MidHip", 8)
    ls = joint_idx(mapping, "LShoulder", 5)
    rs = joint_idx(mapping, "RShoulder", 2)
    lh = joint_idx(mapping, "LHip", 12)
    rh = joint_idx(mapping, "RHip", 9)

    shoulder_valid = valid[:, ls] & valid[:, rs]
    hip_valid = valid[:, lh] & valid[:, rh]
    root_valid = valid[:, neck] & valid[:, midhip]

    shoulder_width = np.full((t_len,), np.nan, dtype=np.float64)
    if 0 <= ls < n_joints and 0 <= rs < n_joints:
        shoulder_width[shoulder_valid] = np.linalg.norm(
            kp[shoulder_valid, ls, :2] - kp[shoulder_valid, rs, :2],
            axis=1,
        )
    valid_shoulder = shoulder_width[np.isfinite(shoulder_width)]
    median_shoulder = float(np.nanmedian(valid_shoulder)) if valid_shoulder.size else np.nan
    p1_shoulder = float(np.nanpercentile(valid_shoulder, 1)) if valid_shoulder.size else np.nan
    min_shoulder = float(np.nanmin(valid_shoulder)) if valid_shoulder.size else np.nan
    scale = median_shoulder if np.isfinite(median_shoulder) and median_shoulder > 1e-6 else 1.0

    jumps = frame_jump_metrics(kp, valid, scale=scale)
    interp_kp, interp_valid = interpolate_missing(kp, conf=conf, max_gap=8, conf_thr=conf_thr)
    del interp_kp
    interpolated = interp_valid & ~valid
    valid_ratio = valid.mean(axis=1) if valid.size else np.zeros((t_len,), dtype=float)
    shoulder_below = np.isfinite(shoulder_width) & (shoulder_width < shoulder_safe_px)
    collapsed = (valid_ratio < min_valid_ratio) | (~root_valid) | (~shoulder_valid) | shoulder_below
    extreme_jump = np.isfinite(jumps) & (jumps > extreme_jump_thr)

    return {
        "sample_id": sid,
        "subject_id": sample_subject(sid),
        "split": SPLIT,
        "age": age,
        "action": int(act),
        "label": int(sample.get("label_index", -1)),
        "label_name": str(sample.get("label", "")),
        "n_frames": int(t_len),
        "missing_keypoint_pct": float(1.0 - coord_valid.mean()) if coord_valid.size else np.nan,
        "low_confidence_keypoint_pct": float(low_conf.mean()) if conf is not None else np.nan,
        "interpolated_point_pct": float(interpolated.mean()) if interpolated.size else np.nan,
        "max_interpolation_gap": int(max(max_false_gap(valid[:, j]) for j in range(n_joints))) if t_len else 0,
        "median_shoulder_width": median_shoulder,
        "p1_shoulder_width": p1_shoulder,
        "min_shoulder_width": min_shoulder,
        "shoulder_width_below_safe_pct": float(np.mean(shoulder_below)) if t_len else np.nan,
        "root_neck_missing_rate": float(np.mean(~root_valid)) if t_len else np.nan,
        "shoulder_missing_rate": float(np.mean(~shoulder_valid)) if t_len else np.nan,
        "hip_missing_rate": float(np.mean(~hip_valid)) if t_len else np.nan,
        "mean_temporal_jitter": float(np.nanmean(jumps)) if np.any(np.isfinite(jumps)) else np.nan,
        "max_temporal_jump": float(np.nanmax(jumps)) if np.any(np.isfinite(jumps)) else np.nan,
        "extreme_temporal_jump_frames": int(np.sum(extreme_jump)),
        "invalid_or_collapsed_pose_frames": int(np.sum(collapsed)),
        "invalid_or_collapsed_pose_pct": float(np.mean(collapsed)) if t_len else np.nan,
    }


def preprocess_kp_2d(kp: np.ndarray, conf: Optional[np.ndarray], mapping: Dict[str, int]) -> np.ndarray:
    x = np.asarray(kp, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected [T,J,C], got {x.shape}")
    if x.shape[2] > 2:
        x = x[:, :, :2]
    x, _ = interpolate_missing(x, conf=conf, max_gap=8)
    x = smooth_series(x, method="movavg", window=5)
    root_joint, scale_pair = infer_root_scale_joints(mapping)
    x = normalize_root_scale(x, root_joint=root_joint, scale_pair=scale_pair, rotate_align_shoulders=True)
    return x


def fit_feature_transform_params(train_feats: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    usable = [np.asarray(v, dtype=np.float32) for v in train_feats.values() if len(v)]
    if not usable:
        zeros = np.zeros((len(FEATURE_NAMES),), dtype=np.float32)
        ones = np.ones((len(FEATURE_NAMES),), dtype=np.float32)
        return {"lower": zeros, "upper": ones, "median": zeros, "iqr": ones, "q25": zeros, "q75": ones}
    arr = np.concatenate(usable, axis=0)
    arr = arr[np.isfinite(arr).all(axis=1)]
    if arr.size == 0:
        arr = np.zeros((1, len(FEATURE_NAMES)), dtype=np.float32)
    lower = np.nanpercentile(arr, 1, axis=0).astype(np.float32)
    upper = np.nanpercentile(arr, 99, axis=0).astype(np.float32)
    median = np.nanmedian(arr, axis=0).astype(np.float32)
    q25 = np.nanpercentile(arr, 25, axis=0).astype(np.float32)
    q75 = np.nanpercentile(arr, 75, axis=0).astype(np.float32)
    iqr = (q75 - q25).astype(np.float32)
    iqr[~np.isfinite(iqr) | (np.abs(iqr) < 1e-6)] = 1.0
    lower = np.where(np.isfinite(lower), lower, median).astype(np.float32)
    upper = np.where(np.isfinite(upper), upper, median).astype(np.float32)
    return {"lower": lower, "upper": upper, "median": median, "iqr": iqr, "q25": q25, "q75": q75}


def transform_feature_sequence(seq: np.ndarray, params: Dict[str, np.ndarray]) -> np.ndarray:
    x = np.asarray(seq, dtype=np.float32)
    if x.size == 0:
        return x
    lower = params["lower"]
    upper = params["upper"]
    median = params["median"]
    iqr = params["iqr"]
    x = np.where(np.isfinite(x), x, median)
    x = np.clip(x, lower, upper)
    x = (x - median) / iqr
    return x.astype(np.float32)


def transform_to_jsonable(params: Dict[str, np.ndarray], age: str, act: int) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "age": age,
        "act": int(act),
        "feature_variant": FEATURE_VARIANT,
        "fit_split": SPLIT,
        "note": "p1/p99 clipping plus robust scaling fitted on train only for this age/action.",
        "dimensions": [],
    }
    for i, name in enumerate(FEATURE_NAMES):
        payload["dimensions"].append(
            {
                "index": i,
                "name": name,
                "p1": float(params["lower"][i]),
                "p99": float(params["upper"][i]),
                "median": float(params["median"][i]),
                "q25": float(params["q25"][i]),
                "q75": float(params["q75"][i]),
                "iqr": float(params["iqr"][i]),
            }
        )
    return payload


def qc_pass_with_thresholds(row: Dict[str, Any], th: Dict[str, float]) -> bool:
    checks = [
        row["missing_keypoint_pct"] <= th["missing_keypoint_pct"],
        row["shoulder_width_below_safe_pct"] <= th["shoulder_width_below_safe_pct"],
        row["root_neck_missing_rate"] <= th["root_neck_missing_rate"],
        row["shoulder_missing_rate"] <= th["shoulder_missing_rate"],
        row["hip_missing_rate"] <= th["hip_missing_rate"],
        row["invalid_or_collapsed_pose_pct"] <= th["invalid_or_collapsed_pose_pct"],
        row["max_interpolation_gap"] <= th["max_interpolation_gap"],
        row["robust_p_abs_max"] <= th["robust_p_abs_max"],
    ]
    if np.isfinite(row["low_confidence_keypoint_pct"]):
        checks.append(row["low_confidence_keypoint_pct"] <= th["low_confidence_keypoint_pct"])
    max_jump = max(int(th["extreme_jump_min_frames"]), int(th["extreme_jump_frame_ratio"] * row["n_frames"]))
    checks.append(row["extreme_temporal_jump_frames"] <= max_jump)
    return bool(all(bool(x) for x in checks))


def qc_pass(row: Dict[str, Any], relaxed: bool = False) -> bool:
    return qc_pass_with_thresholds(row, qc_thresholds(relaxed=relaxed))


def qc_tier_interpretation(tier: str) -> str:
    if tier == "strict_qc":
        return "strict technical QC-clean"
    if tier == "relaxed_qc":
        return "technically acceptable under relaxed QC"
    if tier == "v3_moderate_qc":
        return "technically acceptable under moderate QC"
    if tier == "label_only_no_qc":
        return "human label only; pose technical QC not enforced"
    return "fallback candidate pool"


def candidate_quality_key(row: Dict[str, Any], qc_by_id: Dict[str, Dict[str, Any]]) -> Tuple[Any, ...]:
    sid = str(row["id"])
    qc = qc_by_id[sid]

    def finite_or_large(value: Any) -> float:
        x = float(value)
        return x if np.isfinite(x) else float("inf")

    return (
        finite_or_large(qc["missing_keypoint_pct"]),
        finite_or_large(qc["low_confidence_keypoint_pct"]),
        finite_or_large(qc["invalid_or_collapsed_pose_pct"]),
        int(qc["max_interpolation_gap"]),
        finite_or_large(qc["shoulder_width_below_safe_pct"]),
        finite_or_large(qc["robust_p_abs_max"]),
        -int(row.get("label_index", -1)),
        sid,
    )


def labels_for_pool(rows: List[Dict[str, Any]], pool: str) -> List[int]:
    if not rows:
        return []
    labels = sorted({int(r.get("label_index", -1)) for r in rows})
    if pool == "perfect_only":
        return [max(labels)]
    if pool == "good_perfect":
        return [x for x in (1, 2) if x in labels]
    raise ValueError(f"Unknown label pool: {pool}")


def candidate_rows_for_pool(
    rows: List[Dict[str, Any]],
    qc_by_id: Dict[str, Dict[str, Any]],
    pool: str,
    min_candidates: int,
    moderate_warning_min_candidates: int,
    max_medoid_candidates: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    allowed = labels_for_pool(rows, pool)
    label_rows = sorted(
        [r for r in rows if int(r.get("label_index", -1)) in allowed],
        key=lambda r: str(r["id"]),
    )
    strict = [r for r in label_rows if qc_by_id[str(r["id"])]["qc_clean_strict"]]
    relaxed = [r for r in label_rows if qc_by_id[str(r["id"])]["qc_clean_relaxed"]]
    moderate = [r for r in label_rows if qc_by_id[str(r["id"])]["v3_moderate_qc"]]

    warnings: List[str] = []
    selected: List[Dict[str, Any]]
    selected_tier: str
    if len(strict) >= min_candidates:
        selected, selected_tier = strict, "strict_qc"
    elif len(relaxed) >= min_candidates:
        selected, selected_tier = relaxed, "relaxed_qc"
    elif len(moderate) >= min_candidates:
        selected, selected_tier = moderate, "v3_moderate_qc"
        warnings.append("moderate fallback, not strict clean")
    elif len(moderate) >= moderate_warning_min_candidates:
        selected, selected_tier = moderate, "v3_moderate_qc"
        warnings.append(
            f"moderate fallback below primary min_candidates={min_candidates} "
            f"but >= moderate_warning_min_candidates={moderate_warning_min_candidates}"
        )
    elif label_rows:
        selected, selected_tier = label_rows, "label_only_no_qc"
        warnings.append("label_only_no_qc used; pose technical QC not enforced")
    else:
        max_label = max((int(x.get("label_index", -1)) for x in rows), default=-1)
        max_label_rows = sorted(
            [r for r in rows if int(r.get("label_index", -1)) == max_label],
            key=lambda r: str(r["id"]),
        )
        if max_label_rows:
            selected, selected_tier = max_label_rows, "max_label_no_qc"
            warnings.append("max_label_no_qc used because requested label pool was empty")
        else:
            selected, selected_tier = sorted(rows, key=lambda r: str(r["id"])), "all_train_no_qc"
            warnings.append("all_train_no_qc used because no label candidates were available")

    eligible_before_cap = len(selected)
    cap_applied = False
    max_cap = int(max_medoid_candidates or 0)
    if max_cap > 0 and len(selected) > max_cap:
        selected = sorted(selected, key=lambda r: candidate_quality_key(r, qc_by_id))[:max_cap]
        selected = sorted(selected, key=lambda r: str(r["id"]))
        cap_applied = True
        warnings.append(
            f"max_medoid_candidates={max_cap} applied; template is approximate for the uncapped QC tier"
        )

    if len(selected) < 30:
        warnings.append("selected_candidates < 30")

    selected = sorted(selected, key=lambda r: str(r["id"]))
    meta: Dict[str, Any] = {
        "label_pool_labels": allowed,
        "label_only_candidates": int(len(label_rows)),
        "strict_qc_candidates": int(len(strict)),
        "relaxed_qc_candidates": int(len(relaxed)),
        "v3_moderate_qc_candidates": int(len(moderate)),
        "selected_qc_tier": selected_tier,
        "selected_qc_interpretation": qc_tier_interpretation(selected_tier),
        "selected_candidates": int(len(selected)),
        "eligible_candidates_before_cap": int(eligible_before_cap),
        "candidate_cap_applied": bool(cap_applied),
        "max_medoid_candidates": int(max_cap),
        "medoid_is_exact_for_selected_pool": True,
        "medoid_is_exact_for_label_only_pool": bool(selected_tier == "label_only_no_qc" and not cap_applied),
        "exact_or_approximate_template_type": (
            "approximate_capped_selected_pool" if cap_applied else "exact_selected_pool"
        ),
        "methodological_warning": "; ".join(warnings),
    }
    return selected, meta


def pairwise_avg_distances(
    ids: Sequence[str],
    feats: Dict[str, np.ndarray],
    progress_label: str,
    progress_every: int,
    logger: ProgressLogger,
    n_jobs: int = 1,
) -> Dict[str, float]:
    ids = tuple(sorted(sid for sid in ids if sid in feats))
    if not ids:
        return {}
    if len(ids) == 1:
        return {ids[0]: 0.0}

    worker_count = max(1, min(int(n_jobs), len(ids)))
    feats_subset = {sid: feats[sid] for sid in ids}
    out: Dict[str, float] = {}
    total = len(ids)
    start = time.perf_counter()
    logger.log(f"{progress_label}: n_jobs={worker_count} candidate_rows={total}")

    if worker_count == 1:
        _init_pairwise_worker(feats_subset, ids)
        for idx, sid in enumerate(ids, start=1):
            row_sid, avg_distance = _pairwise_avg_distance_for_id(sid)
            out[row_sid] = avg_distance
            if idx == 1 or idx == total or (progress_every > 0 and idx % progress_every == 0):
                logger.progress(progress_label, idx, total, start)
        return out

    with ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_init_pairwise_worker,
        initargs=(feats_subset, ids),
    ) as executor:
        future_to_sid = {executor.submit(_pairwise_avg_distance_for_id, sid): sid for sid in ids}
        for idx, future in enumerate(as_completed(future_to_sid), start=1):
            sid, avg_distance = future.result()
            out[sid] = avg_distance
            if idx == 1 or idx == total or (progress_every > 0 and idx % progress_every == 0):
                logger.progress(progress_label, idx, total, start)
    return out


def _init_pairwise_worker(feats: Dict[str, np.ndarray], ids: Sequence[str]) -> None:
    global _PAIRWISE_FEATS, _PAIRWISE_IDS
    _PAIRWISE_FEATS = feats
    _PAIRWISE_IDS = tuple(ids)


def _pairwise_avg_distance_for_id(sid: str) -> Tuple[str, float]:
    seq = _PAIRWISE_FEATS[sid]
    distances: List[float] = []
    for other in _PAIRWISE_IDS:
        if sid == other:
            continue
        _, _, med = dtw_simple(seq, _PAIRWISE_FEATS[other], metric="l2")
        distances.append(float(np.mean(med) if med else np.inf))
    return sid, float(np.mean(distances) if distances else 0.0)


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: Iterable[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def stack_templates(ids: Sequence[str], feats: Dict[str, np.ndarray]) -> np.ndarray:
    seqs = [np.asarray(feats[sid], dtype=np.float32) for sid in ids if sid in feats]
    if not seqs:
        return np.zeros((0, 0, 0), dtype=np.float32)
    return np.stack(seqs, axis=0).astype(np.float32)


def assign_clusters_to_seeds(
    candidate_ids: Sequence[str],
    seed_ids: Sequence[str],
    feats: Dict[str, np.ndarray],
) -> Dict[str, List[str]]:
    clusters: Dict[str, List[str]] = {sid: [] for sid in seed_ids}
    for sid in candidate_ids:
        seq = feats[sid]
        best_seed = None
        best_d = np.inf
        for seed in seed_ids:
            _, _, med = dtw_simple(seq, feats[seed], metric="l2")
            d = float(np.mean(med) if med else np.inf)
            if d < best_d:
                best_d = d
                best_seed = seed
        if best_seed is not None:
            clusters[best_seed].append(sid)
    return clusters


def build_group_templates(
    age: str,
    act: int,
    rows: List[Dict[str, Any]],
    mapping: Dict[str, int],
    label_pools: Sequence[str],
    args: argparse.Namespace,
    logger: ProgressLogger,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    group_label = f"{age}/{act}"
    group_start = time.perf_counter()
    logger.log(f"{group_label}: loading train rows={len(rows)}")

    raw_feats: Dict[str, np.ndarray] = {}
    proc_kps: Dict[str, np.ndarray] = {}
    qc_rows: List[Dict[str, Any]] = []
    start = time.perf_counter()
    for idx, row in enumerate(rows, start=1):
        sid = str(row["id"])
        qc = pose_quality_for_sample(row, mapping, age, act)
        kp2d = preprocess_kp_2d(row["keypoints"], row.get("conf"), mapping)
        feat = extract_features(kp2d, mapping=mapping, use_3d_if_available=False)
        raw_feats[sid] = feat
        proc_kps[sid] = kp2d
        qc_rows.append(qc)
        if idx == 1 or idx == len(rows) or (args.progress_every > 0 and idx % args.progress_every == 0):
            logger.progress(f"{group_label}: qc/features", idx, len(rows), start)

    del proc_kps
    params = fit_feature_transform_params(raw_feats)
    robust_feats_full = {sid: transform_feature_sequence(seq, params) for sid, seq in raw_feats.items()}
    robust_feats = {
        sid: temporal_resample(seq, int(args.medoid_max_time_len)).astype(np.float32)
        for sid, seq in robust_feats_full.items()
    }

    qc_by_id: Dict[str, Dict[str, Any]] = {}
    for qc in qc_rows:
        sid = str(qc["sample_id"])
        feat = robust_feats_full.get(sid, np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32))
        p_vals = feat[:, 11:15] if feat.size else np.zeros((0, 4), dtype=np.float32)
        qc["robust_p_abs_max"] = float(np.nanmax(np.abs(p_vals))) if p_vals.size else np.nan
        qc["robust_feature_nan_count"] = int(np.isnan(feat).sum()) if feat.size else 0
        qc["robust_feature_inf_count"] = int(np.isinf(feat).sum()) if feat.size else 0
        qc["qc_clean_strict"] = qc_pass(qc, relaxed=False)
        qc["qc_clean_relaxed"] = qc_pass(qc, relaxed=True)
        qc["v3_moderate_qc"] = qc_pass_with_thresholds(qc, v3_moderate_qc_thresholds())
        qc_by_id[sid] = qc

    transform_payload = transform_to_jsonable(params, age, act)
    transform_rows = []
    for item in transform_payload["dimensions"]:
        transform_rows.append(
            {
                "age": age,
                "act": int(act),
                "feature_variant": FEATURE_VARIANT,
                **item,
            }
        )

    candidate_summary: List[Dict[str, Any]] = []
    fallback_rows: List[Dict[str, Any]] = []
    max_requested_topk = max(1, int(args.topk))
    topk_levels = sorted({1, 3, 5, max_requested_topk})

    for pool in label_pools:
        pool_start = time.perf_counter()
        candidates, selection_meta = candidate_rows_for_pool(
            rows,
            qc_by_id,
            pool,
            min_candidates=int(args.min_candidates),
            moderate_warning_min_candidates=int(args.moderate_warning_min_candidates),
            max_medoid_candidates=int(args.max_medoid_candidates),
        )
        selected_qc_tier = str(selection_meta["selected_qc_tier"])
        candidate_ids = sorted(str(r["id"]) for r in candidates if str(r["id"]) in robust_feats)
        selected_candidate_set = set(candidate_ids)
        label_allowed = labels_for_pool(rows, pool)
        label_candidate_ids = {
            str(r["id"]) for r in rows if int(r.get("label_index", -1)) in set(label_allowed)
        }
        group_dir = Path(args.templates_dir) / f"{age}{act}_{pool}_QC"
        group_dir.mkdir(parents=True, exist_ok=True)

        qc_table_rows: List[Dict[str, Any]] = []
        for row in rows:
            sid = str(row["id"])
            if sid not in qc_by_id:
                continue
            qc_row = dict(qc_by_id[sid])
            qc_row["label_pool"] = pool
            qc_row["in_label_pool"] = sid in label_candidate_ids
            qc_row["selected_for_medoid"] = sid in selected_candidate_set
            qc_row["selected_qc_tier"] = selected_qc_tier if sid in selected_candidate_set else ""
            qc_table_rows.append(qc_row)

        write_csv(
            group_dir / "candidate_qc_table.csv",
            qc_table_rows,
            fieldnames=[
                "sample_id",
                "subject_id",
                "split",
                "age",
                "action",
                "label",
                "label_name",
                "n_frames",
                "missing_keypoint_pct",
                "low_confidence_keypoint_pct",
                "interpolated_point_pct",
                "max_interpolation_gap",
                "median_shoulder_width",
                "p1_shoulder_width",
                "min_shoulder_width",
                "shoulder_width_below_safe_pct",
                "root_neck_missing_rate",
                "shoulder_missing_rate",
                "hip_missing_rate",
                "mean_temporal_jitter",
                "max_temporal_jump",
                "extreme_temporal_jump_frames",
                "invalid_or_collapsed_pose_frames",
                "invalid_or_collapsed_pose_pct",
                "robust_p_abs_max",
                "robust_feature_nan_count",
                "robust_feature_inf_count",
                "qc_clean_strict",
                "qc_clean_relaxed",
                "v3_moderate_qc",
                "label_pool",
                "in_label_pool",
                "selected_for_medoid",
                "selected_qc_tier",
            ],
        )
        save_json(group_dir / "feature_transform.json", transform_payload)

        logger.log(
            f"{group_label}/{pool}: label_only={selection_meta['label_only_candidates']} "
            f"strict={selection_meta['strict_qc_candidates']} "
            f"relaxed={selection_meta['relaxed_qc_candidates']} "
            f"v3_moderate={selection_meta['v3_moderate_qc_candidates']} "
            f"selected={len(candidate_ids)} selected_qc_tier={selected_qc_tier} "
            f"interpretation={selection_meta['selected_qc_interpretation']} "
            f"warning={selection_meta['methodological_warning'] or 'none'}"
        )
        avg_dist = pairwise_avg_distances(
            candidate_ids,
            robust_feats,
            progress_label=f"{group_label}/{pool}: full medoid",
            progress_every=int(args.progress_every),
            logger=logger,
            n_jobs=int(args.n_jobs),
        )
        ranked_pairs = sorted(avg_dist.items(), key=lambda kv: (kv[1], kv[0]))
        ranked_ids = [sid for sid, _ in ranked_pairs]
        chosen_ids = ranked_ids[: min(max(topk_levels), len(ranked_ids))]
        if not chosen_ids:
            raise RuntimeError(f"No medoid candidates for {group_label}/{pool}")

        write_csv(
            group_dir / "medoid_ranking.csv",
            [
                {
                    "rank": int(rank),
                    "sample_id": sid,
                    "avg_distance": float(distance),
                    "selected_qc_tier": selected_qc_tier,
                    "label_pool": pool,
                    "label": int(qc_by_id[sid]["label"]),
                    "label_name": qc_by_id[sid]["label_name"],
                }
                for rank, (sid, distance) in enumerate(ranked_pairs, start=1)
            ],
            fieldnames=[
                "rank",
                "sample_id",
                "avg_distance",
                "selected_qc_tier",
                "label_pool",
                "label",
                "label_name",
            ],
        )

        base_metadata = {
            "age": age,
            "act": int(act),
            "label_pool": pool,
            "template_qc": "QC",
            "feature_variant": FEATURE_VARIANT,
            "score_mode_recommended": "base_no_qt",
            "anomaly_aware": "future_ablation_not_template_criterion",
            "split_used": SPLIT,
            "medoid_max_time_len": int(args.medoid_max_time_len),
            "topk": int(args.topk),
            "n_jobs": int(args.n_jobs),
            "label_pool_labels": label_allowed,
            "candidate_ids": candidate_ids,
            **selection_meta,
        }
        save_json(group_dir / "template_selection_metadata.json", base_metadata)

        for k in topk_levels:
            k_ids = chosen_ids[: min(k, len(chosen_ids))]
            np.save(group_dir / f"medoid_k{k}_QC.npy", stack_templates(k_ids, robust_feats))
            save_json(
                group_dir / f"medoid_k{k}_QC.json",
                {
                    **base_metadata,
                    "template_kind": "medoid",
                    "topk_requested": int(k),
                    "topk_available": int(len(k_ids)),
                    "medoid_ids_topk": k_ids,
                    "avg_distance_topk": [float(avg_dist[sid]) for sid in k_ids],
                    "candidate_count": int(len(candidate_ids)),
                    "fallback_mode": selected_qc_tier,
                },
            )

        dba_ids: List[str] = []
        if str2bool(args.include_dba):
            seed_ids = chosen_ids[: min(max_requested_topk, len(chosen_ids))]
            clusters = assign_clusters_to_seeds(candidate_ids, seed_ids, robust_feats)
            dba_templates = []
            dba_ids = list(seed_ids)
            for seed in seed_ids:
                seqs = [robust_feats[sid] for sid in clusters.get(seed, []) if sid in robust_feats]
                if not seqs:
                    seqs = [robust_feats[seed]]
                seqs = [temporal_resample(seq, int(args.dba_len)) for seq in seqs]
                init = temporal_resample(robust_feats[seed], int(args.dba_len))
                dba_templates.append(
                    dba_barycenter(
                        seqs,
                        n_iter=int(args.dba_iter),
                        init_center=init,
                        show_progress=False,
                    )
                )
            np.save(group_dir / "dba_topk_QC.npy", np.stack(dba_templates, axis=0).astype(np.float32))
            save_json(
                group_dir / "dba_topk_QC.json",
                {
                    "age": age,
                    "act": int(act),
                    "label_pool": pool,
                    "template_kind": "dba",
                    "template_qc": "QC",
                    "feature_variant": FEATURE_VARIANT,
                    "split_used": SPLIT,
                    "seed_ids_topk": seed_ids,
                    "dba_len": int(args.dba_len),
                    "dba_iter": int(args.dba_iter),
                    "fallback_mode": selected_qc_tier,
                    "candidate_count": int(len(candidate_ids)),
                    **selection_meta,
                },
            )

        row = {
            "age": age,
            "act": int(act),
            "label_pool": pool,
            "split_used": SPLIT,
            "feature_variant": FEATURE_VARIANT,
            "train_count": int(len(rows)),
            "label_pool_labels": "|".join(str(x) for x in label_allowed),
            "label_only_candidates": int(selection_meta["label_only_candidates"]),
            "strict_qc_candidates": int(selection_meta["strict_qc_candidates"]),
            "relaxed_qc_candidates": int(selection_meta["relaxed_qc_candidates"]),
            "v3_moderate_qc_candidates": int(selection_meta["v3_moderate_qc_candidates"]),
            "candidate_count": int(len(candidate_ids)),
            "selected_candidates": int(selection_meta["selected_candidates"]),
            "selected_qc_tier": selected_qc_tier,
            "selected_qc_interpretation": selection_meta["selected_qc_interpretation"],
            "fallback_mode": selected_qc_tier,
            "medoid_is_exact_for_selected_pool": selection_meta["medoid_is_exact_for_selected_pool"],
            "medoid_is_exact_for_label_only_pool": selection_meta["medoid_is_exact_for_label_only_pool"],
            "exact_or_approximate_template_type": selection_meta["exact_or_approximate_template_type"],
            "methodological_warning": selection_meta["methodological_warning"],
            "n_jobs": int(args.n_jobs),
            "medoid_max_time_len": int(args.medoid_max_time_len),
            "topk": int(args.topk),
            "eligible_candidates_before_cap": int(selection_meta["eligible_candidates_before_cap"]),
            "candidate_cap_applied": selection_meta["candidate_cap_applied"],
            "max_medoid_candidates": int(selection_meta["max_medoid_candidates"]),
            "medoid_ids_top5": "|".join(chosen_ids[:5]),
            "dba_seed_ids": "|".join(dba_ids),
            "template_dir": group_dir.as_posix(),
        }
        candidate_summary.append(row)
        if selected_qc_tier != "strict_qc" or selection_meta["methodological_warning"]:
            fallback_rows.append(
                {
                    **row,
                    "reason": (
                        selection_meta["methodological_warning"]
                        or f"strict QC produced fewer than min_candidates={int(args.min_candidates)}"
                    ),
                }
            )
        logger.log(f"{group_label}/{pool}: pool finished elapsed={format_duration(time.perf_counter() - pool_start)}")

    logger.log(f"{group_label}: group finished elapsed={format_duration(time.perf_counter() - group_start)}")
    return candidate_summary, qc_rows, transform_rows, fallback_rows


def write_summary_md(
    out_dir: Path,
    args: argparse.Namespace,
    candidate_rows: Sequence[Dict[str, Any]],
    fallback_rows: Sequence[Dict[str, Any]],
) -> None:
    lines = [
        "# QC Robust Medoid Template Build",
        "",
        "## Method",
        "",
        "- Templates are built from `train` only.",
        f"- Feature variant: `{FEATURE_VARIANT}`.",
        "- Candidate rule: high human label pool plus tiered pose QC.",
        f"- QC tier thresholds: strict >= `{int(args.min_candidates)}`, relaxed >= `{int(args.min_candidates)}`, "
        f"v3 moderate >= `{int(args.min_candidates)}`, v3 moderate warning >= `{int(args.moderate_warning_min_candidates)}`.",
        "- `v3_moderate_qc` is interpreted as technically acceptable under moderate QC; it is not strict clean.",
        "- Recommended posterior score mode: `base_no_qt`.",
        "- Anomaly-aware scoring is intentionally not used as a template criterion; keep it for future ablation.",
        f"- Medoid DTW time length: `{int(args.medoid_max_time_len)}`.",
        f"- Medoid workers: `{int(args.n_jobs)}`.",
        f"- Max medoid candidates cap: `{int(args.max_medoid_candidates)}` (`0` means disabled).",
        f"- DBA enabled: `{str2bool(args.include_dba)}`.",
        "",
        "## Outputs",
        "",
        f"- Templates dir: `{args.templates_dir}`.",
        f"- Results dir: `{out_dir.as_posix()}`.",
        "- Per group/pool template folders include medoid arrays, metadata, `feature_transform.json`, and `candidate_qc_table.csv`.",
        "",
        "## Groups",
        "",
        "| age | act | label_pool | train | label_only | strict | relaxed | v3_moderate | selected | tier | template_type | warning | medoid_ids_top5 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    for row in sorted(candidate_rows, key=lambda r: (r["age"], int(r["act"]), r["label_pool"])):
        lines.append(
            f"| {row['age']} | {int(row['act'])} | {row['label_pool']} | {int(row['train_count'])} | "
            f"{int(row['label_only_candidates'])} | {int(row['strict_qc_candidates'])} | "
            f"{int(row['relaxed_qc_candidates'])} | {int(row['v3_moderate_qc_candidates'])} | "
            f"{int(row['selected_candidates'])} | {row['selected_qc_tier']} | "
            f"{row['exact_or_approximate_template_type']} | {row['methodological_warning']} | "
            f"{row['medoid_ids_top5']} |"
        )
    lines.extend(["", "## Fallbacks", ""])
    if not fallback_rows:
        lines.append("No fallbacks were required.")
    else:
        lines.append("| age | act | label_pool | selected_qc_tier | selected | reason |")
        lines.append("|---|---:|---|---|---:|---|")
        for row in sorted(fallback_rows, key=lambda r: (r["age"], int(r["act"]), r["label_pool"])):
            lines.append(
                f"| {row['age']} | {int(row['act'])} | {row['label_pool']} | {row['selected_qc_tier']} | "
                f"{int(row['selected_candidates'])} | {row['reason']} |"
            )
    (out_dir / "template_build_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def detect_dataset_schema(data_root: Path, ages: Sequence[str], acts: Sequence[int]) -> Dict[str, Any]:
    probe = data_root / "eval_raw" / ages[0] / str(acts[0]) / SPLIT
    files = sorted(probe.glob("*.json"))
    if files:
        return detect_schema(str(files[0]))
    split_probe = data_root / "evaluation" / ages[0] / str(acts[0]) / f"{SPLIT}_data_joint.npy"
    if split_probe.exists():
        return detect_schema(str(split_probe))
    raise FileNotFoundError(f"No dataset found under {data_root} for {ages[0]}/{acts[0]}/{SPLIT}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Build QC-tiered robust medoid templates for DTW-DIANA")
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--age", type=str, default="all")
    parser.add_argument("--acts", type=str, default="all")
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--templates_dir", type=str, default="artifacts/medoid_qc_robust_v2")
    parser.add_argument("--label_pool", type=str, default="good_perfect,perfect_only")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--medoid_max_time_len", type=int, default=96)
    parser.add_argument("--dba_len", type=int, default=96)
    parser.add_argument("--dba_iter", type=int, default=5)
    parser.add_argument("--include_dba", type=str, default="false")
    parser.add_argument("--min_candidates", type=int, default=50)
    parser.add_argument("--moderate_warning_min_candidates", type=int, default=30)
    parser.add_argument("--max_medoid_candidates", type=int, default=0)
    parser.add_argument("--n_jobs", type=int, default=1)
    parser.add_argument("--progress_every", type=int, default=100)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not args.out_dir:
        args.out_dir = timestamped_default_out_dir()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.templates_dir).mkdir(parents=True, exist_ok=True)

    logger = ProgressLogger(out_dir / "build_log.txt")
    logger.log("QC robust medoid builder started")
    logger.log(f"args={json.dumps(vars(args), sort_keys=True)}")

    ages = parse_ages(args.age)
    acts = parse_acts(args.acts)
    label_pools = parse_label_pools(args.label_pool)

    schema = detect_dataset_schema(Path(args.data_root), ages, acts)
    mapping = build_joint_mapping(schema)
    save_json(out_dir / "schema.json", schema)

    all_candidate_rows: List[Dict[str, Any]] = []
    all_qc_rows: List[Dict[str, Any]] = []
    all_transform_rows: List[Dict[str, Any]] = []
    all_fallback_rows: List[Dict[str, Any]] = []

    total_groups = len(ages) * len(acts)
    total_start = time.perf_counter()
    group_index = 0
    for age in ages:
        for act in acts:
            group_index += 1
            logger.log(f"overall: starting group {group_index}/{total_groups} group={age}/{int(act)}")
            rows = load_samples(args.data_root, age, int(act), SPLIT)
            candidate_rows, qc_rows, transform_rows, fallback_rows = build_group_templates(
                age=age,
                act=int(act),
                rows=rows,
                mapping=mapping,
                label_pools=label_pools,
                args=args,
                logger=logger,
            )
            all_candidate_rows.extend(candidate_rows)
            all_qc_rows.extend(qc_rows)
            all_transform_rows.extend(transform_rows)
            all_fallback_rows.extend(fallback_rows)
            logger.progress("overall groups", group_index, total_groups, total_start)
            elapsed_total = time.perf_counter() - total_start
            avg_group_time = elapsed_total / float(group_index)
            remaining_total = avg_group_time * float(total_groups - group_index)
            logger.log(
                f"overall: completed group {group_index}/{total_groups} "
                f"elapsed={format_duration(elapsed_total)} "
                f"estimated_total_remaining={format_duration(remaining_total)}"
            )

    write_csv(
        out_dir / "template_candidate_summary.csv",
        all_candidate_rows,
        fieldnames=[
            "age",
            "act",
            "label_pool",
            "split_used",
            "feature_variant",
            "train_count",
            "label_pool_labels",
            "label_only_candidates",
            "strict_qc_candidates",
            "relaxed_qc_candidates",
            "v3_moderate_qc_candidates",
            "candidate_count",
            "selected_candidates",
            "selected_qc_tier",
            "selected_qc_interpretation",
            "fallback_mode",
            "medoid_is_exact_for_selected_pool",
            "medoid_is_exact_for_label_only_pool",
            "exact_or_approximate_template_type",
            "methodological_warning",
            "n_jobs",
            "medoid_max_time_len",
            "topk",
            "eligible_candidates_before_cap",
            "candidate_cap_applied",
            "max_medoid_candidates",
            "medoid_ids_top5",
            "dba_seed_ids",
            "template_dir",
        ],
    )

    qc_summary: List[Dict[str, Any]] = []
    grouped: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for row in all_qc_rows:
        grouped.setdefault((str(row["age"]), int(row["action"])), []).append(row)
    for (age, act), rows in sorted(grouped.items()):
        qc_summary.append(
            {
                "age": age,
                "act": int(act),
                "train_count": len(rows),
                "strict_qc_count": int(sum(bool(r.get("qc_clean_strict", False)) for r in rows)),
                "relaxed_qc_count": int(sum(bool(r.get("qc_clean_relaxed", False)) for r in rows)),
                "v3_moderate_qc_count": int(sum(bool(r.get("v3_moderate_qc", False)) for r in rows)),
                "missing_keypoint_pct_mean": float(np.nanmean([r["missing_keypoint_pct"] for r in rows])),
                "low_confidence_keypoint_pct_mean": float(np.nanmean([r["low_confidence_keypoint_pct"] for r in rows])),
                "shoulder_width_below_safe_pct_mean": float(np.nanmean([r["shoulder_width_below_safe_pct"] for r in rows])),
                "root_neck_missing_rate_mean": float(np.nanmean([r["root_neck_missing_rate"] for r in rows])),
                "shoulder_missing_rate_mean": float(np.nanmean([r["shoulder_missing_rate"] for r in rows])),
                "hip_missing_rate_mean": float(np.nanmean([r["hip_missing_rate"] for r in rows])),
                "invalid_or_collapsed_pose_pct_mean": float(np.nanmean([r["invalid_or_collapsed_pose_pct"] for r in rows])),
                "robust_p_abs_max_p99": float(np.nanpercentile([r["robust_p_abs_max"] for r in rows], 99)),
            }
        )
    write_csv(
        out_dir / "template_qc_summary_by_action_age.csv",
        qc_summary,
        fieldnames=[
            "age",
            "act",
            "train_count",
            "strict_qc_count",
            "relaxed_qc_count",
            "v3_moderate_qc_count",
            "missing_keypoint_pct_mean",
            "low_confidence_keypoint_pct_mean",
            "shoulder_width_below_safe_pct_mean",
            "root_neck_missing_rate_mean",
            "shoulder_missing_rate_mean",
            "hip_missing_rate_mean",
            "invalid_or_collapsed_pose_pct_mean",
            "robust_p_abs_max_p99",
        ],
    )

    write_csv(
        out_dir / "feature_transform_summary.csv",
        all_transform_rows,
        fieldnames=[
            "age",
            "act",
            "feature_variant",
            "index",
            "name",
            "p1",
            "p99",
            "median",
            "q25",
            "q75",
            "iqr",
        ],
    )
    write_csv(
        out_dir / "fallback_report.csv",
        all_fallback_rows,
        fieldnames=[
            "age",
            "act",
            "label_pool",
            "split_used",
            "feature_variant",
            "train_count",
            "label_pool_labels",
            "label_only_candidates",
            "strict_qc_candidates",
            "relaxed_qc_candidates",
            "v3_moderate_qc_candidates",
            "candidate_count",
            "selected_candidates",
            "selected_qc_tier",
            "selected_qc_interpretation",
            "fallback_mode",
            "medoid_is_exact_for_selected_pool",
            "medoid_is_exact_for_label_only_pool",
            "exact_or_approximate_template_type",
            "methodological_warning",
            "n_jobs",
            "medoid_max_time_len",
            "topk",
            "eligible_candidates_before_cap",
            "candidate_cap_applied",
            "max_medoid_candidates",
            "medoid_ids_top5",
            "dba_seed_ids",
            "template_dir",
            "reason",
        ],
    )
    write_summary_md(out_dir, args, all_candidate_rows, all_fallback_rows)
    logger.log("QC robust medoid builder finished")


if __name__ == "__main__":
    main()
