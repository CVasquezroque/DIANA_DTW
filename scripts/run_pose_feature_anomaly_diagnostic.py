import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from dhlab22.adapter import BODY25_NAMES, detect_schema, load_samples
from qaqa_core.features import build_joint_mapping, extract_features
from qaqa_core.preprocess import (
    infer_root_scale_joints,
    interpolate_missing,
    normalize_root_scale,
    smooth_series,
)
from qaqa_core.template_builder import temporal_resample
from run_clinical_evaluation_report import (
    ProgressLogger,
    apply_rules,
    binary_metrics,
    build_template_bank,
    continuous_metrics,
    evaluate_split,
    fit_positive_linear_calibration,
    format_duration,
    metric_rows_by_scope,
    ordinal_metrics,
    parse_acts,
    parse_ages,
    prepare_rows,
    prepare_group_features_logged,
    safe_float,
    select_primary_config,
    summarize_metrics,
    timestamped_out_dir,
)


FEATURE_NAMES = [
    *[f"theta_{i}" for i in range(1, 12)],
    *[f"P_{i}" for i in range(1, 5)],
    *[f"alpha_{i}" for i in range(1, 5)],
    *[f"beta_{i}" for i in range(1, 5)],
    *[f"gamma_{i}" for i in range(1, 5)],
]


def str2bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def diagnostic_out_dir(base_dir: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(base_dir) / f"diagnostic_pose_feature_anomaly_{stamp}"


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
    for v in mask:
        if v:
            cur = 0
        else:
            cur += 1
            best = max(best, cur)
    return int(best)


def joint_idx(mapping: Dict[str, int], name: str, fallback: int) -> int:
    return int(mapping.get(name, fallback))


def sample_subject(sample_id: str) -> str:
    return str(sample_id).split("_GMS")[0]


def frame_jump_metrics(
    kp: np.ndarray,
    valid: np.ndarray,
    scale: float,
) -> np.ndarray:
    T = kp.shape[0]
    jumps = np.zeros((T,), dtype=np.float64)
    denom = max(float(scale), 1e-6)
    for t in range(1, T):
        both = valid[t] & valid[t - 1]
        if not np.any(both):
            jumps[t] = np.nan
            continue
        d = np.linalg.norm(kp[t, both, :2] - kp[t - 1, both, :2], axis=1)
        jumps[t] = float(np.nanmedian(d) / denom)
    return jumps


def pose_quality_for_sample(
    sample: Dict[str, Any],
    mapping: Dict[str, int],
    age: str,
    act: int,
    split: str,
    conf_thr: float,
    low_conf_thr: float,
    shoulder_safe_px: float,
    extreme_jump_thr: float,
    min_valid_ratio: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    sid = str(sample["id"])
    kp = np.asarray(sample["keypoints"], dtype=np.float32)
    conf = sample.get("conf")
    if conf is not None:
        conf = np.asarray(conf, dtype=np.float32)

    T, J, _ = kp.shape
    coord_valid = valid_coord(kp)
    valid = valid_with_conf(kp, conf, conf_thr=conf_thr)
    low_conf = np.zeros((T, J), dtype=bool) if conf is None else (conf < low_conf_thr)

    neck = joint_idx(mapping, "Neck", 1)
    midhip = joint_idx(mapping, "MidHip", 8)
    ls = joint_idx(mapping, "LShoulder", 5)
    rs = joint_idx(mapping, "RShoulder", 2)
    lh = joint_idx(mapping, "LHip", 12)
    rh = joint_idx(mapping, "RHip", 9)

    shoulder_valid = valid[:, ls] & valid[:, rs]
    hip_valid = valid[:, lh] & valid[:, rh]
    root_valid = valid[:, neck] & valid[:, midhip]
    shoulder_width = np.full((T,), np.nan, dtype=np.float64)
    if 0 <= ls < J and 0 <= rs < J:
        shoulder_width[shoulder_valid] = np.linalg.norm(
            kp[shoulder_valid, ls, :2] - kp[shoulder_valid, rs, :2],
            axis=1,
        )
    valid_shoulder_width = shoulder_width[np.isfinite(shoulder_width)]
    median_shoulder = float(np.nanmedian(valid_shoulder_width)) if valid_shoulder_width.size else np.nan
    p1_shoulder = float(np.nanpercentile(valid_shoulder_width, 1)) if valid_shoulder_width.size else np.nan
    min_shoulder = float(np.nanmin(valid_shoulder_width)) if valid_shoulder_width.size else np.nan
    scale = median_shoulder if np.isfinite(median_shoulder) and median_shoulder > 1e-6 else 1.0
    jump = frame_jump_metrics(kp, valid, scale=scale)

    interp_kp, interp_valid = interpolate_missing(kp, conf=conf, max_gap=8, conf_thr=0.05)
    interpolated = interp_valid & ~valid
    missing_pct = float(1.0 - coord_valid.mean()) if coord_valid.size else np.nan
    low_conf_pct = float(low_conf.mean()) if conf is not None else np.nan
    interp_pct = float(interpolated.mean()) if interpolated.size else np.nan
    max_gap = max(max_false_gap(valid[:, j]) for j in range(J)) if T else 0
    valid_ratio = valid.mean(axis=1) if valid.size else np.zeros((T,), dtype=float)
    shoulder_below = np.isfinite(shoulder_width) & (shoulder_width < shoulder_safe_px)
    collapsed = (valid_ratio < min_valid_ratio) | (~root_valid) | (~shoulder_valid) | shoulder_below
    extreme_jump = np.isfinite(jump) & (jump > extreme_jump_thr)

    sample_flag = bool(
        missing_pct > 0.25
        or (np.isfinite(low_conf_pct) and low_conf_pct > 0.35)
        or float(np.mean(shoulder_below)) > 0.10
        or float(np.mean(~root_valid)) > 0.10
        or float(np.mean(~shoulder_valid)) > 0.10
        or float(np.mean(~hip_valid)) > 0.20
        or int(np.sum(extreme_jump)) > max(3, int(0.05 * T))
        or float(np.mean(collapsed)) > 0.10
    )

    sample_row = {
        "sample_id": sid,
        "subject_id": sample_subject(sid),
        "split": split,
        "age": age,
        "action": int(act),
        "label": int(sample.get("label_index", -1)),
        "label_name": str(sample.get("label", "")),
        "n_frames": int(T),
        "missing_keypoint_pct": missing_pct,
        "low_confidence_keypoint_pct": low_conf_pct,
        "interpolated_point_pct": interp_pct,
        "max_interpolation_gap": int(max_gap),
        "median_shoulder_width": median_shoulder,
        "p1_shoulder_width": p1_shoulder,
        "min_shoulder_width": min_shoulder,
        "shoulder_width_below_safe_pct": float(np.mean(shoulder_below)) if T else np.nan,
        "root_neck_missing_rate": float(np.mean(~root_valid)) if T else np.nan,
        "shoulder_missing_rate": float(np.mean(~shoulder_valid)) if T else np.nan,
        "hip_missing_rate": float(np.mean(~hip_valid)) if T else np.nan,
        "mean_temporal_jitter": float(np.nanmean(jump)) if np.any(np.isfinite(jump)) else np.nan,
        "max_temporal_jump": float(np.nanmax(jump)) if np.any(np.isfinite(jump)) else np.nan,
        "extreme_temporal_jump_frames": int(np.sum(extreme_jump)),
        "invalid_or_collapsed_pose_frames": int(np.sum(collapsed)),
        "invalid_or_collapsed_pose_pct": float(np.mean(collapsed)) if T else np.nan,
        "pose_qc_flag": sample_flag,
    }

    frame_rows: List[Dict[str, Any]] = []
    for t in range(T):
        frame_flag = bool(collapsed[t] or extreme_jump[t])
        frame_rows.append(
            {
                "sample_id": sid,
                "split": split,
                "age": age,
                "action": int(act),
                "label": int(sample.get("label_index", -1)),
                "frame_index": int(t),
                "shoulder_width": float(shoulder_width[t]) if np.isfinite(shoulder_width[t]) else np.nan,
                "root_valid": bool(root_valid[t]),
                "shoulder_valid": bool(shoulder_valid[t]),
                "hip_valid": bool(hip_valid[t]),
                "valid_joint_count": int(np.sum(valid[t])),
                "low_confidence_joint_count": int(np.sum(low_conf[t])) if conf is not None else np.nan,
                "temporal_jump_magnitude": float(jump[t]) if np.isfinite(jump[t]) else np.nan,
                "pose_qc_flag": frame_flag,
            }
        )
    return sample_row, frame_rows


def run_pose_audit(
    data_root: str,
    ages: Sequence[str],
    acts: Sequence[int],
    mapping: Dict[str, int],
    out_dir: Path,
    logger: ProgressLogger,
    conf_thr: float,
    low_conf_thr: float,
    shoulder_safe_px: float,
    extreme_jump_thr: float,
    min_valid_ratio: float,
    write_frame_rows: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.stage("Pose quality audit")
    sample_rows: List[Dict[str, Any]] = []
    frame_rows: List[Dict[str, Any]] = []
    groups = [(age, act, split) for age in ages for act in acts for split in ("train", "valid", "test")]
    stage_start = time.perf_counter()
    for gi, (age, act, split) in enumerate(groups, start=1):
        rows = prepare_rows(data_root, age, act, split)
        logger.log(f"pose audit {age}/{act}/{split}: {len(rows)} samples")
        for sample in rows:
            srow, frows = pose_quality_for_sample(
                sample,
                mapping=mapping,
                age=age,
                act=act,
                split=split,
                conf_thr=conf_thr,
                low_conf_thr=low_conf_thr,
                shoulder_safe_px=shoulder_safe_px,
                extreme_jump_thr=extreme_jump_thr,
                min_valid_ratio=min_valid_ratio,
            )
            sample_rows.append(srow)
            if write_frame_rows:
                frame_rows.extend(frows)
        logger.progress("Pose audit groups", gi, len(groups), stage_start)

    sample_df = pd.DataFrame(sample_rows)
    frame_df = pd.DataFrame(frame_rows)
    sample_df.to_csv(out_dir / "pose_quality_by_sample.csv", index=False)
    if write_frame_rows:
        frame_df.to_csv(out_dir / "pose_quality_by_frame.csv", index=False)
    else:
        pd.DataFrame().to_csv(out_dir / "pose_quality_by_frame.csv", index=False)
    summary = summarize_pose_by_action_age(sample_df)
    summary.to_csv(out_dir / "pose_quality_summary_by_action_age.csv", index=False)
    logger.log(f"pose audit written: {len(sample_df)} sample rows, {len(frame_df)} frame rows")
    return sample_df, frame_df


def summarize_pose_by_action_age(sample_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "missing_keypoint_pct",
        "low_confidence_keypoint_pct",
        "interpolated_point_pct",
        "median_shoulder_width",
        "p1_shoulder_width",
        "shoulder_width_below_safe_pct",
        "root_neck_missing_rate",
        "shoulder_missing_rate",
        "hip_missing_rate",
        "mean_temporal_jitter",
        "max_temporal_jump",
        "invalid_or_collapsed_pose_pct",
    ]
    rows: List[Dict[str, Any]] = []
    for (age, action, split), g in sample_df.groupby(["age", "action", "split"]):
        row: Dict[str, Any] = {
            "age": age,
            "action": int(action),
            "split": split,
            "n": int(len(g)),
            "pose_qc_flag_rate": float(g["pose_qc_flag"].mean()),
        }
        for metric in metrics:
            if metric in g:
                row[f"{metric}_mean"] = safe_float(g[metric].mean())
                row[f"{metric}_p95"] = safe_float(g[metric].quantile(0.95))
        rows.append(row)
    return pd.DataFrame(rows)


def preprocess_current(kp: np.ndarray, conf: Optional[np.ndarray], mapping: Dict[str, int]) -> np.ndarray:
    x, _ = interpolate_missing(kp, conf=conf, max_gap=8)
    x = smooth_series(x, method="movavg", window=5)
    root_joint, scale_pair = infer_root_scale_joints(mapping)
    return normalize_root_scale(x, root_joint=root_joint, scale_pair=scale_pair, rotate_align_shoulders=True)


def preprocess_alt_scale(
    kp: np.ndarray,
    conf: Optional[np.ndarray],
    mapping: Dict[str, int],
    shoulder_safe_px: float,
) -> np.ndarray:
    x, valid = interpolate_missing(kp, conf=conf, max_gap=8)
    x = smooth_series(x, method="movavg", window=5)
    root_joint, _ = infer_root_scale_joints(mapping)
    neck = joint_idx(mapping, "Neck", 1)
    midhip = joint_idx(mapping, "MidHip", 8)
    ls = joint_idx(mapping, "LShoulder", 5)
    rs = joint_idx(mapping, "RShoulder", 2)
    lh = joint_idx(mapping, "LHip", 12)
    rh = joint_idx(mapping, "RHip", 9)
    kp2 = x.astype(np.float32).copy()
    root = kp2[:, root_joint : root_joint + 1, :]
    kp2 = kp2 - root

    def median_dist(a: int, b: int) -> float:
        ok = valid[:, a] & valid[:, b]
        if not np.any(ok):
            return np.nan
        d = np.linalg.norm(x[ok, a, :2] - x[ok, b, :2], axis=1)
        d = d[np.isfinite(d) & (d > 1e-6)]
        return float(np.nanmedian(d)) if d.size else np.nan

    shoulder = median_dist(ls, rs)
    hip = median_dist(lh, rh)
    torso = median_dist(neck, midhip)
    candidates = [shoulder, hip, torso]
    scale = next((v for v in candidates if np.isfinite(v) and v >= shoulder_safe_px), None)
    if scale is None:
        scale = next((v for v in candidates if np.isfinite(v) and v > 1e-6), 1.0)
    kp2 /= max(float(scale), 1e-6)

    v = kp2[:, ls, :2] - kp2[:, rs, :2]
    ang = np.arctan2(v[:, 1], v[:, 0] + 1e-8)
    for t in range(kp2.shape[0]):
        ca = np.cos(-ang[t])
        sa = np.sin(-ang[t])
        x0 = kp2[t, :, 0].copy()
        y0 = kp2[t, :, 1].copy()
        kp2[t, :, 0] = ca * x0 - sa * y0
        kp2[t, :, 1] = sa * x0 + ca * y0
    return kp2


def sample_features(
    sample: Dict[str, Any],
    mapping: Dict[str, int],
    preprocess_variant: str,
    shoulder_safe_px: float,
) -> np.ndarray:
    feat, _ = sample_features_and_kp(sample, mapping, preprocess_variant, shoulder_safe_px)
    return feat


def sample_features_and_kp(
    sample: Dict[str, Any],
    mapping: Dict[str, int],
    preprocess_variant: str,
    shoulder_safe_px: float,
) -> Tuple[np.ndarray, np.ndarray]:
    kp = np.asarray(sample["keypoints"], dtype=np.float32)
    conf = sample.get("conf")
    if conf is not None:
        conf = np.asarray(conf, dtype=np.float32)
    if preprocess_variant == "alt_scale":
        proc = preprocess_alt_scale(kp[:, :, :2], conf, mapping, shoulder_safe_px=shoulder_safe_px)
    else:
        proc = preprocess_current(kp[:, :, :2], conf, mapping)
    feat = extract_features(proc, mapping=mapping, use_3d_if_available=False)
    return feat, proc


def feature_stats(values: np.ndarray, name: str, bounds: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    out = {
        "feature": name,
        "count": int(arr.size),
        "nan_count": int(np.isnan(arr).sum()),
        "inf_count": int(np.isinf(arr).sum()),
    }
    if finite.size == 0:
        for k in ("min", "p1", "p5", "median", "p95", "p99", "max", "mean", "std"):
            out[k] = np.nan
        out["extreme_value_pct"] = np.nan
        out["near_constant"] = True
        return out
    qs = np.percentile(finite, [1, 5, 50, 95, 99])
    out.update(
        {
            "min": float(np.min(finite)),
            "p1": float(qs[0]),
            "p5": float(qs[1]),
            "median": float(qs[2]),
            "p95": float(qs[3]),
            "p99": float(qs[4]),
            "max": float(np.max(finite)),
            "mean": float(np.mean(finite)),
            "std": float(np.std(finite)),
            "near_constant": bool(np.nanstd(finite) < 1e-6),
        }
    )
    if bounds is None:
        lo, hi = qs[0], qs[4]
    else:
        lo, hi = bounds
    out["extreme_value_pct"] = float(np.mean((finite < lo) | (finite > hi))) if finite.size else np.nan
    return out


def run_feature_health(
    data_root: str,
    ages: Sequence[str],
    acts: Sequence[int],
    mapping: Dict[str, int],
    out_dir: Path,
    logger: ProgressLogger,
    shoulder_safe_px: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    logger.stage("Feature and normalization audit")
    by_group_rows: List[Dict[str, Any]] = []
    sample_rows: List[Dict[str, Any]] = []
    train_values: List[np.ndarray] = []
    all_values: List[np.ndarray] = []

    groups = [(age, act, split) for age in ages for act in acts for split in ("train", "valid", "test")]
    stage_start = time.perf_counter()
    for gi, (age, act, split) in enumerate(groups, start=1):
        rows = prepare_rows(data_root, age, act, split)
        feats_group: List[np.ndarray] = []
        for sample in rows:
            sid = str(sample["id"])
            feat = sample_features(sample, mapping, "current", shoulder_safe_px=shoulder_safe_px)
            feats_group.append(feat)
            f_abs = np.abs(feat)
            sample_rows.append(
                {
                    "sample_id": sid,
                    "split": split,
                    "age": age,
                    "action": int(act),
                    "label": int(sample.get("label_index", -1)),
                    "max_abs_feature": float(np.nanmax(f_abs)),
                    "p99_abs_feature": float(np.nanpercentile(f_abs, 99)),
                    "max_P": float(np.nanmax(feat[:, 11:15])),
                    "max_beta": float(np.nanmax(feat[:, 19:23])),
                    "max_gamma": float(np.nanmax(feat[:, 23:27])),
                    "nan_count": int(np.isnan(feat).sum()),
                    "inf_count": int(np.isinf(feat).sum()),
                    "near_zero_frame_pct": float(np.mean(np.nanmax(np.abs(feat), axis=1) < 1e-8)),
                }
            )
        if feats_group:
            arr = np.concatenate(feats_group, axis=0)
            all_values.append(arr)
            if split == "train":
                train_values.append(arr)
            for d, fname in enumerate(FEATURE_NAMES):
                stat = feature_stats(arr[:, d], fname)
                stat.update({"age": age, "action": int(act), "split": split, "dimension": d})
                by_group_rows.append(stat)
        logger.progress("Feature audit groups", gi, len(groups), stage_start)

    train_arr = np.concatenate(train_values, axis=0) if train_values else np.zeros((0, len(FEATURE_NAMES)))
    all_arr = np.concatenate(all_values, axis=0) if all_values else np.zeros((0, len(FEATURE_NAMES)))
    train_bounds = []
    for d in range(len(FEATURE_NAMES)):
        finite = train_arr[:, d][np.isfinite(train_arr[:, d])]
        if finite.size:
            train_bounds.append((float(np.percentile(finite, 1)), float(np.percentile(finite, 99))))
        else:
            train_bounds.append((np.nan, np.nan))

    dim_rows = []
    for d, fname in enumerate(FEATURE_NAMES):
        stat = feature_stats(all_arr[:, d], fname, bounds=train_bounds[d])
        stat.update({"dimension": d, "train_p1_bound": train_bounds[d][0], "train_p99_bound": train_bounds[d][1]})
        dim_rows.append(stat)
    dim_df = pd.DataFrame(dim_rows)
    group_df = pd.DataFrame(by_group_rows)
    sample_df = pd.DataFrame(sample_rows)
    dim_df.to_csv(out_dir / "feature_health_by_dimension.csv", index=False)
    group_df.to_csv(out_dir / "feature_health_by_action_age.csv", index=False)
    sample_df.sort_values(["max_abs_feature"], ascending=False).head(500).to_csv(out_dir / "feature_outlier_samples.csv", index=False)
    write_feature_summary(out_dir, dim_df, group_df, sample_df)
    logger.log("feature health outputs written")
    return dim_df, group_df, sample_df


def write_feature_summary(out_dir: Path, dim_df: pd.DataFrame, group_df: pd.DataFrame, sample_df: pd.DataFrame) -> None:
    top_extreme = dim_df.sort_values("extreme_value_pct", ascending=False).head(8)
    top_max = dim_df.sort_values("max", ascending=False).head(8)
    const = dim_df[dim_df["near_constant"] == True]

    def simple_markdown_table(df: pd.DataFrame) -> str:
        if df.empty:
            return "_No rows._"
        cols = list(df.columns)
        lines = [
            "| " + " | ".join(cols) + " |",
            "| " + " | ".join(["---"] * len(cols)) + " |",
        ]
        for _, row in df.iterrows():
            vals = []
            for col in cols:
                val = row[col]
                if isinstance(val, (float, np.floating)):
                    vals.append(f"{val:.6g}")
                else:
                    vals.append(str(val))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)

    lines = [
        "# Feature Health Summary",
        "",
        "## Main Findings",
        "",
        f"- Audited feature dimensions: `{len(dim_df)}`.",
        f"- Samples with feature rows audited: `{sample_df['sample_id'].nunique() if not sample_df.empty else 0}`.",
        f"- Near-constant features: `{', '.join(const['feature'].tolist()) if not const.empty else 'none'}`.",
        "",
        "## Highest Extreme-Value Rates",
        "",
        simple_markdown_table(top_extreme[["feature", "extreme_value_pct", "min", "p1", "median", "p99", "max"]]),
        "",
        "## Largest Max Values",
        "",
        simple_markdown_table(top_max[["feature", "max", "p99", "median", "std"]]),
        "",
        "## Interpretation Notes",
        "",
        "- `P_*` features are normalized by shoulder width and are expected to be sensitive to small/collapsed shoulder width.",
        "- `beta_*` features are discrete in the current 2D adaptation; near-constant beta dimensions should not be treated as strong clinical signal.",
    ]
    (out_dir / "feature_health_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_error_type(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["is_altered"] = out["ground_truth_label"].astype(int).eq(0)
    out["pred_altered"] = out["predicted_binary_label"].eq("altered")
    conditions = [
        out["is_altered"] & out["pred_altered"],
        out["is_altered"] & ~out["pred_altered"],
        ~out["is_altered"] & out["pred_altered"],
        ~out["is_altered"] & ~out["pred_altered"],
    ]
    labels = ["TP_altered", "FN_altered", "FP_altered", "TN_adequate"]
    out["error_type"] = np.select(conditions, labels, default="unknown")
    return out


def aggregate_qc_vs_error(
    clinical_dir: Path,
    pose_df: pd.DataFrame,
    feature_sample_df: pd.DataFrame,
    out_dir: Path,
) -> pd.DataFrame:
    pred = pd.read_csv(clinical_dir / "per_sample_predictions.csv")
    tech = pd.read_csv(clinical_dir / "per_sample_predictions_with_technical_appendix.csv")
    pred = add_error_type(pred)
    merged = pred.merge(pose_df, left_on=["sample_id", "split"], right_on=["sample_id", "split"], how="left")
    merged = merged.merge(
        tech[["sample_id", "split", "avg_med", "alignment_distance"]],
        on=["sample_id", "split"],
        how="left",
    )
    merged = merged.merge(
        feature_sample_df[["sample_id", "split", "max_abs_feature", "p99_abs_feature", "max_P", "nan_count", "inf_count"]],
        on=["sample_id", "split"],
        how="left",
    )
    rows = []
    for error_type, g in merged.groupby("error_type"):
        row = {
            "error_type": error_type,
            "n": int(len(g)),
            "pose_qc_flag_rate": safe_float(g["pose_qc_flag"].mean()),
            "missing_keypoint_pct_mean": safe_float(g["missing_keypoint_pct"].mean()),
            "low_confidence_keypoint_pct_mean": safe_float(g["low_confidence_keypoint_pct"].mean()),
            "shoulder_width_below_safe_pct_mean": safe_float(g["shoulder_width_below_safe_pct"].mean()),
            "mean_temporal_jitter_mean": safe_float(g["mean_temporal_jitter"].mean()),
            "max_temporal_jump_p95": safe_float(g["max_temporal_jump"].quantile(0.95)),
            "invalid_or_collapsed_pose_pct_mean": safe_float(g["invalid_or_collapsed_pose_pct"].mean()),
            "avg_med_p95": safe_float(g["avg_med"].quantile(0.95)),
            "max_P_p95": safe_float(g["max_P"].quantile(0.95)),
        }
        rows.append(row)
    qc = pd.DataFrame(rows)
    qc.to_csv(out_dir / "pose_qc_vs_error.csv", index=False)
    merged.to_csv(out_dir / "error_tracing_fp_fn.csv", index=False)
    return qc


def threshold_candidates(scores: np.ndarray) -> np.ndarray:
    finite = np.sort(np.unique(scores[np.isfinite(scores)]))
    if finite.size == 0:
        return np.asarray([0.0])
    if finite.size == 1:
        return np.asarray([finite[0]])
    return np.concatenate(([finite[0] - 1e-12], (finite[:-1] + finite[1:]) / 2.0, [finite[-1] + 1e-12]))


def binary_metrics_for_score(df: pd.DataFrame, score_col: str, threshold: float) -> Dict[str, float]:
    y = df["ground_truth_label"].astype(int).eq(0).to_numpy()
    pred = df[score_col].astype(float).to_numpy() < threshold
    tp = int(np.sum(y & pred))
    tn = int(np.sum(~y & ~pred))
    fp = int(np.sum(~y & pred))
    fn = int(np.sum(y & ~pred))
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "sensitivity": safe_float(sens),
        "specificity": safe_float(spec),
        "balanced_accuracy": safe_float(np.nanmean([sens, spec])),
    }


def best_threshold_for_score(df: pd.DataFrame, score_col: str) -> Dict[str, float]:
    best = {"threshold": float(np.nanmedian(df[score_col])), "balanced_accuracy": -np.inf}
    for threshold in threshold_candidates(df[score_col].astype(float).to_numpy()):
        m = binary_metrics_for_score(df, score_col, float(threshold))
        if np.isfinite(m["balanced_accuracy"]) and m["balanced_accuracy"] > best["balanced_accuracy"]:
            best = {"threshold": float(threshold), **m}
    return best


def add_score_variants(df: pd.DataFrame, alpha: float = 1.0) -> pd.DataFrame:
    out = df.copy()
    out["score_current"] = out["raw_score"].astype(float)
    out["score_neg_avg_med"] = -out["avg_med"].astype(float)
    out["score_neg_alignment_distance"] = -out["alignment_distance"].astype(float)
    out["score_base_no_qt_exp_neg_avg_med"] = np.exp(-np.clip(out["avg_med"].astype(float), 0, 700))
    out["score_base_no_qt_exp_neg_alpha_avg_med"] = np.exp(-alpha * np.clip(out["avg_med"].astype(float), 0, 700))
    out["score_paper_t1_cheating_case"] = 0.0
    return out


def metrics_for_variant(
    df: pd.DataFrame,
    score_col: str,
    threshold: Optional[float] = None,
) -> Dict[str, float]:
    y = df["ground_truth_label"].astype(float)
    score = df[score_col].astype(float)
    spearman = safe_float(y.corr(score, method="spearman")) if len(df) > 1 else np.nan
    if threshold is None:
        threshold_info = best_threshold_for_score(df, score_col)
    else:
        threshold_info = {"threshold": float(threshold), **binary_metrics_for_score(df, score_col, float(threshold))}
    y_bin = df["ground_truth_label"].astype(int).eq(0).astype(int).to_numpy()
    altered_score = -score.to_numpy()
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        auroc = float(roc_auc_score(y_bin, altered_score)) if len(np.unique(y_bin)) == 2 else np.nan
        auprc = float(average_precision_score(y_bin, altered_score)) if len(np.unique(y_bin)) == 2 else np.nan
    except Exception:
        auroc = np.nan
        auprc = np.nan
    vals = score.to_numpy()
    return {
        "n": int(len(df)),
        "spearman": spearman,
        "auroc": auroc,
        "auprc": auprc,
        **threshold_info,
        "score_min": safe_float(np.nanmin(vals)),
        "score_p1": safe_float(np.nanpercentile(vals, 1)),
        "score_p5": safe_float(np.nanpercentile(vals, 5)),
        "score_median": safe_float(np.nanmedian(vals)),
        "score_p95": safe_float(np.nanpercentile(vals, 95)),
        "score_p99": safe_float(np.nanpercentile(vals, 99)),
        "score_max": safe_float(np.nanmax(vals)),
        "score_near_zero_pct": safe_float(np.mean(np.abs(vals) < 1e-8)),
    }


def load_clinical_run_config(clinical_dir: Path) -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "r": 10,
        "min_len": 16,
        "alpha": 1.0,
        "topk": 3,
        "max_quality_subset": 40,
        "medoid_max_time_len": 96,
        "dba_len": 96,
        "dba_iter": 5,
        "score_max_time_len": 96,
        "progress_every": 100,
    }
    cfg_path = clinical_dir / "run_config.json"
    if cfg_path.exists():
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
        defaults.update(loaded)
    return defaults


def fit_feature_transform_params(train_feats: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    if not train_feats:
        zeros = np.zeros((len(FEATURE_NAMES),), dtype=np.float32)
        ones = np.ones((len(FEATURE_NAMES),), dtype=np.float32)
        return {"lower": zeros, "upper": ones, "median": zeros, "iqr": ones}
    arr = np.concatenate([np.asarray(v, dtype=np.float32) for v in train_feats.values() if len(v)], axis=0)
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
    return {"lower": lower, "upper": upper, "median": median, "iqr": iqr}


def transform_feature_sequence(seq: np.ndarray, variant: str, params: Dict[str, np.ndarray]) -> np.ndarray:
    x = np.asarray(seq, dtype=np.float32)
    if x.size == 0 or variant == "current":
        return x
    lower = params["lower"]
    upper = params["upper"]
    median = params["median"]
    iqr = params["iqr"]
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    x = np.where(np.isfinite(x), x, median)

    if variant == "drop_extreme_frames":
        ok = np.isfinite(x).all(axis=1) & np.all((x >= lower) & (x <= upper), axis=1)
        if int(ok.sum()) >= 2:
            x = x[ok]
        else:
            x = np.clip(x, lower, upper)
        return x.astype(np.float32)

    if variant in {"clip_p1_p99", "clip_robust_iqr"}:
        x = np.clip(x, lower, upper)
    if variant in {"robust_iqr", "clip_robust_iqr"}:
        x = (x - median) / iqr
    return x.astype(np.float32)


def transform_feature_dict(
    feats: Dict[str, np.ndarray],
    variant: str,
    params: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    return {sid: transform_feature_sequence(seq, variant, params) for sid, seq in feats.items()}


def transform_template_bank(
    template_bank: Dict[str, Dict[str, Any]],
    variant: str,
    params: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for name, bank in template_bank.items():
        new_bank = dict(bank)
        new_bank["templates_feat"] = [transform_feature_sequence(t, variant, params) for t in bank["templates_feat"]]
        out[name] = new_bank
    return out


def extract_feature_dict_logged(
    rows: List[Dict[str, Any]],
    mapping: Dict[str, int],
    preprocess_variant: str,
    shoulder_safe_px: float,
    logger: ProgressLogger,
    label: str,
    progress_every: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    feats: Dict[str, np.ndarray] = {}
    kps: Dict[str, np.ndarray] = {}
    total = len(rows)
    stage_start = time.perf_counter()
    logger.log(f"{label}: extracting `{preprocess_variant}` features for {total} samples")
    for idx, row in enumerate(rows, start=1):
        sid = str(row["id"])
        feat, kp_proc = sample_features_and_kp(row, mapping, preprocess_variant, shoulder_safe_px)
        feats[sid] = feat
        kps[sid] = kp_proc
        if idx == 1 or idx == total or (progress_every > 0 and idx % progress_every == 0):
            logger.progress(label, idx, total, stage_start)
    return feats, kps


def summarize_ablation_raw(
    valid_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    score_col: str = "raw_score",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    key_cols = ["feature_variant", "method", "template_strategy", "anomaly_aware_on_off"]
    valid_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    for key, vg in valid_raw.groupby(key_cols, dropna=False):
        key_dict = dict(zip(key_cols, key))
        threshold_info = best_threshold_for_score(vg, score_col)
        threshold = float(threshold_info["threshold"])
        valid_rows.append(
            {
                **key_dict,
                "scope": "global",
                "action": "",
                **metrics_for_variant(vg, score_col, threshold=threshold),
                "validation_threshold": threshold,
            }
        )
        tg = test_raw
        for col, value in key_dict.items():
            tg = tg[tg[col] == value]
        if not tg.empty:
            test_rows.append(
                {
                    **key_dict,
                    "scope": "global",
                    "action": "",
                    **metrics_for_variant(tg, score_col, threshold=threshold),
                    "validation_threshold": threshold,
                }
            )
            for action, ag in tg.groupby("action"):
                test_rows.append(
                    {
                        **key_dict,
                        "scope": "test_action",
                        "action": int(action),
                        **metrics_for_variant(ag, score_col, threshold=threshold),
                        "validation_threshold": threshold,
                    }
                )
        for action, ag in vg.groupby("action"):
            valid_rows.append(
                {
                    **key_dict,
                    "scope": "validation_action",
                    "action": int(action),
                    **metrics_for_variant(ag, score_col, threshold=threshold),
                    "validation_threshold": threshold,
                }
            )
    return pd.DataFrame(valid_rows), pd.DataFrame(test_rows)


def add_qaqa_no_qt_and_paper_t1_controls(df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    if df.empty or "anomaly_aware_on_off" not in df or "avg_med" not in df:
        return df

    out = df.copy()
    qaqa_off = out["method"].eq("qaqa") & out["anomaly_aware_on_off"].eq("off")
    off_rows = out[qaqa_off].copy()
    out.loc[qaqa_off, "anomaly_aware_on_off"] = "current_pipeline_t0p2"
    if off_rows.empty:
        return out

    avg_med = np.clip(off_rows["avg_med"].astype(float), 0, 700)

    base = off_rows.copy()
    base["anomaly_aware_on_off"] = "base_no_qt"
    base["raw_score"] = np.exp(-alpha * avg_med)
    if "raw_score_qaqa" in base:
        base["raw_score_qaqa"] = base["raw_score"]
    base["anomaly_t"] = np.nan
    base["anomaly_ratio"] = np.nan
    base["outliers_template"] = 0
    base["outliers_sample"] = 0
    base["eps_template"] = np.nan
    base["eps_sample"] = np.nan

    paper_t1 = off_rows.copy()
    paper_t1["anomaly_aware_on_off"] = "paper_t1_cheating_case"
    paper_t1["raw_score"] = 0.0
    if "raw_score_qaqa" in paper_t1:
        paper_t1["raw_score_qaqa"] = 0.0
    paper_t1["anomaly_t"] = 1.0
    paper_t1["anomaly_ratio"] = 0.0
    paper_t1["outliers_template"] = 0
    paper_t1["outliers_sample"] = 0
    paper_t1["eps_template"] = np.nan
    paper_t1["eps_sample"] = np.nan

    return pd.concat([out, base, paper_t1], ignore_index=True)


def run_feature_transform_ablation(
    data_root: str,
    clinical_dir: Path,
    ages: Sequence[str],
    acts: Sequence[int],
    mapping: Dict[str, int],
    out_dir: Path,
    logger: ProgressLogger,
    shoulder_safe_px: float,
    variants: Sequence[str],
    include_anomaly: bool,
    progress_every: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.stage("Experimental feature-transform ablation")
    clinical_cfg = load_clinical_run_config(clinical_dir)
    selected = json.loads((clinical_dir / "selection_rule.json").read_text(encoding="utf-8"))
    method = str(selected.get("method", "qaqa"))
    selected_template = str(selected.get("template_strategy", "dba_k1"))
    valid_parts: List[pd.DataFrame] = []
    test_parts: List[pd.DataFrame] = []
    total_groups = len(ages) * len(acts)
    done_groups = 0
    stage_start = time.perf_counter()

    normalized_variants = [v.strip() for v in variants if v.strip()]
    valid_variants = {"current", "clip_p1_p99", "robust_iqr", "clip_robust_iqr", "drop_extreme_frames", "alt_scale"}
    for variant in normalized_variants:
        if variant not in valid_variants:
            raise ValueError(f"Unsupported feature ablation variant: {variant}")

    for age in ages:
        for act in acts:
            logger.log(f"feature ablation group {age}/{act}")
            train_rows = prepare_rows(data_root, age, act, "train")
            valid_rows = prepare_rows(data_root, age, act, "valid")
            test_rows = prepare_rows(data_root, age, act, "test")
            if not train_rows or not valid_rows or not test_rows:
                done_groups += 1
                logger.progress("Feature ablation groups", done_groups, total_groups, stage_start)
                continue

            train_feats, train_kps = extract_feature_dict_logged(
                train_rows, mapping, "current", shoulder_safe_px, logger, f"{age}/{act}/train current", progress_every
            )
            valid_feats, valid_kps = extract_feature_dict_logged(
                valid_rows, mapping, "current", shoulder_safe_px, logger, f"{age}/{act}/valid current", progress_every
            )
            test_feats, test_kps = extract_feature_dict_logged(
                test_rows, mapping, "current", shoulder_safe_px, logger, f"{age}/{act}/test current", progress_every
            )
            params = fit_feature_transform_params(train_feats)
            current_bank = build_template_bank(
                train_rows,
                train_feats,
                train_kps,
                max_quality_subset=int(clinical_cfg["max_quality_subset"]),
                medoid_max_time_len=int(clinical_cfg["medoid_max_time_len"]),
                dba_len=int(clinical_cfg["dba_len"]),
                dba_iter=int(clinical_cfg["dba_iter"]),
                topk=int(clinical_cfg["topk"]),
            )
            if not current_bank:
                done_groups += 1
                logger.progress("Feature ablation groups", done_groups, total_groups, stage_start)
                continue

            for variant in normalized_variants:
                logger.log(f"feature ablation {age}/{act}: variant `{variant}`")
                if variant == "alt_scale":
                    v_train_feats, v_train_kps = extract_feature_dict_logged(
                        train_rows,
                        mapping,
                        "alt_scale",
                        shoulder_safe_px,
                        logger,
                        f"{age}/{act}/train alt_scale",
                        progress_every,
                    )
                    v_valid_feats, v_valid_kps = extract_feature_dict_logged(
                        valid_rows,
                        mapping,
                        "alt_scale",
                        shoulder_safe_px,
                        logger,
                        f"{age}/{act}/valid alt_scale",
                        progress_every,
                    )
                    v_test_feats, v_test_kps = extract_feature_dict_logged(
                        test_rows,
                        mapping,
                        "alt_scale",
                        shoulder_safe_px,
                        logger,
                        f"{age}/{act}/test alt_scale",
                        progress_every,
                    )
                    bank = build_template_bank(
                        train_rows,
                        v_train_feats,
                        v_train_kps,
                        max_quality_subset=int(clinical_cfg["max_quality_subset"]),
                        medoid_max_time_len=int(clinical_cfg["medoid_max_time_len"]),
                        dba_len=int(clinical_cfg["dba_len"]),
                        dba_iter=int(clinical_cfg["dba_iter"]),
                        topk=int(clinical_cfg["topk"]),
                    )
                else:
                    v_valid_feats = transform_feature_dict(valid_feats, variant, params)
                    v_test_feats = transform_feature_dict(test_feats, variant, params)
                    v_valid_kps = valid_kps
                    v_test_kps = test_kps
                    bank = transform_template_bank(current_bank, variant, params)
                if not bank:
                    continue
                template_configs = [selected_template] if selected_template in bank else [next(iter(bank.keys()))]
                include_anom = bool(include_anomaly and method == "qaqa")
                v_valid = evaluate_split(
                    valid_rows,
                    v_valid_feats,
                    v_valid_kps,
                    bank,
                    mapping,
                    age,
                    act,
                    "valid",
                    methods=[method],
                    template_configs=template_configs,
                    include_anomaly_ablation=include_anom,
                    r=int(clinical_cfg["r"]),
                    min_len=int(clinical_cfg["min_len"]),
                    alpha=float(clinical_cfg["alpha"]),
                    score_max_time_len=int(clinical_cfg["score_max_time_len"]),
                    logger=logger,
                    progress_label=f"{age}/{act}/{variant}/valid",
                    progress_every=progress_every,
                )
                v_test = evaluate_split(
                    test_rows,
                    v_test_feats,
                    v_test_kps,
                    bank,
                    mapping,
                    age,
                    act,
                    "test",
                    methods=[method],
                    template_configs=template_configs,
                    include_anomaly_ablation=include_anom,
                    r=int(clinical_cfg["r"]),
                    min_len=int(clinical_cfg["min_len"]),
                    alpha=float(clinical_cfg["alpha"]),
                    score_max_time_len=int(clinical_cfg["score_max_time_len"]),
                    logger=logger,
                    progress_label=f"{age}/{act}/{variant}/test",
                    progress_every=progress_every,
                )
                if not v_valid.empty:
                    v_valid = add_qaqa_no_qt_and_paper_t1_controls(v_valid, alpha=float(clinical_cfg["alpha"]))
                    v_valid.insert(0, "feature_variant", variant)
                    valid_parts.append(v_valid)
                if not v_test.empty:
                    v_test = add_qaqa_no_qt_and_paper_t1_controls(v_test, alpha=float(clinical_cfg["alpha"]))
                    v_test.insert(0, "feature_variant", variant)
                    test_parts.append(v_test)

            done_groups += 1
            logger.progress("Feature ablation groups", done_groups, total_groups, stage_start)

    valid_raw = pd.concat(valid_parts, ignore_index=True) if valid_parts else pd.DataFrame()
    test_raw = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame()
    valid_raw.to_csv(out_dir / "feature_ablation_predictions_validation_raw.csv", index=False)
    test_raw.to_csv(out_dir / "feature_ablation_predictions_test_raw.csv", index=False)
    if valid_raw.empty or test_raw.empty:
        empty = pd.DataFrame()
        empty.to_csv(out_dir / "feature_ablation_validation.csv", index=False)
        empty.to_csv(out_dir / "feature_ablation_test.csv", index=False)
        return empty, empty
    valid_metrics, test_metrics = summarize_ablation_raw(valid_raw, test_raw)
    valid_metrics.to_csv(out_dir / "feature_ablation_validation.csv", index=False)
    test_metrics.to_csv(out_dir / "feature_ablation_test.csv", index=False)
    return valid_metrics, test_metrics


def run_scoring_ablation_from_clinical(
    clinical_dir: Path,
    out_dir: Path,
    logger: ProgressLogger,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.stage("Scoring and anomaly-aware ablation from clinical outputs")
    valid = pd.read_csv(clinical_dir / "validation_predictions_raw.csv")
    test = pd.read_csv(clinical_dir / "per_sample_predictions_with_technical_appendix.csv")
    sel = json.loads((clinical_dir / "selection_rule.json").read_text(encoding="utf-8"))
    vm = pd.read_csv(clinical_dir / "validation_model_comparison.csv")
    selrow = vm[
        (vm["method"] == sel["method"])
        & (vm["template_strategy"] == sel["template_strategy"])
        & (vm["anomaly_aware_on_off"] == sel["anomaly_aware_on_off"])
    ].iloc[0]
    alpha = 1.0
    vsel = valid[
        (valid["method"] == sel["method"])
        & (valid["template_strategy"] == sel["template_strategy"])
        & (valid["anomaly_aware_on_off"] == sel["anomaly_aware_on_off"])
    ].copy()
    vsel = add_score_variants(vsel, alpha=alpha)
    test = add_score_variants(test.copy(), alpha=alpha)
    variants = [
        ("current_selected_pipeline", "score_current"),
        ("neg_avg_med_distance", "score_neg_avg_med"),
        ("neg_alignment_distance", "score_neg_alignment_distance"),
        ("base_no_qt_exp_neg_avg_med", "score_base_no_qt_exp_neg_avg_med"),
        ("base_no_qt_exp_neg_alpha_avg_med", "score_base_no_qt_exp_neg_alpha_avg_med"),
        ("paper_t1_cheating_case", "score_paper_t1_cheating_case"),
    ]
    valid_rows = []
    test_rows = []
    thresholds: Dict[str, float] = {}
    for name, col in variants:
        vmx = metrics_for_variant(vsel, col)
        thresholds[name] = vmx["threshold"]
        vmx.update({"feature_variant": "current", "score_variant": name, "score_column": col})
        valid_rows.append(vmx)
        tmx = metrics_for_variant(test, col, threshold=thresholds[name])
        tmx.update({"feature_variant": "current", "score_variant": name, "score_column": col, "validation_threshold": thresholds[name]})
        test_rows.append(tmx)
        for action, gv in vsel.groupby("action"):
            va = metrics_for_variant(gv, col)
            va.update({"feature_variant": "current", "score_variant": name, "score_column": col, "action": int(action), "scope": "validation_action"})
            valid_rows.append(va)
        for action, gt in test.groupby("action"):
            ta = metrics_for_variant(gt, col, threshold=thresholds[name])
            ta.update({"feature_variant": "current", "score_variant": name, "score_column": col, "action": int(action), "scope": "test_action", "validation_threshold": thresholds[name]})
            test_rows.append(ta)

    valid_df = pd.DataFrame(valid_rows)
    test_df = pd.DataFrame(test_rows)
    valid_df.to_csv(out_dir / "scoring_ablation_validation.csv", index=False)
    test_df.to_csv(out_dir / "scoring_ablation_test.csv", index=False)
    return valid_df, test_df


def run_anomaly_diagnostics(
    clinical_dir: Path,
    pose_df: pd.DataFrame,
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    valid = pd.read_csv(clinical_dir / "validation_predictions_raw.csv")
    v_on = valid[(valid["method"] == "qaqa") & (valid["anomaly_aware_on_off"] == "on")].copy()
    pose_key = pose_df[["sample_id", "split", "pose_qc_flag", "missing_keypoint_pct", "mean_temporal_jitter", "shoulder_width_below_safe_pct"]]
    v_on = v_on.merge(pose_key, on=["sample_id", "split"], how="left")
    rows = []
    for keys, g in v_on.groupby(["template_strategy", "action", "age_group"], dropna=False):
        tpl, action, age = keys
        row = {
            "template_strategy": tpl,
            "action": int(action),
            "age_group": age,
            "n": int(len(g)),
            "pose_qc_flag_rate": safe_float(g["pose_qc_flag"].mean()),
            "mean_missing_keypoint_pct": safe_float(g["missing_keypoint_pct"].mean()),
            "mean_temporal_jitter": safe_float(g["mean_temporal_jitter"].mean()),
            "mean_shoulder_width_below_safe_pct": safe_float(g["shoulder_width_below_safe_pct"].mean()),
        }
        for tval in (0.1, 0.15, 0.2, 1.0):
            row[f"t_{tval}_pct"] = safe_float(np.mean(np.isclose(g["anomaly_t"], tval)))
        rows.append(row)
    tdist = pd.DataFrame(rows)
    tdist.to_csv(out_dir / "t_distribution_by_action_age.csv", index=False)

    vm = pd.read_csv(clinical_dir / "validation_model_comparison.csv")
    q = vm[vm["method"] == "qaqa"].copy()
    diag_rows = []
    for tpl, g in q.groupby("template_strategy"):
        off = g[g["anomaly_aware_on_off"] == "off"]
        on = g[g["anomaly_aware_on_off"] == "on"]
        if off.empty or on.empty:
            continue
        off = off.iloc[0]
        on = on.iloc[0]
        diag_rows.append(
            {
                "template_strategy": tpl,
                "spearman_current_pipeline_t0p2": off["spearman_raw"],
                "spearman_on": on["spearman_raw"],
                "delta_spearman_on_minus_current_pipeline_t0p2": on["spearman_raw"] - off["spearman_raw"],
                "balanced_accuracy_current_pipeline_t0p2": off["balanced_accuracy"],
                "balanced_accuracy_on": on["balanced_accuracy"],
                "delta_balanced_accuracy_on_minus_current_pipeline_t0p2": on["balanced_accuracy"] - off["balanced_accuracy"],
                "auroc_current_pipeline_t0p2": off["auroc"],
                "auroc_on": on["auroc"],
                "delta_auroc_on_minus_current_pipeline_t0p2": on["auroc"] - off["auroc"],
                "note": "Clinical run `off` inherits the current pipeline t=0.2 fallback; it is not a true no-anomaly baseline.",
            }
        )
    diag = pd.DataFrame(diag_rows)
    diag.to_csv(out_dir / "anomaly_ablation_diagnostics.csv", index=False)
    return diag, tdist


def write_diagnostic_summary(
    out_dir: Path,
    pose_df: pd.DataFrame,
    pose_qc_vs_error: pd.DataFrame,
    feat_dim: pd.DataFrame,
    scoring_valid: pd.DataFrame,
    scoring_test: pd.DataFrame,
    anomaly_diag: pd.DataFrame,
    tdist: pd.DataFrame,
    clinical_dir: Path,
    feature_valid: Optional[pd.DataFrame] = None,
    feature_test: Optional[pd.DataFrame] = None,
) -> None:
    pred = add_error_type(pd.read_csv(clinical_dir / "per_sample_predictions.csv"))
    global_pose_flag = safe_float(pose_df["pose_qc_flag"].mean())
    test_pose = pose_df[pose_df["split"] == "test"]
    by_age_pose = test_pose.groupby("age")["pose_qc_flag"].mean().sort_values(ascending=False)
    by_action_pose = test_pose.groupby("action")["pose_qc_flag"].mean().sort_values(ascending=False)
    p_features = feat_dim[feat_dim["feature"].str.startswith("P_")].sort_values("max", ascending=False)
    best_score = scoring_test[scoring_test.get("scope", "").fillna("global") != "test_action"] if "scope" in scoring_test else scoring_test
    if not best_score.empty:
        best_score = best_score.sort_values("balanced_accuracy", ascending=False).iloc[0]
    lines = [
        "# Pose, Feature, Scoring, and Anomaly Diagnostic Summary",
        "",
        "## Scope",
        "",
        f"- Clinical run inspected: `{clinical_dir}`.",
        "- This diagnostic does not replace the main DTW-DIANA pipeline and does not modify core QAQA/DTW/anomaly code.",
        "",
        "## Methodological Note: QAQA `t` Semantics",
        "",
        "- In the QAQA paper, `t=1` is a special cheating/no-scoring case, not a no-anomaly setting.",
        "- The paper scoring rule sends the frame score to 0 when `t=1`; this runner keeps that only as `paper_t1_cheating_case`.",
        "- A true no-anomaly diagnostic baseline is reported as `base_no_qt`, which bypasses the q/t gate and uses the base similarity before anomaly-aware penalization.",
        "- The original clinical pipeline's `off` behavior is labeled here as `current_pipeline_t0p2` because it inherits the existing fixed `t=0.2` fallback.",
        "",
        "## 1. Is the 2D pose clean enough?",
        "",
        f"- Overall sample-level pose QC flag rate: `{global_pose_flag:.3f}`.",
        f"- Worst test age groups by QC flag: `{by_age_pose.to_dict()}`.",
        f"- Worst test actions by QC flag: `{by_action_pose.to_dict()}`.",
        "- Interpret high QC flag rates as evidence that pose quality can contaminate feature distances and scores.",
        "",
        "## 2. Where is jitter, missing pose, or broken pose most visible?",
        "",
        "- See `pose_quality_summary_by_action_age.csv` and `pose_qc_vs_error.csv`.",
        "",
        "## 3. Is small shoulder width causing unstable normalization?",
        "",
        "- Shoulder-width risk is summarized by `shoulder_width_below_safe_pct` and `median/p1/min_shoulder_width`.",
        "- If FP/FN groups have higher `shoulder_width_below_safe_pct`, the current shoulder-width normalization is likely unstable.",
        "",
        "## 4. Do P_* outliers explain huge avg_med or compressed scores?",
        "",
        f"- P-feature max values: `{p_features[['feature', 'max', 'p99', 'extreme_value_pct']].to_dict(orient='records')}`.",
        "- Large P_* values are consistent with distance explosions because P_* are normalized by shoulder width.",
        "",
        "## 5. Does raw distance separate better than final score?",
        "",
        "- See `scoring_ablation_validation.csv` and `scoring_ablation_test.csv`.",
        "- `neg_avg_med_distance`, `base_no_qt_exp_neg_avg_med`, and `base_no_qt_exp_neg_alpha_avg_med` are diagnostic proxies for distance-based scoring without the current q/t frame gate.",
        "",
        "## 6. Is the current score compressing useful signal?",
        "",
        "- If `neg_avg_med` has similar Spearman/AUROC but broader score range, the final score is mostly a monotonic compression.",
        "- If it improves metrics, the q/t scoring rule is suppressing useful signal.",
        "",
        "## 7. Why might anomaly-aware fail?",
        "",
        "- See `anomaly_ablation_diagnostics.csv` and `t_distribution_by_action_age.csv`.",
        "- If t is concentrated at 0.1 and 1.0, DBSCAN/t is acting like a near-binary switch rather than a smooth quality adjustment.",
        "",
        "## 8. Does anomaly-aware improve after QC/features?",
        "",
        (
            "- Experimental feature-transform re-scoring was run; see `feature_ablation_validation.csv` and "
            "`feature_ablation_test.csv`."
            if feature_test is not None and not feature_test.empty
            else "- This run records anomaly/QC correlations. Re-run with `--run_feature_ablation true` for post-QC/robust-feature re-scoring."
        ),
        "",
        "## 9. What should be fixed first?",
        "",
        "- Prioritize the component whose diagnostic ablation improves validation metrics without using test for selection.",
        "- Likely candidates: score formulation, robust feature scaling/clipping, and per-action reporting/calibration.",
        "",
        "## 10. Minimum next change",
        "",
        "- Use this diagnostic to choose one small follow-up: score-only ablation, robust P_* clipping/scaling, or pose-QC exclusion sensitivity analysis.",
    ]
    if isinstance(best_score, pd.Series):
        lines.extend(
            [
                "",
                "## Best Test-Side Diagnostic Score Variant",
                "",
                f"- Variant: `{best_score.get('score_variant', '')}`.",
                f"- Balanced accuracy: `{best_score.get('balanced_accuracy', np.nan):.4f}`.",
                f"- Spearman: `{best_score.get('spearman', np.nan):.4f}`.",
                f"- AUROC: `{best_score.get('auroc', np.nan):.4f}`.",
            ]
        )
    if feature_test is not None and not feature_test.empty and "balanced_accuracy" in feature_test:
        global_feature = feature_test[feature_test["scope"].eq("global")] if "scope" in feature_test else feature_test
        if not global_feature.empty:
            best_feature = global_feature.sort_values("balanced_accuracy", ascending=False).iloc[0]
            lines.extend(
                [
                    "",
                    "## Best Feature-Transform Ablation",
                    "",
                    f"- Variant: `{best_feature.get('feature_variant', '')}`.",
                    f"- Anomaly-aware: `{best_feature.get('anomaly_aware_on_off', '')}`.",
                    f"- Balanced accuracy: `{best_feature.get('balanced_accuracy', np.nan):.4f}`.",
                    f"- Spearman: `{best_feature.get('spearman', np.nan):.4f}`.",
                    f"- AUROC: `{best_feature.get('auroc', np.nan):.4f}`.",
                    "- Treat this as diagnostic only; the variant must be chosen on validation before being promoted to the main pipeline.",
                ]
            )
    (out_dir / "diagnostic_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def detect_dataset_schema(data_root: Path, ages: Sequence[str], acts: Sequence[int]) -> Dict[str, Any]:
    probe = data_root / "evaluation" / ages[0] / str(acts[0]) / "train_data_joint.npy"
    if not probe.exists():
        raw_folder = data_root / "eval_raw" / ages[0] / str(acts[0]) / "train"
        files = sorted(raw_folder.glob("*.json"))
        if not files:
            raise FileNotFoundError(f"No dataset found under {data_root}")
        probe = files[0]
    return detect_schema(str(probe))


def main() -> None:
    parser = argparse.ArgumentParser("Pose/feature/anomaly diagnostic sprint for DTW-DIANA")
    parser.add_argument("--clinical_dir", type=str, default="results/clinical_eval_full_20260511_085012")
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--age", type=str, default="all")
    parser.add_argument("--acts", type=str, default="all")
    parser.add_argument("--out_base", type=str, default="results")
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--conf_thr", type=float, default=0.05)
    parser.add_argument("--low_conf_thr", type=float, default=0.20)
    parser.add_argument("--shoulder_safe_px", type=float, default=20.0)
    parser.add_argument("--extreme_jump_thr", type=float, default=3.0)
    parser.add_argument("--min_valid_ratio", type=float, default=0.40)
    parser.add_argument("--write_frame_rows", type=str, default="true")
    parser.add_argument("--run_feature_ablation", type=str, default="false")
    parser.add_argument(
        "--feature_ablation_variants",
        type=str,
        default="current,clip_p1_p99,robust_iqr,clip_robust_iqr,drop_extreme_frames,alt_scale",
    )
    parser.add_argument("--feature_ablation_anomaly", type=str, default="true")
    parser.add_argument("--progress_every", type=int, default=100)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else diagnostic_out_dir(args.out_base)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = ProgressLogger(out_dir, enabled=True)
    logger.stage("Diagnostic setup")
    logger.log(f"Output directory: {out_dir}")
    logger.log(f"Clinical directory: {args.clinical_dir}")
    write_frame_rows = str2bool(args.write_frame_rows)

    ages = parse_ages(args.age)
    acts = parse_acts(args.acts)
    schema = detect_dataset_schema(Path(args.data_root), ages, acts)
    mapping = build_joint_mapping(schema)
    (out_dir / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    pose_df, _ = run_pose_audit(
        data_root=args.data_root,
        ages=ages,
        acts=acts,
        mapping=mapping,
        out_dir=out_dir,
        logger=logger,
        conf_thr=args.conf_thr,
        low_conf_thr=args.low_conf_thr,
        shoulder_safe_px=args.shoulder_safe_px,
        extreme_jump_thr=args.extreme_jump_thr,
        min_valid_ratio=args.min_valid_ratio,
        write_frame_rows=write_frame_rows,
    )
    feat_dim, feat_group, feat_sample = run_feature_health(
        data_root=args.data_root,
        ages=ages,
        acts=acts,
        mapping=mapping,
        out_dir=out_dir,
        logger=logger,
        shoulder_safe_px=args.shoulder_safe_px,
    )
    pose_qc_vs_error = aggregate_qc_vs_error(Path(args.clinical_dir), pose_df, feat_sample, out_dir)
    scoring_valid, scoring_test = run_scoring_ablation_from_clinical(Path(args.clinical_dir), out_dir, logger)
    anomaly_diag, tdist = run_anomaly_diagnostics(Path(args.clinical_dir), pose_df, out_dir)
    feature_valid = pd.DataFrame()
    feature_test = pd.DataFrame()
    if str2bool(args.run_feature_ablation):
        variants = [v.strip() for v in args.feature_ablation_variants.split(",") if v.strip()]
        feature_valid, feature_test = run_feature_transform_ablation(
            data_root=args.data_root,
            clinical_dir=Path(args.clinical_dir),
            ages=ages,
            acts=acts,
            mapping=mapping,
            out_dir=out_dir,
            logger=logger,
            shoulder_safe_px=args.shoulder_safe_px,
            variants=variants,
            include_anomaly=str2bool(args.feature_ablation_anomaly),
            progress_every=args.progress_every,
        )
    write_diagnostic_summary(
        out_dir=out_dir,
        pose_df=pose_df,
        pose_qc_vs_error=pose_qc_vs_error,
        feat_dim=feat_dim,
        scoring_valid=scoring_valid,
        scoring_test=scoring_test,
        anomaly_diag=anomaly_diag,
        tdist=tdist,
        clinical_dir=Path(args.clinical_dir),
        feature_valid=feature_valid,
        feature_test=feature_test,
    )
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    logger.stage("Done")
    print(f"Diagnostic outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
