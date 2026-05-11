import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from sklearn.metrics import (
        average_precision_score,
        cohen_kappa_score,
        confusion_matrix,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )
except Exception:  # pragma: no cover
    average_precision_score = None
    cohen_kappa_score = None
    confusion_matrix = None
    precision_recall_curve = None
    roc_auc_score = None
    roc_curve = None


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from dhlab22.adapter import detect_schema, load_samples
from qaqa_core.anomaly import anomaly_stats_for_pair
from qaqa_core.dtw import acdtw, dtw_simple, qaqa
from qaqa_core.features import build_joint_mapping
from qaqa_core.scoring import compute_score
from qaqa_core.template_builder import build_dba_topk, cap_quality_subset, choose_medoid_topk_ids, temporal_resample
from run_qaqa_dhlab22 import joints_subset_for_acc, prepare_group_features


LABEL_NAME_FALLBACK = {
    0: "Bad",
    1: "Good",
    2: "Perfect",
}


def parse_ages(value: str) -> List[str]:
    return ["A", "B", "C"] if value == "all" else [v.strip() for v in value.split(",") if v.strip()]


def parse_acts(value: str) -> List[int]:
    return [1, 2, 3, 4] if value == "all" else [int(v.strip()) for v in value.split(",") if v.strip()]


def str2bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def timestamped_out_dir(base_dir: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(base_dir) / f"clinical_eval_{stamp}"


def safe_float(value: Any) -> float:
    try:
        out = float(value)
    except Exception:
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def format_duration(seconds: float) -> str:
    if not np.isfinite(seconds) or seconds < 0:
        return "unknown"
    seconds_i = int(round(seconds))
    hours, rem = divmod(seconds_i, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class ProgressLogger:
    def __init__(self, out_dir: Path, enabled: bool = True) -> None:
        self.out_dir = out_dir
        self.enabled = enabled
        self.started_at = time.perf_counter()
        self.log_path = out_dir / "progress.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("", encoding="utf-8")

    def _line(self, message: str) -> str:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        elapsed = format_duration(time.perf_counter() - self.started_at)
        return f"[{stamp}] [elapsed {elapsed}] {message}"

    def log(self, message: str) -> None:
        if not self.enabled:
            return
        line = self._line(message)
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def stage(self, message: str) -> None:
        self.log(f"=== {message} ===")

    def progress(self, label: str, done: int, total: int, stage_start: float) -> None:
        elapsed = time.perf_counter() - stage_start
        pct = (100.0 * done / total) if total else 100.0
        if done > 0 and total > done:
            eta = elapsed * (total - done) / done
            eta_text = format_duration(eta)
        else:
            eta_text = "00:00" if done >= total else "unknown"
        self.log(
            f"{label}: {done}/{total} ({pct:.1f}%) | "
            f"stage elapsed {format_duration(elapsed)} | ETA {eta_text}"
        )


def label_name(row: Dict[str, Any]) -> str:
    raw = row.get("label", "")
    if raw not in ("", None):
        return str(raw)
    return LABEL_NAME_FALLBACK.get(int(row.get("label_index", -1)), str(row.get("label_index", "")))


def detect_dataset_schema(data_root: Path, ages: Sequence[str], acts: Sequence[int]) -> Dict[str, Any]:
    probe = data_root / "evaluation" / ages[0] / str(acts[0]) / "train_data_joint.npy"
    if not probe.exists():
        raw_folder = data_root / "eval_raw" / ages[0] / str(acts[0]) / "train"
        files = sorted(raw_folder.glob("*.json"))
        if not files:
            raise FileNotFoundError(f"No dataset found under {data_root}")
        probe = files[0]
    return detect_schema(str(probe))


def prepare_rows(
    data_root: str,
    age: str,
    act: int,
    split: str,
) -> List[Dict[str, Any]]:
    rows = load_samples(data_root, age, act, split)
    return [r for r in rows if int(r.get("label_index", -1)) >= 0]


def prepare_group_features_logged(
    samples: List[Dict[str, Any]],
    mapping: Dict[str, int],
    use_3d: bool,
    lift3d_mode: str,
    lift3d_model: str,
    lift3d_cache_dir: str,
    logger: Optional[ProgressLogger],
    progress_label: str,
    progress_every: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Dict[str, str]]]:
    if logger is None or progress_every <= 0:
        return prepare_group_features(samples, mapping, use_3d, lift3d_mode, lift3d_model, lift3d_cache_dir)

    feats: Dict[str, np.ndarray] = {}
    kps: Dict[str, np.ndarray] = {}
    lift_meta: Dict[str, Dict[str, str]] = {}
    total = len(samples)
    stage_start = time.perf_counter()
    logger.log(f"{progress_label}: feature extraction for {total} samples")
    if total == 0:
        logger.progress(progress_label, 0, 0, stage_start)
        return feats, kps, lift_meta

    chunk_size = max(1, int(progress_every))
    for start in range(0, total, chunk_size):
        chunk = samples[start : start + chunk_size]
        chunk_feats, chunk_kps, chunk_meta = prepare_group_features(
            chunk,
            mapping,
            use_3d,
            lift3d_mode,
            lift3d_model,
            lift3d_cache_dir,
        )
        feats.update(chunk_feats)
        kps.update(chunk_kps)
        lift_meta.update(chunk_meta)
        done = min(start + len(chunk), total)
        logger.progress(progress_label, done, total, stage_start)
    return feats, kps, lift_meta


def quality_subset(rows: List[Dict[str, Any]], max_items: int) -> List[Dict[str, Any]]:
    if not rows:
        return []
    labels = [int(r["label_index"]) for r in rows]
    best_label = max(labels)
    best = [r for r in rows if int(r["label_index"]) == best_label]
    return cap_quality_subset(best if best else rows, max_items=max_items)


def build_template_bank(
    train_rows: List[Dict[str, Any]],
    train_feats: Dict[str, np.ndarray],
    train_kps: Dict[str, np.ndarray],
    max_quality_subset: int,
    medoid_max_time_len: int,
    dba_len: int,
    dba_iter: int,
    topk: int,
) -> Dict[str, Dict[str, Any]]:
    subset = quality_subset(train_rows, max_items=max_quality_subset)
    if not subset:
        return {}

    medoid_ids = choose_medoid_topk_ids(
        subset,
        train_feats,
        topk=max(1, topk),
        max_time_len=medoid_max_time_len,
    )
    out: Dict[str, Dict[str, Any]] = {}

    if medoid_ids:
        out["medoid_k1"] = {
            "template_strategy": "medoid_k1",
            "templates_feat": [train_feats[medoid_ids[0]]],
            "templates_kp": [train_kps[medoid_ids[0]]],
            "template_ids": [medoid_ids[0]],
        }
        if len(medoid_ids) > 1:
            out[f"medoid_k{len(medoid_ids)}"] = {
                "template_strategy": f"medoid_k{len(medoid_ids)}",
                "templates_feat": [train_feats[sid] for sid in medoid_ids],
                "templates_kp": [train_kps[sid] for sid in medoid_ids],
                "template_ids": medoid_ids,
            }

    dba_templates, dba_seed_ids = build_dba_topk(
        subset,
        train_feats,
        topk=1,
        n_iter=dba_iter,
        dba_len=dba_len,
        max_time_len_for_seeds=medoid_max_time_len,
    )
    if dba_templates:
        dba_kps = [train_kps[sid] for sid in dba_seed_ids if sid in train_kps]
        if not dba_kps and medoid_ids:
            dba_kps = [train_kps[medoid_ids[0]]]
        out["dba_k1"] = {
            "template_strategy": "dba_k1",
            "templates_feat": dba_templates,
            "templates_kp": dba_kps,
            "template_ids": dba_seed_ids or ["dba_0"],
        }
    return out


def nearest_kp_templates(
    templates: Sequence[np.ndarray],
    feats: Dict[str, np.ndarray],
    kps: Dict[str, np.ndarray],
) -> List[np.ndarray]:
    out = []
    for template in templates:
        best_sid = None
        best_d = float("inf")
        for sid, feat in feats.items():
            _, _, med = dtw_simple(template, feat, metric="l2")
            d = float(np.mean(med) if med else np.inf)
            if d < best_d:
                best_d = d
                best_sid = sid
        if best_sid is not None and best_sid in kps:
            out.append(kps[best_sid])
    return out


def resample_feature_sequence(feat: np.ndarray, target_len: int) -> np.ndarray:
    arr = np.asarray(feat, dtype=np.float32)
    if target_len <= 0 or arr.shape[0] <= target_len:
        return arr
    return temporal_resample(arr, target_len)


def resample_kp_sequence(kp: np.ndarray, target_len: int) -> np.ndarray:
    arr = np.asarray(kp, dtype=np.float32)
    if target_len <= 0 or arr.shape[0] <= target_len:
        return arr
    flat = arr.reshape(arr.shape[0], -1)
    out = temporal_resample(flat, target_len)
    return out.reshape(target_len, arr.shape[1], arr.shape[2])


def score_one_method(
    method: str,
    f_test: np.ndarray,
    kp_test: np.ndarray,
    templates_feat: Sequence[np.ndarray],
    templates_kp: Sequence[np.ndarray],
    mapping: Dict[str, int],
    r: int,
    min_len: int,
    alpha: float,
    anomaly_on: bool,
) -> Dict[str, Any]:
    best: Optional[Dict[str, Any]] = None
    for idx, f_temp in enumerate(templates_feat):
        kp_temp = templates_kp[idx] if idx < len(templates_kp) else kp_test
        if method == "qaqa" and anomaly_on:
            anom = anomaly_stats_for_pair(
                kp_template=kp_temp,
                kp_test=kp_test,
                min_samples=5,
                dt=1.0 / 30.0,
                joints_subset=joints_subset_for_acc(mapping, kp_test.shape[1]),
            )
            t_value = float(anom["t"])
        else:
            anom = {
                "t": 0.2,
                "ratio": np.nan,
                "outliers_t": 0,
                "outliers_s": 0,
                "eps_t": np.nan,
                "eps_s": np.nan,
            }
            t_value = 0.2

        if method == "dtw":
            dist, path, med = dtw_simple(f_test, f_temp, metric="l2")
            avg_med = float(np.mean(med) if med else np.inf)
            score = float(np.exp(-alpha * avg_med))
        elif method == "acdtw":
            dist, path, med, _ = acdtw(f_test, f_temp, metric="l2")
            avg_med = float(np.mean(med) if med else np.inf)
            score = float(np.exp(-alpha * avg_med))
        elif method == "qaqa":
            dist, path, _, _ = qaqa(f_test, f_temp, r=r, min_len=min_len, metric="l2")
            score, meta = compute_score(f_test, f_temp, path, t=t_value, alpha=alpha, eps=1e-8)
            avg_med = safe_float(meta.get("avg_med"))
        else:
            raise ValueError(f"Unsupported method: {method}")

        cur = {
            "raw_score": float(score),
            "alignment_distance": float(dist),
            "avg_med": float(avg_med),
            "template_idx": int(idx),
            "anomaly_t": float(t_value),
            "anomaly_ratio": float(anom["ratio"]),
            "outliers_template": int(anom["outliers_t"]),
            "outliers_sample": int(anom["outliers_s"]),
            "eps_template": float(anom["eps_t"]),
            "eps_sample": float(anom["eps_s"]),
        }
        if best is None or cur["raw_score"] > best["raw_score"]:
            best = cur
    return best or {}


def evaluate_split(
    rows: List[Dict[str, Any]],
    feats: Dict[str, np.ndarray],
    kps: Dict[str, np.ndarray],
    template_bank: Dict[str, Dict[str, Any]],
    mapping: Dict[str, int],
    age: str,
    act: int,
    split: str,
    methods: Sequence[str],
    template_configs: Optional[Iterable[str]],
    include_anomaly_ablation: bool,
    r: int,
    min_len: int,
    alpha: float,
    score_max_time_len: int,
    logger: Optional[ProgressLogger] = None,
    progress_label: str = "",
    progress_every: int = 50,
) -> pd.DataFrame:
    out: List[Dict[str, Any]] = []
    selected_templates = list(template_configs) if template_configs is not None else list(template_bank.keys())
    total_units = 0
    for template_name in selected_templates:
        if template_name not in template_bank:
            continue
        for row in rows:
            sid = str(row["id"])
            if sid not in feats or sid not in kps:
                continue
            for method in methods:
                total_units += 2 if method == "qaqa" and include_anomaly_ablation else 1

    done_units = 0
    stage_start = time.perf_counter()
    if logger is not None:
        logger.log(
            f"{progress_label}: scoring {len(rows)} samples, "
            f"{len(selected_templates)} template setting(s), {total_units} model/sample evaluations"
        )

    for template_name in selected_templates:
        if template_name not in template_bank:
            continue
        bank = template_bank[template_name]
        if logger is not None:
            logger.log(f"{progress_label}: template `{template_name}`")
        templates_feat = [resample_feature_sequence(t, score_max_time_len) for t in bank["templates_feat"]]
        templates_kp = [resample_kp_sequence(t, score_max_time_len) for t in bank["templates_kp"]]
        for row in rows:
            sid = str(row["id"])
            if sid not in feats or sid not in kps:
                continue
            f_test = resample_feature_sequence(feats[sid], score_max_time_len)
            kp_test = resample_kp_sequence(kps[sid], score_max_time_len)
            for method in methods:
                anomaly_flags = [False, True] if method == "qaqa" and include_anomaly_ablation else [False]
                for anomaly_on in anomaly_flags:
                    scored = score_one_method(
                        method=method,
                        f_test=f_test,
                        kp_test=kp_test,
                        templates_feat=templates_feat,
                        templates_kp=templates_kp,
                        mapping=mapping,
                        r=r,
                        min_len=min_len,
                        alpha=alpha,
                        anomaly_on=anomaly_on,
                    )
                    done_units += 1
                    if logger is not None and (
                        done_units == 1
                        or done_units == total_units
                        or (progress_every > 0 and done_units % progress_every == 0)
                    ):
                        logger.progress(progress_label or f"{split} {age}/{act}", done_units, total_units, stage_start)
                    if not scored:
                        continue
                    out.append(
                        {
                            "sample_id": sid,
                            "age_group": age,
                            "action": int(act),
                            "split": split,
                            "ground_truth_label": int(row["label_index"]),
                            "ground_truth_label_name": label_name(row),
                            "raw_score_qaqa": scored["raw_score"] if method == "qaqa" else np.nan,
                            "raw_score": scored["raw_score"],
                            "calibrated_score": np.nan,
                            "predicted_binary_label": "",
                            "predicted_3class_label": np.nan,
                            "predicted_3class_label_name": "",
                            "method": method,
                            "template_strategy": str(bank["template_strategy"]),
                            "anomaly_aware_on_off": "on" if anomaly_on else "off",
                            "alignment_distance": scored["alignment_distance"],
                            "avg_med": scored["avg_med"],
                            "template_idx": scored["template_idx"],
                            "anomaly_t": scored["anomaly_t"],
                            "anomaly_ratio": scored["anomaly_ratio"],
                            "outliers_template": scored["outliers_template"],
                            "outliers_sample": scored["outliers_sample"],
                            "eps_template": scored["eps_template"],
                            "eps_sample": scored["eps_sample"],
                        }
                    )
    return pd.DataFrame(out)


def fit_positive_linear_calibration(df: pd.DataFrame) -> Dict[str, float]:
    x = df["raw_score"].astype(float).to_numpy()
    y = df["ground_truth_label"].astype(float).to_numpy()
    mask = np.isfinite(x) & np.isfinite(y)
    if np.sum(mask) < 2 or float(np.var(x[mask])) <= 1e-12:
        return {"intercept": float(np.mean(y[mask]) if np.any(mask) else 0.0), "slope": 0.0}
    xv = x[mask]
    yv = y[mask]
    slope = float(np.cov(xv, yv, bias=True)[0, 1] / (np.var(xv) + 1e-12))
    if slope < 0:
        slope = 0.0
    intercept = float(np.mean(yv) - slope * np.mean(xv))
    return {"intercept": intercept, "slope": slope}


def apply_calibration(values: pd.Series, calibration: Dict[str, float], label_min: int, label_max: int) -> pd.Series:
    out = calibration["intercept"] + calibration["slope"] * values.astype(float)
    return out.clip(lower=label_min, upper=label_max)


def threshold_candidates(scores: np.ndarray) -> np.ndarray:
    finite = np.sort(np.unique(scores[np.isfinite(scores)]))
    if finite.size == 0:
        return np.asarray([0.0], dtype=float)
    if finite.size == 1:
        return np.asarray([finite[0]], dtype=float)
    mids = (finite[:-1] + finite[1:]) / 2.0
    return np.concatenate(([finite[0] - 1e-9], mids, [finite[-1] + 1e-9]))


def binary_confusion(y_true_altered: np.ndarray, y_pred_altered: np.ndarray) -> Dict[str, float]:
    y_true = y_true_altered.astype(int)
    y_pred = y_pred_altered.astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    balanced = np.nanmean([sensitivity, specificity])
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced),
        "ppv": float(ppv),
        "npv": float(npv),
    }


def choose_binary_threshold(df: pd.DataFrame, lowest_label: int) -> Dict[str, float]:
    scores = df["raw_score"].astype(float).to_numpy()
    y_altered = (df["ground_truth_label"].astype(int).to_numpy() == lowest_label).astype(int)
    best = {"threshold": float(np.nanmedian(scores)), "balanced_accuracy": -np.inf}
    for threshold in threshold_candidates(scores):
        pred_altered = (scores < threshold).astype(int)
        metrics = binary_confusion(y_altered, pred_altered)
        value = metrics["balanced_accuracy"]
        if np.isfinite(value) and value > best["balanced_accuracy"]:
            best = {"threshold": float(threshold), **metrics}
    return best


def predict_binary(scores: pd.Series, threshold: float) -> pd.Series:
    return pd.Series(np.where(scores.astype(float) < threshold, "altered", "adequate"), index=scores.index)


def choose_ordinal_thresholds(df: pd.DataFrame, labels: Sequence[int]) -> Dict[str, float]:
    scores = df["raw_score"].astype(float).to_numpy()
    y = df["ground_truth_label"].astype(int).to_numpy()
    candidates = threshold_candidates(scores)
    if len(labels) < 3 or candidates.size < 2 or cohen_kappa_score is None:
        return {"threshold_low_mid": float(np.nanpercentile(scores, 33)), "threshold_mid_high": float(np.nanpercentile(scores, 66)), "weighted_kappa": np.nan}
    best = {"threshold_low_mid": float(candidates[0]), "threshold_mid_high": float(candidates[-1]), "weighted_kappa": -np.inf}
    max_candidates = 150
    if candidates.size > max_candidates:
        idx = np.linspace(0, candidates.size - 1, max_candidates, dtype=int)
        candidates = candidates[idx]
    low, mid, high = int(labels[0]), int(labels[1]), int(labels[2])
    for i, t1 in enumerate(candidates[:-1]):
        for t2 in candidates[i + 1 :]:
            pred = np.where(scores < t1, low, np.where(scores < t2, mid, high))
            value = float(cohen_kappa_score(y, pred, weights="quadratic"))
            if np.isfinite(value) and value > best["weighted_kappa"]:
                best = {"threshold_low_mid": float(t1), "threshold_mid_high": float(t2), "weighted_kappa": value}
    return best


def predict_ordinal(scores: pd.Series, thresholds: Dict[str, float], labels: Sequence[int]) -> pd.Series:
    if len(labels) < 3:
        return pd.Series(np.nan, index=scores.index)
    low, mid, high = int(labels[0]), int(labels[1]), int(labels[2])
    values = scores.astype(float)
    pred = np.where(values < thresholds["threshold_low_mid"], low, np.where(values < thresholds["threshold_mid_high"], mid, high))
    return pd.Series(pred, index=scores.index)


def continuous_metrics(df: pd.DataFrame) -> Dict[str, float]:
    gt = df["ground_truth_label"].astype(float)
    raw = df["raw_score"].astype(float)
    cal = df["calibrated_score"].astype(float)
    spearman = float(gt.corr(raw, method="spearman")) if len(df) > 1 else np.nan
    mae = float(np.mean(np.abs(gt - cal))) if len(df) else np.nan
    mse = float(np.mean((gt - cal) ** 2)) if len(df) else np.nan
    label_range = float(gt.max() - gt.min()) if len(df) else np.nan
    rmae = float(mae / (label_range + 1e-8)) if np.isfinite(label_range) else np.nan
    return {
        "n": int(len(df)),
        "spearman_raw": spearman,
        "mae_calibrated": mae,
        "rmae_calibrated": rmae,
        "mse_calibrated": mse,
    }


def binary_metrics(df: pd.DataFrame, lowest_label: int) -> Dict[str, float]:
    y_altered = (df["ground_truth_label"].astype(int).to_numpy() == lowest_label).astype(int)
    pred_altered = (df["predicted_binary_label"].to_numpy() == "altered").astype(int)
    out = binary_confusion(y_altered, pred_altered)
    score_for_altered = -df["raw_score"].astype(float).to_numpy()
    if len(np.unique(y_altered)) == 2 and roc_auc_score is not None:
        out["auroc"] = float(roc_auc_score(y_altered, score_for_altered))
        out["auprc"] = float(average_precision_score(y_altered, score_for_altered)) if average_precision_score is not None else np.nan
    else:
        out["auroc"] = np.nan
        out["auprc"] = np.nan
    out["altered_prevalence"] = float(np.mean(y_altered)) if len(y_altered) else np.nan
    return out


def ordinal_metrics(df: pd.DataFrame) -> Dict[str, float]:
    if "predicted_3class_label" not in df or cohen_kappa_score is None:
        return {"weighted_kappa": np.nan}
    y_true = df["ground_truth_label"].astype(int).to_numpy()
    y_pred = df["predicted_3class_label"].astype(int).to_numpy()
    if len(np.unique(y_true)) < 2 or len(np.unique(y_pred)) < 2:
        return {"weighted_kappa": np.nan}
    return {"weighted_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))}


def summarize_metrics(df: pd.DataFrame, lowest_label: int) -> Dict[str, float]:
    out = continuous_metrics(df)
    out.update(binary_metrics(df, lowest_label=lowest_label))
    out.update(ordinal_metrics(df))
    return out


def prepare_config_rules(valid_df: pd.DataFrame, labels: Sequence[int]) -> Tuple[pd.DataFrame, Dict[Tuple[str, str, str], Dict[str, Any]]]:
    lowest_label = int(labels[0])
    label_min = int(min(labels))
    label_max = int(max(labels))
    rows = []
    rules: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    group_cols = ["method", "template_strategy", "anomaly_aware_on_off"]
    for key, group in valid_df.groupby(group_cols):
        method, template_strategy, anomaly_flag = key
        calibration = fit_positive_linear_calibration(group)
        binary_rule = choose_binary_threshold(group, lowest_label=lowest_label)
        ordinal_rule = choose_ordinal_thresholds(group, labels=labels)
        enriched = apply_rules(group.copy(), calibration, binary_rule, ordinal_rule, labels, label_min, label_max)
        metrics = summarize_metrics(enriched, lowest_label=lowest_label)
        rules[(str(method), str(template_strategy), str(anomaly_flag))] = {
            "calibration": calibration,
            "binary_threshold": binary_rule,
            "ordinal_thresholds": ordinal_rule,
        }
        rows.append(
            {
                "method": method,
                "template_strategy": template_strategy,
                "anomaly_aware_on_off": anomaly_flag,
                **metrics,
                "calibration_intercept": calibration["intercept"],
                "calibration_slope": calibration["slope"],
                "binary_threshold": binary_rule["threshold"],
                "threshold_low_mid": ordinal_rule["threshold_low_mid"],
                "threshold_mid_high": ordinal_rule["threshold_mid_high"],
            }
        )
    return pd.DataFrame(rows), rules


def apply_rules(
    df: pd.DataFrame,
    calibration: Dict[str, float],
    binary_rule: Dict[str, float],
    ordinal_rule: Dict[str, float],
    labels: Sequence[int],
    label_min: int,
    label_max: int,
) -> pd.DataFrame:
    out = df.copy()
    out["calibrated_score"] = apply_calibration(out["raw_score"], calibration, label_min, label_max)
    out["predicted_binary_label"] = predict_binary(out["raw_score"], binary_rule["threshold"])
    out["predicted_3class_label"] = predict_ordinal(out["raw_score"], ordinal_rule, labels)
    out["predicted_3class_label_name"] = out["predicted_3class_label"].map(lambda x: LABEL_NAME_FALLBACK.get(int(x), str(int(x))) if pd.notna(x) else "")
    return out


def select_primary_config(validation_metrics: pd.DataFrame, primary_metric: str) -> Dict[str, str]:
    metric_col = "spearman_raw" if primary_metric == "spearman" else "balanced_accuracy"
    df = validation_metrics.copy()
    df["_metric"] = df[metric_col].fillna(-np.inf)
    df["_tie_balanced"] = df["balanced_accuracy"].fillna(-np.inf)
    df["_tie_mae"] = df["mae_calibrated"].fillna(np.inf)
    df = df.sort_values(["_metric", "_tie_balanced", "_tie_mae"], ascending=[False, False, True])
    row = df.iloc[0].to_dict()
    return {
        "method": str(row["method"]),
        "template_strategy": str(row["template_strategy"]),
        "anomaly_aware_on_off": str(row["anomaly_aware_on_off"]),
        "primary_metric": primary_metric,
        "validation_metric_value": safe_float(row[metric_col]),
    }


def metric_rows_by_scope(df: pd.DataFrame, lowest_label: int, by: Sequence[str]) -> pd.DataFrame:
    rows = []
    if not by:
        return pd.DataFrame([{"scope": "global", **summarize_metrics(df, lowest_label=lowest_label)}])
    for key, group in df.groupby(list(by)):
        if not isinstance(key, tuple):
            key = (key,)
        row = {col: value for col, value in zip(by, key)}
        row.update(summarize_metrics(group, lowest_label=lowest_label))
        rows.append(row)
    return pd.DataFrame(rows)


def save_confusion_matrix(df: pd.DataFrame, out_csv: Path, out_png: Path) -> None:
    labels = ["altered", "adequate"]
    matrix = pd.crosstab(
        df["ground_truth_binary_label"],
        df["predicted_binary_label"],
        rownames=["true"],
        colnames=["predicted"],
        dropna=False,
    ).reindex(index=labels, columns=labels, fill_value=0)
    matrix.to_csv(out_csv)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(matrix.to_numpy(), cmap="Blues")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Human label")
    ax.set_title("Adequate vs altered")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, int(matrix.iloc[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def save_roc_plot(df: pd.DataFrame, lowest_label: int, out_png: Path) -> None:
    y = (df["ground_truth_label"].astype(int).to_numpy() == lowest_label).astype(int)
    score = -df["raw_score"].astype(float).to_numpy()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    if len(np.unique(y)) == 2 and roc_curve is not None and roc_auc_score is not None:
        fpr, tpr, _ = roc_curve(y, score)
        auc = roc_auc_score(y, score)
        ax.plot(fpr, tpr, label=f"AUROC={auc:.3f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC for altered classification")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def save_score_boxplot(df: pd.DataFrame, out_png: Path) -> None:
    labels = sorted(df["ground_truth_label"].astype(int).unique())
    data = [df.loc[df["ground_truth_label"] == label, "raw_score"].astype(float).to_numpy() for label in labels]
    names = [LABEL_NAME_FALLBACK.get(int(label), str(label)) for label in labels]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.boxplot(data, tick_labels=names, showfliers=False)
    ax.scatter(
        np.concatenate([np.full(len(vals), i + 1) for i, vals in enumerate(data)]),
        np.concatenate(data) if data else [],
        s=8,
        alpha=0.25,
        color="black",
    )
    ax.set_xlabel("Human quality label")
    ax.set_ylabel("Raw model score")
    ax.set_title("Score distribution by human label")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def save_calibration_plot(df: pd.DataFrame, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    ax.scatter(df["raw_score"], df["ground_truth_label"], s=12, alpha=0.35, label="Samples")
    order = np.argsort(df["raw_score"].astype(float).to_numpy())
    ax.plot(
        df["raw_score"].astype(float).to_numpy()[order],
        df["calibrated_score"].astype(float).to_numpy()[order],
        color="tab:red",
        linewidth=2,
        label="Validation calibration",
    )
    ax.set_xlabel("Raw model score")
    ax.set_ylabel("Human label scale")
    ax.set_title("Score calibration")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def save_bland_altman(df: pd.DataFrame, out_png: Path) -> None:
    gt = df["ground_truth_label"].astype(float).to_numpy()
    cal = df["calibrated_score"].astype(float).to_numpy()
    mean = (gt + cal) / 2.0
    diff = cal - gt
    bias = float(np.mean(diff))
    sd = float(np.std(diff))
    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    ax.scatter(mean, diff, s=12, alpha=0.35)
    ax.axhline(bias, color="tab:red", label=f"Bias={bias:.3f}")
    ax.axhline(bias + 1.96 * sd, color="gray", linestyle="--", label="95% limits")
    ax.axhline(bias - 1.96 * sd, color="gray", linestyle="--")
    ax.set_xlabel("Mean of calibrated score and label")
    ax.set_ylabel("Calibrated score - label")
    ax.set_title("Bland-Altman")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def save_per_action_plot(metrics_by_action: pd.DataFrame, out_png: Path) -> None:
    df = metrics_by_action.copy().sort_values(["action"])
    x = np.arange(len(df))
    width = 0.38
    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax1.bar(x - width / 2, df["spearman_raw"], width=width, label="Spearman")
    ax1.bar(x + width / 2, df["balanced_accuracy"], width=width, label="Balanced accuracy")
    ax1.set_xticks(x, [str(int(v)) for v in df["action"]])
    ax1.set_ylim(0, 1)
    ax1.set_xlabel("Action")
    ax1.set_ylabel("Metric value")
    ax1.set_title("Per-action clinical metrics")
    ax1.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def signal_statement(metrics: Dict[str, float]) -> str:
    spearman = metrics.get("spearman_raw", np.nan)
    ba = metrics.get("balanced_accuracy", np.nan)
    if np.isfinite(spearman) and np.isfinite(ba) and (spearman >= 0.30 or ba >= 0.65):
        return "The current 2D pipeline shows preliminary clinical signal."
    if np.isfinite(spearman) and np.isfinite(ba) and (spearman >= 0.15 or ba >= 0.58):
        return "The current 2D pipeline shows weak but non-zero preliminary clinical signal."
    return "The current 2D pipeline does not yet show a robust clinical signal in this run."


def anomaly_statement(validation_metrics: pd.DataFrame, selected: Dict[str, str]) -> str:
    if selected["method"] != "qaqa":
        return "Anomaly-aware scoring was not selected as the primary model and should remain exploratory."
    if selected["anomaly_aware_on_off"] == "on":
        return "Anomaly-aware QAQA was selected on validation, so it is useful in this baseline but should still be monitored."
    return "QAQA without anomaly-aware scoring was preferred, so anomaly-aware scoring should remain exploratory."


def next_improvement_statement(validation_metrics: pd.DataFrame, selected: Dict[str, str]) -> str:
    if selected["method"] == "qaqa" and selected["anomaly_aware_on_off"] == "off":
        return "Recommended next improvement: stabilize anomaly-aware scoring, starting with epsilon selection."
    if selected["method"] in {"dtw", "acdtw"}:
        return "Recommended next improvement: improve score construction/calibration before changing pose or 3D assumptions."
    return "Recommended next improvement: add confidence-weighted DTW cost as a focused robustness test."


def write_summary(
    out_dir: Path,
    selected: Dict[str, str],
    test_global: Dict[str, float],
    validation_metrics: pd.DataFrame,
    test_df: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    fp = int(np.sum((test_df["ground_truth_binary_label"] == "adequate") & (test_df["predicted_binary_label"] == "altered")))
    fn = int(np.sum((test_df["ground_truth_binary_label"] == "altered") & (test_df["predicted_binary_label"] == "adequate")))
    lines = [
        "# DTW-DIANA Clinical Evaluation Summary",
        "",
        "## What Was Evaluated",
        "",
        "This report evaluates whether the current DTW-DIANA 2D QAQA pipeline produces a motor-quality score and adequate-vs-altered classification that agrees with human quality labels.",
        "",
        "The run uses train for template construction only, validation for model/strategy selection plus calibration/thresholds, and test for final held-out reporting.",
        "",
        "## Methodological Scope",
        "",
        "This is a 2D QAQA adaptation using available keypoints. It is not a final clinical product and it is not a full 3D replication of the paper pipeline.",
        "",
        "Technical anomaly diagnostics, DBSCAN details, and keypoint-noise analysis are intentionally kept out of the main clinical interpretation.",
        "",
        "## Validation-Selected Configuration",
        "",
        f"- Primary selection metric: `{selected['primary_metric']}`",
        f"- Method: `{selected['method']}`",
        f"- Template strategy: `{selected['template_strategy']}`",
        f"- Anomaly-aware scoring: `{selected['anomaly_aware_on_off']}`",
        f"- Validation metric value: `{selected['validation_metric_value']:.6f}`",
        "",
        "## Final Test Results",
        "",
        f"- n: `{int(test_global.get('n', 0))}`",
        f"- Spearman raw score vs human label: `{test_global.get('spearman_raw', np.nan):.4f}`",
        f"- MAE after validation calibration: `{test_global.get('mae_calibrated', np.nan):.4f}`",
        f"- Balanced accuracy: `{test_global.get('balanced_accuracy', np.nan):.4f}`",
        f"- Sensitivity for altered cases: `{test_global.get('sensitivity', np.nan):.4f}`",
        f"- Specificity for adequate cases: `{test_global.get('specificity', np.nan):.4f}`",
        f"- PPV: `{test_global.get('ppv', np.nan):.4f}`",
        f"- NPV: `{test_global.get('npv', np.nan):.4f}`",
        f"- AUROC: `{test_global.get('auroc', np.nan):.4f}`",
        f"- AUPRC: `{test_global.get('auprc', np.nan):.4f}`",
        f"- Quadratic weighted kappa: `{test_global.get('weighted_kappa', np.nan):.4f}`",
        "",
        "## False Positives and False Negatives",
        "",
        f"- False positives (`adequate` labeled as `altered`): `{fp}`. These cases would tend to over-flag children for review.",
        f"- False negatives (`altered` labeled as `adequate`): `{fn}`. These cases are more clinically risky because altered motor quality may be missed.",
        "",
        "## Interpretation",
        "",
        signal_statement(test_global),
        "",
        anomaly_statement(validation_metrics, selected),
        "",
        "## Future Work",
        "",
        "- Keep 3D lifting, confidence-weighted DTW, better 2D orientation, QAQA/ACDTW medoid selection, and joint-level anomaly weighting as future work until the baseline is interpreted.",
        f"- {next_improvement_statement(validation_metrics, selected)}",
        "",
        "## Run Configuration",
        "",
        f"- Ages: `{args.age}`",
        f"- Actions: `{args.acts}`",
        f"- Top-K: `{args.topk}`",
        f"- Max quality subset: `{args.max_quality_subset}`",
        f"- Medoid max time length: `{args.medoid_max_time_len}`",
        f"- DBA length: `{args.dba_len}`",
        f"- DBA iterations: `{args.dba_iter}`",
        f"- Scoring max time length: `{args.score_max_time_len}`",
    ]
    (out_dir / "clinical_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser("Build a clinical evaluation report for the current DTW-DIANA 2D QAQA pipeline")
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--age", type=str, default="all")
    parser.add_argument("--acts", type=str, default="all")
    parser.add_argument("--out_base", type=str, default="results")
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--primary_metric", choices=["spearman", "balanced_accuracy"], default="spearman")
    parser.add_argument("--r", type=int, default=10)
    parser.add_argument("--min_len", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--max_quality_subset", type=int, default=40)
    parser.add_argument("--medoid_max_time_len", type=int, default=72)
    parser.add_argument("--dba_len", type=int, default=72)
    parser.add_argument("--dba_iter", type=int, default=3)
    parser.add_argument("--score_max_time_len", type=int, default=96)
    parser.add_argument("--include_anomaly_ablation", type=str, default="true")
    parser.add_argument("--min_age_group_n", type=int, default=30)
    parser.add_argument("--progress_every", type=int, default=50)
    parser.add_argument("--quiet_progress", type=str, default="false")
    args = parser.parse_args()

    args.include_anomaly_ablation = str2bool(args.include_anomaly_ablation)
    args.quiet_progress = str2bool(args.quiet_progress)
    out_dir = Path(args.out_dir) if args.out_dir else timestamped_out_dir(args.out_base)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = ProgressLogger(out_dir, enabled=not args.quiet_progress)
    logger.stage("1/5 Setup")
    logger.log(f"Output directory: {out_dir}")
    logger.log(
        "Run config: "
        f"age={args.age}, acts={args.acts}, topk={args.topk}, "
        f"max_quality_subset={args.max_quality_subset}, dba_iter={args.dba_iter}, "
        f"score_max_time_len={args.score_max_time_len}, anomaly_ablation={args.include_anomaly_ablation}"
    )

    ages = parse_ages(args.age)
    acts = parse_acts(args.acts)
    data_root = Path(args.data_root)
    schema = detect_dataset_schema(data_root, ages, acts)
    mapping = build_joint_mapping(schema)
    write_json(out_dir / "schema.json", schema)
    logger.log(f"Schema detected: {schema.get('source_type')} | shape={schema.get('keypoints_shape')}")

    labels = [0, 1, 2]
    lowest_label = int(labels[0])
    methods = ["dtw", "acdtw", "qaqa"]

    total_groups = len(ages) * len(acts)
    valid_frames: List[pd.DataFrame] = []
    logger.stage(f"2/5 Validation predictions ({total_groups} age/action groups)")
    valid_stage_start = time.perf_counter()
    valid_group_idx = 0
    for age in ages:
        for act in acts:
            valid_group_idx += 1
            group_label = f"validation {age}/{act}"
            group_start = time.perf_counter()
            logger.log(f"{group_label}: start ({valid_group_idx}/{total_groups})")
            train_rows = prepare_rows(args.data_root, age, act, "train")
            valid_rows = prepare_rows(args.data_root, age, act, "valid")
            if not train_rows or not valid_rows:
                logger.log(f"{group_label}: skipped because train or valid rows are missing")
                logger.progress("Validation groups", valid_group_idx, total_groups, valid_stage_start)
                continue
            logger.log(f"{group_label}: loaded rows train={len(train_rows)}, valid={len(valid_rows)}")
            train_feats, train_kps, _ = prepare_group_features_logged(
                train_rows,
                mapping,
                False,
                "off",
                "videopose3d",
                "artifacts/kp3d",
                logger,
                f"{group_label}: train features",
                args.progress_every,
            )
            valid_feats, valid_kps, _ = prepare_group_features_logged(
                valid_rows,
                mapping,
                False,
                "off",
                "videopose3d",
                "artifacts/kp3d",
                logger,
                f"{group_label}: valid features",
                args.progress_every,
            )
            logger.log(f"{group_label}: building template bank")
            template_bank = build_template_bank(
                train_rows=train_rows,
                train_feats=train_feats,
                train_kps=train_kps,
                max_quality_subset=args.max_quality_subset,
                medoid_max_time_len=args.medoid_max_time_len,
                dba_len=args.dba_len,
                dba_iter=args.dba_iter,
                topk=args.topk,
            )
            logger.log(f"{group_label}: templates={list(template_bank.keys())}")
            valid_frames.append(
                evaluate_split(
                    rows=valid_rows,
                    feats=valid_feats,
                    kps=valid_kps,
                    template_bank=template_bank,
                    mapping=mapping,
                    age=age,
                    act=act,
                    split="valid",
                    methods=methods,
                    template_configs=None,
                    include_anomaly_ablation=args.include_anomaly_ablation,
                    r=args.r,
                    min_len=args.min_len,
                    alpha=args.alpha,
                    score_max_time_len=args.score_max_time_len,
                    logger=logger,
                    progress_label=group_label,
                    progress_every=args.progress_every,
                )
            )
            logger.log(f"{group_label}: done in {format_duration(time.perf_counter() - group_start)}")
            logger.progress("Validation groups", valid_group_idx, total_groups, valid_stage_start)

    logger.stage("3/5 Validation metrics and model selection")
    valid_raw = pd.concat(valid_frames, ignore_index=True) if valid_frames else pd.DataFrame()
    if valid_raw.empty:
        raise RuntimeError("No validation predictions were generated")
    valid_raw.to_csv(out_dir / "validation_predictions_raw.csv", index=False)
    logger.log(f"Validation predictions written: {len(valid_raw)} rows")

    validation_metrics, rules = prepare_config_rules(valid_raw, labels=labels)
    validation_metrics.to_csv(out_dir / "validation_model_comparison.csv", index=False)
    selected = select_primary_config(validation_metrics, primary_metric=args.primary_metric)
    write_json(out_dir / "selection_rule.json", selected)
    selected_key = (selected["method"], selected["template_strategy"], selected["anomaly_aware_on_off"])
    selected_rules = rules[selected_key]
    logger.log(f"Selected on validation: {selected}")

    test_frames: List[pd.DataFrame] = []
    selected_template = selected["template_strategy"]
    logger.stage(f"4/5 Final held-out test predictions ({total_groups} age/action groups)")
    test_stage_start = time.perf_counter()
    test_group_idx = 0
    for age in ages:
        for act in acts:
            test_group_idx += 1
            group_label = f"test {age}/{act}"
            group_start = time.perf_counter()
            logger.log(f"{group_label}: start ({test_group_idx}/{total_groups})")
            train_rows = prepare_rows(args.data_root, age, act, "train")
            test_rows = prepare_rows(args.data_root, age, act, "test")
            if not train_rows or not test_rows:
                logger.log(f"{group_label}: skipped because train or test rows are missing")
                logger.progress("Test groups", test_group_idx, total_groups, test_stage_start)
                continue
            logger.log(f"{group_label}: loaded rows train={len(train_rows)}, test={len(test_rows)}")
            train_feats, train_kps, _ = prepare_group_features_logged(
                train_rows,
                mapping,
                False,
                "off",
                "videopose3d",
                "artifacts/kp3d",
                logger,
                f"{group_label}: train features",
                args.progress_every,
            )
            test_feats, test_kps, _ = prepare_group_features_logged(
                test_rows,
                mapping,
                False,
                "off",
                "videopose3d",
                "artifacts/kp3d",
                logger,
                f"{group_label}: test features",
                args.progress_every,
            )
            logger.log(f"{group_label}: building template bank")
            template_bank = build_template_bank(
                train_rows=train_rows,
                train_feats=train_feats,
                train_kps=train_kps,
                max_quality_subset=args.max_quality_subset,
                medoid_max_time_len=args.medoid_max_time_len,
                dba_len=args.dba_len,
                dba_iter=args.dba_iter,
                topk=args.topk,
            )
            logger.log(f"{group_label}: selected template={selected_template}, method={selected['method']}, anomaly={selected['anomaly_aware_on_off']}")
            test_frames.append(
                evaluate_split(
                    rows=test_rows,
                    feats=test_feats,
                    kps=test_kps,
                    template_bank=template_bank,
                    mapping=mapping,
                    age=age,
                    act=act,
                    split="test",
                    methods=[selected["method"]],
                    template_configs=[selected_template],
                    include_anomaly_ablation=selected["method"] == "qaqa" and selected["anomaly_aware_on_off"] == "on",
                    r=args.r,
                    min_len=args.min_len,
                    alpha=args.alpha,
                    score_max_time_len=args.score_max_time_len,
                    logger=logger,
                    progress_label=group_label,
                    progress_every=args.progress_every,
                )
            )
            logger.log(f"{group_label}: done in {format_duration(time.perf_counter() - group_start)}")
            logger.progress("Test groups", test_group_idx, total_groups, test_stage_start)

    logger.stage("5/5 Final metrics, plots, and markdown summary")
    test_raw = pd.concat(test_frames, ignore_index=True) if test_frames else pd.DataFrame()
    if test_raw.empty:
        raise RuntimeError("No test predictions were generated")

    test_raw = test_raw[
        (test_raw["method"] == selected["method"])
        & (test_raw["template_strategy"] == selected["template_strategy"])
        & (test_raw["anomaly_aware_on_off"] == selected["anomaly_aware_on_off"])
    ].copy()
    if test_raw.empty:
        raise RuntimeError("Selected test configuration produced no rows")

    test_df = apply_rules(
        test_raw,
        selected_rules["calibration"],
        selected_rules["binary_threshold"],
        selected_rules["ordinal_thresholds"],
        labels=labels,
        label_min=min(labels),
        label_max=max(labels),
    )
    test_df["ground_truth_binary_label"] = np.where(test_df["ground_truth_label"].astype(int) == lowest_label, "altered", "adequate")

    required_cols = [
        "sample_id",
        "age_group",
        "action",
        "split",
        "ground_truth_label",
        "ground_truth_label_name",
        "ground_truth_binary_label",
        "raw_score_qaqa",
        "raw_score",
        "calibrated_score",
        "predicted_binary_label",
        "predicted_3class_label",
        "predicted_3class_label_name",
        "method",
        "template_strategy",
        "anomaly_aware_on_off",
    ]
    test_df[required_cols].to_csv(out_dir / "per_sample_predictions.csv", index=False)
    test_df.to_csv(out_dir / "per_sample_predictions_with_technical_appendix.csv", index=False)
    logger.log(f"Test predictions written: {len(test_df)} rows")

    test_global_df = metric_rows_by_scope(test_df, lowest_label=lowest_label, by=[])
    test_by_action = metric_rows_by_scope(test_df, lowest_label=lowest_label, by=["action"])
    test_by_age = metric_rows_by_scope(test_df, lowest_label=lowest_label, by=["age_group"])
    test_by_age = test_by_age[test_by_age["n"] >= args.min_age_group_n]
    test_by_age_action = metric_rows_by_scope(test_df, lowest_label=lowest_label, by=["age_group", "action"])

    test_global_df.to_csv(out_dir / "test_metrics_global.csv", index=False)
    test_by_action.to_csv(out_dir / "test_metrics_by_action.csv", index=False)
    test_by_age.to_csv(out_dir / "test_metrics_by_age_group.csv", index=False)
    test_by_age_action.to_csv(out_dir / "test_metrics_by_age_action.csv", index=False)

    save_confusion_matrix(test_df, out_dir / "confusion_matrix.csv", out_dir / "confusion_matrix.png")
    save_roc_plot(test_df, lowest_label=lowest_label, out_png=out_dir / "roc_curve.png")
    save_score_boxplot(test_df, out_png=out_dir / "score_vs_label_boxplot.png")
    save_calibration_plot(test_df, out_png=out_dir / "calibration_plot.png")
    save_bland_altman(test_df, out_png=out_dir / "bland_altman.png")
    save_per_action_plot(test_by_action, out_png=out_dir / "per_action_metric_summary.png")
    logger.log("Plots written")

    test_global = test_global_df.iloc[0].to_dict()
    write_summary(out_dir, selected, test_global, validation_metrics, test_df, args)
    write_json(out_dir / "run_config.json", vars(args))
    logger.log("Clinical summary and run_config written")
    logger.stage("Done")

    print(f"Clinical evaluation report written to: {out_dir}")
    print(f"Selected: {selected}")


if __name__ == "__main__":
    main()
