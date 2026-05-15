import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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
        roc_auc_score,
        roc_curve,
    )
except Exception:  # pragma: no cover
    average_precision_score = None
    cohen_kappa_score = None
    roc_auc_score = None
    roc_curve = None


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from dhlab22.adapter import detect_schema, load_samples
from qaqa_core.dtw import dtw_simple
from qaqa_core.features import build_joint_mapping, extract_features
from qaqa_core.template_builder import temporal_resample
from build_qc_robust_medoids import FEATURE_NAMES, preprocess_kp_2d, transform_feature_sequence


AGES = ("A", "B", "C")
ACTS = (1, 2, 3, 4)
LABELS = (0, 1, 2)
LABEL_NAME_FALLBACK = {0: "Bad", 1: "Good", 2: "Perfect"}
DEFAULT_TEMPLATE_AGGREGATION = "topk_min"

_WORKER_TEMPLATES: Dict[Tuple[str, int, str, str], Dict[str, Any]] = {}


def format_duration(seconds: float) -> str:
    if not np.isfinite(seconds) or seconds < 0:
        return "unknown"
    total = int(round(float(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class ProgressLogger:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.started_at = time.perf_counter()
        self.log_path = out_dir / "progress.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("", encoding="utf-8")

    def log(self, message: str) -> None:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        elapsed = format_duration(time.perf_counter() - self.started_at)
        line = f"[{stamp}] elapsed={elapsed} {message}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def progress(self, label: str, done: int, total: int, stage_start: float) -> None:
        elapsed = time.perf_counter() - stage_start
        eta = elapsed * (total - done) / done if done > 0 and total > done else 0.0
        self.log(f"{label}: {done}/{total} elapsed={format_duration(elapsed)} eta={format_duration(eta)}")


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
        raise ValueError(f"Unsupported act values: {bad}")
    return out


def parse_csv_list(value: str) -> List[str]:
    return [x.strip() for x in str(value).split(",") if x.strip()]


def label_name(row: Dict[str, Any]) -> str:
    raw = row.get("label", "")
    if raw not in ("", None):
        return str(raw)
    label = int(row.get("label_index", -1))
    return LABEL_NAME_FALLBACK.get(label, str(label))


def safe_float(value: Any) -> float:
    try:
        out = float(value)
    except Exception:
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def detect_dataset_schema(data_root: Path, ages: Sequence[str], acts: Sequence[int]) -> Dict[str, Any]:
    raw_folder = data_root / "eval_raw" / ages[0] / str(acts[0]) / "valid"
    files = sorted(raw_folder.glob("*.json"))
    if files:
        return detect_schema(str(files[0]))
    split_probe = data_root / "evaluation" / ages[0] / str(acts[0]) / "valid_data_joint.npy"
    if split_probe.exists():
        return detect_schema(str(split_probe))
    raise FileNotFoundError(f"No valid split found under {data_root} for {ages[0]}/{acts[0]}")


def prepare_rows(data_root: str, age: str, act: int, split: str) -> List[Dict[str, Any]]:
    rows = load_samples(data_root, age, act, split)
    return sorted([r for r in rows if int(r.get("label_index", -1)) >= 0], key=lambda r: str(r["id"]))


def load_transform_params(path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing feature_transform.json: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    dims = payload.get("dimensions", [])
    if len(dims) != len(FEATURE_NAMES):
        raise ValueError(f"{path} has {len(dims)} transform dims; expected {len(FEATURE_NAMES)}")

    lower = np.zeros((len(FEATURE_NAMES),), dtype=np.float32)
    upper = np.zeros((len(FEATURE_NAMES),), dtype=np.float32)
    median = np.zeros((len(FEATURE_NAMES),), dtype=np.float32)
    iqr = np.ones((len(FEATURE_NAMES),), dtype=np.float32)
    q25 = np.zeros((len(FEATURE_NAMES),), dtype=np.float32)
    q75 = np.zeros((len(FEATURE_NAMES),), dtype=np.float32)
    for item in dims:
        idx = int(item["index"])
        expected = FEATURE_NAMES[idx]
        if str(item.get("name")) != expected:
            raise ValueError(f"{path} dim {idx} name={item.get('name')!r}; expected {expected!r}")
        lower[idx] = float(item["p1"])
        upper[idx] = float(item["p99"])
        median[idx] = float(item["median"])
        iqr[idx] = float(item["iqr"])
        q25[idx] = float(item.get("q25", np.nan))
        q75[idx] = float(item.get("q75", np.nan))
    iqr[~np.isfinite(iqr) | (np.abs(iqr) < 1e-6)] = 1.0
    params = {"lower": lower, "upper": upper, "median": median, "iqr": iqr, "q25": q25, "q75": q75}
    return params, payload


def load_external_template_bank(
    templates_dir: Path,
    ages: Sequence[str],
    acts: Sequence[int],
    label_pools: Sequence[str],
    template_strategies: Sequence[str],
    feature_variant: str,
) -> Tuple[Dict[Tuple[str, int, str, str], Dict[str, Any]], pd.DataFrame]:
    if not templates_dir.exists():
        raise FileNotFoundError(f"templates_dir does not exist: {templates_dir}")

    bank: Dict[Tuple[str, int, str, str], Dict[str, Any]] = {}
    meta_rows: List[Dict[str, Any]] = []
    for age in ages:
        for act in acts:
            for pool in label_pools:
                group_dir = templates_dir / f"{age}{int(act)}_{pool}_QC"
                if not group_dir.exists():
                    raise FileNotFoundError(f"Missing external template folder: {group_dir}")
                params, transform_payload = load_transform_params(group_dir / "feature_transform.json")
                selection_path = group_dir / "template_selection_metadata.json"
                if not selection_path.exists():
                    raise FileNotFoundError(f"Missing template_selection_metadata.json: {selection_path}")
                selection_meta = json.loads(selection_path.read_text(encoding="utf-8"))
                if selection_meta.get("feature_variant") != feature_variant:
                    raise ValueError(
                        f"{selection_path} feature_variant={selection_meta.get('feature_variant')!r}; "
                        f"expected {feature_variant!r}"
                    )
                for strategy in template_strategies:
                    npy_path = group_dir / f"{strategy}.npy"
                    json_path = group_dir / f"{strategy}.json"
                    if not npy_path.exists() or not json_path.exists():
                        raise FileNotFoundError(f"Missing template files for {group_dir}/{strategy}")
                    templates = np.load(npy_path, allow_pickle=False)
                    if templates.ndim != 3:
                        raise ValueError(f"{npy_path} shape={templates.shape}; expected [K,T,D]")
                    if templates.shape[2] != len(FEATURE_NAMES):
                        raise ValueError(f"{npy_path} feature dim={templates.shape[2]}; expected {len(FEATURE_NAMES)}")
                    template_meta = json.loads(json_path.read_text(encoding="utf-8"))
                    if template_meta.get("feature_variant") != feature_variant:
                        raise ValueError(f"{json_path} feature_variant mismatch")
                    key = (age, int(act), pool, strategy)
                    medoid_ids = list(template_meta.get("medoid_ids_topk", []))
                    bank[key] = {
                        "age": age,
                        "act": int(act),
                        "label_pool": pool,
                        "template_strategy": strategy,
                        "templates": np.asarray(templates, dtype=np.float32),
                        "transform_params": params,
                        "transform_payload": transform_payload,
                        "selection_meta": selection_meta,
                        "template_meta": template_meta,
                        "medoid_ids": medoid_ids,
                        "template_dir": group_dir.as_posix(),
                    }
                    meta_rows.append(
                        {
                            "age": age,
                            "act": int(act),
                            "label_pool": pool,
                            "template_strategy": strategy,
                            "template_shape": "x".join(str(x) for x in templates.shape),
                            "template_dtype": str(templates.dtype),
                            "feature_variant": feature_variant,
                            "fit_split": transform_payload.get("fit_split"),
                            "selected_qc_tier": selection_meta.get("selected_qc_tier"),
                            "selected_candidates": selection_meta.get("selected_candidates"),
                            "medoid_is_exact_for_selected_pool": selection_meta.get("medoid_is_exact_for_selected_pool"),
                            "exact_or_approximate_template_type": selection_meta.get("exact_or_approximate_template_type"),
                            "candidate_cap_applied": selection_meta.get("candidate_cap_applied"),
                            "methodological_warning": selection_meta.get("methodological_warning"),
                            "medoid_ids_topk": "|".join(medoid_ids),
                            "template_dir": group_dir.as_posix(),
                        }
                    )
    return bank, pd.DataFrame(meta_rows)


def extract_raw_features(rows: Sequence[Dict[str, Any]], mapping: Dict[str, int]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for row in rows:
        sid = str(row["id"])
        kp2d = preprocess_kp_2d(row["keypoints"], row.get("conf"), mapping)
        out[sid] = extract_features(kp2d, mapping=mapping, use_3d_if_available=False)
    return out


def resample_feature_sequence(feat: np.ndarray, target_len: int) -> np.ndarray:
    arr = np.asarray(feat, dtype=np.float32)
    if target_len <= 0 or arr.shape[0] <= target_len:
        return arr
    return temporal_resample(arr, target_len).astype(np.float32)


def score_against_templates(
    sample_feat: np.ndarray,
    template_entry: Dict[str, Any],
    aggregation: str,
    score_max_time_len: int,
    alpha: float,
    softmin_beta: float,
) -> Dict[str, Any]:
    transformed = transform_feature_sequence(sample_feat, template_entry["transform_params"])
    f_test = resample_feature_sequence(transformed, score_max_time_len)
    templates = np.asarray(template_entry["templates"], dtype=np.float32)
    medoid_ids = list(template_entry.get("medoid_ids", []))
    avg_meds: List[float] = []
    distances: List[float] = []
    scores: List[float] = []
    for idx, template in enumerate(templates):
        f_temp = resample_feature_sequence(template, score_max_time_len)
        dist, _, med = dtw_simple(f_test, f_temp, metric="l2")
        avg_med = float(np.mean(med) if med else np.inf)
        score = float(np.exp(-alpha * avg_med)) if np.isfinite(avg_med) else 0.0
        avg_meds.append(avg_med)
        distances.append(float(dist))
        scores.append(score)

    avg_arr = np.asarray(avg_meds, dtype=float)
    score_arr = np.asarray(scores, dtype=float)
    if aggregation == "topk_min":
        best_idx = int(np.nanargmin(avg_arr)) if avg_arr.size else -1
        raw_score = float(score_arr[best_idx]) if best_idx >= 0 else np.nan
        avg_med = float(avg_arr[best_idx]) if best_idx >= 0 else np.nan
        alignment_distance = float(distances[best_idx]) if best_idx >= 0 else np.nan
    elif aggregation == "topk_mean":
        best_idx = int(np.nanargmin(avg_arr)) if avg_arr.size else -1
        raw_score = float(np.nanmean(score_arr)) if score_arr.size else np.nan
        avg_med = float(np.nanmean(avg_arr)) if avg_arr.size else np.nan
        alignment_distance = float(np.nanmean(distances)) if distances else np.nan
    elif aggregation == "topk_softmin":
        best_idx = int(np.nanargmin(avg_arr)) if avg_arr.size else -1
        finite = np.isfinite(avg_arr)
        if np.any(finite):
            shifted = avg_arr[finite] - float(np.nanmin(avg_arr[finite]))
            weights = np.exp(-softmin_beta * shifted)
            weights = weights / max(float(np.sum(weights)), 1e-12)
            raw_score = float(np.sum(weights * score_arr[finite]))
            avg_med = float(np.sum(weights * avg_arr[finite]))
            alignment_distance = float(np.sum(weights * np.asarray(distances, dtype=float)[finite]))
        else:
            raw_score, avg_med, alignment_distance = np.nan, np.nan, np.nan
    else:
        raise ValueError(f"Unsupported template aggregation: {aggregation}")

    return {
        "raw_score": raw_score,
        "avg_med": avg_med,
        "alignment_distance": alignment_distance,
        "template_idx": best_idx,
        "template_id": medoid_ids[best_idx] if 0 <= best_idx < len(medoid_ids) else "",
        "per_template_avg_med": "|".join(f"{x:.10g}" for x in avg_meds),
        "per_template_score": "|".join(f"{x:.10g}" for x in scores),
    }


def init_score_worker(template_bank: Dict[Tuple[str, int, str, str], Dict[str, Any]]) -> None:
    global _WORKER_TEMPLATES
    _WORKER_TEMPLATES = template_bank


def score_task(task: Dict[str, Any]) -> Dict[str, Any]:
    key = (
        str(task["age_group"]),
        int(task["action"]),
        str(task["label_pool"]),
        str(task["template_strategy"]),
    )
    entry = _WORKER_TEMPLATES[key]
    scored = score_against_templates(
        sample_feat=task["raw_feature"],
        template_entry=entry,
        aggregation=str(task["template_aggregation"]),
        score_max_time_len=int(task["score_max_time_len"]),
        alpha=float(task["alpha"]),
        softmin_beta=float(task["softmin_beta"]),
    )
    selection_meta = entry["selection_meta"]
    return {
        "sample_id": str(task["sample_id"]),
        "age_group": str(task["age_group"]),
        "action": int(task["action"]),
        "split": str(task["split"]),
        "ground_truth_label": int(task["ground_truth_label"]),
        "ground_truth_label_name": str(task["ground_truth_label_name"]),
        "raw_score": scored["raw_score"],
        "calibrated_score": np.nan,
        "predicted_binary_label": "",
        "predicted_3class_label": np.nan,
        "predicted_3class_label_name": "",
        "score_mode": str(task["score_mode"]),
        "method": "dtw_base_no_qt",
        "template_strategy": str(task["template_strategy"]),
        "label_pool": str(task["label_pool"]),
        "template_aggregation": str(task["template_aggregation"]),
        "anomaly_aware_on_off": "off",
        "alignment_distance": scored["alignment_distance"],
        "avg_med": scored["avg_med"],
        "template_idx": scored["template_idx"],
        "template_id": scored["template_id"],
        "per_template_avg_med": scored["per_template_avg_med"],
        "per_template_score": scored["per_template_score"],
        "selected_qc_tier": selection_meta.get("selected_qc_tier"),
        "selected_candidates": selection_meta.get("selected_candidates"),
        "medoid_is_exact_for_selected_pool": selection_meta.get("medoid_is_exact_for_selected_pool"),
        "exact_or_approximate_template_type": selection_meta.get("exact_or_approximate_template_type"),
        "candidate_cap_applied": selection_meta.get("candidate_cap_applied"),
        "template_methodological_warning": selection_meta.get("methodological_warning"),
    }


def run_tasks(tasks: List[Dict[str, Any]], template_bank: Dict[Tuple[str, int, str, str], Dict[str, Any]], n_jobs: int) -> List[Dict[str, Any]]:
    if not tasks:
        return []
    worker_count = max(1, min(int(n_jobs), len(tasks)))
    if worker_count == 1:
        init_score_worker(template_bank)
        return [score_task(task) for task in tasks]
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=worker_count, initializer=init_score_worker, initargs=(template_bank,)) as executor:
        future_to_idx = {executor.submit(score_task, task): idx for idx, task in enumerate(tasks)}
        buffered: Dict[int, Dict[str, Any]] = {}
        for future in as_completed(future_to_idx):
            buffered[future_to_idx[future]] = future.result()
        for idx in sorted(buffered):
            rows.append(buffered[idx])
    return rows


def build_scoring_tasks(
    rows: Sequence[Dict[str, Any]],
    raw_features: Dict[str, np.ndarray],
    split: str,
    age: str,
    act: int,
    template_strategies: Sequence[str],
    label_pools: Sequence[str],
    aggregations: Sequence[str],
    score_mode: str,
    score_max_time_len: int,
    alpha: float,
    softmin_beta: float,
) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: str(r["id"])):
        sid = str(row["id"])
        if sid not in raw_features:
            continue
        for strategy in template_strategies:
            for pool in label_pools:
                for aggregation in aggregations:
                    tasks.append(
                        {
                            "sample_id": sid,
                            "age_group": age,
                            "action": int(act),
                            "split": split,
                            "ground_truth_label": int(row["label_index"]),
                            "ground_truth_label_name": label_name(row),
                            "raw_feature": raw_features[sid],
                            "template_strategy": strategy,
                            "label_pool": pool,
                            "template_aggregation": aggregation,
                            "score_mode": score_mode,
                            "score_max_time_len": int(score_max_time_len),
                            "alpha": float(alpha),
                            "softmin_beta": float(softmin_beta),
                        }
                    )
    return tasks


def evaluate_split_external(
    data_root: str,
    split: str,
    ages: Sequence[str],
    acts: Sequence[int],
    mapping: Dict[str, int],
    template_bank: Dict[Tuple[str, int, str, str], Dict[str, Any]],
    template_strategies: Sequence[str],
    label_pools: Sequence[str],
    aggregations: Sequence[str],
    score_mode: str,
    score_max_time_len: int,
    alpha: float,
    softmin_beta: float,
    n_jobs: int,
    progress_every: int,
    logger: ProgressLogger,
) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    groups = [(age, act) for age in ages for act in acts]
    stage_start = time.perf_counter()
    for idx, (age, act) in enumerate(groups, start=1):
        group_start = time.perf_counter()
        rows = prepare_rows(data_root, age, int(act), split)
        logger.log(f"{split} {age}/{act}: loaded rows={len(rows)}")
        raw_features = extract_raw_features(rows, mapping)
        tasks = build_scoring_tasks(
            rows=rows,
            raw_features=raw_features,
            split=split,
            age=age,
            act=int(act),
            template_strategies=template_strategies,
            label_pools=label_pools,
            aggregations=aggregations,
            score_mode=score_mode,
            score_max_time_len=score_max_time_len,
            alpha=alpha,
            softmin_beta=softmin_beta,
        )
        logger.log(
            f"{split} {age}/{act}: scoring tasks={len(tasks)} n_jobs={min(max(1, int(n_jobs)), max(1, len(tasks)))}"
        )
        task_start = time.perf_counter()
        task_rows = run_tasks(tasks, template_bank, n_jobs=n_jobs)
        if task_rows:
            frames.append(pd.DataFrame(task_rows))
        logger.log(f"{split} {age}/{act}: done elapsed={format_duration(time.perf_counter() - group_start)}")
        if idx == 1 or idx == len(groups) or (progress_every > 0 and idx % progress_every == 0):
            logger.progress(f"{split} groups", idx, len(groups), stage_start)
        del raw_features
        del tasks
        logger.log(f"{split} {age}/{act}: scoring elapsed={format_duration(time.perf_counter() - task_start)}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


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
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "balanced_accuracy": float(np.nanmean([sensitivity, specificity])),
        "ppv": float(ppv),
        "npv": float(npv),
    }


def fit_positive_linear_calibration(df: pd.DataFrame) -> Dict[str, float]:
    x = df["raw_score"].astype(float).to_numpy()
    y = df["ground_truth_label"].astype(float).to_numpy()
    mask = np.isfinite(x) & np.isfinite(y)
    if np.sum(mask) < 2 or float(np.var(x[mask])) <= 1e-12:
        return {"intercept": float(np.mean(y[mask]) if np.any(mask) else 0.0), "slope": 0.0}
    xv = x[mask]
    yv = y[mask]
    slope = float(np.cov(xv, yv, bias=True)[0, 1] / (np.var(xv) + 1e-12))
    slope = max(0.0, slope)
    return {"intercept": float(np.mean(yv) - slope * np.mean(xv)), "slope": slope}


def apply_calibration(values: pd.Series, calibration: Dict[str, float]) -> pd.Series:
    out = calibration["intercept"] + calibration["slope"] * values.astype(float)
    return out.clip(lower=min(LABELS), upper=max(LABELS))


def choose_binary_threshold(df: pd.DataFrame) -> Dict[str, float]:
    scores = df["raw_score"].astype(float).to_numpy()
    y_altered = (df["ground_truth_label"].astype(int).to_numpy() == min(LABELS)).astype(int)
    best: Dict[str, float] = {"threshold": float(np.nanmedian(scores)), "balanced_accuracy": -np.inf}
    for threshold in threshold_candidates(scores):
        pred_altered = (scores < threshold).astype(int)
        metrics = binary_confusion(y_altered, pred_altered)
        value = metrics["balanced_accuracy"]
        if np.isfinite(value) and value > best["balanced_accuracy"]:
            best = {"threshold": float(threshold), **metrics}
    return best


def choose_ordinal_thresholds(df: pd.DataFrame) -> Dict[str, float]:
    scores = df["raw_score"].astype(float).to_numpy()
    y = df["ground_truth_label"].astype(int).to_numpy()
    candidates = threshold_candidates(scores)
    if candidates.size < 2 or cohen_kappa_score is None:
        return {
            "threshold_low_mid": float(np.nanpercentile(scores, 33)),
            "threshold_mid_high": float(np.nanpercentile(scores, 66)),
            "weighted_kappa": np.nan,
        }
    max_candidates = 150
    if candidates.size > max_candidates:
        candidates = candidates[np.linspace(0, candidates.size - 1, max_candidates, dtype=int)]
    low, mid, high = LABELS
    best = {"threshold_low_mid": float(candidates[0]), "threshold_mid_high": float(candidates[-1]), "weighted_kappa": -np.inf}
    for i, t1 in enumerate(candidates[:-1]):
        for t2 in candidates[i + 1 :]:
            pred = np.where(scores < t1, low, np.where(scores < t2, mid, high))
            value = float(cohen_kappa_score(y, pred, weights="quadratic"))
            if np.isfinite(value) and value > best["weighted_kappa"]:
                best = {"threshold_low_mid": float(t1), "threshold_mid_high": float(t2), "weighted_kappa": value}
    return best


def apply_rules(
    df: pd.DataFrame,
    calibration: Dict[str, float],
    binary_rule: Dict[str, float],
    ordinal_rule: Dict[str, float],
) -> pd.DataFrame:
    out = df.copy()
    out["calibrated_score"] = apply_calibration(out["raw_score"], calibration)
    out["predicted_binary_label"] = np.where(out["raw_score"].astype(float) < binary_rule["threshold"], "altered", "adequate")
    values = out["raw_score"].astype(float)
    low, mid, high = LABELS
    out["predicted_3class_label"] = np.where(
        values < ordinal_rule["threshold_low_mid"],
        low,
        np.where(values < ordinal_rule["threshold_mid_high"], mid, high),
    )
    out["predicted_3class_label_name"] = out["predicted_3class_label"].map(
        lambda x: LABEL_NAME_FALLBACK.get(int(x), str(int(x))) if pd.notna(x) else ""
    )
    out["ground_truth_binary_label"] = np.where(out["ground_truth_label"].astype(int) == min(LABELS), "altered", "adequate")
    return out


def continuous_metrics(df: pd.DataFrame) -> Dict[str, float]:
    gt = df["ground_truth_label"].astype(float)
    raw = df["raw_score"].astype(float)
    cal = df["calibrated_score"].astype(float)
    spearman = float(gt.corr(raw, method="spearman")) if len(df) > 1 else np.nan
    mae = float(np.mean(np.abs(gt - cal))) if len(df) else np.nan
    return {
        "n": int(len(df)),
        "spearman": spearman,
        "spearman_raw": spearman,
        "mae_calibrated": mae,
    }


def binary_metrics(df: pd.DataFrame) -> Dict[str, float]:
    y_altered = (df["ground_truth_label"].astype(int).to_numpy() == min(LABELS)).astype(int)
    pred_altered = (df["predicted_binary_label"].to_numpy() == "altered").astype(int)
    out = binary_confusion(y_altered, pred_altered)
    score_for_altered = -df["raw_score"].astype(float).to_numpy()
    if len(np.unique(y_altered)) == 2 and roc_auc_score is not None:
        out["auroc"] = float(roc_auc_score(y_altered, score_for_altered))
        out["auprc"] = float(average_precision_score(y_altered, score_for_altered)) if average_precision_score else np.nan
    else:
        out["auroc"] = np.nan
        out["auprc"] = np.nan
    return out


def ordinal_metrics(df: pd.DataFrame) -> Dict[str, float]:
    if cohen_kappa_score is None or df.empty:
        return {"weighted_kappa": np.nan}
    y_true = df["ground_truth_label"].astype(int).to_numpy()
    y_pred = df["predicted_3class_label"].astype(int).to_numpy()
    if len(np.unique(y_true)) < 2 or len(np.unique(y_pred)) < 2:
        return {"weighted_kappa": np.nan}
    return {"weighted_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))}


def summarize_metrics(df: pd.DataFrame) -> Dict[str, float]:
    out = continuous_metrics(df)
    out.update(binary_metrics(df))
    out.update(ordinal_metrics(df))
    return out


def config_columns() -> List[str]:
    return ["template_strategy", "label_pool", "template_aggregation", "score_mode", "anomaly_aware_on_off"]


def prepare_validation_rules(valid_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[Tuple[str, str, str, str, str], Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    rules: Dict[Tuple[str, str, str, str, str], Dict[str, Any]] = {}
    for key, group in valid_df.groupby(config_columns(), sort=True):
        calibration = fit_positive_linear_calibration(group)
        binary_rule = choose_binary_threshold(group)
        ordinal_rule = choose_ordinal_thresholds(group)
        enriched = apply_rules(group, calibration, binary_rule, ordinal_rule)
        metrics = summarize_metrics(enriched)
        rules[tuple(str(x) for x in key)] = {
            "calibration": calibration,
            "binary_threshold": binary_rule,
            "ordinal_thresholds": ordinal_rule,
        }
        row = {col: val for col, val in zip(config_columns(), key)}
        row.update(metrics)
        row.update(
            {
                "calibration_intercept": calibration["intercept"],
                "calibration_slope": calibration["slope"],
                "binary_threshold": binary_rule["threshold"],
                "threshold_low_mid": ordinal_rule["threshold_low_mid"],
                "threshold_mid_high": ordinal_rule["threshold_mid_high"],
            }
        )
        rows.append(row)
    return pd.DataFrame(rows), rules


def select_primary_config(validation_metrics: pd.DataFrame, primary_metric: str) -> Dict[str, Any]:
    metric_col = "spearman_raw" if primary_metric == "spearman" else "balanced_accuracy"
    df = validation_metrics.copy()
    df["_metric"] = df[metric_col].fillna(-np.inf)
    df["_tie_balanced"] = df["balanced_accuracy"].fillna(-np.inf)
    df["_tie_spearman"] = df["spearman_raw"].fillna(-np.inf)
    df["_tie_mae"] = df["mae_calibrated"].fillna(np.inf)
    df = df.sort_values(
        ["_metric", "_tie_balanced", "_tie_spearman", "_tie_mae", "template_strategy", "label_pool", "template_aggregation"],
        ascending=[False, False, False, True, True, True, True],
    )
    row = df.iloc[0].to_dict()
    selected = {col: str(row[col]) for col in config_columns()}
    selected.update({"primary_metric": primary_metric, "validation_metric_value": safe_float(row[metric_col])})
    return selected


def metric_rows_by_scope(df: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    if not by:
        return pd.DataFrame([{"scope": "global", **summarize_metrics(df)}])
    rows: List[Dict[str, Any]] = []
    for key, group in df.groupby(list(by), sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        row = {col: value for col, value in zip(by, key)}
        row.update(summarize_metrics(group))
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


def save_roc_plot(df: pd.DataFrame, out_png: Path) -> None:
    y = (df["ground_truth_label"].astype(int).to_numpy() == min(LABELS)).astype(int)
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
    ax.set_xlabel("Human quality label")
    ax.set_ylabel("Raw score")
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
    ax.set_xlabel("Raw score")
    ax.set_ylabel("Human label scale")
    ax.set_title("Calibration")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def score_orientation_by_label(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, group in df.groupby("ground_truth_label", sort=True):
        rows.append(
            {
                "label": int(label),
                "label_name": LABEL_NAME_FALLBACK.get(int(label), str(label)),
                "n": int(len(group)),
                "score_mean": float(group["raw_score"].mean()),
                "score_median": float(group["raw_score"].median()),
            }
        )
    return pd.DataFrame(rows)


def score_orientation_by_scope(df: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for key, group in df.groupby(by, sort=True):
        spearman = float(group["ground_truth_label"].corr(group["raw_score"], method="spearman")) if len(group) > 1 else np.nan
        rows.append(
            {
                by: key,
                "n": int(len(group)),
                "spearman": spearman,
                "score_higher_means_better": bool(np.isfinite(spearman) and spearman >= 0),
                "score_mean_bad": float(group.loc[group["ground_truth_label"] == 0, "raw_score"].mean()),
                "score_mean_good": float(group.loc[group["ground_truth_label"] == 1, "raw_score"].mean()),
                "score_mean_perfect": float(group.loc[group["ground_truth_label"] == 2, "raw_score"].mean()),
            }
        )
    return pd.DataFrame(rows)


def write_summary(
    out_dir: Path,
    selected: Dict[str, Any],
    test_global: Dict[str, float],
    validation_metrics: pd.DataFrame,
    test_df: pd.DataFrame,
    orientation_label: pd.DataFrame,
    orientation_action: pd.DataFrame,
    orientation_age: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    fp = int(np.sum((test_df["ground_truth_binary_label"] == "adequate") & (test_df["predicted_binary_label"] == "altered")))
    fn = int(np.sum((test_df["ground_truth_binary_label"] == "altered") & (test_df["predicted_binary_label"] == "adequate")))
    problematic = metric_rows_by_scope(test_df, by=["age_group", "action"]).sort_values("balanced_accuracy", ascending=True).head(5)
    lines = [
        "# External QC-Tiered Medoid Clinical Evaluation",
        "",
        "## 1. What Was Evaluated",
        "",
        "This run evaluates external QC-tiered medoid templates for DTW-DIANA against human quality labels.",
        "",
        "## 2. External Templates",
        "",
        f"- Template source: `external_qc_tiered`",
        f"- Templates dir: `{args.templates_dir}`",
        "- Templates were loaded from artifacts; no internal template reconstruction was performed.",
        "- Validation/test feature transforms were loaded from `feature_transform.json`; no valid/test transform fitting was performed.",
        "",
        "## 3. Validation-Selected Configuration",
        "",
        f"- Primary metric: `{selected['primary_metric']}`",
        f"- Template strategy: `{selected['template_strategy']}`",
        f"- Label pool: `{selected['label_pool']}`",
        f"- Multi-template aggregation: `{selected['template_aggregation']}`",
        f"- Score mode: `{selected['score_mode']}`",
        f"- Anomaly-aware: `{selected['anomaly_aware_on_off']}`",
        f"- Validation metric value: `{selected['validation_metric_value']:.6f}`",
        "",
        "## 4. Template Strategy",
        "",
        f"The selected template strategy was `{selected['template_strategy']}`.",
        "",
        "## 5. Label Pool",
        "",
        f"The selected label pool was `{selected['label_pool']}`.",
        "",
        "## 6. Multi-Template Aggregation",
        "",
        f"The selected aggregation was `{selected['template_aggregation']}`. `topk_min` uses the best matching medoid by lowest average DTW local distance.",
        "",
        "## 7. Final Test Performance",
        "",
        f"- n: `{int(test_global.get('n', 0))}`",
        f"- Spearman: `{test_global.get('spearman_raw', np.nan):.4f}`",
        f"- MAE calibrated: `{test_global.get('mae_calibrated', np.nan):.4f}`",
        f"- Weighted kappa: `{test_global.get('weighted_kappa', np.nan):.4f}`",
        f"- Balanced accuracy: `{test_global.get('balanced_accuracy', np.nan):.4f}`",
        f"- Sensitivity: `{test_global.get('sensitivity', np.nan):.4f}`",
        f"- Specificity: `{test_global.get('specificity', np.nan):.4f}`",
        f"- PPV: `{test_global.get('ppv', np.nan):.4f}`",
        f"- NPV: `{test_global.get('npv', np.nan):.4f}`",
        f"- AUROC: `{test_global.get('auroc', np.nan):.4f}`",
        f"- AUPRC: `{test_global.get('auprc', np.nan):.4f}`",
        "",
        "## 8. Consistency By Action",
        "",
        "See `test_metrics_by_action.csv` and `score_orientation_by_action.csv`.",
        "",
        "## 9. Consistency By Age",
        "",
        "See `test_metrics_by_age_group.csv` and `score_orientation_by_age.csv`.",
        "",
        "## 10. Problematic Age/Action Groups",
        "",
    ]
    if problematic.empty:
        lines.append("No age/action subgroup metrics were available.")
    else:
        for _, row in problematic.iterrows():
            lines.append(
                f"- `{row['age_group']}/{int(row['action'])}`: n={int(row['n'])}, "
                f"balanced_accuracy={row['balanced_accuracy']:.4f}, spearman={row['spearman_raw']:.4f}"
            )
    lines.extend(
        [
            "",
            "## 11. Score Orientation",
            "",
            "Score orientation is reported in `score_orientation_by_label.csv`, `score_orientation_by_action.csv`, and `score_orientation_by_age.csv`.",
            "For `base_no_qt`, higher score is intended to mean closer to the QC-tiered template and therefore better technical/clinical quality alignment.",
            "",
            "## 12. False Positives And False Negatives",
            "",
            f"- False positives, adequate labeled as altered: `{fp}`.",
            f"- False negatives, altered labeled as adequate: `{fn}`.",
            "",
            "## 13. Screening Interpretation",
            "",
            "Sensitivity/specificity should be interpreted as preliminary decision-support behavior, not standalone diagnosis.",
            "",
            "## 14. Methodological Limitations",
            "",
            "- The run evaluates 2D transformed pose features only.",
            "- No 3D lifting was implemented.",
            "- `base_no_qt` does not apply QAQA q/t gating.",
            "- `t=1` in the QAQA paper is a cheating/no-scoring special case, not a baseline no-anomaly setting.",
            "- Test was used only once after validation selected strategy, label pool, calibration, and thresholds.",
            "",
            "## 15. Next Experimental Version",
            "",
            "Whether these medoids justify the next version depends on the held-out test metrics and subgroup stability above.",
            "",
            "## 16. Minimal Recommended Next Change",
            "",
            "Inspect subgroups with inverted score orientation or weak sensitivity/specificity before changing the core DTW/QAQA implementation.",
        ]
    )
    (out_dir / "clinical_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Evaluate external QC-tiered medoid templates without rebuilding templates")
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--templates_dir", type=str, required=True)
    parser.add_argument("--template_strategy", type=str, default="medoid_k1_QC,medoid_k3_QC,medoid_k5_QC")
    parser.add_argument("--label_pool", type=str, default="good_perfect,perfect_only")
    parser.add_argument("--template_aggregation", type=str, default=DEFAULT_TEMPLATE_AGGREGATION)
    parser.add_argument("--feature_variant", type=str, default="clip_robust_iqr")
    parser.add_argument("--score_mode", choices=["base_no_qt"], default="base_no_qt")
    parser.add_argument("--anomaly", choices=["off"], default="off")
    parser.add_argument("--age", type=str, default="all")
    parser.add_argument("--acts", type=str, default="all")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--primary_metric", choices=["spearman", "balanced_accuracy"], default="spearman")
    parser.add_argument("--n_jobs", type=int, default=1)
    parser.add_argument("--progress_every", type=int, default=100)
    parser.add_argument("--score_max_time_len", type=int, default=96)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--softmin_beta", type=float, default=1.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = ProgressLogger(out_dir)
    logger.log("external QC-tiered medoid clinical evaluation started")

    ages = parse_ages(args.age)
    acts = parse_acts(args.acts)
    template_strategies = parse_csv_list(args.template_strategy)
    label_pools = parse_csv_list(args.label_pool)
    aggregations = parse_csv_list(args.template_aggregation)
    allowed_aggs = {"topk_min", "topk_mean", "topk_softmin"}
    bad_aggs = [x for x in aggregations if x not in allowed_aggs]
    if bad_aggs:
        raise ValueError(f"Unsupported template aggregation(s): {bad_aggs}")
    if args.anomaly != "off":
        raise ValueError("This runner supports only anomaly=off for the primary external medoid evaluation")

    schema = detect_dataset_schema(Path(args.data_root), ages, acts)
    mapping = build_joint_mapping(schema)
    write_json(out_dir / "schema.json", schema)

    template_bank, external_meta = load_external_template_bank(
        templates_dir=Path(args.templates_dir),
        ages=ages,
        acts=acts,
        label_pools=label_pools,
        template_strategies=template_strategies,
        feature_variant=args.feature_variant,
    )
    external_meta.to_csv(out_dir / "external_template_metadata.csv", index=False)

    run_config = {
        **vars(args),
        "template_source": "external_qc_tiered",
        "templates_feature_space": "clip_robust_iqr transformed feature sequences saved in medoid .npy files",
        "no_internal_template_reconstruction": True,
        "build_template_bank_used": False,
        "valid_test_transform_fitting": False,
        "score_definition": "base_no_qt = exp(-alpha * avg_med), where avg_med is the mean local DTW distance",
        "q_t_gating": "off",
        "qaqa_t_equals_1_note": "t=1 in the QAQA paper is a cheating/no-scoring special case, not a no-anomaly baseline.",
        "parallel_backend": "ProcessPoolExecutor" if int(args.n_jobs) > 1 else "serial",
        "parallelized_stage": "sample/config scoring",
        "deterministic_results": True,
        "random_seed": None,
        "template_aggregations_evaluated": aggregations,
    }
    write_json(out_dir / "run_config.json", run_config)
    logger.log(f"loaded external template configs={len(template_bank)}")

    logger.log("validation scoring started")
    valid_raw = evaluate_split_external(
        data_root=args.data_root,
        split="valid",
        ages=ages,
        acts=acts,
        mapping=mapping,
        template_bank=template_bank,
        template_strategies=template_strategies,
        label_pools=label_pools,
        aggregations=aggregations,
        score_mode=args.score_mode,
        score_max_time_len=int(args.score_max_time_len),
        alpha=float(args.alpha),
        softmin_beta=float(args.softmin_beta),
        n_jobs=int(args.n_jobs),
        progress_every=int(args.progress_every),
        logger=logger,
    )
    if valid_raw.empty:
        raise RuntimeError("No validation predictions were generated")
    valid_raw.to_csv(out_dir / "validation_predictions_raw.csv", index=False)
    validation_metrics, rules = prepare_validation_rules(valid_raw)
    validation_metrics.to_csv(out_dir / "validation_model_comparison.csv", index=False)
    selected = select_primary_config(validation_metrics, primary_metric=args.primary_metric)
    selected_key = tuple(str(selected[col]) for col in config_columns())
    selected_rules = rules[selected_key]
    write_json(
        out_dir / "selection_rule.json",
        {
            **selected,
            "calibration": selected_rules["calibration"],
            "binary_threshold": selected_rules["binary_threshold"],
            "ordinal_thresholds": selected_rules["ordinal_thresholds"],
        },
    )
    logger.log(f"selected on validation: {selected}")

    logger.log("test scoring started")
    test_raw = evaluate_split_external(
        data_root=args.data_root,
        split="test",
        ages=ages,
        acts=acts,
        mapping=mapping,
        template_bank=template_bank,
        template_strategies=[selected["template_strategy"]],
        label_pools=[selected["label_pool"]],
        aggregations=[selected["template_aggregation"]],
        score_mode=selected["score_mode"],
        score_max_time_len=int(args.score_max_time_len),
        alpha=float(args.alpha),
        softmin_beta=float(args.softmin_beta),
        n_jobs=int(args.n_jobs),
        progress_every=int(args.progress_every),
        logger=logger,
    )
    if test_raw.empty:
        raise RuntimeError("No test predictions were generated")
    test_df = apply_rules(test_raw, selected_rules["calibration"], selected_rules["binary_threshold"], selected_rules["ordinal_thresholds"])

    basic_cols = [
        "sample_id",
        "age_group",
        "action",
        "split",
        "ground_truth_label",
        "ground_truth_label_name",
        "ground_truth_binary_label",
        "raw_score",
        "calibrated_score",
        "predicted_binary_label",
        "predicted_3class_label",
        "predicted_3class_label_name",
        "score_mode",
        "template_strategy",
        "label_pool",
        "template_aggregation",
        "anomaly_aware_on_off",
        "selected_qc_tier",
        "selected_candidates",
    ]
    test_df[basic_cols].to_csv(out_dir / "per_sample_predictions.csv", index=False)
    test_df.to_csv(out_dir / "per_sample_predictions_with_technical_appendix.csv", index=False)

    global_metrics = metric_rows_by_scope(test_df, by=[])
    by_action = metric_rows_by_scope(test_df, by=["action"])
    by_age = metric_rows_by_scope(test_df, by=["age_group"])
    by_age_action = metric_rows_by_scope(test_df, by=["age_group", "action"])
    global_metrics.to_csv(out_dir / "test_metrics_global.csv", index=False)
    by_action.to_csv(out_dir / "test_metrics_by_action.csv", index=False)
    by_age.to_csv(out_dir / "test_metrics_by_age_group.csv", index=False)
    by_age_action.to_csv(out_dir / "test_metrics_by_age_action.csv", index=False)

    orientation_label = score_orientation_by_label(test_df)
    orientation_action = score_orientation_by_scope(test_df, "action")
    orientation_age = score_orientation_by_scope(test_df, "age_group")
    orientation_label.to_csv(out_dir / "score_orientation_by_label.csv", index=False)
    orientation_action.to_csv(out_dir / "score_orientation_by_action.csv", index=False)
    orientation_age.to_csv(out_dir / "score_orientation_by_age.csv", index=False)

    save_confusion_matrix(test_df, out_dir / "confusion_matrix.csv", out_dir / "confusion_matrix.png")
    save_roc_plot(test_df, out_dir / "roc_curve.png")
    save_score_boxplot(test_df, out_dir / "score_vs_label_boxplot.png")
    save_calibration_plot(test_df, out_dir / "calibration_plot.png")

    write_summary(
        out_dir=out_dir,
        selected=selected,
        test_global=global_metrics.iloc[0].to_dict(),
        validation_metrics=validation_metrics,
        test_df=test_df,
        orientation_label=orientation_label,
        orientation_action=orientation_action,
        orientation_age=orientation_age,
        args=args,
    )
    logger.log("external QC-tiered medoid clinical evaluation finished")
    print(f"Clinical evaluation written to: {out_dir}")
    print(f"Selected: {selected}")


if __name__ == "__main__":
    main()
