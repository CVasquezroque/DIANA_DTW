import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from common import (
    ANGLE_DEFINITION_MAP,
    BODY25_JOINTS,
    angle_points_from_pose,
    build_sample_to_ref_map,
    configure_ffmpeg,
    degrees_if_finite,
    draw_pose_frame,
    dtw_mean_distance,
    edge_color,
    extract_interpretable_bundle,
    extract_pipeline_features,
    find_json_path,
    load_mapping_for_action,
    load_raw_sequence,
    normalized_feature_curves,
    save_pose_video,
)

ROOT = THIS_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dhlab22.adapter import load_samples


ACTION_DESCRIPTIONS: Dict[Tuple[str, int], str] = {
    ("A", 1): "Climb stairs one by one without holding rail.",
    ("A", 2): "Go down stairs one by one without holding.",
    ("A", 3): "Raise arms and throw ball over head while standing.",
    ("A", 4): "Stand on one foot for one second without support.",
    ("B", 1): "Stand on one foot for more than three seconds.",
    ("B", 2): "Hop 2-3 steps on one foot.",
    ("B", 3): "Put feet together and make a big jump.",
    ("B", 4): "Receive a big ball using both arms and chest.",
    ("C", 1): "Stop a rolling ball with feet.",
    ("C", 2): "Bounce a ball on the floor once.",
    ("C", 3): "Jump over a rope tied below knees.",
    ("C", 4): "Jump rope once.",
}

DEFAULT_LABEL_NAMES = {"2": "Perfect", "1": "Good", "0": "Bad", "-1": "Unknown"}
CASE_TARGETS = [("close", 0.10), ("typical", 0.50), ("distant", 0.90)]


def parse_bool(x: str) -> bool:
    return str(x).strip().lower() in {"1", "true", "yes", "y", "on"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Build clinician-facing QAQA/DTW comparison package")
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--template_root", type=str, default="artifacts/templates")
    p.add_argument("--ages", type=str, default="A,B,C")
    p.add_argument("--split", type=str, default="valid")
    p.add_argument("--strategy", type=str, default="medoid")
    p.add_argument("--cases_per_age", type=int, default=3)
    p.add_argument("--selection_mode", type=str, default="age_triplet", choices=["age_triplet", "per_action"])
    p.add_argument("--curve_points", type=int, default=140)
    p.add_argument("--fps", type=int, default=14)
    p.add_argument("--out_dir", type=str, default="results/clinician_demo")
    p.add_argument("--cache_dir", type=str, default="")
    p.add_argument("--overwrite", type=str, default="false")
    return p.parse_args()


def rank_percentiles(values: Sequence[float]) -> List[float]:
    vals = np.asarray(values, dtype=np.float64)
    order = np.argsort(vals)
    out = np.zeros((len(vals),), dtype=np.float64)
    denom = max(1, len(vals) - 1)
    for rank, idx in enumerate(order):
        out[idx] = rank / denom
    return out.tolist()


def label_name(label_index: int, label_names: Dict[str, str]) -> str:
    return str(label_names.get(str(int(label_index)), DEFAULT_LABEL_NAMES.get(str(int(label_index)), str(label_index))))


def get_template_meta(template_root: Path, age: str, act: int, strategy: str) -> Dict[str, object]:
    path = template_root / age / str(act) / f"{strategy}_template.json"
    if not path.exists():
        raise FileNotFoundError(f"Template metadata missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_reference_info(
    ref_cache: Dict[Tuple[str, int], Dict[str, object]],
    data_root: Path,
    template_root: Path,
    age: str,
    act: int,
    strategy: str,
) -> Dict[str, object]:
    key = (age, int(act))
    if key in ref_cache:
        return ref_cache[key]

    template_meta = get_template_meta(template_root, age, act, strategy)
    ref_id = str(template_meta["template_id_primary"])
    ref_path = find_json_path(str(data_root), age, int(act), ref_id, ["train", "valid", "test"])
    mapping = load_mapping_for_action(str(data_root), age, int(act))
    ref_kp, ref_conf = load_raw_sequence(ref_path)
    pipe = extract_pipeline_features(ref_kp, ref_conf, mapping, target_len=None)
    bundle = extract_interpretable_bundle(ref_kp, ref_conf, mapping, target_len=None)
    label_names = dict(DEFAULT_LABEL_NAMES)
    label_names.update({str(k): str(v) for k, v in dict(template_meta.get("label_names", {})).items()})

    info = {
        "age": age,
        "act": int(act),
        "reference_id": ref_id,
        "reference_path": str(ref_path),
        "mapping": mapping,
        "pipe_features": np.asarray(pipe, dtype=np.float32),
        "bundle": bundle,
        "template_meta": template_meta,
        "label_names": label_names,
        "action_description": ACTION_DESCRIPTIONS.get((age, int(act)), f"Action {act}"),
    }
    ref_cache[key] = info
    return info


def compute_focus_differences(
    sample_flat: np.ndarray,
    ref_flat: np.ndarray,
    feature_names: Sequence[str],
    path: Sequence[Tuple[int, int]],
) -> List[Dict[str, float]]:
    if not path:
        n = min(len(sample_flat), len(ref_flat))
        diffs = np.abs(sample_flat[:n] - ref_flat[:n])
    else:
        pairs = []
        for i, j in path:
            if 0 <= i < sample_flat.shape[0] and 0 <= j < ref_flat.shape[0]:
                pairs.append(np.abs(sample_flat[i] - ref_flat[j]))
        if not pairs:
            diffs = np.zeros((1, sample_flat.shape[1]), dtype=np.float32)
        else:
            diffs = np.asarray(pairs, dtype=np.float32)
    mae = np.nanmean(diffs, axis=0)
    combined = np.vstack([sample_flat, ref_flat])
    scale = np.nanpercentile(combined, 95, axis=0) - np.nanpercentile(combined, 5, axis=0)
    scale = np.where(np.abs(scale) > 1e-6, scale, np.nanstd(combined, axis=0))
    scale = np.where(np.abs(scale) > 1e-6, scale, 1.0)
    normalized = mae / scale
    rows = []
    for idx, name in enumerate(feature_names):
        rows.append(
            {
                "feature_name": str(name),
                "mae": float(mae[idx]),
                "normalized_error": float(normalized[idx]),
            }
        )
    rows.sort(key=lambda x: (-x["normalized_error"], -x["mae"], x["feature_name"]))
    return rows


def build_metrics_for_action(
    data_root: Path,
    template_root: Path,
    strategy: str,
    age: str,
    act: int,
    split: str,
    cache_dir: Path,
    overwrite: bool,
    ref_cache: Dict[Tuple[str, int], Dict[str, object]],
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    cache_path = cache_dir / f"{age}{act}_{split}_metrics.json"
    ref_info = ensure_reference_info(ref_cache, data_root, template_root, age, act, strategy)
    if cache_path.exists() and not overwrite:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        return payload["rows"], ref_info

    samples = load_samples(str(data_root), age, int(act), split)
    rows: List[Dict[str, object]] = []
    ref_feat = ref_info["pipe_features"]
    mapping = ref_info["mapping"]
    for sample in samples:
        sample_id = str(sample["id"])
        feat = extract_pipeline_features(sample["keypoints"], sample.get("conf"), mapping, target_len=None)
        dist, path, med = dtw_mean_distance(feat, ref_feat)
        mean_local = float(np.mean(med) if med else np.inf)
        similarity = float(math.exp(-mean_local)) if np.isfinite(mean_local) else 0.0
        rows.append(
            {
                "sample_id": sample_id,
                "age": age,
                "act": int(act),
                "split": split,
                "label_index": int(sample.get("label_index", -1)),
                "distance_mean": mean_local,
                "distance_total": float(dist),
                "similarity": similarity,
                "path_len": int(len(path)),
                "sample_len": int(feat.shape[0]),
                "reference_id": ref_info["reference_id"],
                "reference_len": int(ref_feat.shape[0]),
            }
        )

    percentiles = rank_percentiles([float(r["distance_mean"]) for r in rows])
    order = np.argsort([float(r["distance_mean"]) for r in rows])
    for rank, idx in enumerate(order, 1):
        rows[int(idx)]["distance_rank"] = int(rank)
        rows[int(idx)]["distance_percentile"] = float(percentiles[int(idx)])
        rows[int(idx)]["closeness_score"] = float(1.0 - percentiles[int(idx)])
        rows[int(idx)]["label_name"] = label_name(int(rows[int(idx)]["label_index"]), ref_info["label_names"])

    payload = {"age": age, "act": int(act), "split": split, "rows": rows}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return rows, ref_info


def choose_cases_for_age(rows: List[Dict[str, object]], cases_per_age: int) -> List[Dict[str, object]]:
    selected: List[Dict[str, object]] = []
    used_ids = set()
    used_acts = set()
    targets = CASE_TARGETS[: max(1, int(cases_per_age))]
    for case_name, target in targets:
        ordered = sorted(
            rows,
            key=lambda r: (
                abs(float(r["distance_percentile"]) - target),
                1 if int(r["act"]) in used_acts else 0,
                float(r["distance_percentile"]),
                str(r["sample_id"]),
            ),
        )
        pick = None
        for row in ordered:
            if str(row["sample_id"]) in used_ids:
                continue
            if int(row["act"]) not in used_acts:
                pick = dict(row)
                break
        if pick is None:
            for row in ordered:
                if str(row["sample_id"]) not in used_ids:
                    pick = dict(row)
                    break
        if pick is None:
            continue
        pick["case_type"] = case_name
        selected.append(pick)
        used_ids.add(str(pick["sample_id"]))
        used_acts.add(int(pick["act"]))
    return selected


def choose_one_case_per_action(rows_by_action: Dict[int, List[Dict[str, object]]]) -> List[Dict[str, object]]:
    selected: List[Dict[str, object]] = []
    for act in sorted(rows_by_action.keys()):
        rows = list(rows_by_action[act])
        if not rows:
            continue
        pick = min(
            rows,
            key=lambda r: (
                abs(float(r["distance_percentile"]) - 0.50),
                abs(int(r["label_index"]) - 1),
                float(r["distance_mean"]),
                str(r["sample_id"]),
            ),
        )
        row = dict(pick)
        row["case_type"] = "representative"
        selected.append(row)
    return selected


def save_signal_panel(
    sample_bundle: Dict[str, np.ndarray],
    ref_bundle: Dict[str, np.ndarray],
    top_features: Sequence[Dict[str, float]],
    out_png: Path,
    n_points: int,
) -> None:
    chosen = list(top_features[:6])
    if not chosen:
        return
    names = list(sample_bundle["flat_names"])
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    axes = axes.ravel()
    for ax, item in zip(axes, chosen):
        idx = names.index(item["feature_name"])
        a, b = normalized_feature_curves(sample_bundle["flat"][:, idx], ref_bundle["flat"][:, idx], n_points=n_points)
        x = np.arange(a.shape[0])
        ax.plot(x, a, color="#4da3ff", linewidth=2.0, label="sample")
        ax.plot(x, b, color="#f2994a", linewidth=2.0, label="reference")
        ax.fill_between(x, a, b, color="#f3d54e", alpha=0.18)
        ax.set_title(f"{item['feature_name']} | norm err={item['normalized_error']:.3f}")
        ax.set_xlabel("normalized time")
        ax.grid(alpha=0.3)
    for ax in axes[len(chosen) :]:
        ax.axis("off")
    handles = axes[0].get_legend_handles_labels()
    if handles[0]:
        fig.legend(*handles, loc="upper center", ncol=2, frameon=False)
    fig.suptitle("Biomechanical signal comparison", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def save_dtw_alignment_plot(path: Sequence[Tuple[int, int]], med_path: Sequence[float], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    if path:
        pts = np.asarray(path, dtype=np.int32)
        axes[0].plot(pts[:, 0], pts[:, 1], color="#4da3ff", linewidth=1.4)
        axes[0].scatter(pts[0, 0], pts[0, 1], color="#56ccf2", s=35, label="start")
        axes[0].scatter(pts[-1, 0], pts[-1, 1], color="#eb5757", s=35, label="end")
        axes[0].legend(frameon=False)
    axes[0].set_title("Temporal comparison path (DTW)")
    axes[0].set_xlabel("sample frame")
    axes[0].set_ylabel("reference frame")
    axes[0].grid(alpha=0.3)

    axes[1].plot(np.arange(len(med_path)), med_path, color="#f2994a", linewidth=1.5)
    if med_path:
        peak = int(np.argmax(med_path))
        axes[1].axvline(peak, color="#eb5757", linewidth=1.3, linestyle="--", label="peak mismatch")
        axes[1].legend(frameon=False)
    axes[1].set_title("Local difference along path")
    axes[1].set_xlabel("warped step")
    axes[1].set_ylabel("local distance")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def save_distance_distribution_plot(
    action_rows: Sequence[Dict[str, object]],
    case_row: Dict[str, object],
    out_png: Path,
) -> None:
    distances = np.asarray([float(r["distance_mean"]) for r in action_rows], dtype=np.float32)
    labels = np.asarray([int(r["label_index"]) for r in action_rows], dtype=np.int32)
    case_dist = float(case_row["distance_mean"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].hist(distances, bins=20, color="#4da3ff", alpha=0.75, edgecolor="white")
    axes[0].axvline(case_dist, color="#eb5757", linewidth=2.0, label="selected case")
    axes[0].axvline(np.median(distances), color="#f3d54e", linewidth=1.5, linestyle="--", label="median")
    axes[0].set_title("Distance distribution vs high-quality reference")
    axes[0].set_xlabel("mean local DTW distance")
    axes[0].set_ylabel("count")
    axes[0].grid(alpha=0.3)
    axes[0].legend(frameon=False)

    grouped = []
    tick_labels = []
    for li in sorted(set(labels.tolist())):
        grouped.append(distances[labels == li])
        tick_labels.append(f"label {li}")
    if grouped:
        axes[1].boxplot(grouped, tick_labels=tick_labels, patch_artist=True, boxprops={"facecolor": "#b38cf2", "alpha": 0.45})
    axes[1].axhline(case_dist, color="#eb5757", linewidth=2.0, linestyle="--", label="selected case")
    axes[1].set_title("Distance by clinician label")
    axes[1].set_ylabel("mean local DTW distance")
    axes[1].grid(alpha=0.3)
    axes[1].legend(frameon=False)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def save_phase_comparison(
    sample_seq: np.ndarray,
    ref_seq: np.ndarray,
    sample_frame: int,
    ref_frame: int,
    focus_angle_name: Optional[str],
    sample_angle_deg: float,
    ref_angle_deg: float,
    top_features: Sequence[Dict[str, float]],
    out_png: Path,
) -> None:
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.65])
    ax_sample = fig.add_subplot(gs[0, 0])
    ax_ref = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[1, :])

    highlight_points_s = None
    highlight_edges_s = None
    highlight_points_r = None
    highlight_edges_r = None
    if focus_angle_name:
        A_s, B_s, C_s = angle_points_from_pose(sample_seq[sample_frame], focus_angle_name)
        A_r, B_r, C_r = angle_points_from_pose(ref_seq[ref_frame], focus_angle_name)
        highlight_points_s = [A_s, B_s, C_s]
        highlight_edges_s = [(A_s, B_s), (B_s, C_s)]
        highlight_points_r = [A_r, B_r, C_r]
        highlight_edges_r = [(A_r, B_r), (B_r, C_r)]

    draw_pose_frame(
        ax_sample,
        sample_seq[sample_frame],
        labeled=False,
        highlight_points=highlight_points_s,
        highlight_edges=highlight_edges_s,
        title=f"Sample | frame {sample_frame} | {focus_angle_name or 'focus'}={sample_angle_deg:.1f} deg",
    )
    draw_pose_frame(
        ax_ref,
        ref_seq[ref_frame],
        labeled=False,
        highlight_points=highlight_points_r,
        highlight_edges=highlight_edges_r,
        title=f"Reference | frame {ref_frame} | {focus_angle_name or 'focus'}={ref_angle_deg:.1f} deg",
    )

    chosen = list(top_features[:5])
    ax_bar.barh(
        np.arange(len(chosen)),
        [float(x["normalized_error"]) for x in chosen],
        color=["#eb5757" if i == 0 else "#4da3ff" for i in range(len(chosen))],
        alpha=0.85,
    )
    ax_bar.set_yticks(np.arange(len(chosen)))
    ax_bar.set_yticklabels([str(x["feature_name"]) for x in chosen])
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("normalized error")
    ax_bar.set_title("Most relevant signal differences in this phase")
    ax_bar.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def save_feature_focus_video(
    sample_seq: np.ndarray,
    ref_seq: np.ndarray,
    sample_signal: np.ndarray,
    ref_signal: np.ndarray,
    sample_to_ref: np.ndarray,
    focus_angle_name: str,
    out_mp4: Path,
    fps: int,
) -> None:
    configure_ffmpeg()
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2)
    ax_s_pose = fig.add_subplot(gs[0, 0])
    ax_r_pose = fig.add_subplot(gs[0, 1])
    ax_s_sig = fig.add_subplot(gs[1, 0])
    ax_r_sig = fig.add_subplot(gs[1, 1])

    sample_signal = np.asarray(sample_signal, dtype=np.float32)
    ref_signal = np.asarray(ref_signal, dtype=np.float32)
    xs = np.arange(sample_signal.shape[0])
    xr = np.arange(ref_signal.shape[0])
    ax_s_sig.plot(xs, sample_signal, color="#4da3ff", linewidth=2.0)
    ax_r_sig.plot(xr, ref_signal, color="#f2994a", linewidth=2.0)
    ax_s_sig.set_title(f"Sample signal | angle {focus_angle_name}")
    ax_r_sig.set_title(f"Reference signal | angle {focus_angle_name}")
    for ax in (ax_s_sig, ax_r_sig):
        ax.set_xlabel("frame")
        ax.set_ylabel("degrees")
        ax.grid(alpha=0.3)
    s_cursor = ax_s_sig.axvline(0, color="#eb5757", linewidth=1.8)
    r_cursor = ax_r_sig.axvline(0, color="#eb5757", linewidth=1.8)

    def update(frame_idx: int):
        ref_idx = int(sample_to_ref[min(frame_idx, len(sample_to_ref) - 1)])
        ax_s_pose.clear()
        ax_r_pose.clear()
        A_s, B_s, C_s = angle_points_from_pose(sample_seq[frame_idx], focus_angle_name)
        A_r, B_r, C_r = angle_points_from_pose(ref_seq[ref_idx], focus_angle_name)
        draw_pose_frame(
            ax_s_pose,
            sample_seq[frame_idx],
            labeled=False,
            highlight_points=[A_s, B_s, C_s],
            highlight_edges=[(A_s, B_s), (B_s, C_s)],
            title=f"Sample frame {frame_idx}",
        )
        draw_pose_frame(
            ax_r_pose,
            ref_seq[ref_idx],
            labeled=False,
            highlight_points=[A_r, B_r, C_r],
            highlight_edges=[(A_r, B_r), (B_r, C_r)],
            title=f"Reference frame {ref_idx}",
        )
        s_cursor.set_xdata([frame_idx, frame_idx])
        r_cursor.set_xdata([ref_idx, ref_idx])
        return [s_cursor, r_cursor]

    ani = animation.FuncAnimation(fig, update, frames=sample_seq.shape[0], interval=1000 / max(1, fps), blit=False)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(fps=fps, metadata=dict(artist="DTW-DIANA"), bitrate=2400)
    ani.save(str(out_mp4), writer=writer)
    plt.close(fig)

def save_angle_feature_dictionary(
    data_root: Path,
    template_root: Path,
    strategy: str,
    out_png: Path,
) -> None:
    ref_meta = get_template_meta(template_root, "A", 1, strategy)
    ref_id = str(ref_meta["template_id_primary"])
    ref_path = find_json_path(str(data_root), "A", 1, ref_id, ["train", "valid", "test"])
    kp, conf = load_raw_sequence(ref_path)
    mapping = load_mapping_for_action(str(data_root), "A", 1)
    bundle = extract_interpretable_bundle(kp, conf, mapping, target_len=None)
    seq = kp

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.ravel()
    for idx, angle_name in enumerate(bundle["angle_names"]):
        angle_curve = np.asarray(bundle["joint_angles"][:, idx], dtype=np.float32)
        finite = np.where(np.isfinite(angle_curve))[0]
        if finite.size == 0:
            frame_idx = min(idx, seq.shape[0] - 1)
        else:
            centered = np.abs(angle_curve[finite] - np.nanmedian(angle_curve[finite]))
            frame_idx = int(finite[int(np.argmax(centered))])
        A, B, C = angle_points_from_pose(seq[frame_idx], angle_name)
        A_name, B_name, C_name = ANGLE_DEFINITION_MAP[angle_name]
        draw_pose_frame(
            axes[idx],
            seq[frame_idx],
            labeled=False,
            highlight_points=[A, B, C],
            highlight_edges=[(A, B), (B, C)],
            title=f"{angle_name}: {A_name}-{B_name}-{C_name}\n{degrees_if_finite(angle_curve[frame_idx]):.1f} deg",
        )
    for ax in axes[len(bundle["angle_names"]) :]:
        ax.axis("off")
    fig.suptitle("Dictionary of angle features used in the presentation", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=170)
    plt.close(fig)


def save_age_selection_overview(age: str, rows: Sequence[Dict[str, object]], chosen_ids: Iterable[str], out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    chosen = set(str(x) for x in chosen_ids)
    acts = np.asarray([int(r["act"]) for r in rows], dtype=np.int32)
    pct = np.asarray([float(r["distance_percentile"]) for r in rows], dtype=np.float32)
    labels = np.asarray([int(r["label_index"]) for r in rows], dtype=np.int32)
    cmap = {0: "#eb5757", 1: "#f2c94c", 2: "#27ae60", -1: "#999999"}
    colors = [cmap.get(int(li), "#999999") for li in labels]
    ax.scatter(acts, pct, c=colors, alpha=0.55, s=28, edgecolors="none")
    for row in rows:
        if str(row["sample_id"]) in chosen:
            ax.scatter(
                [int(row["act"])],
                [float(row["distance_percentile"])],
                c="none",
                edgecolors="#111111",
                s=180,
                linewidths=1.8,
                zorder=4,
            )
            ax.text(int(row["act"]) + 0.04, float(row["distance_percentile"]), str(row.get("case_type", "selected")), fontsize=9)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("action")
    ax.set_ylabel("distance percentile within same action")
    ax.set_title(f"Selected clinician cases for age group {age}")
    ax.grid(alpha=0.25)
    legend_handles = [
        mpl.lines.Line2D([], [], marker="o", color="w", markerfacecolor="#27ae60", markersize=8, label="Perfect (2)"),
        mpl.lines.Line2D([], [], marker="o", color="w", markerfacecolor="#f2c94c", markersize=8, label="Good (1)"),
        mpl.lines.Line2D([], [], marker="o", color="w", markerfacecolor="#eb5757", markersize=8, label="Bad (0)"),
        mpl.lines.Line2D([], [], marker="o", color="w", markerfacecolor="#999999", markersize=8, label="Unknown (-1)"),
        mpl.lines.Line2D([], [], marker="o", color="w", markeredgecolor="#111111", markerfacecolor="w", markersize=10, markeredgewidth=1.8, label="Selected case"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8, framealpha=0.85)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def save_action_detail_panels(
    age: str,
    action_lookup: Dict[int, List[Dict[str, object]]],
    selected: Sequence[Dict[str, object]],
    out_png: Path,
) -> None:
    """Per-action panels: each subplot shows one action's distribution with its own reference context."""
    cmap = {0: "#eb5757", 1: "#f2c94c", 2: "#27ae60", -1: "#999999"}
    label_display = {2: "Perfect", 1: "Good", 0: "Bad", -1: "Unknown"}
    selected_map = {str(r["sample_id"]): r for r in selected}
    target_lines = CASE_TARGETS

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.ravel()

    for idx, act in enumerate([1, 2, 3, 4]):
        ax = axes[idx]
        rows = action_lookup.get(act, [])
        if not rows:
            ax.set_title(f"Action {act} — no data")
            ax.axis("off")
            continue

        pct = np.asarray([float(r["distance_percentile"]) for r in rows], dtype=np.float32)
        labels = np.asarray([int(r["label_index"]) for r in rows], dtype=np.int32)
        rng = np.random.RandomState(act)
        jitter = rng.uniform(-0.25, 0.25, size=len(pct))
        colors = [cmap.get(int(li), "#999999") for li in labels]
        ax.scatter(jitter, pct, c=colors, alpha=0.50, s=24, edgecolors="none")

        for case_name, target_pct in target_lines:
            ax.axhline(target_pct, color="#aaaaaa", linewidth=0.9, linestyle=":", zorder=1)
            ax.text(0.38, target_pct + 0.015, case_name, fontsize=7, color="#777777", ha="left")

        act_selected = [r for r in selected if int(r["act"]) == act]
        for row in act_selected:
            ax.scatter(
                [0.0],
                [float(row["distance_percentile"])],
                c="none", edgecolors="#111111", s=200, linewidths=2.0, zorder=5,
            )
            case_label = str(row.get("case_type", "selected"))
            ax.annotate(
                f'{case_label}\n{row["sample_id"]}',
                xy=(0.0, float(row["distance_percentile"])),
                xytext=(0.32, float(row["distance_percentile"])),
                fontsize=7.5, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#555555", lw=0.8),
            )

        desc = ACTION_DESCRIPTIONS.get((age, act), f"Action {act}")
        desc_short = desc if len(desc) <= 45 else desc[:42] + "..."
        ax.set_title(f"Action {act}: {desc_short}", fontsize=9.5)
        ax.set_xlim(-0.45, 0.65)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("distance percentile" if idx % 2 == 0 else "")
        ax.set_xticks([])
        ax.grid(axis="y", alpha=0.25)

        n_by_label = {}
        for li in sorted(set(labels.tolist())):
            n_by_label[li] = int(np.sum(labels == li))
        count_str = "  ".join(f"{label_display.get(li, '?')}:{n}" for li, n in sorted(n_by_label.items(), reverse=True))
        ax.text(0.02, 0.02, f"n={len(rows)}  ({count_str})", transform=ax.transAxes, fontsize=7, color="#555555")

    legend_handles = [
        mpl.lines.Line2D([], [], marker="o", color="w", markerfacecolor="#27ae60", markersize=7, label="Perfect (2)"),
        mpl.lines.Line2D([], [], marker="o", color="w", markerfacecolor="#f2c94c", markersize=7, label="Good (1)"),
        mpl.lines.Line2D([], [], marker="o", color="w", markerfacecolor="#eb5757", markersize=7, label="Bad (0)"),
        mpl.lines.Line2D([], [], marker="o", color="w", markerfacecolor="#999999", markersize=7, label="Unknown (-1)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"Per-action distance distribution — age group {age}", fontsize=13)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def write_case_summary(
    case_dir: Path,
    case_row: Dict[str, object],
    ref_info: Dict[str, object],
    top_features: Sequence[Dict[str, float]],
    peak_frames: Tuple[int, int],
    focus_angle: Optional[str],
    case_type: str,
) -> None:
    summary = [
        f"# Caso {case_row['sample_id']}",
        "",
        f"- Grupo etario: `{case_row['age']}`",
        f"- Accion: `{case_row['act']}` - {ref_info['action_description']}",
        f"- Split usado: `{case_row['split']}`",
        f"- Etiqueta clinica: `{case_row['label_index']}` ({case_row['label_name']})",
        f"- Medoid de referencia: `{ref_info['reference_id']}`",
        f"- Tipo de caso en este paquete: `{case_type}`",
        f"- Distancia DTW local media: `{float(case_row['distance_mean']):.4f}`",
        f"- Proxi de similitud `exp(-distance)`: `{float(case_row['similarity']):.4f}`",
        f"- Ranking de distancia dentro de la misma accion: `{case_row['distance_rank']}`",
        f"- Percentil de distancia dentro de la misma accion: `{float(case_row['distance_percentile']):.3f}`",
        f"- Fase de mayor diferencia: muestra `{peak_frames[0]}` vs referencia `{peak_frames[1]}`",
        f"- Angulo foco del video explicativo: `{focus_angle or 'n/a'}`",
        "",
        "## Guion breve para mostrar",
        "",
        "1. `sample_pose.mp4` y `reference_pose.mp4`: figura de palitos de la muestra y del patron de alta calidad.",
        "2. `sample_pose_labeled.mp4` y `reference_pose_labeled.mp4`: la misma secuencia, pero con nombre e indice de cada articulacion.",
        "3. `focus_feature_comparison.mp4`: articulaciones usadas para un angulo relevante y su senal temporal.",
        "4. `signal_comparison.png`: senales biomecanicas con mayor diferencia respecto a la referencia.",
        "5. `phase_comparison.png`: comparacion visual en una fase concreta donde la discrepancia es maxima.",
        "6. `distance_distribution.png`: distribucion de distancias para ubicar el caso dentro de su accion.",
        "",
        "## Diferencias principales en senales",
        "",
    ]
    for item in top_features[:5]:
        summary.append(
            f"- `{item['feature_name']}`: error normalizado `{item['normalized_error']:.3f}`, MAE `{item['mae']:.3f}`"
        )
    summary.append("")
    summary.append("## Caption sugerido")
    summary.append("")
    summary.append(
        "Este caso se resume en tres mensajes: cercania al patron de alta calidad, diferencia visual en una fase del movimiento y senales biomecanicas que explican esa diferencia."
    )
    summary.append("")
    summary.append("## Frase lista para presentar")
    summary.append("")
    summary.append(
        f"El caso `{case_row['sample_id']}` se compara contra el medoid `{ref_info['reference_id']}` de la misma accion. "
        f"Su distancia DTW local media es `{float(case_row['distance_mean']):.4f}` y la mayor discrepancia aparece entre los frames "
        f"`{peak_frames[0]}` y `{peak_frames[1]}`. Las senales mas informativas son "
        + ", ".join(f"`{item['feature_name']}`" for item in top_features[:3])
        + "."
    )
    (case_dir / "summary.md").write_text("\n".join(summary), encoding="utf-8")


def save_case_metrics_json(
    case_dir: Path,
    case_row: Dict[str, object],
    ref_info: Dict[str, object],
    top_features: Sequence[Dict[str, float]],
    peak_frames: Tuple[int, int],
    focus_angle: Optional[str],
) -> None:
    payload = dict(case_row)
    payload["reference_id"] = ref_info["reference_id"]
    payload["reference_path"] = ref_info["reference_path"]
    payload["action_description"] = ref_info["action_description"]
    payload["top_features"] = list(top_features[:10])
    payload["peak_frames"] = {"sample": int(peak_frames[0]), "reference": int(peak_frames[1])}
    payload["focus_angle"] = focus_angle
    (case_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def render_case_package(
    case_row: Dict[str, object],
    action_rows: Sequence[Dict[str, object]],
    ref_info: Dict[str, object],
    data_root: Path,
    out_dir: Path,
    split: str,
    curve_points: int,
    fps: int,
    overwrite: bool,
) -> Dict[str, object]:
    age = str(case_row["age"])
    act = int(case_row["act"])
    sample_id = str(case_row["sample_id"])
    case_type = str(case_row["case_type"])
    case_dir = out_dir / f"age_{age}" / f"{case_type}_act{act}_{sample_id}"
    case_dir.mkdir(parents=True, exist_ok=True)

    sample_path = find_json_path(str(data_root), age, act, sample_id, [split, "valid", "train", "test"])
    ref_path = Path(str(ref_info["reference_path"]))
    mapping = ref_info["mapping"]

    sample_kp, sample_conf = load_raw_sequence(sample_path)
    ref_kp, ref_conf = load_raw_sequence(ref_path)

    sample_pipe = extract_pipeline_features(sample_kp, sample_conf, mapping, target_len=None)
    ref_pipe = np.asarray(ref_info["pipe_features"], dtype=np.float32)
    sample_bundle = extract_interpretable_bundle(sample_kp, sample_conf, mapping, target_len=None)
    ref_bundle = ref_info["bundle"]

    _, path, med_path = dtw_mean_distance(sample_pipe, ref_pipe)
    sample_to_ref = build_sample_to_ref_map(path, sample_pipe.shape[0], ref_pipe.shape[0])

    top_features = compute_focus_differences(sample_bundle["flat"], ref_bundle["flat"], sample_bundle["flat_names"], path)
    focus_angle = None
    for item in top_features:
        if str(item["feature_name"]).startswith("angle_"):
            focus_angle = str(item["feature_name"]).replace("angle_", "")
            break
    if focus_angle is None and sample_bundle["angle_names"]:
        focus_angle = str(sample_bundle["angle_names"][0])

    if med_path:
        peak_idx = int(np.argmax(med_path))
        peak_frames = (int(path[peak_idx][0]), int(path[peak_idx][1]))
    else:
        peak_frames = (sample_pipe.shape[0] // 2, ref_pipe.shape[0] // 2)

    sample_angle_deg = float("nan")
    ref_angle_deg = float("nan")
    if focus_angle and focus_angle in sample_bundle["angle_names"]:
        angle_idx = list(sample_bundle["angle_names"]).index(focus_angle)
        sample_angle_deg = degrees_if_finite(float(sample_bundle["joint_angles"][peak_frames[0], angle_idx]))
        ref_angle_deg = degrees_if_finite(float(ref_bundle["joint_angles"][peak_frames[1], angle_idx]))

    outputs = {
        "sample_pose": case_dir / "sample_pose.mp4",
        "sample_pose_labeled": case_dir / "sample_pose_labeled.mp4",
        "reference_pose": case_dir / "reference_pose.mp4",
        "reference_pose_labeled": case_dir / "reference_pose_labeled.mp4",
        "focus_video": case_dir / "focus_feature_comparison.mp4",
        "signal_panel": case_dir / "signal_comparison.png",
        "dtw_alignment": case_dir / "dtw_alignment.png",
        "phase_comparison": case_dir / "phase_comparison.png",
        "distribution": case_dir / "distance_distribution.png",
    }

    if overwrite or not outputs["sample_pose"].exists():
        save_pose_video(sample_kp, outputs["sample_pose"], title=f"{sample_id} | sample pose", labeled=False, fps=fps)
    if overwrite or not outputs["sample_pose_labeled"].exists():
        save_pose_video(sample_kp, outputs["sample_pose_labeled"], title=f"{sample_id} | labeled joints", labeled=True, fps=fps)
    if overwrite or not outputs["reference_pose"].exists():
        save_pose_video(ref_kp, outputs["reference_pose"], title=f"{ref_info['reference_id']} | reference pose", labeled=False, fps=fps)
    if overwrite or not outputs["reference_pose_labeled"].exists():
        save_pose_video(ref_kp, outputs["reference_pose_labeled"], title=f"{ref_info['reference_id']} | labeled reference", labeled=True, fps=fps)

    if focus_angle and (overwrite or not outputs["focus_video"].exists()):
        angle_idx = list(sample_bundle["angle_names"]).index(focus_angle)
        save_feature_focus_video(
            sample_kp,
            ref_kp,
            np.degrees(sample_bundle["joint_angles"][:, angle_idx]),
            np.degrees(ref_bundle["joint_angles"][:, angle_idx]),
            sample_to_ref,
            focus_angle,
            outputs["focus_video"],
            fps=fps,
        )

    if overwrite or not outputs["signal_panel"].exists():
        save_signal_panel(sample_bundle, ref_bundle, top_features, outputs["signal_panel"], n_points=curve_points)
    if overwrite or not outputs["dtw_alignment"].exists():
        save_dtw_alignment_plot(path, med_path, outputs["dtw_alignment"])
    if overwrite or not outputs["phase_comparison"].exists():
        save_phase_comparison(
            sample_kp,
            ref_kp,
            peak_frames[0],
            peak_frames[1],
            focus_angle,
            sample_angle_deg,
            ref_angle_deg,
            top_features,
            outputs["phase_comparison"],
        )
    if overwrite or not outputs["distribution"].exists():
        save_distance_distribution_plot(action_rows, case_row, outputs["distribution"])

    write_case_summary(case_dir, case_row, ref_info, top_features, peak_frames, focus_angle, case_type)
    save_case_metrics_json(case_dir, case_row, ref_info, top_features, peak_frames, focus_angle)

    return {
        "age": age,
        "act": act,
        "case_type": case_type,
        "sample_id": sample_id,
        "reference_id": ref_info["reference_id"],
        "distance_mean": float(case_row["distance_mean"]),
        "distance_percentile": float(case_row["distance_percentile"]),
        "similarity": float(case_row["similarity"]),
        "label_index": int(case_row["label_index"]),
        "label_name": str(case_row["label_name"]),
        "case_dir": str(case_dir),
        "focus_angle": focus_angle,
    }


def case_sort_key(row: Dict[str, object]) -> int:
    order = [name for name, _ in CASE_TARGETS] + ["representative"]
    return order.index(str(row["case_type"])) if str(row["case_type"]) in order else 99


def write_index(
    out_dir: Path,
    selected_cases: Sequence[Dict[str, object]],
    case_outputs: Sequence[Dict[str, object]],
) -> None:
    by_age: Dict[str, List[Dict[str, object]]] = {}
    for row in case_outputs:
        by_age.setdefault(str(row["age"]), []).append(row)

    lines = [
        "# Clinician Demo Package",
        "",
        "Este folder convierte el pipeline QAQA/DTW en una narrativa util para clinicos y para defensa tecnica.",
        "",
        "Video / captura de pose -> keypoints -> senales biomecanicas -> referencia de alta calidad -> comparacion temporal -> resultado",
        "",
        "## Activos globales",
        "",
        "- `angle_feature_dictionary.png`: una figura por angulo con articulaciones y segmentos resaltados.",
        "- `selection.json`: seleccion final del paquete.",
        "- `case_table.csv`: tabla compacta con los casos finales.",
        "",
    ]
    for age in sorted(by_age.keys()):
        lines.append(f"## Grupo Etario {age}")
        lines.append("")
        lines.append(f"![](age_{age}/age_{age}_selection_overview.png)")
        lines.append("")
        lines.append(f"![](age_{age}/age_{age}_action_details.png)")
        lines.append("")
        for row in sorted(by_age[age], key=case_sort_key):
            case_rel = Path(row["case_dir"]).relative_to(out_dir)
            lines.append(
                f"- `{row['case_type']}` | act `{row['act']}` | sample `{row['sample_id']}` | label `{row['label_index']} ({row['label_name']})` | distancia `{row['distance_mean']:.4f}` | [summary]({case_rel.as_posix()}/summary.md)"
            )
        lines.append("")
    lines.append("## Salida concreta para mostrar")
    lines.append("")
    lines.append("- cercania al patron de alta calidad: `distance_distribution.png` + `metrics.json`")
    lines.append("- comparacion visual en una fase del movimiento: `phase_comparison.png`")
    lines.append("- diferencias principales en senales especificas: `signal_comparison.png` + `focus_feature_comparison.mp4`")
    lines.append("")
    (out_dir / "index.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "selection.json").write_text(json.dumps(list(selected_cases), indent=2), encoding="utf-8")


def write_case_table(out_dir: Path, case_outputs: Sequence[Dict[str, object]]) -> None:
    path = out_dir / "case_table.csv"
    fieldnames = [
        "age",
        "act",
        "case_type",
        "sample_id",
        "reference_id",
        "label_index",
        "label_name",
        "distance_mean",
        "distance_percentile",
        "similarity",
        "focus_angle",
        "case_dir",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in case_outputs:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def main() -> None:
    args = parse_args()
    overwrite = parse_bool(args.overwrite)
    configure_ffmpeg()

    data_root = Path(args.data_root)
    template_root = Path(args.template_root)
    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir) if str(args.cache_dir).strip() else (out_dir / "cache")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    ages = [x.strip() for x in str(args.ages).split(",") if x.strip()]
    ref_cache: Dict[Tuple[str, int], Dict[str, object]] = {}
    all_selected: List[Dict[str, object]] = []
    all_case_outputs: List[Dict[str, object]] = []

    save_angle_feature_dictionary(data_root, template_root, args.strategy, out_dir / "angle_feature_dictionary.png")

    for age in ages:
        age_rows: List[Dict[str, object]] = []
        action_lookup: Dict[int, List[Dict[str, object]]] = {}
        for act in [1, 2, 3, 4]:
            rows, _ = build_metrics_for_action(
                data_root,
                template_root,
                args.strategy,
                age,
                act,
                args.split,
                cache_dir,
                overwrite,
                ref_cache,
            )
            age_rows.extend(rows)
            action_lookup[int(act)] = rows

        if str(args.selection_mode) == "per_action":
            selected = choose_one_case_per_action(action_lookup)
        else:
            selected = choose_cases_for_age(age_rows, int(args.cases_per_age))
        for row in selected:
            all_selected.append(row)
        selected_ids = [r["sample_id"] for r in selected]
        selected_map = {str(r["sample_id"]): str(r["case_type"]) for r in selected}
        age_rows_for_plot = []
        for row in age_rows:
            cur = dict(row)
            if str(cur["sample_id"]) in selected_map:
                cur["case_type"] = selected_map[str(cur["sample_id"])]
            age_rows_for_plot.append(cur)
        save_age_selection_overview(age, age_rows_for_plot, selected_ids, out_dir / f"age_{age}" / f"age_{age}_selection_overview.png")
        save_action_detail_panels(age, action_lookup, selected, out_dir / f"age_{age}" / f"age_{age}_action_details.png")

        for row in selected:
            ref_info = ensure_reference_info(ref_cache, data_root, template_root, age, int(row["act"]), args.strategy)
            case_output = render_case_package(
                row,
                action_lookup[int(row["act"])],
                ref_info,
                data_root,
                out_dir,
                args.split,
                int(args.curve_points),
                int(args.fps),
                overwrite,
            )
            all_case_outputs.append(case_output)

    write_case_table(out_dir, all_case_outputs)
    write_index(out_dir, all_selected, all_case_outputs)

    print(f"Clinician package generated at: {out_dir}")
    print(f"Open: {out_dir / 'index.md'}")


if __name__ == "__main__":
    main()


