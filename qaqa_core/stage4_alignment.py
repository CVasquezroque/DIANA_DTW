from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from config import BODY25_JOINTS
from core.graph import INWARD_EDGES


def compute_feature_scales(feature_sequences: Sequence[np.ndarray]) -> np.ndarray:
    """
    Robust per-feature scales used only for Stage 4 scoring.
    """
    mats = [np.asarray(seq, dtype=np.float64) for seq in feature_sequences if len(seq) > 0]
    if not mats:
        raise ValueError("At least one non-empty feature sequence is required to compute scales.")
    cat = np.concatenate(mats, axis=0)
    q75 = np.quantile(cat, 0.75, axis=0)
    q25 = np.quantile(cat, 0.25, axis=0)
    scale = q75 - q25
    std = np.std(cat, axis=0)
    scale = np.where(scale > 1e-4, scale, std)
    scale = np.where(scale > 1e-4, scale, 1.0)
    return scale.astype(np.float32)


def _pair_metrics(a: np.ndarray, b: np.ndarray, scale: np.ndarray) -> Tuple[float, float, np.ndarray]:
    delta = (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) / np.maximum(
        np.asarray(scale, dtype=np.float64), 1e-8
    )
    abs_delta = np.abs(delta)
    local_cost = float(np.sqrt(np.mean(delta**2)))
    q_k = float(np.mean(abs_delta))
    return local_cost, q_k, abs_delta


def dtw_align_features(
    f_test: np.ndarray,
    f_temp: np.ndarray,
    scale: np.ndarray,
) -> Dict[str, Any]:
    """
    Stage 4 DTW alignment with explicit debugging matrices.

    Shapes:
    - f_test: [T_test, d]
    - f_temp: [T_temp, d]
    - scale: [d]
    """
    x = np.asarray(f_test, dtype=np.float64)
    y = np.asarray(f_temp, dtype=np.float64)
    s = np.asarray(scale, dtype=np.float64)
    n, m = x.shape[0], y.shape[0]
    if n == 0 or m == 0:
        raise ValueError(f"Empty sequence passed to Stage 4 alignment: {x.shape} vs {y.shape}")

    cumulative = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    cumulative[0, 0] = 0.0
    prev = np.full((n + 1, m + 1, 2), -1, dtype=np.int32)
    local_cost = np.full((n, m), np.inf, dtype=np.float64)
    q_matrix = np.full((n, m), np.inf, dtype=np.float64)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c_ij, q_ij, _ = _pair_metrics(x[i - 1], y[j - 1], s)
            local_cost[i - 1, j - 1] = c_ij
            q_matrix[i - 1, j - 1] = q_ij
            cands = (
                (cumulative[i - 1, j - 1] + c_ij, (i - 1, j - 1)),
                (cumulative[i - 1, j] + c_ij, (i - 1, j)),
                (cumulative[i, j - 1] + c_ij, (i, j - 1)),
            )
            best_val, best_prev = min(cands, key=lambda item: item[0])
            cumulative[i, j] = best_val
            prev[i, j] = best_prev

    path: List[Tuple[int, int]] = []
    path_local_costs: List[float] = []
    q_values: List[float] = []
    feature_abs_deltas: List[np.ndarray] = []
    i, j = n, m
    while i > 0 or j > 0:
        pi, pj = int(prev[i, j, 0]), int(prev[i, j, 1])
        if pi < 0 or pj < 0:
            break
        ii, jj = i - 1, j - 1
        c_ij, q_ij, abs_delta = _pair_metrics(x[ii], y[jj], s)
        path.append((ii, jj))
        path_local_costs.append(c_ij)
        q_values.append(q_ij)
        feature_abs_deltas.append(abs_delta.astype(np.float32))
        i, j = pi, pj
    path.reverse()
    path_local_costs.reverse()
    q_values.reverse()
    feature_abs_deltas.reverse()

    feature_abs = (
        np.stack(feature_abs_deltas, axis=0).astype(np.float32)
        if feature_abs_deltas
        else np.zeros((0, x.shape[1]), dtype=np.float32)
    )
    return {
        "path": [(int(i0), int(j0)) for i0, j0 in path],
        "distance_total": float(cumulative[n, m]),
        "distance_mean": float(np.mean(path_local_costs) if path_local_costs else np.inf),
        "local_cost_matrix": local_cost.astype(np.float32),
        "cumulative_cost_matrix": cumulative[1:, 1:].astype(np.float32),
        "q_matrix": q_matrix.astype(np.float32),
        "path_local_costs": np.asarray(path_local_costs, dtype=np.float32),
        "q_values": np.asarray(q_values, dtype=np.float32),
        "path_feature_abs_deltas": feature_abs,
    }


def summarize_alignment(
    alignment: Dict[str, Any],
    feature_names: Sequence[str],
    t_value: float,
) -> Dict[str, Any]:
    q_values = np.asarray(alignment["q_values"], dtype=np.float64)
    local_costs = np.asarray(alignment["path_local_costs"], dtype=np.float64)
    feature_abs = np.asarray(alignment["path_feature_abs_deltas"], dtype=np.float64)
    motor_alignment_score = float(np.exp(-np.mean(local_costs))) if local_costs.size else 0.0
    adjusted_score = float(motor_alignment_score * float(t_value))
    feature_mean = np.mean(feature_abs, axis=0) if feature_abs.size else np.zeros((len(feature_names),), dtype=np.float64)
    top_idx = np.argsort(-feature_mean)[: min(5, len(feature_names))]
    top_features = [
        {
            "feature_name": str(feature_names[idx]),
            "mean_standardized_abs_discrepancy": float(feature_mean[idx]),
        }
        for idx in top_idx.tolist()
    ]
    return {
        "path_length": int(len(alignment["path"])),
        "distance_total": float(alignment["distance_total"]),
        "distance_mean": float(alignment["distance_mean"]),
        "q_mean": float(np.mean(q_values) if q_values.size else np.nan),
        "q_median": float(np.median(q_values) if q_values.size else np.nan),
        "q_max": float(np.max(q_values) if q_values.size else np.nan),
        "motor_alignment_score": motor_alignment_score,
        "tracking_confidence_t": float(t_value),
        "adjusted_score": adjusted_score,
        "t_usage_note": (
            "DTW alignment and q_k are computed independently of anomaly detection. "
            "The Stage 2 t coefficient is then consumed as a tracking-confidence multiplier: adjusted_score = motor_alignment_score * t."
        ),
        "top_discrepant_features": top_features,
    }


def configure_ffmpeg() -> None:
    try:
        import imageio_ffmpeg

        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass


def _edge_color(i: int, j: int) -> str:
    names = {BODY25_JOINTS[i], BODY25_JOINTS[j]}
    if names <= {"Nose", "Neck", "LEye", "REye", "LEar", "REar"}:
        return "#f3d54e"
    if names & {"RShoulder", "RElbow", "RWrist"} and not names & {"LShoulder", "LElbow", "LWrist"}:
        return "#eb5757"
    if names & {"LShoulder", "LElbow", "LWrist"} and not names & {"RShoulder", "RElbow", "RWrist"}:
        return "#4da3ff"
    if names & {"RHip", "RKnee", "RAnkle", "RBigToe", "RSmallToe", "RHeel"} and not names & {"LHip", "LKnee", "LAnkle"}:
        return "#f2994a"
    if names & {"LHip", "LKnee", "LAnkle", "LBigToe", "LSmallToe", "LHeel"} and not names & {"RHip", "RKnee", "RAnkle"}:
        return "#56ccf2"
    if names & {"Neck", "MidHip", "RShoulder", "LShoulder", "RHip", "LHip"}:
        return "#b38cf2"
    return "#bbbbbb"


def _valid_pose_points(seq: np.ndarray) -> np.ndarray:
    pose = np.asarray(seq, dtype=np.float32)
    valid = np.any(pose != 0, axis=2)
    if not np.any(valid):
        return np.zeros((0, 2), dtype=np.float32)
    return pose[valid]


def _shared_bounds(template_coords: np.ndarray, test_coords: np.ndarray) -> Tuple[float, float, float, float]:
    pts = np.concatenate([_valid_pose_points(template_coords), _valid_pose_points(test_coords)], axis=0)
    if pts.size == 0:
        return -2.0, 2.0, -2.0, 2.0
    xv = pts[:, 0]
    yv = -pts[:, 1]
    min_x, max_x = float(np.min(xv)), float(np.max(xv))
    min_y, max_y = float(np.min(yv)), float(np.max(yv))
    pad_x = max(0.25, 0.12 * max(max_x - min_x, 1e-3))
    pad_y = max(0.25, 0.12 * max(max_y - min_y, 1e-3))
    return min_x - pad_x, max_x + pad_x, min_y - pad_y, max_y + pad_y


def _setup_pose_axis(ax: plt.Axes, bounds: Tuple[float, float, float, float]) -> Dict[str, Any]:
    ax.set_facecolor("black")
    ax.axis("off")
    ax.set_aspect("equal")
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    lines: List[Line2D] = []
    for child, parent in INWARD_EDGES:
        line = Line2D([], [], color=_edge_color(child, parent), linewidth=2.0, alpha=0.9)
        ax.add_line(line)
        lines.append(line)
    scat = ax.scatter([], [], c="white", s=18, zorder=10)
    title = ax.set_title("", color="white", fontsize=11)
    return {"lines": lines, "scat": scat, "title": title}


def _update_pose_axis(axis_state: Dict[str, Any], pose_xy: np.ndarray, title: str) -> List[Any]:
    pose = np.asarray(pose_xy, dtype=np.float32).copy()
    pose[:, 1] *= -1.0
    valid = np.any(pose != 0, axis=1)
    for line, (child, parent) in zip(axis_state["lines"], INWARD_EDGES):
        if valid[child] and valid[parent]:
            p1 = pose[child]
            p2 = pose[parent]
            line.set_data([p1[0], p2[0]], [p1[1], p2[1]])
        else:
            line.set_data([], [])
    pts = pose[valid]
    axis_state["scat"].set_offsets(pts if pts.size else np.zeros((0, 2), dtype=np.float32))
    axis_state["title"].set_text(title)
    return list(axis_state["lines"]) + [axis_state["scat"], axis_state["title"]]


def save_aligned_pose_comparison_video(
    out_path: Path,
    template_coords: np.ndarray,
    test_coords: np.ndarray,
    path: Sequence[Tuple[int, int]],
    q_values: np.ndarray,
    summary: Dict[str, Any],
    fps: int = 12,
) -> None:
    """
    Render a Stage 4 comparison video where each output frame corresponds to one
    aligned DTW pair: template frame j vs test frame i.
    """
    if not path:
        return

    configure_ffmpeg()
    template_seq = np.asarray(template_coords, dtype=np.float32)
    test_seq = np.asarray(test_coords, dtype=np.float32)
    qv = np.asarray(q_values, dtype=np.float32)

    fig = plt.figure(figsize=(14, 8))
    fig.patch.set_facecolor("black")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.42])
    ax_temp = fig.add_subplot(gs[0, 0])
    ax_test = fig.add_subplot(gs[0, 1])
    ax_diag = fig.add_subplot(gs[1, :])

    bounds = _shared_bounds(template_seq, test_seq)
    temp_axis = _setup_pose_axis(ax_temp, bounds)
    test_axis = _setup_pose_axis(ax_test, bounds)

    ax_diag.set_facecolor("white")
    ax_diag.plot(np.arange(len(qv)), qv, color="#f2994a", linewidth=1.6, label="q_k")
    ax_diag.set_xlabel("warped step")
    ax_diag.set_ylabel("q_k")
    ax_diag.grid(alpha=0.3)
    ax_diag.legend(frameon=False, loc="upper right")
    cursor = ax_diag.axvline(0, color="#eb5757", linewidth=1.6, linestyle="--")
    marker, = ax_diag.plot([0], [qv[0]], marker="o", color="#eb5757", markersize=6)
    info = ax_diag.text(
        0.01,
        0.94,
        "",
        transform=ax_diag.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc", "alpha": 0.9},
    )

    def update(step_idx: int) -> List[Any]:
        test_idx, template_idx = path[step_idx]
        artists: List[Any] = []
        artists.extend(
            _update_pose_axis(
                temp_axis,
                template_seq[template_idx],
                title=f"Template | frame {template_idx}",
            )
        )
        artists.extend(
            _update_pose_axis(
                test_axis,
                test_seq[test_idx],
                title=f"Test | frame {test_idx}",
            )
        )
        cursor.set_xdata([step_idx, step_idx])
        marker.set_data([step_idx], [qv[step_idx]])
        info.set_text(
            f"step {step_idx + 1}/{len(path)} | q_k={float(qv[step_idx]):.3f} | "
            f"mean q={float(summary.get('q_mean', np.nan)):.3f} | adjusted={float(summary.get('adjusted_score', np.nan)):.3f}"
        )
        artists.extend([cursor, marker, info])
        return artists

    fig.suptitle("Stage 4 DTW-aligned template vs test comparison", color="white", fontsize=14)
    ani = animation.FuncAnimation(fig, update, frames=len(path), interval=1000 / max(int(fps), 1), blit=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(fps=max(int(fps), 1), metadata=dict(artist="DTW-DIANA"), bitrate=2400)
    ani.save(str(out_path), writer=writer)
    plt.close(fig)


def save_stage4_artifacts(
    out_dir: Path,
    alignment: Dict[str, Any],
    summary: Dict[str, Any],
    feature_names: Sequence[str],
    template_coords: np.ndarray | None = None,
    test_coords: np.ndarray | None = None,
    fps: int = 12,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "local_cost_matrix.npy", np.asarray(alignment["local_cost_matrix"], dtype=np.float32))
    np.save(out_dir / "cumulative_cost_matrix.npy", np.asarray(alignment["cumulative_cost_matrix"], dtype=np.float32))
    np.save(out_dir / "q_matrix.npy", np.asarray(alignment["q_matrix"], dtype=np.float32))
    np.save(out_dir / "path_local_costs.npy", np.asarray(alignment["path_local_costs"], dtype=np.float32))
    np.save(out_dir / "q_values.npy", np.asarray(alignment["q_values"], dtype=np.float32))
    np.save(out_dir / "path_feature_abs_deltas.npy", np.asarray(alignment["path_feature_abs_deltas"], dtype=np.float32))
    (out_dir / "warping_path.json").write_text(json.dumps(alignment["path"], indent=2), encoding="utf-8")
    (out_dir / "alignment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "feature_names.json").write_text(json.dumps(list(feature_names), indent=2), encoding="utf-8")
    if template_coords is not None:
        np.save(out_dir / "template_coords.npy", np.asarray(template_coords, dtype=np.float32))
    if test_coords is not None:
        np.save(out_dir / "test_coords.npy", np.asarray(test_coords, dtype=np.float32))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cum = np.asarray(alignment["cumulative_cost_matrix"], dtype=np.float64)
    im = axes[0].imshow(cum, aspect="auto", origin="lower", cmap="viridis")
    if alignment["path"]:
        pts = np.asarray(alignment["path"], dtype=np.int32)
        axes[0].plot(pts[:, 1], pts[:, 0], color="#eb5757", linewidth=1.2)
    axes[0].set_title("Stage 4 cumulative cost matrix")
    axes[0].set_xlabel("template frame")
    axes[0].set_ylabel("test frame")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    steps = np.arange(len(alignment["path"]))
    axes[1].plot(steps, alignment["path_local_costs"], label="local cost", color="#4da3ff", linewidth=1.5)
    axes[1].plot(steps, alignment["q_values"], label="q_k", color="#f2994a", linewidth=1.5)
    axes[1].set_title(
        f"Aligned-pair diagnostics | mean q={summary['q_mean']:.3f} | adjusted={summary['adjusted_score']:.3f}"
    )
    axes[1].set_xlabel("warped step")
    axes[1].set_ylabel("standardized discrepancy")
    axes[1].grid(alpha=0.3)
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_dir / "alignment_debug.png", dpi=160)
    plt.close(fig)

    if template_coords is not None and test_coords is not None and alignment["path"]:
        save_aligned_pose_comparison_video(
            out_path=out_dir / "template_test_comparison.mp4",
            template_coords=np.asarray(template_coords, dtype=np.float32),
            test_coords=np.asarray(test_coords, dtype=np.float32),
            path=alignment["path"],
            q_values=np.asarray(alignment["q_values"], dtype=np.float32),
            summary=summary,
            fps=int(fps),
        )
