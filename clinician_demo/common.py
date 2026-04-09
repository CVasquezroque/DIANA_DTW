import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import BODY25_JOINTS
from core.data_loader import load_body25_json, parse_skeleton_frame
from core.graph import INWARD_EDGES
from core.kinematic_features import (
    ANGLE_DEFINITIONS,
    ANGLE_NAMES,
    joint_angle_features,
    limb_block_centers,
    limb_vs_spine_angles,
)
from dhlab22.adapter import detect_schema
from qaqa_core.dtw import dtw_simple
from qaqa_core.features import build_joint_mapping, extract_features
from qaqa_core.preprocess import infer_root_scale_joints, interpolate_missing, normalize_root_scale, smooth_series
from qaqa_core.template_builder import temporal_resample


SEGMENT_COLORS = {
    "head": "#f3d54e",
    "trunk": "#b38cf2",
    "right_arm": "#eb5757",
    "left_arm": "#4da3ff",
    "right_leg": "#f2994a",
    "left_leg": "#56ccf2",
    "other": "#bbbbbb",
}

JOINT_NAME_TO_INDEX = {name: i for i, name in enumerate(BODY25_JOINTS)}
ANGLE_DEFINITION_MAP = {name: (a, b, c) for name, a, b, c in ANGLE_DEFINITIONS}


def configure_ffmpeg() -> None:
    try:
        import imageio_ffmpeg

        mpl.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass


def load_raw_sequence(json_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    raw = load_body25_json(json_path)
    frames = raw.get("data", [])
    T = len(frames)
    coords = np.zeros((T, 25, 2), dtype=np.float32)
    conf = np.zeros((T, 25), dtype=np.float32)
    for t, frame_info in enumerate(frames):
        xy, sc = parse_skeleton_frame(frame_info)
        coords[t] = xy.astype(np.float32)
        conf[t] = sc.astype(np.float32)
    return coords, conf


def find_json_path(data_root: str, age: str, act: int, sample_id: str, split_order: Iterable[str]) -> Path:
    root = Path(data_root)
    for split in split_order:
        path = root / "eval_raw" / age / str(act) / split / f"{sample_id}.json"
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not locate {sample_id} for {age}/{act}")


def load_mapping_for_action(data_root: str, age: str, act: int) -> Dict[str, int]:
    probe = Path(data_root) / "eval_raw" / age / str(act) / "train"
    files = sorted(probe.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No JSON files under {probe}")
    schema = detect_schema(str(files[0]))
    return build_joint_mapping(schema)


def preprocess_pipeline_keypoints(kp: np.ndarray, conf: Optional[np.ndarray], mapping: Dict[str, int]) -> np.ndarray:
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


def extract_pipeline_features(
    kp: np.ndarray,
    conf: Optional[np.ndarray],
    mapping: Dict[str, int],
    target_len: Optional[int] = None,
) -> np.ndarray:
    kp_norm = preprocess_pipeline_keypoints(kp, conf, mapping)
    feat = extract_features(kp_norm, mapping=mapping, use_3d_if_available=False)
    if target_len is not None:
        feat = temporal_resample(feat, int(target_len))
    return np.asarray(feat, dtype=np.float32)


def extract_interpretable_bundle(
    kp: np.ndarray,
    conf: Optional[np.ndarray],
    mapping: Dict[str, int],
    target_len: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    kp_norm = preprocess_pipeline_keypoints(kp, conf, mapping)
    ls_idx = int(mapping.get("LShoulder", JOINT_NAME_TO_INDEX["LShoulder"]))
    rs_idx = int(mapping.get("RShoulder", JOINT_NAME_TO_INDEX["RShoulder"]))
    thorax = 0.5 * (kp_norm[:, ls_idx] + kp_norm[:, rs_idx])
    joint_angles, angle_names = joint_angle_features(kp_norm, thorax)
    block_centers, block_names = limb_block_centers(kp_norm)
    spine_angles, _ = limb_vs_spine_angles(kp_norm, block_centers, thorax)
    bundle: Dict[str, np.ndarray] = {
        "preprocessed": kp_norm,
        "thorax_positions": thorax.astype(np.float32),
        "joint_angles": np.asarray(joint_angles, dtype=np.float32),
        "angle_names": list(angle_names),
        "block_centers": np.asarray(block_centers, dtype=np.float32),
        "block_names": list(block_names),
        "spine_angles": np.asarray(spine_angles, dtype=np.float32),
    }
    flat, names = flatten_interpretable_features(bundle)
    if target_len is not None:
        flat = temporal_resample(flat, int(target_len))
        bundle["joint_angles"] = temporal_resample(bundle["joint_angles"], int(target_len))
        centers = bundle["block_centers"].reshape(bundle["block_centers"].shape[0], -1)
        centers = temporal_resample(centers, int(target_len)).reshape(int(target_len), 4, 2)
        bundle["block_centers"] = centers.astype(np.float32)
        bundle["spine_angles"] = temporal_resample(bundle["spine_angles"], int(target_len))
        bundle["preprocessed"] = temporal_resample(bundle["preprocessed"].reshape(bundle["preprocessed"].shape[0], -1), int(target_len)).reshape(int(target_len), -1, kp_norm.shape[2])
        bundle["thorax_positions"] = temporal_resample(bundle["thorax_positions"], int(target_len))
    bundle["flat"] = np.asarray(flat, dtype=np.float32)
    bundle["flat_names"] = names
    return bundle


def flatten_interpretable_features(bundle: Dict[str, np.ndarray]) -> Tuple[np.ndarray, List[str]]:
    angles = np.asarray(bundle["joint_angles"], dtype=np.float32)
    centers = np.asarray(bundle["block_centers"], dtype=np.float32)
    spine = np.asarray(bundle["spine_angles"], dtype=np.float32)

    block_names = list(bundle["block_names"])
    names: List[str] = [f"angle_{name}" for name in bundle["angle_names"]]
    names.extend([f"center_{block}_x" for block in block_names])
    names.extend([f"center_{block}_y" for block in block_names])
    names.extend([f"spine_{block}" for block in block_names])

    flat = [angles]
    flat.append(centers[:, :, 0])
    flat.append(centers[:, :, 1])
    flat.append(spine)
    mat = np.concatenate(flat, axis=1).astype(np.float32)
    return mat, names


def dtw_mean_distance(feat_a: np.ndarray, feat_b: np.ndarray) -> Tuple[float, List[Tuple[int, int]], List[float]]:
    _, path, med = dtw_simple(feat_a, feat_b, metric="l2")
    dist = float(np.mean(med) if med else np.inf)
    return dist, path, med


def normalized_feature_curves(series_a: np.ndarray, series_b: np.ndarray, n_points: int = 120) -> Tuple[np.ndarray, np.ndarray]:
    xa = temporal_resample(series_a[:, None], n_points)[:, 0]
    xb = temporal_resample(series_b[:, None], n_points)[:, 0]
    return xa, xb


def build_sample_to_ref_map(path: List[Tuple[int, int]], sample_len: int, ref_len: int) -> np.ndarray:
    sample_to_ref = np.zeros((sample_len,), dtype=np.int32)
    buckets: List[List[int]] = [[] for _ in range(sample_len)]
    for i, j in path:
        if 0 <= i < sample_len and 0 <= j < ref_len:
            buckets[i].append(int(j))
    last = 0
    for i in range(sample_len):
        if buckets[i]:
            vals = np.asarray(buckets[i], dtype=np.int32)
            last = int(np.median(vals))
        sample_to_ref[i] = last
    return sample_to_ref


def edge_color(i: int, j: int) -> str:
    names = {BODY25_JOINTS[i], BODY25_JOINTS[j]}
    if names <= {"Nose", "Neck", "LEye", "REye", "LEar", "REar"}:
        return SEGMENT_COLORS["head"]
    if names & {"RShoulder", "RElbow", "RWrist"} and not names & {"LShoulder", "LElbow", "LWrist"}:
        return SEGMENT_COLORS["right_arm"]
    if names & {"LShoulder", "LElbow", "LWrist"} and not names & {"RShoulder", "RElbow", "RWrist"}:
        return SEGMENT_COLORS["left_arm"]
    if names & {"RHip", "RKnee", "RAnkle", "RBigToe", "RSmallToe", "RHeel"} and not names & {"LHip", "LKnee", "LAnkle"}:
        return SEGMENT_COLORS["right_leg"]
    if names & {"LHip", "LKnee", "LAnkle", "LBigToe", "LSmallToe", "LHeel"} and not names & {"RHip", "RKnee", "RAnkle"}:
        return SEGMENT_COLORS["left_leg"]
    if names & {"Neck", "MidHip", "RShoulder", "LShoulder", "RHip", "LHip"}:
        return SEGMENT_COLORS["trunk"]
    return SEGMENT_COLORS["other"]


def draw_pose_frame(
    ax: plt.Axes,
    pose_xy: np.ndarray,
    labeled: bool = False,
    highlight_points: Optional[List[np.ndarray]] = None,
    highlight_edges: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    title: Optional[str] = None,
) -> None:
    ax.set_facecolor("black")
    ax.axis("off")
    ax.set_aspect("equal")

    pose = np.asarray(pose_xy, dtype=np.float32).copy()
    pose[:, 1] *= -1.0
    valid = np.any(pose != 0, axis=1)
    valid_coords = pose[valid]
    if valid_coords.size:
        min_x, max_x = float(valid_coords[:, 0].min()), float(valid_coords[:, 0].max())
        min_y, max_y = float(valid_coords[:, 1].min()), float(valid_coords[:, 1].max())
        pad = 60.0
        ax.set_xlim(min_x - pad, max_x + pad)
        ax.set_ylim(min_y - pad, max_y + pad)
    for child, parent in INWARD_EDGES:
        if valid[child] and valid[parent]:
            p1 = pose[child]
            p2 = pose[parent]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=edge_color(child, parent), linewidth=2.0, alpha=0.9)
    if valid_coords.size:
        ax.scatter(valid_coords[:, 0], valid_coords[:, 1], c="white", s=18, zorder=10)
    if labeled:
        for idx, ok in enumerate(valid):
            if not ok:
                continue
            x, y = pose[idx]
            ax.text(x + 8, y + 8, f"{idx}:{BODY25_JOINTS[idx]}", color="yellow", fontsize=6)
    if highlight_edges:
        for p1, p2 in highlight_edges:
            p1v = np.asarray([p1[0], -p1[1]], dtype=np.float32)
            p2v = np.asarray([p2[0], -p2[1]], dtype=np.float32)
            ax.plot([p1v[0], p2v[0]], [p1v[1], p2v[1]], color="#ffcc00", linewidth=3.5, alpha=1.0)
    if highlight_points:
        pts = np.asarray([[p[0], -p[1]] for p in highlight_points], dtype=np.float32)
        ax.scatter(pts[:, 0], pts[:, 1], c="#ffcc00", s=55, zorder=20, edgecolors="black", linewidths=0.6)
    if title:
        ax.set_title(title, color="white", fontsize=11)


def save_pose_video(seq_xy: np.ndarray, out_path: Path, title: str, labeled: bool = False, fps: int = 15) -> None:
    configure_ffmpeg()
    seq = np.asarray(seq_xy, dtype=np.float32)
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    ax.axis("off")
    ax.set_aspect("equal")

    seq_viz = seq.copy()
    seq_viz[:, :, 1] *= -1.0
    valid = np.any(seq_viz != 0, axis=2)
    valid_coords = seq_viz[valid]
    if valid_coords.size:
        min_x, max_x = float(valid_coords[:, 0].min()), float(valid_coords[:, 0].max())
        min_y, max_y = float(valid_coords[:, 1].min()), float(valid_coords[:, 1].max())
        pad = 60.0
        ax.set_xlim(min_x - pad, max_x + pad)
        ax.set_ylim(min_y - pad, max_y + pad)

    ax.set_title(title, color="white", fontsize=12)

    line_artists: List[Line2D] = []
    for child, parent in INWARD_EDGES:
        line = Line2D([], [], color=edge_color(child, parent), linewidth=2.0, alpha=0.9)
        ax.add_line(line)
        line_artists.append(line)
    scat = ax.scatter([], [], c="white", s=18, zorder=10)
    text_artists = [ax.text(0, 0, "", color="yellow", fontsize=6) for _ in BODY25_JOINTS] if labeled else []

    def update(frame_idx: int):
        pose = seq_viz[frame_idx]
        valid_now = np.any(pose != 0, axis=1)
        for line, (child, parent) in zip(line_artists, INWARD_EDGES):
            if valid_now[child] and valid_now[parent]:
                p1 = pose[child]
                p2 = pose[parent]
                line.set_data([p1[0], p2[0]], [p1[1], p2[1]])
            else:
                line.set_data([], [])
        pts = pose[valid_now]
        scat.set_offsets(pts if pts.size else np.zeros((0, 2), dtype=np.float32))
        artists = list(line_artists) + [scat]
        if labeled:
            for idx, txt in enumerate(text_artists):
                if valid_now[idx]:
                    x, y = pose[idx]
                    txt.set_position((x + 8, y + 8))
                    txt.set_text(f"{idx}:{BODY25_JOINTS[idx]}")
                else:
                    txt.set_text("")
                artists.append(txt)
        return artists

    ani = animation.FuncAnimation(fig, update, frames=seq.shape[0], interval=1000 / fps, blit=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(fps=fps, metadata=dict(artist="DTW-DIANA"), bitrate=2200)
    ani.save(str(out_path), writer=writer)
    plt.close(fig)


def angle_points_from_pose(pose_xy: np.ndarray, angle_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    A_name, B_name, C_name = ANGLE_DEFINITION_MAP[angle_name]
    pose = np.asarray(pose_xy, dtype=np.float32)

    def point(name: str) -> np.ndarray:
        if name == "Thorax":
            ls = pose[JOINT_NAME_TO_INDEX["LShoulder"]]
            rs = pose[JOINT_NAME_TO_INDEX["RShoulder"]]
            return 0.5 * (ls + rs)
        return pose[JOINT_NAME_TO_INDEX[name]]

    return point(A_name), point(B_name), point(C_name)


def degrees_if_finite(x: float) -> float:
    if not np.isfinite(x):
        return float("nan")
    return float(np.degrees(x))
