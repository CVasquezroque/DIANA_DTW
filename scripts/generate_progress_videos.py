import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib as mpl
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.data_loader import load_body25_json, parse_skeleton_frame
from core.kinematic_features import ANGLE_DEFINITIONS, JOINT_INDICES, extract_kinematic_features
from scripts.visualize_colored_action import visualize_action
from scripts.visualize_kinematic_features import (
    generate_joint_angles_video,
    generate_limb_centers_video,
    generate_spine_angles_video,
    load_skeleton_sequence_raw,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Generate progress visualization videos for provisional medoid set")
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--age", type=str, default="A")
    p.add_argument("--act", type=int, default=1)
    p.add_argument("--progress_json", type=str, default="results/medoid_A1_partial_progress.json")
    p.add_argument("--sample_ids_json", type=str, default="artifacts/medoid_parts/A1_nocap/sample_ids.json")
    p.add_argument("--num_random", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--out_dir", type=str, default="results/progress_videos_A1")
    p.add_argument("--overwrite", type=str, default="false")
    return p.parse_args()


def parse_bool(x: str) -> bool:
    return str(x).strip().lower() in {"1", "true", "yes", "y", "on"}


def configure_ffmpeg_path() -> str | None:
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        mpl.rcParams["animation.ffmpeg_path"] = ffmpeg_exe
        return ffmpeg_exe
    except Exception:
        return None


def pick_samples(progress_json: Path, sample_ids_json: Path, num_random: int, seed: int) -> Dict[str, List[str]]:
    progress = json.loads(progress_json.read_text(encoding="utf-8"))
    sample_ids = json.loads(sample_ids_json.read_text(encoding="utf-8"))
    topk = [x["id"] for x in progress.get("topk_provisional", [])]
    top1 = topk[:1]
    top3 = topk[:3]

    rng = random.Random(seed)
    pool = [sid for sid in sample_ids if sid not in set(top3)]
    k = max(0, min(num_random, len(pool)))
    random_ids = rng.sample(pool, k=k) if k > 0 else []

    selected = []
    for sid in top3 + random_ids:
        if sid not in selected:
            selected.append(sid)

    return {"top1": top1, "top3": top3, "random5": random_ids, "selected": selected}


def resolve_json_path(data_root: Path, age: str, act: int, sample_id: str) -> Path:
    for split in ("train", "valid", "test"):
        p = data_root / "eval_raw" / age / str(act) / split / f"{sample_id}.json"
        if p.exists():
            return p
    files = list((data_root / "eval_raw" / age / str(act)).rglob(f"{sample_id}.json"))
    if files:
        return files[0]
    raise FileNotFoundError(f"Could not locate JSON for sample_id={sample_id}")


def save_animation(ani: animation.FuncAnimation, out_path: Path, fps: int = 30) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(fps=fps, metadata=dict(artist="DTW-DIANA"), bitrate=2200)
    ani.save(str(out_path), writer=writer)
    plt.close(ani._fig)


def load_skeleton_raw(json_path: Path) -> np.ndarray:
    raw = load_body25_json(str(json_path))
    frames = raw.get("data", [])
    if not frames:
        raise ValueError(f"No frames in {json_path}")
    seq = np.zeros((len(frames), 25, 2), dtype=np.float32)
    for t, fr in enumerate(frames):
        coords, _ = parse_skeleton_frame(fr)
        seq[t] = coords.astype(np.float32)
    return seq


def get_angle_index(angle_name: str) -> int:
    for i, (nm, _, _, _) in enumerate(ANGLE_DEFINITIONS):
        if nm == angle_name:
            return i
    raise ValueError(f"Angle {angle_name} not found in ANGLE_DEFINITIONS")


def make_used_joints_signal_video(
    json_path: Path,
    output_path: Path,
    angle_name: str = "I",
    fps: int = 30,
) -> None:
    seq = load_skeleton_raw(json_path)
    T = seq.shape[0]
    if T == 0:
        raise ValueError("Empty sequence")

    features = extract_kinematic_features(seq)
    angle_idx = get_angle_index(angle_name)
    signal = np.degrees(features["joint_angles"][:, angle_idx])
    signal = np.nan_to_num(signal, nan=0.0)

    # Angle I = (Thorax, Neck, RShoulder) in current implementation.
    used_joint_names = ["Neck", "RShoulder", "LShoulder"]
    used_joint_idx = [JOINT_INDICES[n] for n in used_joint_names]

    seq_viz = seq.copy()
    seq_viz[:, :, 1] *= -1.0
    all_xy = seq_viz.reshape(-1, 2)
    valid = np.any(all_xy != 0, axis=1)
    if np.any(valid):
        min_xy = np.min(all_xy[valid], axis=0)
        max_xy = np.max(all_xy[valid], axis=0)
    else:
        min_xy = np.array([-1.0, -1.0], dtype=np.float32)
        max_xy = np.array([1.0, 1.0], dtype=np.float32)

    fig = plt.figure(figsize=(14, 6))
    fig.patch.set_facecolor("black")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.5])
    ax_pose = fig.add_subplot(gs[0, 0])
    ax_sig = fig.add_subplot(gs[0, 1])
    for ax in (ax_pose, ax_sig):
        ax.set_facecolor("black")

    ax_pose.set_title(f"Used joints for angle {angle_name}", color="white", fontsize=12)
    ax_pose.axis("off")
    pad = 40.0
    ax_pose.set_xlim(float(min_xy[0] - pad), float(max_xy[0] + pad))
    ax_pose.set_ylim(float(min_xy[1] - pad), float(max_xy[1] + pad))
    ax_pose.set_aspect("equal")

    # All joints (faint) + used joints (highlight)
    all_scat = ax_pose.scatter([], [], c="white", s=10, alpha=0.35)
    used_scat = ax_pose.scatter([], [], c="yellow", s=60, alpha=0.95, zorder=5)
    thorax_scat = ax_pose.scatter([], [], c="magenta", s=70, alpha=1.0, zorder=6)
    seg1 = Line2D([], [], color="yellow", linewidth=3, alpha=0.9)
    seg2 = Line2D([], [], color="yellow", linewidth=3, alpha=0.9)
    ax_pose.add_line(seg1)
    ax_pose.add_line(seg2)

    t = np.arange(T)
    ax_sig.plot(t, signal, color="cyan", linewidth=1.5)
    ax_sig.set_title(f"Time series: angle {angle_name} (deg)", color="white", fontsize=12)
    ax_sig.set_xlabel("frame", color="white")
    ax_sig.set_ylabel("degrees", color="white")
    ax_sig.tick_params(colors="white")
    ax_sig.grid(True, color="gray", alpha=0.2)
    ax_sig.set_xlim(0, T)
    y_min, y_max = float(np.min(signal)), float(np.max(signal))
    if abs(y_max - y_min) < 1e-6:
        y_min -= 1.0
        y_max += 1.0
    y_pad = max(5.0, 0.1 * (y_max - y_min))
    ax_sig.set_ylim(y_min - y_pad, y_max + y_pad)
    cursor = ax_sig.axvline(0, color="red", linewidth=2)

    def update(frame_idx: int):
        pose = seq_viz[frame_idx]
        valid_j = np.any(pose != 0, axis=1)
        all_pts = pose[valid_j]
        all_scat.set_offsets(all_pts if all_pts.size else np.zeros((0, 2), dtype=np.float32))

        used_pts = []
        for j in used_joint_idx:
            if np.any(pose[j] != 0):
                used_pts.append(pose[j])
        used_scat.set_offsets(np.asarray(used_pts, dtype=np.float32) if used_pts else np.zeros((0, 2), dtype=np.float32))

        lsh = pose[JOINT_INDICES["LShoulder"]]
        rsh = pose[JOINT_INDICES["RShoulder"]]
        neck = pose[JOINT_INDICES["Neck"]]
        thorax = 0.5 * (lsh + rsh)
        if np.any(lsh != 0) and np.any(rsh != 0):
            thorax_scat.set_offsets(np.asarray([thorax], dtype=np.float32))
        else:
            thorax_scat.set_offsets(np.zeros((0, 2), dtype=np.float32))

        if np.any(thorax != 0) and np.any(neck != 0):
            seg1.set_data([thorax[0], neck[0]], [thorax[1], neck[1]])
        else:
            seg1.set_data([], [])

        if np.any(neck != 0) and np.any(rsh != 0):
            seg2.set_data([neck[0], rsh[0]], [neck[1], rsh[1]])
        else:
            seg2.set_data([], [])

        cursor.set_xdata([frame_idx, frame_idx])
        return [all_scat, used_scat, thorax_scat, seg1, seg2, cursor]

    ani = animation.FuncAnimation(fig, update, frames=T, interval=1000 / fps, blit=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(fps=fps, metadata=dict(artist="DTW-DIANA"), bitrate=2200)
    ani.save(str(output_path), writer=writer)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.overwrite = parse_bool(args.overwrite)

    ffmpeg_path = configure_ffmpeg_path()
    if ffmpeg_path:
        print(f"Using ffmpeg: {ffmpeg_path}")
    else:
        print("Warning: imageio-ffmpeg not available; MP4 export may fail if ffmpeg is missing in PATH.")

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selection = pick_samples(
        progress_json=Path(args.progress_json),
        sample_ids_json=Path(args.sample_ids_json),
        num_random=int(args.num_random),
        seed=int(args.seed),
    )
    (out_dir / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    selected = selection["selected"]
    print(f"Selected samples ({len(selected)}): {selected}")

    for idx, sid in enumerate(selected, 1):
        print(f"\n[{idx}/{len(selected)}] Processing {sid}")
        js = resolve_json_path(data_root, args.age, int(args.act), sid)
        sample_dir = out_dir / sid
        sample_dir.mkdir(parents=True, exist_ok=True)

        pose_mp4 = sample_dir / f"{sid}_pose_colored.mp4"
        if args.overwrite or not pose_mp4.exists():
            print(f"  - pose video -> {pose_mp4.name}")
            ani = visualize_action(str(js))
            if ani is not None:
                save_animation(ani, pose_mp4, fps=int(args.fps))

        seq = load_skeleton_sequence_raw(str(js))
        feats = extract_kinematic_features(seq)

        out_joint = sample_dir / f"{sid}_joint_angles.mp4"
        out_center = sample_dir / f"{sid}_limb_centers.mp4"
        out_spine = sample_dir / f"{sid}_limb_spine_angles.mp4"

        if args.overwrite or not out_joint.exists():
            print(f"  - feature video -> {out_joint.name}")
            generate_joint_angles_video(feats["joint_angles"], feats["angle_names"], str(out_joint), fps=int(args.fps))
        if args.overwrite or not out_center.exists():
            print(f"  - feature video -> {out_center.name}")
            generate_limb_centers_video(feats["block_centers"], feats["block_names"], str(out_center), fps=int(args.fps))
        if args.overwrite or not out_spine.exists():
            print(f"  - feature video -> {out_spine.name}")
            generate_spine_angles_video(feats["spine_angles"], feats["block_names"], str(out_spine), fps=int(args.fps))

    # Extra requested video: top1 with used joints + specific time series.
    if selection["top1"]:
        top1_id = selection["top1"][0]
        js = resolve_json_path(data_root, args.age, int(args.act), top1_id)
        out_extra = out_dir / top1_id / f"{top1_id}_used_joints_theta_I_signal.mp4"
        if args.overwrite or not out_extra.exists():
            print(f"\n[extra] generating used-joints+signal video for top1: {top1_id}")
            make_used_joints_signal_video(js, out_extra, angle_name="I", fps=int(args.fps))

    print("\nDone.")
    print(f"Output dir: {out_dir}")


if __name__ == "__main__":
    main()
