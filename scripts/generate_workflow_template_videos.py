from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import BODY25_JOINTS
from core.graph import INWARD_EDGES
from dhlab22.adapter import load_samples
from qaqa_core.pipeline_utils import flatten_keypoints, load_action_mapping, preprocess_keypoints_2d, unflatten_keypoints
from qaqa_core.template_builder import dba_barycenter

FACE_JOINT_NAMES = ("Nose", "LEye", "REye", "LEar", "REar")
FACE_JOINT_INDICES = tuple(BODY25_JOINTS.index(name) for name in FACE_JOINT_NAMES if name in BODY25_JOINTS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Generate template videos inside action_quality_workflow_* folders")
    parser.add_argument("--workflow_dir", action="append", default=[], help="Workflow directory. May be passed multiple times.")
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--dba_iter", type=int, default=10)
    parser.add_argument("--overwrite", type=str, default="false")
    return parser.parse_args()


def parse_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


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


def _valid_pose_points(seq: np.ndarray, hidden_indices: Sequence[int] = ()) -> np.ndarray:
    pose = np.asarray(seq, dtype=np.float32)
    valid = np.any(pose != 0, axis=2)
    if hidden_indices:
        valid[:, list(hidden_indices)] = False
    if not np.any(valid):
        return np.zeros((0, 2), dtype=np.float32)
    return pose[valid]


def _pose_bounds(seq: np.ndarray, hidden_indices: Sequence[int] = ()) -> Tuple[float, float, float, float]:
    pts = _valid_pose_points(seq, hidden_indices=hidden_indices)
    if pts.size == 0:
        return -2.0, 2.0, -2.0, 2.0
    xv = pts[:, 0]
    yv = -pts[:, 1]
    min_x, max_x = float(np.min(xv)), float(np.max(xv))
    min_y, max_y = float(np.min(yv)), float(np.max(yv))
    pad_x = max(0.25, 0.12 * max(max_x - min_x, 1e-3))
    pad_y = max(0.25, 0.12 * max(max_y - min_y, 1e-3))
    return min_x - pad_x, max_x + pad_x, min_y - pad_y, max_y + pad_y


def _setup_pose_axis(ax: plt.Axes, bounds: Tuple[float, float, float, float], hidden_indices: Sequence[int] = ()) -> Dict[str, Any]:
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
    title = ax.set_title("", color="white", fontsize=12)
    return {"lines": lines, "scat": scat, "title": title, "hidden_indices": set(int(x) for x in hidden_indices)}


def _update_pose_axis(axis_state: Dict[str, Any], pose_xy: np.ndarray, title: str) -> List[Any]:
    pose = np.asarray(pose_xy, dtype=np.float32).copy()
    pose[:, 1] *= -1.0
    valid = np.any(pose != 0, axis=1)
    hidden = axis_state.get("hidden_indices", set())
    if hidden:
        valid[list(hidden)] = False
    for line, (child, parent) in zip(axis_state["lines"], INWARD_EDGES):
        if child in hidden or parent in hidden:
            line.set_data([], [])
        elif valid[child] and valid[parent]:
            p1 = pose[child]
            p2 = pose[parent]
            line.set_data([p1[0], p2[0]], [p1[1], p2[1]])
        else:
            line.set_data([], [])
    pts = pose[valid]
    axis_state["scat"].set_offsets(pts if pts.size else np.zeros((0, 2), dtype=np.float32))
    axis_state["title"].set_text(title)
    return list(axis_state["lines"]) + [axis_state["scat"], axis_state["title"]]


def save_pose_video(
    seq: np.ndarray,
    out_path: Path,
    title: str,
    subtitle: str,
    fps: int = 12,
    hidden_indices: Sequence[int] = (),
) -> None:
    configure_ffmpeg()
    coords = np.asarray(seq, dtype=np.float32)
    fig = plt.figure(figsize=(7.5, 7.8))
    fig.patch.set_facecolor("black")
    ax = fig.add_subplot(1, 1, 1)
    axis_state = _setup_pose_axis(ax, _pose_bounds(coords, hidden_indices=hidden_indices), hidden_indices=hidden_indices)
    info = fig.text(
        0.02,
        0.02,
        "",
        color="white",
        fontsize=10,
        ha="left",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#111111", "ec": "#444444", "alpha": 0.9},
    )

    def update(frame_idx: int) -> List[Any]:
        artists = _update_pose_axis(axis_state, coords[frame_idx], f"{title}")
        info.set_text(f"{subtitle} | frame {frame_idx + 1}/{coords.shape[0]}")
        artists.append(info)
        return artists

    fig.suptitle(title, color="white", fontsize=14)
    ani = animation.FuncAnimation(fig, update, frames=coords.shape[0], interval=1000 / max(int(fps), 1), blit=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(fps=max(int(fps), 1), metadata=dict(artist="DTW-DIANA"), bitrate=2200)
    ani.save(str(out_path), writer=writer)
    plt.close(fig)


def _load_cached_stage1(stage1_dir: Path) -> Dict[str, Any]:
    review = json.loads((stage1_dir / "review.json").read_text(encoding="utf-8"))
    payload = np.load(stage1_dir / "selected_medoid_templates.npz", allow_pickle=True)
    ids = [str(x) for x in payload["ids"].tolist()]
    coords = [np.asarray(payload[f"coords_{idx}"], dtype=np.float32) for idx in range(int(payload["count"][0]))]
    dba = np.asarray(np.load(stage1_dir / "dba_template_coords.npy"), dtype=np.float32)
    return {
        "review": review,
        "selected_ids": ids,
        "selected_coords": coords,
        "dba_coords": dba,
    }


def _rebuild_templates(
    *,
    data_root: str,
    age: str,
    act: int,
    medoid_dir: Path,
    selected_ids: Sequence[str],
    dba_iter: int,
) -> Dict[str, Any]:
    mapping = load_action_mapping(data_root, age, int(act))
    train_rows = load_samples(data_root, age, int(act), "train")
    train_by_id = {str(row["id"]): row for row in train_rows}

    coord_templates: List[np.ndarray] = []
    for sid in selected_ids:
        row = train_by_id.get(str(sid))
        if row is None:
            raise KeyError(f"Selected medoid {sid} missing from train split for {age}/{act}")
        kp_norm = preprocess_keypoints_2d(np.asarray(row["keypoints"]), row.get("conf"), mapping)
        coord_templates.append(np.asarray(kp_norm, dtype=np.float32))

    flat_templates = [flatten_keypoints(x) for x in coord_templates]
    dba_flat = dba_barycenter(
        flat_templates,
        n_iter=max(1, int(dba_iter)),
        init_center=flat_templates[0],
        show_progress=False,
        progress_desc=f"template dba {age}/{act}",
    )
    dba_coords = unflatten_keypoints(dba_flat, num_joints=coord_templates[0].shape[1], num_channels=2)
    return {
        "selected_ids": [str(x) for x in selected_ids],
        "selected_coords": coord_templates,
        "dba_coords": np.asarray(dba_coords, dtype=np.float32),
        "resolved_medoid_artifact_dir": str(medoid_dir).replace("\\", "/"),
    }


def _workflow_dirs_from_args(items: Sequence[str]) -> List[Path]:
    if items:
        return [Path(item) for item in items]
    return sorted(Path("results").glob("action_quality_workflow_*"))


def main() -> None:
    args = parse_args()
    overwrite = parse_bool(args.overwrite)
    workflow_dirs = _workflow_dirs_from_args(args.workflow_dir)
    if not workflow_dirs:
        raise FileNotFoundError("No action_quality_workflow_* directories found.")

    for workflow_dir in workflow_dirs:
        stage1_root = workflow_dir / "stage1"
        if not stage1_root.exists():
            raise FileNotFoundError(f"Missing stage1 directory in workflow: {workflow_dir}")

        template_root = workflow_dir / "template"
        template_root.mkdir(parents=True, exist_ok=True)
        action_dirs = sorted([p for p in stage1_root.iterdir() if p.is_dir()])
        index_lines = [
            "# Template Videos",
            "",
            "Estos videos muestran los templates reales (medoids top-k) y el DBA agregado usados por Stage 1.",
            "",
            "## Selection Criterion",
            "",
            "- Los templates reales se toman de `result.json` en `artifacts/medoid_full/*`.",
            "- `medoid_parts.py finalize` solo recalcula/escribe el ranking top-k de medoids reales; no crea videos ni un template nuevo.",
            "- El criterio del ranking es: menor distancia DTW promedio fila-a-fila dentro del subset `max_label`, usando features 27D remuestreadas.",
            "- `run_action_quality_stages.py` usa por defecto `topk=3`: conserva esos 3 medoids reales y construye 1 DBA agregado en coordenadas normalizadas.",
            "",
            "## Actions",
            "",
        ]

        catalog: List[Dict[str, Any]] = []
        for stage1_dir in action_dirs:
            cached = _load_cached_stage1(stage1_dir)
            review = cached["review"]
            age = str(review["age"])
            act = int(review["act"])
            medoid_dir = Path(str(review["resolved_medoid_artifact_dir"]).replace("\\", "/"))
            result = json.loads((medoid_dir / "result.json").read_text(encoding="utf-8"))
            current_ids = [str(x) for x in result.get("medoid_ids_topk", [])[: len(cached["selected_ids"])]]
            use_cache = current_ids == cached["selected_ids"]
            if use_cache:
                selected_ids = cached["selected_ids"]
                selected_coords = cached["selected_coords"]
                dba_coords = cached["dba_coords"]
                source_mode = "workflow_stage1_cache"
            else:
                rebuilt = _rebuild_templates(
                    data_root=args.data_root,
                    age=age,
                    act=act,
                    medoid_dir=medoid_dir,
                    selected_ids=current_ids,
                    dba_iter=int(args.dba_iter),
                )
                selected_ids = rebuilt["selected_ids"]
                selected_coords = rebuilt["selected_coords"]
                dba_coords = rebuilt["dba_coords"]
                source_mode = "rebuilt_from_current_medoid_result"

            action_key = f"{age}{act}"
            action_out_dir = template_root / action_key
            action_out_dir.mkdir(parents=True, exist_ok=True)

            selection_payload = {
                "age": age,
                "act": act,
                "source_mode": source_mode,
                "resolved_medoid_artifact_dir": str(medoid_dir).replace("\\", "/"),
                "result_topk": [str(x) for x in result.get("medoid_ids_topk", [])[: len(selected_ids)]],
                "selected_medoid_ids": selected_ids,
                "avg_distance_topk": [float(x) for x in result.get("avg_distance_topk", [])[: len(selected_ids)]],
                "dba_length": int(dba_coords.shape[0]),
                "medoid_lengths": [int(seq.shape[0]) for seq in selected_coords],
                "body_only_hidden_joints": list(FACE_JOINT_NAMES),
            }
            (action_out_dir / "selection.json").write_text(json.dumps(selection_payload, indent=2), encoding="utf-8")

            for rank, (sid, seq) in enumerate(zip(selected_ids, selected_coords), start=1):
                out_path = action_out_dir / f"medoid_rank{rank}_{sid}.mp4"
                if overwrite or not out_path.exists():
                    save_pose_video(
                        seq,
                        out_path=out_path,
                        title=f"{action_key} medoid rank {rank}",
                        subtitle=sid,
                        fps=int(args.fps),
                    )
                body_only_path = action_out_dir / f"medoid_rank{rank}_{sid}_body_only.mp4"
                if overwrite or not body_only_path.exists():
                    save_pose_video(
                        seq,
                        out_path=body_only_path,
                        title=f"{action_key} medoid rank {rank} | body only",
                        subtitle=f"{sid} | face hidden for inspection",
                        fps=int(args.fps),
                        hidden_indices=FACE_JOINT_INDICES,
                    )

            dba_out = action_out_dir / "dba_template.mp4"
            if overwrite or not dba_out.exists():
                save_pose_video(
                    dba_coords,
                    out_path=dba_out,
                    title=f"{action_key} DBA template",
                    subtitle="synthetic barycenter from top-3 medoids",
                    fps=int(args.fps),
                )
            dba_body_only_out = action_out_dir / "dba_template_body_only.mp4"
            if overwrite or not dba_body_only_out.exists():
                save_pose_video(
                    dba_coords,
                    out_path=dba_body_only_out,
                    title=f"{action_key} DBA template | body only",
                    subtitle="synthetic barycenter from top-3 medoids | face hidden",
                    fps=int(args.fps),
                    hidden_indices=FACE_JOINT_INDICES,
                )

            catalog.append(
                {
                    "action_key": action_key,
                    "selected_medoid_ids": selected_ids,
                    "source_mode": source_mode,
                    "action_dir": str(action_out_dir).replace("\\", "/"),
                }
            )
            index_lines.append(
                f"- `{action_key}`: medoids `{', '.join(selected_ids)}` + `dba_template.mp4`; "
                f"tambien `*_body_only.mp4` con cara oculta para inspeccion visual "
                f"(source `{source_mode}`)"
            )

        (template_root / "index.md").write_text("\n".join(index_lines), encoding="utf-8")
        (template_root / "template_catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
        print(f"[ok] Template videos written to: {template_root}")


if __name__ == "__main__":
    main()
