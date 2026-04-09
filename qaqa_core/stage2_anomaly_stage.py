from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .action_feature_spec import candidate_joint_names_for_action
from .anomaly import acceleration_sequence, dbscan_outliers, kdist, select_epsilon_by_max_slope


def _labels_to_colors(labels: np.ndarray) -> List[str]:
    palette = ["#4da3ff", "#56ccf2", "#27ae60", "#f2c94c", "#b38cf2", "#f2994a"]
    colors: List[str] = []
    for lab in labels.tolist():
        if int(lab) == -1:
            colors.append("#eb5757")
        elif int(lab) < 0:
            colors.append("#999999")
        else:
            colors.append(palette[int(lab) % len(palette)])
    return colors


def compute_discrete_t(outliers_template: int, outliers_test: int) -> Dict[str, float]:
    """
    Paper ambiguity note:
    the denominator of |o_t - o_s| / ? is not consistently specified.
    We use max(o_t, o_s, 1) so the ratio is symmetric and bounded in [0, 1].
    """
    denom = max(int(outliers_template), int(outliers_test), 1)
    ratio = abs(int(outliers_template) - int(outliers_test)) / float(denom)
    if ratio == 0:
        t_val = 1.0
    elif ratio <= 0.3:
        t_val = 0.2
    elif ratio <= 0.5:
        t_val = 0.15
    else:
        t_val = 0.1
    return {"ratio": float(ratio), "t": float(t_val), "denominator": float(denom)}


def rank_informative_joints(
    template_coords: Sequence[np.ndarray],
    mapping: Dict[str, int],
    action: int,
    topn: int = 4,
    dt: float = 1.0 / 30.0,
) -> List[Dict[str, Any]]:
    candidate_names = candidate_joint_names_for_action(int(action))
    rows: List[Dict[str, Any]] = []
    for name in candidate_names:
        idx = mapping.get(name)
        if idx is None:
            continue
        per_template_scores = []
        for seq in template_coords:
            acc = acceleration_sequence(seq, time=dt, joints_subset=[idx])
            if acc.size == 0:
                per_template_scores.append(0.0)
            else:
                per_template_scores.append(float(np.mean(acc[:, 0])))
        rows.append(
            {
                "joint_name": str(name),
                "joint_index": int(idx),
                "mean_template_acceleration": float(np.mean(per_template_scores) if per_template_scores else 0.0),
            }
        )
    rows.sort(
        key=lambda item: (
            -float(item["mean_template_acceleration"]),
            int(item["joint_index"]),
            str(item["joint_name"]),
        )
    )
    return rows[: max(1, int(topn))]


def run_stage2_for_case(
    template_coords: np.ndarray,
    test_coords: np.ndarray,
    mapping: Dict[str, int],
    action: int,
    selected_joints: Sequence[Dict[str, Any]],
    out_dir: Path,
    dt: float = 1.0 / 30.0,
    min_samples: int = 5,
) -> Dict[str, Any]:
    joint_names = [str(item["joint_name"]) for item in selected_joints]
    joint_indices = [int(item["joint_index"]) for item in selected_joints]

    acc_template = acceleration_sequence(template_coords, time=dt, joints_subset=joint_indices)
    acc_test = acceleration_sequence(test_coords, time=dt, joints_subset=joint_indices)

    combined = np.vstack([acc_template, acc_test]) if acc_template.size and acc_test.size else np.zeros((0, len(joint_indices)))
    kd = kdist(combined, k=int(min_samples)) if combined.size else np.zeros((0,), dtype=np.float64)
    eps = select_epsilon_by_max_slope(kd) if kd.size else 1e-3

    outliers_template, labels_template = dbscan_outliers(acc_template, eps=float(eps), min_samples=int(min_samples))
    outliers_test, labels_test = dbscan_outliers(acc_test, eps=float(eps), min_samples=int(min_samples))
    t_meta = compute_discrete_t(outliers_template, outliers_test)

    per_joint = []
    for col, joint_name in enumerate(joint_names):
        arr_t = acc_template[:, [col]] if acc_template.size else np.zeros((0, 1), dtype=np.float64)
        arr_s = acc_test[:, [col]] if acc_test.size else np.zeros((0, 1), dtype=np.float64)
        joint_combined = np.vstack([arr_t, arr_s]) if arr_t.size and arr_s.size else np.zeros((0, 1), dtype=np.float64)
        joint_kd = kdist(joint_combined, k=int(min_samples)) if joint_combined.size else np.zeros((0,), dtype=np.float64)
        joint_eps = select_epsilon_by_max_slope(joint_kd) if joint_kd.size else 1e-3
        jt_out_t, jt_labels_t = dbscan_outliers(arr_t, eps=float(joint_eps), min_samples=int(min_samples))
        jt_out_s, jt_labels_s = dbscan_outliers(arr_s, eps=float(joint_eps), min_samples=int(min_samples))
        per_joint.append(
            {
                "joint_name": joint_name,
                "joint_index": int(joint_indices[col]),
                "eps": float(joint_eps),
                "template_outliers": int(jt_out_t),
                "test_outliers": int(jt_out_s),
                "template_labels": jt_labels_t.tolist(),
                "test_labels": jt_labels_s.tolist(),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "acceleration_template.npy", np.asarray(acc_template, dtype=np.float32))
    np.save(out_dir / "acceleration_test.npy", np.asarray(acc_test, dtype=np.float32))
    np.save(out_dir / "cluster_labels_template.npy", np.asarray(labels_template, dtype=np.int32))
    np.save(out_dir / "cluster_labels_test.npy", np.asarray(labels_test, dtype=np.int32))

    summary = {
        "stage": "stage2",
        "action": int(action),
        "joint_names": joint_names,
        "joint_indices": [int(x) for x in joint_indices],
        "acceleration_shape_template": list(acc_template.shape),
        "acceleration_shape_test": list(acc_test.shape),
        "dbscan_min_samples": int(min_samples),
        "eps_overall": float(eps),
        "outliers_template": int(outliers_template),
        "outliers_test": int(outliers_test),
        "ratio": float(t_meta["ratio"]),
        "t": float(t_meta["t"]),
        "t_definition": (
            "t is a discrete confidence coefficient derived from the symmetric outlier-count mismatch "
            "ratio = |o_template - o_test| / max(o_template, o_test, 1)."
        ),
        "paper_ambiguity_note": (
            "The paper does not clearly specify the denominator or whether outlier counting should be joint-wise or pooled. "
            "This implementation uses the pooled selected-joint acceleration cloud with a symmetric denominator."
        ),
        "per_joint": per_joint,
    }
    (out_dir / "anomaly_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(2, max(1, len(joint_names)), figsize=(4.3 * max(1, len(joint_names)), 7), squeeze=False)
    for col, joint_name in enumerate(joint_names):
        arr_t = acc_template[:, col] if acc_template.size else np.zeros((0,), dtype=np.float64)
        arr_s = acc_test[:, col] if acc_test.size else np.zeros((0,), dtype=np.float64)
        jt = per_joint[col]
        t_labels = np.asarray(jt["template_labels"], dtype=np.int32)
        s_labels = np.asarray(jt["test_labels"], dtype=np.int32)

        axes[0, col].scatter(
            np.arange(arr_t.shape[0]),
            arr_t,
            c=_labels_to_colors(t_labels),
            s=18,
            alpha=0.9,
        )
        axes[0, col].set_title(
            f"{joint_name} | template\nout={jt['template_outliers']} eps={jt['eps']:.3f}",
            fontsize=10,
        )
        axes[0, col].set_xlabel("frame index")
        axes[0, col].set_ylabel("acceleration")
        axes[0, col].grid(alpha=0.3)

        axes[1, col].scatter(
            np.arange(arr_s.shape[0]),
            arr_s,
            c=_labels_to_colors(s_labels),
            s=18,
            alpha=0.9,
        )
        axes[1, col].set_title(
            f"{joint_name} | test\nout={jt['test_outliers']} eps={jt['eps']:.3f}",
            fontsize=10,
        )
        axes[1, col].set_xlabel("frame index")
        axes[1, col].set_ylabel("acceleration")
        axes[1, col].grid(alpha=0.3)

    fig.suptitle(
        f"Stage 2 acceleration clustering | action {int(action)} | t={summary['t']:.2f} | ratio={summary['ratio']:.3f}",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "acceleration_clustering.png", dpi=160)
    plt.close(fig)

    return summary
