from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from dhlab22.adapter import load_samples

from .features import extract_features
from .pipeline_utils import (
    feature_block_stability_stats,
    flatten_keypoints,
    load_action_mapping,
    preprocess_keypoints_2d,
    save_json,
    unflatten_keypoints,
)
from .template_builder import dba_barycenter


def resolve_medoid_artifact_dir(medoid_root: str, age: str, act: int) -> Tuple[Path, List[Dict[str, object]]]:
    root = Path(medoid_root)
    candidates = sorted(root.glob(f"{age}{int(act)}_maxlabel*"))
    if not candidates:
        raise FileNotFoundError(f"No medoid_full directories matching {age}{act}_maxlabel* under {root}")

    mismatches: List[Dict[str, object]] = []
    valid: List[Path] = []
    for cand in candidates:
        manifest_path = cand / "manifest.json"
        result_path = cand / "result.json"
        if not manifest_path.exists() or not result_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if str(manifest.get("age")) == str(age) and int(manifest.get("act")) == int(act):
            valid.append(cand)
        else:
            mismatches.append(
                {
                    "path": str(cand),
                    "manifest_age": manifest.get("age"),
                    "manifest_act": manifest.get("act"),
                }
            )
    if not valid:
        raise FileNotFoundError(
            f"No valid medoid_full artifact found for {age}/{act}; mismatches inspected: {mismatches}"
        )

    preferred = root / f"{age}{int(act)}_maxlabel"
    if preferred in valid:
        return preferred, mismatches
    return valid[0], mismatches


def _save_variable_npz(path: Path, ids: List[str], coord_seqs: List[np.ndarray], feat_seqs: List[np.ndarray]) -> None:
    payload: Dict[str, Any] = {
        "ids": np.asarray(ids, dtype="<U128"),
        "count": np.asarray([len(ids)], dtype=np.int32),
    }
    for idx, arr in enumerate(coord_seqs):
        payload[f"coords_{idx}"] = np.asarray(arr, dtype=np.float32)
    for idx, arr in enumerate(feat_seqs):
        payload[f"features_{idx}"] = np.asarray(arr, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)


def run_stage1_for_action(
    data_root: str,
    medoid_root: str,
    age: str,
    act: int,
    out_dir: Path,
    topk: int = 3,
    dba_iter: int = 10,
) -> Dict[str, Any]:
    """
    Stage 1:
    - review the existing medoid_full artifact
    - keep the selected top-k real medoid samples
    - build one DBA aggregate from the selected top-k templates in normalized 2D coordinate space
    """
    work_dir, mismatches = resolve_medoid_artifact_dir(medoid_root, age, act)
    manifest = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
    result = json.loads((work_dir / "result.json").read_text(encoding="utf-8"))

    mapping = load_action_mapping(data_root, age, act)
    train_rows = load_samples(data_root, age, int(act), "train")
    train_by_id = {str(row["id"]): row for row in train_rows}

    selected_ids = [str(x) for x in result.get("medoid_ids_topk", [])[: int(topk)]]
    if len(selected_ids) < int(topk):
        raise RuntimeError(f"Expected at least {topk} medoids in {work_dir}, found {selected_ids}")

    selected_rows = []
    for sid in selected_ids:
        if sid not in train_by_id:
            raise KeyError(f"Selected medoid {sid} missing from train split for {age}/{act}")
        selected_rows.append(train_by_id[sid])

    coord_templates: List[np.ndarray] = []
    medoid_feature_templates: List[np.ndarray] = []
    per_template_meta: List[Dict[str, object]] = []
    for row in selected_rows:
        sid = str(row["id"])
        kp_norm = preprocess_keypoints_2d(np.asarray(row["keypoints"]), row.get("conf"), mapping)
        feat27 = extract_features(kp_norm, mapping=mapping, use_3d_if_available=False)
        coord_templates.append(np.asarray(kp_norm, dtype=np.float32))
        medoid_feature_templates.append(np.asarray(feat27, dtype=np.float32))
        per_template_meta.append(
            {
                "id": sid,
                "label_index": int(row.get("label_index", -1)),
                "coord_shape": list(kp_norm.shape),
                "feature_shape": list(feat27.shape),
                "source_path": str(row.get("meta", {}).get("path", "")),
            }
        )

    flat_templates = [flatten_keypoints(x) for x in coord_templates]
    dba_flat = dba_barycenter(
        flat_templates,
        n_iter=max(1, int(dba_iter)),
        init_center=flat_templates[0],
        show_progress=False,
        progress_desc=f"stage1 dba {age}/{act}",
    )
    dba_coords = unflatten_keypoints(dba_flat, num_joints=coord_templates[0].shape[1], num_channels=2)
    dba_feature27 = extract_features(dba_coords, mapping=mapping, use_3d_if_available=False)

    cached_feature_stats = feature_block_stability_stats(np.load(work_dir / "features_resampled.npy"))
    stage_dir = out_dir / f"{age}{int(act)}"
    stage_dir.mkdir(parents=True, exist_ok=True)

    _save_variable_npz(
        stage_dir / "selected_medoid_templates.npz",
        ids=selected_ids,
        coord_seqs=coord_templates,
        feat_seqs=medoid_feature_templates,
    )
    np.save(stage_dir / "dba_template_coords.npy", np.asarray(dba_coords, dtype=np.float32))
    np.save(stage_dir / "dba_template_feature27.npy", np.asarray(dba_feature27, dtype=np.float32))

    review = {
        "stage": "stage1",
        "age": str(age),
        "act": int(act),
        "resolved_medoid_artifact_dir": str(work_dir),
        "artifact_mismatches_seen": mismatches,
        "manifest": manifest,
        "result": result,
        "selected_medoid_ids": selected_ids,
        "selected_medoid_metadata": per_template_meta,
        "dba_representation": "normalized_2d_coordinates",
        "dba_justification": (
            "The current medoid_full centrality is computed in the resampled 27D feature space, "
            "but the Stage 2 anomaly module needs joint trajectories and Stage 3/4 need one shared template. "
            "DBA is therefore applied to the selected top-3 normalized 2D coordinate sequences, "
            "not to the unstable raw P_* feature channels."
        ),
        "medoid_selection_vs_dba": {
            "medoid_selection": "Top-k real samples selected from train by minimum average DTW path-local L2 cost in 27D resampled feature space.",
            "dba_aggregation": "One synthetic barycenter sequence built from the selected top-k templates via DTW Barycenter Averaging in normalized coordinate space.",
        },
        "what_is_already_solved": [
            "Train split loading by age/action.",
            "Subset filtering to the maximum clinician label.",
            "2D preprocessing with interpolation, smoothing, root/scale normalization, and shoulder alignment.",
            "Pairwise DTW-based centrality ranking over resampled 27D temporal features.",
            "Top-k medoid retrieval from real samples.",
        ],
        "current_assumptions": [
            "Only the highest label subset is used when subset_mode=max_label.",
            "All sequences are resampled to a common length before medoid distance ranking.",
            "Local medoid distance is the raw L2 norm in 27D feature space.",
            "The medoid_full artifact stores row summaries, not the full pairwise cost matrix.",
        ],
        "current_gaps_for_next_stages": [
            "No single aggregate template existed yet for Stage 2-4 reuse.",
            "No stage-structured anomaly outputs or plots were persisted.",
            "No action-aware biomechanical feature dictionary existed for scoring.",
            "DTW scoring was not cleanly separated from medoid selection.",
        ],
        "feature_stability_audit": cached_feature_stats,
        "interpretability_notes": {
            "medoid_real_sample": "Best for traceability because it points to an actual child/sample and original JSON/video.",
            "dba_aggregate": "Best for consensus because it smooths subject-specific idiosyncrasies, but it is synthetic and less directly inspectable as a single real performance.",
        },
    }
    save_json(stage_dir / "review.json", review)

    lines = [
        f"# Stage 1 Review - {age}{int(act)}",
        "",
        f"- Resolved artifact dir: `{work_dir}`",
        f"- Selected medoid ids: `{', '.join(selected_ids)}`",
        f"- DBA representation: `{review['dba_representation']}`",
        "",
        "## What The Current medoid_full Already Solves",
        "",
    ]
    for item in review["what_is_already_solved"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Current Assumptions", ""])
    for item in review["current_assumptions"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Gaps Closed In This Stage", ""])
    for item in review["current_gaps_for_next_stages"]:
        lines.append(f"- {item}")
    unstable = review["feature_stability_audit"]["unstable_dims"]
    lines.extend(["", "## Feature Stability Audit", ""])
    if unstable:
        for item in unstable[:8]:
            lines.append(
                f"- `{item['name']}` shows large magnitude drift: p99_abs={item['p99_abs']:.3f}, max_abs={item['max_abs']:.3f}"
            )
    else:
        lines.append("- No unstable medoid feature blocks detected at the configured thresholds.")
    lines.extend(
        [
            "",
            "## Interpretability",
            "",
            f"- Real medoid sample: {review['interpretability_notes']['medoid_real_sample']}",
            f"- DBA aggregate: {review['interpretability_notes']['dba_aggregate']}",
        ]
    )
    (stage_dir / "review.md").write_text("\n".join(lines), encoding="utf-8")

    return {
        "review": review,
        "selected_ids": selected_ids,
        "selected_coords": coord_templates,
        "selected_feature27": medoid_feature_templates,
        "dba_coords": np.asarray(dba_coords, dtype=np.float32),
        "dba_feature27": np.asarray(dba_feature27, dtype=np.float32),
        "mapping": mapping,
        "work_dir": str(work_dir),
        "out_dir": str(stage_dir),
    }
