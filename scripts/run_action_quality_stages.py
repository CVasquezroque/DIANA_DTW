from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dhlab22.adapter import load_samples
from qaqa_core.action_feature_spec import (
    extract_action_feature_matrix,
    feature_dictionary_payload,
    feature_names_for_action,
    feature_specs_for_action,
)
from qaqa_core.pipeline_utils import load_action_mapping, preprocess_keypoints_2d
from qaqa_core.stage1_review import run_stage1_for_action
from qaqa_core.stage2_anomaly_stage import rank_informative_joints, run_stage2_for_case
from qaqa_core.stage4_alignment import compute_feature_scales, dtw_align_features, save_stage4_artifacts, summarize_alignment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run the restricted four-stage action-quality workflow")
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--medoid_root", type=str, default="artifacts/medoid_full")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--age", type=str, default="A")
    parser.add_argument("--acts", type=str, default="1,2,3,4")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--dba_iter", type=int, default=10)
    parser.add_argument("--n_examples", type=int, default=5)
    parser.add_argument("--fps", type=float, default=30.0)
    return parser.parse_args()


def _acts_from_arg(v: str) -> List[int]:
    acts = [int(x.strip()) for x in str(v).split(",") if x.strip()]
    if any(act not in {1, 2, 3, 4} for act in acts):
        raise ValueError(f"Only actions 1,2,3,4 are supported in this restricted workflow, got {acts}")
    return acts


def _distance_percentiles(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ordered = sorted(rows, key=lambda item: (float(item["quick_distance_mean"]), str(item["sample_id"])))
    denom = max(1, len(ordered) - 1)
    out = []
    for rank, row in enumerate(ordered):
        cur = dict(row)
        cur["distance_rank"] = int(rank + 1)
        cur["distance_percentile"] = float(rank / denom)
        out.append(cur)
    return out


def _pick_closest(rows: Sequence[Dict[str, Any]], target_pct: float) -> Dict[str, Any]:
    return min(
        rows,
        key=lambda item: (
            abs(float(item["distance_percentile"]) - float(target_pct)),
            float(item["quick_distance_mean"]),
            str(item["sample_id"]),
        ),
    )


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def main() -> None:
    args = parse_args()
    age = str(args.age).strip().upper()
    acts = _acts_from_arg(args.acts)
    if age not in {"A", "B", "C"}:
        raise ValueError(f"This restricted workflow only supports age groups A, B, and C, got {age!r}")
    if int(args.n_examples) != 5:
        raise ValueError(f"This restricted workflow is locked to 5 representative test examples, got {args.n_examples}")

    out_dir = Path(args.out_dir) if args.out_dir else Path(f"results/action_quality_workflow_{age}")
    stage1_root = out_dir / "stage1"
    stage2_root = out_dir / "stage2"
    stage3_root = out_dir / "stage3"
    stage4_root = out_dir / "stage4"
    for p in [stage1_root, stage2_root, stage3_root, stage4_root]:
        p.mkdir(parents=True, exist_ok=True)

    (stage3_root / "feature_dictionary.json").write_text(
        json.dumps(feature_dictionary_payload(acts), indent=2),
        encoding="utf-8",
    )

    stage1_by_action: Dict[int, Dict[str, Any]] = {}
    stage3_by_action: Dict[int, Dict[str, Any]] = {}
    test_cache: Dict[int, Dict[str, Dict[str, Any]]] = {}
    screening_rows: List[Dict[str, Any]] = []
    joint_rank_rows: List[Dict[str, Any]] = []

    for act in acts:
        stage1 = run_stage1_for_action(
            data_root=args.data_root,
            medoid_root=args.medoid_root,
            age=age,
            act=int(act),
            out_dir=stage1_root,
            topk=int(args.topk),
            dba_iter=int(args.dba_iter),
        )
        stage1_by_action[int(act)] = stage1

        mapping = load_action_mapping(args.data_root, age, int(act))
        template_features = extract_action_feature_matrix(stage1["dba_coords"], mapping=mapping, action=int(act))
        medoid_action_features = [
            extract_action_feature_matrix(coords, mapping=mapping, action=int(act))
            for coords in stage1["selected_coords"]
        ]
        feature_scales = compute_feature_scales(medoid_action_features + [template_features])
        feature_names = feature_names_for_action(int(act))
        action_stage3_dir = stage3_root / f"{age}{int(act)}"
        action_stage3_dir.mkdir(parents=True, exist_ok=True)
        np.save(action_stage3_dir / "template_feature_matrix.npy", np.asarray(template_features, dtype=np.float32))
        np.save(action_stage3_dir / "feature_scales.npy", np.asarray(feature_scales, dtype=np.float32))
        (action_stage3_dir / "feature_names.json").write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
        (action_stage3_dir / "feature_specs.json").write_text(
            json.dumps(feature_specs_for_action(int(act)), indent=2),
            encoding="utf-8",
        )

        selected_joints = rank_informative_joints(
            template_coords=stage1["selected_coords"],
            mapping=mapping,
            action=int(act),
            topn=4,
            dt=1.0 / float(args.fps),
        )
        joint_rank_rows.extend(
            [
                {
                    "action": int(act),
                    "joint_name": str(item["joint_name"]),
                    "joint_index": int(item["joint_index"]),
                    "mean_template_acceleration": float(item["mean_template_acceleration"]),
                }
                for item in selected_joints
            ]
        )
        (stage2_root / f"{age}{int(act)}_joint_relevance.json").write_text(
            json.dumps(selected_joints, indent=2),
            encoding="utf-8",
        )

        stage3_by_action[int(act)] = {
            "mapping": mapping,
            "template_features": template_features,
            "feature_scales": feature_scales,
            "feature_names": feature_names,
            "selected_joints": selected_joints,
        }

        action_test_rows = load_samples(args.data_root, age, int(act), "test")
        action_cache: Dict[str, Dict[str, Any]] = {}
        for row in action_test_rows:
            sample_id = str(row["id"])
            kp_norm = preprocess_keypoints_2d(np.asarray(row["keypoints"]), row.get("conf"), mapping)
            f_test = extract_action_feature_matrix(kp_norm, mapping=mapping, action=int(act))
            quick_alignment = dtw_align_features(f_test, template_features, feature_scales)
            item = {
                "sample_id": sample_id,
                "age": age,
                "act": int(act),
                "label_index": int(row.get("label_index", -1)),
                "sample_len": int(kp_norm.shape[0]),
                "quick_distance_mean": float(quick_alignment["distance_mean"]),
                "quick_distance_total": float(quick_alignment["distance_total"]),
            }
            action_cache[sample_id] = {
                "row": row,
                "kp_norm": kp_norm,
                "features": f_test,
                "quick_alignment": quick_alignment,
                "screening": item,
            }
            screening_rows.append(item)
        test_cache[int(act)] = action_cache

    screening_by_action: Dict[int, List[Dict[str, Any]]] = {}
    for act in acts:
        action_rows = [row for row in screening_rows if int(row["act"]) == int(act)]
        action_rows = _distance_percentiles(action_rows)
        screening_by_action[int(act)] = action_rows

    selected_cases: List[Dict[str, Any]] = []
    used_pairs = set()
    for act in acts:
        pick = _pick_closest(screening_by_action[int(act)], 0.50)
        pick = dict(pick)
        pick["selection_reason"] = "closest_to_action_median_distance"
        selected_cases.append(pick)
        used_pairs.add((pick["act"], pick["sample_id"]))

    remaining = [
        row
        for rows in screening_by_action.values()
        for row in rows
        if (int(row["act"]), str(row["sample_id"])) not in used_pairs
    ]
    fifth = _pick_closest(remaining, 0.90)
    fifth = dict(fifth)
    fifth["selection_reason"] = "closest_to_global_90th_percentile_distance"
    selected_cases.append(fifth)

    selected_cases = sorted(selected_cases, key=lambda item: (int(item["act"]), float(item["distance_percentile"]), str(item["sample_id"])))
    (out_dir / "selected_test_examples.json").write_text(json.dumps(selected_cases, indent=2), encoding="utf-8")
    _write_csv(
        out_dir / "test_screening.csv",
        rows=[row for rows in screening_by_action.values() for row in rows],
        fieldnames=[
            "sample_id",
            "age",
            "act",
            "label_index",
            "sample_len",
            "quick_distance_mean",
            "quick_distance_total",
            "distance_rank",
            "distance_percentile",
        ],
    )
    _write_csv(
        out_dir / "stage2_joint_ranking.csv",
        rows=joint_rank_rows,
        fieldnames=["action", "joint_name", "joint_index", "mean_template_acceleration"],
    )

    validation_rows: List[Dict[str, Any]] = []
    case_rows: List[Dict[str, Any]] = []
    for case in selected_cases:
        act = int(case["act"])
        sample_id = str(case["sample_id"])
        cache_item = test_cache[act][sample_id]
        stage1 = stage1_by_action[act]
        stage3 = stage3_by_action[act]

        case_key = f"{age}{act}_{sample_id}"
        case_stage2_dir = stage2_root / case_key
        case_stage3_dir = stage3_root / case_key
        case_stage4_dir = stage4_root / case_key
        case_stage3_dir.mkdir(parents=True, exist_ok=True)

        stage2_summary = run_stage2_for_case(
            template_coords=stage1["dba_coords"],
            test_coords=cache_item["kp_norm"],
            mapping=stage3["mapping"],
            action=act,
            selected_joints=stage3["selected_joints"],
            out_dir=case_stage2_dir,
            dt=1.0 / float(args.fps),
            min_samples=5,
        )

        np.save(case_stage3_dir / "F_template.npy", np.asarray(stage3["template_features"], dtype=np.float32))
        np.save(case_stage3_dir / "F_test.npy", np.asarray(cache_item["features"], dtype=np.float32))
        (case_stage3_dir / "feature_names.json").write_text(json.dumps(stage3["feature_names"], indent=2), encoding="utf-8")
        (case_stage3_dir / "feature_shapes.json").write_text(
            json.dumps(
                {
                    "F_template_shape": list(np.asarray(stage3["template_features"]).shape),
                    "F_test_shape": list(np.asarray(cache_item["features"]).shape),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        alignment = dtw_align_features(
            cache_item["features"],
            stage3["template_features"],
            stage3["feature_scales"],
        )
        summary = summarize_alignment(alignment, stage3["feature_names"], t_value=float(stage2_summary["t"]))
        save_stage4_artifacts(
            case_stage4_dir,
            alignment,
            summary,
            stage3["feature_names"],
            template_coords=stage1["dba_coords"],
            test_coords=cache_item["kp_norm"],
            fps=max(8, min(15, int(args.fps // 2) if args.fps > 1 else 12)),
        )

        case_row = {
            "age": age,
            "act": act,
            "sample_id": sample_id,
            "label_index": int(case["label_index"]),
            "selection_reason": str(case["selection_reason"]),
            "distance_percentile": float(case["distance_percentile"]),
            "quick_distance_mean": float(case["quick_distance_mean"]),
            "stage2_t": float(stage2_summary["t"]),
            "stage2_ratio": float(stage2_summary["ratio"]),
            "stage4_adjusted_score": float(summary["adjusted_score"]),
            "stage4_q_mean": float(summary["q_mean"]),
            "stage4_q_max": float(summary["q_max"]),
            "stage4_path_length": int(summary["path_length"]),
            "stage4_video": str(case_stage4_dir / "template_test_comparison.mp4"),
            "stage2_dir": str(case_stage2_dir),
            "stage3_dir": str(case_stage3_dir),
            "stage4_dir": str(case_stage4_dir),
        }
        case_rows.append(case_row)
        validation_rows.append(
            {
                "case": case_key,
                "F_template_shape": list(np.asarray(stage3["template_features"]).shape),
                "F_test_shape": list(np.asarray(cache_item["features"]).shape),
                "selected_joint_names": [item["joint_name"] for item in stage3["selected_joints"]],
                "path_length": int(summary["path_length"]),
                "t": float(stage2_summary["t"]),
                "q_mean": float(summary["q_mean"]),
                "adjusted_score": float(summary["adjusted_score"]),
            }
        )

    _write_csv(
        out_dir / "selected_case_summary.csv",
        rows=case_rows,
        fieldnames=[
            "age",
            "act",
            "sample_id",
            "label_index",
            "selection_reason",
            "distance_percentile",
            "quick_distance_mean",
            "stage2_t",
            "stage2_ratio",
            "stage4_adjusted_score",
            "stage4_q_mean",
            "stage4_q_max",
            "stage4_path_length",
            "stage4_video",
            "stage2_dir",
            "stage3_dir",
            "stage4_dir",
        ],
    )
    (out_dir / "validation_examples.json").write_text(json.dumps(validation_rows, indent=2), encoding="utf-8")

    review_lines = [
        "# Restricted Four-Stage Action Quality Workflow",
        "",
        "## Scope",
        "",
        f"- Age group: `{age}`",
        f"- Actions: `{', '.join(str(act) for act in acts)}`",
        "- Full Stage 2-4 execution is restricted to exactly five deterministic test examples.",
        "",
        "## Stage Flow",
        "",
        "1. Stage 1 reviews the existing medoid_full artifacts, keeps the selected top-3 real medoid samples, and builds one DBA aggregate template per action in normalized coordinate space.",
        "2. Stage 2 runs acceleration-based anomaly detection with DBSCAN over informative action-specific joints and produces the anomaly-derived coefficient t.",
        "3. Stage 3 builds action-aware biomechanical feature matrices F of shape [T, d] from the shared preprocessed coordinates.",
        "4. Stage 4 aligns F_test against F_temp with DTW, computes aligned-pair discrepancy q_k, and produces debugging outputs and summary statistics.",
        "",
        "## Representative Test Selection",
        "",
        "- Quick screening is done on all test samples using only a lightweight DTW distance from the Stage 3 action feature matrix to the Stage 1 DBA template.",
        "- One sample per action is selected as the case closest to the 50th percentile of the action-wise quick-distance distribution.",
        "- One extra case is selected as the remaining sample closest to the 90th percentile globally, to include a more difficult example.",
        "",
        "## Selected Cases",
        "",
    ]
    for row in case_rows:
        review_lines.append(
            f"- act `{row['act']}` | sample `{row['sample_id']}` | label `{row['label_index']}` | selection `{row['selection_reason']}` | "
            f"quick pct `{row['distance_percentile']:.3f}` | t `{row['stage2_t']:.2f}` | adjusted score `{row['stage4_adjusted_score']:.3f}`"
        )
    review_lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Stage 1 preserves the current medoid_full selection logic; only the aggregate template construction is new.",
            "- Stage 3 does not reuse the raw 27D medoid feature vector for scoring because its P-block dimensions show extreme magnitude instability in the cached medoid_full artifacts.",
            "- Stage 4 preserves original sequence lengths and uses DTW for temporal alignment rather than resampling away timing differences.",
            "- Each Stage 4 case now also includes `template_test_comparison.mp4`, a DTW-synchronized side-by-side comparison video.",
        ]
    )
    (out_dir / "index.md").write_text("\n".join(review_lines), encoding="utf-8")

    print(f"[ok] Workflow outputs written to: {out_dir}")
    print(f"[ok] Stage 1 dirs: {stage1_root}")
    print(f"[ok] Stage 2 dirs: {stage2_root}")
    print(f"[ok] Stage 3 dirs: {stage3_root}")
    print(f"[ok] Stage 4 dirs: {stage4_root}")


if __name__ == "__main__":
    main()
