import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_ranking(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def group_dir(root: Path, age: str, act: int, label_pool: str) -> Path:
    return root / f"{age}{int(act)}_{label_pool}_QC"


def compare_sequences(name: str, a: Sequence[Any], b: Sequence[Any]) -> List[str]:
    if list(a) == list(b):
        return []
    return [f"{name} differs"]


def compare_group(
    templates_a: Path,
    templates_b: Path,
    age: str,
    act: int,
    label_pool: str,
    tolerance: float,
) -> List[str]:
    errors: List[str] = []
    dir_a = group_dir(templates_a, age, act, label_pool)
    dir_b = group_dir(templates_b, age, act, label_pool)
    meta_a = load_json(dir_a / "template_selection_metadata.json")
    meta_b = load_json(dir_b / "template_selection_metadata.json")
    medoid_a = load_json(dir_a / "medoid_k1_QC.json")
    medoid_b = load_json(dir_b / "medoid_k1_QC.json")
    ranking_a = load_ranking(dir_a / "medoid_ranking.csv")
    ranking_b = load_ranking(dir_b / "medoid_ranking.csv")

    for key in ("selected_qc_tier", "selected_candidates", "exact_or_approximate_template_type"):
        if meta_a.get(key) != meta_b.get(key):
            errors.append(f"{key} differs: {meta_a.get(key)!r} != {meta_b.get(key)!r}")

    errors.extend(compare_sequences("candidate_ids", meta_a.get("candidate_ids", []), meta_b.get("candidate_ids", [])))
    errors.extend(
        compare_sequences(
            "medoid_id",
            medoid_a.get("medoid_ids_topk", []),
            medoid_b.get("medoid_ids_topk", []),
        )
    )

    rank_ids_a = [row["sample_id"] for row in ranking_a]
    rank_ids_b = [row["sample_id"] for row in ranking_b]
    errors.extend(compare_sequences("ranking sample_id order", rank_ids_a, rank_ids_b))

    if len(ranking_a) != len(ranking_b):
        errors.append(f"ranking length differs: {len(ranking_a)} != {len(ranking_b)}")
    else:
        max_diff = 0.0
        for row_a, row_b in zip(ranking_a, ranking_b):
            diff = abs(float(row_a["avg_distance"]) - float(row_b["avg_distance"]))
            max_diff = max(max_diff, diff)
            if diff > tolerance:
                errors.append(
                    f"avg_distance differs for {row_a['sample_id']}: "
                    f"{float(row_a['avg_distance']):.12g} != {float(row_b['avg_distance']):.12g}"
                )
                break
        print(f"max_avg_distance_abs_diff={max_diff:.12g}")

    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Compare two medoid builder outputs for reproducibility")
    parser.add_argument("--templates_a", required=True)
    parser.add_argument("--templates_b", required=True)
    parser.add_argument("--age", required=True)
    parser.add_argument("--act", type=int, required=True)
    parser.add_argument("--label_pool", required=True, choices=["good_perfect", "perfect_only"])
    parser.add_argument("--tolerance", type=float, default=1e-8)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    errors = compare_group(
        templates_a=Path(args.templates_a),
        templates_b=Path(args.templates_b),
        age=str(args.age).upper(),
        act=int(args.act),
        label_pool=str(args.label_pool),
        tolerance=float(args.tolerance),
    )
    if errors:
        print("REPRODUCIBILITY CHECK FAILED")
        for error in errors:
            print(f"- {error}")
        sys.exit(1)
    print("REPRODUCIBILITY CHECK PASSED")


if __name__ == "__main__":
    main()
