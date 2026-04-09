import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dhlab22.adapter import detect_schema, load_samples
from qaqa_core.dtw import dtw_simple
from qaqa_core.features import build_joint_mapping, extract_features
from qaqa_core.preprocess import infer_root_scale_joints, interpolate_missing, normalize_root_scale, smooth_series
from qaqa_core.template_builder import temporal_resample


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Analyze whether medoid_max_time_len is reasonable")
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--age", type=str, default="A")
    p.add_argument("--act", type=int, default=3)
    p.add_argument("--subset_mode", type=str, choices=["max_label", "all"], default="max_label")
    p.add_argument("--targets", type=int, nargs="+", default=[64, 96, 128, 160])
    p.add_argument("--ranking_subset_size", type=int, default=96)
    p.add_argument("--ranking_topk", type=int, default=5)
    p.add_argument("--plot_feature_index", type=int, default=0)
    p.add_argument("--out_dir", type=str, default="results/time_len_analysis_A3_max_label")
    return p.parse_args()


def preprocess_kp_2d(kp: np.ndarray, conf: np.ndarray | None, mapping: Dict[str, int]) -> np.ndarray:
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


def select_rows(train_rows: List[Dict], subset_mode: str) -> Tuple[List[Dict], Dict[str, int], int | None]:
    hist: Dict[str, int] = {}
    for row in train_rows:
        label = int(row["label_index"])
        hist[str(label)] = hist.get(str(label), 0) + 1
    if subset_mode == "all":
        return list(train_rows), hist, None
    labels = np.array([int(r["label_index"]) for r in train_rows], dtype=np.int32)
    max_label = int(labels.max())
    selected = [r for r in train_rows if int(r["label_index"]) == max_label]
    return selected, hist, max_label


def length_stats(lengths: np.ndarray) -> Dict[str, float]:
    q = np.percentile(lengths, [25, 50, 75, 90, 95])
    return {
        "min": float(np.min(lengths)),
        "max": float(np.max(lengths)),
        "mean": float(np.mean(lengths)),
        "median": float(q[1]),
        "p25": float(q[0]),
        "p75": float(q[2]),
        "p90": float(q[3]),
        "p95": float(q[4]),
    }


def distortion_metrics(features: List[np.ndarray], target: int) -> Dict[str, float]:
    maes: List[float] = []
    rmses: List[float] = []
    rel_maes: List[float] = []
    for feat in features:
        recon = temporal_resample(temporal_resample(feat, target), feat.shape[0])
        err = recon - feat
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(np.square(err))))
        rel = float(mae / (np.mean(np.abs(feat)) + 1e-8))
        maes.append(mae)
        rmses.append(rmse)
        rel_maes.append(rel)
    return {
        "target_len": int(target),
        "distortion_mae_mean": float(np.mean(maes)),
        "distortion_rmse_mean": float(np.mean(rmses)),
        "distortion_rel_mae_mean": float(np.mean(rel_maes)),
        "distortion_mae_median": float(np.median(maes)),
    }


def representative_indices(lengths: np.ndarray, k: int) -> np.ndarray:
    n = int(len(lengths))
    if k >= n:
        return np.arange(n, dtype=int)
    order = np.argsort(lengths)
    idx = np.linspace(0, n - 1, num=k, dtype=int)
    return order[idx]


def medoid_topk(ids: List[str], features: List[np.ndarray], topk: int) -> Tuple[List[str], List[float], float]:
    n = len(ids)
    row_sum = np.zeros((n,), dtype=np.float64)
    row_cnt = np.zeros((n,), dtype=np.int64)
    t0 = time.perf_counter()
    for i in range(n):
        fi = features[i]
        for j in range(i + 1, n):
            _, _, med = dtw_simple(fi, features[j], metric="l2")
            d = float(np.mean(med) if med else np.inf)
            row_sum[i] += d
            row_sum[j] += d
            row_cnt[i] += 1
            row_cnt[j] += 1
    elapsed = time.perf_counter() - t0
    avg = row_sum / np.maximum(row_cnt, 1)
    order = np.argsort(avg)
    top_idx = order[:topk]
    return [ids[i] for i in top_idx.tolist()], [float(avg[i]) for i in top_idx.tolist()], float(elapsed)


def plot_examples(
    out_path: Path,
    sample_ids: List[str],
    features: Dict[str, np.ndarray],
    targets: List[int],
    feature_index: int,
) -> None:
    plt.style.use("default")
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=False)
    colors = {64: "tab:red", 96: "tab:blue", 128: "tab:green", 160: "tab:purple"}
    for ax, sid in zip(axes, sample_ids):
        feat = features[sid]
        x = np.arange(feat.shape[0])
        ax.plot(x, feat[:, feature_index], color="black", linewidth=2.0, label="original")
        for t in targets:
            recon = temporal_resample(temporal_resample(feat, t), feat.shape[0])
            ax.plot(x, recon[:, feature_index], linewidth=1.2, alpha=0.85, label=f"{t}->orig", color=colors.get(t))
        ax.set_title(f"{sid} | original_len={feat.shape[0]}")
        ax.set_xlabel("frame")
        ax.set_ylabel(f"feature[{feature_index}]")
        ax.grid(True, alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(5, len(labels)))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def estimate_full_runtime_seconds(subset_elapsed: float, n_subset: int, n_full: int) -> float:
    if n_subset <= 1:
        return float("nan")
    subset_pairs = n_subset * (n_subset - 1) / 2.0
    full_pairs = n_full * (n_full - 1) / 2.0
    return float(subset_elapsed * (full_pairs / subset_pairs))


def format_duration_hours(seconds: float) -> float:
    return float(seconds / 3600.0)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    probe = Path(args.data_root) / "eval_raw" / args.age / str(args.act) / "train"
    files = sorted(probe.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No JSON files under {probe}")

    schema = detect_schema(str(files[0]))
    mapping = build_joint_mapping(schema)
    train_rows = load_samples(args.data_root, args.age, int(args.act), "train")
    selected_rows, label_hist, max_label = select_rows(train_rows, args.subset_mode)
    if not selected_rows:
        raise RuntimeError("Selected subset is empty")

    sample_ids: List[str] = []
    feature_map: Dict[str, np.ndarray] = {}
    orig_lengths: List[int] = []

    for row in selected_rows:
        sid = str(row["id"])
        kp = preprocess_kp_2d(np.asarray(row["keypoints"]), row.get("conf"), mapping)
        feat = extract_features(kp, mapping=mapping, use_3d_if_available=False)
        sample_ids.append(sid)
        feature_map[sid] = np.asarray(feat, dtype=np.float32)
        orig_lengths.append(int(feat.shape[0]))

    lengths = np.asarray(orig_lengths, dtype=np.int32)
    length_summary = length_stats(lengths)

    distortion_rows: List[Dict[str, float]] = []
    features_list = [feature_map[sid] for sid in sample_ids]
    for target in args.targets:
        distortion_rows.append(distortion_metrics(features_list, int(target)))

    rep_idx = representative_indices(lengths, int(args.ranking_subset_size))
    rep_ids = [sample_ids[i] for i in rep_idx.tolist()]
    rep_lengths = lengths[rep_idx]

    ranking_rows: List[Dict[str, object]] = []
    topk_ref: List[str] | None = None
    top1_ref: str | None = None
    for target in args.targets:
        resampled = [temporal_resample(feature_map[sid], int(target)) for sid in rep_ids]
        top_ids, top_scores, elapsed = medoid_topk(rep_ids, resampled, topk=int(args.ranking_topk))
        if int(target) == 96:
            topk_ref = list(top_ids)
            top1_ref = top_ids[0] if top_ids else None
        ranking_rows.append(
            {
                "target_len": int(target),
                "ranking_subset_n": int(len(rep_ids)),
                "top1_id": top_ids[0] if top_ids else "",
                "topk_ids": top_ids,
                "topk_scores": top_scores,
                "ranking_elapsed_sec_subset": elapsed,
                "estimated_full_runtime_sec": estimate_full_runtime_seconds(elapsed, len(rep_ids), len(sample_ids)),
            }
        )

    for row in ranking_rows:
        topk_ids = list(row["topk_ids"])
        row["top1_same_as_96"] = bool(top1_ref is not None and row["top1_id"] == top1_ref)
        if topk_ref is None:
            row["topk_overlap_with_96"] = float("nan")
        else:
            row["topk_overlap_with_96"] = float(len(set(topk_ids) & set(topk_ref)) / max(1, len(topk_ref)))

    combined_rows: List[Dict[str, object]] = []
    distortion_by_target = {int(r["target_len"]): r for r in distortion_rows}
    ranking_by_target = {int(r["target_len"]): r for r in ranking_rows}
    for target in args.targets:
        drow = distortion_by_target[int(target)]
        rrow = ranking_by_target[int(target)]
        combined_rows.append(
            {
                "target_len": int(target),
                "distortion_mae_mean": drow["distortion_mae_mean"],
                "distortion_rmse_mean": drow["distortion_rmse_mean"],
                "distortion_rel_mae_mean": drow["distortion_rel_mae_mean"],
                "top1_id": rrow["top1_id"],
                "topk_overlap_with_96": rrow["topk_overlap_with_96"],
                "top1_same_as_96": rrow["top1_same_as_96"],
                "ranking_subset_n": rrow["ranking_subset_n"],
                "ranking_elapsed_min_subset": float(rrow["ranking_elapsed_sec_subset"]) / 60.0,
                "estimated_full_runtime_hr": format_duration_hours(float(rrow["estimated_full_runtime_sec"])),
            }
        )

    short_sid = sample_ids[int(np.argmin(lengths))]
    medium_sid = sample_ids[int(np.argsort(lengths)[len(lengths) // 2])]
    long_sid = sample_ids[int(np.argmax(lengths))]
    plot_examples(
        out_path=out_dir / "resampling_examples_feature0.png",
        sample_ids=[short_sid, medium_sid, long_sid],
        features=feature_map,
        targets=[int(t) for t in args.targets],
        feature_index=int(args.plot_feature_index),
    )

    (out_dir / "length_distribution.json").write_text(json.dumps(length_summary, indent=2), encoding="utf-8")
    (out_dir / "distortion_rows.json").write_text(json.dumps(distortion_rows, indent=2), encoding="utf-8")
    (out_dir / "ranking_rows.json").write_text(json.dumps(ranking_rows, indent=2), encoding="utf-8")
    (out_dir / "combined_rows.json").write_text(json.dumps(combined_rows, indent=2), encoding="utf-8")

    summary_lines = []
    summary_lines.append(f"# medoid_max_time_len analysis for age={args.age}, act={args.act}, subset_mode={args.subset_mode}")
    summary_lines.append("")
    summary_lines.append("## Code path inspected")
    summary_lines.append("- `prepare` loads raw/split samples, preprocesses keypoints, extracts 27D features, then resamples each feature sequence to `medoid_max_time_len`.")
    summary_lines.append("- This means temporal resampling is a global normalization step applied before DTW.")
    summary_lines.append("- DTW then performs local alignment on already length-normalized sequences; it does not restore the original absolute sequence duration.")
    summary_lines.append("")
    summary_lines.append("## Length distribution before resampling")
    summary_lines.append("")
    summary_lines.append("| min | max | mean | median | p25 | p75 | p90 | p95 |")
    summary_lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    summary_lines.append(
        f"| {length_summary['min']:.0f} | {length_summary['max']:.0f} | {length_summary['mean']:.2f} | {length_summary['median']:.2f} | "
        f"{length_summary['p25']:.2f} | {length_summary['p75']:.2f} | {length_summary['p90']:.2f} | {length_summary['p95']:.2f} |"
    )
    summary_lines.append("")
    summary_lines.append("## Target-length comparison")
    summary_lines.append("")
    summary_lines.append("| target | mean MAE | mean RMSE | mean relative MAE | top-1 | top-5 overlap vs 96 | top-1 same as 96 | ranking subset n | subset runtime (min) | estimated full runtime (hr) |")
    summary_lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in combined_rows:
        summary_lines.append(
            f"| {row['target_len']} | {row['distortion_mae_mean']:.6f} | {row['distortion_rmse_mean']:.6f} | "
            f"{100.0 * row['distortion_rel_mae_mean']:.3f}% | {row['top1_id']} | {100.0 * row['topk_overlap_with_96']:.1f}% | "
            f"{str(row['top1_same_as_96']).lower()} | {row['ranking_subset_n']} | {row['ranking_elapsed_min_subset']:.2f} | {row['estimated_full_runtime_hr']:.2f} |"
        )
    summary_lines.append("")
    summary_lines.append("## Representative examples")
    summary_lines.append("")
    summary_lines.append(f"- short: `{short_sid}`")
    summary_lines.append(f"- medium: `{medium_sid}`")
    summary_lines.append(f"- long: `{long_sid}`")
    summary_lines.append(f"- plot: `resampling_examples_feature0.png` (feature index {args.plot_feature_index})")
    summary_lines.append("")
    summary_lines.append("## Practical interpretation")
    summary_lines.append("")
    summary_lines.append("- Resampling to a fixed length removes absolute duration information because all sequences are mapped to the same temporal grid.")
    summary_lines.append("- DTW still helps with local phase differences, but clip length itself no longer acts as a signal once resampling is applied.")
    summary_lines.append("- If 96 stays close to 128 in distortion and medoid ranking, it is a good efficiency/accuracy tradeoff.")
    summary_lines.append("- If 64 shows noticeably higher distortion or unstable top-k, it is probably too aggressive.")
    summary_lines.append("- If 160 barely improves over 128 while costing much more, it is probably unnecessary.")
    summary_lines.append("")
    summary_lines.append("## Analysis scope")
    summary_lines.append("")
    summary_lines.append(f"- Full distortion analysis used all selected samples: `{len(sample_ids)}`.")
    summary_lines.append(f"- Exact medoid-stability analysis used a deterministic representative subset of `{len(rep_ids)}` samples for tractability.")

    (out_dir / "report.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    config = {
        "age": args.age,
        "act": args.act,
        "subset_mode": args.subset_mode,
        "targets": [int(x) for x in args.targets],
        "ranking_subset_size": int(args.ranking_subset_size),
        "ranking_topk": int(args.ranking_topk),
        "selected_count": int(len(sample_ids)),
        "max_label": max_label,
        "label_hist": label_hist,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config, indent=2))
    print(f"[ok] report -> {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
