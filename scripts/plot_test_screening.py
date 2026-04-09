from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LABEL_COLORS: Dict[int, str] = {
    2: "#27ae60",
    1: "#f2c94c",
    0: "#eb5757",
    -1: "#999999",
}

ACTION_COLORS: Dict[int, str] = {
    1: "#4da3ff",
    2: "#f2994a",
    3: "#56ccf2",
    4: "#b38cf2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Plot test_screening.csv outputs")
    parser.add_argument(
        "--screening_csv",
        type=str,
        default="results/action_quality_workflow_A/test_screening.csv",
    )
    parser.add_argument(
        "--selected_json",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--reference_screening_csv",
        action="append",
        default=[],
        help="Optional extra screening CSVs used only to derive a shared y-axis scale. Pass multiple times for cross-workflow comparison.",
    )
    return parser.parse_args()


def _shared_y_limits(df: pd.DataFrame, reference_paths: list[Path]) -> tuple[float, float]:
    values = []
    cur = pd.to_numeric(df["quick_distance_mean"], errors="coerce").to_numpy(dtype=float)
    values.append(cur[np.isfinite(cur)])
    for path in reference_paths:
        ref_df = pd.read_csv(path)
        ref_vals = pd.to_numeric(ref_df["quick_distance_mean"], errors="coerce").to_numpy(dtype=float)
        ref_vals = ref_vals[np.isfinite(ref_vals)]
        if ref_vals.size:
            values.append(ref_vals)

    cat = np.concatenate([arr for arr in values if arr.size], axis=0)
    y_min = float(np.min(cat))
    y_max = float(np.max(cat))
    spread = max(y_max - y_min, 1e-6)
    pad = max(0.15, 0.05 * spread)
    return max(0.0, y_min - pad), y_max + pad


def _local_y_limits(cur: pd.DataFrame, selected_rows: list[dict]) -> tuple[float, float]:
    vals = pd.to_numeric(cur["quick_distance_mean"], errors="coerce").to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    extra = np.asarray([float(row["quick_distance_mean"]) for row in selected_rows], dtype=float) if selected_rows else np.zeros((0,), dtype=float)
    extra = extra[np.isfinite(extra)]
    cat = np.concatenate([arr for arr in [vals, extra] if arr.size], axis=0)
    if cat.size == 0:
        return 0.0, 1.0
    y_min = float(np.min(cat))
    y_max = float(np.max(cat))
    spread = max(y_max - y_min, 1e-6)
    pad = max(0.1, 0.08 * spread)
    return max(0.0, y_min - pad), y_max + pad


def main() -> None:
    args = parse_args()
    screening_csv = Path(args.screening_csv)
    selected_json = Path(args.selected_json) if args.selected_json else screening_csv.parent / "selected_test_examples.json"
    out_dir = Path(args.out_dir) if args.out_dir else screening_csv.parent / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    reference_paths = []
    seen_paths = {screening_csv.resolve()}
    for raw_path in args.reference_screening_csv:
        path = Path(raw_path)
        resolved = path.resolve()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        reference_paths.append(path)

    df = pd.read_csv(screening_csv)
    selected = json.loads(selected_json.read_text(encoding="utf-8"))
    age_values = sorted({str(v).strip() for v in df.get("age", pd.Series(dtype=str)).dropna().tolist() if str(v).strip()})
    age_values.extend(
        sorted({str(row.get("age", "")).strip() for row in selected if str(row.get("age", "")).strip() and str(row.get("age", "")).strip() not in age_values})
    )
    age_tag = age_values[0] if len(age_values) == 1 else "mixed"
    action_tick_labels = [f"{age_tag}{act}" if age_tag != "mixed" else f"act {act}" for act in [1, 2, 3, 4]]
    y_limits = _shared_y_limits(df, reference_paths=reference_paths)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    axes = axes.ravel()
    for idx, act in enumerate([1, 2, 3, 4]):
        ax = axes[idx]
        cur = df[df["act"] == act].copy()
        if cur.empty:
            ax.set_title(f"Action {act} | no data")
            ax.axis("off")
            continue
        colors = [LABEL_COLORS.get(int(v), "#999999") for v in cur["label_index"].tolist()]
        ax.scatter(
            cur["distance_percentile"],
            cur["quick_distance_mean"],
            c=colors,
            alpha=0.55,
            s=24,
            edgecolors="none",
        )
        ax.axvline(0.5, color="#666666", linestyle="--", linewidth=1.0)
        ax.axvline(0.9, color="#aaaaaa", linestyle=":", linewidth=1.0)

        sel = [row for row in selected if int(row["act"]) == act]
        for row in sel:
            ax.scatter(
                [float(row["distance_percentile"])],
                [float(row["quick_distance_mean"])],
                c="none",
                edgecolors="#111111",
                s=210,
                linewidths=2.0,
                zorder=5,
            )
            label = "median" if "median" in str(row["selection_reason"]) else "90th pct"
            ax.annotate(
                f"{label}\n{row['sample_id']}",
                xy=(float(row["distance_percentile"]), float(row["quick_distance_mean"])),
                xytext=(8, 8),
                textcoords="offset points",
                fontsize=8,
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#cccccc", "alpha": 0.85},
            )

        ax.set_title(f"Action {act} | quick screening")
        ax.set_xlabel("distance percentile")
        ax.set_ylabel("quick_distance_mean")
        ax.grid(alpha=0.25)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(*y_limits)

    legend_handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=LABEL_COLORS[2], label="label 2", markersize=7),
        plt.Line2D([], [], marker="o", linestyle="", color=LABEL_COLORS[1], label="label 1", markersize=7),
        plt.Line2D([], [], marker="o", linestyle="", color=LABEL_COLORS[0], label="label 0", markersize=7),
        plt.Line2D([], [], marker="o", linestyle="", color=LABEL_COLORS[-1], label="label -1", markersize=7),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, frameon=False)
    title_suffix = f" | age {age_tag}" if age_tag != "mixed" else ""
    fig.suptitle(f"Test Screening Overview | percentile vs quick DTW distance{title_suffix}", fontsize=14)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(out_dir / "test_screening_overview.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=False)
    axes = axes.ravel()
    for idx, act in enumerate([1, 2, 3, 4]):
        ax = axes[idx]
        cur = df[df["act"] == act].copy()
        if cur.empty:
            ax.set_title(f"Action {act} | no data")
            ax.axis("off")
            continue
        colors = [LABEL_COLORS.get(int(v), "#999999") for v in cur["label_index"].tolist()]
        ax.scatter(
            cur["distance_percentile"],
            cur["quick_distance_mean"],
            c=colors,
            alpha=0.55,
            s=24,
            edgecolors="none",
        )
        ax.axvline(0.5, color="#666666", linestyle="--", linewidth=1.0)
        ax.axvline(0.9, color="#aaaaaa", linestyle=":", linewidth=1.0)

        sel = [row for row in selected if int(row["act"]) == act]
        for row in sel:
            ax.scatter(
                [float(row["distance_percentile"])],
                [float(row["quick_distance_mean"])],
                c="none",
                edgecolors="#111111",
                s=210,
                linewidths=2.0,
                zorder=5,
            )
            label = "median" if "median" in str(row["selection_reason"]) else "90th pct"
            ax.annotate(
                f"{label}\n{row['sample_id']}",
                xy=(float(row["distance_percentile"]), float(row["quick_distance_mean"])),
                xytext=(8, 8),
                textcoords="offset points",
                fontsize=8,
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#cccccc", "alpha": 0.85},
            )

        local_y_limits = _local_y_limits(cur, sel)
        ax.set_title(f"Action {act} | zoom | y {local_y_limits[0]:.2f}-{local_y_limits[1]:.2f}")
        ax.set_xlabel("distance percentile")
        ax.set_ylabel("quick_distance_mean")
        ax.grid(alpha=0.25)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(*local_y_limits)

    fig.legend(handles=legend_handles, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"Test Screening Overview Zoom | percentile vs quick DTW distance{title_suffix}", fontsize=14)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(out_dir / "test_screening_overview_zoom.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    box_data = [df[df["act"] == act]["quick_distance_mean"].values for act in [1, 2, 3, 4]]
    box = axes[0].boxplot(box_data, patch_artist=True, tick_labels=action_tick_labels)
    for patch, act in zip(box["boxes"], [1, 2, 3, 4]):
        patch.set_facecolor(ACTION_COLORS[act])
        patch.set_alpha(0.45)

    rng = np.random.RandomState(42)
    for act in [1, 2, 3, 4]:
        cur = df[df["act"] == act]
        jitter = rng.uniform(-0.12, 0.12, size=len(cur))
        axes[0].scatter(
            np.full(len(cur), act) + jitter,
            cur["quick_distance_mean"],
            c=ACTION_COLORS[act],
            alpha=0.22,
            s=10,
            edgecolors="none",
        )
    for row in selected:
        axes[0].scatter(
            [int(row["act"])],
            [float(row["quick_distance_mean"])],
            marker="*",
            c="#111111",
            s=180,
            zorder=5,
        )
    axes[0].set_title("Quick distance distribution by action")
    axes[0].set_xlabel("action")
    axes[0].set_ylabel("quick_distance_mean")
    axes[0].grid(alpha=0.25)
    axes[0].set_ylim(*y_limits)

    for act in [1, 2, 3, 4]:
        cur = df[df["act"] == act]
        axes[1].scatter(
            cur["sample_len"],
            cur["quick_distance_mean"],
            c=ACTION_COLORS[act],
            alpha=0.45,
            s=18,
            edgecolors="none",
            label=f"act {act}",
        )
    for row in selected:
        axes[1].scatter(
            [int(row["sample_len"])],
            [float(row["quick_distance_mean"])],
            marker="*",
            c="#111111",
            s=180,
            zorder=6,
        )
    axes[1].set_title("Sample length vs quick distance")
    axes[1].set_xlabel("sample_len")
    axes[1].set_ylabel("quick_distance_mean")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)
    axes[1].set_ylim(*y_limits)

    fig.tight_layout()
    fig.savefig(out_dir / "test_screening_summary.png", dpi=160)
    plt.close(fig)

    lines = [
        "# Test Screening Plots",
        "",
        f"- Age group: `{age_tag}`" if age_tag != "mixed" else "- Age group: mixed/unspecified",
        f"- Shared y-axis range: `{y_limits[0]:.3f}` to `{y_limits[1]:.3f}`",
        "- `test_screening_overview.png`: per-action scatter with a global shared y-axis, suitable for comparing across actions/ages.",
        "- `test_screening_overview_zoom.png`: same overview but with per-action local y-axis zoom; panel titles show the local range.",
        "- `test_screening_summary.png`: action-wise distance distribution plus sample length vs quick distance.",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"[ok] Screening plots written to: {out_dir}")


if __name__ == "__main__":
    main()
