import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DEFAULT_SPECS = ["A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4", "C1", "C2", "C3", "C4"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Batch runner for medoid_max_time_len analysis")
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--subset_mode", type=str, choices=["max_label", "all"], default="max_label")
    p.add_argument("--targets", type=int, nargs="+", default=[64, 96, 128, 160])
    p.add_argument("--ranking_subset_size", type=int, default=96)
    p.add_argument("--ranking_topk", type=int, default=5)
    p.add_argument("--plot_feature_index", type=int, default=0)
    p.add_argument("--specs", type=str, nargs="+", default=DEFAULT_SPECS)
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--out_root", type=str, default="results/time_len_analysis_batch")
    return p.parse_args()


def parse_spec(spec: str) -> tuple[str, int]:
    s = spec.strip().upper()
    if len(s) < 2:
        raise ValueError(f"Invalid spec: {spec}")
    age = s[0]
    act = int(s[1:])
    if age not in {"A", "B", "C"} or act not in {1, 2, 3, 4}:
        raise ValueError(f"Invalid spec: {spec}")
    return age, act


def build_command(args: argparse.Namespace, age: str, act: int, out_dir: Path) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "scripts" / "analyze_medoid_time_len.py"),
        "--data_root",
        str(args.data_root),
        "--age",
        age,
        "--act",
        str(act),
        "--subset_mode",
        str(args.subset_mode),
        "--targets",
        *[str(x) for x in args.targets],
        "--ranking_subset_size",
        str(args.ranking_subset_size),
        "--ranking_topk",
        str(args.ranking_topk),
        "--plot_feature_index",
        str(args.plot_feature_index),
        "--out_dir",
        str(out_dir),
    ]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_summary(out_root: Path, specs: list[str], subset_mode: str) -> None:
    rows: list[dict] = []
    for spec in specs:
        age, act = parse_spec(spec)
        combo_dir = out_root / f"{age}{act}_{subset_mode}"
        combined_path = combo_dir / "combined_rows.json"
        lengths_path = combo_dir / "length_distribution.json"
        config_path = combo_dir / "config.json"
        if not combined_path.exists() or not lengths_path.exists() or not config_path.exists():
            continue
        combined = load_json(combined_path)
        lengths = load_json(lengths_path)
        config = load_json(config_path)
        row96 = next((r for r in combined if int(r["target_len"]) == 96), None)
        row128 = next((r for r in combined if int(r["target_len"]) == 128), None)
        row64 = next((r for r in combined if int(r["target_len"]) == 64), None)
        row160 = next((r for r in combined if int(r["target_len"]) == 160), None)
        rows.append(
            {
                "spec": spec,
                "selected_count": int(config["selected_count"]),
                "mean_len": float(lengths["mean"]),
                "p95_len": float(lengths["p95"]),
                "dist_rel_64_pct": float(row64["distortion_rel_mae_mean"]) * 100.0 if row64 else float("nan"),
                "dist_rel_96_pct": float(row96["distortion_rel_mae_mean"]) * 100.0 if row96 else float("nan"),
                "dist_rel_128_pct": float(row128["distortion_rel_mae_mean"]) * 100.0 if row128 else float("nan"),
                "dist_rel_160_pct": float(row160["distortion_rel_mae_mean"]) * 100.0 if row160 else float("nan"),
                "top1_96": row96["top1_id"] if row96 else "",
                "top1_128": row128["top1_id"] if row128 else "",
                "top1_same_96_128": bool(row128 and row128["top1_same_as_96"]),
                "top5_overlap_96_128_pct": float(row128["topk_overlap_with_96"]) * 100.0 if row128 else float("nan"),
                "rt_96_hr": float(row96["estimated_full_runtime_hr"]) if row96 else float("nan"),
                "rt_128_hr": float(row128["estimated_full_runtime_hr"]) if row128 else float("nan"),
                "rt_160_hr": float(row160["estimated_full_runtime_hr"]) if row160 else float("nan"),
            }
        )

    (out_root / "summary_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    lines: list[str] = []
    lines.append(f"# Batch medoid_max_time_len analysis ({subset_mode})")
    lines.append("")
    lines.append("| spec | selected n | mean len | p95 len | rel MAE 64 | rel MAE 96 | rel MAE 128 | rel MAE 160 | top1@96 | top1@128 | same top1 96/128 | top5 overlap 96/128 | est rt 96h | est rt 128h | est rt 160h |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in rows:
        lines.append(
            f"| {row['spec']} | {row['selected_count']} | {row['mean_len']:.2f} | {row['p95_len']:.2f} | "
            f"{row['dist_rel_64_pct']:.3f}% | {row['dist_rel_96_pct']:.3f}% | {row['dist_rel_128_pct']:.3f}% | {row['dist_rel_160_pct']:.3f}% | "
            f"{row['top1_96']} | {row['top1_128']} | {str(row['top1_same_96_128']).lower()} | {row['top5_overlap_96_128_pct']:.1f}% | "
            f"{row['rt_96_hr']:.2f} | {row['rt_128_hr']:.2f} | {row['rt_160_hr']:.2f} |"
        )
    lines.append("")
    lines.append("Each combo also has its own per-action report under this folder.")
    (out_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    specs = [s.upper() for s in args.specs]
    queue: list[tuple[str, subprocess.Popen[str], Path]] = []
    logs: list[Path] = []
    failures: list[str] = []

    def launch(spec: str) -> tuple[str, subprocess.Popen[str], Path]:
        age, act = parse_spec(spec)
        combo_dir = out_root / f"{age}{act}_{args.subset_mode}"
        combo_dir.mkdir(parents=True, exist_ok=True)
        log_path = combo_dir / "run.log"
        cmd = build_command(args, age, act, combo_dir)
        fh = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, text=True)
        proc._log_handle = fh  # type: ignore[attr-defined]
        return spec, proc, log_path

    pending = list(specs)
    while pending or queue:
        while pending and len(queue) < max(1, int(args.parallel)):
            spec = pending.pop(0)
            item = launch(spec)
            queue.append(item)
            logs.append(item[2])
            print(f"[launch] {spec} -> {item[2]}")

        next_queue: list[tuple[str, subprocess.Popen[str], Path]] = []
        for spec, proc, log_path in queue:
            code = proc.poll()
            if code is None:
                next_queue.append((spec, proc, log_path))
                continue
            proc._log_handle.close()  # type: ignore[attr-defined]
            if code != 0:
                failures.append(spec)
                print(f"[fail] {spec} -> {log_path}")
            else:
                print(f"[done] {spec}")
        queue = next_queue
        if queue:
            import time

            time.sleep(5.0)

    write_summary(out_root, specs, args.subset_mode)
    print(f"[ok] summary -> {out_root / 'summary.md'}")
    if failures:
        print(f"[warning] failed specs: {failures}")


if __name__ == "__main__":
    main()
