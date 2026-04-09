import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dhlab22.adapter import detect_schema, load_samples
from qaqa_core.dtw import dtw_simple
from qaqa_core.features import build_joint_mapping, extract_features
from qaqa_core.preprocess import infer_root_scale_joints, interpolate_missing, normalize_root_scale, smooth_series
from qaqa_core.template_builder import temporal_resample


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


def _manifest_path(work_dir: Path) -> Path:
    return work_dir / "manifest.json"


def _resampled_features_path(work_dir: Path) -> Path:
    return work_dir / "features_resampled.npy"


def _id_list_path(work_dir: Path) -> Path:
    return work_dir / "sample_ids.json"


def _partials_dir(work_dir: Path) -> Path:
    return work_dir / "partials"


def _result_path(work_dir: Path) -> Path:
    return work_dir / "result.json"


def _full_run_path(work_dir: Path) -> Path:
    return work_dir / "full_run.npz"


def _load_manifest(work_dir: Path) -> Dict:
    p = _manifest_path(work_dir)
    if not p.exists():
        raise FileNotFoundError(f"Missing manifest: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _label_hist(train_rows: List[Dict]) -> Dict[str, int]:
    hist: Dict[str, int] = {}
    for row in train_rows:
        label = str(int(row["label_index"]))
        hist[label] = hist.get(label, 0) + 1
    return hist


def _select_prepare_rows(train_rows: List[Dict], subset_mode: str) -> Tuple[List[Dict], Dict[str, int], int | None]:
    rows = list(train_rows)
    hist = _label_hist(rows)
    if not rows:
        return [], hist, None

    if subset_mode == "all":
        return rows, hist, None

    labels = np.array([int(r["label_index"]) for r in rows], dtype=np.int32)
    max_label = int(labels.max())
    selected = [r for r in rows if int(r["label_index"]) == max_label]
    return selected, hist, max_label


def _build_result(ids: List[str], row_sum: np.ndarray, row_cnt: np.ndarray, row_sec: np.ndarray, topk: int) -> Dict:
    avg = row_sum / np.maximum(row_cnt, 1)
    order = np.argsort(avg)
    top_idx = order[:topk]
    return {
        "n_samples": int(len(ids)),
        "topk": int(topk),
        "medoid_indices_topk": [int(i) for i in top_idx.tolist()],
        "medoid_ids_topk": [ids[int(i)] for i in top_idx.tolist()],
        "avg_distance_topk": [float(avg[int(i)]) for i in top_idx.tolist()],
        "mean_row_time_sec": float(np.mean(row_sec) if row_sec.size else 0.0),
        "estimated_total_row_time_sec": float(np.sum(row_sec) if row_sec.size else 0.0),
        "created_at_epoch": time.time(),
    }


def cmd_prepare(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    _partials_dir(work_dir).mkdir(parents=True, exist_ok=True)

    probe = Path(args.data_root) / "eval_raw" / args.age / str(args.act) / "train"
    files = sorted(probe.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No JSON files under {probe}")

    schema = detect_schema(str(files[0]))
    mapping = build_joint_mapping(schema)
    train_rows = load_samples(args.data_root, args.age, int(args.act), "train")
    selected_rows, label_hist, max_label = _select_prepare_rows(train_rows, subset_mode=str(args.subset_mode))
    if not selected_rows:
        raise RuntimeError("Selected subset is empty.")

    ids: List[str] = []
    feats_r: List[np.ndarray] = []
    feat_iter = tqdm(
        selected_rows,
        desc=f"prepare features {args.age}/{args.act}",
        dynamic_ncols=True,
        file=sys.stdout,
    )
    for r in feat_iter:
        sid = str(r["id"])
        kp = preprocess_kp_2d(np.asarray(r["keypoints"]), r.get("conf"), mapping)
        feat = extract_features(kp, mapping=mapping, use_3d_if_available=False)
        feat = temporal_resample(feat, int(args.medoid_max_time_len))
        ids.append(sid)
        feats_r.append(np.asarray(feat, dtype=np.float32))

    arr = np.stack(feats_r, axis=0).astype(np.float32)  # [N,L,D]
    np.save(_resampled_features_path(work_dir), arr)
    _id_list_path(work_dir).write_text(json.dumps(ids, indent=2), encoding="utf-8")

    manifest = {
        "data_root": args.data_root,
        "age": args.age,
        "act": int(args.act),
        "subset_mode": str(args.subset_mode),
        "selected_count": int(arr.shape[0]),
        "train_count": int(len(train_rows)),
        "label_hist": label_hist,
        "max_label": max_label,
        "medoid_max_time_len": int(args.medoid_max_time_len),
        "n_samples": int(arr.shape[0]),
        "seq_len": int(arr.shape[1]),
        "feat_dim": int(arr.shape[2]),
        "created_at_epoch": time.time(),
    }
    _manifest_path(work_dir).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[ok] prepared N={arr.shape[0]} sequences at {work_dir} "
        f"(subset_mode={args.subset_mode}, train_count={len(train_rows)}, max_label={max_label})"
    )

def cmd_status(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    manifest = _load_manifest(work_dir)
    n = int(manifest["n_samples"])
    full_run_exists = _full_run_path(work_dir).exists()
    result_exists = _result_path(work_dir).exists()
    legacy_partials = list(_partials_dir(work_dir).glob("part_*.npz")) if _partials_dir(work_dir).exists() else []
    print(f"work_dir={work_dir}")
    print(f"N={n}")
    print(f"subset_mode={manifest.get('subset_mode', 'unknown')}")
    print(f"full_run_exists={str(full_run_exists).lower()}")
    print(f"result_exists={str(result_exists).lower()}")
    print(f"completed_rows={n if full_run_exists else 0}")
    print(f"remaining_rows={0 if full_run_exists else n}")
    if legacy_partials:
        print(f"legacy_partial_files={len(legacy_partials)}")


def cmd_run(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    manifest = _load_manifest(work_dir)
    n = int(manifest["n_samples"])
    out_file = _full_run_path(work_dir)
    result_file = _result_path(work_dir)
    if out_file.exists() and result_file.exists() and not args.overwrite:
        print(f"[skip] full medoid run already exists: {out_file}")
        return

    ids = json.loads(_id_list_path(work_dir).read_text(encoding="utf-8"))
    if len(ids) != n:
        raise RuntimeError("sample_ids length mismatch with manifest")

    feats = np.load(_resampled_features_path(work_dir))  # [N,L,D]
    row_sum = np.zeros((n,), dtype=np.float64)
    row_cnt = np.zeros((n,), dtype=np.int64)
    row_sec = np.zeros((n,), dtype=np.float64)

    outer = tqdm(range(n), desc=f"full medoid {manifest.get('age')}/{manifest.get('act')}", dynamic_ncols=True, file=sys.stdout)
    for i in outer:
        t0 = time.perf_counter()
        fi = feats[i]
        s = 0.0
        c = 0
        for j in range(n):
            if i == j:
                continue
            _, _, med = dtw_simple(fi, feats[j], metric="l2")
            d = float(np.mean(med) if med else np.inf)
            s += d
            c += 1
        row_sum[i] = s
        row_cnt[i] = c
        row_sec[i] = time.perf_counter() - t0
        outer.set_postfix_str(f"last_row={row_sec[i]:.2f}s")

    np.savez(
        out_file,
        row_sum=row_sum,
        row_cnt=row_cnt,
        row_sec=row_sec,
        n=np.int64(n),
        created_at_epoch=np.float64(time.time()),
    )
    result = _build_result(ids, row_sum, row_cnt, row_sec, topk=max(1, int(args.topk)))
    result_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[ok] wrote full medoid run: {out_file}")
    print(f"[ok] wrote result: {result_file}")
    print(json.dumps(result, indent=2))


def cmd_finalize(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    manifest = _load_manifest(work_dir)
    n = int(manifest["n_samples"])
    ids = json.loads(_id_list_path(work_dir).read_text(encoding="utf-8"))
    if len(ids) != n:
        raise RuntimeError("sample_ids length mismatch with manifest")
    full_run_path = _full_run_path(work_dir)
    if not full_run_path.exists():
        raise RuntimeError(f"Missing full run file: {full_run_path}. Run the full medoid first.")
    data = np.load(full_run_path)
    row_sum = np.asarray(data["row_sum"], dtype=np.float64)
    row_cnt = np.asarray(data["row_cnt"], dtype=np.int64)
    row_sec = np.asarray(data.get("row_sec", np.zeros_like(row_sum)), dtype=np.float64)
    if row_sum.shape[0] != n:
        raise RuntimeError(f"Malformed full run file {full_run_path}: row count mismatch")
    result = _build_result(ids, row_sum, row_cnt, row_sec, topk=max(1, int(args.topk)))
    _result_path(work_dir).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[ok] finalized medoid result: {_result_path(work_dir)}")
    print(json.dumps(result, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Compute medoid from a prepared feature cache")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prepare = sub.add_parser("prepare", help="Prepare feature cache and manifest")
    p_prepare.add_argument("--data_root", type=str, default="data")
    p_prepare.add_argument("--age", type=str, required=True)
    p_prepare.add_argument("--act", type=int, required=True)
    p_prepare.add_argument("--subset_mode", type=str, choices=["max_label", "all"], default="max_label")
    p_prepare.add_argument("--quality_quantile", type=float, default=0.75, help=argparse.SUPPRESS)
    p_prepare.add_argument("--max_quality_subset", type=int, default=0, help=argparse.SUPPRESS)
    p_prepare.add_argument("--medoid_max_time_len", type=int, default=96)
    p_prepare.add_argument("--work_dir", type=str, required=True)
    p_prepare.set_defaults(func=cmd_prepare)

    p_status = sub.add_parser("status", help="Show completion status")
    p_status.add_argument("--work_dir", type=str, required=True)
    p_status.set_defaults(func=cmd_status)

    p_run = sub.add_parser("run", help="Run the full medoid computation")
    p_run.add_argument("--work_dir", type=str, required=True)
    p_run.add_argument("--topk", type=int, default=1)
    p_run.add_argument("--overwrite", type=str, default="false")
    p_run.add_argument("--part_size", type=int, default=None, help=argparse.SUPPRESS)
    p_run.add_argument("--part_index", type=int, default=None, help=argparse.SUPPRESS)
    p_run.add_argument("--auto_next", type=str, default="false", help=argparse.SUPPRESS)
    p_run.set_defaults(func=cmd_run)

    p_fin = sub.add_parser("finalize", help="Finalize and compute top-k medoids")
    p_fin.add_argument("--work_dir", type=str, required=True)
    p_fin.add_argument("--topk", type=int, default=1)
    p_fin.set_defaults(func=cmd_finalize)

    return p


def _parse_bool(x: str) -> bool:
    return str(x).strip().lower() in {"1", "true", "yes", "y", "on"}


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if hasattr(args, "auto_next"):
        args.auto_next = _parse_bool(args.auto_next)
    if hasattr(args, "overwrite"):
        args.overwrite = _parse_bool(args.overwrite)
    args.func(args)


if __name__ == "__main__":
    main()
