import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Ensure project root imports when executed as script.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dhlab22.adapter import detect_schema, load_samples
from qaqa_core.anomaly import anomaly_stats_for_pair
from qaqa_core.dtw import acdtw, dtw_simple, expand_windows, qaqa
from qaqa_core.features import build_joint_mapping, extract_features
from qaqa_core.lifting import lift_keypoints
from qaqa_core.preprocess import infer_root_scale_joints, interpolate_missing, normalize_root_scale, smooth_series
from qaqa_core.scoring import compute_score
from qaqa_core.template_builder import build_dba_topk, cap_quality_subset, choose_medoid_topk_ids, select_quality_subset


def str2bool(x: str) -> bool:
    return str(x).strip().lower() in {"1", "true", "yes", "y", "on"}


def parse_ages(v: str) -> List[str]:
    return ["A", "B", "C"] if v == "all" else [v]


def parse_acts(v: str) -> List[int]:
    return [1, 2, 3, 4] if v == "all" else [int(x.strip()) for x in str(v).split(",") if x.strip()]


def gt_score_from_label(label_index: int, mode: str) -> float:
    li = float(label_index)
    return li / 3.0 if mode == "norm" else li


def preprocess_kp(kp: np.ndarray, conf: Optional[np.ndarray], mapping: Dict[str, int], rotate_2d: bool) -> np.ndarray:
    x, _ = interpolate_missing(kp, conf=conf, max_gap=8)
    x = smooth_series(x, method="movavg", window=5)
    root_joint, scale_pair = infer_root_scale_joints(mapping)
    return normalize_root_scale(x, root_joint=root_joint, scale_pair=scale_pair, rotate_align_shoulders=rotate_2d)


def metrics_from_pred(df: pd.DataFrame, pred_col: str) -> Dict[str, float]:
    if df.empty or pred_col not in df.columns:
        return {"spearman": np.nan, "mae": np.nan, "rmae": np.nan, "mse": np.nan, "n": 0}
    gt = df["gt_score"].astype(float)
    pred = df[pred_col].astype(float)
    spearman = float(gt.corr(pred, method="spearman")) if len(df) > 1 else np.nan
    mae = float(np.mean(np.abs(gt - pred)))
    mse = float(np.mean((gt - pred) ** 2))
    r = float(gt.max() - gt.min()) if len(df) else 0.0
    rmae = float(mae / (r + 1e-8))
    return {"spearman": spearman, "mae": mae, "rmae": rmae, "mse": mse, "n": int(len(df))}


def joints_subset_for_acc(mapping: Dict[str, int], num_joints: int) -> List[int]:
    drop = {mapping.get("MidHip", -1), mapping.get("Neck", -1), mapping.get("Nose", -1)}
    out = [j for j in range(num_joints) if j not in drop]
    return out if out else list(range(num_joints))


def sanity_checks() -> None:
    win = expand_windows([(0, 0), (1, 1)], lenx=8, leny=8, r=2)
    assert all(0 <= i < 8 and 0 <= j < 8 for i, j in win)
    f = np.random.randn(12, 27).astype(np.float32)
    d, p, _ = dtw_simple(f, f)
    assert np.isfinite(d)
    s, _ = compute_score(f, f, p, t=0.2, alpha=1.0)
    assert s > 0.9


def prepare_group_features(
    samples: List[Dict[str, Any]],
    mapping: Dict[str, int],
    use_3d: bool,
    lift3d_mode: str,
    lift3d_model: str,
    lift3d_cache_dir: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Dict[str, str]]]:
    feats: Dict[str, np.ndarray] = {}
    kps: Dict[str, np.ndarray] = {}
    lift_meta: Dict[str, Dict[str, str]] = {}
    for s in samples:
        sid = str(s["id"])
        kp = np.asarray(s["keypoints"], dtype=np.float32)
        conf = s.get("conf")
        if use_3d:
            lifted, meta = lift_keypoints(
                kp[:, :, :2] if kp.shape[2] >= 2 else kp,
                conf=conf,
                sample_id=sid,
                cache_dir=lift3d_cache_dir,
                mode=lift3d_mode,
                model=lift3d_model,
            )
            kp_proc = preprocess_kp(lifted, conf=conf, mapping=mapping, rotate_2d=False)
            lift_meta[sid] = meta
        else:
            kp2d = kp[:, :, :2] if kp.shape[2] >= 2 else kp
            kp_proc = preprocess_kp(kp2d, conf=conf, mapping=mapping, rotate_2d=True)
            lift_meta[sid] = {"lift_attempted": "false", "lift_success": "false", "lift_reason": "2d run"}
        kps[sid] = kp_proc
        feats[sid] = extract_features(kp_proc, mapping=mapping, use_3d_if_available=use_3d)
    return feats, kps, lift_meta


def save_template_artifacts(age: str, act: int, strategy: str, templates: List[np.ndarray], meta: Dict[str, Any]) -> None:
    tdir = Path("artifacts") / "templates" / age / str(act)
    tdir.mkdir(parents=True, exist_ok=True)
    obj_arr = np.array([np.asarray(t, dtype=np.float32) for t in templates], dtype=object)
    np.save(tdir / f"{strategy}_template.npy", obj_arr, allow_pickle=True)
    with open(tdir / f"{strategy}_template.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def build_templates_for_strategy(
    train_rows: List[Dict[str, Any]],
    train_feats: Dict[str, np.ndarray],
    strategy: str,
    topk: int,
    quality_quantile: float,
    max_quality_subset: int,
    medoid_max_time_len: int,
    dba_len: int,
    dba_iter: int,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    subset = select_quality_subset(train_rows, quantile=quality_quantile)
    subset = cap_quality_subset(subset, max_items=max_quality_subset)
    subset_ids = [str(r["id"]) for r in subset if str(r["id"]) in train_feats]
    if not subset_ids:
        return [], {"strategy": strategy, "subset_ids": [], "template_ids": []}

    if strategy == "medoid":
        tids = choose_medoid_topk_ids(
            subset,
            train_feats,
            topk=max(1, topk),
            max_time_len=medoid_max_time_len,
        )
        templates = [train_feats[sid] for sid in tids]
        return templates, {
            "strategy": "medoid",
            "subset_ids": subset_ids,
            "template_ids": tids,
            "subset_size": len(subset_ids),
        }

    # DBA
    dba_templates, seed_ids = build_dba_topk(
        subset,
        train_feats,
        topk=max(1, topk),
        n_iter=max(1, dba_iter),
        dba_len=max(8, dba_len),
        max_time_len_for_seeds=max(8, medoid_max_time_len),
    )
    return dba_templates, {
        "strategy": "dba",
        "subset_ids": subset_ids,
        "seed_ids": seed_ids,
        "template_ids": [f"dba_{i}" for i in range(len(dba_templates))],
        "subset_size": len(subset_ids),
    }


def score_sample_against_templates(
    f_test: np.ndarray,
    kp_test: np.ndarray,
    templates_feat: List[np.ndarray],
    templates_kp: List[np.ndarray],
    args: argparse.Namespace,
    mapping: Dict[str, int],
) -> Dict[str, float]:
    best = None
    for idx, (f_temp, kp_temp) in enumerate(zip(templates_feat, templates_kp)):
        anom = anomaly_stats_for_pair(
            kp_template=kp_temp,
            kp_test=kp_test,
            min_samples=5,
            dt=1.0 / 30.0,
            joints_subset=joints_subset_for_acc(mapping, kp_test.shape[1]),
        )
        t_val = anom["t"] if args.anomaly_on else 0.2
        assert t_val in {1.0, 0.2, 0.15, 0.1}

        dist_b1, _, med_b1 = dtw_simple(f_test, f_temp, metric="l2")
        score_b1 = float(np.exp(-args.alpha * (np.mean(med_b1) if med_b1 else np.inf)))
        dist_b2, _, med_b2, _ = acdtw(f_test, f_temp, metric="l2")
        score_b2 = float(np.exp(-args.alpha * (np.mean(med_b2) if med_b2 else np.inf)))

        dist_q, path_q, _, _ = qaqa(f_test, f_temp, r=args.r, min_len=args.min_len, metric="l2")
        score_q, score_meta = compute_score(f_test, f_temp, path_q, t=t_val, alpha=args.alpha, eps=1e-8)
        cur = {
            "template_idx": idx,
            "score_qaqa": float(score_q),
            "score_dtw_simple": float(score_b1),
            "score_acdtw": float(score_b2),
            "dtw_dist": float(dist_q),
            "n_path": int(score_meta["n"]),
            "t": float(t_val),
            **anom,
        }
        if best is None:
            best = cur
        elif (cur["score_qaqa"] > best["score_qaqa"]) or (
            cur["score_qaqa"] == best["score_qaqa"] and cur["dtw_dist"] < best["dtw_dist"]
        ):
            best = cur
    return best if best is not None else {}


def evaluate_group_on_split(
    rows: List[Dict[str, Any]],
    feats: Dict[str, np.ndarray],
    kps: Dict[str, np.ndarray],
    lift_meta: Dict[str, Dict[str, str]],
    templates_feat: List[np.ndarray],
    templates_kp: List[np.ndarray],
    args: argparse.Namespace,
    mapping: Dict[str, int],
    age: str,
    act: int,
    split: str,
    strategy: str,
    run_mode: str,
) -> pd.DataFrame:
    out = []
    for s in rows:
        sid = str(s["id"])
        if sid not in feats or sid not in kps:
            continue
        best = score_sample_against_templates(feats[sid], kps[sid], templates_feat, templates_kp, args, mapping)
        if not best:
            continue
        gt_score = gt_score_from_label(int(s["label_index"]), args.gt_mode)
        lm = lift_meta.get(sid, {})
        out.append(
            {
                "id": sid,
                "age": age,
                "act": act,
                "split": split,
                "strategy": strategy,
                "run_mode": run_mode,
                "gt": int(s["label_index"]),
                "gt_score": float(gt_score),
                "score_qaqa": float(best["score_qaqa"]),
                "score_dtw_simple": float(best["score_dtw_simple"]),
                "score_acdtw": float(best["score_acdtw"]),
                "t": float(best["t"]),
                "ratio": float(best["ratio"]),
                "outliers_t": int(best["outliers_t"]),
                "outliers_s": int(best["outliers_s"]),
                "eps_t": float(best["eps_t"]),
                "eps_s": float(best["eps_s"]),
                "dtw_dist": float(best["dtw_dist"]),
                "n_path": int(best["n_path"]),
                "template_idx": int(best["template_idx"]),
                "lift_attempted": lm.get("lift_attempted", "false"),
                "lift_success": lm.get("lift_success", "false"),
                "lift_reason": lm.get("lift_reason", ""),
            }
        )
    return pd.DataFrame(out)


def compare_template_strategies(valid_df: pd.DataFrame, out_path: Path) -> str:
    """
    Decide default strategy from validation:
    prefer dba iff global Spearman improves and MAE decreases.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    med = valid_df[valid_df["strategy"] == "medoid"]
    dba = valid_df[valid_df["strategy"] == "dba"]
    mg = metrics_from_pred(med, "score_qaqa")
    dg = metrics_from_pred(dba, "score_qaqa")
    default = "dba" if (dg["spearman"] > mg["spearman"] and dg["mae"] < mg["mae"]) else "medoid"

    by = []
    keys = sorted(set(med[["age", "act"]].itertuples(index=False, name=None)) | set(dba[["age", "act"]].itertuples(index=False, name=None)))
    for age, act in keys:
        mm = metrics_from_pred(med[(med["age"] == age) & (med["act"] == act)], "score_qaqa")
        dm = metrics_from_pred(dba[(dba["age"] == age) & (dba["act"] == act)], "score_qaqa")
        by.append((age, act, mm, dm))

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Template Strategy Comparison (Validation)\n\n")
        f.write("| scope | spearman_medoid | spearman_dba | mae_medoid | mae_dba | rmae_medoid | rmae_dba | mse_medoid | mse_dba |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for age, act, mm, dm in by:
            f.write(
                f"| {age}/{act} | {mm['spearman']:.6f} | {dm['spearman']:.6f} | {mm['mae']:.6f} | {dm['mae']:.6f} | "
                f"{mm['rmae']:.6f} | {dm['rmae']:.6f} | {mm['mse']:.6f} | {dm['mse']:.6f} |\n"
            )
        f.write(
            f"| global | {mg['spearman']:.6f} | {dg['spearman']:.6f} | {mg['mae']:.6f} | {dg['mae']:.6f} | "
            f"{mg['rmae']:.6f} | {dg['rmae']:.6f} | {mg['mse']:.6f} | {dg['mse']:.6f} |\n\n"
        )
        f.write(f"## Default Strategy\n\n- Selected: **{default}**\n")
    return default


def write_metrics(df: pd.DataFrame, out_csv: Path) -> None:
    rows = []
    for (age, act), g in df.groupby(["age", "act"]):
        m = metrics_from_pred(g, "score_qaqa")
        rows.append({"age": age, "act": int(act), **m})
    rows.append({"age": "all", "act": 0, **metrics_from_pred(df, "score_qaqa")})
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def main() -> None:
    parser = argparse.ArgumentParser("Run QAQA on 22ActionRecognitionTool evaluation split")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--age", type=str, default="all")
    parser.add_argument("--acts", type=str, default="all")
    parser.add_argument("--r", type=int, default=10)
    parser.add_argument("--min_len", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--template_strategy", type=str, choices=["auto", "medoid", "dba"], default="auto")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--lift3d", type=str, choices=["auto", "on", "off"], default="off")
    parser.add_argument("--lift3d_model", type=str, choices=["videopose3d", "other"], default="videopose3d")
    parser.add_argument("--lift3d_cache_dir", type=str, default="artifacts/kp3d")
    parser.add_argument("--compare_2d_3d", type=str, default="false")
    parser.add_argument("--quality_quantile", type=float, default=0.75)
    parser.add_argument("--max_quality_subset", type=int, default=60)
    parser.add_argument("--medoid_max_time_len", type=int, default=96)
    parser.add_argument("--dba_len", type=int, default=96)
    parser.add_argument("--dba_iter", type=int, default=5)
    parser.add_argument("--gt_mode", type=str, choices=["raw", "norm"], default="raw")
    parser.add_argument("--out_dir", type=str, default="results/qaqa_dhlab22")
    parser.add_argument("--anomaly_on", type=str, default="true")
    args = parser.parse_args()

    args.compare_2d_3d = str2bool(args.compare_2d_3d)
    args.anomaly_on = str2bool(args.anomaly_on)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    sanity_checks()

    ages = parse_ages(args.age)
    acts = parse_acts(args.acts)

    # dataset schema probe
    probe = Path(args.data_root) / "evaluation" / ages[0] / str(acts[0]) / "train_data_joint.npy"
    if not probe.exists():
        probe = Path(args.data_root) / "eval_raw" / ages[0] / str(acts[0]) / "train"
        files = sorted(probe.glob("*.json"))
        if not files:
            raise FileNotFoundError(f"No dataset found under {args.data_root}. Read ../22ActionRecognitionTool/README.md first.")
        probe = files[0]
    schema = detect_schema(str(probe))
    with open(out_dir / "schema.json", "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)
    mapping = build_joint_mapping(schema)

    all_samples: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
    for age in ages:
        for act in acts:
            for split in ("train", "valid", "test"):
                all_samples[(age, act, split)] = load_samples(args.data_root, age, act, split)

    # Evaluate both 2D and optional 3D runs
    run_modes = [("2d", False)]
    if args.compare_2d_3d:
        run_modes.append(("3d", True))

    for run_name, use_3d in run_modes:
        valid_rows_all = []
        test_rows_all = []
        strategy_choice_per_group: Dict[Tuple[str, int], str] = {}

        for age in ages:
            for act in acts:
                train_rows = all_samples.get((age, act, "train"), [])
                valid_rows = all_samples.get((age, act, "valid"), [])
                test_rows = all_samples.get((age, act, "test"), [])
                if not train_rows:
                    continue

                train_feats, train_kps, train_lm = prepare_group_features(
                    train_rows, mapping, use_3d, args.lift3d, args.lift3d_model, args.lift3d_cache_dir
                )
                valid_feats, valid_kps, valid_lm = prepare_group_features(
                    valid_rows, mapping, use_3d, args.lift3d, args.lift3d_model, args.lift3d_cache_dir
                )
                test_feats, test_kps, test_lm = prepare_group_features(
                    test_rows, mapping, use_3d, args.lift3d, args.lift3d_model, args.lift3d_cache_dir
                )

                # Build MEDOID templates
                med_templates, med_meta = build_templates_for_strategy(
                    train_rows,
                    train_feats,
                    "medoid",
                    topk=args.topk,
                    quality_quantile=args.quality_quantile,
                    max_quality_subset=args.max_quality_subset,
                    medoid_max_time_len=args.medoid_max_time_len,
                    dba_len=args.dba_len,
                    dba_iter=args.dba_iter,
                )
                med_kp_templates = [train_kps[sid] for sid in med_meta.get("template_ids", []) if sid in train_kps]
                save_template_artifacts(age, act, "medoid", med_templates, med_meta)

                # Build DBA templates
                dba_templates, dba_meta = build_templates_for_strategy(
                    train_rows,
                    train_feats,
                    "dba",
                    topk=args.topk,
                    quality_quantile=args.quality_quantile,
                    max_quality_subset=args.max_quality_subset,
                    medoid_max_time_len=args.medoid_max_time_len,
                    dba_len=args.dba_len,
                    dba_iter=args.dba_iter,
                )
                # approximate kp templates for anomaly module: reuse closest train sample kp to each template
                dba_kp_templates = []
                for t in dba_templates:
                    best_sid = None
                    best_d = np.inf
                    for sid, f in train_feats.items():
                        _, _, med = dtw_simple(t, f, metric="l2")
                        d = float(np.mean(med) if med else np.inf)
                        if d < best_d:
                            best_d = d
                            best_sid = sid
                    if best_sid is not None:
                        dba_kp_templates.append(train_kps[best_sid])
                save_template_artifacts(age, act, "dba", dba_templates, dba_meta)

                # Evaluate strategies on validation split
                if valid_rows:
                    med_valid_df = evaluate_group_on_split(
                        valid_rows, valid_feats, valid_kps, valid_lm, med_templates, med_kp_templates, args, mapping, age, act, "valid", "medoid", run_name
                    )
                    dba_valid_df = evaluate_group_on_split(
                        valid_rows, valid_feats, valid_kps, valid_lm, dba_templates, dba_kp_templates, args, mapping, age, act, "valid", "dba", run_name
                    )
                    valid_rows_all.extend([med_valid_df, dba_valid_df])

                # Group-level fallback decision (if no valid use medoid)
                strategy_choice_per_group[(age, act)] = "medoid"

        # Decide global default strategy from validation
        valid_df = pd.concat(valid_rows_all, ignore_index=True) if valid_rows_all else pd.DataFrame()
        if not valid_df.empty:
            default_from_valid = compare_template_strategies(valid_df, Path("results") / "compare_template_strategies.md")
            compare_template_strategies(valid_df, out_dir / "compare_template_strategies.md")
        else:
            default_from_valid = "medoid"

        # Run test with selected strategy
        forced_strategy = args.template_strategy if args.template_strategy != "auto" else default_from_valid

        for age in ages:
            for act in acts:
                train_rows = all_samples.get((age, act, "train"), [])
                test_rows = all_samples.get((age, act, "test"), [])
                if not train_rows or not test_rows:
                    continue
                train_feats, train_kps, _ = prepare_group_features(
                    train_rows, mapping, use_3d, args.lift3d, args.lift3d_model, args.lift3d_cache_dir
                )
                test_feats, test_kps, test_lm = prepare_group_features(
                    test_rows, mapping, use_3d, args.lift3d, args.lift3d_model, args.lift3d_cache_dir
                )

                templates, meta = build_templates_for_strategy(
                    train_rows,
                    train_feats,
                    forced_strategy,
                    topk=args.topk,
                    quality_quantile=args.quality_quantile,
                    max_quality_subset=args.max_quality_subset,
                    medoid_max_time_len=args.medoid_max_time_len,
                    dba_len=args.dba_len,
                    dba_iter=args.dba_iter,
                )
                if forced_strategy == "medoid":
                    kp_templates = [train_kps[sid] for sid in meta.get("template_ids", []) if sid in train_kps]
                else:
                    kp_templates = []
                    for t in templates:
                        best_sid = None
                        best_d = np.inf
                        for sid, f in train_feats.items():
                            _, _, med = dtw_simple(t, f, metric="l2")
                            d = float(np.mean(med) if med else np.inf)
                            if d < best_d:
                                best_d = d
                                best_sid = sid
                        if best_sid is not None:
                            kp_templates.append(train_kps[best_sid])

                tdf = evaluate_group_on_split(
                    test_rows, test_feats, test_kps, test_lm, templates, kp_templates, args, mapping, age, act, "test", forced_strategy, run_name
                )
                test_rows_all.append(tdf)

        test_df = pd.concat(test_rows_all, ignore_index=True) if test_rows_all else pd.DataFrame()
        if not test_df.empty:
            test_df.to_csv(out_dir / f"samples_{run_name}.csv", index=False)
            write_metrics(test_df, out_dir / f"metrics_{run_name}.csv")

    with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)


if __name__ == "__main__":
    main()
