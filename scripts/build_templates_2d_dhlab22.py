import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dhlab22.adapter import detect_schema, load_samples
from qaqa_core.anomaly import (
    acceleration_sequence,
    compute_t,
    dbscan_outliers,
    kdist,
    select_epsilon_by_max_slope,
)
from qaqa_core.features import build_joint_mapping, extract_features
from qaqa_core.preprocess import infer_root_scale_joints, interpolate_missing, normalize_root_scale, smooth_series
from qaqa_core.template_builder import (
    build_dba_topk,
    cap_quality_subset,
    choose_medoid_topk_ids,
    select_quality_subset,
)


def parse_ages(v: str) -> List[str]:
    return ["A", "B", "C"] if v == "all" else [v]


def parse_acts(v: str) -> List[int]:
    return [1, 2, 3, 4] if v == "all" else [int(x.strip()) for x in v.split(",") if x.strip()]


def preprocess_kp_2d(kp: np.ndarray, conf: Optional[np.ndarray], mapping: Dict[str, int]) -> np.ndarray:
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


def joints_subset_for_acc(mapping: Dict[str, int], num_joints: int) -> List[int]:
    drop = {mapping.get("MidHip", -1), mapping.get("Neck", -1), mapping.get("Nose", -1)}
    out = [j for j in range(num_joints) if j not in drop]
    return out if out else list(range(num_joints))


def to_object_array(seqs: List[np.ndarray]) -> np.ndarray:
    arr = np.empty((len(seqs),), dtype=object)
    for i, s in enumerate(seqs):
        arr[i] = np.asarray(s, dtype=np.float32)
    return arr


def label_str(rows: List[Dict[str, Any]]) -> Dict[int, str]:
    out: Dict[int, str] = {}
    for r in rows:
        try:
            out[int(r.get("label_index", -1))] = str(r.get("label", ""))
        except Exception:
            continue
    return out


def select_audit_rows(rows: List[Dict[str, Any]], n_per_label: int = 20) -> List[Dict[str, Any]]:
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for r in rows:
        li = int(r.get("label_index", -1))
        grouped.setdefault(li, []).append(r)
    out: List[Dict[str, Any]] = []
    for li in sorted(grouped.keys()):
        cur = sorted(grouped[li], key=lambda x: str(x.get("id", "")))
        out.extend(cur[: max(0, n_per_label)])
    return out


def feature_dim_names() -> List[str]:
    return (
        [f"theta_{i}" for i in range(1, 12)]
        + [f"P_{i}" for i in range(1, 5)]
        + [f"alpha_{i}" for i in range(1, 5)]
        + [f"beta_{i}" for i in range(1, 5)]
        + [f"gamma_{i}" for i in range(1, 5)]
    )


ACTION_DESCRIPTIONS: Dict[Tuple[str, int], str] = {
    ("A", 1): "Climb stairs one by one without holding rail.",
    ("A", 2): "Go down stairs one by one without holding.",
    ("A", 3): "Raise arms and throw ball over head while standing.",
    ("A", 4): "Stand on one foot for one second without support.",
    ("B", 1): "Stand on one foot for more than three seconds.",
    ("B", 2): "Hop 2-3 steps on one foot.",
    ("B", 3): "Put feet together and make a big jump.",
    ("B", 4): "Receive a big ball using both arms and chest.",
    ("C", 1): "Stop a rolling ball with feet.",
    ("C", 2): "Bounce a ball on the floor once.",
    ("C", 3): "Jump over a rope tied below knees.",
    ("C", 4): "Jump rope once.",
}


def save_kdist_plot(d_t: np.ndarray, d_s: np.ndarray, out_png: Path, title: str) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.5))
    if d_t.size:
        plt.plot(np.arange(d_t.size), d_t, label="template k-dist", linewidth=1.5)
    if d_s.size:
        plt.plot(np.arange(d_s.size), d_s, label="sample k-dist", linewidth=1.5)
    plt.xlabel("sorted index")
    plt.ylabel("k-distance")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def save_t_hist(ts: Iterable[float], out_png: Path) -> None:
    vals = np.asarray(list(ts), dtype=np.float32)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    bins = [0.09, 0.11, 0.145, 0.155, 0.195, 0.205, 0.99, 1.01]
    plt.hist(vals, bins=bins, rwidth=0.9)
    plt.xticks([0.1, 0.15, 0.2, 1.0], ["0.1", "0.15", "0.2", "1.0"])
    plt.xlabel("t")
    plt.ylabel("count")
    plt.title("Distribution of anomaly threshold coefficient t")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def save_feature_hist(features: np.ndarray, out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    names = feature_dim_names()
    n = min(features.shape[1], 27)
    fig, axes = plt.subplots(9, 3, figsize=(12, 18))
    axes = axes.ravel()
    for i in range(27):
        ax = axes[i]
        if i < n:
            vals = features[:, i]
            vals = vals[np.isfinite(vals)]
            if vals.size:
                ax.hist(vals, bins=40, alpha=0.85)
            ax.set_title(names[i], fontsize=8)
        else:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def save_template_overview(
    med_feat: Optional[np.ndarray],
    dba_feat: Optional[np.ndarray],
    out_png: Path,
    title: str,
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    dim_names = feature_dim_names()
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    if med_feat is not None and med_feat.size:
        plt.plot(np.nanmean(med_feat, axis=0), label="medoid", linewidth=2)
    if dba_feat is not None and dba_feat.size:
        plt.plot(np.nanmean(dba_feat, axis=0), label="dba", linewidth=2)
    plt.xticks(np.arange(27), dim_names, rotation=90, fontsize=6)
    plt.title("Mean feature value by dimension")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    if med_feat is not None and med_feat.shape[0] > 0:
        plt.plot(med_feat[:, 0], label="medoid theta_1", linewidth=1.8)
    if dba_feat is not None and dba_feat.shape[0] > 0:
        plt.plot(dba_feat[:, 0], label="dba theta_1", linewidth=1.8)
    plt.title("Temporal trace (theta_1)")
    plt.xlabel("frame")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser("Build 2D templates + S2/S3 audits for dhlab22 eval_raw")
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--age", type=str, default="all")
    parser.add_argument("--acts", type=str, default="all")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--quality_quantile", type=float, default=0.75)
    parser.add_argument("--max_quality_subset", type=int, default=60)
    parser.add_argument("--medoid_max_time_len", type=int, default=96)
    parser.add_argument("--dba_len", type=int, default=96)
    parser.add_argument("--dba_iter", type=int, default=5)
    parser.add_argument("--m2_pairs_per_group", type=int, default=20)
    parser.add_argument("--feature_audit_samples_per_label", type=int, default=20)
    parser.add_argument("--show_progress", type=str, default="true")
    parser.add_argument("--out_dir", type=str, default="results/template_build_2d")
    parser.add_argument("--templates_dir", type=str, default="artifacts/templates")
    args = parser.parse_args()
    show_progress = str(args.show_progress).strip().lower() in {"1", "true", "yes", "y", "on"}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmpl_root = Path(args.templates_dir)
    tmpl_root.mkdir(parents=True, exist_ok=True)

    # Schema detect from eval_raw JSON
    probe = Path(args.data_root) / "eval_raw" / "A" / "1" / "train"
    probe_files = sorted(probe.glob("*.json"))
    if not probe_files:
        raise FileNotFoundError(f"No eval_raw JSON files under {probe}")
    schema = detect_schema(str(probe_files[0]))
    with open(out_dir / "schema.json", "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)

    if int(schema.get("keypoints_channels", 2)) != 2:
        print(f"[warn] detected channels={schema.get('keypoints_channels')}, forcing first 2 channels for this 2D stage.")

    mapping = build_joint_mapping(schema)
    ages = parse_ages(args.age)
    acts = parse_acts(args.acts)

    template_rows: List[Dict[str, Any]] = []
    anomaly_rows: List[Dict[str, Any]] = []
    feature_audit_pool: List[np.ndarray] = []

    for age in ages:
        for act in acts:
            train_rows = load_samples(args.data_root, age, act, "train")
            if not train_rows:
                continue

            qsubset = select_quality_subset(train_rows, quantile=args.quality_quantile)
            qsubset_capped = cap_quality_subset(qsubset, max_items=args.max_quality_subset)

            train_kps: Dict[str, np.ndarray] = {}
            train_feats: Dict[str, np.ndarray] = {}
            feat_iter = qsubset_capped
            if show_progress:
                feat_iter = tqdm(
                    qsubset_capped,
                    desc=f"features {age}/{act}",
                    dynamic_ncols=True,
                    file=sys.stdout,
                )
            for r in feat_iter:
                sid = str(r["id"])
                kp2d = preprocess_kp_2d(r["keypoints"], r.get("conf"), mapping)
                train_kps[sid] = kp2d
                train_feats[sid] = extract_features(kp2d, mapping=mapping, use_3d_if_available=False)

            medoid_ids = choose_medoid_topk_ids(
                qsubset_capped,
                train_feats,
                topk=max(1, args.topk),
                max_time_len=args.medoid_max_time_len,
                show_progress=show_progress,
                progress_desc=f"medoid {age}/{act}",
            )
            medoid_templates = [train_feats[sid] for sid in medoid_ids if sid in train_feats]

            dba_templates, dba_seed_ids = build_dba_topk(
                qsubset_capped,
                train_feats,
                topk=max(1, args.topk),
                n_iter=args.dba_iter,
                dba_len=args.dba_len,
                max_time_len_for_seeds=args.medoid_max_time_len,
                show_progress=show_progress,
                progress_desc=f"dba {age}/{act}",
            )

            group_dir = tmpl_root / age / str(act)
            group_dir.mkdir(parents=True, exist_ok=True)

            medoid_primary = medoid_templates[0] if medoid_templates else np.zeros((0, 27), dtype=np.float32)
            dba_primary = dba_templates[0] if dba_templates else np.zeros((0, 27), dtype=np.float32)

            np.save(group_dir / "medoid_template.npy", medoid_primary.astype(np.float32))
            np.save(group_dir / "dba_template.npy", dba_primary.astype(np.float32))
            np.save(group_dir / "medoid_topk_templates.npy", to_object_array(medoid_templates), allow_pickle=True)
            np.save(group_dir / "dba_topk_templates.npy", to_object_array(dba_templates), allow_pickle=True)

            med_meta = {
                "age": age,
                "act": int(act),
                "strategy": "medoid",
                "topk": int(args.topk),
                "quality_quantile": float(args.quality_quantile),
                "quality_subset_size": int(len(qsubset)),
                "quality_subset_capped_size": int(len(qsubset_capped)),
                "template_ids_topk": medoid_ids,
                "template_id_primary": medoid_ids[0] if medoid_ids else None,
                "template_lengths_topk": [int(x.shape[0]) for x in medoid_templates],
                "label_names": label_str(train_rows),
            }
            dba_meta = {
                "age": age,
                "act": int(act),
                "strategy": "dba",
                "topk": int(args.topk),
                "quality_quantile": float(args.quality_quantile),
                "quality_subset_size": int(len(qsubset)),
                "quality_subset_capped_size": int(len(qsubset_capped)),
                "seed_ids_topk": dba_seed_ids,
                "template_lengths_topk": [int(x.shape[0]) for x in dba_templates],
                "dba_len": int(args.dba_len),
                "dba_iter": int(args.dba_iter),
                "label_names": label_str(train_rows),
            }
            with open(group_dir / "medoid_template.json", "w", encoding="utf-8") as f:
                json.dump(med_meta, f, indent=2)
            with open(group_dir / "dba_template.json", "w", encoding="utf-8") as f:
                json.dump(dba_meta, f, indent=2)

            overview_png = group_dir / "template_overview.png"
            save_template_overview(
                med_feat=medoid_primary if medoid_primary.size else None,
                dba_feat=dba_primary if dba_primary.size else None,
                out_png=overview_png,
                title=f"Template Overview - Age {age} / Act {act}",
            )

            template_rows.append(
                {
                    "age": age,
                    "act": int(act),
                    "action_description": ACTION_DESCRIPTIONS.get((age, int(act)), ""),
                    "train_n": len(train_rows),
                    "quality_subset_n": len(qsubset),
                    "quality_subset_capped_n": len(qsubset_capped),
                    "medoid_id_primary": medoid_ids[0] if medoid_ids else "",
                    "medoid_ids_topk": "|".join(medoid_ids),
                    "dba_seed_ids_topk": "|".join(dba_seed_ids),
                    "medoid_len_primary": int(medoid_primary.shape[0]),
                    "dba_len_primary": int(dba_primary.shape[0]),
                    "template_dir": str(group_dir.as_posix()),
                }
            )

            # S2 anomaly audit vs medoid primary template.
            if medoid_ids:
                tid = medoid_ids[0]
                kp_t = train_kps[tid]
                acc_joints = joints_subset_for_acc(mapping, kp_t.shape[1])
                eval_rows = load_samples(args.data_root, age, act, "valid")
                if not eval_rows:
                    eval_rows = load_samples(args.data_root, age, act, "test")
                eval_rows = sorted(eval_rows, key=lambda r: str(r["id"]))[: max(0, args.m2_pairs_per_group)]
                eval_iter = enumerate(eval_rows)
                if show_progress:
                    eval_iter = enumerate(
                        tqdm(
                            eval_rows,
                            desc=f"S2 audit {age}/{act}",
                            dynamic_ncols=True,
                            file=sys.stdout,
                        )
                    )
                for idx, r in eval_iter:
                    sid = str(r["id"])
                    kp_s = preprocess_kp_2d(r["keypoints"], r.get("conf"), mapping)
                    acc_t = acceleration_sequence(kp_t, time=1.0 / 30.0, joints_subset=acc_joints)
                    acc_s = acceleration_sequence(kp_s, time=1.0 / 30.0, joints_subset=acc_joints)
                    kd_t = kdist(acc_t, k=5)
                    kd_s = kdist(acc_s, k=5)
                    eps_t = select_epsilon_by_max_slope(kd_t) if kd_t.size else 1e-3
                    eps_s = select_epsilon_by_max_slope(kd_s) if kd_s.size else 1e-3
                    o_t, _ = dbscan_outliers(acc_t, eps=eps_t, min_samples=5)
                    o_s, _ = dbscan_outliers(acc_s, eps=eps_s, min_samples=5)
                    t_val, ratio = compute_t(o_t, o_s)
                    assert t_val in {1.0, 0.2, 0.15, 0.1}

                    if idx == 0:
                        kdist_png = out_dir / "plots" / f"kdist_{age}_{act}.png"
                        save_kdist_plot(
                            kd_t,
                            kd_s,
                            kdist_png,
                            title=f"k-dist curves Age {age} Act {act} (template vs sample)",
                        )

                    anomaly_rows.append(
                        {
                            "age": age,
                            "act": int(act),
                            "template_id": tid,
                            "sample_id": sid,
                            "eps_t": float(eps_t),
                            "eps_s": float(eps_s),
                            "outliers_t": int(o_t),
                            "outliers_s": int(o_s),
                            "ratio": float(ratio),
                            "t": float(t_val),
                            "gt_label_index": int(r.get("label_index", -1)),
                        }
                    )

            # S3 feature audit pool (small but stratified by label)
            for r in select_audit_rows(train_rows, n_per_label=args.feature_audit_samples_per_label):
                kp2d = preprocess_kp_2d(r["keypoints"], r.get("conf"), mapping)
                feat = extract_features(kp2d, mapping=mapping, use_3d_if_available=False)
                if feat.shape[0] > 80:
                    take_idx = np.linspace(0, feat.shape[0] - 1, num=80, dtype=int)
                    feat = feat[take_idx]
                feature_audit_pool.append(feat)

    # Persist S2
    m2_csv = out_dir / "m2_anomaly_samples.csv"
    m2_df = pd.DataFrame(anomaly_rows)
    m2_df.to_csv(m2_csv, index=False)
    if not m2_df.empty:
        save_t_hist(m2_df["t"].values.tolist(), out_dir / "plots" / "t_distribution.png")

    # Persist template catalog
    tpl_df = pd.DataFrame(template_rows)
    tpl_df.to_csv(out_dir / "template_catalog.csv", index=False)
    catalog_md = out_dir / "template_catalog.md"
    with open(catalog_md, "w", encoding="utf-8") as f:
        f.write("# Template Catalog (2D)\n\n")
        f.write("Templates generados usando SOLO `train` de `data/eval_raw/{A|B|C}/{act}/train`.\n\n")
        f.write("- Estrategias: `Template-MEDOID`, `Template-DBA`, `Top-K`.\n")
        f.write("- Acciones (por grupo etario): `1..4`.\n")
        f.write("- Keypoints: 2D (canal C=2).\n\n")
        if tpl_df.empty:
            f.write("No se generaron templates.\n")
        else:
            f.write(
                "| age | act | action | train_n | q_subset_n | q_subset_cap_n | medoid_primary | "
                "medoid_topk | dba_seed_topk | medoid_len | dba_len | template_dir |\n"
            )
            f.write("|---|---:|---|---:|---:|---:|---|---|---|---:|---:|---|\n")
            for _, r in tpl_df.sort_values(["age", "act"]).iterrows():
                f.write(
                    f"| {r['age']} | {int(r['act'])} | {r['action_description']} | {int(r['train_n'])} | "
                    f"{int(r['quality_subset_n'])} | {int(r['quality_subset_capped_n'])} | {r['medoid_id_primary']} | "
                    f"{r['medoid_ids_topk']} | {r['dba_seed_ids_topk']} | {int(r['medoid_len_primary'])} | "
                    f"{int(r['dba_len_primary'])} | {r['template_dir']} |\n"
                )
        f.write("\n## Files per group/action\n\n")
        f.write("- `medoid_template.npy`\n")
        f.write("- `medoid_template.json`\n")
        f.write("- `medoid_topk_templates.npy`\n")
        f.write("- `dba_template.npy`\n")
        f.write("- `dba_template.json`\n")
        f.write("- `dba_topk_templates.npy`\n")
        f.write("- `template_overview.png`\n")

    # Persist S3
    m3_md = out_dir / "m3_feature_audit.md"
    if feature_audit_pool:
        feat_all = np.concatenate(feature_audit_pool, axis=0).astype(np.float32)
    else:
        feat_all = np.zeros((0, 27), dtype=np.float32)

    if feat_all.shape[0] > 0:
        save_feature_hist(feat_all, out_dir / "plots" / "feature_hist_27d.png")

    dim_names = feature_dim_names()
    with open(m3_md, "w", encoding="utf-8") as f:
        f.write("# S3 Feature Audit (2D)\n\n")
        f.write("Auditoria de las 27 features del paper (Eq. 6-8) adaptadas a keypoints 2D.\n\n")
        f.write("## Semantica implementada\n\n")
        f.write("- `theta_1..theta_11`: angulos articulares por tripletas.\n")
        f.write("- `P_1..P_4`: distancia cuello->centro de bloque, normalizada por ancho de hombros.\n")
        f.write("- `alpha_1..alpha_4`: angulo entre vector tronco (cuello->midhip) y bloque.\n")
        f.write("- `beta_1..beta_4`: orientacion/apertura discreta (heuristica 2D).\n")
        f.write("- `gamma_1..gamma_4`: combinaciones contralaterales por angulos entre segmentos.\n\n")
        f.write("## Checks de calidad\n\n")
        f.write(f"- total feature frames auditados: {int(feat_all.shape[0])}\n")
        f.write(f"- feature dims: {int(feat_all.shape[1]) if feat_all.ndim == 2 else 0}\n")
        nan_count = int(np.isnan(feat_all).sum()) if feat_all.size else 0
        inf_count = int(np.isinf(feat_all).sum()) if feat_all.size else 0
        f.write(f"- NaN total: {nan_count}\n")
        f.write(f"- Inf total: {inf_count}\n\n")
        f.write("| dim | mean | std | min | p01 | p50 | p99 | max | nan |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        if feat_all.shape[0] > 0:
            for i in range(min(27, feat_all.shape[1])):
                vals = feat_all[:, i]
                finite = vals[np.isfinite(vals)]
                if finite.size == 0:
                    stats = [np.nan] * 7
                else:
                    stats = [
                        float(np.mean(finite)),
                        float(np.std(finite)),
                        float(np.min(finite)),
                        float(np.quantile(finite, 0.01)),
                        float(np.quantile(finite, 0.50)),
                        float(np.quantile(finite, 0.99)),
                        float(np.max(finite)),
                    ]
                f.write(
                    f"| {dim_names[i]} | {stats[0]:.6f} | {stats[1]:.6f} | {stats[2]:.6f} | "
                    f"{stats[3]:.6f} | {stats[4]:.6f} | {stats[5]:.6f} | {stats[6]:.6f} | "
                    f"{int(np.isnan(vals).sum())} |\n"
                )
        f.write("\n## Histogramas\n\n")
        f.write("- `plots/feature_hist_27d.png`\n")

    print(f"[ok] Template catalog: {catalog_md}")
    print(f"[ok] S2 anomaly CSV: {m2_csv}")
    print(f"[ok] S3 feature audit: {m3_md}")


if __name__ == "__main__":
    main()
