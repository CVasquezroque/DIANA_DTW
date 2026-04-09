import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

from .dtw import dtw_simple

try:
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None


def select_quality_subset(train_rows: List[Dict], quantile: float = 0.75) -> List[Dict]:
    if not train_rows:
        return []
    labels = np.array([int(r["label_index"]) for r in train_rows], dtype=np.int32)
    max_label = int(labels.max())
    subset = [r for r in train_rows if int(r["label_index"]) == max_label]
    if len(subset) >= 2:
        return subset
    thr = float(np.quantile(labels, quantile)) if labels.size else 0.0
    subset = [r for r in train_rows if float(r["label_index"]) >= thr]
    return subset if subset else list(train_rows)


def cap_quality_subset(rows: List[Dict], max_items: int) -> List[Dict]:
    """
    Deterministic capping for large quality subsets:
    keep sorted ids and pick evenly spaced samples.
    """
    if max_items <= 0 or len(rows) <= max_items:
        return list(rows)
    srows = sorted(rows, key=lambda r: str(r.get("id", "")))
    idx = np.linspace(0, len(srows) - 1, num=max_items, dtype=int)
    return [srows[i] for i in idx]


def temporal_resample(seq: np.ndarray, target_len: int) -> np.ndarray:
    x = np.asarray(seq, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected [T,D], got {x.shape}")
    t = x.shape[0]
    if target_len <= 0 or t == target_len:
        return x
    if t <= 1:
        return np.repeat(x, target_len, axis=0)
    src = np.linspace(0.0, 1.0, num=t, dtype=np.float32)
    dst = np.linspace(0.0, 1.0, num=target_len, dtype=np.float32)
    out = np.zeros((target_len, x.shape[1]), dtype=np.float32)
    for d in range(x.shape[1]):
        out[:, d] = np.interp(dst, src, x[:, d]).astype(np.float32)
    return out


def _pairwise_avg_dist(
    ids: List[str],
    feats: Dict[str, np.ndarray],
    max_time_len: Optional[int] = 96,
    show_progress: bool = False,
    progress_desc: str = "medoid",
) -> Dict[str, float]:
    cache: Dict[str, np.ndarray] = {}

    def get_seq(sid: str) -> np.ndarray:
        if sid in cache:
            return cache[sid]
        fs = np.asarray(feats[sid], dtype=np.float32)
        if max_time_len is not None and fs.shape[0] > max_time_len:
            fs = temporal_resample(fs, max_time_len)
        cache[sid] = fs
        return fs

    out: Dict[str, float] = {}
    it = ids
    if show_progress and tqdm is not None:
        it = tqdm(ids, desc=progress_desc, dynamic_ncols=True, file=sys.stdout)
    for sid in it:
        ds = []
        fs = get_seq(sid)
        for tid in ids:
            if sid == tid:
                continue
            ft = get_seq(tid)
            _, _, med = dtw_simple(fs, ft, metric="l2")
            d = float(np.mean(med) if med else np.inf)
            ds.append(d)
        out[sid] = float(np.mean(ds) if ds else 0.0)
    return out


def choose_medoid_topk_ids(
    subset_rows: List[Dict],
    feats: Dict[str, np.ndarray],
    topk: int = 1,
    max_time_len: Optional[int] = 96,
    show_progress: bool = False,
    progress_desc: str = "medoid",
) -> List[str]:
    ids = [str(r["id"]) for r in subset_rows if str(r["id"]) in feats]
    if not ids:
        return []
    if len(ids) == 1:
        return ids
    avg_d = _pairwise_avg_dist(
        ids,
        feats,
        max_time_len=max_time_len,
        show_progress=show_progress,
        progress_desc=progress_desc,
    )
    ranked = sorted(avg_d.items(), key=lambda kv: kv[1])
    return [k for k, _ in ranked[: max(1, min(topk, len(ranked)))]]


def dba_barycenter(
    sequences: List[np.ndarray],
    n_iter: int = 5,
    init_center: np.ndarray | None = None,
    show_progress: bool = False,
    progress_desc: str = "dba",
) -> np.ndarray:
    """
    DTW Barycenter Averaging (Petitjean 2011) with fixed center length.
    """
    if not sequences:
        raise ValueError("DBA requires non-empty sequence list")
    seqs = [np.asarray(s, dtype=np.float64) for s in sequences if len(s) > 0]
    if not seqs:
        raise ValueError("DBA received empty sequences")
    if init_center is None:
        init_center = seqs[0]
    center = np.asarray(init_center, dtype=np.float64).copy()

    iters = range(max(1, n_iter))
    if show_progress and tqdm is not None:
        iters = tqdm(iters, desc=progress_desc, dynamic_ncols=True, file=sys.stdout)
    for _ in iters:
        buckets: List[List[np.ndarray]] = [[] for _ in range(center.shape[0])]
        for s in seqs:
            _, path, _ = dtw_simple(center, s, metric="l2")
            for i, j in path:
                if 0 <= i < len(buckets) and 0 <= j < s.shape[0]:
                    buckets[i].append(s[j])
        new_center = center.copy()
        for i, pts in enumerate(buckets):
            if pts:
                new_center[i] = np.mean(np.stack(pts, axis=0), axis=0)
        center = new_center
    return center.astype(np.float32)


def build_dba_topk(
    subset_rows: List[Dict],
    feats: Dict[str, np.ndarray],
    topk: int = 1,
    n_iter: int = 5,
    dba_len: int = 96,
    max_time_len_for_seeds: Optional[int] = 96,
    show_progress: bool = False,
    progress_desc: str = "dba",
) -> Tuple[List[np.ndarray], List[str]]:
    """
    Build top-k DBA templates by clustering around top-k medoid seeds.
    Returns (templates, seed_ids)
    """
    ids = [str(r["id"]) for r in subset_rows if str(r["id"]) in feats]
    if not ids:
        return [], []

    seed_ids = choose_medoid_topk_ids(
        subset_rows,
        feats,
        topk=max(1, topk),
        max_time_len=max_time_len_for_seeds,
    )
    if not seed_ids:
        return [], []

    feat_r: Dict[str, np.ndarray] = {}
    for sid in ids:
        feat_r[sid] = temporal_resample(feats[sid], dba_len)

    if len(seed_ids) == 1:
        seqs = [feat_r[i] for i in ids]
        center = dba_barycenter(
            seqs,
            n_iter=n_iter,
            init_center=feat_r[seed_ids[0]],
            show_progress=show_progress,
            progress_desc=f"{progress_desc} center0",
        )
        return [center], seed_ids

    # One-pass assignment to nearest seed
    clusters: Dict[str, List[str]] = {sid: [] for sid in seed_ids}
    for i in ids:
        fi = feat_r[i]
        best_sid = None
        best_d = np.inf
        for sid in seed_ids:
            fs = feat_r[sid]
            _, _, med = dtw_simple(fi, fs, metric="l2")
            d = float(np.mean(med) if med else np.inf)
            if d < best_d:
                best_d = d
                best_sid = sid
        if best_sid is not None:
            clusters[best_sid].append(i)

    templates: List[np.ndarray] = []
    final_seeds: List[str] = []
    for sid in seed_ids:
        member_ids = clusters.get(sid) or [sid]
        seqs = [feat_r[m] for m in member_ids]
        center = dba_barycenter(
            seqs,
            n_iter=n_iter,
            init_center=feat_r[sid],
            show_progress=show_progress,
            progress_desc=f"{progress_desc} seed {sid}",
        )
        templates.append(center)
        final_seeds.append(sid)
    return templates, final_seeds
