#!/usr/bin/env python3
"""Audit whether enriched STAR-CCM features distinguish different geometries.

The unified enriched datasets intentionally contain `source_id` so we can test
whether the model inputs themselves are geometry-discriminative. This script
does not include `source_id` in the nearest-neighbor search by default; if rows
from different sources are very close in feature space but have different labels,
the current feature set is ambiguous for generic multi-geometry training.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


DEFAULT_FEATURES = (
    "x",
    "y",
    "z",
    "distance_to_inlet",
    "distance_to_outlet",
    "distance_to_wall",
    "axial_inlet_to_outlet",
    "radial_to_inlet_outlet_axis",
    "signed_distance_proxy",
    "wall_proximity",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("unified_npz", nargs="+", help="Unified enriched NPZ files to audit.")
    parser.add_argument("--max-rows", type=int, default=250000, help="Maximum rows sampled across all files. <=0 uses all.")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--feature-subset",
        nargs="*",
        default=None,
        help="Feature names to audit. Defaults to all enriched features except any id-like fields.",
    )
    parser.add_argument(
        "--query-neighbors",
        type=int,
        default=16,
        help="Nearest neighbors searched per point before selecting the closest different-source neighbor.",
    )
    parser.add_argument("--out-csv", default="", help="Optional CSV path for per-source-pair summary rows.")
    return parser.parse_args()


def load_unified(paths: list[str]) -> dict[str, np.ndarray]:
    features = []
    raw_features = []
    labels = []
    raw_labels = []
    masks = []
    sources = []
    feature_names: list[str] | None = None
    source_offset = 0
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        with np.load(path, allow_pickle=False) as data:
            x = np.asarray(data["enriched_features"], dtype=np.float32)
            y = np.asarray(data["labels"], dtype=np.float32)
            mask = np.asarray(data["label_mask"], dtype=bool)
            raw_x = np.asarray(data.get("raw_features", x), dtype=np.float32)
            raw_y = np.asarray(data.get("raw_labels", y), dtype=np.float32)
            src = np.asarray(data.get("source_id", np.zeros((x.shape[0],), dtype=np.int32)), dtype=np.int32)
            src = src + source_offset
            source_offset = int(src.max()) + 1 if src.size else source_offset
            if feature_names is None:
                if "feature_names" in data:
                    feature_names = [str(v) for v in data["feature_names"].tolist()]
                else:
                    feature_names = list(DEFAULT_FEATURES[: x.shape[1]])
        features.append(x)
        raw_features.append(raw_x)
        labels.append(y)
        raw_labels.append(raw_y)
        masks.append(mask)
        sources.append(src)
    return {
        "features": np.concatenate(features, axis=0),
        "raw_features": np.concatenate(raw_features, axis=0),
        "labels": np.concatenate(labels, axis=0),
        "raw_labels": np.concatenate(raw_labels, axis=0),
        "label_mask": np.concatenate(masks, axis=0),
        "source_id": np.concatenate(sources, axis=0),
        "feature_names": np.asarray(feature_names or list(DEFAULT_FEATURES), dtype=object),
    }


def select_rows(n: int, max_rows: int, seed: int) -> np.ndarray:
    if max_rows <= 0 or n <= max_rows:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=int(max_rows), replace=False))


def feature_indices(feature_names: list[str], requested: list[str] | None) -> list[int]:
    if requested is None:
        return [i for i, name in enumerate(feature_names) if "id" not in name.lower()]
    lookup = {name: i for i, name in enumerate(feature_names)}
    missing = [name for name in requested if name not in lookup]
    if missing:
        raise KeyError(f"Unknown feature names {missing}; available={feature_names}")
    return [lookup[name] for name in requested]


def nearest_different_source(
    x: np.ndarray,
    source_id: np.ndarray,
    query_neighbors: int,
) -> tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(x)
    k = min(max(2, int(query_neighbors)), x.shape[0])
    distances, indices = tree.query(x, k=k, workers=-1)
    if distances.ndim == 1:
        distances = distances[:, None]
        indices = indices[:, None]
    best_dist = np.full((x.shape[0],), np.nan, dtype=np.float32)
    best_idx = np.full((x.shape[0],), -1, dtype=np.int64)
    for col in range(1, indices.shape[1]):
        candidate = indices[:, col]
        is_other = source_id[candidate] != source_id
        needs = best_idx < 0
        take = needs & is_other
        best_dist[take] = distances[take, col].astype(np.float32)
        best_idx[take] = candidate[take]
    missing = best_idx < 0
    if np.any(missing):
        # Rare fallback when the local neighbor list was dominated by same-source rows.
        unique_sources = np.unique(source_id)
        for src in unique_sources:
            query_mask = missing & (source_id == src)
            ref_mask = source_id != src
            if not np.any(query_mask) or not np.any(ref_mask):
                continue
            ref_tree = cKDTree(x[ref_mask])
            d, j = ref_tree.query(x[query_mask], k=1, workers=-1)
            ref_indices = np.flatnonzero(ref_mask)
            best_dist[query_mask] = d.astype(np.float32)
            best_idx[query_mask] = ref_indices[j]
    return best_dist, best_idx


def pair_summary(
    source_id: np.ndarray,
    nn_index: np.ndarray,
    nn_distance: np.ndarray,
    label_delta: np.ndarray,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    valid = nn_index >= 0
    pairs = np.stack([source_id[valid], source_id[nn_index[valid]]], axis=1)
    pair_keys = np.unique(pairs, axis=0)
    for src_a, src_b in pair_keys:
        mask = valid & (source_id == src_a) & (source_id[nn_index] == src_b)
        if not np.any(mask):
            continue
        d = nn_distance[mask]
        ld = label_delta[mask]
        rows.append(
            {
                "source_a": int(src_a),
                "source_b": int(src_b),
                "count": int(mask.sum()),
                "feature_dist_p05": float(np.nanpercentile(d, 5)),
                "feature_dist_p50": float(np.nanpercentile(d, 50)),
                "feature_dist_p95": float(np.nanpercentile(d, 95)),
                "label_delta_p50": float(np.nanpercentile(ld, 50)),
                "label_delta_p95": float(np.nanpercentile(ld, 95)),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    data = load_unified(args.unified_npz)
    idx = select_rows(data["features"].shape[0], args.max_rows, args.seed)
    feature_names = [str(v) for v in data["feature_names"].tolist()]
    cols = feature_indices(feature_names, args.feature_subset)
    x = data["features"][idx][:, cols].astype(np.float32)
    source_id = data["source_id"][idx]
    raw_labels = data["raw_labels"][idx]
    label_mask = data["label_mask"][idx]

    finite = np.isfinite(x).all(axis=1)
    finite &= np.isfinite(raw_labels).all(axis=1)
    x = x[finite]
    source_id = source_id[finite]
    raw_labels = raw_labels[finite]
    label_mask = label_mask[finite]

    nn_distance, nn_index = nearest_different_source(x, source_id, args.query_neighbors)
    valid = nn_index >= 0
    both_labeled = valid & label_mask & label_mask[nn_index]
    label_delta = np.full((x.shape[0],), np.nan, dtype=np.float32)
    label_delta[both_labeled] = np.linalg.norm(raw_labels[both_labeled] - raw_labels[nn_index[both_labeled]], axis=1)

    print("[audit] rows=", x.shape[0], "sources=", np.unique(source_id).size)
    print("[audit] features=", [feature_names[i] for i in cols])
    for q in [1, 5, 50, 95, 99]:
        print(f"[audit] nearest_other_source_feature_dist_p{q:02d}={np.nanpercentile(nn_distance[valid], q):.6g}")
    if np.any(both_labeled):
        for q in [50, 90, 95, 99]:
            print(f"[audit] labeled_pair_raw_uvwp_delta_p{q:02d}={np.nanpercentile(label_delta[both_labeled], q):.6g}")
        close_cutoff = np.nanpercentile(nn_distance[valid], 5)
        close_conflict = both_labeled & (nn_distance <= close_cutoff)
        if np.any(close_conflict):
            print(
                "[audit] close_pair_label_delta "
                f"cutoff={close_cutoff:.6g} p50={np.nanpercentile(label_delta[close_conflict], 50):.6g} "
                f"p95={np.nanpercentile(label_delta[close_conflict], 95):.6g} n={int(close_conflict.sum())}"
            )
    else:
        print("[audit] no cross-source neighbor pairs with labels on both rows")

    rows = pair_summary(source_id, nn_index, nn_distance, label_delta)
    rows = sorted(rows, key=lambda r: (r["feature_dist_p50"], -r["label_delta_p95"]))
    print("[audit] closest source-pair summaries:")
    for row in rows[:20]:
        print(
            "[audit] "
            f"{row['source_a']}->{row['source_b']} n={row['count']} "
            f"dist_p50={row['feature_dist_p50']:.6g} label_delta_p95={row['label_delta_p95']:.6g}"
        )

    if args.out_csv:
        out = Path(args.out_csv).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()) if rows else ["source_a", "source_b"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"[audit] wrote {out}")


if __name__ == "__main__":
    main()
