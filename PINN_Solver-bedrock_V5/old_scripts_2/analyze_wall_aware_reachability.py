import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree


def load_mesh(path: str) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Could not load a trimesh from {path}")
    mesh = mesh.copy()
    mesh.merge_vertices()
    return mesh


def load_port_centers(pred_npz: Path, fallback_radius: float) -> tuple[np.ndarray, np.ndarray, float]:
    with np.load(pred_npz, allow_pickle=False) as data:
        if "inlet_center_norm" in data and "outlet_center_norm" in data:
            inlet = np.asarray(data["inlet_center_norm"], dtype=np.float64).reshape(3)
            outlet = np.asarray(data["outlet_center_norm"], dtype=np.float64).reshape(3)
            return inlet, outlet, fallback_radius

    sidecar = pred_npz.with_suffix(".json")
    if sidecar.exists():
        with sidecar.open("r", encoding="utf-8") as file:
            meta = json.load(file)
        inlet = np.asarray(meta["inlet"]["norm_center"], dtype=np.float64)
        outlet = np.asarray(meta["outlet"]["norm_center"], dtype=np.float64)
        return inlet, outlet, fallback_radius

    raise KeyError(
        f"{pred_npz} does not contain inlet/outlet centers and no sidecar JSON was found."
    )


def segment_inside_mask(mesh: trimesh.Trimesh, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    checks = np.vstack(
        [
            starts * 0.75 + ends * 0.25,
            starts * 0.50 + ends * 0.50,
            starts * 0.25 + ends * 0.75,
        ]
    )
    inside = mesh.contains(checks).reshape(3, -1)
    if inside.dtype != bool:
        inside = np.asarray(inside, dtype=bool)
    return inside.all(axis=0)


def build_wall_aware_graph(
    points: np.ndarray,
    mesh: trimesh.Trimesh,
    k: int,
    chunk_size: int,
) -> tuple[coo_matrix, float]:
    tree = cKDTree(points)
    dist, ind = tree.query(points, k=k + 1, workers=-1)
    rows = np.repeat(np.arange(points.shape[0]), k)
    cols = ind[:, 1:].reshape(-1)
    weights = dist[:, 1:].reshape(-1)

    upper = rows < cols
    rows = rows[upper]
    cols = cols[upper]
    weights = weights[upper]

    keep = np.zeros(rows.shape[0], dtype=bool)
    t0 = time.time()
    for start in range(0, rows.shape[0], chunk_size):
        end = min(start + chunk_size, rows.shape[0])
        keep[start:end] = segment_inside_mask(mesh, points[rows[start:end]], points[cols[start:end]])
        print(
            "[graph] "
            f"checked={end}/{rows.shape[0]} kept={int(keep[:end].sum())} "
            f"elapsed_s={time.time() - t0:.1f}",
            flush=True,
        )

    rows = rows[keep]
    cols = cols[keep]
    weights = weights[keep]
    graph = coo_matrix(
        (np.r_[weights, weights], (np.r_[rows, cols], np.r_[cols, rows])),
        shape=(points.shape[0], points.shape[0]),
    )
    return graph, float(keep.mean()) if keep.shape[0] else 0.0


def write_x_summary(path: Path, xyz: np.ndarray, reachable: np.ndarray, distance: np.ndarray, speed: np.ndarray | None) -> None:
    bins = np.linspace(float(xyz[:, 0].min()), float(xyz[:, 0].max()), 81)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["x_center", "n", "reachable", "distance_median", "distance_p95", "speed_mean"])
        for start, end in zip(bins[:-1], bins[1:]):
            mask = (xyz[:, 0] >= start) & (xyz[:, 0] < end)
            if int(mask.sum()) == 0:
                continue
            finite = np.isfinite(distance[mask])
            dist_vals = distance[mask][finite]
            speed_mean = float(np.mean(speed[mask])) if speed is not None else np.nan
            writer.writerow(
                [
                    0.5 * (start + end),
                    int(mask.sum()),
                    int(np.sum(reachable[mask])),
                    float(np.median(dist_vals)) if dist_vals.size else np.inf,
                    float(np.quantile(dist_vals, 0.95)) if dist_vals.size else np.inf,
                    speed_mean,
                ]
            )


def plot_distance(path: Path, xyz: np.ndarray, distance: np.ndarray, reachable: np.ndarray) -> None:
    finite = np.isfinite(distance)
    values = np.where(finite, distance, np.nan)
    if xyz.shape[0] > 70000:
        rng = np.random.default_rng(1234)
        idx = rng.choice(xyz.shape[0], size=70000, replace=False)
    else:
        idx = np.arange(xyz.shape[0])

    fig, ax = plt.subplots(figsize=(10, 7))
    sc = ax.scatter(
        xyz[idx, 0],
        xyz[idx, 1],
        c=values[idx],
        s=1.0,
        cmap="viridis",
        linewidths=0,
    )
    if np.any(~reachable[idx]):
        ax.scatter(xyz[idx][~reachable[idx], 0], xyz[idx][~reachable[idx], 1], s=2.0, color="red", linewidths=0)
    ax.set_aspect("equal", "box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Wall-aware geodesic distance from inlet-near interior points")
    fig.colorbar(sc, ax=ax, label="graph distance")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze inlet reachability using a kNN graph whose edges must remain inside the STL."
    )
    parser.add_argument("--prediction", required=True, help="PINN prediction NPZ containing xyz_raw, xyz_norm, and point_type.")
    parser.add_argument("--stl", required=True, help="Watertight STL used to generate the samples.")
    parser.add_argument("--output-dir", default=None, help="Directory for reachability outputs.")
    parser.add_argument("--k", type=int, default=20, help="Number of nearest neighbors per point before wall filtering.")
    parser.add_argument("--port-radius-norm", type=float, default=0.18, help="Interior seed radius around inlet/outlet centers in normalized coordinates.")
    parser.add_argument("--chunk-size", type=int, default=200000, help="Segment checks per chunk.")
    args = parser.parse_args()

    pred_path = Path(args.prediction).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else pred_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh = load_mesh(str(Path(args.stl).expanduser().resolve()))
    if not mesh.is_watertight:
        raise RuntimeError("Wall-aware reachability needs a watertight STL.")

    with np.load(pred_path, allow_pickle=False) as data:
        xyz = np.asarray(data["xyz_raw"], dtype=np.float64)
        xyz_norm = np.asarray(data["xyz_norm"], dtype=np.float64)
        point_type = np.asarray(data["point_type"], dtype=np.int32).reshape(-1)
        speed = np.asarray(data["speed_uvw"], dtype=np.float64).reshape(-1) if "speed_uvw" in data else None

    inside_mask = point_type == 2
    inside_xyz = xyz[inside_mask]
    inside_norm = xyz_norm[inside_mask]
    inside_speed = speed[inside_mask] if speed is not None else None

    inlet_center, outlet_center, radius = load_port_centers(pred_path, args.port_radius_norm)
    inlet_dist = np.linalg.norm(inside_norm - inlet_center.reshape(1, 3), axis=1)
    outlet_dist = np.linalg.norm(inside_norm - outlet_center.reshape(1, 3), axis=1)
    inlet_seeds = np.flatnonzero(inlet_dist <= radius)
    outlet_near = np.flatnonzero(outlet_dist <= radius)
    if inlet_seeds.size == 0:
        raise RuntimeError("No interior points found near inlet. Increase --port-radius-norm.")

    graph, edge_keep_fraction = build_wall_aware_graph(
        inside_xyz,
        mesh,
        k=int(args.k),
        chunk_size=int(args.chunk_size),
    )
    graph = graph.tocsr()
    n_components, labels = connected_components(graph, directed=False)
    seed_components = np.unique(labels[inlet_seeds])
    reachable = np.isin(labels, seed_components)
    distance = dijkstra(graph, directed=False, indices=inlet_seeds, min_only=True)

    summary = {
        "prediction": str(pred_path),
        "stl": str(Path(args.stl).expanduser().resolve()),
        "inside_points": int(inside_xyz.shape[0]),
        "k": int(args.k),
        "edge_keep_fraction": edge_keep_fraction,
        "components": int(n_components),
        "component_sizes_top10": np.sort(np.bincount(labels))[-10:][::-1].astype(int).tolist(),
        "inlet_seed_count": int(inlet_seeds.size),
        "outlet_near_count": int(outlet_near.size),
        "reachable_count": int(reachable.sum()),
        "outlet_near_reachable_count": int(np.sum(reachable[outlet_near])),
        "finite_distance_count": int(np.isfinite(distance).sum()),
        "max_finite_distance": float(np.max(distance[np.isfinite(distance)])),
    }

    npz_out = out_dir / "wall_aware_reachability.npz"
    np.savez_compressed(
        npz_out,
        inside_xyz=inside_xyz.astype(np.float32),
        labels=labels.astype(np.int32),
        reachable=reachable,
        geodesic_distance=distance.astype(np.float32),
        speed=inside_speed.astype(np.float32) if inside_speed is not None else np.zeros((0,), dtype=np.float32),
    )
    with (out_dir / "wall_aware_reachability_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    write_x_summary(out_dir / "wall_aware_reachability_x_summary.csv", inside_xyz, reachable, distance, inside_speed)
    plot_distance(out_dir / "wall_aware_geodesic_xy.png", inside_xyz, distance, reachable)

    print(json.dumps(summary, indent=2), flush=True)
    print(f"[write] {npz_out}", flush=True)


if __name__ == "__main__":
    main()
