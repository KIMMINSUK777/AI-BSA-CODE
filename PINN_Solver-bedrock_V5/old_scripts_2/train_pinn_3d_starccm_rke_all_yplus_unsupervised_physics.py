#!/usr/bin/env python3
"""
Pure unsupervised 3D PINN for the STAR-CCM-informed RKE/all-y+ residual.

This trainer starts from random weights and does not read STAR-CCM field labels.
It uses interior governing-equation residuals plus boundary/operating constraints
to avoid the trivial zero-flow solution:
  * inlet velocity and inlet flux,
  * outlet pressure,
  * wall no-slip,
  * global inlet/outlet flux balance,
  * optional inlet temperature and turbulence targets.

For watertight STL/STEP geometry, inlet/outlet/wall samples are inferred from
surface coordinate bands. For NPZ geometry, provide inside plus boundary arrays.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.spatial import cKDTree

try:
    import plotly.graph_objects as go

    PLOTLY_OK = True
except Exception:
    go = None
    PLOTLY_OK = False

try:
    import trimesh

    TRIMESH_OK = True
except Exception:
    trimesh = None
    TRIMESH_OK = False


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_pinn_3d_starccm_rke_all_yplus_supervised_physics import (  # noqa: E402
    DEFAULT_CONFIG,
    OUTPUT_NAMES,
    FourierFeatureMLP,
    MLP,
    StarCCMPhysicsConfig,
    arg_or_cfg,
    cfg_select,
    decode_starccm_output,
    load_starccm_physics_config,
    make_loader,
    physics_residual,
    repeat_loader,
    write_loss_csv,
)


DEFAULT_OUTPUT_DIR = "/home/parsa/projects/physicsnemo-sym/outputs/train_3d_starccm_rke_all_yplus_unsupervised_physics"
AXIS_INDEX = {"x": 0, "y": 1, "z": 2}
_SAMPLING_MESH = None
_SAMPLING_BOUNDS = None


@dataclass
class UnsupervisedGeometry:
    xyz_raw: np.ndarray
    xyz_norm: np.ndarray
    wall_raw: np.ndarray
    wall_norm: np.ndarray
    inlet_raw: np.ndarray
    inlet_norm: np.ndarray
    inlet_normals: np.ndarray
    outlet_raw: np.ndarray
    outlet_norm: np.ndarray
    outlet_normals: np.ndarray
    normalization_min: np.ndarray
    normalization_range: np.ndarray
    geometry_bounds: np.ndarray
    inlet_area: float
    outlet_area: float
    inlet_flow_direction: np.ndarray
    source: str


@dataclass
class ClusterCurriculum:
    physics_points: list[np.ndarray]
    wall_points: list[np.ndarray]
    steps_per_cluster: int
    mode: str
    after: str
    source: str

    @property
    def num_clusters(self) -> int:
        return len(self.physics_points)

    def active_cluster(self, step_idx: int) -> int | None:
        phase = (int(step_idx) - 1) // int(max(self.steps_per_cluster, 1))
        if phase < self.num_clusters:
            return int(phase)
        if self.after == "last":
            return self.num_clusters - 1
        if self.after == "cycle":
            return int(phase % self.num_clusters)
        return None


def load_config(path: str | None):
    if not path:
        return None
    cfg_path = Path(path).expanduser()
    if not cfg_path.exists():
        return None
    cfg = OmegaConf.load(cfg_path)
    merged = OmegaConf.create({})
    for item in cfg.get("defaults", []):
        if isinstance(item, str) and item not in {"_self_"}:
            default_path = cfg_path.parent / f"{item}.yaml"
            if default_path.exists():
                merged = OmegaConf.merge(merged, OmegaConf.load(default_path))
    return OmegaConf.merge(merged, cfg)


def unit_vector(values: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    vec = np.asarray(values, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm > 1.0e-12:
        return (vec / norm).astype(np.float32)
    if fallback is not None:
        return unit_vector(fallback)
    out = np.zeros_like(vec, dtype=np.float32)
    out[0] = 1.0
    return out


def cfg_vector(cfg, key: str, default) -> np.ndarray:
    value = cfg_select(cfg, key, default)
    if value is None:
        return np.asarray(default, dtype=np.float32)
    return np.asarray(list(value), dtype=np.float32)


def arg_or_cfg_nonnull(value, cfg, key: str, default):
    selected = cfg_select(cfg, key, default) if value is None else value
    return default if selected is None else selected


def _load_mesh(path: Path):
    if not TRIMESH_OK:
        raise ImportError("Loading STL/mesh geometry requires trimesh.")
    mesh = trimesh.load_mesh(str(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Could not load a triangular mesh from {path}")
    mesh = mesh.copy()
    mesh.merge_vertices()
    return mesh


def _load_step_as_mesh(path: Path, tolerance: float):
    if not TRIMESH_OK:
        raise ImportError("STEP tessellation requires trimesh.")
    try:
        import cadquery as cq
    except Exception as exc:
        raise ImportError("Loading STEP files requires cadquery, or convert the STEP to STL/NPZ first.") from exc

    shape = cq.importers.importStep(str(path))
    vertices, faces = shape.val().tessellate(float(tolerance))
    verts = np.asarray([[v.x, v.y, v.z] for v in vertices], dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=verts, faces=tris, process=False)
    mesh.merge_vertices()
    return mesh


def compute_normalization_from_points(xyz_raw: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    bbox_min = xyz_raw.min(axis=0).astype(np.float32)
    bbox_max = xyz_raw.max(axis=0).astype(np.float32)
    extents = np.maximum(bbox_max - bbox_min, 1.0e-12).astype(np.float32)
    if mode == "axis":
        return bbox_min, extents
    if mode == "isotropic":
        center = 0.5 * (bbox_min + bbox_max)
        scale = float(max(np.max(extents), 1.0e-12))
        return (center - 0.5 * scale).astype(np.float32), np.full(3, scale, dtype=np.float32)
    raise ValueError("--normalization must be 'axis' or 'isotropic'")


def normalize_points(xyz_raw: np.ndarray, norm_min: np.ndarray, norm_range: np.ndarray) -> np.ndarray:
    return ((xyz_raw - norm_min.reshape(1, 3)) / np.maximum(norm_range.reshape(1, 3), 1.0e-12)).astype(np.float32)


def _init_sampling_worker(mesh, bounds: np.ndarray) -> None:
    global _SAMPLING_MESH, _SAMPLING_BOUNDS
    _SAMPLING_MESH = mesh
    _SAMPLING_BOUNDS = bounds


def _sample_interior_candidates(task: tuple[int, int]) -> np.ndarray:
    task_seed, candidates_n = task
    if _SAMPLING_MESH is None or _SAMPLING_BOUNDS is None:
        raise RuntimeError("Sampling worker was not initialized.")
    rng = np.random.default_rng(int(task_seed))
    candidates = rng.uniform(_SAMPLING_BOUNDS[0], _SAMPLING_BOUNDS[1], size=(int(candidates_n), 3)).astype(np.float32)
    mask = _SAMPLING_MESH.contains(candidates)
    return candidates[mask].astype(np.float32)


def sample_mesh_interior(mesh, n: int, seed: int, chunk_size: int, sampling_workers: int) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    if not bool(mesh.is_watertight):
        raise RuntimeError(
            "Interior physics sampling requires a watertight STL/STEP mesh. "
            "Use a watertight geometry or provide --geometry-npz with interior and boundary samples."
        )
    bounds = np.asarray(mesh.bounds, dtype=np.float32)
    accepted: list[np.ndarray] = []
    total = 0
    round_idx = 0
    workers = max(1, int(sampling_workers))
    if workers == 1:
        _init_sampling_worker(mesh, bounds)
        while total < n:
            remaining = n - total
            candidates_n = max(int(chunk_size), remaining * 3)
            pts = _sample_interior_candidates((int(seed) + round_idx, candidates_n))[:remaining]
            round_idx += 1
            if pts.shape[0] == 0:
                continue
            accepted.append(pts)
            total += int(pts.shape[0])
            print(f"[geometry] sampled interior {total}/{n} workers=1", flush=True)
    else:
        context_name = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        ctx = mp.get_context(context_name)
        with ctx.Pool(processes=workers, initializer=_init_sampling_worker, initargs=(mesh, bounds)) as pool:
            while total < n:
                remaining = n - total
                candidates_n = max(int(chunk_size), remaining * 3)
                per_worker = int(np.ceil(float(candidates_n) / float(workers)))
                tasks = [(int(seed) + round_idx * workers + i, per_worker) for i in range(workers)]
                pieces = [part for part in pool.map(_sample_interior_candidates, tasks) if part.shape[0] > 0]
                round_idx += 1
                if not pieces:
                    continue
                pts = np.vstack(pieces).astype(np.float32)[:remaining]
                accepted.append(pts)
                total += int(pts.shape[0])
                print(f"[geometry] sampled interior {total}/{n} workers={workers}", flush=True)
    return np.vstack(accepted).astype(np.float32)


def sample_mesh_surface(mesh, n: int, seed: int) -> tuple[np.ndarray, np.ndarray, float]:
    rng_state = np.random.get_state()
    np.random.seed(int(seed))
    try:
        points, face_ids = trimesh.sample.sample_surface(mesh, int(n))
    finally:
        np.random.set_state(rng_state)
    normals = np.asarray(mesh.face_normals[face_ids], dtype=np.float32)
    area_per_sample = float(mesh.area) / float(max(int(n), 1))
    return points.astype(np.float32), normals.astype(np.float32), area_per_sample


def choose_points(
    points: np.ndarray,
    normals: np.ndarray,
    mask: np.ndarray,
    n: int,
    seed: int,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    idx = np.flatnonzero(mask)
    if idx.shape[0] == 0:
        raise ValueError(f"No {name} surface samples were found. Increase port_band_fraction or check port_axis.")
    rng = np.random.default_rng(seed)
    if idx.shape[0] > n > 0:
        idx = rng.choice(idx, size=int(n), replace=False)
    print(f"[geometry] {name} samples={idx.shape[0]}", flush=True)
    return points[idx].astype(np.float32), normals[idx].astype(np.float32)


def classify_surface_bands(
    surface: np.ndarray,
    normals: np.ndarray,
    mesh_bounds: np.ndarray,
    axis: str,
    inlet_position: str,
    outlet_position: str,
    band_fraction: float,
    n_wall: int,
    n_inlet: int,
    n_outlet: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    ax = AXIS_INDEX[str(axis).lower()]
    lo = float(mesh_bounds[0, ax])
    hi = float(mesh_bounds[1, ax])
    band = max(float(hi - lo) * float(band_fraction), 1.0e-12)

    def position_mask(position: str) -> np.ndarray:
        if str(position).lower() == "min":
            return surface[:, ax] <= lo + band
        if str(position).lower() == "max":
            return surface[:, ax] >= hi - band
        raise ValueError("port positions must be 'min' or 'max'")

    inlet_mask = position_mask(inlet_position)
    outlet_mask = position_mask(outlet_position)
    wall_mask = ~(inlet_mask | outlet_mask)
    inlet, inlet_n = choose_points(surface, normals, inlet_mask, n_inlet, seed + 11, "inlet")
    outlet, outlet_n = choose_points(surface, normals, outlet_mask, n_outlet, seed + 13, "outlet")
    wall, wall_n = choose_points(surface, normals, wall_mask, n_wall, seed + 17, "wall")
    return wall, wall_n, inlet, inlet_n, outlet, outlet_n, int(np.sum(inlet_mask)), int(np.sum(outlet_mask))


def load_geometry_samples(
    geometry_npz: str | None,
    stl: str | None,
    step: str | None,
    normalization: str,
    n_inside: int,
    n_wall: int,
    n_inlet: int,
    n_outlet: int,
    max_points: int,
    seed: int,
    interior_chunk_size: int,
    sampling_workers: int,
    step_tessellation_tolerance: float,
    port_axis: str,
    inlet_position: str,
    outlet_position: str,
    port_band_fraction: float,
    surface_oversample: int,
    inlet_velocity_direction: np.ndarray | None,
) -> UnsupervisedGeometry:
    supplied = [bool(geometry_npz), bool(stl), bool(step)]
    if sum(supplied) != 1:
        raise ValueError("Provide exactly one of --geometry-npz, --stl, or --step.")

    if geometry_npz:
        path = Path(geometry_npz).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Geometry NPZ not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            if "inside_norm" in data:
                xyz_norm = np.asarray(data["inside_norm"], dtype=np.float32)
                xyz_raw = np.asarray(data["inside_raw"], dtype=np.float32) if "inside_raw" in data else xyz_norm.copy()
            elif "xyz_norm" in data:
                xyz_norm = np.asarray(data["xyz_norm"], dtype=np.float32)
                xyz_raw = np.asarray(data["xyz_raw"], dtype=np.float32) if "xyz_raw" in data else xyz_norm.copy()
            else:
                raise KeyError(f"{path} must contain inside_norm/inside_raw or xyz_norm/xyz_raw.")
            required = ["wall_raw", "inlet_raw", "outlet_raw"]
            missing = [name for name in required if name not in data]
            if missing:
                raise KeyError(f"{path} is missing boundary arrays needed for unsupervised training: {missing}")
            norm_min = np.asarray(data["normalization_min"], dtype=np.float32).reshape(3)
            norm_range = np.asarray(data["normalization_range"], dtype=np.float32).reshape(3)
            wall_raw = np.asarray(data["wall_raw"], dtype=np.float32)
            inlet_raw = np.asarray(data["inlet_raw"], dtype=np.float32)
            outlet_raw = np.asarray(data["outlet_raw"], dtype=np.float32)
            wall_norm = np.asarray(data["wall_norm"], dtype=np.float32) if "wall_norm" in data else normalize_points(wall_raw, norm_min, norm_range)
            inlet_norm = np.asarray(data["inlet_norm"], dtype=np.float32) if "inlet_norm" in data else normalize_points(inlet_raw, norm_min, norm_range)
            outlet_norm = np.asarray(data["outlet_norm"], dtype=np.float32) if "outlet_norm" in data else normalize_points(outlet_raw, norm_min, norm_range)
            inlet_normals = np.asarray(data["inlet_normals"], dtype=np.float32) if "inlet_normals" in data else np.tile([-1.0, 0.0, 0.0], (len(inlet_raw), 1)).astype(np.float32)
            outlet_normals = np.asarray(data["outlet_normals"], dtype=np.float32) if "outlet_normals" in data else np.tile([1.0, 0.0, 0.0], (len(outlet_raw), 1)).astype(np.float32)
            inlet_area = float(np.asarray(data["inlet_area"]).reshape(-1)[0]) if "inlet_area" in data else 1.0
            outlet_area = float(np.asarray(data["outlet_area"]).reshape(-1)[0]) if "outlet_area" in data else inlet_area
        source = str(path)
    else:
        path = Path(stl or step).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Geometry file not found: {path}")
        mesh = _load_mesh(path) if stl else _load_step_as_mesh(path, step_tessellation_tolerance)
        xyz_raw = sample_mesh_interior(
            mesh,
            n=int(n_inside),
            seed=seed,
            chunk_size=interior_chunk_size,
            sampling_workers=sampling_workers,
        )
        norm_min, norm_range = compute_normalization_from_points(np.asarray(mesh.vertices, dtype=np.float32), normalization)
        xyz_norm = normalize_points(xyz_raw, norm_min, norm_range)
        surface_n = int(max(surface_oversample * (n_wall + n_inlet + n_outlet), n_wall + n_inlet + n_outlet, 1000))
        surface, surface_normals, area_per_sample = sample_mesh_surface(mesh, surface_n, seed + 101)
        wall_raw, _, inlet_raw, inlet_normals, outlet_raw, outlet_normals, inlet_count, outlet_count = classify_surface_bands(
            surface,
            surface_normals,
            np.asarray(mesh.bounds, dtype=np.float32),
            port_axis,
            inlet_position,
            outlet_position,
            port_band_fraction,
            n_wall,
            n_inlet,
            n_outlet,
            seed,
        )
        wall_norm = normalize_points(wall_raw, norm_min, norm_range)
        inlet_norm = normalize_points(inlet_raw, norm_min, norm_range)
        outlet_norm = normalize_points(outlet_raw, norm_min, norm_range)
        inlet_area = max(float(inlet_count) * area_per_sample, 1.0e-12)
        outlet_area = max(float(outlet_count) * area_per_sample, 1.0e-12)
        source = str(path)

    finite = np.isfinite(xyz_norm).all(axis=1) & np.isfinite(xyz_raw).all(axis=1)
    xyz_norm = xyz_norm[finite]
    xyz_raw = xyz_raw[finite]
    if xyz_norm.shape[0] == 0:
        raise ValueError("No finite interior geometry samples were loaded.")
    if max_points > 0 and xyz_norm.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(xyz_norm.shape[0], size=int(max_points), replace=False)
        xyz_norm = xyz_norm[idx]
        xyz_raw = xyz_raw[idx]
        print(f"[geometry] sampled {max_points} interior points from loaded geometry", flush=True)

    mean_inlet_normal = unit_vector(np.mean(inlet_normals, axis=0), fallback=np.array([-1.0, 0.0, 0.0], dtype=np.float32))
    flow_direction = unit_vector(inlet_velocity_direction, fallback=-mean_inlet_normal) if inlet_velocity_direction is not None else -mean_inlet_normal
    geometry_bounds = np.asarray(
        [xyz_raw[:, 0].min(), xyz_raw[:, 0].max(), xyz_raw[:, 1].min(), xyz_raw[:, 1].max(), xyz_raw[:, 2].min(), xyz_raw[:, 2].max()],
        dtype=np.float32,
    )
    print(
        "[geometry] "
        f"source={source} inside={xyz_norm.shape[0]} wall={wall_norm.shape[0]} inlet={inlet_norm.shape[0]} "
        f"outlet={outlet_norm.shape[0]} inlet_area={inlet_area:.6g} outlet_area={outlet_area:.6g} "
        f"flow_direction={flow_direction.tolist()} norm_min={norm_min.tolist()} norm_range={norm_range.tolist()}",
        flush=True,
    )
    return UnsupervisedGeometry(
        xyz_raw=xyz_raw.astype(np.float32),
        xyz_norm=xyz_norm.astype(np.float32),
        wall_raw=wall_raw.astype(np.float32),
        wall_norm=wall_norm.astype(np.float32),
        inlet_raw=inlet_raw.astype(np.float32),
        inlet_norm=inlet_norm.astype(np.float32),
        inlet_normals=inlet_normals.astype(np.float32),
        outlet_raw=outlet_raw.astype(np.float32),
        outlet_norm=outlet_norm.astype(np.float32),
        outlet_normals=outlet_normals.astype(np.float32),
        normalization_min=norm_min.astype(np.float32),
        normalization_range=norm_range.astype(np.float32),
        geometry_bounds=geometry_bounds,
        inlet_area=float(inlet_area),
        outlet_area=float(outlet_area),
        inlet_flow_direction=flow_direction.astype(np.float32),
        source=source,
    )


def infer_cluster_npz_path(source_geometry: str, num_clusters: int) -> Path | None:
    source = Path(source_geometry).expanduser().resolve()
    candidate = source.with_name(f"{source.stem}_xy_geodesic_k{int(num_clusters)}.npz")
    return candidate if candidate.exists() else None


def _cluster_face_centroids(data) -> np.ndarray:
    if "face_centroids" in data:
        return np.asarray(data["face_centroids"], dtype=np.float32)
    vertices = np.asarray(data["vertices"], dtype=np.float32)
    faces = np.asarray(data["faces"], dtype=np.int64)
    return vertices[faces].mean(axis=1).astype(np.float32)


def _indices_by_cluster(
    points_raw: np.ndarray,
    face_centroids: np.ndarray,
    face_cluster_id: np.ndarray,
    num_clusters: int,
    name: str,
) -> list[np.ndarray]:
    tree = cKDTree(np.asarray(face_centroids, dtype=np.float32))
    _, nearest_face = tree.query(np.asarray(points_raw, dtype=np.float32), k=1)
    point_cluster = np.asarray(face_cluster_id, dtype=np.int32).reshape(-1)[np.asarray(nearest_face, dtype=np.int64)]
    indices: list[np.ndarray] = []
    for cluster_idx in range(int(num_clusters)):
        idx = np.flatnonzero(point_cluster == cluster_idx).astype(np.int64)
        if idx.size == 0:
            raise ValueError(f"Cluster {cluster_idx} has no assigned {name} samples.")
        indices.append(idx)
    return indices


def build_cluster_curriculum(
    data: UnsupervisedGeometry,
    cluster_npz: str | None,
    num_clusters: int,
    steps_per_cluster: int,
    mode: str,
    after: str,
) -> ClusterCurriculum | None:
    if int(steps_per_cluster) <= 0:
        return None
    mode = str(mode).lower()
    after = str(after).lower()
    if mode not in {"exact", "cumulative"}:
        raise ValueError("--cluster-mode must be 'exact' or 'cumulative'")
    if after not in {"all", "last", "cycle"}:
        raise ValueError("--cluster-after must be 'all', 'last', or 'cycle'")
    cluster_path = Path(cluster_npz).expanduser().resolve() if cluster_npz else infer_cluster_npz_path(data.source, num_clusters)
    if cluster_path is None:
        print("[cluster] curriculum disabled: no cluster NPZ provided or inferred", flush=True)
        return None
    if not cluster_path.exists():
        raise FileNotFoundError(f"Cluster NPZ not found: {cluster_path}")

    with np.load(cluster_path, allow_pickle=False) as payload:
        face_centroids = _cluster_face_centroids(payload)
        face_cluster_id = np.asarray(payload["face_cluster_id"], dtype=np.int32).reshape(-1)
    if face_centroids.shape[0] != face_cluster_id.shape[0]:
        raise ValueError(
            f"Cluster NPZ has face_centroids={face_centroids.shape[0]} but face_cluster_id={face_cluster_id.shape[0]}"
        )
    valid_clusters = face_cluster_id[face_cluster_id >= 0]
    if valid_clusters.size == 0:
        raise ValueError(f"Cluster NPZ has no valid face_cluster_id entries: {cluster_path}")
    available_clusters = int(np.max(valid_clusters)) + 1
    requested_clusters = int(num_clusters)
    if requested_clusters <= 0:
        requested_clusters = available_clusters
    if requested_clusters > available_clusters:
        raise ValueError(f"Requested {requested_clusters} clusters, but {cluster_path} only has {available_clusters}.")

    physics_idx = _indices_by_cluster(data.xyz_raw, face_centroids, face_cluster_id, requested_clusters, "interior")
    wall_idx = _indices_by_cluster(data.wall_raw, face_centroids, face_cluster_id, requested_clusters, "wall")
    if mode == "cumulative":
        physics_points = [data.xyz_norm[np.concatenate(physics_idx[: i + 1])] for i in range(requested_clusters)]
        wall_points = [data.wall_norm[np.concatenate(wall_idx[: i + 1])] for i in range(requested_clusters)]
    elif mode == "exact":
        physics_points = [data.xyz_norm[idx] for idx in physics_idx]
        wall_points = [data.wall_norm[idx] for idx in wall_idx]

    counts = [
        {
            "cluster": i + 1,
            "interior": int(physics_points[i].shape[0]),
            "wall": int(wall_points[i].shape[0]),
        }
        for i in range(requested_clusters)
    ]
    print(
        "[cluster] enabled "
        f"source={cluster_path} clusters={requested_clusters} steps_per_cluster={int(steps_per_cluster)} "
        f"mode={mode} after={after} counts={counts}",
        flush=True,
    )
    return ClusterCurriculum(
        physics_points=[points.astype(np.float32) for points in physics_points],
        wall_points=[points.astype(np.float32) for points in wall_points],
        steps_per_cluster=int(steps_per_cluster),
        mode=mode,
        after=after,
        source=str(cluster_path),
    )


def build_model(
    output_dim: int,
    hidden: int,
    layers: int,
    activation: str,
    fourier_features: int,
    fourier_max_frequency: float,
    device: torch.device,
) -> torch.nn.Module:
    if fourier_features > 0:
        return FourierFeatureMLP(
            3,
            output_dim,
            hidden=hidden,
            layers=layers,
            activation=activation,
            num_frequencies=fourier_features,
            max_frequency=fourier_max_frequency,
        ).to(device)
    return MLP(3, output_dim, hidden=hidden, layers=layers, activation=activation).to(device)


def final_linear_layer(model: torch.nn.Module) -> torch.nn.Linear:
    final = None
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            final = module
    if final is None:
        raise TypeError("Could not find a final torch.nn.Linear layer to initialize.")
    return final


def inverse_softplus(value: float) -> float:
    value = float(max(value, 1.0e-12))
    if value > 20.0:
        return value
    return float(np.log(np.expm1(value)))


def inverse_tanh(value: float) -> float:
    value = float(np.clip(value, -0.999999, 0.999999))
    return float(np.arctanh(value))


def initialize_output_bias(
    model: torch.nn.Module,
    uvwp_target: np.ndarray,
    label_mean: np.ndarray,
    label_scale: np.ndarray,
    physics_cfg: StarCCMPhysicsConfig,
    tke_scale: float,
    tdr_scale: float,
    temperature_scale: float,
    target_k: float | None = None,
    target_epsilon: float | None = None,
    target_temperature: float | None = None,
) -> np.ndarray:
    bias = np.zeros(len(OUTPUT_NAMES), dtype=np.float32)
    bias[:4] = ((uvwp_target.astype(np.float32) - label_mean.astype(np.float32)) / label_scale.astype(np.float32))[:4]

    k_physical = float(tke_scale if target_k is None else target_k)
    epsilon_physical = float(tdr_scale if target_epsilon is None else target_epsilon)
    temperature_physical = float(physics_cfg.inlet_temperature_k if target_temperature is None else target_temperature)
    bias[4] = inverse_softplus((k_physical - float(physics_cfg.tke_floor)) / float(max(tke_scale, 1.0e-12)))
    bias[5] = inverse_softplus((epsilon_physical - float(physics_cfg.tdr_floor)) / float(max(tdr_scale, 1.0e-12)))
    bias[6] = inverse_tanh((temperature_physical - float(physics_cfg.inlet_temperature_k)) / float(max(temperature_scale, 1.0e-12)))

    final = final_linear_layer(model)
    with torch.no_grad():
        final.bias.copy_(torch.as_tensor(bias, dtype=final.bias.dtype, device=final.bias.device))
    return bias


def decoded_uvwp(
    model: torch.nn.Module,
    coords: torch.Tensor,
    label_mean: torch.Tensor,
    label_scale: torch.Tensor,
    physics_cfg: StarCCMPhysicsConfig,
    tke_scale: float,
    tdr_scale: float,
    temperature_scale: float,
) -> dict[str, torch.Tensor]:
    return decode_starccm_output(
        model,
        coords,
        label_mean,
        label_scale,
        physics_cfg,
        tke_scale=tke_scale,
        tdr_scale=tdr_scale,
        temperature_scale=temperature_scale,
    )


def boundary_losses(
    model: torch.nn.Module,
    inlet_batch: tuple[torch.Tensor, torch.Tensor],
    outlet_batch: tuple[torch.Tensor, torch.Tensor],
    wall_coords: torch.Tensor,
    label_mean: torch.Tensor,
    label_scale: torch.Tensor,
    physics_cfg: StarCCMPhysicsConfig,
    tke_scale: float,
    tdr_scale: float,
    temperature_scale: float,
    inlet_speed: float,
    outlet_pressure: float,
    pressure_scale: float,
    inlet_area: float,
    outlet_area: float,
    inlet_flow_direction: torch.Tensor,
) -> dict[str, torch.Tensor]:
    inlet_coords, inlet_normals = inlet_batch
    outlet_coords, outlet_normals = outlet_batch
    eps = 1.0e-12
    u_scale = float(max(abs(inlet_speed), 1.0e-6))
    p_scale = float(max(abs(pressure_scale), 1.0))

    inlet = decoded_uvwp(model, inlet_coords, label_mean, label_scale, physics_cfg, tke_scale, tdr_scale, temperature_scale)
    outlet = decoded_uvwp(model, outlet_coords, label_mean, label_scale, physics_cfg, tke_scale, tdr_scale, temperature_scale)
    wall = decoded_uvwp(model, wall_coords, label_mean, label_scale, physics_cfg, tke_scale, tdr_scale, temperature_scale)

    inlet_vel = torch.cat([inlet["u"], inlet["v"], inlet["w"]], dim=1)
    outlet_vel = torch.cat([outlet["u"], outlet["v"], outlet["w"]], dim=1)
    wall_vel = torch.cat([wall["u"], wall["v"], wall["w"]], dim=1)
    target_vel = float(inlet_speed) * inlet_flow_direction.view(1, 3)

    inlet_velocity = torch.mean(((inlet_vel - target_vel) / u_scale).square())
    inlet_normal_velocity = torch.sum(inlet_vel * inlet_normals, dim=1, keepdim=True)
    outlet_normal_velocity = torch.sum(outlet_vel * outlet_normals, dim=1, keepdim=True)
    inlet_flux_target = torch.sum(target_vel * inlet_normals, dim=1, keepdim=True)
    inlet_flux = torch.mean(((inlet_normal_velocity - inlet_flux_target) / u_scale).square())
    outlet_pressure_loss = torch.mean(((outlet["p"] - float(outlet_pressure)) / p_scale).square())
    wall_noslip = torch.mean((wall_vel / u_scale).square())

    in_flux = torch.mean(inlet_normal_velocity) * float(inlet_area)
    out_flux = torch.mean(outlet_normal_velocity) * float(outlet_area)
    flux_balance = ((in_flux + out_flux) / max(u_scale * 0.5 * (float(inlet_area) + float(outlet_area)), eps)).square()
    inlet_temperature = torch.mean(
        ((inlet["temperature"] - float(physics_cfg.inlet_temperature_k)) / float(max(temperature_scale, 1.0e-12))).square()
    )
    inlet_k = torch.mean(((inlet["k"] - float(tke_scale)) / float(max(tke_scale, 1.0e-12))).square())
    inlet_epsilon = torch.mean(((inlet["epsilon"] - float(tdr_scale)) / float(max(tdr_scale, 1.0e-12))).square())

    return {
        "inlet_velocity": inlet_velocity,
        "inlet_flux": inlet_flux,
        "outlet_pressure": outlet_pressure_loss,
        "wall_noslip": wall_noslip,
        "flux_balance": flux_balance,
        "inlet_temperature": inlet_temperature,
        "inlet_k": inlet_k,
        "inlet_epsilon": inlet_epsilon,
        "inlet_flux_raw": in_flux,
        "outlet_flux_raw": out_flux,
    }


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    data: UnsupervisedGeometry,
    batch_size: int,
    workers: int,
    out_dir: Path,
    label_mean: torch.Tensor,
    label_scale: torch.Tensor,
    physics_cfg: StarCCMPhysicsConfig,
    tke_scale: float,
    tdr_scale: float,
    temperature_scale: float,
    save_npz: bool,
) -> dict[str, np.ndarray]:
    device = next(model.parameters()).device
    model.eval()
    loader = make_loader(data.xyz_norm, batch_size=batch_size, workers=workers, shuffle=False)
    fields: dict[str, list[np.ndarray]] = {name: [] for name in ["u", "v", "w", "p", "k", "epsilon", "temperature", "rho", "mu", "nu", "nu_t", "nu_eff", "turbulent_viscosity_ratio", "pr"]}
    for (coords,) in loader:
        decoded = decoded_uvwp(
            model,
            coords.to(device, non_blocking=True),
            label_mean,
            label_scale,
            physics_cfg,
            tke_scale,
            tdr_scale,
            temperature_scale,
        )
        for name in fields:
            fields[name].append(decoded[name].detach().cpu().numpy())

    merged = {name: np.concatenate(parts, axis=0).reshape(-1).astype(np.float32) for name, parts in fields.items()}
    speed = np.sqrt(merged["u"] ** 2 + merged["v"] ** 2 + merged["w"] ** 2).astype(np.float32)
    dynamic_pressure = (0.5 * merged["rho"] * speed * speed).astype(np.float32)
    total_pressure = (merged["p"] + dynamic_pressure).astype(np.float32)
    pred_data: dict[str, np.ndarray] = {
        "xyz_raw": data.xyz_raw,
        "xyz_norm": data.xyz_norm,
        "u": merged["u"],
        "v": merged["v"],
        "w": merged["w"],
        "p": merged["p"],
        "static_pressure": merged["p"],
        "dynamic_pressure": dynamic_pressure,
        "total_pressure": total_pressure,
        "speed_uvw": speed,
        "turbulent_kinetic_energy": merged["k"],
        "turbulent_dissipation_rate": merged["epsilon"],
        "temperature": merged["temperature"],
        "density": merged["rho"],
        "dynamic_viscosity": merged["mu"],
        "kinematic_viscosity": merged["nu"],
        "turbulent_kinematic_viscosity": merged["nu_t"],
        "effective_kinematic_viscosity": merged["nu_eff"],
        "turbulent_viscosity_ratio": merged["turbulent_viscosity_ratio"],
        "prandtl_number": merged["pr"],
        "normalization_min": data.normalization_min,
        "normalization_range": data.normalization_range,
        "geometry_bounds": data.geometry_bounds,
        "source_geometry": np.asarray(data.source),
        "transient": np.asarray(False),
        "output_order": np.asarray(OUTPUT_NAMES),
    }
    if save_npz:
        out_npz = out_dir / "unsupervised_pinn_prediction.npz"
        np.savez_compressed(out_npz, **pred_data)
        print(f"[infer] wrote {out_npz}", flush=True)
    return pred_data


def plot_fields(data: dict[str, np.ndarray], out_dir: Path, max_points: int) -> None:
    xyz = np.asarray(data["xyz_raw"], dtype=np.float32)
    fields = {
        "speed_uvw": np.asarray(data["speed_uvw"], dtype=np.float32),
        "static_pressure": np.asarray(data["static_pressure"], dtype=np.float32),
        "total_pressure": np.asarray(data["total_pressure"], dtype=np.float32),
        "u": np.asarray(data["u"], dtype=np.float32),
        "v": np.asarray(data["v"], dtype=np.float32),
        "w": np.asarray(data["w"], dtype=np.float32),
        "temperature": np.asarray(data["temperature"], dtype=np.float32),
        "turbulent_viscosity_ratio": np.asarray(data["turbulent_viscosity_ratio"], dtype=np.float32),
    }
    n = xyz.shape[0]
    idx = np.arange(n)
    if n > max_points:
        rng = np.random.default_rng(1234)
        idx = rng.choice(n, size=int(max_points), replace=False)
    xyz_p = xyz[idx]
    aspect = np.maximum(np.ptp(xyz_p, axis=0), 1.0e-6)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, values in fields.items():
        values_p = values[idx]
        png = out_dir / f"unsupervised_pinn_{name}_scatter3d.png"
        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection="3d")
        sc = ax.scatter(xyz_p[:, 0], xyz_p[:, 1], xyz_p[:, 2], c=values_p, s=2.0, cmap="turbo", linewidths=0)
        ax.set_title(name)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_box_aspect(aspect)
        fig.colorbar(sc, ax=ax, pad=0.08, shrink=0.75)
        fig.tight_layout()
        fig.savefig(png, dpi=220)
        plt.close(fig)
        print(f"[plot] wrote {png}", flush=True)

        if PLOTLY_OK:
            html = out_dir / f"unsupervised_pinn_{name}_scatter3d.html"
            fig_html = go.Figure(
                data=[
                    go.Scatter3d(
                        x=xyz_p[:, 0],
                        y=xyz_p[:, 1],
                        z=xyz_p[:, 2],
                        mode="markers",
                        marker=dict(size=2, color=values_p, colorscale="Turbo", opacity=0.85, colorbar=dict(title=name)),
                    )
                ]
            )
            fig_html.update_layout(title=name, scene=dict(aspectmode="data"))
            fig_html.write_html(str(html))
            print(f"[plot] wrote {html}", flush=True)


def write_prediction_summary(path: Path, pred: dict[str, np.ndarray]) -> None:
    rows = []
    for name in ["u", "v", "w", "p", "speed_uvw", "total_pressure", "turbulent_kinetic_energy", "turbulent_dissipation_rate", "temperature", "turbulent_viscosity_ratio"]:
        values = np.asarray(pred[name], dtype=np.float32)
        rows.append(
            {
                "field": name,
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "p05": float(np.percentile(values, 5)),
                "p50": float(np.percentile(values, 50)),
                "p95": float(np.percentile(values, 95)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a STAR-informed 3D PINN from scratch with physics and boundary constraints only.")
    parser.add_argument("--config", default="/home/parsa/projects/physicsnemo-sym/conf/config_3d_starccm_rke_all_yplus_unsupervised_physics.yaml")
    parser.add_argument("--geometry-npz", default=None, help="NPZ with inside plus wall/inlet/outlet samples.")
    parser.add_argument("--stl", default=None, help="Watertight STL to sample for interior and boundary physics points.")
    parser.add_argument("--step", default=None, help="STEP file to tessellate and sample. Requires cadquery.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--output-checkpoint", default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint for eval-only or warm start.")
    parser.add_argument("--normalization", choices=["axis", "isotropic"], default=None)
    parser.add_argument("--n-inside", type=int, default=None)
    parser.add_argument("--n-wall", type=int, default=None)
    parser.add_argument("--n-inlet", type=int, default=None)
    parser.add_argument("--n-outlet", type=int, default=None)
    parser.add_argument("--max-points", type=int, default=None)
    parser.add_argument("--interior-chunk-size", type=int, default=None)
    parser.add_argument("--sampling-workers", type=int, default=None, help="Parallel worker processes for STL/STEP interior sampling.")
    parser.add_argument("--step-tessellation-tolerance", type=float, default=None)
    parser.add_argument("--port-axis", choices=["x", "y", "z"], default=None)
    parser.add_argument("--inlet-position", choices=["min", "max"], default=None)
    parser.add_argument("--outlet-position", choices=["min", "max"], default=None)
    parser.add_argument("--port-band-fraction", type=float, default=None)
    parser.add_argument("--surface-oversample", type=int, default=None)
    parser.add_argument("--cluster-npz", default=None, help="NPZ from cluster_geometry_by_xy_geodesic.py for cluster curriculum.")
    parser.add_argument("--cluster-num", type=int, default=None, help="Number of inlet-geodesic clusters to use.")
    parser.add_argument("--cluster-steps", type=int, default=None, help="Train this many steps on each cluster; <=0 disables curriculum.")
    parser.add_argument("--cluster-mode", choices=["exact", "cumulative"], default=None)
    parser.add_argument("--cluster-after", choices=["all", "last", "cycle"], default=None)
    parser.add_argument("--inlet-speed", type=float, default=None)
    parser.add_argument("--outlet-pressure", type=float, default=None)
    parser.add_argument("--pressure-scale", type=float, default=None)
    parser.add_argument("--init-output-bias", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--init-u", type=float, default=None)
    parser.add_argument("--init-v", type=float, default=None)
    parser.add_argument("--init-w", type=float, default=None)
    parser.add_argument("--init-pressure", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--activation", default=None)
    parser.add_argument("--fourier-features", type=int, default=None)
    parser.add_argument("--fourier-max-frequency", type=float, default=None)
    parser.add_argument("--nu", type=float, default=None)
    parser.add_argument("--rho", type=float, default=None)
    parser.add_argument("--friction-factor", type=float, default=None)
    parser.add_argument("--physics-warmup-steps", type=int, default=None)
    parser.add_argument("--physics-batch-size", type=int, default=None)
    parser.add_argument("--boundary-batch-size", type=int, default=None)
    parser.add_argument("--inference-batch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--print-every", type=int, default=None)
    parser.add_argument("--inference-every", type=int, default=None)
    parser.add_argument("--save-npz", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--plot-max-points", type=int, default=None)
    parser.add_argument("--scheduler-gamma", type=float, default=None)
    parser.add_argument("--scheduler-step-every", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    physics_cfg = load_starccm_physics_config(cfg)
    seed = int(arg_or_cfg(args.seed, cfg, "custom.seed", 1234))
    np.random.seed(seed)
    torch.manual_seed(seed)

    out_dir = Path(args.output_dir or cfg_select(cfg, "custom.unsupervised_output_dir", DEFAULT_OUTPUT_DIR)).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    inlet_dir_cfg = cfg_select(cfg, "custom.inlet_velocity_direction", None)
    inlet_dir = None if inlet_dir_cfg is None else np.asarray(list(inlet_dir_cfg), dtype=np.float32)
    data = load_geometry_samples(
        geometry_npz=arg_or_cfg(args.geometry_npz, cfg, "custom.geometry_npz", None),
        stl=arg_or_cfg(args.stl, cfg, "custom.stl", None),
        step=arg_or_cfg(args.step, cfg, "custom.step", None),
        normalization=str(arg_or_cfg(args.normalization, cfg, "custom.unsupervised_geometry_normalization", "isotropic")),
        n_inside=int(arg_or_cfg(args.n_inside, cfg, "custom.unsupervised_n_inside", 100000)),
        n_wall=int(arg_or_cfg(args.n_wall, cfg, "custom.unsupervised_n_wall", 50000)),
        n_inlet=int(arg_or_cfg(args.n_inlet, cfg, "custom.unsupervised_n_inlet", 10000)),
        n_outlet=int(arg_or_cfg(args.n_outlet, cfg, "custom.unsupervised_n_outlet", 10000)),
        max_points=int(arg_or_cfg(args.max_points, cfg, "custom.unsupervised_max_points", 100000)),
        seed=seed,
        interior_chunk_size=int(arg_or_cfg(args.interior_chunk_size, cfg, "custom.unsupervised_interior_chunk_size", 200000)),
        sampling_workers=int(arg_or_cfg(args.sampling_workers, cfg, "custom.sampling_workers", 32)),
        step_tessellation_tolerance=float(arg_or_cfg(args.step_tessellation_tolerance, cfg, "custom.step_tessellation_tolerance", 1.0e-3)),
        port_axis=str(arg_or_cfg(args.port_axis, cfg, "custom.port_axis", "x")),
        inlet_position=str(arg_or_cfg(args.inlet_position, cfg, "custom.inlet_position", "min")),
        outlet_position=str(arg_or_cfg(args.outlet_position, cfg, "custom.outlet_position", "max")),
        port_band_fraction=float(arg_or_cfg(args.port_band_fraction, cfg, "custom.port_band_fraction", 0.03)),
        surface_oversample=int(arg_or_cfg(args.surface_oversample, cfg, "custom.surface_oversample", 8)),
        inlet_velocity_direction=inlet_dir,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dim = int(cfg_select(cfg, "custom.output_dim", len(OUTPUT_NAMES)))
    if output_dim != len(OUTPUT_NAMES):
        raise ValueError(f"This trainer expects output_dim={len(OUTPUT_NAMES)} ({OUTPUT_NAMES}), got {output_dim}")
    hidden = int(arg_or_cfg(args.hidden, cfg, "arch.fully_connected.layer_size", 384))
    layers = int(arg_or_cfg(args.layers, cfg, "arch.fully_connected.nr_layers", 6))
    activation = str(arg_or_cfg(args.activation, cfg, "arch.fully_connected.activation_fn", "silu"))
    fourier_features = int(arg_or_cfg(args.fourier_features, cfg, "custom.fourier_features", 8))
    fourier_max_frequency = float(arg_or_cfg(args.fourier_max_frequency, cfg, "custom.fourier_max_frequency", 24.0))
    model = build_model(output_dim, hidden, layers, activation, fourier_features, fourier_max_frequency, device)

    inlet_speed = float(arg_or_cfg(args.inlet_speed, cfg, "custom.inlet_velocity_mps", 1.0))
    outlet_pressure = float(arg_or_cfg(args.outlet_pressure, cfg, "custom.outlet_pressure_pa", 0.0))
    rho = float(arg_or_cfg(args.rho, cfg, "custom.rho", physics_cfg.reference_density()))
    nu = float(arg_or_cfg(args.nu, cfg, "custom.nu", physics_cfg.reference_viscosity() / physics_cfg.reference_density()))
    pressure_scale = float(arg_or_cfg(args.pressure_scale, cfg, "custom.pressure_scale_pa", max(rho * inlet_speed * inlet_speed, 1.0)))
    friction_factor = float(arg_or_cfg(args.friction_factor, cfg, "custom.friction_factor", 0.0))

    label_mean_np = cfg_vector(cfg, "custom.unsupervised_label_mean", [0.0, 0.0, 0.0, 0.0]).astype(np.float32)
    label_scale_np = cfg_vector(cfg, "custom.unsupervised_label_scale", [inlet_speed, inlet_speed, inlet_speed, pressure_scale]).astype(np.float32)
    label_scale_np = np.maximum(np.abs(label_scale_np), np.asarray([1.0e-6, 1.0e-6, 1.0e-6, 1.0], dtype=np.float32))
    label_mean = torch.tensor(label_mean_np, dtype=torch.float32, device=device)
    label_scale = torch.tensor(label_scale_np, dtype=torch.float32, device=device)
    inv_range = torch.tensor(1.0 / np.maximum(data.normalization_range, 1.0e-12), dtype=torch.float32, device=device)

    characteristic_u = max(abs(inlet_speed), 1.0e-6)
    characteristic_l = max(float(np.min(data.normalization_range)), 1.0e-6)
    tke_scale = float(physics_cfg.latent_tke_scale)
    if tke_scale <= 0.0:
        tke_scale = 1.5 * (float(physics_cfg.turbulence_intensity_reference) * characteristic_u) ** 2
    tdr_scale = float(physics_cfg.latent_tdr_scale)
    if tdr_scale <= 0.0:
        tdr_scale = float(physics_cfg.c_mu) * tke_scale * tke_scale / max(nu * float(physics_cfg.turbulent_viscosity_ratio_reference), 1.0e-12)
    temperature_scale = float(max(physics_cfg.latent_temperature_scale_k, 1.0e-6))

    if args.checkpoint:
        ckpt = torch.load(Path(args.checkpoint).expanduser().resolve(), map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"[model] loaded warm start {args.checkpoint}", flush=True)
    elif bool(arg_or_cfg(args.init_output_bias, cfg, "custom.init_output_bias", True)):
        initial_velocity_default = (float(inlet_speed) * data.inlet_flow_direction).astype(np.float32)
        init_u = float(arg_or_cfg_nonnull(args.init_u, cfg, "custom.init_u", float(initial_velocity_default[0])))
        init_v = float(arg_or_cfg_nonnull(args.init_v, cfg, "custom.init_v", float(initial_velocity_default[1])))
        init_w = float(arg_or_cfg_nonnull(args.init_w, cfg, "custom.init_w", float(initial_velocity_default[2])))
        init_p = float(arg_or_cfg_nonnull(args.init_pressure, cfg, "custom.init_pressure_pa", float(outlet_pressure + pressure_scale)))
        init_uvwp = np.asarray([init_u, init_v, init_w, init_p], dtype=np.float32)
        init_bias = initialize_output_bias(
            model,
            init_uvwp,
            label_mean_np,
            label_scale_np,
            physics_cfg,
            tke_scale=tke_scale,
            tdr_scale=tdr_scale,
            temperature_scale=temperature_scale,
        )
        print(
            "[model] initialized output bias "
            f"uvwp={init_uvwp.tolist()} k={tke_scale:.6g} epsilon={tdr_scale:.6g} "
            f"temperature={physics_cfg.inlet_temperature_k:.6g} raw_bias={init_bias.tolist()}",
            flush=True,
        )

    continuity_scale = characteristic_u / characteristic_l
    momentum_scale = characteristic_u * characteristic_u / characteristic_l + pressure_scale / max(rho * characteristic_l, 1.0e-12)
    k_residual_scale = characteristic_u * max(tke_scale, 1.0e-12) / characteristic_l + max(tdr_scale, 1.0e-12)
    epsilon_residual_scale = characteristic_u * max(tdr_scale, 1.0e-12) / characteristic_l + max(tdr_scale * tdr_scale / max(tke_scale, 1.0e-12), 1.0e-12)
    energy_scale = characteristic_u * temperature_scale / characteristic_l

    weights = {
        "continuity": float(cfg_select(cfg, "custom.continuity_weight", 1.0)),
        "momentum": float(cfg_select(cfg, "custom.momentum_weight", 1.0)),
        "k_equation": float(cfg_select(cfg, "custom.k_equation_weight", 0.1)),
        "epsilon_equation": float(cfg_select(cfg, "custom.epsilon_equation_weight", 0.1)),
        "energy": float(cfg_select(cfg, "custom.energy_weight", 0.01)),
        "temperature_reference": float(cfg_select(cfg, "custom.temperature_reference_weight", 0.001)),
        "turbulent_viscosity_ratio": float(cfg_select(cfg, "custom.turbulent_viscosity_ratio_weight", 0.001)),
        "inlet_velocity": float(cfg_select(cfg, "custom.inlet_velocity_weight", 25.0)),
        "inlet_flux": float(cfg_select(cfg, "custom.inlet_flux_weight", 5.0)),
        "outlet_pressure": float(cfg_select(cfg, "custom.outlet_pressure_weight", 10.0)),
        "wall_noslip": float(cfg_select(cfg, "custom.wall_noslip_weight", 20.0)),
        "flux_balance": float(cfg_select(cfg, "custom.flux_balance_weight", 10.0)),
        "inlet_temperature": float(cfg_select(cfg, "custom.inlet_temperature_weight", 0.1)),
        "inlet_k": float(cfg_select(cfg, "custom.inlet_k_weight", 0.1)),
        "inlet_epsilon": float(cfg_select(cfg, "custom.inlet_epsilon_weight", 0.1)),
    }

    max_steps = int(arg_or_cfg(args.max_steps, cfg, "training.max_steps", 20000))
    print_every = int(arg_or_cfg(args.print_every, cfg, "training.print_stats_freq", 200))
    lr = float(arg_or_cfg(args.lr, cfg, "optimizer.lr", 1.0e-4))
    physics_warmup_steps = int(arg_or_cfg(args.physics_warmup_steps, cfg, "custom.physics_warmup_steps", 1000))
    physics_batch_size = int(arg_or_cfg(args.physics_batch_size, cfg, "batch_size.physics", 2048))
    boundary_batch_size = int(arg_or_cfg(args.boundary_batch_size, cfg, "batch_size.boundary", 2048))
    inference_batch = int(arg_or_cfg(args.inference_batch, cfg, "custom.inference.batch_size", 65536))
    workers = int(arg_or_cfg(args.workers, cfg, "custom.workers", 4))
    inference_every = int(arg_or_cfg(args.inference_every, cfg, "custom.inference.every_steps", 0))
    save_npz = bool(arg_or_cfg(args.save_npz, cfg, "custom.inference.save_npz", False))
    plot_max_points = int(arg_or_cfg(args.plot_max_points, cfg, "custom.inference.max_plot_points", 100000))
    cluster_num = int(arg_or_cfg(args.cluster_num, cfg, "custom.cluster_num", 10))
    cluster_steps = int(arg_or_cfg(args.cluster_steps, cfg, "custom.cluster_steps", 0))
    cluster_mode = str(arg_or_cfg(args.cluster_mode, cfg, "custom.cluster_mode", "exact")).lower()
    cluster_after = str(arg_or_cfg(args.cluster_after, cfg, "custom.cluster_after", "all")).lower()
    cluster_npz = arg_or_cfg(args.cluster_npz, cfg, "custom.cluster_npz", None)
    output_checkpoint = Path(args.output_checkpoint).expanduser().resolve() if args.output_checkpoint else out_dir / "starccm_rke_all_yplus_unsupervised_pinn.pt"

    if args.eval_only:
        pred_data = run_inference(model, data, inference_batch, workers, out_dir, label_mean, label_scale, physics_cfg, tke_scale, tdr_scale, temperature_scale, save_npz)
        write_prediction_summary(out_dir / "unsupervised_pinn_prediction_summary.csv", pred_data)
        plot_fields(pred_data, out_dir, plot_max_points)
        return

    cluster_curriculum = build_cluster_curriculum(
        data=data,
        cluster_npz=cluster_npz,
        num_clusters=cluster_num,
        steps_per_cluster=cluster_steps,
        mode=cluster_mode,
        after=cluster_after,
    )
    full_physics_loader = repeat_loader(make_loader(data.xyz_norm, batch_size=physics_batch_size, workers=workers, shuffle=True))
    full_wall_loader = repeat_loader(make_loader(data.wall_norm, batch_size=boundary_batch_size, workers=workers, shuffle=True))
    physics_loader = full_physics_loader
    wall_loader = full_wall_loader
    active_cluster: int | None = None
    inlet_loader = repeat_loader(make_loader(data.inlet_norm, data.inlet_normals, batch_size=boundary_batch_size, workers=workers, shuffle=True))
    outlet_loader = repeat_loader(make_loader(data.outlet_norm, data.outlet_normals, batch_size=boundary_batch_size, workers=workers, shuffle=True))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler_gamma = float(arg_or_cfg(args.scheduler_gamma, cfg, "scheduler.gamma", 1.0))
    scheduler_step_every = int(arg_or_cfg(args.scheduler_step_every, cfg, "scheduler.step_every", 100))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=scheduler_gamma)
    inlet_flow_direction_t = torch.tensor(data.inlet_flow_direction, dtype=torch.float32, device=device)

    print(
        "[train] "
        f"output={output_checkpoint} steps={max_steps} device={device} inside={data.xyz_norm.shape[0]} "
        f"weights={weights} inlet_speed={inlet_speed:.6g} outlet_pressure={outlet_pressure:.6g} "
        f"label_mean={label_mean_np.tolist()} label_scale={label_scale_np.tolist()} "
        f"continuity_scale={continuity_scale:.6g} momentum_scale={momentum_scale:.6g} "
        f"tke_scale={tke_scale:.6g} tdr_scale={tdr_scale:.6g} temperature_scale={temperature_scale:.6g} "
        f"cluster_curriculum={'on' if cluster_curriculum is not None else 'off'}",
        flush=True,
    )

    history: list[dict[str, float]] = []
    t0 = time.time()
    for step_idx in range(1, max_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if physics_warmup_steps <= 0:
            physics_scale = 1.0
        else:
            ramp = min(1.0, float(step_idx) / float(max(1, physics_warmup_steps)))
            physics_scale = ramp * ramp * (3.0 - 2.0 * ramp)

        if cluster_curriculum is not None:
            next_cluster = cluster_curriculum.active_cluster(step_idx)
            if next_cluster != active_cluster:
                active_cluster = next_cluster
                if active_cluster is None:
                    physics_loader = full_physics_loader
                    wall_loader = full_wall_loader
                    print(f"[cluster] step={step_idx} active=all", flush=True)
                else:
                    physics_loader = repeat_loader(
                        make_loader(
                            cluster_curriculum.physics_points[active_cluster],
                            batch_size=physics_batch_size,
                            workers=0,
                            shuffle=True,
                        )
                    )
                    wall_loader = repeat_loader(
                        make_loader(
                            cluster_curriculum.wall_points[active_cluster],
                            batch_size=boundary_batch_size,
                            workers=0,
                            shuffle=True,
                        )
                    )
                    print(
                        "[cluster] "
                        f"step={step_idx} active={active_cluster + 1}/{cluster_curriculum.num_clusters} "
                        f"interior={cluster_curriculum.physics_points[active_cluster].shape[0]} "
                        f"wall={cluster_curriculum.wall_points[active_cluster].shape[0]}",
                        flush=True,
                    )

        (physics_coords,) = next(physics_loader)
        physics_coords = physics_coords.to(device, non_blocking=True)
        _, pde_terms = physics_residual(
            model,
            physics_coords,
            inv_range,
            label_mean,
            label_scale,
            physics_cfg=physics_cfg,
            tke_scale=tke_scale,
            tdr_scale=tdr_scale,
            temperature_scale=temperature_scale,
            friction_factor=friction_factor,
            continuity_scale=continuity_scale,
            momentum_scale=momentum_scale,
            k_scale=k_residual_scale,
            epsilon_scale=epsilon_residual_scale,
            energy_scale=energy_scale,
        )

        (wall_coords,) = next(wall_loader)
        inlet_coords, inlet_normals = next(inlet_loader)
        outlet_coords, outlet_normals = next(outlet_loader)
        b_terms = boundary_losses(
            model,
            (inlet_coords.to(device, non_blocking=True), inlet_normals.to(device, non_blocking=True)),
            (outlet_coords.to(device, non_blocking=True), outlet_normals.to(device, non_blocking=True)),
            wall_coords.to(device, non_blocking=True),
            label_mean,
            label_scale,
            physics_cfg,
            tke_scale,
            tdr_scale,
            temperature_scale,
            inlet_speed,
            outlet_pressure,
            pressure_scale,
            data.inlet_area,
            data.outlet_area,
            inlet_flow_direction_t,
        )

        momentum_loss = pde_terms["momentum_x"] + pde_terms["momentum_y"] + pde_terms["momentum_z"]
        loss = physics_scale * weights["continuity"] * pde_terms["continuity"]
        loss = loss + physics_scale * weights["momentum"] * momentum_loss
        loss = loss + physics_scale * weights["k_equation"] * pde_terms["k_equation"]
        loss = loss + physics_scale * weights["epsilon_equation"] * pde_terms["epsilon_equation"]
        loss = loss + physics_scale * weights["energy"] * pde_terms["energy"]
        loss = loss + physics_scale * weights["temperature_reference"] * pde_terms["temperature_reference"]
        loss = loss + physics_scale * weights["turbulent_viscosity_ratio"] * pde_terms["turbulent_viscosity_ratio"]
        for name in ["inlet_velocity", "inlet_flux", "outlet_pressure", "wall_noslip", "flux_balance", "inlet_temperature", "inlet_k", "inlet_epsilon"]:
            loss = loss + weights[name] * b_terms[name]

        loss.backward()
        optimizer.step()
        if scheduler_step_every > 0 and step_idx % scheduler_step_every == 0:
            scheduler.step()

        if step_idx == 1 or step_idx % print_every == 0 or step_idx == max_steps:
            row = {
                "step": float(step_idx),
                "loss": float(loss.detach().cpu()),
                "continuity": float(pde_terms["continuity"].detach().cpu()),
                "momentum_x": float(pde_terms["momentum_x"].detach().cpu()),
                "momentum_y": float(pde_terms["momentum_y"].detach().cpu()),
                "momentum_z": float(pde_terms["momentum_z"].detach().cpu()),
                "k_equation": float(pde_terms["k_equation"].detach().cpu()),
                "epsilon_equation": float(pde_terms["epsilon_equation"].detach().cpu()),
                "energy": float(pde_terms["energy"].detach().cpu()),
                "temperature_reference": float(pde_terms["temperature_reference"].detach().cpu()),
                "turbulent_viscosity_ratio": float(pde_terms["turbulent_viscosity_ratio"].detach().cpu()),
                "inlet_velocity": float(b_terms["inlet_velocity"].detach().cpu()),
                "inlet_flux": float(b_terms["inlet_flux"].detach().cpu()),
                "outlet_pressure": float(b_terms["outlet_pressure"].detach().cpu()),
                "wall_noslip": float(b_terms["wall_noslip"].detach().cpu()),
                "flux_balance": float(b_terms["flux_balance"].detach().cpu()),
                "inlet_flux_raw": float(b_terms["inlet_flux_raw"].detach().cpu()),
                "outlet_flux_raw": float(b_terms["outlet_flux_raw"].detach().cpu()),
                "rho_mean": float(pde_terms["rho_mean"].detach().cpu()),
                "tvr_mean": float(pde_terms["tvr_mean"].detach().cpu()),
                "temperature_mean": float(pde_terms["temperature_mean"].detach().cpu()),
                "physics_scale": float(physics_scale),
                "active_cluster": float(-1 if active_cluster is None else active_cluster + 1),
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_s": float(time.time() - t0),
            }
            history.append(row)
            print(
                "[train] "
                f"step={step_idx} loss={row['loss']:.4e} cont={row['continuity']:.3e} "
                f"mom=({row['momentum_x']:.3e},{row['momentum_y']:.3e},{row['momentum_z']:.3e}) "
                f"bc=(inlet {row['inlet_velocity']:.3e}, wall {row['wall_noslip']:.3e}, outletp {row['outlet_pressure']:.3e}, flux {row['flux_balance']:.3e}) "
                f"raw_flux=({row['inlet_flux_raw']:.3e},{row['outlet_flux_raw']:.3e}) lr={row['lr']:.3e}",
                flush=True,
            )
            write_loss_csv(out_dir / "unsupervised_pinn_loss_history.csv", history)

        if inference_every > 0 and step_idx % inference_every == 0 and step_idx != max_steps:
            step_dir = out_dir / f"inference_step_{step_idx:08d}"
            pred_data = run_inference(model, data, inference_batch, workers, step_dir, label_mean, label_scale, physics_cfg, tke_scale, tdr_scale, temperature_scale, save_npz)
            write_prediction_summary(step_dir / "unsupervised_pinn_prediction_summary.csv", pred_data)
            plot_fields(pred_data, step_dir, plot_max_points)

    torch.save(
        {
            "model": model.state_dict(),
            "normalization_min": data.normalization_min,
            "normalization_range": data.normalization_range,
            "geometry_bounds": data.geometry_bounds,
            "label_mean": label_mean_np,
            "label_scale": label_scale_np,
            "source_geometry": data.source,
            "args": vars(args),
            "steady": True,
            "dim": 3,
            "output_order": OUTPUT_NAMES,
            "starccm_physics": physics_cfg.__dict__,
            "operating_conditions": {
                "inlet_velocity_mps": inlet_speed,
                "inlet_velocity_direction": data.inlet_flow_direction.tolist(),
                "outlet_pressure_pa": outlet_pressure,
                "pressure_scale_pa": pressure_scale,
                "inlet_area": data.inlet_area,
                "outlet_area": data.outlet_area,
            },
            "cluster_curriculum": None
            if cluster_curriculum is None
            else {
                "cluster_npz": cluster_curriculum.source,
                "num_clusters": cluster_curriculum.num_clusters,
                "steps_per_cluster": cluster_curriculum.steps_per_cluster,
                "mode": cluster_curriculum.mode,
                "after": cluster_curriculum.after,
                "physics_counts": [int(points.shape[0]) for points in cluster_curriculum.physics_points],
                "wall_counts": [int(points.shape[0]) for points in cluster_curriculum.wall_points],
            },
            "latent_scales": {
                "tke_scale": tke_scale,
                "tdr_scale": tdr_scale,
                "temperature_scale": temperature_scale,
                "k_residual_scale": k_residual_scale,
                "epsilon_residual_scale": epsilon_residual_scale,
                "energy_scale": energy_scale,
            },
        },
        output_checkpoint,
    )
    print(f"[train] wrote checkpoint {output_checkpoint}", flush=True)
    write_loss_csv(out_dir / "unsupervised_pinn_loss_history.csv", history)

    pred_data = run_inference(model, data, inference_batch, workers, out_dir, label_mean, label_scale, physics_cfg, tke_scale, tdr_scale, temperature_scale, save_npz)
    write_prediction_summary(out_dir / "unsupervised_pinn_prediction_summary.csv", pred_data)
    plot_fields(pred_data, out_dir, plot_max_points)
    meta = {
        "mode": "unsupervised_from_scratch",
        "output_checkpoint": str(output_checkpoint),
        "source_geometry": data.source,
        "num_points": int(data.xyz_norm.shape[0]),
        "normalization_min": data.normalization_min.tolist(),
        "normalization_range": data.normalization_range.tolist(),
        "geometry_bounds": data.geometry_bounds.tolist(),
        "losses_enabled": weights,
        "operating_conditions": {
            "inlet_velocity_mps": inlet_speed,
            "inlet_velocity_direction": data.inlet_flow_direction.tolist(),
            "outlet_pressure_pa": outlet_pressure,
            "pressure_scale_pa": pressure_scale,
            "inlet_area": data.inlet_area,
            "outlet_area": data.outlet_area,
        },
        "starccm_physics": physics_cfg.__dict__,
        "notes": [
            "No STAR-CCM field labels are loaded or used.",
            "Boundary and flux constraints are required to avoid the trivial zero-flow PDE solution.",
            "STL/STEP ports are inferred from surface bands; verify port_axis, inlet_position, outlet_position, and port_band_fraction for your geometry.",
        ],
    }
    (out_dir / "unsupervised_pinn_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
