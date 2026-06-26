#!/usr/bin/env python3
"""
Physics-only fine-tuning for the pressure-decomposed STAR-CCM-informed 3D PINN.

This script starts from a supervised checkpoint produced by
train_pinn_3d_starccm_rke_all_yplus_supervised_pressure_decomp.py, loads a new
geometry from an NPZ/STL/STEP source, and fine-tunes only with STAR-informed
RANS/k-epsilon/energy residuals.  No supervised u/v/w/p labels are used.

For a pressure-decomposed checkpoint, the new geometry gets one trainable
pressure-drop scalar:

    p = p_outlet_ref + delta_p_new * p_shape(x)

For a local-chart checkpoint, STEP/STL input is sampled and converted into the
same complete feature representation used by the bedrock model.

To keep fine-tuning conservative, the loss includes:
  * physics residuals on new-geometry interior points,
  * wall, inlet-velocity, and outlet-pressure boundary conditions,
  * optional output consistency with a frozen copy of the checkpoint,
  * optional parameter drift regularization from the checkpoint weights.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from scipy import ndimage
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


_SAMPLING_MESH = None


def _init_sampling_worker(vertices: np.ndarray, faces: np.ndarray) -> None:
    global _SAMPLING_MESH
    _SAMPLING_MESH = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _contains_worker(candidates: np.ndarray) -> np.ndarray:
    if _SAMPLING_MESH is None:
        raise RuntimeError("Sampling worker mesh was not initialized.")
    return np.asarray(_SAMPLING_MESH.contains(candidates), dtype=bool)


def _sample_surface_worker(args: tuple[np.ndarray, np.ndarray, int, int]) -> np.ndarray:
    vertices, faces, n, seed = args
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    points, _ = trimesh.sample.sample_surface(mesh, int(n), seed=int(seed))
    return np.asarray(points, dtype=np.float32)


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_pinn_3d_starccm_rke_all_yplus_supervised_pressure_decomp import (  # noqa: E402
    DEFAULT_CONFIG,
    OUTPUT_NAMES,
    FourierFeatureMLP,
    MLP,
    PressureDecompositionConfig,
    SourcePressureDropHead,
    StarCCMPhysicsConfig,
    arg_or_cfg,
    cfg_select,
    decode_starccm_output,
    load_checkpoint,
    load_pressure_decomposition_config,
    load_starccm_physics_config,
    make_loader,
    physics_residual,
    repeat_loader,
    write_loss_csv,
)
import cluster_geometry_by_xy_geodesic as geo_cluster  # noqa: E402
import build_local_chart_starccm_enriched_data as local_chart_builder  # noqa: E402
from build_local_chart_starccm_enriched_data import (  # noqa: E402
    FEATURE_NAMES as LOCAL_CHART_FEATURE_NAMES,
    GEOMETRY_DESCRIPTOR_NAMES,
    SourceData,
    assign_charts,
    build_features as build_local_chart_features,
    chart_statistics,
    fit_chart_centers,
    geometry_descriptor_vector,
    source_coordinates,
)


DEFAULT_OUTPUT_DIR = "/home/parsa/projects/physicsnemo-sym/outputs/finetune_3d_starccm_rke_all_yplus_physics_only"
DEFAULT_PRESSURE_DECOMP_FINETUNE_CONFIG = (
    "/home/parsa/projects/physicsnemo-sym/conf/config_3d_starccm_rke_all_yplus_pressure_decomp_physics_only_finetune.yaml"
)


@dataclass
class GeometrySamples:
    xyz_raw: np.ndarray
    xyz_norm: np.ndarray
    normalization_min: np.ndarray
    normalization_range: np.ndarray
    geometry_bounds: np.ndarray
    source: str
    sampling_mode: str = "unknown"
    cluster_id: np.ndarray | None = None
    geodesic_distance: np.ndarray | None = None
    inlet_center: np.ndarray | None = None
    outlet_center: np.ndarray | None = None
    boundary_features: np.ndarray | None = None
    boundary_type: np.ndarray | None = None
    boundary_velocity_target: np.ndarray | None = None
    boundary_pressure_target: np.ndarray | None = None
    boundary_flow_direction: np.ndarray | None = None
    boundary_port_area: np.ndarray | None = None
    geometry_descriptors: np.ndarray | None = None
    geometry_similarity_distance: float | None = None
    geometry_similarity_ratio: float | None = None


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


def _load_mesh(path: Path):
    if not TRIMESH_OK:
        raise ImportError("Loading STL/mesh geometry requires trimesh.")
    mesh = trimesh.load_mesh(str(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Could not load a triangular mesh from {path}")
    mesh = mesh.copy()
    return _repair_mesh_for_interior_sampling(mesh, source=str(path))


def _repair_mesh_for_interior_sampling(mesh, source: str):
    watertight_before = bool(mesh.is_watertight)
    mesh.merge_vertices()

    face_vertex_counts = np.asarray([len(set(map(int, face))) for face in mesh.faces], dtype=np.int64)
    finite_vertices = np.isfinite(mesh.vertices).all(axis=1)
    finite_faces = finite_vertices[mesh.faces].all(axis=1)
    valid_faces = (face_vertex_counts == 3) & finite_faces & np.isfinite(mesh.area_faces) & (mesh.area_faces > 1.0e-18)
    removed_faces = int(mesh.faces.shape[0] - np.count_nonzero(valid_faces))
    if removed_faces > 0:
        mesh.update_faces(valid_faces)
        mesh.remove_unreferenced_vertices()
        print(f"[geometry] removed {removed_faces} degenerate/non-finite faces from {source}", flush=True)

    try:
        trimesh.repair.fix_normals(mesh, multibody=True)
    except Exception as exc:
        print(f"[geometry] warning: normal repair failed for {source}: {exc}", flush=True)
    try:
        filled = bool(trimesh.repair.fill_holes(mesh))
        if filled:
            mesh.merge_vertices()
            mesh.remove_unreferenced_vertices()
    except Exception as exc:
        print(f"[geometry] warning: hole repair failed for {source}: {exc}", flush=True)

    if not bool(mesh.is_watertight):
        components = list(mesh.split(only_watertight=False))
        if len(components) > 1:
            total_area = max(float(sum(abs(component.area) for component in components)), 1.0e-12)
            candidates = [
                component
                for component in components
                if bool(component.is_watertight) and float(abs(component.area)) / total_area >= 0.999
            ]
            if candidates:
                kept = max(candidates, key=lambda component: float(abs(component.area)))
                removed_components = len(components) - 1
                removed_faces = int(len(mesh.faces) - len(kept.faces))
                mesh = kept.copy()
                print(
                    "[geometry] "
                    f"removed {removed_components} tiny disconnected CAD component(s) "
                    f"containing {removed_faces} face(s) from {source}",
                    flush=True,
                )

    print(
        f"[geometry] repair source={source} watertight_before={watertight_before} "
        f"watertight_after={bool(mesh.is_watertight)} vertices={len(mesh.vertices)} faces={len(mesh.faces)}",
        flush=True,
    )
    mesh.metadata["interior_sampling_repaired_watertight"] = bool(not watertight_before and mesh.is_watertight)

    return mesh


def _load_step_as_mesh(path: Path, tolerance: float):
    if not TRIMESH_OK:
        raise ImportError("STEP tessellation requires trimesh.")
    try:
        import cadquery as cq
    except Exception as exc:
        raise ImportError(
            "Loading STEP files requires cadquery. Install cadquery, or convert the STEP to STL/NPZ first."
        ) from exc

    shape = cq.importers.importStep(str(path))
    vertices, faces = shape.val().tessellate(float(tolerance))
    verts = np.asarray([[v.x, v.y, v.z] for v in vertices], dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=verts, faces=tris, process=False)
    return _repair_mesh_for_interior_sampling(mesh, source=str(path))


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


def sample_mesh_surface(mesh, n: int, seed: int, workers: int = 0) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    workers = max(0, int(workers))
    if workers > 1 and n >= workers * 1000:
        chunks = [n // workers] * workers
        for i in range(n % workers):
            chunks[i] += 1
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        tasks = [(vertices, faces, int(count), int(seed + 1009 * i)) for i, count in enumerate(chunks) if count > 0]
        with mp.get_context("spawn").Pool(processes=min(workers, len(tasks))) as pool:
            results = pool.map(_sample_surface_worker, tasks)
        points = [pts for pts in results if pts.shape[0] > 0]
        if points:
            return np.vstack(points).astype(np.float32)[: int(n)]
    points, _ = trimesh.sample.sample_surface(mesh, int(n), seed=int(seed))
    return np.asarray(points, dtype=np.float32)


def sample_non_watertight_voxel_volume(mesh, n: int, seed: int, resolution: int = 160) -> np.ndarray:
    """Seal small/open tessellation gaps in voxel space and sample the resulting approximate volume."""
    extents = np.maximum(np.asarray(mesh.extents, dtype=np.float64), 1.0e-12)
    pitch = float(np.max(extents) / max(32, int(resolution)))
    voxel = mesh.voxelized(pitch)
    shell = np.asarray(voxel.matrix, dtype=bool)
    if shell.size == 0:
        raise RuntimeError("voxelization produced an empty shell")

    # STEP tessellation cracks can leave the shell connected to the exterior.
    # Dilate adaptively to seal those cracks, fill the enclosed region, then
    # erode by the same amount to return toward the original boundary.
    pad = 20
    padded = np.pad(shell, pad, mode="constant", constant_values=False)
    structure = ndimage.generate_binary_structure(3, 1)
    best_interior = None
    best_fill_ratio = 0.0
    best_iterations = 0
    best_cells = 0
    for iterations in (1, 2, 3, 4, 6, 8, 12, 16):
        sealed_shell = ndimage.binary_dilation(padded, structure=structure, iterations=iterations)
        filled = ndimage.binary_fill_holes(sealed_shell)
        fill_ratio = float(np.count_nonzero(filled)) / max(float(np.count_nonzero(sealed_shell)), 1.0)
        if fill_ratio < 1.2:
            continue
        candidate = ndimage.binary_erosion(filled, structure=structure, iterations=iterations + 1)
        candidate = candidate[pad:-pad, pad:-pad, pad:-pad]
        labels, component_count = ndimage.label(candidate, structure=structure)
        if component_count <= 0:
            continue
        counts = np.bincount(labels.reshape(-1))
        counts[0] = 0
        largest_id = int(np.argmax(counts))
        candidate = labels == largest_id
        cells = int(np.count_nonzero(candidate))
        if cells > best_cells:
            best_interior = candidate
            best_fill_ratio = fill_ratio
            best_iterations = iterations
            best_cells = cells
    if best_interior is None or best_fill_ratio < 1.2:
        raise RuntimeError(
            "adaptive voxel dilation did not produce a credible enclosed volume "
            f"(best_fill_ratio={best_fill_ratio:.6g})"
        )
    interior = best_interior
    indices = np.argwhere(interior)
    if indices.shape[0] < 8:
        raise RuntimeError(
            f"voxel closing produced too few interior cells ({indices.shape[0]}); geometry may have large missing surfaces"
        )

    centers = np.asarray(voxel.indices_to_points(indices), dtype=np.float32)
    rng = np.random.default_rng(seed)
    selected = rng.choice(centers.shape[0], size=int(n), replace=centers.shape[0] < int(n))
    points = centers[selected]
    points += rng.uniform(-0.45 * pitch, 0.45 * pitch, size=points.shape).astype(np.float32)
    bounds = np.asarray(mesh.bounds, dtype=np.float32)
    points = np.clip(points, bounds[0].reshape(1, 3), bounds[1].reshape(1, 3)).astype(np.float32)
    approx_volume = float(indices.shape[0] * pitch**3)
    bbox_volume = float(np.prod(extents))
    volume_fraction = approx_volume / max(bbox_volume, 1.0e-12)
    if not np.isfinite(volume_fraction) or volume_fraction <= 1.0e-5 or volume_fraction > 1.05:
        raise RuntimeError(f"voxelized volume fraction is not credible: {volume_fraction:.6g}")
    print(
        "[geometry][voxel-fallback] "
        f"resolution={int(resolution)} pitch={pitch:.6g} closing_iterations={best_iterations} "
        f"fill_ratio={best_fill_ratio:.6g} interior_cells={indices.shape[0]} "
        f"approx_volume={approx_volume:.6g} bbox_volume_fraction={volume_fraction:.6g} samples={points.shape[0]}",
        flush=True,
    )
    return points


def cap_mesh_boundary_loops_for_sampling(mesh):
    """Create a temporary closed volume by fan-capping clean boundary-edge loops."""
    edges = np.sort(np.asarray(mesh.edges, dtype=np.int64), axis=1)
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary_edges = unique_edges[counts == 1]
    if boundary_edges.shape[0] == 0:
        return None, 0

    adjacency: dict[int, list[int]] = {}
    for a, b in boundary_edges:
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))
    unseen = set(adjacency)
    loops: list[list[int]] = []
    while unseen:
        root = unseen.pop()
        component = {root}
        stack = [root]
        while stack:
            current = stack.pop()
            for neighbor in adjacency[current]:
                if neighbor not in component:
                    component.add(neighbor)
                    unseen.discard(neighbor)
                    stack.append(neighbor)
        if len(component) >= 3 and all(len(adjacency[index]) == 2 for index in component):
            loops.append(sorted(component))

    if not loops:
        return None, 0
    vertices = np.asarray(mesh.vertices, dtype=np.float64).tolist()
    faces = np.asarray(mesh.faces, dtype=np.int64).tolist()
    boundary_edge_set = {tuple(map(int, edge)) for edge in boundary_edges.tolist()}
    for component in loops:
        center_id = len(vertices)
        vertices.append(np.mean(np.asarray(mesh.vertices)[component], axis=0).tolist())
        component_set = set(component)
        for a in component:
            for b in adjacency[a]:
                edge = tuple(sorted((a, b)))
                if a < b and b in component_set and edge in boundary_edge_set:
                    faces.append([a, b, center_id])
    capped = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    capped.merge_vertices()
    capped.remove_unreferenced_vertices()
    try:
        trimesh.repair.fix_normals(capped, multibody=True)
    except Exception:
        pass
    print(
        f"[geometry][cap-fallback] loops={len(loops)} boundary_edges={boundary_edges.shape[0]} "
        f"watertight={bool(capped.is_watertight)}",
        flush=True,
    )
    return capped, len(loops)


def sample_mesh_interior(
    mesh,
    n: int,
    seed: int,
    chunk_size: int,
    non_watertight_strategy: str = "error",
    workers: int = 0,
) -> tuple[np.ndarray, str]:
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32), "empty"
    if not bool(mesh.is_watertight):
        strategy = str(non_watertight_strategy).lower()
        if strategy in {"surface", "surface_collocation"}:
            print(
                "[geometry] warning: mesh is not watertight; using surface collocation samples "
                "instead of interior volume samples.",
                flush=True,
            )
            return sample_mesh_surface(mesh, n=n, seed=seed, workers=workers), "non_watertight_surface_collocation"
        capped_mesh, capped_loops = cap_mesh_boundary_loops_for_sampling(mesh)
        if capped_mesh is not None and bool(capped_mesh.is_watertight):
            points, _ = sample_mesh_interior(
                capped_mesh,
                n=n,
                seed=seed,
                chunk_size=chunk_size,
                non_watertight_strategy="error",
                workers=workers,
            )
            return points, f"non_watertight_boundary_loop_caps_{capped_loops}"
        try:
            print(
                "[geometry] warning: repaired mesh remains non-watertight; attempting sealed voxel-volume fallback.",
                flush=True,
            )
            return sample_non_watertight_voxel_volume(mesh, n=n, seed=seed), "non_watertight_sealed_voxel_volume"
        except Exception as exc:
            raise RuntimeError(
                "Interior physics sampling requires a watertight STL/STEP mesh, and the sealed voxel-volume "
                f"fallback failed ({exc}). Repair the geometry or provide --geometry-npz with interior samples."
            ) from exc
    rng = np.random.default_rng(seed)
    bounds = np.asarray(mesh.bounds, dtype=np.float32)
    accepted: list[np.ndarray] = []
    total = 0
    while total < n:
        remaining = n - total
        candidates_n = max(int(chunk_size), remaining * 3)
        candidates = rng.uniform(bounds[0], bounds[1], size=(candidates_n, 3)).astype(np.float32)
        workers = max(0, int(workers))
        if workers > 1 and candidates_n >= workers * 1000:
            chunks = np.array_split(candidates, workers)
            vertices = np.asarray(mesh.vertices, dtype=np.float64)
            faces = np.asarray(mesh.faces, dtype=np.int64)
            with mp.get_context("spawn").Pool(
                processes=min(workers, len(chunks)),
                initializer=_init_sampling_worker,
                initargs=(vertices, faces),
            ) as pool:
                masks = pool.map(_contains_worker, chunks)
            mask = np.concatenate(masks, axis=0)
        else:
            mask = mesh.contains(candidates)
        pts = candidates[mask]
        if pts.shape[0] == 0:
            continue
        pts = pts[:remaining]
        accepted.append(pts)
        total += int(pts.shape[0])
        print(f"[geometry] sampled interior {total}/{n}", flush=True)
    mode = (
        "repaired_watertight_mesh_rejection"
        if bool(mesh.metadata.get("interior_sampling_repaired_watertight", False))
        else "watertight_mesh_rejection"
    )
    return np.vstack(accepted).astype(np.float32), mode


def load_geometry_samples(
    geometry_npz: str | None,
    stl: str | None,
    step: str | None,
    normalization: str,
    n_inside: int,
    max_points: int,
    seed: int,
    interior_chunk_size: int,
    step_tessellation_tolerance: float,
    non_watertight_strategy: str = "error",
    sampling_workers: int = 0,
) -> GeometrySamples:
    supplied = [bool(geometry_npz), bool(stl), bool(step)]
    if sum(supplied) != 1:
        raise ValueError("Provide exactly one of --geometry-npz, --stl, or --step.")

    if geometry_npz:
        path = Path(geometry_npz).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Geometry NPZ not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            has_enriched_features = "enriched_features" in data
            if "enriched_features" in data:
                xyz_norm = np.asarray(data["enriched_features"], dtype=np.float32)
                if "raw_features" in data:
                    xyz_raw = np.asarray(data["raw_features"], dtype=np.float32)[:, :3]
                elif "xyz_raw" in data:
                    xyz_raw = np.asarray(data["xyz_raw"], dtype=np.float32)
                else:
                    xyz_raw = xyz_norm[:, :3].copy()
                if "feature_center" in data and "feature_scale" in data:
                    norm_min = np.asarray(data["feature_center"], dtype=np.float32).reshape(-1)[:3]
                    norm_range = np.asarray(data["feature_scale"], dtype=np.float32).reshape(-1)[:3]
                elif "normalization_min" in data and "normalization_range" in data:
                    norm_min = np.asarray(data["normalization_min"], dtype=np.float32).reshape(-1)[:3]
                    norm_range = np.asarray(data["normalization_range"], dtype=np.float32).reshape(-1)[:3]
                else:
                    norm_min, norm_range = compute_normalization_from_points(xyz_raw, normalization)
            elif "inside_norm" in data:
                xyz_norm = np.asarray(data["inside_norm"], dtype=np.float32)
                xyz_raw = np.asarray(data["inside_raw"], dtype=np.float32) if "inside_raw" in data else xyz_norm.copy()
            elif "xyz_norm" in data:
                xyz_norm = np.asarray(data["xyz_norm"], dtype=np.float32)
                xyz_raw = np.asarray(data["xyz_raw"], dtype=np.float32) if "xyz_raw" in data else xyz_norm.copy()
            else:
                raise KeyError(f"{path} must contain inside_norm/inside_raw or xyz_norm/xyz_raw. Keys: {data.files}")

            if has_enriched_features:
                pass
            elif "normalization_min" in data and "normalization_range" in data:
                norm_min = np.asarray(data["normalization_min"], dtype=np.float32).reshape(3)
                norm_range = np.asarray(data["normalization_range"], dtype=np.float32).reshape(3)
            else:
                norm_min, norm_range = compute_normalization_from_points(xyz_raw, normalization)
                xyz_norm = normalize_points(xyz_raw, norm_min, norm_range)

        source = str(path)
    else:
        path = Path(stl or step).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Geometry file not found: {path}")
        mesh = _load_mesh(path) if stl else _load_step_as_mesh(path, step_tessellation_tolerance)
        xyz_raw, sampling_mode = sample_mesh_interior(
            mesh,
            n=int(n_inside),
            seed=seed,
            chunk_size=interior_chunk_size,
            non_watertight_strategy=non_watertight_strategy,
            workers=sampling_workers,
        )
        norm_min, norm_range = compute_normalization_from_points(np.asarray(mesh.vertices, dtype=np.float32), normalization)
        xyz_norm = normalize_points(xyz_raw, norm_min, norm_range)
        source = str(path)
    if "sampling_mode" not in locals():
        sampling_mode = "prebuilt_geometry_npz"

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
        print(f"[geometry] sampled {max_points} points from loaded geometry", flush=True)

    geometry_bounds = np.asarray(
        [
            xyz_raw[:, 0].min(),
            xyz_raw[:, 0].max(),
            xyz_raw[:, 1].min(),
            xyz_raw[:, 1].max(),
            xyz_raw[:, 2].min(),
            xyz_raw[:, 2].max(),
        ],
        dtype=np.float32,
    )
    print(
        "[geometry] "
        f"source={source} n={xyz_norm.shape[0]} norm_min={norm_min.tolist()} "
        f"norm_range={norm_range.tolist()} bounds={geometry_bounds.tolist()}",
        flush=True,
    )
    return GeometrySamples(
        xyz_raw=xyz_raw.astype(np.float32),
        xyz_norm=xyz_norm.astype(np.float32),
        normalization_min=norm_min.astype(np.float32),
        normalization_range=norm_range.astype(np.float32),
        geometry_bounds=geometry_bounds,
        source=source,
        sampling_mode=sampling_mode,
    )


def _checkpoint_feature_stats(ckpt: dict[str, object], input_dim: int) -> tuple[np.ndarray, np.ndarray]:
    center = ckpt.get("feature_mean", ckpt.get("feature_center", ckpt.get("normalization_min", None)))
    scale = ckpt.get("feature_scale", ckpt.get("normalization_range", None))
    if center is None or scale is None:
        raise KeyError(
            "Checkpoint does not contain feature_mean/feature_scale metadata needed to normalize local-chart features."
        )
    center_arr = np.asarray(center, dtype=np.float32).reshape(-1)
    scale_arr = np.asarray(scale, dtype=np.float32).reshape(-1)
    if center_arr.shape[0] < input_dim or scale_arr.shape[0] < input_dim:
        raise ValueError(
            f"Checkpoint feature stats have lengths center={center_arr.shape[0]} scale={scale_arr.shape[0]}, "
            f"but input_dim={input_dim}."
        )
    return center_arr[:input_dim], np.maximum(scale_arr[:input_dim], 1.0e-12).astype(np.float32)


def _checkpoint_feature_indices(checkpoint: dict[str, object], input_dim: int) -> np.ndarray:
    """Map the current builder's raw features onto the checkpoint's learned contract."""
    stored_names = checkpoint.get("feature_names", None)
    if stored_names is not None:
        checkpoint_names = [str(name) for name in np.asarray(stored_names).reshape(-1).tolist()[:input_dim]]
        if len(checkpoint_names) == input_dim:
            current_index = {name: idx for idx, name in enumerate(LOCAL_CHART_FEATURE_NAMES)}
            missing = [name for name in checkpoint_names if name not in current_index]
            if missing:
                raise ValueError(
                    "The checkpoint expects feature names that the current geometry builder cannot produce: "
                    f"{missing}"
                )
            return np.asarray([current_index[name] for name in checkpoint_names], dtype=np.int64)
    if input_dim <= len(LOCAL_CHART_FEATURE_NAMES):
        warnings.warn(
            "Checkpoint does not contain a complete feature_names contract; assuming its inputs are the "
            f"first {input_dim} current local-chart features."
        )
        return np.arange(input_dim, dtype=np.int64)
    raise ValueError(
        f"Checkpoint expects input_dim={input_dim}, but the current geometry builder produces only "
        f"{len(LOCAL_CHART_FEATURE_NAMES)} features."
    )


def select_checkpoint_raw_features(
    raw_features: np.ndarray,
    checkpoint: dict[str, object],
    input_dim: int,
) -> np.ndarray:
    indices = _checkpoint_feature_indices(checkpoint, input_dim)
    if raw_features.ndim != 2 or raw_features.shape[1] <= int(np.max(indices)):
        raise ValueError(
            f"Generated raw feature shape {raw_features.shape} cannot satisfy checkpoint feature indices "
            f"through {int(np.max(indices))}."
        )
    return np.asarray(raw_features[:, indices], dtype=np.float32)


def align_mesh_units_to_checkpoint(mesh, checkpoint: dict[str, object], mode: str) -> float:
    mode = str(mode).lower()
    if mode not in {"auto", "none"}:
        scale = float(mode)
    elif mode == "none":
        scale = 1.0
    else:
        center, spread = _checkpoint_feature_stats(checkpoint, int(checkpoint.get("input_dim", 3)))
        reference_center = center[:3].astype(np.float64)
        reference_spread = np.maximum(spread[:3].astype(np.float64), 1.0e-8)
        mesh_center = np.asarray(mesh.bounds, dtype=np.float64).mean(axis=0)
        candidates = np.asarray([1.0, 1.0e-3, 1.0e3], dtype=np.float64)
        scores = np.asarray(
            [np.median(np.abs((mesh_center * candidate - reference_center) / reference_spread)) for candidate in candidates]
        )
        scale = float(candidates[int(np.argmin(scores))])
        if float(np.min(scores)) > 25.0:
            raise ValueError(
                "Could not align geometry units to the checkpoint coordinate distribution. "
                f"mesh_center={mesh_center.tolist()} reference_center={reference_center.tolist()} scores={scores.tolist()}. "
                "Set --geometry-unit-scale explicitly."
            )
    if scale != 1.0:
        mesh.apply_scale(scale)
    print(f"[geometry] unit_scale={scale:.9g} aligned_bounds={np.asarray(mesh.bounds).tolist()}", flush=True)
    return scale


def validate_feature_distribution(xyz_norm: np.ndarray, max_abs_p99: float) -> None:
    p99 = np.nanpercentile(np.abs(xyz_norm), 99, axis=0)
    worst = float(np.max(p99))
    if worst > float(max_abs_p99):
        worst_ids = np.argsort(p99)[-5:][::-1]
        details = [(int(i), LOCAL_CHART_FEATURE_NAMES[int(i)], float(p99[int(i)])) for i in worst_ids]
        raise ValueError(
            "Generated geometry features are far outside the bedrock training distribution: "
            f"max_abs_normalized_p99={worst:.6g}, limit={float(max_abs_p99):.6g}, worst={details}. "
            "Check geometry units, orientation, inlet/outlet detection, and directional-wall features."
        )


def _estimate_wall_distance(mesh, xyz_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        query = trimesh.proximity.ProximityQuery(mesh)
        _, distance, _ = query.on_surface(np.asarray(xyz_raw, dtype=np.float64))
        wall_distance = np.asarray(distance, dtype=np.float32)
        scale = float(np.nanpercentile(wall_distance, 95)) if np.isfinite(wall_distance).any() else 1.0
        scale = max(scale, 1.0e-6)
        wall_proximity = np.exp(-wall_distance / scale).astype(np.float32)
        return wall_distance, wall_proximity
    except Exception as exc:
        print(f"[features] warning: wall-distance query failed; using local-chart radial fallback ({exc})", flush=True)
        n = int(xyz_raw.shape[0])
        return np.full((n,), np.nan, dtype=np.float32), np.full((n,), np.nan, dtype=np.float32)


def infer_min_axis_ports(mesh, axis: str, fraction: float = 0.003) -> tuple[dict[str, object], dict[str, object]]:
    axis_idx = {"x": 0, "y": 1, "z": 2}[str(axis).lower()]
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    span = max(float(bounds[1, axis_idx] - bounds[0, axis_idx]), 1.0e-12)
    near = vertices[:, axis_idx] <= float(bounds[0, axis_idx] + max(float(fraction), 1.0e-6) * span)
    points = vertices[near]
    if points.shape[0] < 6:
        inlet, outlet, _ = geo_cluster.infer_left_ports(mesh, left_axis=axis, left_fraction=max(float(fraction), 0.05))
        return inlet, outlet
    y_mid = float(np.median(points[:, 1]))
    groups = [points[points[:, 1] < y_mid], points[points[:, 1] >= y_mid]]
    if any(group.shape[0] < 3 for group in groups):
        inlet, outlet, _ = geo_cluster.infer_left_ports(mesh, left_axis=axis, left_fraction=max(float(fraction), 0.05))
        return inlet, outlet

    ports = []
    inward = np.zeros((3,), dtype=np.float64)
    inward[axis_idx] = 1.0
    for group in groups:
        center = np.mean(group, axis=0)
        center[axis_idx] = bounds[0, axis_idx]
        transverse = np.delete(group - center.reshape(1, 3), axis_idx, axis=1)
        radius = max(float(np.percentile(np.linalg.norm(transverse, axis=1), 95)), 1.0e-8)
        ports.append(
            {
                "center": center,
                "normal": inward.copy(),
                "radius": radius,
                "area_proxy": float(np.pi * radius * radius),
                "vertex_count": int(group.shape[0]),
                "method": "minimum_axis_opening_ring",
            }
        )
    print(
        "[ports] "
        f"method=minimum_axis_opening_ring axis={axis} inlet={ports[0]['center'].tolist()} "
        f"outlet={ports[1]['center'].tolist()} radii={[float(port['radius']) for port in ports]}",
        flush=True,
    )
    return ports[0], ports[1]


def _point_clusters_from_face_geodesic(
    mesh,
    xyz_raw: np.ndarray,
    num_clusters: int,
    left_axis: str,
    left_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    inlet, outlet = infer_min_axis_ports(mesh, axis=left_axis, fraction=min(float(left_fraction), 0.003))
    source_face_ids = geo_cluster.source_faces_from_port(mesh, inlet)
    face_dist = geo_cluster.xy_geodesic_distances(mesh, source_face_ids)
    face_cluster_id, cluster_edges = geo_cluster.cluster_by_distance(face_dist, num_clusters=int(num_clusters))

    centroids = np.asarray(mesh.triangles_center, dtype=np.float32)
    tree = cKDTree(centroids)
    _, nearest_face = tree.query(np.asarray(xyz_raw, dtype=np.float32), k=1, workers=-1)
    nearest_face = nearest_face.astype(np.int64)
    point_cluster_id = face_cluster_id[nearest_face].astype(np.int32)
    point_distance = face_dist[nearest_face].astype(np.float32)
    point_distance[~np.isfinite(point_distance)] = np.nan
    return (
        point_cluster_id,
        point_distance,
        cluster_edges.astype(np.float32),
        np.asarray(inlet["center"], dtype=np.float32),
        np.asarray(outlet["center"], dtype=np.float32),
        face_cluster_id.astype(np.int32),
    )


def local_chart_args(
    *,
    num_charts: int,
    chart_fit_points: int,
    assign_chunk_size: int,
    seed: int,
    directional_wall_chunk_size: int,
    directional_wall_missing_value: float,
    cross_section_bins: int,
    strong_constriction_ratio: float,
    high_curvature_angle_deg: float,
) -> SimpleNamespace:
    return SimpleNamespace(
        num_charts=int(num_charts),
        chart_fit_points=int(chart_fit_points),
        seed=int(seed),
        assign_chunk_size=int(assign_chunk_size),
        directional_wall_chunk_size=int(directional_wall_chunk_size),
        directional_wall_missing_value=float(directional_wall_missing_value),
        cross_section_bins=int(cross_section_bins),
        strong_constriction_ratio=float(strong_constriction_ratio),
        high_curvature_angle_deg=float(high_curvature_angle_deg),
    )


def build_canonical_finetune_atlas(
    src: SourceData,
    mesh,
    chart_args: SimpleNamespace,
    canonical_sample_points: int,
) -> tuple[dict[str, object], np.ndarray]:
    canonical_xyz, canonical_sampling_mode = local_chart_builder.sample_mesh_interior_canonical(
        mesh,
        n=int(canonical_sample_points),
        seed=int(chart_args.seed),
        chunk_size=int(chart_args.canonical_sampling_chunk_size),
        fallback_xyz=src.xyz,
    )
    canonical_wall_distance, canonical_wall_proximity = _estimate_wall_distance(mesh, canonical_xyz)
    descriptors = geometry_descriptor_vector(mesh, canonical_xyz, chart_args)
    src.geometry_descriptors = descriptors
    canonical_src = SourceData(
        group=src.group,
        name=f"{src.name}_canonical",
        path=src.path,
        xyz=canonical_xyz,
        labels=np.zeros((canonical_xyz.shape[0], 4), dtype=np.float32),
        wall_distance=canonical_wall_distance,
        wall_proximity=canonical_wall_proximity,
        directional_wall_distance=None,
        inlet_center=src.inlet_center,
        outlet_center=src.outlet_center,
        bounds_min=src.bounds_min,
        bounds_max=src.bounds_max,
        total_rows_before_filter=canonical_xyz.shape[0],
        total_rows_after_filter=canonical_xyz.shape[0],
        notes=[f"canonical fine-tune chart atlas; sampling_mode={canonical_sampling_mode}"],
        geometry_descriptors=descriptors,
    )
    coords = source_coordinates(canonical_src)
    centers = fit_chart_centers(canonical_src, coords, chart_args)
    chart_id, _ = assign_charts(canonical_src, centers, coords, chart_args.assign_chunk_size)
    atlas = {"centers": centers, "stats": chart_statistics(canonical_src, coords, chart_id, centers)}
    return atlas, descriptors


def geometry_similarity_to_checkpoint(
    descriptors: np.ndarray | None,
    checkpoint: dict[str, object],
) -> tuple[float | None, float | None]:
    if descriptors is None or "training_geometry_descriptors_normalized" not in checkpoint:
        return None, None
    center = np.asarray(checkpoint["geometry_descriptor_center"], dtype=np.float32).reshape(-1)
    scale = np.maximum(np.asarray(checkpoint["geometry_descriptor_scale"], dtype=np.float32).reshape(-1), 1.0e-8)
    training = np.asarray(checkpoint["training_geometry_descriptors_normalized"], dtype=np.float32)
    cov_inv = np.asarray(checkpoint["geometry_similarity_cov_inv"], dtype=np.float32)
    normalized = (np.asarray(descriptors, dtype=np.float32).reshape(-1) - center) / scale
    distances = []
    for row in training:
        delta = normalized - row
        distances.append(float(np.sqrt(max(float(delta @ cov_inv @ delta), 0.0))))
    distance = float(np.min(distances))
    p95 = float(checkpoint.get("geometry_similarity_distance_percentiles", {}).get("p95", 1.0))
    return distance, distance / max(p95, 1.0e-8)


def build_finetune_boundary_samples(
    mesh,
    geometry_path: Path,
    checkpoint: dict[str, object],
    input_dim: int,
    n_samples: int,
    seed: int,
    left_axis: str,
    left_fraction: float,
    port_radius_scale: float,
    inlet_velocity: list[float] | None,
    inlet_speed_mps: float | None,
    inlet_mass_flow_lpm: float,
    outlet_pressure_pa: float,
    chart_args: SimpleNamespace,
    atlas: dict[str, object],
    geometry_descriptors: np.ndarray,
    port_sample_fraction: float,
) -> dict[str, np.ndarray]:
    if n_samples <= 0:
        return {}
    inlet, outlet = infer_min_axis_ports(mesh, axis=left_axis, fraction=min(float(left_fraction), 0.003))
    inlet_center = np.asarray(inlet["center"], dtype=np.float32)
    outlet_center = np.asarray(outlet["center"], dtype=np.float32)
    inlet_radius = max(float(inlet.get("radius", 0.0)), 1.0e-8)
    outlet_radius = max(float(outlet.get("radius", 0.0)), 1.0e-8)
    axis_idx = {"x": 0, "y": 1, "z": 2}[str(left_axis).lower()]
    transverse_axes = [idx for idx in range(3) if idx != axis_idx]
    rng = np.random.default_rng(seed)
    port_n = min(int(max(0.0, float(port_sample_fraction)) * n_samples), n_samples // 2)
    wall_n = int(n_samples) - 2 * port_n
    wall_points, face_id = trimesh.sample.sample_surface(mesh, wall_n, seed=int(seed))
    wall_points = np.asarray(wall_points, dtype=np.float32)
    wall_normals = np.asarray(mesh.face_normals[np.asarray(face_id, dtype=np.int64)], dtype=np.float32)

    def sample_port_disk(center: np.ndarray, radius: float, count: int) -> np.ndarray:
        disk = np.zeros((count, 3), dtype=np.float32)
        disk[:] = center.reshape(1, 3)
        radial = np.sqrt(rng.random(count)).astype(np.float32) * float(radius)
        angle = rng.uniform(0.0, 2.0 * np.pi, count).astype(np.float32)
        disk[:, transverse_axes[0]] += radial * np.cos(angle)
        disk[:, transverse_axes[1]] += radial * np.sin(angle)
        return disk

    inlet_points = sample_port_disk(inlet_center, inlet_radius, port_n)
    outlet_points = sample_port_disk(outlet_center, outlet_radius, port_n)
    points = np.concatenate([wall_points, inlet_points, outlet_points], axis=0).astype(np.float32)
    opening_normal = np.zeros((3,), dtype=np.float32)
    opening_normal[axis_idx] = -1.0
    normals = np.concatenate(
        [
            wall_normals,
            np.repeat(opening_normal.reshape(1, 3), port_n, axis=0),
            np.repeat(opening_normal.reshape(1, 3), port_n, axis=0),
        ],
        axis=0,
    ).astype(np.float32)
    inlet_dist = np.linalg.norm(points[:, transverse_axes] - inlet_center[transverse_axes].reshape(1, 2), axis=1)
    outlet_dist = np.linalg.norm(points[:, transverse_axes] - outlet_center[transverse_axes].reshape(1, 2), axis=1)
    axis_span = max(float(mesh.bounds[1, axis_idx] - mesh.bounds[0, axis_idx]), 1.0e-12)
    opening_plane_band = max(0.003 * axis_span, 1.0e-6)
    opening_plane_mask = points[:, axis_idx] <= float(mesh.bounds[0, axis_idx] + opening_plane_band)
    inlet_mask = opening_plane_mask & (inlet_dist <= float(port_radius_scale) * inlet_radius)
    outlet_mask = opening_plane_mask & (outlet_dist <= float(port_radius_scale) * outlet_radius)
    boundary_type = np.ones((points.shape[0],), dtype=np.int32)
    boundary_type[inlet_mask] = 2
    boundary_type[outlet_mask] = 3

    if inlet_velocity is not None:
        velocity = np.asarray(inlet_velocity, dtype=np.float32).reshape(3)
    else:
        speed = inlet_speed_mps
        if speed is None:
            area = float(inlet.get("area_proxy", np.pi * inlet_radius * inlet_radius))
            speed = float(inlet_mass_flow_lpm) * 1.0e-3 / 60.0 / max(area, 1.0e-12)
        direction = np.asarray(inlet["normal"], dtype=np.float32)
        direction /= max(float(np.linalg.norm(direction)), 1.0e-12)
        velocity = direction * float(speed)
    velocity_target = np.zeros((points.shape[0], 3), dtype=np.float32)
    velocity_target[inlet_mask] = velocity.reshape(1, 3)
    pressure_target = np.full((points.shape[0], 1), np.nan, dtype=np.float32)
    pressure_target[outlet_mask, 0] = float(outlet_pressure_pa)
    inlet_direction = velocity / max(float(np.linalg.norm(velocity)), 1.0e-12)
    flow_direction = np.zeros((points.shape[0], 3), dtype=np.float32)
    flow_direction[inlet_mask] = inlet_direction.reshape(1, 3)
    flow_direction[outlet_mask] = -inlet_direction.reshape(1, 3)
    port_area = np.zeros((points.shape[0], 1), dtype=np.float32)
    port_area[inlet_mask, 0] = float(inlet.get("area_proxy", np.pi * inlet_radius * inlet_radius))
    port_area[outlet_mask, 0] = float(outlet.get("area_proxy", np.pi * outlet_radius * outlet_radius))

    boundary_src = SourceData(
        group="finetune",
        name=f"{geometry_path.stem}_boundary",
        path=str(geometry_path),
        xyz=points,
        labels=np.zeros((points.shape[0], 4), dtype=np.float32),
        wall_distance=np.where(boundary_type == 1, 0.0, np.nan).astype(np.float32),
        wall_proximity=np.where(boundary_type == 1, 1.0, np.nan).astype(np.float32),
        directional_wall_distance=None,
        inlet_center=inlet_center,
        outlet_center=outlet_center,
        bounds_min=np.asarray(mesh.bounds[0], dtype=np.float32),
        bounds_max=np.asarray(mesh.bounds[1], dtype=np.float32),
        total_rows_before_filter=points.shape[0],
        total_rows_after_filter=points.shape[0],
        notes=["unlabeled fine-tune boundary samples"],
        geometry_descriptors=geometry_descriptors,
    )
    raw_features, _, _ = build_local_chart_features(boundary_src, chart_args, atlas=atlas)
    raw_features = select_checkpoint_raw_features(raw_features, checkpoint, input_dim)
    feature_center, feature_scale = _checkpoint_feature_stats(checkpoint, input_dim)
    filled = np.where(np.isfinite(raw_features), raw_features, feature_center.reshape(1, -1)).astype(np.float32)
    features = ((filled - feature_center.reshape(1, -1)) / feature_scale.reshape(1, -1)).astype(np.float32)
    print(
        "[boundary] "
        f"samples={points.shape[0]} wall={int(np.count_nonzero(boundary_type == 1))} "
        f"inlet={int(np.count_nonzero(inlet_mask))} outlet={int(np.count_nonzero(outlet_mask))} "
        f"reserved_port_samples={port_n} inlet_velocity={velocity.tolist()} outlet_pressure={float(outlet_pressure_pa):.6g}",
        flush=True,
    )
    return {
        "features": features,
        "type": boundary_type,
        "normals": normals,
        "velocity_target": velocity_target,
        "pressure_target": pressure_target,
        "flow_direction": flow_direction,
        "port_area": port_area,
        "inlet_center": inlet_center,
        "outlet_center": outlet_center,
    }


def load_local_chart_geodesic_geometry_samples(
    geometry_npz: str | None,
    stl: str | None,
    step: str | None,
    checkpoint: dict[str, object],
    input_dim: int,
    normalization: str,
    n_inside: int,
    max_points: int,
    seed: int,
    interior_chunk_size: int,
    step_tessellation_tolerance: float,
    num_clusters: int,
    left_axis: str,
    left_fraction: float,
    num_charts: int,
    chart_fit_points: int,
    assign_chunk_size: int,
    directional_wall_chunk_size: int,
    directional_wall_missing_value: float,
    boundary_surface_samples: int,
    boundary_left_axis: str,
    boundary_left_fraction: float,
    boundary_port_radius_scale: float,
    boundary_port_sample_fraction: float,
    boundary_inlet_velocity: list[float] | None,
    boundary_inlet_speed_mps: float | None,
    boundary_inlet_mass_flow_lpm: float,
    boundary_outlet_pressure_pa: float,
    geometry_unit_scale: str,
    max_abs_feature_p99: float,
    output_dir: Path | None = None,
    non_watertight_strategy: str = "error",
    sampling_workers: int = 0,
) -> GeometrySamples:
    if input_dim <= 3:
        data = load_geometry_samples(
            geometry_npz=geometry_npz,
            stl=stl,
            step=step,
            normalization=normalization,
            n_inside=n_inside,
            max_points=max_points,
            seed=seed,
            interior_chunk_size=interior_chunk_size,
            step_tessellation_tolerance=step_tessellation_tolerance,
            non_watertight_strategy=non_watertight_strategy,
            sampling_workers=sampling_workers,
        )
        if data.cluster_id is None and (stl or step):
            path = Path(stl or step).expanduser().resolve()
            mesh = geo_cluster.load_mesh(path, step_tolerance=step_tessellation_tolerance)
            cluster_id, geo_dist, _, inlet, outlet, _ = _point_clusters_from_face_geodesic(
                mesh, data.xyz_raw, num_clusters, left_axis, left_fraction
            )
            data.cluster_id = cluster_id
            data.geodesic_distance = geo_dist
            data.inlet_center = inlet
            data.outlet_center = outlet
        return data

    supplied = [bool(geometry_npz), bool(stl), bool(step)]
    if sum(supplied) != 1:
        raise ValueError("Provide exactly one of --geometry-npz, --stl, or --step.")

    feature_center, feature_scale = _checkpoint_feature_stats(checkpoint, input_dim)
    geometry_descriptors = None

    if geometry_npz:
        path = Path(geometry_npz).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Geometry NPZ not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            if "enriched_features" in data:
                xyz_norm = np.asarray(data["enriched_features"], dtype=np.float32)
                raw_features = np.asarray(data["raw_features"], dtype=np.float32) if "raw_features" in data else None
                if xyz_norm.shape[1] != input_dim:
                    if raw_features is None:
                        raise ValueError(
                            f"{path} has enriched_features dimension {xyz_norm.shape[1]}, but checkpoint expects "
                            f"{input_dim}, and raw_features are unavailable for checkpoint feature selection."
                        )
                    raw_features = select_checkpoint_raw_features(raw_features, checkpoint, input_dim)
                    filled = np.where(
                        np.isfinite(raw_features), raw_features, feature_center.reshape(1, -1)
                    ).astype(np.float32)
                    xyz_norm = (
                        (filled - feature_center.reshape(1, -1)) / feature_scale.reshape(1, -1)
                    ).astype(np.float32)
                elif raw_features is not None and raw_features.shape[1] != input_dim:
                    raw_features = select_checkpoint_raw_features(raw_features, checkpoint, input_dim)
                xyz_raw = (
                    raw_features[:, :3].astype(np.float32)
                    if raw_features is not None
                    else np.asarray(data["raw_features"], dtype=np.float32)[:, :3]
                    if "raw_features" in data
                    else xyz_norm[:, :3].astype(np.float32)
                )
                cluster_id = np.asarray(data["cluster_id"], dtype=np.int32) if "cluster_id" in data else None
                geo_dist = np.asarray(data["xy_geodesic_distance"], dtype=np.float32) if "xy_geodesic_distance" in data else None
                geometry_descriptors = (
                    np.asarray(data["geometry_descriptors"], dtype=np.float32).reshape(-1)
                    if "geometry_descriptors" in data
                    else None
                )
                boundary = {
                    "features": np.asarray(data["boundary_features"], dtype=np.float32),
                    "type": np.asarray(data["boundary_type"], dtype=np.int32),
                    "velocity_target": np.asarray(data["boundary_velocity_target"], dtype=np.float32),
                    "pressure_target": np.asarray(data["boundary_pressure_target"], dtype=np.float32),
                    "flow_direction": np.asarray(data["boundary_flow_direction"], dtype=np.float32)
                    if "boundary_flow_direction" in data
                    else np.zeros((np.asarray(data["boundary_features"]).shape[0], 3), dtype=np.float32),
                    "port_area": np.asarray(data["boundary_port_area"], dtype=np.float32)
                    if "boundary_port_area" in data
                    else np.zeros((np.asarray(data["boundary_features"]).shape[0], 1), dtype=np.float32),
                } if "boundary_features" in data else {}
                if boundary and boundary["features"].shape[1] != input_dim:
                    if "boundary_raw_features" not in data:
                        raise ValueError(
                            f"{path} has boundary_features dimension {boundary['features'].shape[1]}, but checkpoint "
                            f"expects {input_dim}, and boundary_raw_features are unavailable."
                        )
                    boundary_raw = select_checkpoint_raw_features(
                        np.asarray(data["boundary_raw_features"], dtype=np.float32), checkpoint, input_dim
                    )
                    boundary_filled = np.where(
                        np.isfinite(boundary_raw), boundary_raw, feature_center.reshape(1, -1)
                    ).astype(np.float32)
                    boundary["features"] = (
                        (boundary_filled - feature_center.reshape(1, -1)) / feature_scale.reshape(1, -1)
                    ).astype(np.float32)
                norm_min = feature_center
                norm_range = feature_scale
                source = str(path)
            else:
                raise KeyError(
                    f"{path} does not contain enriched_features. For local-chart checkpoints, use STL/STEP here "
                    "or provide a prebuilt local-chart enriched NPZ."
                )
    else:
        path = Path(stl or step).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Geometry file not found: {path}")
        mesh = geo_cluster.load_mesh(path, step_tolerance=float(step_tessellation_tolerance))
        mesh = _repair_mesh_for_interior_sampling(mesh, source=str(path))
        align_mesh_units_to_checkpoint(mesh, checkpoint, geometry_unit_scale)
        local_chart_builder._GEOMETRY_MESH_CACHE[str(path)] = mesh
        xyz_raw, sampling_mode = sample_mesh_interior(
            mesh,
            n=int(n_inside),
            seed=seed,
            chunk_size=interior_chunk_size,
            non_watertight_strategy=non_watertight_strategy,
            workers=sampling_workers,
        )
        if max_points > 0 and xyz_raw.shape[0] > max_points:
            rng = np.random.default_rng(seed)
            idx = rng.choice(xyz_raw.shape[0], size=int(max_points), replace=False)
            xyz_raw = xyz_raw[idx]
            print(f"[geometry] sampled {max_points} points from loaded geometry", flush=True)

        cluster_id, geo_dist, cluster_edges, inlet_center, outlet_center, face_cluster_id = _point_clusters_from_face_geodesic(
            mesh, xyz_raw, num_clusters, left_axis, left_fraction
        )
        wall_distance, wall_proximity = _estimate_wall_distance(mesh, xyz_raw)
        src = SourceData(
            group="finetune",
            name=path.stem,
            path=str(path),
            xyz=xyz_raw.astype(np.float32),
            labels=np.zeros((xyz_raw.shape[0], 4), dtype=np.float32),
            wall_distance=wall_distance,
            wall_proximity=wall_proximity,
            directional_wall_distance=None,
            inlet_center=inlet_center,
            outlet_center=outlet_center,
            bounds_min=np.asarray(mesh.bounds[0], dtype=np.float32),
            bounds_max=np.asarray(mesh.bounds[1], dtype=np.float32),
            total_rows_before_filter=int(xyz_raw.shape[0]),
            total_rows_after_filter=int(xyz_raw.shape[0]),
            notes=["label-less fine-tune geometry sampled from mesh"],
        )
        canonical_num_charts = int(checkpoint.get("canonical_num_charts", num_charts))
        canonical_chart_fit_points = int(checkpoint.get("canonical_chart_fit_points", chart_fit_points))
        chart_args = local_chart_args(
            num_charts=canonical_num_charts,
            chart_fit_points=canonical_chart_fit_points,
            seed=seed,
            assign_chunk_size=assign_chunk_size,
            directional_wall_chunk_size=directional_wall_chunk_size,
            directional_wall_missing_value=directional_wall_missing_value,
            cross_section_bins=int(checkpoint.get("canonical_cross_section_bins", 256)),
            strong_constriction_ratio=float(checkpoint.get("canonical_strong_constriction_ratio", 0.75)),
            high_curvature_angle_deg=float(checkpoint.get("canonical_high_curvature_angle_deg", 30.0)),
        )
        chart_args.canonical_sampling_chunk_size = int(checkpoint.get("canonical_sampling_chunk_size", 500000))
        canonical_sample_points = int(checkpoint.get("canonical_sample_points", 250000))
        atlas, geometry_descriptors = build_canonical_finetune_atlas(
            src,
            mesh,
            chart_args,
            canonical_sample_points=max(canonical_sample_points, int(num_charts)),
        )
        raw_features, chart_id, chart_meta = build_local_chart_features(src, chart_args, atlas=atlas)
        raw_features = select_checkpoint_raw_features(raw_features, checkpoint, input_dim)
        filled = np.where(np.isfinite(raw_features), raw_features, feature_center.reshape(1, -1)).astype(np.float32)
        xyz_norm = ((filled - feature_center.reshape(1, -1)) / feature_scale.reshape(1, -1)).astype(np.float32)
        validate_feature_distribution(xyz_norm, max_abs_feature_p99)
        norm_min = feature_center
        norm_range = feature_scale
        source = str(path)
        print(
            "[features] "
            f"built local-chart features rows={xyz_norm.shape[0]} input_dim={xyz_norm.shape[1]} "
            f"num_charts={num_charts} chart_meta={chart_meta}",
            flush=True,
        )
        boundary = build_finetune_boundary_samples(
            mesh=mesh,
            geometry_path=path,
            checkpoint=checkpoint,
            input_dim=input_dim,
            n_samples=boundary_surface_samples,
            seed=seed + 7919,
            left_axis=boundary_left_axis,
            left_fraction=boundary_left_fraction,
            port_radius_scale=boundary_port_radius_scale,
            port_sample_fraction=boundary_port_sample_fraction,
            inlet_velocity=boundary_inlet_velocity,
            inlet_speed_mps=boundary_inlet_speed_mps,
            inlet_mass_flow_lpm=boundary_inlet_mass_flow_lpm,
            outlet_pressure_pa=boundary_outlet_pressure_pa,
            chart_args=chart_args,
            atlas=atlas,
            geometry_descriptors=geometry_descriptors,
        )

        if output_dir is not None:
            cluster_out_dir = Path(output_dir).expanduser().resolve()
            cluster_out_dir.mkdir(parents=True, exist_ok=True)
            out_cluster_npz = cluster_out_dir / f"geodesic_clusters_k{int(num_clusters)}.npz"
            np.savez_compressed(
                out_cluster_npz,
                vertices=np.asarray(mesh.vertices, dtype=np.float32),
                faces=np.asarray(mesh.faces, dtype=np.int32),
                face_cluster_id=face_cluster_id,
                point_cluster_id=cluster_id,
                point_xy_geodesic_distance=geo_dist,
                cluster_edges=cluster_edges,
                inlet_center=inlet_center,
                outlet_center=outlet_center,
                chart_id=chart_id.astype(np.int32),
            )
            print(f"[cluster] wrote {out_cluster_npz}", flush=True)
            if geo_cluster.go is not None:
                out_cluster_html = cluster_out_dir / f"geodesic_clusters_k{int(num_clusters)}.html"
                geo_cluster.write_plot(mesh, face_cluster_id, {"center": inlet_center, "radius": 0.0}, {"center": outlet_center, "radius": 0.0}, out_cluster_html)
                print(f"[cluster] wrote {out_cluster_html}", flush=True)
            else:
                print("[cluster] plotly unavailable; skipped colored cluster HTML plot", flush=True)

    finite = np.isfinite(xyz_norm).all(axis=1) & np.isfinite(xyz_raw).all(axis=1)
    xyz_norm = xyz_norm[finite]
    xyz_raw = xyz_raw[finite]
    cluster_id = cluster_id[finite] if cluster_id is not None else None
    geo_dist = geo_dist[finite] if geo_dist is not None else None
    if xyz_norm.shape[0] == 0:
        raise ValueError("No finite geometry samples were loaded.")

    geometry_bounds = np.asarray(
        [xyz_raw[:, 0].min(), xyz_raw[:, 0].max(), xyz_raw[:, 1].min(), xyz_raw[:, 1].max(), xyz_raw[:, 2].min(), xyz_raw[:, 2].max()],
        dtype=np.float32,
    )
    similarity_distance, similarity_ratio = geometry_similarity_to_checkpoint(geometry_descriptors, checkpoint)
    print(
        "[geometry] "
        f"source={source} n={xyz_norm.shape[0]} input_dim={xyz_norm.shape[1]} bounds={geometry_bounds.tolist()} "
        f"clusters={None if cluster_id is None else np.bincount(np.maximum(cluster_id, 0), minlength=int(num_clusters)).tolist()}",
        flush=True,
    )
    return GeometrySamples(
        xyz_raw=xyz_raw.astype(np.float32),
        xyz_norm=xyz_norm.astype(np.float32),
        normalization_min=norm_min.astype(np.float32),
        normalization_range=norm_range.astype(np.float32),
        geometry_bounds=geometry_bounds,
        source=source,
        sampling_mode=sampling_mode if "sampling_mode" in locals() else "prebuilt_enriched_npz",
        cluster_id=cluster_id.astype(np.int32) if cluster_id is not None else None,
        geodesic_distance=geo_dist.astype(np.float32) if geo_dist is not None else None,
        inlet_center=inlet_center if "inlet_center" in locals() else None,
        outlet_center=outlet_center if "outlet_center" in locals() else None,
        boundary_features=boundary.get("features") if "boundary" in locals() else None,
        boundary_type=boundary.get("type") if "boundary" in locals() else None,
        boundary_velocity_target=boundary.get("velocity_target") if "boundary" in locals() else None,
        boundary_pressure_target=boundary.get("pressure_target") if "boundary" in locals() else None,
        boundary_flow_direction=boundary.get("flow_direction") if "boundary" in locals() else None,
        boundary_port_area=boundary.get("port_area") if "boundary" in locals() else None,
        geometry_descriptors=geometry_descriptors,
        geometry_similarity_distance=similarity_distance,
        geometry_similarity_ratio=similarity_ratio,
    )


def build_model(
    input_dim: int,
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
            input_dim,
            output_dim,
            hidden=hidden,
            layers=layers,
            activation=activation,
            num_frequencies=fourier_features,
            max_frequency=fourier_max_frequency,
        ).to(device)
    return MLP(input_dim, output_dim, hidden=hidden, layers=layers, activation=activation).to(device)


def infer_checkpoint_arch(
    ckpt: dict[str, object],
    hidden: int,
    layers: int,
    fourier_features: int,
    fourier_max_frequency: float,
) -> tuple[int, int, int, float]:
    model_state = ckpt.get("model", {})
    if not isinstance(model_state, dict):
        return hidden, layers, fourier_features, fourier_max_frequency
    linear_weights = [
        (name, tensor)
        for name, tensor in model_state.items()
        if str(name).startswith("mlp.net.") and str(name).endswith(".weight") and hasattr(tensor, "ndim") and tensor.ndim == 2
    ]
    if linear_weights:
        linear_weights.sort(key=lambda item: int(str(item[0]).split(".")[2]))
        inferred_hidden = int(linear_weights[0][1].shape[0])
        inferred_layers = max(1, len(linear_weights) - 1)
        hidden = inferred_hidden
        layers = inferred_layers
    frequencies = model_state.get("frequencies")
    if frequencies is not None and hasattr(frequencies, "numel"):
        fourier_features = int(frequencies.numel())
        if fourier_features > 0:
            fourier_max_frequency = float(torch.as_tensor(frequencies).detach().cpu().reshape(-1)[-1])
    return hidden, layers, fourier_features, fourier_max_frequency


def parameter_drift_loss(model: torch.nn.Module, reference: dict[str, torch.Tensor]) -> torch.Tensor:
    pieces = []
    for name, param in model.named_parameters():
        if name in reference:
            pieces.append(torch.mean((param - reference[name]).square()))
    if not pieces:
        return next(model.parameters()).new_tensor(0.0)
    return torch.stack(pieces).mean()


def scalar_drift_loss(module: torch.nn.Module, reference: dict[str, torch.Tensor]) -> torch.Tensor:
    pieces = []
    for name, param in module.named_parameters():
        if name in reference:
            pieces.append(torch.mean((param - reference[name]).square()))
    if not pieces:
        return next(module.parameters()).new_tensor(0.0)
    return torch.stack(pieces).mean()


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    pressure_head: SourcePressureDropHead,
    data: GeometrySamples,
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
    out_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    model.eval()
    pressure_head.eval()
    source_id_np = np.zeros((data.xyz_norm.shape[0], 1), dtype=np.float32)
    pressure_outlet = torch.zeros((1,), dtype=torch.float32, device=device)
    loader = make_loader(data.xyz_norm, source_id_np, batch_size=batch_size, workers=workers, shuffle=False)
    fields: dict[str, list[np.ndarray]] = {
        "u": [],
        "v": [],
        "w": [],
        "p": [],
        "k": [],
        "epsilon": [],
        "temperature": [],
        "rho": [],
        "mu": [],
        "nu": [],
        "nu_t": [],
        "nu_eff": [],
        "turbulent_viscosity_ratio": [],
        "pr": [],
        "pressure_shape": [],
        "delta_p": [],
    }
    for coords, source_id in loader:
        coords = coords.to(device, non_blocking=True)
        source_id = source_id.to(device, non_blocking=True).reshape(-1).long()
        decoded = decode_starccm_output(
            model,
            coords,
            source_id,
            pressure_head,
            pressure_outlet,
            label_mean,
            label_scale,
            physics_cfg,
            tke_scale=tke_scale,
            tdr_scale=tdr_scale,
            temperature_scale=temperature_scale,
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
        "pressure_shape": merged["pressure_shape"],
        "delta_p": merged["delta_p"],
        "dynamic_pressure": dynamic_pressure,
        "total_pressure": total_pressure,
        "pressure": total_pressure,
        "speed_uvw": speed,
        "turbulent_kinetic_energy": merged["k"],
        "turbulent_dissipation_rate": merged["epsilon"],
        "temperature": merged["temperature"],
        "density": merged["rho"],
        "dynamic_viscosity": merged["mu"],
        "kinematic_viscosity": merged["nu"],
        "turbulent_viscosity": merged["rho"] * merged["nu_t"],
        "turbulent_kinematic_viscosity": merged["nu_t"],
        "effective_viscosity": merged["rho"] * merged["nu_eff"],
        "effective_kinematic_viscosity": merged["nu_eff"],
        "turbulent_viscosity_ratio": merged["turbulent_viscosity_ratio"],
        "prandtl_number": merged["pr"],
        "normalization_min": data.normalization_min,
        "normalization_range": data.normalization_range,
        "geometry_bounds": data.geometry_bounds,
        "label_mean": label_mean.detach().cpu().numpy().astype(np.float32),
        "label_scale": label_scale.detach().cpu().numpy().astype(np.float32),
        "source_geometry": np.asarray(data.source),
        "transient": np.asarray(False),
        "output_order": np.asarray(OUTPUT_NAMES),
    }
    if data.cluster_id is not None:
        pred_data["geodesic_cluster_id"] = data.cluster_id.astype(np.int32)
    if data.geodesic_distance is not None:
        pred_data["xy_geodesic_distance"] = data.geodesic_distance.astype(np.float32)
    if save_npz:
        out_npz = out_dir / "physics_only_finetune_prediction.npz"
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
        "turbulent_kinetic_energy": np.asarray(data["turbulent_kinetic_energy"], dtype=np.float32),
        "turbulent_dissipation_rate": np.asarray(data["turbulent_dissipation_rate"], dtype=np.float32),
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
        png = out_dir / f"physics_only_finetune_{name}_scatter3d.png"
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
            html = out_dir / f"physics_only_finetune_{name}_scatter3d.html"
            fig_html = go.Figure(
                data=[
                    go.Scatter3d(
                        x=xyz_p[:, 0],
                        y=xyz_p[:, 1],
                        z=xyz_p[:, 2],
                        customdata=values_p,
                        mode="markers",
                        marker=dict(size=2, color=values_p, colorscale="Turbo", opacity=0.85, colorbar=dict(title=name)),
                        hovertemplate=(
                            "x=%{x:.6g}<br>"
                            "y=%{y:.6g}<br>"
                            "z=%{z:.6g}<br>"
                            f"{name}=%{{customdata:.6g}}"
                            "<extra></extra>"
                        ),
                    )
                ]
            )
            fig_html.update_layout(title=name, scene=dict(aspectmode="data"))
            fig_html.write_html(str(html))
            print(f"[plot] wrote {html}", flush=True)


def write_prediction_summary(path: Path, pred: dict[str, np.ndarray]) -> None:
    rows = []
    for name in [
        "u",
        "v",
        "w",
        "p",
        "speed_uvw",
        "total_pressure",
        "turbulent_kinetic_energy",
        "turbulent_dissipation_rate",
        "temperature",
        "turbulent_viscosity_ratio",
    ]:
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


def write_pressure_drop_summary(
    path: Path,
    pred: dict[str, np.ndarray],
    axis: str,
    slice_fraction: float,
    inlet_side: str,
    inlet_center: list[float] | tuple[float, ...] | np.ndarray | None = None,
    outlet_center: list[float] | tuple[float, ...] | np.ndarray | None = None,
    box_half_widths: list[float] | tuple[float, ...] | np.ndarray | None = None,
) -> None:
    if axis not in {"x", "y", "z"}:
        raise ValueError(f"pressure_drop axis must be x, y, or z, got {axis!r}")
    if inlet_side not in {"min", "max"}:
        raise ValueError(f"pressure_drop inlet_side must be min or max, got {inlet_side!r}")
    if not (0.0 < float(slice_fraction) <= 0.5):
        raise ValueError(f"pressure_drop slice_fraction must be in (0, 0.5], got {slice_fraction}")

    xyz = np.asarray(pred["xyz_raw"], dtype=np.float32)
    coord_min = float("nan")
    coord_max = float("nan")
    thickness = float("nan")
    mode = "axis_slabs"
    fallback_reason = ""
    requested_box_counts = None

    axis_index = {"x": 0, "y": 1, "z": 2}[axis]
    coord = xyz[:, axis_index]
    coord_min = float(np.min(coord))
    coord_max = float(np.max(coord))
    span = max(coord_max - coord_min, 1.0e-12)
    thickness = max(float(slice_fraction) * span, 1.0e-12)

    def make_axis_slab_masks() -> tuple[np.ndarray, np.ndarray]:
        min_mask = coord <= coord_min + thickness
        max_mask = coord >= coord_max - thickness
        if inlet_side == "min":
            return min_mask, max_mask
        return max_mask, min_mask

    if inlet_center is not None or outlet_center is not None or box_half_widths is not None:
        if inlet_center is None or outlet_center is None or box_half_widths is None:
            raise ValueError("pressure_drop inlet_center, outlet_center, and box_half_widths must be set together")
        inlet_center_arr = np.asarray(inlet_center, dtype=np.float32).reshape(1, 3)
        outlet_center_arr = np.asarray(outlet_center, dtype=np.float32).reshape(1, 3)
        box_half_widths_arr = np.asarray(box_half_widths, dtype=np.float32).reshape(1, 3)
        if np.any(box_half_widths_arr <= 0.0):
            raise ValueError(f"pressure_drop box_half_widths must be positive, got {box_half_widths}")
        inlet_mask = (np.abs(xyz - inlet_center_arr) <= box_half_widths_arr).all(axis=1)
        outlet_mask = (np.abs(xyz - outlet_center_arr) <= box_half_widths_arr).all(axis=1)
        mode = "coordinate_boxes"
        requested_box_counts = (int(np.count_nonzero(inlet_mask)), int(np.count_nonzero(outlet_mask)))
        if requested_box_counts[0] == 0 or requested_box_counts[1] == 0:
            fallback_reason = (
                "configured coordinate_boxes selected no points; "
                f"requested_inlet_n={requested_box_counts[0]} requested_outlet_n={requested_box_counts[1]}"
            )
            print(
                "[pressure_drop] "
                f"{fallback_reason}. Falling back to {axis}-axis slabs over geometry bounds "
                f"[{coord_min:.6g}, {coord_max:.6g}] with slice_fraction={slice_fraction}.",
                flush=True,
            )
            inlet_mask, outlet_mask = make_axis_slab_masks()
            mode = "axis_slabs_fallback_from_empty_coordinate_boxes"
    else:
        inlet_mask, outlet_mask = make_axis_slab_masks()

    rows = []
    for name in ["static_pressure", "total_pressure"]:
        values = np.asarray(pred[name], dtype=np.float32)
        inlet_values = values[inlet_mask]
        outlet_values = values[outlet_mask]
        if inlet_values.size == 0 or outlet_values.size == 0:
            raise ValueError(
                f"Pressure-drop slice selected no points for {name}: "
                f"inlet_n={inlet_values.size} outlet_n={outlet_values.size} axis={axis} slice_fraction={slice_fraction}"
            )
        inlet_mean = float(np.mean(inlet_values))
        outlet_mean = float(np.mean(outlet_values))
        rows.append(
            {
                "field": name,
                "mode": mode,
                "axis": axis,
                "inlet_side": inlet_side,
                "slice_fraction": float(slice_fraction),
                "slice_thickness": thickness,
                "axis_min": coord_min,
                "axis_max": coord_max,
                "inlet_center": "" if inlet_center is None else [float(x) for x in np.asarray(inlet_center).reshape(-1)],
                "outlet_center": "" if outlet_center is None else [float(x) for x in np.asarray(outlet_center).reshape(-1)],
                "box_half_widths": "" if box_half_widths is None else [float(x) for x in np.asarray(box_half_widths).reshape(-1)],
                "fallback_reason": fallback_reason,
                "requested_box_inlet_n": "" if requested_box_counts is None else requested_box_counts[0],
                "requested_box_outlet_n": "" if requested_box_counts is None else requested_box_counts[1],
                "inlet_n": int(inlet_values.size),
                "outlet_n": int(outlet_values.size),
                "inlet_mean": inlet_mean,
                "outlet_mean": outlet_mean,
                "pressure_drop_inlet_minus_outlet": inlet_mean - outlet_mean,
            }
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def low_x_y_split_masks(xs: np.ndarray, ys: np.ndarray):
    xmin = float(np.min(xs))
    x_span = max(float(np.max(xs) - xmin), 1.0e-12)
    best = None
    for frac in [0.02, 0.05, 0.10, 0.15, 0.25]:
        band = frac * x_span
        low_x_mask = xs <= (xmin + band)
        if not np.any(low_x_mask):
            continue
        y_mid = float(np.median(ys[low_x_mask]))
        inlet_mask = low_x_mask & (ys < y_mid)
        outlet_mask = low_x_mask & (ys >= y_mid)
        best = (inlet_mask, outlet_mask, band, y_mid, frac)
        if np.any(inlet_mask) and np.any(outlet_mask):
            return best
    return best


def write_prediction_csv(path: Path, pred: dict[str, np.ndarray]) -> None:
    xyz = np.asarray(pred["xyz_raw"], dtype=np.float32)
    fields = [
        "u",
        "v",
        "w",
        "speed_uvw",
        "static_pressure",
        "total_pressure",
        "dynamic_pressure",
        "pressure_shape",
        "delta_p",
    ]
    optional = ["geodesic_cluster_id", "xy_geodesic_distance"]
    headers = ["x", "y", "z"] + fields + [name for name in optional if name in pred]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        arrays = [np.asarray(pred[name]).reshape(-1) for name in fields]
        arrays.extend(np.asarray(pred[name]).reshape(-1) for name in optional if name in pred)
        for i in range(xyz.shape[0]):
            writer.writerow([float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2])] + [float(arr[i]) for arr in arrays])
    print(f"[infer] wrote {path}", flush=True)


def write_case1_style_pressure_drop_txt(path: Path, pred: dict[str, np.ndarray], rho: float) -> None:
    xyz = np.asarray(pred["xyz_raw"], dtype=np.float32)
    p_total = np.asarray(pred["total_pressure"], dtype=np.float32)
    xs, ys = xyz[:, 0], xyz[:, 1]
    split = low_x_y_split_masks(xs, ys)
    if split is None:
        inlet_mask = np.zeros_like(xs, dtype=bool)
        outlet_mask = np.zeros_like(xs, dtype=bool)
        inlet_label = "unavailable"
        outlet_label = "unavailable"
    else:
        inlet_mask, outlet_mask, inlet_band, y_mid, frac = split
        xmin = float(np.min(xs))
        inlet_label = f"x <= {xmin + inlet_band:.6g}, y < {y_mid:.6g} (low-y left port, x_fraction={frac:.3g})"
        outlet_label = f"x <= {xmin + inlet_band:.6g}, y >= {y_mid:.6g} (high-y left port, x_fraction={frac:.3g})"
        if not np.any(inlet_mask) or not np.any(outlet_mask):
            xmax = float(np.max(xs))
            band = 0.05 * max(xmax - xmin, 1.0e-12)
            inlet_mask = xs <= (xmin + band)
            outlet_mask = xs >= (xmax - band)
            inlet_label = f"x <= {xmin + band:.6g}"
            outlet_label = f"x >= {xmax - band:.6g}"

    def finite_mean(values: np.ndarray) -> float:
        finite = np.isfinite(values)
        return float(np.mean(values[finite])) if np.any(finite) else float("nan")

    inlet_values = p_total[inlet_mask]
    outlet_values = p_total[outlet_mask]
    p_in = finite_mean(inlet_values)
    p_out = finite_mean(outlet_values)
    drop = p_in - p_out
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.write(f"file: {pred.get('source_geometry', '')}\n")
        file.write("pressure_field: total_pressure\n")
        file.write("source_pressure_field: static_pressure + 0.5*rho*|V|^2\n")
        file.write(f"rho: {float(rho):.12g}\n")
        file.write("region_pressure_method: point_average_total_pressure\n")
        file.write("\ninlet region:\n")
        file.write(f"  {inlet_label}\n")
        file.write(f"  points_in_region: {int(np.count_nonzero(inlet_mask))}\n")
        file.write(f"  valid_pressure_points: {int(np.count_nonzero(np.isfinite(inlet_values)))}\n")
        file.write(f"  average_total_pressure_inlet: {p_in:.12g}\n")
        file.write(f"  pressure_bar: {p_in / 100000.0:.6f}\n")
        file.write("\noutlet region:\n")
        file.write(f"  {outlet_label}\n")
        file.write(f"  points_in_region: {int(np.count_nonzero(outlet_mask))}\n")
        file.write(f"  valid_pressure_points: {int(np.count_nonzero(np.isfinite(outlet_values)))}\n")
        file.write(f"  average_total_pressure_outlet: {p_out:.12g}\n")
        file.write(f"  pressure_bar: {p_out / 100000.0:.6f}\n")
        file.write(f"\npressure_drop (inlet - outlet): {drop:.12g}\n")
        file.write(f"pressure_drop_bar: {drop / 100000.0:.6f}\n")
    print(f"[pressure_drop] wrote {path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a STAR-CCM-informed 3D PINN on new geometry using physics only.")
    parser.add_argument("--config", default=DEFAULT_PRESSURE_DECOMP_FINETUNE_CONFIG)
    parser.add_argument("--checkpoint", required=True, help="Supervised checkpoint to fine-tune from.")
    parser.add_argument("--geometry-npz", default=None, help="Generated geometry NPZ with inside_norm/inside_raw or xyz_norm/xyz_raw.")
    parser.add_argument("--stl", default=None, help="Watertight STL to sample for interior physics points.")
    parser.add_argument("--step", default=None, help="STEP file to tessellate and sample. Requires cadquery.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--output-checkpoint", default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--normalization", choices=["axis", "isotropic"], default=None)
    parser.add_argument("--n-inside", type=int, default=None, help="Interior points to sample from STL/STEP.")
    parser.add_argument("--max-points", type=int, default=None, help="Subsample loaded/sampled geometry points. <=0 uses all.")
    parser.add_argument("--interior-chunk-size", type=int, default=None)
    parser.add_argument("--sampling-workers", type=int, default=None, help="CPU processes for STL/STEP sampling. 0/1 uses serial sampling.")
    parser.add_argument("--step-tessellation-tolerance", type=float, default=None)
    parser.add_argument(
        "--geometry-unit-scale",
        default=None,
        help="Scale applied to STEP/STL coordinates before feature generation. Use auto, none, or a numeric value such as 0.001.",
    )
    parser.add_argument("--max-abs-feature-p99", type=float, default=None)
    parser.add_argument("--non-watertight-strategy", choices=["error", "surface"], default=None)
    parser.add_argument("--geodesic-clusters", type=int, default=None, help="Number of inlet-distance geodesic clusters.")
    parser.add_argument("--geodesic-cluster-steps", type=int, default=None, help="Fine-tune iterations per cluster per cycle.")
    parser.add_argument("--geodesic-cycles", type=int, default=None, help="Number of cluster-by-cluster passes.")
    parser.add_argument("--geodesic-final-steps", type=int, default=None, help="Final fine-tune iterations over all geometry points.")
    parser.add_argument("--geodesic-left-axis", choices=["x", "y", "z"], default=None)
    parser.add_argument("--geodesic-left-fraction", type=float, default=None)
    parser.add_argument("--local-chart-num-charts", type=int, default=None)
    parser.add_argument("--local-chart-fit-points", type=int, default=None)
    parser.add_argument("--local-chart-assign-chunk-size", type=int, default=None)
    parser.add_argument("--directional-wall-chunk-size", type=int, default=None)
    parser.add_argument("--directional-wall-missing-value", type=float, default=None)
    parser.add_argument("--boundary-surface-samples", type=int, default=None)
    parser.add_argument("--boundary-left-axis", choices=["x", "y", "z"], default=None)
    parser.add_argument("--boundary-left-fraction", type=float, default=None)
    parser.add_argument("--boundary-port-radius-scale", type=float, default=None)
    parser.add_argument("--boundary-inlet-speed-mps", type=float, default=None)
    parser.add_argument("--boundary-inlet-mass-flow-lpm", type=float, default=None)
    parser.add_argument("--boundary-batch-size", type=int, default=None)
    parser.add_argument("--wall-bc-weight", type=float, default=None)
    parser.add_argument("--inlet-bc-weight", type=float, default=None)
    parser.add_argument("--outlet-bc-weight", type=float, default=None)
    parser.add_argument("--mass-flow-weight", type=float, default=None)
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
    parser.add_argument("--continuity-weight", type=float, default=None)
    parser.add_argument("--momentum-weight", type=float, default=None)
    parser.add_argument("--physics-warmup-steps", type=int, default=None)
    parser.add_argument("--consistency-weight", type=float, default=None)
    parser.add_argument("--physical-consistency-weight", type=float, default=None)
    parser.add_argument("--consistency-warmup-steps", type=int, default=None)
    parser.add_argument("--consistency-decay-steps", type=int, default=None)
    parser.add_argument("--consistency-min-scale", type=float, default=None)
    parser.add_argument("--whole-physics-multiplier", type=float, default=None)
    parser.add_argument("--parameter-drift-weight", type=float, default=None)
    parser.add_argument("--initial-delta-p", type=float, default=None)
    parser.add_argument(
        "--initial-delta-p-strategy",
        choices=["max_learned", "median_learned", "max_target", "median_target"],
        default=None,
        help="How to initialize pressure drop for a STEP-only geometry when no labeled source ID exists.",
    )
    parser.add_argument("--delta-p-range-weight", type=float, default=None)
    parser.add_argument("--delta-p-range-factor", type=float, default=None)
    parser.add_argument("--physics-batch-size", type=int, default=None)
    parser.add_argument("--inference-batch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--print-every", type=int, default=None)
    parser.add_argument("--inference-every", type=int, default=None)
    parser.add_argument("--save-npz", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--plot-max-points", type=int, default=None)
    parser.add_argument("--pressure-drop-axis", choices=["x", "y", "z"], default=None)
    parser.add_argument("--pressure-drop-slice-fraction", type=float, default=None)
    parser.add_argument("--pressure-drop-inlet-side", choices=["min", "max"], default=None)
    parser.add_argument("--scheduler-gamma", type=float, default=None)
    parser.add_argument("--scheduler-step-every", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    physics_cfg = load_starccm_physics_config(cfg)
    pressure_cfg = load_pressure_decomposition_config(cfg)
    seed = int(arg_or_cfg(args.seed, cfg, "custom.seed", 1234))
    np.random.seed(seed)
    torch.manual_seed(seed)

    out_dir = Path(args.output_dir or cfg_select(cfg, "custom.finetune_output_dir", DEFAULT_OUTPUT_DIR)).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dim = int(cfg_select(cfg, "custom.output_dim", len(OUTPUT_NAMES)))
    if output_dim != len(OUTPUT_NAMES):
        raise ValueError(f"This fine-tuner expects output_dim={len(OUTPUT_NAMES)} ({OUTPUT_NAMES}), got {output_dim}")
    hidden = int(arg_or_cfg(args.hidden, cfg, "arch.fully_connected.layer_size", 384))
    layers = int(arg_or_cfg(args.layers, cfg, "arch.fully_connected.nr_layers", 6))
    activation = str(arg_or_cfg(args.activation, cfg, "arch.fully_connected.activation_fn", "silu"))
    fourier_features = int(arg_or_cfg(args.fourier_features, cfg, "custom.fourier_features", 8))
    fourier_max_frequency = float(arg_or_cfg(args.fourier_max_frequency, cfg, "custom.fourier_max_frequency", 24.0))

    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    ckpt = load_checkpoint(ckpt_path, device)
    ckpt_hidden, ckpt_layers, ckpt_fourier_features, ckpt_fourier_max_frequency = infer_checkpoint_arch(
        ckpt, hidden, layers, fourier_features, fourier_max_frequency
    )
    if args.hidden is None:
        hidden = ckpt_hidden
    if args.layers is None:
        layers = ckpt_layers
    if args.fourier_features is None:
        fourier_features = ckpt_fourier_features
    if args.fourier_max_frequency is None:
        fourier_max_frequency = ckpt_fourier_max_frequency
    print(
        "[checkpoint] "
        f"architecture hidden={hidden} layers={layers} fourier_features={fourier_features} "
        f"fourier_max_frequency={fourier_max_frequency:.6g}",
        flush=True,
    )
    input_dim = int(ckpt.get("input_dim", cfg_select(cfg, "custom.input_dim", 3)))
    geodesic_clusters = int(arg_or_cfg(args.geodesic_clusters, cfg, "custom.geodesic_finetune.num_clusters", 8))
    geodesic_left_axis = str(arg_or_cfg(args.geodesic_left_axis, cfg, "custom.geodesic_finetune.left_axis", "x"))
    geodesic_left_fraction = float(arg_or_cfg(args.geodesic_left_fraction, cfg, "custom.geodesic_finetune.left_fraction", 0.05))
    boundary_inlet_mass_flow_lpm = float(
        arg_or_cfg(
            args.boundary_inlet_mass_flow_lpm,
            cfg,
            "custom.finetune_boundary.inlet_mass_flow_lpm",
            physics_cfg.inlet_mass_flow_lpm,
        )
    )
    data = load_local_chart_geodesic_geometry_samples(
        geometry_npz=args.geometry_npz,
        stl=args.stl,
        step=args.step,
        checkpoint=ckpt,
        input_dim=input_dim,
        normalization=str(arg_or_cfg(args.normalization, cfg, "custom.finetune_geometry_normalization", "isotropic")),
        n_inside=int(arg_or_cfg(args.n_inside, cfg, "custom.finetune_n_inside", 1000000)),
        max_points=int(arg_or_cfg(args.max_points, cfg, "custom.finetune_max_points", 1000000)),
        seed=seed,
        interior_chunk_size=int(arg_or_cfg(args.interior_chunk_size, cfg, "custom.finetune_interior_chunk_size", 200000)),
        step_tessellation_tolerance=float(
            arg_or_cfg(args.step_tessellation_tolerance, cfg, "custom.step_tessellation_tolerance", 1.0e-3)
        ),
        num_clusters=geodesic_clusters,
        left_axis=geodesic_left_axis,
        left_fraction=geodesic_left_fraction,
        num_charts=int(arg_or_cfg(args.local_chart_num_charts, cfg, "custom.geodesic_finetune.local_chart_num_charts", 256)),
        chart_fit_points=int(arg_or_cfg(args.local_chart_fit_points, cfg, "custom.geodesic_finetune.local_chart_fit_points", 250000)),
        assign_chunk_size=int(
            arg_or_cfg(args.local_chart_assign_chunk_size, cfg, "custom.geodesic_finetune.local_chart_assign_chunk_size", 1000000)
        ),
        directional_wall_chunk_size=int(
            arg_or_cfg(args.directional_wall_chunk_size, cfg, "custom.finetune_directional_wall_chunk_size", 50000)
        ),
        directional_wall_missing_value=float(
            arg_or_cfg(args.directional_wall_missing_value, cfg, "custom.finetune_directional_wall_missing_value", 1.0e6)
        ),
        boundary_surface_samples=int(
            arg_or_cfg(args.boundary_surface_samples, cfg, "custom.finetune_boundary.surface_samples", 1000000)
        ),
        boundary_left_axis=str(arg_or_cfg(args.boundary_left_axis, cfg, "custom.finetune_boundary.left_axis", "x")),
        boundary_left_fraction=float(
            arg_or_cfg(args.boundary_left_fraction, cfg, "custom.finetune_boundary.left_fraction", 0.05)
        ),
        boundary_port_radius_scale=float(
            arg_or_cfg(args.boundary_port_radius_scale, cfg, "custom.finetune_boundary.port_radius_scale", 1.35)
        ),
        boundary_port_sample_fraction=float(cfg_select(cfg, "custom.finetune_boundary.port_sample_fraction", 0.1)),
        boundary_inlet_velocity=cfg_select(cfg, "custom.finetune_boundary.inlet_velocity", None),
        boundary_inlet_speed_mps=arg_or_cfg(
            args.boundary_inlet_speed_mps, cfg, "custom.finetune_boundary.inlet_speed_mps", None
        ),
        boundary_inlet_mass_flow_lpm=boundary_inlet_mass_flow_lpm,
        boundary_outlet_pressure_pa=float(pressure_cfg.outlet_pressure_pa),
        geometry_unit_scale=str(arg_or_cfg(args.geometry_unit_scale, cfg, "custom.finetune_geometry_unit_scale", "auto")),
        max_abs_feature_p99=float(arg_or_cfg(args.max_abs_feature_p99, cfg, "custom.finetune_max_abs_feature_p99", 25.0)),
        output_dir=out_dir,
        non_watertight_strategy=str(
            arg_or_cfg(args.non_watertight_strategy, cfg, "custom.finetune_non_watertight_strategy", "error")
        ),
        sampling_workers=int(arg_or_cfg(args.sampling_workers, cfg, "custom.finetune_sampling_workers", 0)),
    )
    if int(data.xyz_norm.shape[1]) != input_dim:
        raise ValueError(
            f"Geometry data has input_dim={data.xyz_norm.shape[1]}, but checkpoint expects input_dim={input_dim}. "
            "For local-chart checkpoints, this script expects STL/STEP or a compatible enriched NPZ."
        )
    model = build_model(input_dim, output_dim, hidden, layers, activation, fourier_features, fourier_max_frequency, device)
    reference_model = build_model(input_dim, output_dim, hidden, layers, activation, fourier_features, fourier_max_frequency, device)
    model.load_state_dict(ckpt["model"])
    reference_model.load_state_dict(ckpt["model"])
    reference_model.eval()
    for param in reference_model.parameters():
        param.requires_grad_(False)

    reference_params = {name: param.detach().clone() for name, param in model.named_parameters()}
    fallback_delta_p = float(cfg_select(cfg, "custom.pressure_decomposition.initial_delta_p_pa", 10000.0))
    ckpt_delta = np.asarray(ckpt.get("pressure_delta_target", [fallback_delta_p]), dtype=np.float32)
    finite_ckpt_delta = ckpt_delta[np.isfinite(ckpt_delta) & (ckpt_delta > 0.0)]
    learned_delta = np.asarray([], dtype=np.float32)
    pressure_head_state = ckpt.get("pressure_head", {})
    if isinstance(pressure_head_state, dict) and "log_delta_p.weight" in pressure_head_state:
        learned_delta = torch.exp(torch.as_tensor(pressure_head_state["log_delta_p.weight"]).detach().cpu()).numpy().reshape(-1)
        learned_delta = learned_delta[np.isfinite(learned_delta) & (learned_delta > 0.0)].astype(np.float32)
    geometry_conditioned_delta = None
    if (
        data.geometry_descriptors is not None
        and isinstance(pressure_head_state, dict)
        and "geometry_regressor.weight" in pressure_head_state
        and "geometry_regressor.bias" in pressure_head_state
        and "geometry_descriptor_center" in ckpt
        and "geometry_descriptor_scale" in ckpt
    ):
        descriptor = np.asarray(data.geometry_descriptors, dtype=np.float32).reshape(-1)
        descriptor_center = np.asarray(ckpt["geometry_descriptor_center"], dtype=np.float32).reshape(-1)
        descriptor_scale = np.maximum(np.asarray(ckpt["geometry_descriptor_scale"], dtype=np.float32).reshape(-1), 1.0e-8)
        weight = torch.as_tensor(pressure_head_state["geometry_regressor.weight"]).detach().cpu().numpy().astype(np.float32)
        bias = torch.as_tensor(pressure_head_state["geometry_regressor.bias"]).detach().cpu().numpy().astype(np.float32).reshape(-1)
        geometry_conditioned_delta = float(np.exp(((descriptor - descriptor_center) / descriptor_scale) @ weight[0] + bias[0]))
    initial_delta_p_strategy = str(
        arg_or_cfg(
            args.initial_delta_p_strategy,
            cfg,
            "custom.pressure_decomposition.finetune_initial_delta_p_strategy",
            "max_learned",
        )
    )
    if args.initial_delta_p is not None:
        initial_delta_p = float(args.initial_delta_p)
        initial_delta_p_source = "explicit_cli"
    elif geometry_conditioned_delta is not None and np.isfinite(geometry_conditioned_delta):
        initial_delta_p = geometry_conditioned_delta
        initial_delta_p_source = "geometry_conditioned_bedrock"
    elif initial_delta_p_strategy.endswith("_learned") and learned_delta.size:
        initial_delta_p = float(np.max(learned_delta) if initial_delta_p_strategy.startswith("max_") else np.median(learned_delta))
        initial_delta_p_source = initial_delta_p_strategy
    elif finite_ckpt_delta.size:
        initial_delta_p = float(np.max(finite_ckpt_delta) if initial_delta_p_strategy.startswith("max_") else np.median(finite_ckpt_delta))
        initial_delta_p_source = initial_delta_p_strategy.replace("_learned", "_target")
    else:
        initial_delta_p = fallback_delta_p
        initial_delta_p_source = "config_fallback"
    initial_delta_p = max(abs(initial_delta_p), float(pressure_cfg.min_delta_p_pa))
    delta_range_values = learned_delta if learned_delta.size else finite_ckpt_delta
    delta_p_range_factor = max(
        float(arg_or_cfg(args.delta_p_range_factor, cfg, "custom.pressure_decomposition.finetune_delta_p_range_factor", 1.25)),
        1.0,
    )
    if data.geometry_similarity_ratio is not None:
        policy = ckpt.get("finetune_similarity_policy", {})
        far_ratio = max(float(policy.get("far_p95_ratio", 2.0)), 1.0)
        blend = float(np.clip((float(data.geometry_similarity_ratio) - 1.0) / (far_ratio - 1.0), 0.0, 1.0))
        far_factor = max(float(policy.get("far_delta_p_range_factor", 3.0)), delta_p_range_factor)
        delta_p_range_factor = delta_p_range_factor + blend * (far_factor - delta_p_range_factor)
    if delta_range_values.size:
        delta_p_min_admissible = max(float(np.min(delta_range_values)) / delta_p_range_factor, float(pressure_cfg.min_delta_p_pa))
        delta_p_max_admissible = max(float(np.max(delta_range_values)) * delta_p_range_factor, delta_p_min_admissible)
    else:
        delta_p_min_admissible = float(pressure_cfg.min_delta_p_pa)
        delta_p_max_admissible = max(initial_delta_p * delta_p_range_factor, delta_p_min_admissible)
    delta_p_min_admissible = min(delta_p_min_admissible, initial_delta_p / delta_p_range_factor)
    delta_p_max_admissible = max(delta_p_max_admissible, initial_delta_p * delta_p_range_factor)
    print(
        "[pressure_init] "
        f"strategy={initial_delta_p_source} initial_delta_p={initial_delta_p:.6g} "
        f"similarity_distance={data.geometry_similarity_distance} similarity_ratio={data.geometry_similarity_ratio} "
        f"bedrock_learned={learned_delta.tolist()} target={finite_ckpt_delta.tolist()} "
        f"admissible=[{delta_p_min_admissible:.6g}, {delta_p_max_admissible:.6g}]",
        flush=True,
    )
    pressure_head = SourcePressureDropHead(np.asarray([initial_delta_p], dtype=np.float32)).to(device)
    reference_pressure_head = SourcePressureDropHead(np.asarray([initial_delta_p], dtype=np.float32)).to(device)
    reference_pressure_head.eval()
    for param in reference_pressure_head.parameters():
        param.requires_grad_(False)
    reference_pressure_params = {name: param.detach().clone() for name, param in pressure_head.named_parameters()}
    pressure_outlet = torch.tensor([float(pressure_cfg.outlet_pressure_pa)], dtype=torch.float32, device=device)
    label_mean_np = np.asarray(ckpt["label_mean"], dtype=np.float32)
    label_scale_np = np.asarray(ckpt["label_scale"], dtype=np.float32)
    label_mean = torch.tensor(label_mean_np, dtype=torch.float32, device=device)
    label_scale = torch.tensor(label_scale_np, dtype=torch.float32, device=device)
    inv_range = torch.tensor(1.0 / np.maximum(data.normalization_range[:3], 1.0e-12), dtype=torch.float32, device=device)

    max_steps = int(arg_or_cfg(args.max_steps, cfg, "custom.finetune_max_steps", 10000))
    print_every = int(arg_or_cfg(args.print_every, cfg, "training.print_stats_freq", 200))
    lr = float(arg_or_cfg(args.lr, cfg, "custom.finetune_lr", 1.0e-5))
    nu = float(arg_or_cfg(args.nu, cfg, "custom.nu", physics_cfg.reference_viscosity() / physics_cfg.reference_density()))
    rho = float(arg_or_cfg(args.rho, cfg, "custom.rho", physics_cfg.reference_density()))
    friction_factor = float(arg_or_cfg(args.friction_factor, cfg, "custom.friction_factor", 0.0))
    weights = {
        "continuity": float(arg_or_cfg(args.continuity_weight, cfg, "custom.continuity_weight", 0.001)),
        "momentum": float(arg_or_cfg(args.momentum_weight, cfg, "custom.momentum_weight", 0.001)),
        "k_equation": float(cfg_select(cfg, "custom.k_equation_weight", 0.0001)),
        "epsilon_equation": float(cfg_select(cfg, "custom.epsilon_equation_weight", 0.0001)),
        "energy": float(cfg_select(cfg, "custom.energy_weight", 0.00001)),
        "temperature_reference": float(cfg_select(cfg, "custom.temperature_reference_weight", 0.0001)),
        "turbulent_viscosity_ratio": float(cfg_select(cfg, "custom.turbulent_viscosity_ratio_weight", 0.00001)),
        "consistency": float(arg_or_cfg(args.consistency_weight, cfg, "custom.finetune_consistency_weight", 1.0)),
        "physical_consistency": float(
            arg_or_cfg(args.physical_consistency_weight, cfg, "custom.finetune_physical_consistency_weight", 1.0)
        ),
        "parameter_drift": float(arg_or_cfg(args.parameter_drift_weight, cfg, "custom.finetune_parameter_drift_weight", 1.0e-3)),
        "delta_p_drift": float(cfg_select(cfg, "custom.pressure_decomposition.finetune_delta_p_drift_weight", 1.0e-4)),
        "delta_p_range": float(
            arg_or_cfg(args.delta_p_range_weight, cfg, "custom.pressure_decomposition.finetune_delta_p_range_weight", 0.1)
        ),
        "wall_bc": float(arg_or_cfg(args.wall_bc_weight, cfg, "custom.finetune_boundary.wall_bc_weight", 0.01)),
        "inlet_bc": float(arg_or_cfg(args.inlet_bc_weight, cfg, "custom.finetune_boundary.inlet_bc_weight", 0.01)),
        "outlet_bc": float(arg_or_cfg(args.outlet_bc_weight, cfg, "custom.finetune_boundary.outlet_bc_weight", 0.01)),
        "mass_flow": float(arg_or_cfg(args.mass_flow_weight, cfg, "custom.finetune_boundary.flux_balance_weight", 1.0)),
    }
    similarity_ratio = float(data.geometry_similarity_ratio) if data.geometry_similarity_ratio is not None else 1.0
    similarity_policy = ckpt.get("finetune_similarity_policy", {})
    if similarity_ratio > float(similarity_policy.get("near_p95_ratio", 1.0)):
        far_ratio = max(float(similarity_policy.get("far_p95_ratio", 2.0)), 1.0)
        blend = float(np.clip((similarity_ratio - 1.0) / (far_ratio - 1.0), 0.0, 1.0))
        far_consistency_scale = float(similarity_policy.get("far_consistency_scale", 0.1))
        consistency_scale = 1.0 - blend * (1.0 - far_consistency_scale)
        weights["consistency"] *= consistency_scale
        weights["physical_consistency"] *= consistency_scale
        weights["parameter_drift"] *= consistency_scale
        weights["delta_p_drift"] *= consistency_scale
        print(
            f"[similarity] ratio={similarity_ratio:.6g} blend={blend:.3f} "
            f"consistency_scale={consistency_scale:.3f}",
            flush=True,
        )
    physics_warmup_steps = int(arg_or_cfg(args.physics_warmup_steps, cfg, "custom.finetune_physics_warmup_steps", 2000))
    consistency_warmup_steps = int(arg_or_cfg(args.consistency_warmup_steps, cfg, "custom.finetune_consistency_warmup_steps", 0))
    consistency_decay_steps = int(arg_or_cfg(args.consistency_decay_steps, cfg, "custom.finetune_consistency_decay_steps", 1000))
    consistency_min_scale = float(arg_or_cfg(args.consistency_min_scale, cfg, "custom.finetune_consistency_min_scale", 0.05))
    whole_physics_multiplier = float(arg_or_cfg(args.whole_physics_multiplier, cfg, "custom.finetune_whole_physics_multiplier", 10.0))
    physics_batch_size = int(arg_or_cfg(args.physics_batch_size, cfg, "batch_size.physics", 2048))
    boundary_batch_size = int(
        arg_or_cfg(args.boundary_batch_size, cfg, "custom.finetune_boundary.batch_size", physics_batch_size)
    )
    inference_batch = int(arg_or_cfg(args.inference_batch, cfg, "custom.inference.batch_size", 65536))
    workers = int(arg_or_cfg(args.workers, cfg, "custom.workers", 4))
    inference_every = int(arg_or_cfg(args.inference_every, cfg, "custom.inference.every_steps", 0))
    save_npz = bool(arg_or_cfg(args.save_npz, cfg, "custom.inference.save_npz", False))
    plot_max_points = int(arg_or_cfg(args.plot_max_points, cfg, "custom.inference.max_plot_points", 100000))
    pressure_drop_axis = str(arg_or_cfg(args.pressure_drop_axis, cfg, "custom.pressure_drop.axis", "x"))
    pressure_drop_slice_fraction = float(
        arg_or_cfg(args.pressure_drop_slice_fraction, cfg, "custom.pressure_drop.slice_fraction", 0.02)
    )
    pressure_drop_inlet_side = str(arg_or_cfg(args.pressure_drop_inlet_side, cfg, "custom.pressure_drop.inlet_side", "min"))
    pressure_drop_inlet_center = cfg_select(cfg, "custom.pressure_drop.inlet_center", None)
    pressure_drop_outlet_center = cfg_select(cfg, "custom.pressure_drop.outlet_center", None)
    pressure_drop_box_half_widths = cfg_select(cfg, "custom.pressure_drop.box_half_widths", None)
    if data.inlet_center is not None and data.outlet_center is not None:
        pressure_drop_inlet_center = np.asarray(data.inlet_center, dtype=np.float32).tolist()
        pressure_drop_outlet_center = np.asarray(data.outlet_center, dtype=np.float32).tolist()
        print(
            "[pressure_drop] using STEP-derived port centers "
            f"inlet={pressure_drop_inlet_center} outlet={pressure_drop_outlet_center}",
            flush=True,
        )

    # Use checkpoint latent scales when available so latent k/epsilon/T decode exactly
    # as in the supervised run; fall back to the original auto-scaling rule.
    latent_scales = ckpt.get("latent_scales", {}) if isinstance(ckpt, dict) else {}
    characteristic_u = max(float(np.linalg.norm(label_mean_np[:3])), float(np.max(label_scale_np[:3])), 1.0e-6)
    characteristic_l = max(float(np.min(data.normalization_range[:3])), 1.0e-6)
    pressure_span = max(float(initial_delta_p), 1.0)
    tke_scale = float(latent_scales.get("tke_scale", physics_cfg.latent_tke_scale))
    if tke_scale <= 0.0:
        tke_scale = 1.5 * (float(physics_cfg.turbulence_intensity_reference) * characteristic_u) ** 2
    tdr_scale = float(latent_scales.get("tdr_scale", physics_cfg.latent_tdr_scale))
    if tdr_scale <= 0.0:
        tdr_scale = float(physics_cfg.c_mu) * tke_scale * tke_scale / max(
            nu * float(physics_cfg.turbulent_viscosity_ratio_reference), 1.0e-12
        )
    temperature_scale = float(latent_scales.get("temperature_scale", max(physics_cfg.latent_temperature_scale_k, 1.0e-6)))
    continuity_scale = characteristic_u / characteristic_l
    momentum_scale = characteristic_u * characteristic_u / characteristic_l + pressure_span / max(rho * characteristic_l, 1.0e-12)
    k_residual_scale = characteristic_u * max(tke_scale, 1.0e-12) / characteristic_l + max(tdr_scale, 1.0e-12)
    epsilon_residual_scale = characteristic_u * max(tdr_scale, 1.0e-12) / characteristic_l + max(
        tdr_scale * tdr_scale / max(tke_scale, 1.0e-12), 1.0e-12
    )
    energy_scale = characteristic_u * temperature_scale / characteristic_l

    output_checkpoint = (
        Path(args.output_checkpoint).expanduser().resolve()
        if args.output_checkpoint
        else out_dir / "starccm_pinn_model_physics_only_finetuned.pt"
    )
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)

    if args.eval_only:
        pred_data = run_inference(
            model,
            pressure_head,
            data,
            inference_batch,
            workers,
            out_dir,
            label_mean,
            label_scale,
            physics_cfg,
            tke_scale,
            tdr_scale,
            temperature_scale,
            save_npz=save_npz,
        )
        write_prediction_summary(out_dir / "physics_only_finetune_prediction_summary.csv", pred_data)
        write_pressure_drop_summary(
            out_dir / "physics_only_finetune_pressure_drop_summary.csv",
            pred_data,
            pressure_drop_axis,
            pressure_drop_slice_fraction,
            pressure_drop_inlet_side,
            inlet_center=pressure_drop_inlet_center,
            outlet_center=pressure_drop_outlet_center,
            box_half_widths=pressure_drop_box_half_widths,
        )
        write_prediction_csv(out_dir / "physics_only_finetune_prediction_points.csv", pred_data)
        write_case1_style_pressure_drop_txt(out_dir / "physics_only_finetune_pressure_inlet_outlet.txt", pred_data, rho)
        plot_fields(pred_data, out_dir, plot_max_points)
        return

    source_id_np = np.zeros((data.xyz_norm.shape[0], 1), dtype=np.float32)
    all_loader = repeat_loader(make_loader(data.xyz_norm, source_id_np, batch_size=physics_batch_size, workers=workers, shuffle=True))
    boundary_loader = None
    if data.boundary_features is not None and data.boundary_type is not None:
        boundary_source_id = np.zeros((data.boundary_features.shape[0], 1), dtype=np.float32)
        boundary_loader = repeat_loader(
            make_loader(
                data.boundary_features,
                data.boundary_type.astype(np.float32).reshape(-1, 1),
                data.boundary_velocity_target,
                data.boundary_pressure_target,
                data.boundary_flow_direction
                if data.boundary_flow_direction is not None
                else np.zeros((data.boundary_features.shape[0], 3), dtype=np.float32),
                data.boundary_port_area
                if data.boundary_port_area is not None
                else np.zeros((data.boundary_features.shape[0], 1), dtype=np.float32),
                boundary_source_id,
                batch_size=boundary_batch_size,
                workers=workers,
                shuffle=True,
            )
        )
        print(f"[boundary] training rows={data.boundary_features.shape[0]}", flush=True)
    cluster_loaders: dict[int, object] = {}
    cluster_counts: dict[int, int] = {}
    if data.cluster_id is not None:
        for cluster_idx in range(geodesic_clusters):
            mask = data.cluster_id == cluster_idx
            count = int(np.count_nonzero(mask))
            cluster_counts[cluster_idx] = count
            if count > 0:
                cluster_loaders[cluster_idx] = repeat_loader(
                    make_loader(data.xyz_norm[mask], source_id_np[mask], batch_size=physics_batch_size, workers=workers, shuffle=True)
                )
    cluster_steps = int(arg_or_cfg(args.geodesic_cluster_steps, cfg, "custom.geodesic_finetune.steps_per_cluster", 200))
    cluster_cycles = int(arg_or_cfg(args.geodesic_cycles, cfg, "custom.geodesic_finetune.cycles", 1))
    final_steps = int(arg_or_cfg(args.geodesic_final_steps, cfg, "custom.geodesic_finetune.final_whole_steps", 1000))
    schedule: list[tuple[str, int | None]] = []
    for _ in range(max(1, cluster_cycles)):
        for cluster_idx in range(geodesic_clusters):
            if cluster_loaders.get(cluster_idx) is None:
                continue
            schedule.extend([(f"cluster_{cluster_idx:02d}", cluster_idx)] * max(0, cluster_steps))
    schedule.extend([("whole", None)] * max(0, final_steps))
    if not schedule:
        schedule = [("whole", None)] * int(arg_or_cfg(args.max_steps, cfg, "custom.finetune_max_steps", 10000))
    max_steps = len(schedule)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(pressure_head.parameters()), lr=lr)
    scheduler_gamma = float(arg_or_cfg(args.scheduler_gamma, cfg, "custom.finetune_scheduler_gamma", cfg_select(cfg, "scheduler.gamma", 1.0)))
    scheduler_step_every = int(arg_or_cfg(args.scheduler_step_every, cfg, "scheduler.step_every", 100))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=scheduler_gamma)

    print(
        "[finetune] "
        f"checkpoint={ckpt_path} output={output_checkpoint} steps={max_steps} device={device} n={data.xyz_norm.shape[0]} "
        f"geodesic_clusters={geodesic_clusters} cluster_counts={cluster_counts} cluster_steps={cluster_steps} "
        f"cluster_cycles={cluster_cycles} final_whole_steps={final_steps} "
        f"lr={lr} hidden={hidden} layers={layers} activation={activation} fourier={fourier_features} "
        f"weights={weights} warmup={physics_warmup_steps} consistency_warmup={consistency_warmup_steps} "
        f"rho_ref={rho:.6g} nu_ref={nu:.6g} tke_scale={tke_scale:.6g} tdr_scale={tdr_scale:.6g} "
        f"temperature_scale={temperature_scale:.6g} continuity_scale={continuity_scale:.6g} "
        f"momentum_scale={momentum_scale:.6g}",
        flush=True,
    )

    history: list[dict[str, float]] = []
    t0 = time.time()
    for step_idx, (active_region, active_cluster) in enumerate(schedule, start=1):
        model.train()
        pressure_head.train()
        optimizer.zero_grad(set_to_none=True)
        if physics_warmup_steps <= 0:
            physics_scale = 1.0
        else:
            ramp = min(1.0, float(step_idx) / float(max(1, physics_warmup_steps)))
            physics_scale = ramp * ramp * (3.0 - 2.0 * ramp)
        if consistency_warmup_steps <= 0:
            consistency_scale = 1.0
        else:
            ramp = min(1.0, float(step_idx) / float(max(1, consistency_warmup_steps)))
            consistency_scale = ramp * ramp * (3.0 - 2.0 * ramp)
        if active_region == "whole" and consistency_decay_steps > 0:
            whole_step = sum(1 for region, _ in schedule[:step_idx] if region == "whole")
            decay = min(1.0, float(whole_step) / float(consistency_decay_steps))
            consistency_scale *= 1.0 - decay * (1.0 - consistency_min_scale)
        physics_objective_scale = whole_physics_multiplier if active_region == "whole" else 1.0

        if active_cluster is None:
            physics_coords, physics_source_id = next(all_loader)
        else:
            physics_coords, physics_source_id = next(cluster_loaders[int(active_cluster)])
        physics_coords = physics_coords.to(device, non_blocking=True)
        physics_source_id = physics_source_id.to(device, non_blocking=True).reshape(-1).long()
        _, pde_terms = physics_residual(
            model,
            physics_coords,
            physics_source_id,
            pressure_head,
            pressure_outlet,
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
        momentum_loss = pde_terms["momentum_x"] + pde_terms["momentum_y"] + pde_terms["momentum_z"]
        turbulence_loss = weights["k_equation"] * pde_terms["k_equation"]
        turbulence_loss = turbulence_loss + weights["epsilon_equation"] * pde_terms["epsilon_equation"]
        thermal_loss = weights["energy"] * pde_terms["energy"]
        auxiliary_loss = weights["temperature_reference"] * pde_terms["temperature_reference"]
        auxiliary_loss = auxiliary_loss + weights["turbulent_viscosity_ratio"] * pde_terms["turbulent_viscosity_ratio"]
        physics_loss = (
            weights["continuity"] * pde_terms["continuity"]
            + weights["momentum"] * momentum_loss
            + turbulence_loss
            + thermal_loss
            + auxiliary_loss
        )

        with torch.no_grad():
            reference_out = reference_model(physics_coords)
        current_out = model(physics_coords)
        consistency_loss = torch.mean((current_out - reference_out).square())
        with torch.no_grad():
            reference_decoded = decode_starccm_output(
                reference_model,
                physics_coords,
                physics_source_id,
                reference_pressure_head,
                pressure_outlet,
                label_mean,
                label_scale,
                physics_cfg,
                tke_scale=tke_scale,
                tdr_scale=tdr_scale,
                temperature_scale=temperature_scale,
            )
        current_decoded = decode_starccm_output(
            model,
            physics_coords,
            physics_source_id,
            pressure_head,
            pressure_outlet,
            label_mean,
            label_scale,
            physics_cfg,
            tke_scale=tke_scale,
            tdr_scale=tdr_scale,
            temperature_scale=temperature_scale,
        )
        physical_velocity_scale = label_scale[:3].view(1, 3).clamp_min(1.0e-6)
        current_velocity = torch.cat([current_decoded["u"], current_decoded["v"], current_decoded["w"]], dim=1)
        reference_velocity = torch.cat([reference_decoded["u"], reference_decoded["v"], reference_decoded["w"]], dim=1)
        velocity_consistency_loss = torch.mean(((current_velocity - reference_velocity) / physical_velocity_scale).square())
        physical_pressure_scale = max(float(initial_delta_p), 1.0)
        pressure_consistency_loss = torch.mean(
            ((current_decoded["p"] - reference_decoded["p"]) / physical_pressure_scale).square()
        )
        physical_consistency_loss = velocity_consistency_loss + pressure_consistency_loss
        drift_loss = parameter_drift_loss(model, reference_params)
        delta_p_drift_loss = scalar_drift_loss(pressure_head, reference_pressure_params)
        delta_p_tensor = pressure_head(torch.zeros((1,), dtype=torch.long, device=device)).reshape(())
        delta_p_current = float(delta_p_tensor.detach().cpu().item())
        delta_p_range_loss = (
            torch.relu((float(delta_p_min_admissible) - delta_p_tensor) / physical_pressure_scale).square()
            + torch.relu((delta_p_tensor - float(delta_p_max_admissible)) / physical_pressure_scale).square()
        )

        wall_bc_loss = physics_coords.new_tensor(0.0)
        inlet_bc_loss = physics_coords.new_tensor(0.0)
        outlet_bc_loss = physics_coords.new_tensor(0.0)
        inlet_flow_loss = physics_coords.new_tensor(0.0)
        outlet_flow_loss = physics_coords.new_tensor(0.0)
        flow_balance_loss = physics_coords.new_tensor(0.0)
        inlet_flow_rate = physics_coords.new_tensor(0.0)
        outlet_flow_rate = physics_coords.new_tensor(0.0)
        boundary_loss = physics_coords.new_tensor(0.0)
        if boundary_loader is not None:
            b_coords, b_type, b_velocity_target, b_pressure_target, b_flow_direction, b_port_area, b_source_id = next(
                boundary_loader
            )
            b_coords = b_coords.to(device, non_blocking=True)
            b_type = b_type.to(device, non_blocking=True).reshape(-1).long()
            b_velocity_target = b_velocity_target.to(device, non_blocking=True)
            b_pressure_target = b_pressure_target.to(device, non_blocking=True)
            b_flow_direction = b_flow_direction.to(device, non_blocking=True)
            b_port_area = b_port_area.to(device, non_blocking=True)
            b_source_id = b_source_id.to(device, non_blocking=True).reshape(-1).long()
            decoded_b = decode_starccm_output(
                model,
                b_coords,
                b_source_id,
                pressure_head,
                pressure_outlet,
                label_mean,
                label_scale,
                physics_cfg,
                tke_scale=tke_scale,
                tdr_scale=tdr_scale,
                temperature_scale=temperature_scale,
            )
            pred_velocity_b = torch.cat([decoded_b["u"], decoded_b["v"], decoded_b["w"]], dim=1)
            velocity_scale = label_scale[:3].view(1, 3).clamp_min(1.0e-6)
            pressure_scale = label_scale[3].clamp_min(1.0)
            wall_mask = b_type == 1
            inlet_mask = b_type == 2
            outlet_valid = (b_type == 3) & torch.isfinite(b_pressure_target[:, 0])
            if torch.any(wall_mask):
                wall_bc_loss = torch.mean((pred_velocity_b[wall_mask] / velocity_scale).square())
            if torch.any(inlet_mask):
                inlet_bc_loss = torch.mean(((pred_velocity_b[inlet_mask] - b_velocity_target[inlet_mask]) / velocity_scale).square())
            if torch.any(outlet_valid):
                outlet_bc_loss = torch.mean(((decoded_b["p"][outlet_valid] - b_pressure_target[outlet_valid]) / pressure_scale).square())
            target_volume_flow = float(boundary_inlet_mass_flow_lpm) * 1.0e-3 / 60.0
            flow_scale = max(abs(target_volume_flow), 1.0e-12)
            if torch.any(inlet_mask):
                inlet_projection = torch.sum(pred_velocity_b[inlet_mask] * b_flow_direction[inlet_mask], dim=1)
                inlet_flow_rate = torch.mean(inlet_projection) * torch.mean(b_port_area[inlet_mask, 0])
                inlet_flow_loss = ((inlet_flow_rate - target_volume_flow) / flow_scale).square()
            if torch.any(outlet_valid):
                outlet_projection = torch.sum(pred_velocity_b[outlet_valid] * b_flow_direction[outlet_valid], dim=1)
                outlet_flow_rate = torch.mean(outlet_projection) * torch.mean(b_port_area[outlet_valid, 0])
                outlet_flow_loss = ((outlet_flow_rate - target_volume_flow) / flow_scale).square()
            if torch.any(inlet_mask) and torch.any(outlet_valid):
                flow_balance_loss = ((inlet_flow_rate - outlet_flow_rate) / flow_scale).square()
            mass_flow_loss = inlet_flow_loss + outlet_flow_loss + flow_balance_loss
            boundary_loss = (
                weights["wall_bc"] * wall_bc_loss
                + weights["inlet_bc"] * inlet_bc_loss
                + weights["outlet_bc"] * outlet_bc_loss
                + weights["mass_flow"] * mass_flow_loss
            )

        loss = physics_scale * physics_objective_scale * physics_loss
        loss = loss + physics_scale * physics_objective_scale * boundary_loss
        loss = loss + consistency_scale * weights["consistency"] * consistency_loss
        loss = loss + consistency_scale * weights["physical_consistency"] * physical_consistency_loss
        loss = loss + weights["parameter_drift"] * drift_loss
        loss = loss + weights["delta_p_drift"] * delta_p_drift_loss
        loss = loss + weights["delta_p_range"] * delta_p_range_loss
        loss.backward()
        optimizer.step()
        if scheduler_step_every > 0 and step_idx % scheduler_step_every == 0:
            scheduler.step()

        if step_idx == 1 or step_idx % print_every == 0 or step_idx == max_steps:
            row = {
                "step": float(step_idx),
                "loss": float(loss.detach().cpu()),
                "physics": float(physics_loss.detach().cpu()),
                "continuity": float(pde_terms["continuity"].detach().cpu()),
                "momentum_x": float(pde_terms["momentum_x"].detach().cpu()),
                "momentum_y": float(pde_terms["momentum_y"].detach().cpu()),
                "momentum_z": float(pde_terms["momentum_z"].detach().cpu()),
                "k_equation": float(pde_terms["k_equation"].detach().cpu()),
                "epsilon_equation": float(pde_terms["epsilon_equation"].detach().cpu()),
                "energy": float(pde_terms["energy"].detach().cpu()),
                "temperature_reference": float(pde_terms["temperature_reference"].detach().cpu()),
                "turbulent_viscosity_ratio": float(pde_terms["turbulent_viscosity_ratio"].detach().cpu()),
                "consistency": float(consistency_loss.detach().cpu()),
                "physical_consistency": float(physical_consistency_loss.detach().cpu()),
                "velocity_consistency": float(velocity_consistency_loss.detach().cpu()),
                "pressure_consistency": float(pressure_consistency_loss.detach().cpu()),
                "parameter_drift": float(drift_loss.detach().cpu()),
                "delta_p_drift": float(delta_p_drift_loss.detach().cpu()),
                "delta_p_range": float(delta_p_range_loss.detach().cpu()),
                "boundary": float(boundary_loss.detach().cpu()),
                "wall_bc": float(wall_bc_loss.detach().cpu()),
                "inlet_bc": float(inlet_bc_loss.detach().cpu()),
                "outlet_bc": float(outlet_bc_loss.detach().cpu()),
                "inlet_flow": float(inlet_flow_loss.detach().cpu()),
                "outlet_flow": float(outlet_flow_loss.detach().cpu()),
                "flow_balance": float(flow_balance_loss.detach().cpu()),
                "inlet_flow_rate_m3s": float(inlet_flow_rate.detach().cpu()),
                "outlet_flow_rate_m3s": float(outlet_flow_rate.detach().cpu()),
                "delta_p": delta_p_current,
                "continuity_raw": float(pde_terms["continuity_raw"].detach().cpu()),
                "momentum_x_raw": float(pde_terms["momentum_x_raw"].detach().cpu()),
                "momentum_y_raw": float(pde_terms["momentum_y_raw"].detach().cpu()),
                "momentum_z_raw": float(pde_terms["momentum_z_raw"].detach().cpu()),
                "k_equation_raw": float(pde_terms["k_equation_raw"].detach().cpu()),
                "epsilon_equation_raw": float(pde_terms["epsilon_equation_raw"].detach().cpu()),
                "energy_raw": float(pde_terms["energy_raw"].detach().cpu()),
                "rho_mean": float(pde_terms["rho_mean"].detach().cpu()),
                "mu_mean": float(pde_terms["mu_mean"].detach().cpu()),
                "nu_t_mean": float(pde_terms["nu_t_mean"].detach().cpu()),
                "nu_eff_mean": float(pde_terms["nu_eff_mean"].detach().cpu()),
                "tvr_mean": float(pde_terms["tvr_mean"].detach().cpu()),
                "temperature_mean": float(pde_terms["temperature_mean"].detach().cpu()),
                "tke_mean": float(pde_terms["tke_mean"].detach().cpu()),
                "tdr_mean": float(pde_terms["tdr_mean"].detach().cpu()),
                "physics_scale": float(physics_scale),
                "physics_objective_scale": float(physics_objective_scale),
                "consistency_scale": float(consistency_scale),
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_s": float(time.time() - t0),
                "active_region": active_region,
            }
            history.append(row)
            print(
                "[finetune] "
                f"step={step_idx}/{max_steps} region={active_region} loss={row['loss']:.4e} cont={row['continuity']:.3e} "
                f"mom=({row['momentum_x']:.3e},{row['momentum_y']:.3e},{row['momentum_z']:.3e}) "
                f"k={row['k_equation']:.3e} eps={row['epsilon_equation']:.3e} T={row['energy']:.3e} "
                f"bc=({row['wall_bc']:.3e},{row['inlet_bc']:.3e},{row['outlet_bc']:.3e}) "
                f"flow=({row['inlet_flow_rate_m3s']:.3e},{row['outlet_flow_rate_m3s']:.3e}) "
                f"cons={row['consistency']:.3e}/{row['physical_consistency']:.3e} drift={row['parameter_drift']:.3e} "
                f"dp={row['delta_p']:.3e} "
                f"physics_scale={physics_scale:.3f} lr={row['lr']:.3e}",
                flush=True,
            )
            write_loss_csv(out_dir / "physics_only_finetune_loss_history.csv", history)

        if inference_every > 0 and step_idx % inference_every == 0 and step_idx != max_steps:
            step_dir = out_dir / f"inference_step_{step_idx:08d}"
            step_dir.mkdir(parents=True, exist_ok=True)
            pred_data = run_inference(
                model,
                pressure_head,
                data,
                inference_batch,
                workers,
                step_dir,
                label_mean,
                label_scale,
                physics_cfg,
                tke_scale,
                tdr_scale,
                temperature_scale,
                save_npz=save_npz,
            )
            write_prediction_summary(step_dir / "physics_only_finetune_prediction_summary.csv", pred_data)
            write_pressure_drop_summary(
                step_dir / "physics_only_finetune_pressure_drop_summary.csv",
                pred_data,
                pressure_drop_axis,
                pressure_drop_slice_fraction,
                pressure_drop_inlet_side,
                inlet_center=pressure_drop_inlet_center,
                outlet_center=pressure_drop_outlet_center,
                box_half_widths=pressure_drop_box_half_widths,
            )
            write_prediction_csv(step_dir / "physics_only_finetune_prediction_points.csv", pred_data)
            write_case1_style_pressure_drop_txt(step_dir / "physics_only_finetune_pressure_inlet_outlet.txt", pred_data, rho)
            plot_fields(pred_data, step_dir, plot_max_points)

    torch.save(
        {
            "model": model.state_dict(),
            "pressure_head": pressure_head.state_dict(),
            "normalization_min": data.normalization_min,
            "normalization_range": data.normalization_range,
            "feature_mean": np.asarray(ckpt["feature_mean"], dtype=np.float32),
            "feature_scale": np.asarray(ckpt["feature_scale"], dtype=np.float32),
            "geometry_bounds": data.geometry_bounds,
            "geodesic_cluster_id": data.cluster_id,
            "xy_geodesic_distance": data.geodesic_distance,
            "label_mean": label_mean_np,
            "label_scale": label_scale_np,
            "source_checkpoint": str(ckpt_path),
            "source_geometry": data.source,
            "geometry_sampling_mode": data.sampling_mode,
            "geometry_descriptors": data.geometry_descriptors,
            "geometry_descriptor_names": ckpt.get("geometry_descriptor_names", GEOMETRY_DESCRIPTOR_NAMES),
            "geometry_similarity_distance": data.geometry_similarity_distance,
            "geometry_similarity_ratio": data.geometry_similarity_ratio,
            "args": vars(args),
            "steady": True,
            "dim": 3,
            "input_dim": input_dim,
            "feature_names": np.asarray(LOCAL_CHART_FEATURE_NAMES[:input_dim]),
            "output_order": OUTPUT_NAMES,
            "pressure_output_order": ["u", "v", "w", "p_shape", "k", "epsilon", "temperature"],
            "pressure_decomposition": pressure_cfg.__dict__,
            "pressure_delta_finetuned": np.asarray([delta_p_current], dtype=np.float32),
            "pressure_outlet_ref": np.asarray([float(pressure_cfg.outlet_pressure_pa)], dtype=np.float32),
            "starccm_physics": physics_cfg.__dict__,
            "latent_scales": {
                "tke_scale": tke_scale,
                "tdr_scale": tdr_scale,
                "temperature_scale": temperature_scale,
                "k_residual_scale": k_residual_scale,
                "epsilon_residual_scale": epsilon_residual_scale,
                "energy_scale": energy_scale,
            },
            "fine_tune_regularization": {
                "consistency_weight": weights["consistency"],
                "physical_consistency_weight": weights["physical_consistency"],
                "parameter_drift_weight": weights["parameter_drift"],
                "delta_p_range_weight": weights["delta_p_range"],
                "wall_bc_weight": weights["wall_bc"],
                "inlet_bc_weight": weights["inlet_bc"],
                "outlet_bc_weight": weights["outlet_bc"],
                "mass_flow_weight": weights["mass_flow"],
                "whole_physics_multiplier": whole_physics_multiplier,
                "consistency_decay_steps": consistency_decay_steps,
                "consistency_min_scale": consistency_min_scale,
            },
            "geodesic_finetune": {
                "num_clusters": geodesic_clusters,
                "cluster_counts": cluster_counts,
                "steps_per_cluster": cluster_steps,
                "cycles": cluster_cycles,
                "final_whole_steps": final_steps,
                "left_axis": geodesic_left_axis,
                "left_fraction": geodesic_left_fraction,
            },
        },
        output_checkpoint,
    )
    print(f"[finetune] wrote checkpoint {output_checkpoint}", flush=True)
    write_loss_csv(out_dir / "physics_only_finetune_loss_history.csv", history)

    pred_data = run_inference(
        model,
        pressure_head,
        data,
        inference_batch,
        workers,
        out_dir,
        label_mean,
        label_scale,
        physics_cfg,
        tke_scale,
        tdr_scale,
        temperature_scale,
        save_npz=save_npz,
    )
    write_prediction_summary(out_dir / "physics_only_finetune_prediction_summary.csv", pred_data)
    write_pressure_drop_summary(
        out_dir / "physics_only_finetune_pressure_drop_summary.csv",
        pred_data,
        pressure_drop_axis,
        pressure_drop_slice_fraction,
        pressure_drop_inlet_side,
        inlet_center=pressure_drop_inlet_center,
        outlet_center=pressure_drop_outlet_center,
        box_half_widths=pressure_drop_box_half_widths,
    )
    write_prediction_csv(out_dir / "physics_only_finetune_prediction_points.csv", pred_data)
    write_case1_style_pressure_drop_txt(out_dir / "physics_only_finetune_pressure_inlet_outlet.txt", pred_data, rho)
    plot_fields(pred_data, out_dir, plot_max_points)
    meta = {
        "mode": "physics_only_finetune",
        "source_checkpoint": str(ckpt_path),
        "output_checkpoint": str(output_checkpoint),
        "source_geometry": data.source,
        "geometry_sampling_mode": data.sampling_mode,
        "geometry_descriptors": None if data.geometry_descriptors is None else data.geometry_descriptors.tolist(),
        "geometry_similarity_distance": data.geometry_similarity_distance,
        "geometry_similarity_ratio": data.geometry_similarity_ratio,
        "num_points": int(data.xyz_norm.shape[0]),
        "num_boundary_points": 0 if data.boundary_features is None else int(data.boundary_features.shape[0]),
        "normalization_min": data.normalization_min.tolist(),
        "normalization_range": data.normalization_range.tolist(),
        "geometry_bounds": data.geometry_bounds.tolist(),
        "losses_enabled": weights,
        "input_dim": input_dim,
        "feature_names": LOCAL_CHART_FEATURE_NAMES[:input_dim],
        "geodesic_finetune": {
            "num_clusters": geodesic_clusters,
            "cluster_counts": cluster_counts,
            "steps_per_cluster": cluster_steps,
            "cycles": cluster_cycles,
            "final_whole_steps": final_steps,
            "left_axis": geodesic_left_axis,
            "left_fraction": geodesic_left_fraction,
        },
        "pressure_decomposition": pressure_cfg.__dict__,
        "initial_delta_p": initial_delta_p,
        "initial_delta_p_source": initial_delta_p_source,
        "delta_p_admissible_range": [delta_p_min_admissible, delta_p_max_admissible],
        "final_delta_p": delta_p_current,
        "starccm_physics": physics_cfg.__dict__,
        "latent_scales": {
            "tke_scale": tke_scale,
            "tdr_scale": tdr_scale,
            "temperature_scale": temperature_scale,
            "k_residual_scale": k_residual_scale,
            "epsilon_residual_scale": epsilon_residual_scale,
            "energy_scale": energy_scale,
        },
        "notes": [
            "No supervised labels are used in this fine-tuning run.",
            "The checkpoint label_mean/label_scale are reused for velocity and latent output decoding.",
            "Physical pressure is reconstructed as outlet_pressure + delta_p_new*p_shape.",
            "delta_p_new is initialized from the configured bedrock pressure-head strategy and remains trainable.",
            "The new geometry normalization_range is used for spatial derivatives in the physics residual.",
            "Raw-output, decoded physical-output, pressure-range, and parameter-drift penalties keep the model close to the supervised checkpoint.",
            "STEP-derived inlet/outlet centers are used for boundary conditions and pressure-drop reporting.",
            "Reserved port samples and integrated inlet/outlet volumetric-flow losses enforce the configured mass flow.",
            "Bedrock consistency decays during whole-geometry training while physics and boundary objectives are strengthened.",
        ],
    }
    (out_dir / "physics_only_finetune_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
