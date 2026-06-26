#!/usr/bin/env python3
"""Build unified enriched STAR-CCM datasets from mixed simulation/geometry files.

The script accepts internal and external source lists containing NPZ, CSV, STL,
STEP/STP, and optionally EnSight .case files.  Each source is converted to a
common feature table:

    x, y, z,
    distance_to_inlet,
    distance_to_outlet,
    distance_to_wall,
    axial_inlet_to_outlet,
    radial_to_inlet_outlet_axis,
    signed_distance_proxy,
    wall_proximity

Labeled CFD files also provide y = [u, v, w, p].  Geometry-only files provide
feature rows with label_mask=false, useful for physics-only residual sampling.
The output writes one unified internal NPZ and one unified external NPZ with
the same robust normalization statistics.
"""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree

try:
    import trimesh
except Exception:
    trimesh = None

try:
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
except Exception:
    vtk = None
    vtk_to_numpy = None


INTERNAL_COLUMNS = [
    "Total Pressure (Pa)",
    "Static Pressure (Pa)",
    "Velocity: Magnitude (m/s)",
    "Pressure (Pa)",
    "Wall Y+",
    "Wall Distance (m)",
    "Wall Proximity Indicator",
    "Velocity[i] (m/s)",
    "Velocity[j] (m/s)",
    "Velocity[k] (m/s)",
    "X (m)",
    "Y (m)",
    "Z (m)",
]

FEATURE_NAMES = [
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
]
LABEL_NAMES = ["u", "v", "w", "p"]


@dataclass
class SourceData:
    group: str
    name: str
    path: str
    xyz: np.ndarray
    labels: np.ndarray
    label_mask: np.ndarray
    wall_distance: np.ndarray
    wall_proximity: np.ndarray
    point_type: np.ndarray
    inlet_center: np.ndarray | None
    outlet_center: np.ndarray | None
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    total_rows_before_filter: int
    total_rows_after_filter: int
    notes: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal", nargs="*", default=[], help="Internal NPZ/CSV/STL/STEP/.case source paths.")
    parser.add_argument("--external", nargs="*", default=[], help="External NPZ/CSV/STL/STEP/.case source paths.")
    parser.add_argument(
        "--internal-glob",
        nargs="*",
        default=[],
        help="Glob patterns for internal sources, for example '/path/internal-results/*.npz'.",
    )
    parser.add_argument("--external-glob", nargs="*", default=[], help="Glob patterns for external sources.")
    parser.add_argument(
        "--out-dir",
        default="/home/parsa/projects/physicsnemo-sym/outputs/unified_starccm_enriched_data",
    )
    parser.add_argument("--internal-out", default="unified_internal_enriched_data.npz")
    parser.add_argument("--external-out", default="unified_external_enriched_data.npz")
    parser.add_argument("--append-internal", default="", help="Existing enriched NPZ to prepend to internal output.")
    parser.add_argument("--append-external", default="", help="Existing enriched NPZ to prepend to external output.")
    parser.add_argument("--max-points-per-source", type=int, default=300000)
    parser.add_argument("--geometry-surface-samples", type=int, default=250000)
    parser.add_argument("--geometry-volume-samples", type=int, default=150000)
    parser.add_argument("--low-x-fraction", type=float, default=0.003)
    parser.add_argument("--port-tolerance", type=float, default=0.02)
    parser.add_argument("--max-speed", type=float, default=100.0)
    parser.add_argument("--max-abs-pressure", type=float, default=1.0e6)
    parser.add_argument("--coord-quantile-clip", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--compress", action="store_true", help="Use np.savez_compressed; slower but smaller.")
    return parser.parse_args()


def expand_sources(paths: Iterable[str], globs: Iterable[str]) -> list[Path]:
    result = [Path(p).expanduser().resolve() for p in paths]
    for pattern in globs:
        result.extend(sorted(Path().glob(pattern) if not pattern.startswith("/") else Path("/").glob(pattern[1:])))
    seen: set[str] = set()
    unique: list[Path] = []
    for path in result:
        key = str(path)
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return unique


def sample_rows(n: int, max_points: int, rng: np.random.Generator) -> np.ndarray:
    if max_points <= 0 or n <= max_points:
        return np.arange(n)
    return np.sort(rng.choice(n, size=max_points, replace=False))


def filter_labeled_rows(
    xyz: np.ndarray,
    labels: np.ndarray,
    wall_distance: np.ndarray,
    wall_proximity: np.ndarray,
    max_speed: float,
    max_abs_pressure: float,
    coord_quantile_clip: float,
) -> np.ndarray:
    mask = np.isfinite(xyz).all(axis=1)
    mask &= np.isfinite(labels).all(axis=1)
    speed = np.linalg.norm(labels[:, :3], axis=1)
    mask &= speed < float(max_speed)
    mask &= np.abs(labels[:, 3]) < float(max_abs_pressure)
    if coord_quantile_clip > 0.0 and xyz.shape[0] > 10:
        q = float(coord_quantile_clip)
        lo = np.quantile(xyz[mask], q, axis=0)
        hi = np.quantile(xyz[mask], 1.0 - q, axis=0)
        mask &= ((xyz >= lo.reshape(1, 3)) & (xyz <= hi.reshape(1, 3))).all(axis=1)
    wall_distance[~np.isfinite(wall_distance) | (np.abs(wall_distance) > 1.0e10)] = np.nan
    wall_proximity[~np.isfinite(wall_proximity) | (np.abs(wall_proximity) > 1.0e10)] = np.nan
    return mask


def load_internal_table(path: Path, group: str, args: argparse.Namespace, rng: np.random.Generator) -> SourceData:
    notes: list[str] = []
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if "data" in data:
                arr = np.asarray(data["data"])
            elif "xyz_raw" in data and "y_raw" in data:
                return load_external_cache(path, group, args, rng)
            else:
                raise KeyError(f"{path} has no supported keys. Found: {list(data.keys())}")
    elif path.suffix.lower() == ".csv":
        arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported internal table path: {path}")

    total_before = int(arr.shape[0])
    if arr.ndim != 2 or arr.shape[1] < 13:
        raise ValueError(f"Expected 13-column internal table in {path}, got shape {arr.shape}")
    xyz = arr[:, [10, 11, 12]].astype(np.float32, copy=True)
    labels = arr[:, [7, 8, 9, 3]].astype(np.float32, copy=True)
    with np.errstate(over="ignore", invalid="ignore"):
        wall_distance = arr[:, 5].astype(np.float32, copy=True)
        wall_proximity = arr[:, 6].astype(np.float32, copy=True)
    mask = filter_labeled_rows(
        xyz,
        labels,
        wall_distance,
        wall_proximity,
        args.max_speed,
        args.max_abs_pressure,
        args.coord_quantile_clip,
    )
    xyz, labels = xyz[mask], labels[mask]
    wall_distance, wall_proximity = wall_distance[mask], wall_proximity[mask]
    idx = sample_rows(xyz.shape[0], args.max_points_per_source, rng)
    xyz, labels = xyz[idx], labels[idx]
    wall_distance, wall_proximity = wall_distance[idx], wall_proximity[idx]
    inlet_center, outlet_center = estimate_port_centers(xyz, args.low_x_fraction)
    return SourceData(
        group=group,
        name=path.stem,
        path=str(path),
        xyz=xyz,
        labels=labels,
        label_mask=np.ones((xyz.shape[0],), dtype=bool),
        wall_distance=wall_distance,
        wall_proximity=wall_proximity,
        point_type=np.zeros((xyz.shape[0],), dtype=np.int16),
        inlet_center=inlet_center,
        outlet_center=outlet_center,
        bounds_min=xyz.min(axis=0),
        bounds_max=xyz.max(axis=0),
        total_rows_before_filter=total_before,
        total_rows_after_filter=int(mask.sum()),
        notes=notes,
    )


def load_external_cache(path: Path, group: str, args: argparse.Namespace, rng: np.random.Generator) -> SourceData:
    with np.load(path, allow_pickle=False) as data:
        xyz = np.asarray(data["xyz_raw"], dtype=np.float32)
        labels = np.asarray(data["y_raw"], dtype=np.float32)
    if labels.ndim != 2 or labels.shape[1] < 4:
        raise ValueError(f"Expected y_raw with at least 4 columns in {path}, got {labels.shape}")
    labels = labels[:, :4].astype(np.float32, copy=True)
    total_before = int(xyz.shape[0])
    wall_distance = np.full((xyz.shape[0],), np.nan, dtype=np.float32)
    wall_proximity = np.full((xyz.shape[0],), np.nan, dtype=np.float32)
    mask = filter_labeled_rows(
        xyz,
        labels,
        wall_distance,
        wall_proximity,
        args.max_speed,
        args.max_abs_pressure,
        args.coord_quantile_clip,
    )
    xyz, labels = xyz[mask], labels[mask]
    wall_distance, wall_proximity = wall_distance[mask], wall_proximity[mask]
    idx = sample_rows(xyz.shape[0], args.max_points_per_source, rng)
    xyz, labels = xyz[idx], labels[idx]
    wall_distance, wall_proximity = wall_distance[idx], wall_proximity[idx]
    inlet_center, outlet_center = estimate_port_centers(xyz, args.low_x_fraction)
    return SourceData(
        group=group,
        name=path.stem,
        path=str(path),
        xyz=xyz,
        labels=labels,
        label_mask=np.ones((xyz.shape[0],), dtype=bool),
        wall_distance=wall_distance,
        wall_proximity=wall_proximity,
        point_type=np.zeros((xyz.shape[0],), dtype=np.int16),
        inlet_center=inlet_center,
        outlet_center=outlet_center,
        bounds_min=xyz.min(axis=0),
        bounds_max=xyz.max(axis=0),
        total_rows_before_filter=total_before,
        total_rows_after_filter=int(mask.sum()),
        notes=["wall_distance unavailable in external cache; will be imputed or filled from geometry surface if provided"],
    )


def load_mesh_points(path: Path, group: str, args: argparse.Namespace, rng: np.random.Generator) -> SourceData:
    if trimesh is None:
        raise RuntimeError("trimesh is required for STL/STEP geometry sources")
    mesh = trimesh.load_mesh(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Could not load {path} as a trimesh mesh")
    surface_n = max(0, int(args.geometry_surface_samples))
    volume_n = max(0, int(args.geometry_volume_samples))
    surface, _ = trimesh.sample.sample_surface(mesh, surface_n, seed=int(rng.integers(0, 2**31 - 1)))
    surface = np.asarray(surface, dtype=np.float32)
    volume = np.zeros((0, 3), dtype=np.float32)
    if volume_n > 0 and bool(mesh.is_watertight):
        volume = sample_mesh_volume(mesh, volume_n, rng)
    xyz = np.concatenate([surface, volume], axis=0).astype(np.float32)
    labels = np.zeros((xyz.shape[0], 4), dtype=np.float32)
    label_mask = np.zeros((xyz.shape[0],), dtype=bool)
    wall_distance = np.zeros((xyz.shape[0],), dtype=np.float32)
    if volume.shape[0]:
        tree = cKDTree(surface)
        wall_distance[surface.shape[0] :] = tree.query(volume, workers=-1)[0].astype(np.float32)
    wall_proximity = np.exp(-wall_distance / max(float(np.nanpercentile(wall_distance, 95)), 1.0e-8)).astype(np.float32)
    point_type = np.concatenate(
        [np.full((surface.shape[0],), 1, dtype=np.int16), np.full((volume.shape[0],), 2, dtype=np.int16)]
    )
    inlet_center, outlet_center = estimate_port_centers(xyz, args.low_x_fraction)
    return SourceData(
        group=group,
        name=path.stem,
        path=str(path),
        xyz=xyz,
        labels=labels,
        label_mask=label_mask,
        wall_distance=wall_distance,
        wall_proximity=wall_proximity,
        point_type=point_type,
        inlet_center=inlet_center,
        outlet_center=outlet_center,
        bounds_min=xyz.min(axis=0),
        bounds_max=xyz.max(axis=0),
        total_rows_before_filter=int(xyz.shape[0]),
        total_rows_after_filter=int(xyz.shape[0]),
        notes=["geometry-only source; labels are masked out"],
    )


def sample_mesh_volume(mesh, n: int, rng: np.random.Generator) -> np.ndarray:
    bounds = np.asarray(mesh.bounds, dtype=np.float32)
    collected: list[np.ndarray] = []
    total = 0
    tries = 0
    while total < n and tries < 200:
        tries += 1
        batch = max(50000, 3 * (n - total))
        pts = rng.uniform(bounds[0], bounds[1], size=(batch, 3)).astype(np.float32)
        inside = mesh.contains(pts)
        pts = pts[inside]
        if pts.size:
            take = min(n - total, pts.shape[0])
            collected.append(pts[:take])
            total += take
    if not collected:
        return np.zeros((0, 3), dtype=np.float32)
    return np.concatenate(collected, axis=0).astype(np.float32)


def load_ensight_case(path: Path, group: str, args: argparse.Namespace, rng: np.random.Generator) -> list[SourceData]:
    if vtk is None or vtk_to_numpy is None:
        raise RuntimeError("VTK is required to read EnSight .case sources")
    reader = vtk.vtkEnSightGoldBinaryReader()
    reader.SetCaseFileName(str(path))
    reader.ReadAllVariablesOn()
    reader.Update()
    output = reader.GetOutput()
    sources: list[SourceData] = []
    for block_id in range(output.GetNumberOfBlocks()):
        block = output.GetBlock(block_id)
        if block is None:
            continue
        name = output.GetMetaData(block_id).Get(vtk.vtkCompositeDataSet.NAME()) if output.GetMetaData(block_id) else f"block_{block_id}"
        centers = vtk.vtkCellCenters()
        centers.SetInputData(block)
        centers.VertexCellsOff()
        centers.Update()
        xyz = vtk_to_numpy(centers.GetOutput().GetPoints().GetData()).astype(np.float32, copy=True)
        cell_data = block.GetCellData()
        pressure_arr = cell_data.GetArray("Pressure")
        velocity_arr = cell_data.GetArray("Velocity")
        if pressure_arr is not None and velocity_arr is not None:
            p = vtk_to_numpy(pressure_arr).astype(np.float32, copy=True).reshape(-1, 1)
            v = vtk_to_numpy(velocity_arr).astype(np.float32, copy=True).reshape(-1, 3)
            labels = np.concatenate([v, p], axis=1)
            label_mask = np.ones((xyz.shape[0],), dtype=bool)
        else:
            labels = np.zeros((xyz.shape[0], 4), dtype=np.float32)
            label_mask = np.zeros((xyz.shape[0],), dtype=bool)
        wall_distance = np.full((xyz.shape[0],), np.nan, dtype=np.float32)
        wall_proximity = np.full((xyz.shape[0],), np.nan, dtype=np.float32)
        mask = (
            filter_labeled_rows(
                xyz,
                labels,
                wall_distance,
                wall_proximity,
                args.max_speed,
                args.max_abs_pressure,
                args.coord_quantile_clip,
            )
            if label_mask.any()
            else np.isfinite(xyz).all(axis=1)
        )
        xyz, labels, label_mask = xyz[mask], labels[mask], label_mask[mask]
        wall_distance, wall_proximity = wall_distance[mask], wall_proximity[mask]
        idx = sample_rows(xyz.shape[0], args.max_points_per_source, rng)
        xyz, labels, label_mask = xyz[idx], labels[idx], label_mask[idx]
        wall_distance, wall_proximity = wall_distance[idx], wall_proximity[idx]
        inlet_center, outlet_center = estimate_port_centers(xyz, args.low_x_fraction)
        block_name_l = str(name).strip().lower()
        if "inlet" in block_name_l:
            point_type_value = 3
        elif "outlet" in block_name_l:
            point_type_value = 4
        elif "coolant" in block_name_l and block_id == 0:
            point_type_value = 0
        else:
            point_type_value = 1
        sources.append(
            SourceData(
                group=group,
                name=f"{path.stem}_block{block_id}_{str(name).strip().replace(' ', '_')}",
                path=str(path),
                xyz=xyz,
                labels=labels,
                label_mask=label_mask,
                wall_distance=wall_distance,
                wall_proximity=wall_proximity,
                point_type=np.full((xyz.shape[0],), point_type_value, dtype=np.int16),
                inlet_center=inlet_center,
                outlet_center=outlet_center,
                bounds_min=xyz.min(axis=0),
                bounds_max=xyz.max(axis=0),
                total_rows_before_filter=int(block.GetNumberOfCells()),
                total_rows_after_filter=int(mask.sum()),
                notes=[f"loaded from EnSight block {block_id}: {str(name).strip()}"],
            )
        )
    return sources


def estimate_port_centers(xyz: np.ndarray, low_x_fraction: float) -> tuple[np.ndarray | None, np.ndarray | None]:
    if xyz.shape[0] == 0:
        return None, None
    x_min = float(np.nanmin(xyz[:, 0]))
    x_span = max(float(np.nanmax(xyz[:, 0]) - x_min), 1.0e-12)
    tol = max(float(low_x_fraction) * x_span, 1.0e-5)
    low_x = xyz[:, 0] <= x_min + tol
    inlet_like = xyz[low_x & (xyz[:, 1] < 0.0)]
    outlet_like = xyz[low_x & (xyz[:, 1] >= 0.0)]
    inlet = inlet_like.mean(axis=0).astype(np.float32) if inlet_like.shape[0] else None
    outlet = outlet_like.mean(axis=0).astype(np.float32) if outlet_like.shape[0] else None
    return inlet, outlet


def robust_center_scale(values: np.ndarray, q_low: float = 1.0, q_high: float = 99.0) -> tuple[np.ndarray, np.ndarray]:
    center = np.nanmedian(values, axis=0).astype(np.float32)
    lo = np.nanpercentile(values, q_low, axis=0)
    hi = np.nanpercentile(values, q_high, axis=0)
    scale = ((hi - lo) / 4.6527).astype(np.float32)
    fallback = np.nanstd(values, axis=0).astype(np.float32)
    scale = np.where(np.isfinite(scale) & (scale > 1.0e-12), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 1.0e-12), scale, 1.0).astype(np.float32)
    center = np.where(np.isfinite(center), center, 0.0).astype(np.float32)
    return center, scale


def collect_surface_points(sources: list[SourceData]) -> np.ndarray:
    clouds = [src.xyz[src.point_type == 1] for src in sources if np.any(src.point_type == 1)]
    if not clouds:
        return np.zeros((0, 3), dtype=np.float32)
    return np.concatenate(clouds, axis=0).astype(np.float32)


def reference_ports(sources: list[SourceData]) -> tuple[np.ndarray | None, np.ndarray | None]:
    inlets = [src.inlet_center for src in sources if src.inlet_center is not None]
    outlets = [src.outlet_center for src in sources if src.outlet_center is not None]
    inlet_ref = np.median(np.stack(inlets, axis=0), axis=0).astype(np.float32) if inlets else None
    outlet_ref = np.median(np.stack(outlets, axis=0), axis=0).astype(np.float32) if outlets else None
    return inlet_ref, outlet_ref


def build_features(
    src: SourceData,
    inlet_ref: np.ndarray | None,
    outlet_ref: np.ndarray | None,
    surface_tree: cKDTree | None,
) -> tuple[np.ndarray, dict[str, float]]:
    xyz = src.xyz.astype(np.float32, copy=False)
    n = xyz.shape[0]
    inlet = inlet_ref if inlet_ref is not None else src.inlet_center
    outlet = outlet_ref if outlet_ref is not None else src.outlet_center
    if inlet is None:
        inlet = np.asarray([np.nanmin(xyz[:, 0]), np.nanmin(xyz[:, 1]), np.nanmedian(xyz[:, 2])], dtype=np.float32)
    if outlet is None:
        outlet = np.asarray([np.nanmin(xyz[:, 0]), np.nanmax(xyz[:, 1]), np.nanmedian(xyz[:, 2])], dtype=np.float32)

    dist_inlet = np.linalg.norm(xyz - inlet.reshape(1, 3), axis=1)
    dist_outlet = np.linalg.norm(xyz - outlet.reshape(1, 3), axis=1)
    axis = outlet - inlet
    axis_len = max(float(np.linalg.norm(axis)), 1.0e-12)
    axis_unit = axis / axis_len
    rel = xyz - inlet.reshape(1, 3)
    axial = np.clip((rel @ axis_unit) / axis_len, -2.0, 3.0)
    radial = np.linalg.norm(rel - ((rel @ axis_unit).reshape(-1, 1) * axis_unit.reshape(1, 3)), axis=1)

    wall_distance = src.wall_distance.astype(np.float32, copy=True)
    missing_wall = ~np.isfinite(wall_distance)
    if missing_wall.any() and surface_tree is not None:
        wall_distance[missing_wall] = surface_tree.query(xyz[missing_wall], workers=-1)[0].astype(np.float32)
    if np.all(~np.isfinite(wall_distance)):
        wall_distance[:] = np.nan
    wall_scale = np.nanpercentile(wall_distance, 95) if np.isfinite(wall_distance).any() else np.nan
    if not np.isfinite(wall_scale) or wall_scale <= 0.0:
        wall_scale = max(float(np.nanpercentile(radial, 95)), 1.0e-6)
    wall_proximity = src.wall_proximity.astype(np.float32, copy=True)
    missing_prox = ~np.isfinite(wall_proximity)
    wall_proximity[missing_prox] = np.exp(-np.nan_to_num(wall_distance[missing_prox], nan=wall_scale) / wall_scale)
    signed_distance_proxy = np.nan_to_num(wall_distance, nan=wall_scale).astype(np.float32)

    features = np.column_stack(
        [
            xyz,
            dist_inlet,
            dist_outlet,
            wall_distance,
            axial,
            radial,
            signed_distance_proxy,
            wall_proximity,
        ]
    ).astype(np.float32)
    stats = {
        "distance_to_inlet_min": float(np.nanmin(dist_inlet)),
        "distance_to_outlet_min": float(np.nanmin(dist_outlet)),
        "wall_distance_nan_fraction": float(np.mean(~np.isfinite(src.wall_distance))) if n else 1.0,
    }
    return features, stats


def load_sources(paths: list[Path], group: str, args: argparse.Namespace) -> list[SourceData]:
    loaded: list[SourceData] = []
    for i, path in enumerate(paths):
        rng = np.random.default_rng(int(args.seed) + 1009 * (i + 1) + (0 if group == "internal" else 100000))
        suffix = path.suffix.lower()
        print(f"[load] {group}: {path}", flush=True)
        if suffix in {".npz", ".csv"}:
            if suffix == ".npz":
                with np.load(path, allow_pickle=False) as data:
                    keys = set(data.keys())
                if {"xyz_raw", "y_raw"}.issubset(keys):
                    loaded.append(load_external_cache(path, group, args, rng))
                else:
                    loaded.append(load_internal_table(path, group, args, rng))
            else:
                loaded.append(load_internal_table(path, group, args, rng))
        elif suffix in {".stl", ".step", ".stp"}:
            loaded.append(load_mesh_points(path, group, args, rng))
        elif suffix == ".case":
            loaded.extend(load_ensight_case(path, group, args, rng))
        else:
            warnings.warn(f"Skipping unsupported source {path}")
    return loaded


def normalize_and_pack(
    sources: list[SourceData],
    feature_center: np.ndarray,
    feature_scale: np.ndarray,
    label_center: np.ndarray,
    label_scale: np.ndarray,
    inlet_ref: np.ndarray | None,
    outlet_ref: np.ndarray | None,
    surface_tree: cKDTree | None,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    features_list: list[np.ndarray] = []
    raw_features_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    raw_labels_list: list[np.ndarray] = []
    label_mask_list: list[np.ndarray] = []
    source_id_list: list[np.ndarray] = []
    point_type_list: list[np.ndarray] = []
    summaries: list[dict] = []
    for source_id, src in enumerate(sources):
        features, feature_stats = build_features(src, inlet_ref, outlet_ref, surface_tree)
        filled_features = np.where(np.isfinite(features), features, feature_center.reshape(1, -1)).astype(np.float32)
        features_norm = ((filled_features - feature_center.reshape(1, -1)) / feature_scale.reshape(1, -1)).astype(np.float32)
        labels_norm = ((src.labels - label_center.reshape(1, -1)) / label_scale.reshape(1, -1)).astype(np.float32)
        labels_norm[~src.label_mask] = 0.0
        features_list.append(features_norm)
        raw_features_list.append(features.astype(np.float32))
        labels_list.append(labels_norm)
        raw_labels_list.append(src.labels.astype(np.float32))
        label_mask_list.append(src.label_mask.astype(bool))
        source_id_list.append(np.full((src.xyz.shape[0],), source_id, dtype=np.int32))
        point_type_list.append(src.point_type.astype(np.int16))
        summary = asdict(src)
        for key in ["xyz", "labels", "label_mask", "wall_distance", "wall_proximity", "point_type"]:
            summary.pop(key, None)
        for key in ["inlet_center", "outlet_center", "bounds_min", "bounds_max"]:
            val = summary[key]
            summary[key] = val.tolist() if isinstance(val, np.ndarray) else val
        summary.update(feature_stats)
        summaries.append(summary)
    if features_list:
        features_norm = np.concatenate(features_list, axis=0)
        raw_features = np.concatenate(raw_features_list, axis=0)
        labels_norm = np.concatenate(labels_list, axis=0)
        raw_labels = np.concatenate(raw_labels_list, axis=0)
        label_mask = np.concatenate(label_mask_list, axis=0)
        source_id = np.concatenate(source_id_list, axis=0)
        point_type = np.concatenate(point_type_list, axis=0)
    else:
        features_norm = np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
        raw_features = np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
        labels_norm = np.zeros((0, len(LABEL_NAMES)), dtype=np.float32)
        raw_labels = np.zeros((0, len(LABEL_NAMES)), dtype=np.float32)
        label_mask = np.zeros((0,), dtype=bool)
        source_id = np.zeros((0,), dtype=np.int32)
        point_type = np.zeros((0,), dtype=np.int16)
    return (
        {
            "raw_features": raw_features,
            "enriched_features": features_norm,
            "raw_labels": raw_labels,
            "labels": labels_norm,
            "label_mask": label_mask,
            "source_id": source_id,
            "point_type": point_type,
        },
        summaries,
    )


def append_existing(packed: dict[str, np.ndarray], existing_path: str) -> dict[str, np.ndarray]:
    if not existing_path:
        return packed
    path = Path(existing_path).expanduser().resolve()
    if not path.exists():
        warnings.warn(f"append file does not exist, skipping: {path}")
        return packed
    with np.load(path, allow_pickle=False) as data:
        old_features = np.asarray(data["enriched_features"], dtype=np.float32)
        old_labels = np.asarray(data["labels"], dtype=np.float32)
        old_raw_features = np.asarray(
            data.get("raw_features", np.full_like(old_features, np.nan, dtype=np.float32)),
            dtype=np.float32,
        )
        old_raw_labels = np.asarray(
            data.get("raw_labels", np.full_like(old_labels, np.nan, dtype=np.float32)),
            dtype=np.float32,
        )
        old_mask = np.asarray(data["label_mask"], dtype=bool)
        old_source = np.asarray(data.get("source_id", np.zeros((old_features.shape[0],), dtype=np.int32)), dtype=np.int32)
        old_type = np.asarray(data.get("point_type", np.zeros((old_features.shape[0],), dtype=np.int16)), dtype=np.int16)
    source_offset = int(old_source.max() + 1) if old_source.size else 0
    packed["source_id"] = packed["source_id"] + source_offset
    return {
        "raw_features": np.concatenate([old_raw_features, packed["raw_features"]], axis=0),
        "enriched_features": np.concatenate([old_features, packed["enriched_features"]], axis=0),
        "raw_labels": np.concatenate([old_raw_labels, packed["raw_labels"]], axis=0),
        "labels": np.concatenate([old_labels, packed["labels"]], axis=0),
        "label_mask": np.concatenate([old_mask, packed["label_mask"]], axis=0),
        "source_id": np.concatenate([old_source, packed["source_id"]], axis=0),
        "point_type": np.concatenate([old_type, packed["point_type"]], axis=0),
    }


def save_npz(path: Path, payload: dict[str, np.ndarray], compress: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = np.savez_compressed if compress else np.savez
    writer(path, **payload)
    print(f"[write] {path} ({path.stat().st_size / 1024**2:.1f} MiB)", flush=True)


def main() -> None:
    args = parse_args()
    internal_paths = expand_sources(args.internal, args.internal_glob)
    external_paths = expand_sources(args.external, args.external_glob)
    out_dir = Path(args.out_dir).expanduser().resolve()

    internal_sources = load_sources(internal_paths, "internal", args)
    external_sources = load_sources(external_paths, "external", args)
    all_sources = internal_sources + external_sources
    if not all_sources:
        raise FileNotFoundError("No supported sources were loaded.")

    inlet_ref, outlet_ref = reference_ports(all_sources)
    report: dict[str, object] = {
        "feature_names": FEATURE_NAMES,
        "label_names": LABEL_NAMES,
        "reference_inlet_center": inlet_ref.tolist() if inlet_ref is not None else None,
        "reference_outlet_center": outlet_ref.tolist() if outlet_ref is not None else None,
        "port_warnings": [],
    }
    for src in all_sources:
        if inlet_ref is not None and src.inlet_center is not None:
            d = float(np.linalg.norm(src.inlet_center - inlet_ref))
            if d > float(args.port_tolerance):
                report["port_warnings"].append({"source": src.name, "port": "inlet_like", "distance_to_reference": d})
        if outlet_ref is not None and src.outlet_center is not None:
            d = float(np.linalg.norm(src.outlet_center - outlet_ref))
            if d > float(args.port_tolerance):
                report["port_warnings"].append({"source": src.name, "port": "outlet_like", "distance_to_reference": d})

    surface_points = collect_surface_points(all_sources)
    surface_tree = cKDTree(surface_points) if surface_points.shape[0] else None
    if surface_tree is None:
        report["surface_distance_note"] = "No geometry surface source was provided; missing wall distances are robustly imputed."

    raw_feature_blocks = []
    label_blocks = []
    for src in all_sources:
        features, _ = build_features(src, inlet_ref, outlet_ref, surface_tree)
        raw_feature_blocks.append(features)
        if src.label_mask.any():
            label_blocks.append(src.labels[src.label_mask])
    raw_features = np.concatenate(raw_feature_blocks, axis=0)
    feature_center, feature_scale = robust_center_scale(raw_features)
    raw_features_filled = np.where(np.isfinite(raw_features), feature_center.reshape(1, -1), raw_features)
    feature_center, feature_scale = robust_center_scale(np.where(np.isfinite(raw_features), raw_features, feature_center))
    if not label_blocks:
        label_center = np.zeros((4,), dtype=np.float32)
        label_scale = np.ones((4,), dtype=np.float32)
    else:
        labels_all = np.concatenate(label_blocks, axis=0)
        label_center, label_scale = robust_center_scale(labels_all)

    internal_payload, internal_summary = normalize_and_pack(
        internal_sources, feature_center, feature_scale, label_center, label_scale, inlet_ref, outlet_ref, surface_tree
    )
    external_payload, external_summary = normalize_and_pack(
        external_sources, feature_center, feature_scale, label_center, label_scale, inlet_ref, outlet_ref, surface_tree
    )
    internal_payload = append_existing(internal_payload, args.append_internal)
    external_payload = append_existing(external_payload, args.append_external)

    common_payload = {
        "feature_names": np.asarray(FEATURE_NAMES),
        "label_names": np.asarray(LABEL_NAMES),
        "feature_center": feature_center.astype(np.float32),
        "feature_scale": feature_scale.astype(np.float32),
        "label_center": label_center.astype(np.float32),
        "label_scale": label_scale.astype(np.float32),
        "reference_inlet_center": np.asarray(inlet_ref if inlet_ref is not None else [np.nan, np.nan, np.nan], dtype=np.float32),
        "reference_outlet_center": np.asarray(outlet_ref if outlet_ref is not None else [np.nan, np.nan, np.nan], dtype=np.float32),
    }
    internal_payload.update(common_payload)
    external_payload.update(common_payload)

    internal_out = out_dir / args.internal_out
    external_out = out_dir / args.external_out
    save_npz(internal_out, internal_payload, bool(args.compress))
    save_npz(external_out, external_payload, bool(args.compress))

    report.update(
        {
            "internal_sources": internal_summary,
            "external_sources": external_summary,
            "internal_output": str(internal_out),
            "external_output": str(external_out),
            "feature_center": feature_center.tolist(),
            "feature_scale": feature_scale.tolist(),
            "label_center": label_center.tolist(),
            "label_scale": label_scale.tolist(),
        }
    )
    report_path = out_dir / "unified_enriched_data_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[write] {report_path}", flush=True)
    if report["port_warnings"]:
        print(f"[warn] port consistency warnings: {len(report['port_warnings'])}; see report JSON", flush=True)


if __name__ == "__main__":
    main()
