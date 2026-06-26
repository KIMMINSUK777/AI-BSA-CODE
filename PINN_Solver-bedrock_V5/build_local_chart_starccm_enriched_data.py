#!/usr/bin/env python3
"""Build canonical-geometry local-chart enriched STAR-CCM supervised datasets.

This is an M-PINN-inspired companion to build_unified_starccm_enriched_data.py.
It keeps supervised STAR-CCM rows, fits one deterministic local-chart atlas
from each paired STEP/STL fluid volume, and evaluates labeled and boundary
points against that shared atlas.

Supported supervised inputs:
  * internal STAR-CCM NPZ/CSV tables with columns used by the existing builder
  * cached NPZ files with xyz_raw/y_raw
  * EnSight .case files with Pressure and Velocity cell data

The output is one NPZ per source plus a manifest JSON. Per-source files avoid
building a single enormous in-memory array for tens of millions of cells.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree

try:
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
except Exception:
    vtk = None
    vtk_to_numpy = None

try:
    import trimesh

    TRIMESH_OK = True
except Exception:
    trimesh = None
    TRIMESH_OK = False

try:
    import cluster_geometry_by_xy_geodesic as geo_cluster
except Exception:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import cluster_geometry_by_xy_geodesic as geo_cluster
    except Exception:
        geo_cluster = None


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

BASE_FEATURE_NAMES = [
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

LOCAL_FEATURE_NAMES = [
    "source_x_norm",
    "source_y_norm",
    "source_z_norm",
    "source_axis_axial",
    "source_axis_lateral_1",
    "source_axis_lateral_2",
    "source_axis_radial",
    "chart_center_x_norm",
    "chart_center_y_norm",
    "chart_center_z_norm",
    "chart_center_axis_axial",
    "chart_center_axis_lateral_1",
    "chart_center_axis_lateral_2",
    "chart_local_x",
    "chart_local_y",
    "chart_local_z",
    "chart_local_axis_axial",
    "chart_local_axis_lateral_1",
    "chart_local_axis_lateral_2",
    "chart_radius",
    "chart_log_count",
    "chart_wall_distance_mean",
    "chart_wall_distance_std",
    "chart_cov_eig_1",
    "chart_cov_eig_2",
    "chart_cov_eig_3",
    "chart_anisotropy",
    "chart_planarity",
]

DIRECTIONAL_WALL_FEATURE_NAMES = [
    "wall_distance_x_minus",
    "wall_distance_x_plus",
    "wall_distance_y_minus",
    "wall_distance_y_plus",
    "wall_distance_z_minus",
    "wall_distance_z_plus",
]

GEOMETRY_DESCRIPTOR_NAMES = [
    "surface_area",
    "fluid_volume",
    "surface_area_to_volume_ratio",
    "equivalent_hydraulic_diameter",
    "surface_genus",
    "cross_section_area_min",
    "cross_section_area_mean",
    "cross_section_area_std",
    "cross_section_area_min_ratio",
    "number_of_strong_constrictions",
    "high_curvature_surface_fraction",
]

FEATURE_NAMES = BASE_FEATURE_NAMES + LOCAL_FEATURE_NAMES + DIRECTIONAL_WALL_FEATURE_NAMES + GEOMETRY_DESCRIPTOR_NAMES
LABEL_NAMES = ["u", "v", "w", "p"]
RAW_STAGE_SCHEMA_VERSION = 3
_GEOMETRY_MESH_CACHE: dict[str, object] = {}


@dataclass
class SourceData:
    group: str
    name: str
    path: str
    xyz: np.ndarray
    labels: np.ndarray
    wall_distance: np.ndarray
    wall_proximity: np.ndarray
    directional_wall_distance: np.ndarray | None
    inlet_center: np.ndarray | None
    outlet_center: np.ndarray | None
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    total_rows_before_filter: int
    total_rows_after_filter: int
    notes: list[str]
    geometry_descriptors: np.ndarray | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal", nargs="*", default=[], help="Internal NPZ/CSV/.case source paths.")
    parser.add_argument("--external", nargs="*", default=[], help="External cached NPZ/.case source paths.")
    parser.add_argument("--internal-glob", nargs="*", default=[], help="Glob patterns for internal sources.")
    parser.add_argument("--external-glob", nargs="*", default=[], help="Glob patterns for external sources.")
    parser.add_argument(
        "--internal-results-dir",
        default="",
        help="Directory containing B1/B2/... folders with paired STAR-CCM label NPZs and STEP/STL geometry.",
    )
    parser.add_argument(
        "--out-dir",
        default="/home/parsa/projects/physicsnemo-sym/outputs/local_chart_starccm_enriched_data",
    )
    parser.add_argument("--max-speed", type=float, default=100.0)
    parser.add_argument("--max-abs-pressure", type=float, default=1.0e6)
    parser.add_argument("--coord-quantile-clip", type=float, default=0.0)
    parser.add_argument("--low-x-fraction", type=float, default=0.003)
    parser.add_argument("--num-charts", type=int, default=256)
    parser.add_argument("--chart-fit-points", type=int, default=250000)
    parser.add_argument(
        "--canonical-sample-points",
        type=int,
        default=250000,
        help="Deterministic STEP/STL interior samples used to fit one shared chart atlas per geometry.",
    )
    parser.add_argument("--canonical-sampling-chunk-size", type=int, default=500000)
    parser.add_argument("--cross-section-bins", type=int, default=256)
    parser.add_argument("--strong-constriction-ratio", type=float, default=0.75)
    parser.add_argument("--high-curvature-angle-deg", type=float, default=30.0)
    parser.add_argument(
        "--normalization-sample-points",
        type=int,
        default=2000000,
        help="Rows sampled across sources for robust feature/label normalization. <=0 uses every row.",
    )
    parser.add_argument("--assign-chunk-size", type=int, default=1000000)
    parser.add_argument(
        "--directional-wall-chunk-size",
        type=int,
        default=50000,
        help="Rows per ray-cast chunk for x/y/z +/- wall-distance features.",
    )
    parser.add_argument(
        "--directional-wall-missing-value",
        type=float,
        default=1.0e6,
        help="Fallback distance when a directional mesh ray does not hit a wall.",
    )
    parser.add_argument("--boundary-surface-samples", type=int, default=1000000)
    parser.add_argument("--boundary-left-axis", choices=["x", "y", "z"], default="x")
    parser.add_argument("--boundary-left-fraction", type=float, default=0.05)
    parser.add_argument("--boundary-port-radius-scale", type=float, default=1.35)
    parser.add_argument(
        "--boundary-port-sample-fraction",
        type=float,
        default=0.1,
        help="Fraction of boundary rows reserved for each detected port; the remainder samples walls.",
    )
    parser.add_argument(
        "--max-points-per-source",
        type=int,
        default=1000000,
        help="Subsample after filtering. Default keeps up to one million rows per source; <=0 keeps all valid rows.",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--compress", action="store_true", help="Use compressed NPZ output.")
    parser.add_argument(
        "--resume-raw-stage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse compatible files already present in OUT_DIR/_raw_stage instead of rebuilding them.",
    )
    return parser.parse_args()


def expand_sources(paths: Iterable[str], globs: Iterable[str]) -> list[Path]:
    result = [Path(p).expanduser().resolve() for p in paths]
    for pattern in globs:
        result.extend(sorted(Path().glob(pattern) if not pattern.startswith("/") else Path("/").glob(pattern[1:])))
    unique: list[Path] = []
    seen: set[str] = set()
    for path in result:
        key = str(path)
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return unique


def discover_internal_results_sources(root: str | Path) -> list[Path]:
    root_path = Path(root).expanduser().resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"internal results directory not found: {root_path}")
    folders = sorted([p for p in root_path.iterdir() if p.is_dir()])
    if not folders:
        folders = [root_path]
    sources: list[Path] = []
    for folder in folders:
        label_candidates = sorted(list(folder.glob("*.npz")) + list(folder.glob("*.csv")) + list(folder.glob("*.case")))
        label_candidates = [
            path
            for path in label_candidates
            if not any(token in path.stem.lower() for token in ("geodesic", "cluster", "finetune", "prediction", "summary"))
        ]
        geometry_candidates = sorted(list(folder.glob("*.step")) + list(folder.glob("*.stp")) + list(folder.glob("*.stl")))
        if not label_candidates and not geometry_candidates:
            continue
        if not label_candidates:
            warnings.warn(f"Skipping {folder}: no STAR-CCM label NPZ/CSV/.case file found.")
            continue
        if not geometry_candidates:
            warnings.warn(f"Skipping {folder}: no paired STEP/STP/STL geometry file found.")
            continue
        if len(label_candidates) > 1:
            warnings.warn(f"{folder}: multiple label files found; using {label_candidates[0].name}.")
        if len(geometry_candidates) > 1:
            warnings.warn(f"{folder}: multiple geometry files found; using {geometry_candidates[0].name}.")
        sources.append(label_candidates[0].resolve())
    if not sources:
        raise FileNotFoundError(f"No paired label+geometry sources found under {root_path}")
    print(f"[discover] internal-results sources={len(sources)} root={root_path}", flush=True)
    for path in sources:
        print(f"[discover] {path.parent.name}: labels={path.name} geometry={find_sibling_geometry(str(path)).name}", flush=True)
    return sources


def finite_filter(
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
    if coord_quantile_clip > 0.0 and np.count_nonzero(mask) > 10:
        q = float(coord_quantile_clip)
        lo = np.quantile(xyz[mask], q, axis=0)
        hi = np.quantile(xyz[mask], 1.0 - q, axis=0)
        mask &= ((xyz >= lo.reshape(1, 3)) & (xyz <= hi.reshape(1, 3))).all(axis=1)
    bad_wall = ~np.isfinite(wall_distance) | (np.abs(wall_distance) > 1.0e10)
    bad_prox = ~np.isfinite(wall_proximity) | (np.abs(wall_proximity) > 1.0e10)
    wall_distance[bad_wall] = np.nan
    wall_proximity[bad_prox] = np.nan
    return mask


def maybe_subsample(src: SourceData, max_points: int, seed: int) -> SourceData:
    if max_points <= 0 or src.xyz.shape[0] <= max_points:
        return src
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(src.xyz.shape[0], size=int(max_points), replace=False))
    src.xyz = src.xyz[idx]
    src.labels = src.labels[idx]
    src.wall_distance = src.wall_distance[idx]
    src.wall_proximity = src.wall_proximity[idx]
    if src.directional_wall_distance is not None:
        src.directional_wall_distance = src.directional_wall_distance[idx]
    src.notes.append(f"debug subsampled to {max_points} rows")
    return src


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


def load_internal_table(path: Path, group: str, args: argparse.Namespace) -> SourceData:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if {"xyz_raw", "y_raw"}.issubset(data.files):
                return load_cached_npz(path, group, args)
            if "data" not in data.files:
                raise KeyError(f"{path} has no supported keys. Found: {list(data.files)}")
            arr = np.asarray(data["data"])
    elif path.suffix.lower() == ".csv":
        arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported internal table path: {path}")

    total_before = int(arr.shape[0])
    if arr.ndim != 2 or arr.shape[1] < len(INTERNAL_COLUMNS):
        raise ValueError(f"Expected at least {len(INTERNAL_COLUMNS)} columns in {path}, got {arr.shape}")
    xyz = arr[:, [10, 11, 12]].astype(np.float32, copy=True)
    labels = arr[:, [7, 8, 9, 3]].astype(np.float32, copy=True)
    with np.errstate(over="ignore", invalid="ignore"):
        wall_distance = arr[:, 5].astype(np.float32, copy=True)
        wall_proximity = arr[:, 6].astype(np.float32, copy=True)
    mask = finite_filter(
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
    inlet, outlet = estimate_port_centers(xyz, args.low_x_fraction)
    return maybe_subsample(
        SourceData(
            group=group,
            name=path.stem,
            path=str(path),
            xyz=xyz,
            labels=labels,
            wall_distance=wall_distance,
            wall_proximity=wall_proximity,
            directional_wall_distance=None,
            inlet_center=inlet,
            outlet_center=outlet,
            bounds_min=xyz.min(axis=0),
            bounds_max=xyz.max(axis=0),
            total_rows_before_filter=total_before,
            total_rows_after_filter=int(mask.sum()),
            notes=[],
        ),
        args.max_points_per_source,
        args.seed,
    )


def load_cached_npz(path: Path, group: str, args: argparse.Namespace) -> SourceData:
    with np.load(path, allow_pickle=False) as data:
        xyz = np.asarray(data["xyz_raw"], dtype=np.float32)
        labels = np.asarray(data["y_raw"], dtype=np.float32)[:, :4]
    total_before = int(xyz.shape[0])
    wall_distance = np.full((xyz.shape[0],), np.nan, dtype=np.float32)
    wall_proximity = np.full((xyz.shape[0],), np.nan, dtype=np.float32)
    mask = finite_filter(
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
    inlet, outlet = estimate_port_centers(xyz, args.low_x_fraction)
    return maybe_subsample(
        SourceData(
            group=group,
            name=path.stem,
            path=str(path),
            xyz=xyz,
            labels=labels,
            wall_distance=wall_distance,
            wall_proximity=wall_proximity,
            directional_wall_distance=None,
            inlet_center=inlet,
            outlet_center=outlet,
            bounds_min=xyz.min(axis=0),
            bounds_max=xyz.max(axis=0),
            total_rows_before_filter=total_before,
            total_rows_after_filter=int(mask.sum()),
            notes=["wall distance unavailable in cached xyz_raw/y_raw input"],
        ),
        args.max_points_per_source,
        args.seed,
    )


def load_ensight_case(path: Path, group: str, args: argparse.Namespace) -> list[SourceData]:
    if vtk is None or vtk_to_numpy is None:
        raise RuntimeError("VTK is required to read EnSight .case sources.")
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
        cell_data = block.GetCellData()
        pressure_arr = cell_data.GetArray("Pressure")
        velocity_arr = cell_data.GetArray("Velocity")
        if pressure_arr is None or velocity_arr is None:
            continue
        meta = output.GetMetaData(block_id)
        block_name = meta.Get(vtk.vtkCompositeDataSet.NAME()) if meta is not None and meta.Has(vtk.vtkCompositeDataSet.NAME()) else f"block_{block_id}"
        centers = vtk.vtkCellCenters()
        centers.SetInputData(block)
        centers.VertexCellsOff()
        centers.Update()
        xyz = vtk_to_numpy(centers.GetOutput().GetPoints().GetData()).astype(np.float32, copy=True)
        pressure = vtk_to_numpy(pressure_arr).astype(np.float32, copy=True).reshape(-1, 1)
        velocity = vtk_to_numpy(velocity_arr).astype(np.float32, copy=True).reshape(-1, 3)
        labels = np.concatenate([velocity, pressure], axis=1).astype(np.float32)
        wall_distance = np.full((xyz.shape[0],), np.nan, dtype=np.float32)
        wall_proximity = np.full((xyz.shape[0],), np.nan, dtype=np.float32)
        mask = finite_filter(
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
        if xyz.shape[0] == 0:
            continue
        inlet, outlet = estimate_port_centers(xyz, args.low_x_fraction)
        src = SourceData(
            group=group,
            name=f"{path.stem}_block{block_id}_{str(block_name).strip().replace(' ', '_')}",
            path=str(path),
            xyz=xyz,
            labels=labels,
            wall_distance=wall_distance,
            wall_proximity=wall_proximity,
            directional_wall_distance=None,
            inlet_center=inlet,
            outlet_center=outlet,
            bounds_min=xyz.min(axis=0),
            bounds_max=xyz.max(axis=0),
            total_rows_before_filter=int(block.GetNumberOfCells()),
            total_rows_after_filter=int(mask.sum()),
            notes=[f"loaded from EnSight block {block_id}: {str(block_name).strip()}"],
        )
        sources.append(maybe_subsample(src, args.max_points_per_source, args.seed + block_id))
    return sources


def load_sources(paths: list[Path], group: str, args: argparse.Namespace) -> list[SourceData]:
    sources: list[SourceData] = []
    for path in paths:
        print(f"[load] {group}: {path}", flush=True)
        suffix = path.suffix.lower()
        if suffix in {".npz", ".csv"}:
            sources.append(load_internal_table(path, group, args))
        elif suffix == ".case":
            sources.extend(load_ensight_case(path, group, args))
        else:
            warnings.warn(f"Skipping unsupported source {path}")
    return sources


def axis_basis(inlet: np.ndarray, outlet: np.ndarray) -> np.ndarray:
    axis = outlet - inlet
    axis_norm = np.linalg.norm(axis)
    if not np.isfinite(axis_norm) or axis_norm <= 1.0e-12:
        axis = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        axis = axis / axis_norm
    helper = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(axis @ helper)) > 0.9:
        helper = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    lateral_1 = np.cross(axis, helper)
    lateral_1 = lateral_1 / max(float(np.linalg.norm(lateral_1)), 1.0e-12)
    lateral_2 = np.cross(axis, lateral_1)
    lateral_2 = lateral_2 / max(float(np.linalg.norm(lateral_2)), 1.0e-12)
    return np.stack([axis, lateral_1, lateral_2], axis=1).astype(np.float32)


def fill_wall_features(wall_distance: np.ndarray, wall_proximity: np.ndarray, radial: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    wall_distance = wall_distance.astype(np.float32, copy=True)
    wall_proximity = wall_proximity.astype(np.float32, copy=True)
    wall_scale = np.nanpercentile(wall_distance, 95) if np.isfinite(wall_distance).any() else np.nan
    if not np.isfinite(wall_scale) or wall_scale <= 0.0:
        wall_scale = max(float(np.nanpercentile(radial, 95)), 1.0e-6)
    missing_wall = ~np.isfinite(wall_distance)
    wall_distance[missing_wall] = wall_scale
    missing_prox = ~np.isfinite(wall_proximity)
    wall_proximity[missing_prox] = np.exp(-wall_distance[missing_prox] / wall_scale)
    return wall_distance, wall_proximity, float(wall_scale)


def source_coordinates(src: SourceData) -> dict[str, np.ndarray | float]:
    xyz = src.xyz
    bbox_min = src.bounds_min.astype(np.float32)
    bbox_max = src.bounds_max.astype(np.float32)
    bbox_range = np.maximum(bbox_max - bbox_min, 1.0e-12).astype(np.float32)
    inlet = src.inlet_center
    outlet = src.outlet_center
    if inlet is None:
        inlet = np.asarray([bbox_min[0], bbox_min[1], np.median(xyz[:, 2])], dtype=np.float32)
    if outlet is None:
        outlet = np.asarray([bbox_min[0], bbox_max[1], np.median(xyz[:, 2])], dtype=np.float32)
    basis = axis_basis(inlet, outlet)
    axis_len = max(float(np.linalg.norm(outlet - inlet)), 1.0e-12)
    rel = xyz - inlet.reshape(1, 3)
    axis_coords = rel @ basis
    source_norm = (xyz - bbox_min.reshape(1, 3)) / bbox_range.reshape(1, 3)
    source_axis_axial = axis_coords[:, 0] / axis_len
    source_axis_lateral_1 = axis_coords[:, 1] / axis_len
    source_axis_lateral_2 = axis_coords[:, 2] / axis_len
    source_axis_radial = np.sqrt(axis_coords[:, 1] ** 2 + axis_coords[:, 2] ** 2) / axis_len
    dist_inlet = np.linalg.norm(xyz - inlet.reshape(1, 3), axis=1)
    dist_outlet = np.linalg.norm(xyz - outlet.reshape(1, 3), axis=1)
    wall_distance, wall_proximity, wall_scale = fill_wall_features(src.wall_distance, src.wall_proximity, source_axis_radial)
    return {
        "bbox_min": bbox_min,
        "bbox_range": bbox_range,
        "inlet": inlet.astype(np.float32),
        "outlet": outlet.astype(np.float32),
        "basis": basis,
        "axis_len": axis_len,
        "source_norm": source_norm.astype(np.float32),
        "axis_coords": axis_coords.astype(np.float32),
        "source_axis_axial": source_axis_axial.astype(np.float32),
        "source_axis_lateral_1": source_axis_lateral_1.astype(np.float32),
        "source_axis_lateral_2": source_axis_lateral_2.astype(np.float32),
        "source_axis_radial": source_axis_radial.astype(np.float32),
        "dist_inlet": dist_inlet.astype(np.float32),
        "dist_outlet": dist_outlet.astype(np.float32),
        "wall_distance": wall_distance.astype(np.float32),
        "wall_proximity": wall_proximity.astype(np.float32),
        "wall_scale": wall_scale,
    }


def farthest_point_centers(points: np.ndarray, k: int, seed: int) -> np.ndarray:
    n = points.shape[0]
    if n == 0:
        raise ValueError("Cannot build chart centers from an empty point cloud.")
    k = min(max(1, int(k)), n)
    rng = np.random.default_rng(seed)
    centers = np.empty((k, points.shape[1]), dtype=np.float32)
    first = int(rng.integers(0, n))
    centers[0] = points[first]
    min_dist2 = np.sum((points - centers[0].reshape(1, -1)) ** 2, axis=1)
    for i in range(1, k):
        idx = int(np.argmax(min_dist2))
        centers[i] = points[idx]
        dist2 = np.sum((points - centers[i].reshape(1, -1)) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, dist2)
    return centers


def fit_chart_centers(src: SourceData, coords: dict[str, np.ndarray | float], args: argparse.Namespace) -> np.ndarray:
    source_norm = np.asarray(coords["source_norm"], dtype=np.float32)
    axis_coords = np.asarray(coords["axis_coords"], dtype=np.float32)
    axis_len = float(coords["axis_len"])
    chart_space = np.column_stack(
        [
            source_norm,
            axis_coords[:, 0] / axis_len,
            axis_coords[:, 1] / axis_len,
            axis_coords[:, 2] / axis_len,
        ]
    ).astype(np.float32)
    if args.chart_fit_points > 0 and chart_space.shape[0] > args.chart_fit_points:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(chart_space.shape[0], size=int(args.chart_fit_points), replace=False)
        fit_points = chart_space[idx]
    else:
        fit_points = chart_space
    return farthest_point_centers(fit_points, args.num_charts, args.seed)


def assign_charts(src: SourceData, centers: np.ndarray, coords: dict[str, np.ndarray | float], chunk_size: int) -> tuple[np.ndarray, np.ndarray]:
    source_norm = np.asarray(coords["source_norm"], dtype=np.float32)
    axis_coords = np.asarray(coords["axis_coords"], dtype=np.float32)
    axis_len = float(coords["axis_len"])
    tree = cKDTree(centers)
    n = source_norm.shape[0]
    chart_id = np.empty((n,), dtype=np.int32)
    chart_dist = np.empty((n,), dtype=np.float32)
    for start in range(0, n, max(1, int(chunk_size))):
        end = min(n, start + max(1, int(chunk_size)))
        points = np.column_stack(
            [
                source_norm[start:end],
                axis_coords[start:end, 0] / axis_len,
                axis_coords[start:end, 1] / axis_len,
                axis_coords[start:end, 2] / axis_len,
            ]
        ).astype(np.float32)
        d, j = tree.query(points, k=1, workers=-1)
        chart_id[start:end] = j.astype(np.int32)
        chart_dist[start:end] = d.astype(np.float32)
    return chart_id, chart_dist


def chart_statistics(
    src: SourceData,
    coords: dict[str, np.ndarray | float],
    chart_id: np.ndarray,
    centers: np.ndarray,
) -> dict[str, np.ndarray]:
    k = centers.shape[0]
    xyz = src.xyz
    source_norm = np.asarray(coords["source_norm"], dtype=np.float32)
    axis_coords = np.asarray(coords["axis_coords"], dtype=np.float32)
    wall_distance = np.asarray(coords["wall_distance"], dtype=np.float32)
    counts = np.bincount(chart_id, minlength=k).astype(np.float32)
    counts_safe = np.maximum(counts, 1.0)

    center_xyz_norm = np.zeros((k, 3), dtype=np.float32)
    center_axis = np.zeros((k, 3), dtype=np.float32)
    wall_mean = np.zeros((k,), dtype=np.float32)
    wall_var_acc = np.zeros((k,), dtype=np.float32)
    for dim in range(3):
        center_xyz_norm[:, dim] = np.bincount(chart_id, weights=source_norm[:, dim], minlength=k) / counts_safe
        center_axis[:, dim] = np.bincount(chart_id, weights=axis_coords[:, dim], minlength=k) / counts_safe
    wall_mean[:] = np.bincount(chart_id, weights=wall_distance, minlength=k) / counts_safe
    wall_delta = wall_distance - wall_mean[chart_id]
    wall_var_acc[:] = np.bincount(chart_id, weights=wall_delta * wall_delta, minlength=k) / counts_safe
    wall_std = np.sqrt(np.maximum(wall_var_acc, 0.0)).astype(np.float32)

    radius = np.zeros((k,), dtype=np.float32)
    eig = np.zeros((k, 3), dtype=np.float32)
    bbox_range = np.asarray(coords["bbox_range"], dtype=np.float32)
    xyz_norm = (xyz - np.asarray(coords["bbox_min"], dtype=np.float32).reshape(1, 3)) / bbox_range.reshape(1, 3)
    for chart in range(k):
        mask = chart_id == chart
        if not np.any(mask):
            radius[chart] = 1.0
            eig[chart] = 0.0
            continue
        local = xyz_norm[mask] - center_xyz_norm[chart].reshape(1, 3)
        dist = np.linalg.norm(local, axis=1)
        radius[chart] = max(float(np.percentile(dist, 95)), 1.0e-4)
        if local.shape[0] >= 4:
            cov = np.cov(local, rowvar=False).astype(np.float64)
            vals = np.linalg.eigvalsh(cov)
            vals = np.sort(np.maximum(vals, 0.0))[::-1]
            eig[chart] = vals.astype(np.float32)
    eig_sum = np.maximum(eig.sum(axis=1), 1.0e-12)
    eig_norm = eig / eig_sum.reshape(-1, 1)
    anisotropy = ((eig[:, 0] - eig[:, 2]) / np.maximum(eig[:, 0], 1.0e-12)).astype(np.float32)
    planarity = ((eig[:, 1] - eig[:, 2]) / np.maximum(eig[:, 0], 1.0e-12)).astype(np.float32)
    return {
        "center_xyz_norm": center_xyz_norm,
        "center_axis": center_axis,
        "radius": radius,
        "log_count": np.log1p(counts).astype(np.float32),
        "wall_mean": wall_mean.astype(np.float32),
        "wall_std": wall_std,
        "eig_norm": eig_norm.astype(np.float32),
        "anisotropy": anisotropy,
        "planarity": planarity,
    }


def build_features(
    src: SourceData,
    args: argparse.Namespace,
    atlas: dict[str, object] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    coords = source_coordinates(src)
    centers = np.asarray(atlas["centers"], dtype=np.float32) if atlas is not None else fit_chart_centers(src, coords, args)
    chart_id, chart_dist = assign_charts(src, centers, coords, args.assign_chunk_size)
    stats = atlas["stats"] if atlas is not None else chart_statistics(src, coords, chart_id, centers)

    xyz = src.xyz
    source_norm = np.asarray(coords["source_norm"], dtype=np.float32)
    axis_coords = np.asarray(coords["axis_coords"], dtype=np.float32)
    axis_len = float(coords["axis_len"])
    wall_distance = np.asarray(coords["wall_distance"], dtype=np.float32)
    wall_proximity = np.asarray(coords["wall_proximity"], dtype=np.float32)
    signed_distance_proxy = wall_distance
    source_axis_axial = np.asarray(coords["source_axis_axial"], dtype=np.float32)
    source_axis_lateral_1 = np.asarray(coords["source_axis_lateral_1"], dtype=np.float32)
    source_axis_lateral_2 = np.asarray(coords["source_axis_lateral_2"], dtype=np.float32)
    source_axis_radial = np.asarray(coords["source_axis_radial"], dtype=np.float32)

    center_xyz_norm = stats["center_xyz_norm"][chart_id]
    center_axis = stats["center_axis"][chart_id]
    radius = stats["radius"][chart_id].reshape(-1, 1)
    local_xyz = (source_norm - center_xyz_norm) / np.maximum(radius, 1.0e-4)
    local_axis = (axis_coords - center_axis) / max(axis_len, 1.0e-12)
    local_axis = local_axis / np.maximum(radius, 1.0e-4)

    base = np.column_stack(
        [
            xyz,
            np.asarray(coords["dist_inlet"], dtype=np.float32),
            np.asarray(coords["dist_outlet"], dtype=np.float32),
            wall_distance,
            source_axis_axial,
            source_axis_radial,
            signed_distance_proxy,
            wall_proximity,
        ]
    ).astype(np.float32)
    local = np.column_stack(
        [
            source_norm,
            source_axis_axial,
            source_axis_lateral_1,
            source_axis_lateral_2,
            source_axis_radial,
            center_xyz_norm,
            center_axis[:, 0] / axis_len,
            center_axis[:, 1] / axis_len,
            center_axis[:, 2] / axis_len,
            local_xyz,
            local_axis[:, 0],
            local_axis[:, 1],
            local_axis[:, 2],
            stats["radius"][chart_id],
            stats["log_count"][chart_id],
            stats["wall_mean"][chart_id],
            stats["wall_std"][chart_id],
            stats["eig_norm"][chart_id, 0],
            stats["eig_norm"][chart_id, 1],
            stats["eig_norm"][chart_id, 2],
            stats["anisotropy"][chart_id],
            stats["planarity"][chart_id],
        ]
    ).astype(np.float32)
    directional_wall = compute_directional_wall_distances(src, args).astype(np.float32)
    descriptors = np.asarray(
        src.geometry_descriptors if src.geometry_descriptors is not None else np.zeros(len(GEOMETRY_DESCRIPTOR_NAMES)),
        dtype=np.float32,
    ).reshape(1, -1)
    descriptor_features = np.repeat(descriptors, src.xyz.shape[0], axis=0)
    raw_features = np.concatenate([base, local, directional_wall, descriptor_features], axis=1).astype(np.float32)
    meta = {
        "num_charts": int(centers.shape[0]),
        "chart_counts_min": int(np.bincount(chart_id, minlength=centers.shape[0]).min()),
        "chart_counts_max": int(np.bincount(chart_id, minlength=centers.shape[0]).max()),
        "chart_dist_p50": float(np.percentile(chart_dist, 50)),
        "chart_dist_p95": float(np.percentile(chart_dist, 95)),
        "inlet_center": np.asarray(coords["inlet"], dtype=np.float32).tolist(),
        "outlet_center": np.asarray(coords["outlet"], dtype=np.float32).tolist(),
        "bounds_min": src.bounds_min.tolist(),
        "bounds_max": src.bounds_max.tolist(),
        "wall_scale": float(coords["wall_scale"]),
        "canonical_atlas": bool(atlas is not None),
        "geometry_descriptors": dict(zip(GEOMETRY_DESCRIPTOR_NAMES, descriptors.reshape(-1).astype(float).tolist())),
    }
    return raw_features, chart_id, meta


def find_sibling_geometry(path: str) -> Path | None:
    src_path = Path(path)
    if not src_path.exists():
        return None
    if src_path.suffix.lower() in {".step", ".stp", ".stl"}:
        return src_path
    folder = src_path.parent
    candidates = sorted(list(folder.glob("*.step")) + list(folder.glob("*.stp")) + list(folder.glob("*.stl")))
    return candidates[0] if candidates else None


def repair_geometry_mesh(mesh, path: Path):
    """Apply conservative topology cleanup without changing the intended surface."""
    before = {
        "watertight": bool(mesh.is_watertight),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
    }
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    try:
        trimesh.repair.fix_normals(mesh, multibody=True)
    except TypeError:
        trimesh.repair.fix_normals(mesh)
    except Exception as exc:
        warnings.warn(f"{path.name}: normal repair failed ({exc}).")
    try:
        trimesh.repair.fill_holes(mesh)
    except Exception as exc:
        warnings.warn(f"{path.name}: hole filling failed ({exc}).")
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    after = {
        "watertight": bool(mesh.is_watertight),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
    }
    print(f"[mesh] {path.name}: topology_before={before} topology_after={after}", flush=True)
    return mesh


def load_geometry_mesh(path: Path):
    cache_key = str(path.expanduser().resolve())
    if cache_key in _GEOMETRY_MESH_CACHE:
        return _GEOMETRY_MESH_CACHE[cache_key]
    suffix = path.suffix.lower()
    if suffix in {".step", ".stp"}:
        if geo_cluster is None:
            raise RuntimeError("STEP/STP directional wall features require cluster_geometry_by_xy_geodesic.")
        mesh = geo_cluster.load_mesh(path, step_tolerance=1.0e-3)
        mesh = repair_geometry_mesh(mesh, path)
        _GEOMETRY_MESH_CACHE[cache_key] = mesh
        return mesh
    if not TRIMESH_OK:
        raise RuntimeError("STL directional wall features require trimesh.")
    mesh = trimesh.load_mesh(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Could not load {path} as a trimesh mesh.")
    mesh = repair_geometry_mesh(mesh, path)
    _GEOMETRY_MESH_CACHE[cache_key] = mesh
    return mesh


def align_geometry_mesh_to_source(mesh, src: SourceData) -> float:
    """Scale a paired CAD mesh into the STAR point-cloud coordinate system."""
    mesh_bounds = np.asarray(mesh.bounds, dtype=np.float64)
    source_min = np.nanpercentile(np.asarray(src.xyz, dtype=np.float64), 0.1, axis=0)
    source_max = np.nanpercentile(np.asarray(src.xyz, dtype=np.float64), 99.9, axis=0)
    source_center = 0.5 * (source_min + source_max)
    source_extent = np.maximum(source_max - source_min, 1.0e-12)
    mesh_center = mesh_bounds.mean(axis=0)
    mesh_extent = np.maximum(mesh_bounds[1] - mesh_bounds[0], 1.0e-12)
    candidates = np.asarray([1.0, 1.0e-3, 1.0e3], dtype=np.float64)
    scores = []
    for scale in candidates:
        center_error = np.median(np.abs((mesh_center * scale - source_center) / source_extent))
        extent_error = np.median(np.abs(np.log(np.maximum(mesh_extent * scale, 1.0e-12) / source_extent)))
        scores.append(float(center_error + extent_error))
    scale = float(candidates[int(np.argmin(scores))])
    if scale != 1.0:
        mesh.apply_scale(scale)
    aligned_bounds = np.asarray(mesh.bounds, dtype=np.float64)
    aligned_extent = np.maximum(aligned_bounds[1] - aligned_bounds[0], 1.0e-12)
    extent_ratio = aligned_extent / source_extent
    if np.any(extent_ratio < 0.05) or np.any(extent_ratio > 20.0):
        raise ValueError(
            f"Could not credibly align paired geometry for {src.name}: "
            f"scale={scale:.9g} extent_ratio={extent_ratio.tolist()}"
        )
    print(
        f"[mesh][units] {src.name}: scale={scale:.9g} "
        f"source_bounds={[source_min.tolist(), source_max.tolist()]} aligned_bounds={aligned_bounds.tolist()}",
        flush=True,
    )
    return scale


def infer_min_axis_ports(mesh, axis: str = "x", fraction: float = 0.003) -> tuple[dict[str, object], dict[str, object]]:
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
    ports: list[dict[str, object]] = []
    inward = np.zeros((3,), dtype=np.float64)
    inward[axis_idx] = 1.0
    for group in groups:
        center = np.mean(group, axis=0)
        center[axis_idx] = bounds[0, axis_idx]
        transverse = np.delete(group - center.reshape(1, 3), axis_idx, axis=1)
        radius = max(float(np.percentile(np.linalg.norm(transverse, axis=1), 95)), 1.0e-8)
        ports.append(
            {
                "center": center.astype(np.float32),
                "normal": inward.astype(np.float32),
                "radius": radius,
                "area_proxy": float(np.pi * radius * radius),
            }
        )
    return ports[0], ports[1]


def deterministic_domain_sample(xyz: np.ndarray, n: int, seed: int) -> np.ndarray:
    if xyz.shape[0] == 0:
        raise ValueError("Cannot build a canonical fallback atlas from an empty fluid-domain point cloud.")
    rng = np.random.default_rng(seed)
    if xyz.shape[0] >= n:
        idx = rng.choice(xyz.shape[0], size=n, replace=False)
    else:
        idx = rng.choice(xyz.shape[0], size=n, replace=True)
    return np.asarray(xyz[idx], dtype=np.float32)


def sample_mesh_interior_canonical(
    mesh,
    n: int,
    seed: int,
    chunk_size: int,
    fallback_xyz: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    if n <= 0:
        raise ValueError("--canonical-sample-points must be positive.")
    if not bool(mesh.is_watertight):
        if fallback_xyz is None:
            raise ValueError(
                "Canonical STEP/STL chart generation requires a watertight fluid-volume mesh "
                "or known fluid-domain fallback points."
            )
        warnings.warn(
            "Repaired STEP/STL mesh is not watertight; fitting the canonical chart atlas from "
            "deterministically sampled STAR fluid-domain points."
        )
        points = deterministic_domain_sample(fallback_xyz, n, seed)
        print(f"[canonical][fallback] sampled STAR fluid-domain points={points.shape[0]}", flush=True)
        return points, "star_domain_fallback_non_watertight"
    rng = np.random.default_rng(seed)
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    accepted: list[np.ndarray] = []
    total = 0
    attempts = 0
    while total < n and attempts < 500:
        attempts += 1
        batch = max(int(chunk_size), 3 * (n - total))
        candidates = rng.uniform(bounds[0], bounds[1], size=(batch, 3))
        inside = np.asarray(mesh.contains(candidates), dtype=bool)
        if np.any(inside):
            part = candidates[inside].astype(np.float32)
            accepted.append(part)
            total += int(part.shape[0])
    if total < n:
        raise RuntimeError(f"Canonical mesh sampling produced only {total}/{n} interior points after {attempts} attempts.")
    points = np.concatenate(accepted, axis=0)[:n].astype(np.float32)
    print(f"[canonical] sampled interior points={points.shape[0]} attempts={attempts}", flush=True)
    return points, "watertight_mesh_rejection"


def estimate_mesh_wall_distance(mesh, xyz: np.ndarray, seed: int) -> np.ndarray:
    try:
        out = np.empty((xyz.shape[0],), dtype=np.float32)
        for start in range(0, xyz.shape[0], 100000):
            end = min(xyz.shape[0], start + 100000)
            _, distance, _ = trimesh.proximity.closest_point(mesh, np.asarray(xyz[start:end], dtype=np.float64))
            out[start:end] = np.asarray(distance, dtype=np.float32)
        return out
    except Exception as exc:
        warnings.warn(f"Exact canonical wall-distance query failed ({exc}); using sampled-surface approximation.")
        surface, _ = trimesh.sample.sample_surface(mesh, max(250000, min(1000000, xyz.shape[0])), seed=int(seed))
        tree = cKDTree(np.asarray(surface, dtype=np.float32))
        out = np.empty((xyz.shape[0],), dtype=np.float32)
        for start in range(0, xyz.shape[0], 100000):
            end = min(xyz.shape[0], start + 100000)
            out[start:end] = tree.query(xyz[start:end], workers=-1)[0].astype(np.float32)
        return out


def geometry_descriptor_vector(mesh, canonical_xyz: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    surface_area = float(abs(mesh.area))
    fluid_volume = float(abs(mesh.volume))
    area_volume = surface_area / max(fluid_volume, 1.0e-12)
    hydraulic_diameter = 4.0 * fluid_volume / max(surface_area, 1.0e-12)
    surface_genus = max(0.0, 0.5 * (2.0 - float(mesh.euler_number)))

    bins = max(32, int(args.cross_section_bins))
    x = np.asarray(canonical_xyz[:, 0], dtype=np.float64)
    edges = np.linspace(float(np.min(x)), float(np.max(x)), bins + 1)
    counts, _ = np.histogram(x, bins=edges)
    bin_width = max(float(edges[1] - edges[0]), 1.0e-12)
    cross_area = counts.astype(np.float64) * fluid_volume / max(float(canonical_xyz.shape[0]) * bin_width, 1.0e-12)
    cross_area = cross_area[counts > max(5, int(0.00005 * canonical_xyz.shape[0]))]
    if cross_area.size:
        cross_min = float(np.min(cross_area))
        cross_mean = float(np.mean(cross_area))
        cross_std = float(np.std(cross_area))
        cross_min_ratio = cross_min / max(cross_mean, 1.0e-12)
        smooth = np.convolve(cross_area, np.ones(7, dtype=np.float64) / 7.0, mode="same")
        local = np.convolve(cross_area, np.ones(31, dtype=np.float64) / 31.0, mode="same")
        candidates: list[int] = []
        for idx in range(16, max(16, cross_area.size - 16)):
            if smooth[idx] <= np.min(smooth[idx - 5 : idx + 6]) and smooth[idx] < float(args.strong_constriction_ratio) * local[idx]:
                candidates.append(idx)
        consolidated: list[int] = []
        for idx in candidates:
            if not consolidated or idx - consolidated[-1] > 8:
                consolidated.append(idx)
            elif smooth[idx] < smooth[consolidated[-1]]:
                consolidated[-1] = idx
        constrictions = float(len(consolidated))
    else:
        cross_min = cross_mean = cross_std = cross_min_ratio = constrictions = 0.0

    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    if adjacency.size:
        normals = np.asarray(mesh.face_normals, dtype=np.float64)
        dots = np.clip(np.sum(normals[adjacency[:, 0]] * normals[adjacency[:, 1]], axis=1), -1.0, 1.0)
        high_curvature = float(np.mean(np.arccos(dots) > np.deg2rad(float(args.high_curvature_angle_deg))))
    else:
        high_curvature = 0.0
    return np.asarray(
        [
            surface_area,
            fluid_volume,
            area_volume,
            hydraulic_diameter,
            surface_genus,
            cross_min,
            cross_mean,
            cross_std,
            cross_min_ratio,
            constrictions,
            high_curvature,
        ],
        dtype=np.float32,
    )


def build_canonical_geometry_atlas(src: SourceData, args: argparse.Namespace) -> tuple[dict[str, object], dict[str, object]]:
    geometry_path = find_sibling_geometry(src.path)
    if geometry_path is None:
        raise FileNotFoundError(f"Canonical chart generation requires paired STEP/STP/STL geometry next to {src.path}")
    mesh = load_geometry_mesh(geometry_path)
    geometry_unit_scale = align_geometry_mesh_to_source(mesh, src)
    canonical_xyz, canonical_sampling_mode = sample_mesh_interior_canonical(
        mesh,
        n=int(args.canonical_sample_points),
        seed=int(args.seed),
        chunk_size=int(args.canonical_sampling_chunk_size),
        fallback_xyz=src.xyz,
    )
    inlet, outlet = infer_min_axis_ports(mesh, axis=args.boundary_left_axis, fraction=min(float(args.boundary_left_fraction), 0.003))
    wall_distance = estimate_mesh_wall_distance(mesh, canonical_xyz, args.seed)
    wall_scale = max(float(np.percentile(wall_distance, 95)), 1.0e-8)
    descriptors = geometry_descriptor_vector(mesh, canonical_xyz, args)
    src.inlet_center = np.asarray(inlet["center"], dtype=np.float32)
    src.outlet_center = np.asarray(outlet["center"], dtype=np.float32)
    src.bounds_min = np.asarray(mesh.bounds[0], dtype=np.float32)
    src.bounds_max = np.asarray(mesh.bounds[1], dtype=np.float32)
    src.geometry_descriptors = descriptors
    src.wall_distance = estimate_mesh_wall_distance(mesh, src.xyz, args.seed + 1)
    src.wall_proximity = np.exp(-src.wall_distance / wall_scale).astype(np.float32)
    src.notes.append("geometry features rebuilt from paired canonical STEP/STL mesh")
    src.notes.append(f"canonical_sampling_mode={canonical_sampling_mode}")
    canonical_src = SourceData(
        group=src.group,
        name=f"{src.name}_canonical",
        path=str(geometry_path),
        xyz=canonical_xyz,
        labels=np.zeros((canonical_xyz.shape[0], 4), dtype=np.float32),
        wall_distance=wall_distance,
        wall_proximity=np.exp(-wall_distance / wall_scale).astype(np.float32),
        directional_wall_distance=np.full(
            (canonical_xyz.shape[0], len(DIRECTIONAL_WALL_FEATURE_NAMES)),
            float(args.directional_wall_missing_value),
            dtype=np.float32,
        ),
        inlet_center=src.inlet_center,
        outlet_center=src.outlet_center,
        bounds_min=src.bounds_min,
        bounds_max=src.bounds_max,
        total_rows_before_filter=canonical_xyz.shape[0],
        total_rows_after_filter=canonical_xyz.shape[0],
        notes=[f"deterministic canonical chart atlas; sampling_mode={canonical_sampling_mode}"],
        geometry_descriptors=descriptors,
    )
    coords = source_coordinates(canonical_src)
    centers = fit_chart_centers(canonical_src, coords, args)
    chart_id, _ = assign_charts(canonical_src, centers, coords, args.assign_chunk_size)
    stats = chart_statistics(canonical_src, coords, chart_id, centers)
    atlas = {"centers": centers, "stats": stats}
    meta = {
        "geometry_file": str(geometry_path),
        "canonical_sample_points": int(canonical_xyz.shape[0]),
        "canonical_sampling_mode": canonical_sampling_mode,
        "geometry_mesh_watertight": bool(mesh.is_watertight),
        "geometry_unit_scale": geometry_unit_scale,
        "geometry_descriptors": dict(zip(GEOMETRY_DESCRIPTOR_NAMES, descriptors.astype(float).tolist())),
    }
    print(f"[canonical] {src.name}: descriptors={meta['geometry_descriptors']}", flush=True)
    return atlas, meta


def load_step_point_cloud(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8", errors="ignore")
    pattern = re.compile(r"CARTESIAN_POINT\s*\(\s*'[^']*'\s*,\s*\(([^)]*)\)\s*\)", re.IGNORECASE | re.MULTILINE)
    points: list[list[float]] = []
    for match in pattern.finditer(text):
        values = [item.strip() for item in match.group(1).replace("\n", " ").split(",")]
        if len(values) < 3:
            continue
        try:
            points.append([float(values[0]), float(values[1]), float(values[2])])
        except ValueError:
            continue
    if not points:
        raise ValueError(f"No CARTESIAN_POINT coordinates found in {path}")
    pts = np.unique(np.asarray(points, dtype=np.float32), axis=0)
    return pts


def approximate_directional_wall_distances_from_points(
    xyz: np.ndarray,
    boundary_points: np.ndarray,
    args: argparse.Namespace,
    source_name: str,
) -> np.ndarray:
    directions = np.asarray(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    tree = cKDTree(boundary_points)
    n = xyz.shape[0]
    out = np.full((n, directions.shape[0]), float(args.directional_wall_missing_value), dtype=np.float32)
    k = min(256, boundary_points.shape[0])
    chunk_size = max(1, int(args.directional_wall_chunk_size))
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        distances, indices = tree.query(xyz[start:end], k=k, workers=-1)
        if k == 1:
            distances = distances.reshape(-1, 1)
            indices = indices.reshape(-1, 1)
        candidates = boundary_points[np.asarray(indices, dtype=np.int64)]
        delta = candidates - xyz[start:end, None, :]
        for direction_id, direction in enumerate(directions):
            projection = delta @ direction
            valid = projection > 0.0
            candidate_distance = np.where(valid, distances, np.inf)
            best = np.min(candidate_distance, axis=1)
            has_hit = np.isfinite(best)
            out[start:end, direction_id][has_hit] = best[has_hit].astype(np.float32)
    miss_counts = np.count_nonzero(out >= float(args.directional_wall_missing_value), axis=0)
    print(
        "[directional-wall][point-cloud] "
        f"{source_name}: boundary_points={boundary_points.shape[0]} miss_counts="
        f"{dict(zip(DIRECTIONAL_WALL_FEATURE_NAMES, miss_counts.astype(int).tolist()))}",
        flush=True,
    )
    return out


def compute_directional_wall_distances(src: SourceData, args: argparse.Namespace) -> np.ndarray:
    if src.directional_wall_distance is not None:
        return src.directional_wall_distance
    if not TRIMESH_OK:
        warnings.warn("Directional wall features require trimesh; filling with missing-value fallback.")
        missing = np.full((src.xyz.shape[0], len(DIRECTIONAL_WALL_FEATURE_NAMES)), args.directional_wall_missing_value, dtype=np.float32)
        src.directional_wall_distance = missing
        return missing
    geometry_path = find_sibling_geometry(src.path)
    if geometry_path is None:
        warnings.warn(f"No sibling STEP/STP/STL found next to {src.path}; filling directional wall distances with fallback.")
        missing = np.full((src.xyz.shape[0], len(DIRECTIONAL_WALL_FEATURE_NAMES)), args.directional_wall_missing_value, dtype=np.float32)
        src.directional_wall_distance = missing
        return missing

    try:
        mesh = load_geometry_mesh(geometry_path)
    except Exception as exc:
        if geometry_path.suffix.lower() in {".step", ".stp"}:
            warnings.warn(
                f"Could not tessellate {geometry_path.name} for exact ray distances ({exc}); "
                "using CARTESIAN_POINT point-cloud approximation."
            )
            points = load_step_point_cloud(geometry_path)
            approx = approximate_directional_wall_distances_from_points(src.xyz, points, args, src.name)
            src.directional_wall_distance = approx
            return approx
        warnings.warn(f"Could not load {geometry_path.name} for directional wall features ({exc}); filling with fallback.")
        missing = np.full((src.xyz.shape[0], len(DIRECTIONAL_WALL_FEATURE_NAMES)), args.directional_wall_missing_value, dtype=np.float32)
        src.directional_wall_distance = missing
        return missing
    directions = np.asarray(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    n = src.xyz.shape[0]
    out = np.full((n, directions.shape[0]), float(args.directional_wall_missing_value), dtype=np.float32)
    chunk_size = max(1, int(args.directional_wall_chunk_size))
    eps = max(float(np.max(mesh.bounds[1] - mesh.bounds[0])) * 1.0e-7, 1.0e-9)
    print(
        f"[directional-wall] {src.name}: mesh={geometry_path.name} rows={n} chunk={chunk_size}",
        flush=True,
    )
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        origins = src.xyz[start:end].astype(np.float64, copy=False)
        for direction_id, direction in enumerate(directions):
            direction64 = direction.astype(np.float64)
            ray_origins = origins + direction64.reshape(1, 3) * eps
            ray_directions = np.repeat(direction64.reshape(1, 3), end - start, axis=0)
            try:
                locations, ray_index, _ = mesh.ray.intersects_location(
                    ray_origins=ray_origins,
                    ray_directions=ray_directions,
                    multiple_hits=False,
                )
            except Exception as exc:
                warnings.warn(
                    f"Directional wall ray casting failed for {src.name} direction {DIRECTIONAL_WALL_FEATURE_NAMES[direction_id]}: {exc}"
                )
                continue
            if len(ray_index) == 0:
                continue
            distances = np.linalg.norm(locations - ray_origins[np.asarray(ray_index, dtype=np.int64)], axis=1)
            out[start:end, direction_id][np.asarray(ray_index, dtype=np.int64)] = distances.astype(np.float32)
    miss_counts = np.count_nonzero(out >= float(args.directional_wall_missing_value), axis=0)
    print(
        "[directional-wall] "
        f"{src.name}: miss_counts={dict(zip(DIRECTIONAL_WALL_FEATURE_NAMES, miss_counts.astype(int).tolist()))}",
        flush=True,
    )
    src.directional_wall_distance = out
    return out


def estimate_port_label_masks(src: SourceData, inlet: np.ndarray, outlet: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.asarray(src.xyz, dtype=np.float32)
    radius = max(float(radius), 1.0e-8)
    inlet_dist = np.linalg.norm(xyz[:, :2] - inlet.reshape(1, 3)[:, :2], axis=1)
    outlet_dist = np.linalg.norm(xyz[:, :2] - outlet.reshape(1, 3)[:, :2], axis=1)
    inlet_mask = inlet_dist <= radius
    outlet_mask = outlet_dist <= radius
    if not np.any(inlet_mask) or not np.any(outlet_mask):
        x_min = float(np.min(xyz[:, 0]))
        x_span = max(float(np.ptp(xyz[:, 0])), 1.0e-12)
        low_x = xyz[:, 0] <= x_min + 0.05 * x_span
        y_mid = float(np.median(xyz[low_x, 1])) if np.any(low_x) else float(np.median(xyz[:, 1]))
        inlet_mask = low_x & (xyz[:, 1] < y_mid)
        outlet_mask = low_x & (xyz[:, 1] >= y_mid)
    return inlet_mask, outlet_mask


def build_boundary_data(src: SourceData, args: argparse.Namespace, atlas: dict[str, object]) -> dict[str, np.ndarray]:
    n_samples = int(getattr(args, "boundary_surface_samples", 0))
    if n_samples <= 0:
        return {}
    if not TRIMESH_OK or geo_cluster is None:
        warnings.warn("Boundary sampling requested, but trimesh or cluster_geometry_by_xy_geodesic is unavailable.")
        return {}
    geometry_path = find_sibling_geometry(src.path)
    if geometry_path is None:
        warnings.warn(f"Boundary sampling requested, but no sibling STEP/STP/STL found next to {src.path}")
        return {}

    mesh = load_geometry_mesh(geometry_path)
    inlet, outlet = infer_min_axis_ports(mesh, axis=args.boundary_left_axis, fraction=min(float(args.boundary_left_fraction), 0.003))
    inlet_center = np.asarray(inlet["center"], dtype=np.float32)
    outlet_center = np.asarray(outlet["center"], dtype=np.float32)
    inlet_radius = max(float(inlet.get("radius", 0.0)), 1.0e-8)
    outlet_radius = max(float(outlet.get("radius", 0.0)), 1.0e-8)
    axis_idx = {"x": 0, "y": 1, "z": 2}[str(args.boundary_left_axis).lower()]
    transverse_axes = [idx for idx in range(3) if idx != axis_idx]
    rng = np.random.default_rng(args.seed + 7919)
    port_n = min(int(max(0.0, float(args.boundary_port_sample_fraction)) * n_samples), n_samples // 2)
    wall_n = n_samples - 2 * port_n
    wall_points, face_id = trimesh.sample.sample_surface(mesh, wall_n, seed=int(args.seed))
    wall_points = np.asarray(wall_points, dtype=np.float32)
    wall_normals = np.asarray(mesh.face_normals[np.asarray(face_id, dtype=np.int64)], dtype=np.float32)

    def sample_port(center: np.ndarray, radius: float) -> np.ndarray:
        points_port = np.repeat(center.reshape(1, 3), port_n, axis=0).astype(np.float32)
        radial = np.sqrt(rng.random(port_n)).astype(np.float32) * float(radius)
        angle = rng.uniform(0.0, 2.0 * np.pi, port_n).astype(np.float32)
        points_port[:, transverse_axes[0]] += radial * np.cos(angle)
        points_port[:, transverse_axes[1]] += radial * np.sin(angle)
        return points_port

    inlet_points = sample_port(inlet_center, inlet_radius)
    outlet_points = sample_port(outlet_center, outlet_radius)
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
    opening_plane = points[:, axis_idx] <= float(mesh.bounds[0, axis_idx] + 0.003 * axis_span)
    inlet_mask = opening_plane & (inlet_dist <= float(args.boundary_port_radius_scale) * inlet_radius)
    outlet_mask = opening_plane & (outlet_dist <= float(args.boundary_port_radius_scale) * outlet_radius)
    boundary_type = np.ones((points.shape[0],), dtype=np.int32)
    boundary_type[inlet_mask] = 2
    boundary_type[outlet_mask] = 3

    label_inlet, label_outlet = estimate_port_label_masks(src, inlet_center, outlet_center, max(inlet_radius, outlet_radius))
    inlet_velocity = np.mean(src.labels[label_inlet, :3], axis=0) if np.any(label_inlet) else np.zeros((3,), dtype=np.float32)
    outlet_pressure = float(np.mean(src.labels[label_outlet, 3])) if np.any(label_outlet) else float(np.percentile(src.labels[:, 3], 5))
    velocity_target = np.zeros((points.shape[0], 3), dtype=np.float32)
    velocity_target[inlet_mask] = np.asarray(inlet_velocity, dtype=np.float32).reshape(1, 3)
    pressure_target = np.full((points.shape[0], 1), np.nan, dtype=np.float32)
    pressure_target[outlet_mask, 0] = outlet_pressure

    boundary_src = SourceData(
        group=src.group,
        name=f"{src.name}_boundary",
        path=str(geometry_path),
        xyz=points,
        labels=np.zeros((points.shape[0], 4), dtype=np.float32),
        wall_distance=np.where(boundary_type == 1, 0.0, np.nan).astype(np.float32),
        wall_proximity=np.where(boundary_type == 1, 1.0, np.nan).astype(np.float32),
        directional_wall_distance=None,
        inlet_center=inlet_center,
        outlet_center=outlet_center,
        bounds_min=src.bounds_min,
        bounds_max=src.bounds_max,
        total_rows_before_filter=points.shape[0],
        total_rows_after_filter=points.shape[0],
        notes=["boundary samples from paired geometry"],
        geometry_descriptors=src.geometry_descriptors,
    )
    raw_features, _, _ = build_features(boundary_src, args, atlas=atlas)
    wall_count = max(int(np.count_nonzero(boundary_type == 1)), 1)
    inlet_count = max(int(np.count_nonzero(inlet_mask)), 1)
    outlet_count = max(int(np.count_nonzero(outlet_mask)), 1)
    inlet_area = float(inlet.get("area_proxy", np.pi * inlet_radius * inlet_radius))
    outlet_area = float(outlet.get("area_proxy", np.pi * outlet_radius * outlet_radius))
    wall_area = max(float(mesh.area) - inlet_area - outlet_area, 0.0)
    area_weight = np.zeros((points.shape[0], 1), dtype=np.float32)
    area_weight[boundary_type == 1, 0] = wall_area / wall_count
    area_weight[inlet_mask, 0] = inlet_area / inlet_count
    area_weight[outlet_mask, 0] = outlet_area / outlet_count
    flow_direction = np.zeros((points.shape[0], 3), dtype=np.float32)
    inlet_direction = np.asarray(inlet.get("normal", [1.0, 0.0, 0.0]), dtype=np.float32)
    inlet_direction /= max(float(np.linalg.norm(inlet_direction)), 1.0e-12)
    flow_direction[inlet_mask] = inlet_direction.reshape(1, 3)
    flow_direction[outlet_mask] = -inlet_direction.reshape(1, 3)
    print(
        "[boundary] "
        f"{src.name}: samples={points.shape[0]} wall={int(np.count_nonzero(boundary_type == 1))} "
        f"inlet={int(np.count_nonzero(boundary_type == 2))} outlet={int(np.count_nonzero(boundary_type == 3))} "
        f"reserved_port_samples={port_n} inlet_velocity={inlet_velocity.tolist()} outlet_pressure={outlet_pressure:.6g}",
        flush=True,
    )
    return {
        "boundary_raw_features": raw_features.astype(np.float32),
        "boundary_type": boundary_type,
        "boundary_normals": normals,
        "boundary_velocity_target": velocity_target,
        "boundary_pressure_target": pressure_target,
        "boundary_area_weight": area_weight,
        "boundary_flow_direction": flow_direction,
        "boundary_inlet_area": np.asarray(inlet_area, dtype=np.float32),
        "boundary_outlet_area": np.asarray(outlet_area, dtype=np.float32),
        "boundary_inlet_center": inlet_center,
        "boundary_outlet_center": outlet_center,
    }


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


def safe_name(src: SourceData, source_id: int) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in src.name)
    return f"{source_id:04d}_{src.group}_{cleaned}.npz"


def save_source_npz(
    out_path: Path,
    src: SourceData,
    source_id: int,
    raw_features: np.ndarray,
    chart_id: np.ndarray,
    feature_center: np.ndarray,
    feature_scale: np.ndarray,
    label_center: np.ndarray,
    label_scale: np.ndarray,
    compress: bool,
) -> None:
    filled = np.where(np.isfinite(raw_features), raw_features, feature_center.reshape(1, -1)).astype(np.float32)
    features = ((filled - feature_center.reshape(1, -1)) / feature_scale.reshape(1, -1)).astype(np.float32)
    labels = ((src.labels - label_center.reshape(1, -1)) / label_scale.reshape(1, -1)).astype(np.float32)
    payload = {
        "raw_features": raw_features.astype(np.float32),
        "enriched_features": features,
        "raw_labels": src.labels.astype(np.float32),
        "labels": labels,
        "label_mask": np.ones((src.xyz.shape[0],), dtype=bool),
        "source_id": np.full((src.xyz.shape[0],), int(source_id), dtype=np.int32),
        "chart_id": chart_id.astype(np.int32),
        "feature_names": np.asarray(FEATURE_NAMES),
        "label_names": np.asarray(LABEL_NAMES),
        "feature_center": feature_center.astype(np.float32),
        "feature_scale": feature_scale.astype(np.float32),
        "label_center": label_center.astype(np.float32),
        "label_scale": label_scale.astype(np.float32),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = np.savez_compressed if compress else np.savez
    writer(out_path, **payload)
    print(f"[write] {out_path} rows={src.xyz.shape[0]} size={out_path.stat().st_size / 1024**2:.1f} MiB", flush=True)


def save_normalized_stage_npz(
    out_path: Path,
    stage_path: Path,
    feature_center: np.ndarray,
    feature_scale: np.ndarray,
    label_center: np.ndarray,
    label_scale: np.ndarray,
    compress: bool,
) -> dict[str, object]:
    with np.load(stage_path, allow_pickle=False) as data:
        raw_features = np.asarray(data["raw_features"], dtype=np.float32)
        raw_labels = np.asarray(data["raw_labels"], dtype=np.float32)
        chart_id = np.asarray(data["chart_id"], dtype=np.int32)
        source_id = int(np.asarray(data["source_id"]).item())
        source_name = str(np.asarray(data["source_name"]).item())
        group = str(np.asarray(data["group"]).item())
        source_path = str(np.asarray(data["path"]).item())
        bounds_min = np.asarray(data["bounds_min"], dtype=np.float32)
        bounds_max = np.asarray(data["bounds_max"], dtype=np.float32)
        inlet_center = np.asarray(data["inlet_center"], dtype=np.float32)
        outlet_center = np.asarray(data["outlet_center"], dtype=np.float32)
        total_rows_before_filter = int(np.asarray(data["total_rows_before_filter"]).item())
        total_rows_after_filter = int(np.asarray(data["total_rows_after_filter"]).item())
        notes = [str(v) for v in np.asarray(data["notes"]).tolist()]
        chart_meta = json.loads(str(np.asarray(data["chart_meta"]).item()))
        geometry_descriptors = np.asarray(data["geometry_descriptors"], dtype=np.float32)
        boundary_raw_features = np.asarray(data["boundary_raw_features"], dtype=np.float32) if "boundary_raw_features" in data else None
        boundary_type = np.asarray(data["boundary_type"], dtype=np.int32) if "boundary_type" in data else None
        boundary_normals = np.asarray(data["boundary_normals"], dtype=np.float32) if "boundary_normals" in data else None
        boundary_velocity_target = (
            np.asarray(data["boundary_velocity_target"], dtype=np.float32) if "boundary_velocity_target" in data else None
        )
        boundary_pressure_target = (
            np.asarray(data["boundary_pressure_target"], dtype=np.float32) if "boundary_pressure_target" in data else None
        )
        passthrough = {
            key: np.asarray(data[key])
            for key in data.files
            if key.startswith("boundary_")
            or key.startswith("canonical_atlas_")
            or key in {"geometry_descriptors", "geometry_descriptor_names"}
        }

    filled = np.where(np.isfinite(raw_features), raw_features, feature_center.reshape(1, -1)).astype(np.float32)
    features = ((filled - feature_center.reshape(1, -1)) / feature_scale.reshape(1, -1)).astype(np.float32)
    labels = ((raw_labels - label_center.reshape(1, -1)) / label_scale.reshape(1, -1)).astype(np.float32)
    payload = {
        "raw_features": raw_features,
        "enriched_features": features,
        "raw_labels": raw_labels,
        "labels": labels,
        "label_mask": np.ones((raw_labels.shape[0],), dtype=bool),
        "source_id": np.full((raw_labels.shape[0],), source_id, dtype=np.int32),
        "chart_id": chart_id,
        "feature_names": np.asarray(FEATURE_NAMES),
        "label_names": np.asarray(LABEL_NAMES),
        "feature_center": feature_center.astype(np.float32),
        "feature_scale": feature_scale.astype(np.float32),
        "label_center": label_center.astype(np.float32),
        "label_scale": label_scale.astype(np.float32),
    }
    if boundary_raw_features is not None:
        boundary_filled = np.where(
            np.isfinite(boundary_raw_features),
            boundary_raw_features,
            feature_center.reshape(1, -1),
        ).astype(np.float32)
        payload.update(
            {
                "boundary_raw_features": boundary_raw_features.astype(np.float32),
                "boundary_features": ((boundary_filled - feature_center.reshape(1, -1)) / feature_scale.reshape(1, -1)).astype(np.float32),
                "boundary_type": boundary_type.astype(np.int32),
                "boundary_normals": boundary_normals.astype(np.float32),
                "boundary_velocity_target": boundary_velocity_target.astype(np.float32),
                "boundary_pressure_target": boundary_pressure_target.astype(np.float32),
            }
        )
    payload.update(passthrough)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = np.savez_compressed if compress else np.savez
    writer(out_path, **payload)
    print(f"[write] {out_path} rows={raw_labels.shape[0]} size={out_path.stat().st_size / 1024**2:.1f} MiB", flush=True)
    speed = np.linalg.norm(raw_labels[:, :3], axis=1)
    summary = {
        "source_id": source_id,
        "group": group,
        "name": source_name,
        "path": source_path,
        "output_file": str(out_path),
        "rows": int(raw_labels.shape[0]),
        "total_rows_before_filter": total_rows_before_filter,
        "total_rows_after_filter": total_rows_after_filter,
        "bounds_min": bounds_min.tolist(),
        "bounds_max": bounds_max.tolist(),
        "inlet_center": inlet_center.tolist(),
        "outlet_center": outlet_center.tolist(),
        "notes": notes,
        "speed_p95": float(np.percentile(speed, 95)),
        "pressure_p05": float(np.percentile(raw_labels[:, 3], 5)),
        "pressure_p95": float(np.percentile(raw_labels[:, 3], 95)),
        "boundary_rows": 0 if boundary_raw_features is None else int(boundary_raw_features.shape[0]),
    }
    summary.update(chart_meta)
    summary.update(dict(zip(GEOMETRY_DESCRIPTOR_NAMES, geometry_descriptors.astype(float).tolist())))
    return summary


def save_raw_stage(
    stage_path: Path,
    src: SourceData,
    source_id: int,
    raw_features: np.ndarray,
    chart_id: np.ndarray,
    chart_meta: dict[str, object],
    atlas: dict[str, object],
    boundary_data: dict[str, np.ndarray] | None = None,
) -> None:
    stage_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        raw_features=raw_features.astype(np.float32),
        raw_labels=src.labels.astype(np.float32),
        raw_stage_schema_version=np.asarray(RAW_STAGE_SCHEMA_VERSION, dtype=np.int32),
        feature_names=np.asarray(FEATURE_NAMES),
        label_names=np.asarray(LABEL_NAMES),
        chart_id=chart_id.astype(np.int32),
        source_id=np.asarray(source_id, dtype=np.int32),
        source_name=np.asarray(src.name),
        group=np.asarray(src.group),
        path=np.asarray(src.path),
        bounds_min=src.bounds_min.astype(np.float32),
        bounds_max=src.bounds_max.astype(np.float32),
        inlet_center=np.asarray(src.inlet_center if src.inlet_center is not None else [np.nan, np.nan, np.nan], dtype=np.float32),
        outlet_center=np.asarray(src.outlet_center if src.outlet_center is not None else [np.nan, np.nan, np.nan], dtype=np.float32),
        total_rows_before_filter=np.asarray(src.total_rows_before_filter, dtype=np.int64),
        total_rows_after_filter=np.asarray(src.total_rows_after_filter, dtype=np.int64),
        notes=np.asarray(src.notes),
        chart_meta=np.asarray(json.dumps(chart_meta)),
        geometry_descriptors=np.asarray(
            src.geometry_descriptors if src.geometry_descriptors is not None else np.zeros(len(GEOMETRY_DESCRIPTOR_NAMES)),
            dtype=np.float32,
        ),
        geometry_descriptor_names=np.asarray(GEOMETRY_DESCRIPTOR_NAMES),
        canonical_atlas_centers=np.asarray(atlas["centers"], dtype=np.float32),
        requested_canonical_sample_points=np.asarray(chart_meta.get("canonical_sample_points", 0), dtype=np.int64),
        requested_boundary_surface_samples=np.asarray(
            0 if not boundary_data else boundary_data["boundary_raw_features"].shape[0], dtype=np.int64
        ),
        requested_num_charts=np.asarray(atlas["centers"].shape[0], dtype=np.int64),
    )
    for key, value in atlas["stats"].items():
        payload[f"canonical_atlas_{key}"] = np.asarray(value, dtype=np.float32)
    if boundary_data:
        payload.update(boundary_data)
    np.savez(stage_path, **payload)
    print(f"[stage] wrote {stage_path} rows={raw_features.shape[0]}", flush=True)


def sample_for_stats(values: np.ndarray, max_rows: int, seed: int) -> np.ndarray:
    if max_rows <= 0 or values.shape[0] <= max_rows:
        return values
    rng = np.random.default_rng(seed)
    idx = rng.choice(values.shape[0], size=int(max_rows), replace=False)
    return values[idx]


def resume_raw_stage_samples(
    stage_path: Path,
    src: SourceData,
    source_id: int,
    per_source_stats_cap: int,
    seed: int,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray] | None:
    if not stage_path.exists():
        return None
    try:
        with np.load(stage_path, allow_pickle=False) as data:
            required = {
                "raw_stage_schema_version",
                "raw_features",
                "raw_labels",
                "chart_id",
                "chart_meta",
                "source_id",
                "source_name",
                "group",
                "path",
                "geometry_descriptors",
                "geometry_descriptor_names",
                "canonical_atlas_centers",
                "canonical_atlas_center_xyz_norm",
                "canonical_atlas_center_axis",
                "canonical_atlas_radius",
                "canonical_atlas_log_count",
                "canonical_atlas_wall_mean",
                "canonical_atlas_wall_std",
                "canonical_atlas_eig_norm",
                "canonical_atlas_anisotropy",
                "canonical_atlas_planarity",
                "boundary_raw_features",
                "boundary_type",
                "boundary_normals",
                "boundary_velocity_target",
                "boundary_pressure_target",
                "boundary_area_weight",
                "boundary_flow_direction",
                "boundary_inlet_area",
                "boundary_outlet_area",
                "boundary_inlet_center",
                "boundary_outlet_center",
            }
            missing = required.difference(data.files)
            if missing:
                raise ValueError(f"missing keys {sorted(missing)}")
            if int(np.asarray(data["source_id"]).item()) != source_id:
                raise ValueError("source_id differs")
            if int(np.asarray(data["raw_stage_schema_version"]).item()) != RAW_STAGE_SCHEMA_VERSION:
                raise ValueError(
                    f"raw stage schema differs: stored={int(np.asarray(data['raw_stage_schema_version']).item())} "
                    f"expected={RAW_STAGE_SCHEMA_VERSION}"
                )
            if str(np.asarray(data["source_name"]).item()) != src.name:
                raise ValueError("source_name differs")
            if str(np.asarray(data["group"]).item()) != src.group:
                raise ValueError("source group differs")
            if Path(str(np.asarray(data["path"]).item())).expanduser().resolve() != Path(src.path).expanduser().resolve():
                raise ValueError("source path differs")
            raw_features = np.asarray(data["raw_features"], dtype=np.float32)
            raw_labels = np.asarray(data["raw_labels"], dtype=np.float32)
            chart_id = np.asarray(data["chart_id"], dtype=np.int32)
            boundary_features = np.asarray(data["boundary_raw_features"], dtype=np.float32)
            boundary_type = np.asarray(data["boundary_type"], dtype=np.int32)
            chart_meta = json.loads(str(np.asarray(data["chart_meta"]).item()))
            if raw_features.ndim != 2 or raw_features.shape[1] != len(FEATURE_NAMES):
                raise ValueError(
                    f"feature shape {raw_features.shape} is incompatible with expected dimension {len(FEATURE_NAMES)}"
                )
            if raw_labels.ndim != 2 or raw_labels.shape[1] != len(LABEL_NAMES):
                raise ValueError(f"label shape {raw_labels.shape} is incompatible")
            if raw_features.shape[0] != src.xyz.shape[0] or raw_labels.shape[0] != src.labels.shape[0]:
                raise ValueError(
                    f"interior rows differ: stage={raw_features.shape[0]} current_source={src.xyz.shape[0]}"
                )
            if chart_id.shape != (raw_features.shape[0],):
                raise ValueError(f"chart_id shape {chart_id.shape} does not match interior rows")
            if not np.isfinite(raw_features).all() or not np.isfinite(raw_labels).all():
                raise ValueError("interior features or labels contain non-finite values")
            if "feature_names" in data:
                stored_feature_names = [str(x) for x in np.asarray(data["feature_names"]).reshape(-1).tolist()]
                if stored_feature_names != FEATURE_NAMES:
                    raise ValueError("stored feature_names differ from the current feature contract")
            if "label_names" in data:
                stored_label_names = [str(x) for x in np.asarray(data["label_names"]).reshape(-1).tolist()]
                if stored_label_names != LABEL_NAMES:
                    raise ValueError("stored label_names differ from the current label contract")
            descriptor_names = [str(x) for x in np.asarray(data["geometry_descriptor_names"]).reshape(-1).tolist()]
            if descriptor_names != GEOMETRY_DESCRIPTOR_NAMES:
                raise ValueError("geometry descriptor names differ")
            descriptors = np.asarray(data["geometry_descriptors"], dtype=np.float32).reshape(-1)
            if descriptors.shape[0] != len(GEOMETRY_DESCRIPTOR_NAMES) or not np.isfinite(descriptors).all():
                raise ValueError("geometry descriptors are incomplete or non-finite")

            expected_charts = int(args.num_charts)
            atlas_centers = np.asarray(data["canonical_atlas_centers"], dtype=np.float32)
            if atlas_centers.ndim != 2 or atlas_centers.shape[0] != expected_charts:
                raise ValueError(f"canonical atlas has {atlas_centers.shape[0]} charts, expected {expected_charts}")
            atlas_keys = [
                "canonical_atlas_centers",
                "canonical_atlas_center_xyz_norm",
                "canonical_atlas_center_axis",
                "canonical_atlas_radius",
                "canonical_atlas_log_count",
                "canonical_atlas_wall_mean",
                "canonical_atlas_wall_std",
                "canonical_atlas_eig_norm",
                "canonical_atlas_anisotropy",
                "canonical_atlas_planarity",
            ]
            for key in atlas_keys:
                value = np.asarray(data[key], dtype=np.float32)
                if value.shape[0] != expected_charts or not np.isfinite(value).all():
                    raise ValueError(f"{key} is incomplete, non-finite, or has shape {value.shape}")
            if int(chart_meta.get("num_charts", -1)) != expected_charts:
                raise ValueError(f"chart_meta num_charts={chart_meta.get('num_charts')} expected={expected_charts}")
            if int(chart_meta.get("canonical_sample_points", -1)) != int(args.canonical_sample_points):
                raise ValueError(
                    f"canonical_sample_points={chart_meta.get('canonical_sample_points')} "
                    f"expected={int(args.canonical_sample_points)}"
                )
            if np.any(chart_id < 0) or np.any(chart_id >= expected_charts):
                raise ValueError("chart_id contains values outside the canonical atlas")

            expected_boundary = int(args.boundary_surface_samples)
            if boundary_features.shape != (expected_boundary, len(FEATURE_NAMES)):
                raise ValueError(
                    f"boundary feature shape {boundary_features.shape} expected={(expected_boundary, len(FEATURE_NAMES))}"
                )
            if not np.isfinite(boundary_features).all():
                raise ValueError("boundary features contain non-finite values")
            boundary_shapes = {
                "boundary_type": (expected_boundary,),
                "boundary_normals": (expected_boundary, 3),
                "boundary_velocity_target": (expected_boundary, 3),
                "boundary_pressure_target": (expected_boundary, 1),
                "boundary_area_weight": (expected_boundary, 1),
                "boundary_flow_direction": (expected_boundary, 3),
            }
            for key, expected_shape in boundary_shapes.items():
                if np.asarray(data[key]).shape != expected_shape:
                    raise ValueError(f"{key} shape {np.asarray(data[key]).shape} expected={expected_shape}")
            type_counts = {int(value): int(count) for value, count in zip(*np.unique(boundary_type, return_counts=True))}
            if any(type_counts.get(value, 0) <= 0 for value in (1, 2, 3)):
                raise ValueError(f"boundary types must include wall/inlet/outlet; counts={type_counts}")
            normals = np.asarray(data["boundary_normals"], dtype=np.float32)
            area_weight = np.asarray(data["boundary_area_weight"], dtype=np.float32)
            flow_direction = np.asarray(data["boundary_flow_direction"], dtype=np.float32)
            velocity_target = np.asarray(data["boundary_velocity_target"], dtype=np.float32)
            pressure_target = np.asarray(data["boundary_pressure_target"], dtype=np.float32)
            if not all(np.isfinite(value).all() for value in (normals, area_weight, flow_direction, velocity_target)):
                raise ValueError("boundary normals, weights, directions, or velocity targets contain non-finite values")
            if np.any(area_weight < 0.0) or float(np.sum(area_weight)) <= 0.0:
                raise ValueError("boundary area weights are invalid")
            if not np.isfinite(pressure_target[boundary_type == 3]).all():
                raise ValueError("outlet boundary pressure targets are non-finite")
            for key in ("boundary_inlet_area", "boundary_outlet_area"):
                value = float(np.asarray(data[key]).item())
                if not np.isfinite(value) or value <= 0.0:
                    raise ValueError(f"{key} is invalid: {value}")
            for key in ("boundary_inlet_center", "boundary_outlet_center"):
                value = np.asarray(data[key], dtype=np.float32)
                if value.shape != (3,) or not np.isfinite(value).all():
                    raise ValueError(f"{key} is invalid: shape={value.shape}")
            feature_sample = sample_for_stats(raw_features, per_source_stats_cap, seed + source_id)
            label_sample = sample_for_stats(raw_labels, per_source_stats_cap, seed + 100000 + source_id)
    except Exception as exc:
        warnings.warn(f"Cannot resume incompatible raw stage {stage_path.name} ({exc}); rebuilding it.")
        return None
    print(
        f"[resume] validated and reusing {stage_path} interior={raw_features.shape[0]} "
        f"boundary={boundary_features.shape[0]} features={raw_features.shape[1]} charts={atlas_centers.shape[0]}",
        flush=True,
    )
    return feature_sample, label_sample


def write_summary_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    # Sources built by older resumed stages may not have metadata fields added
    # by newer stages. Preserve a stable first-row order, then append any keys
    # that appear only in later rows.
    keys = list(rows[0].keys())
    seen = set(keys)
    for row in rows[1:]:
        for key in row:
            if key not in seen:
                keys.append(key)
                seen.add(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    internal_paths = expand_sources(args.internal, args.internal_glob)
    if args.internal_results_dir:
        internal_paths.extend(discover_internal_results_sources(args.internal_results_dir))
    external_paths = expand_sources(args.external, args.external_glob)
    unique_internal: list[Path] = []
    seen_internal: set[str] = set()
    for path in internal_paths:
        key = str(path)
        if key not in seen_internal:
            unique_internal.append(path)
            seen_internal.add(key)
    internal_paths = unique_internal
    source_specs = [("internal", path) for path in internal_paths] + [("external", path) for path in external_paths]
    if not source_specs:
        raise FileNotFoundError("No supported STAR-CCM supervised sources were loaded.")

    out_dir = Path(args.out_dir).expanduser().resolve()
    stage_dir = out_dir / "_raw_stage"
    stage_paths: list[Path] = []
    feature_samples = []
    label_samples = []
    source_id = 0
    per_source_stats_cap = int(args.normalization_sample_points)
    if per_source_stats_cap > 0:
        per_source_stats_cap = max(10000, int(np.ceil(per_source_stats_cap / max(1, len(source_specs)))))

    for group, path in source_specs:
        loaded = load_sources([path], group, args)
        for src in loaded:
            stage_path = stage_dir / safe_name(src, source_id)
            resumed = (
                resume_raw_stage_samples(stage_path, src, source_id, per_source_stats_cap, args.seed, args)
                if bool(args.resume_raw_stage)
                else None
            )
            if resumed is not None:
                feature_sample, label_sample = resumed
                stage_paths.append(stage_path)
                feature_samples.append(feature_sample)
                label_samples.append(label_sample)
                source_id += 1
                del src
                continue
            print(f"[features] source={source_id} name={src.name} rows={src.xyz.shape[0]}", flush=True)
            atlas, canonical_meta = build_canonical_geometry_atlas(src, args)
            raw_features, chart_id, chart_meta = build_features(src, args, atlas=atlas)
            chart_meta.update(canonical_meta)
            finite = np.isfinite(raw_features).all(axis=1) & np.isfinite(src.labels).all(axis=1)
            if not np.all(finite):
                removed = int((~finite).sum())
                print(f"[filter] source={src.name} removed {removed} non-finite feature rows", flush=True)
                src.xyz = src.xyz[finite]
                src.labels = src.labels[finite]
                src.wall_distance = src.wall_distance[finite]
                src.wall_proximity = src.wall_proximity[finite]
                raw_features = raw_features[finite]
                chart_id = chart_id[finite]
            boundary_data = build_boundary_data(src, args, atlas)
            save_raw_stage(stage_path, src, source_id, raw_features, chart_id, chart_meta, atlas, boundary_data=boundary_data)
            stage_paths.append(stage_path)
            feature_samples.append(sample_for_stats(raw_features, per_source_stats_cap, args.seed + source_id))
            label_samples.append(sample_for_stats(src.labels, per_source_stats_cap, args.seed + 100000 + source_id))
            source_id += 1

            del raw_features, chart_id, atlas, src
        del loaded

    if not stage_paths:
        raise FileNotFoundError("No supported STAR-CCM supervised sources produced valid rows.")

    all_features = np.concatenate(feature_samples, axis=0)
    all_labels = np.concatenate(label_samples, axis=0)
    if args.normalization_sample_points > 0 and all_features.shape[0] > args.normalization_sample_points:
        all_features = sample_for_stats(all_features, int(args.normalization_sample_points), args.seed + 200000)
    if args.normalization_sample_points > 0 and all_labels.shape[0] > args.normalization_sample_points:
        all_labels = sample_for_stats(all_labels, int(args.normalization_sample_points), args.seed + 300000)
    feature_center, feature_scale = robust_center_scale(all_features)
    label_center, label_scale = robust_center_scale(all_labels)
    del all_features, all_labels, feature_samples, label_samples

    manifest_rows: list[dict[str, object]] = []
    output_files = []
    for stage_path in stage_paths:
        with np.load(stage_path, allow_pickle=False) as data:
            src_id = int(np.asarray(data["source_id"]).item())
            src_name = str(np.asarray(data["source_name"]).item())
            group = str(np.asarray(data["group"]).item())
        cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in src_name)
        out_path = out_dir / f"{src_id:04d}_{group}_{cleaned}.npz"
        summary = save_normalized_stage_npz(
            out_path,
            stage_path,
            feature_center,
            feature_scale,
            label_center,
            label_scale,
            bool(args.compress),
        )
        output_files.append(str(out_path))
        manifest_rows.append(summary)

    manifest = {
        "feature_names": FEATURE_NAMES,
        "label_names": LABEL_NAMES,
        "feature_center": feature_center.tolist(),
        "feature_scale": feature_scale.tolist(),
        "label_center": label_center.tolist(),
        "label_scale": label_scale.tolist(),
        "num_sources": len(stage_paths),
        "num_rows": int(sum(row["rows"] for row in manifest_rows)),
        "num_charts_requested": int(args.num_charts),
        "chart_fit_points": int(args.chart_fit_points),
        "canonical_sample_points": int(args.canonical_sample_points),
        "geometry_descriptor_names": GEOMETRY_DESCRIPTOR_NAMES,
        "normalization_sample_points": int(args.normalization_sample_points),
        "raw_stage_dir": str(stage_dir),
        "outputs": output_files,
        "sources": manifest_rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "local_chart_enriched_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_summary_csv(out_dir / "local_chart_enriched_summary.csv", manifest_rows)
    print(f"[write] {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
