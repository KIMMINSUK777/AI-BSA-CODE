#!/usr/bin/env python3
import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

try:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    SCIPY_OK = True
except Exception:
    coo_matrix = None
    dijkstra = None
    cKDTree = None
    SCIPY_OK = False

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


DEFAULT_NPZ = (
    "/home/parsa/projects/physicsnemo-sym/data/stl/removed_inlet_outlet/"
    "case2_0_version2_generated_isotropic_step/case2_0_version2_samples.npz"
)
DEFAULT_CONFIG = "/home/parsa/projects/physicsnemo-sym/conf/config_3d_flow_flux_aware_v2.yaml"


@dataclass
class SampleData:
    xyz_norm: np.ndarray
    xyz_raw: np.ndarray
    point_type: np.ndarray
    normalization_min: np.ndarray
    normalization_range: np.ndarray
    inlet_center_norm: np.ndarray
    outlet_center_norm: np.ndarray
    inlet_dir: np.ndarray
    outlet_dir: np.ndarray


@dataclass
class FluxPathData:
    coords_norm: np.ndarray
    tangents: np.ndarray
    path_norm: np.ndarray
    path_ids: np.ndarray


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int, layers: int, activation: str) -> None:
        super().__init__()
        acts = {
            "silu": nn.SiLU,
            "swish": nn.SiLU,
            "tanh": nn.Tanh,
            "gelu": nn.GELU,
            "relu": nn.ReLU,
        }
        act_cls = acts.get(str(activation).lower(), nn.SiLU)
        blocks: list[nn.Module] = [nn.Linear(in_dim, hidden), act_cls()]
        for _ in range(max(0, layers - 1)):
            blocks.extend([nn.Linear(hidden, hidden), act_cls()])
        blocks.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*blocks)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def unit(v: np.ndarray, eps: float = 1.0e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), eps)


def read_sidecar_json(npz_path: Path) -> dict:
    json_path = npz_path.with_suffix(".json")
    if not json_path.exists():
        return {}
    with json_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_mesh(path: str):
    if not TRIMESH_OK:
        raise RuntimeError("Wall-aware flux paths require trimesh.")
    mesh = trimesh.load_mesh(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Could not load a trimesh from {path}")
    mesh = mesh.copy()
    mesh.merge_vertices()
    if not mesh.is_watertight:
        raise RuntimeError(f"Wall-aware flux paths need a watertight mesh after merge: {path}")
    return mesh


def resolve_flux_path_stl(npz_path: str, override: str | None) -> Path | None:
    if override:
        return Path(override).expanduser().resolve()
    path = Path(npz_path).expanduser().resolve()
    sidecar = read_sidecar_json(path)
    stl = sidecar.get("stl_path")
    if stl:
        return Path(stl).expanduser().resolve()
    return None


def parse_vector3(raw, name: str) -> np.ndarray | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = raw.replace(",", " ").split()
    arr = np.asarray(list(raw), dtype=np.float32)
    if arr.shape != (3,):
        raise ValueError(f"{name} must contain exactly three values, got {raw}")
    norm = float(np.linalg.norm(arr))
    if norm < 1.0e-12:
        raise ValueError(f"{name} cannot be a zero vector")
    return arr / norm


def load_npz_samples(
    npz_path: str,
    port_radius_norm: float | None,
    min_port_points: int,
    dim: int,
    inlet_normal_override: np.ndarray | None,
    inlet_direction_source: str,
) -> SampleData:
    path = Path(npz_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Sample NPZ not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        required = [
            "surface_norm",
            "inside_norm",
            "surface_raw",
            "inside_raw",
            "inlet_norm",
            "outlet_norm",
            "normalization_min",
            "normalization_range",
        ]
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"Missing keys in {path}: {missing}. Available keys: {data.files}")

        surface_norm = np.asarray(data["surface_norm"], dtype=np.float32)
        inside_norm = np.asarray(data["inside_norm"], dtype=np.float32)
        surface_raw = np.asarray(data["surface_raw"], dtype=np.float32)
        inside_raw = np.asarray(data["inside_raw"], dtype=np.float32)
        inlet_center = np.asarray(data["inlet_norm"], dtype=np.float32).reshape(3)
        outlet_center = np.asarray(data["outlet_norm"], dtype=np.float32).reshape(3)
        inlet_center_raw = np.asarray(data["inlet_raw"], dtype=np.float32).reshape(3)
        outlet_center_raw = np.asarray(data["outlet_raw"], dtype=np.float32).reshape(3)
        norm_min = np.asarray(data["normalization_min"], dtype=np.float32).reshape(3)
        norm_range = np.asarray(data["normalization_range"], dtype=np.float32).reshape(3)

    if surface_norm.ndim != 2 or surface_norm.shape[1] != 3:
        raise ValueError(f"surface_norm must have shape [N, 3], got {surface_norm.shape}")
    if inside_norm.ndim != 2 or inside_norm.shape[1] != 3:
        raise ValueError(f"inside_norm must have shape [N, 3], got {inside_norm.shape}")

    center_distance = float(np.linalg.norm(inlet_center[:dim] - outlet_center[:dim]))
    radius = float(port_radius_norm) if port_radius_norm is not None else max(0.025, 0.35 * center_distance)
    dist_in = np.linalg.norm(surface_norm[:, :dim] - inlet_center[:dim], axis=1)
    dist_out = np.linalg.norm(surface_norm[:, :dim] - outlet_center[:dim], axis=1)

    inlet_mask = dist_in <= radius
    outlet_mask = dist_out <= radius
    for _ in range(8):
        if int(inlet_mask.sum()) >= min_port_points and int(outlet_mask.sum()) >= min_port_points:
            break
        radius *= 1.25
        inlet_mask = dist_in <= radius
        outlet_mask = dist_out <= radius

    overlap = inlet_mask & outlet_mask
    if np.any(overlap):
        inlet_mask[overlap] = dist_in[overlap] <= dist_out[overlap]
        outlet_mask[overlap] = ~inlet_mask[overlap]

    wall_mask = ~(inlet_mask | outlet_mask)
    if int(inlet_mask.sum()) == 0 or int(outlet_mask.sum()) == 0:
        raise RuntimeError(
            "Could not identify inlet/outlet samples. Pass --port-radius-norm explicitly."
        )

    sidecar = read_sidecar_json(path)
    interior_center = inside_norm.mean(axis=0)
    interior_center_raw = inside_raw.mean(axis=0)
    centerline_dir = unit(outlet_center_raw - inlet_center_raw)
    inlet_dir = None
    outlet_dir = None
    source = str(inlet_direction_source).lower()
    if source not in {"auto", "sidecar", "centerline", "interior"}:
        raise ValueError("--inlet-direction-source must be one of: auto, sidecar, centerline, interior")

    sidecar_inlet_dir = None
    sidecar_outlet_dir = None
    try:
        sidecar_inlet_dir = np.asarray(sidecar["inlet"]["normal"], dtype=np.float32)
        sidecar_outlet_dir = np.asarray(sidecar["outlet"]["normal"], dtype=np.float32)
    except Exception:
        pass

    if inlet_normal_override is not None:
        inlet_dir = inlet_normal_override
        outlet_dir = inlet_normal_override
        source_used = "override"
    elif source == "centerline":
        inlet_dir = centerline_dir
        outlet_dir = centerline_dir
        source_used = "centerline"
    elif source == "interior":
        inlet_dir = interior_center_raw - inlet_center_raw
        outlet_dir = outlet_center_raw - interior_center_raw
        source_used = "interior"
    elif source == "sidecar":
        inlet_dir = sidecar_inlet_dir if sidecar_inlet_dir is not None else centerline_dir
        outlet_dir = sidecar_outlet_dir if sidecar_outlet_dir is not None else centerline_dir
        source_used = "sidecar" if sidecar_inlet_dir is not None else "centerline_fallback"
    else:
        if sidecar_inlet_dir is None:
            inlet_dir = centerline_dir
            outlet_dir = centerline_dir
            source_used = "centerline_fallback"
        else:
            sidecar_aligned = abs(float(np.dot(unit(sidecar_inlet_dir), centerline_dir)))
            if sidecar_aligned < 0.5:
                print(
                    "[data][warn] sidecar inlet normal is poorly aligned with inlet-outlet centerline "
                    f"(abs_dot={sidecar_aligned:.3f}); using centerline direction. "
                    "Pass --inlet-direction-source sidecar to force the sidecar normal.",
                    flush=True,
                )
                inlet_dir = centerline_dir
                outlet_dir = centerline_dir
                source_used = "centerline_auto"
            else:
                inlet_dir = sidecar_inlet_dir
                outlet_dir = sidecar_outlet_dir if sidecar_outlet_dir is not None else centerline_dir
                source_used = "sidecar_auto"

    inlet_dir = unit(inlet_dir)
    outlet_dir = unit(outlet_dir)
    if float(np.dot(inlet_dir, interior_center_raw - inlet_center_raw)) < 0.0:
        inlet_dir = -inlet_dir
    if float(np.dot(outlet_dir, outlet_center_raw - interior_center_raw)) < 0.0:
        outlet_dir = -outlet_dir

    xyz_norm = np.vstack([surface_norm[wall_mask], inside_norm, surface_norm[inlet_mask], surface_norm[outlet_mask]])
    xyz_raw = np.vstack([surface_raw[wall_mask], inside_raw, surface_raw[inlet_mask], surface_raw[outlet_mask]])
    point_type = np.concatenate(
        [
            np.full(int(wall_mask.sum()), 1, dtype=np.int32),
            np.full(inside_norm.shape[0], 2, dtype=np.int32),
            np.full(int(inlet_mask.sum()), 3, dtype=np.int32),
            np.full(int(outlet_mask.sum()), 4, dtype=np.int32),
        ]
    )

    print(
        "[data] "
        f"wall={int(wall_mask.sum())} inside={inside_norm.shape[0]} "
        f"inlet={int(inlet_mask.sum())} outlet={int(outlet_mask.sum())} "
        f"port_radius_norm={radius:.6g}",
        flush=True,
    )
    print(
        f"[data] inlet_dir={inlet_dir.tolist()} outlet_dir={outlet_dir.tolist()} "
        f"direction_source={source_used}",
        flush=True,
    )

    return SampleData(
        xyz_norm=xyz_norm.astype(np.float32),
        xyz_raw=xyz_raw.astype(np.float32),
        point_type=point_type,
        normalization_min=norm_min.astype(np.float32),
        normalization_range=norm_range.astype(np.float32),
        inlet_center_norm=inlet_center.astype(np.float32),
        outlet_center_norm=outlet_center.astype(np.float32),
        inlet_dir=inlet_dir.astype(np.float32),
        outlet_dir=outlet_dir.astype(np.float32),
    )


def make_loader(points: np.ndarray, batch_size: int, workers: int, shuffle: bool = True) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(points.astype(np.float32)))
    return DataLoader(
        dataset,
        batch_size=min(int(batch_size), int(points.shape[0])),
        shuffle=shuffle,
        num_workers=int(workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(workers) > 0,
        drop_last=False,
    )


def make_weighted_loader(points: np.ndarray, weights: np.ndarray, batch_size: int, workers: int) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(points.astype(np.float32)))
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if points.shape[0] != weights.shape[0]:
        raise ValueError(f"points and weights must have the same length, got {points.shape[0]} and {weights.shape[0]}")
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=max(int(batch_size), int(points.shape[0])),
        replacement=True,
    )
    return DataLoader(
        dataset,
        batch_size=min(int(batch_size), int(points.shape[0])),
        sampler=sampler,
        num_workers=int(workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(workers) > 0,
        drop_last=False,
    )


def interior_port_weights(
    points_norm: np.ndarray,
    data: SampleData,
    dim: int,
    radius_norm: float,
    port_weight: float,
) -> np.ndarray:
    weights = np.ones(points_norm.shape[0], dtype=np.float64)
    if radius_norm <= 0.0 or port_weight <= 1.0:
        return weights
    dist_in = np.linalg.norm(points_norm[:, :dim] - data.inlet_center_norm[:dim], axis=1)
    dist_out = np.linalg.norm(points_norm[:, :dim] - data.outlet_center_norm[:dim], axis=1)
    near_port = (dist_in <= radius_norm) | (dist_out <= radius_norm)
    weights[near_port] = float(port_weight)
    print(
        "[data] "
        f"interior_port_focus={int(near_port.sum())}/{points_norm.shape[0]} "
        f"radius_norm={radius_norm:.6g} weight={float(port_weight):.6g}",
        flush=True,
    )
    return weights


def reconstruct_path(predecessors: np.ndarray, start: int, end: int) -> list[int]:
    if start == end:
        return [start]
    path = [end]
    current = int(end)
    while current != int(start):
        current = int(predecessors[current])
        if current < 0:
            return []
        path.append(current)
        if len(path) > predecessors.shape[0] + 1:
            return []
    path.reverse()
    return path


def resample_polyline(points: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    if points.shape[0] < 2 or count <= 0:
        return np.zeros((0, points.shape[1]), dtype=np.float32), np.zeros((0, points.shape[1]), dtype=np.float32)
    seg = points[1:] - points[:-1]
    seg_len = np.linalg.norm(seg, axis=1)
    keep = seg_len > 1.0e-10
    if not np.any(keep):
        return np.zeros((0, points.shape[1]), dtype=np.float32), np.zeros((0, points.shape[1]), dtype=np.float32)
    points = np.vstack([points[:-1][keep], points[-1:]])
    seg = points[1:] - points[:-1]
    seg_len = np.linalg.norm(seg, axis=1)
    cumulative = np.r_[0.0, np.cumsum(seg_len)]
    total = float(cumulative[-1])
    samples = np.linspace(0.05 * total, 0.95 * total, int(count))
    coords = []
    tangents = []
    for value in samples:
        idx = int(np.searchsorted(cumulative, value, side="right") - 1)
        idx = min(max(idx, 0), seg.shape[0] - 1)
        local = (value - cumulative[idx]) / max(float(seg_len[idx]), 1.0e-12)
        coords.append(points[idx] * (1.0 - local) + points[idx + 1] * local)
        tangents.append(unit(seg[idx]))
    return np.asarray(coords, dtype=np.float32), np.asarray(tangents, dtype=np.float32)


def write_flux_path_csv(path: Path, coords: np.ndarray, tangents: np.ndarray, path_ids: np.ndarray) -> None:
    if coords.shape[0] == 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["station", "path_id", "x_norm", "y_norm", "z_norm", "tx", "ty", "tz"])
        for i, (coord, tangent) in enumerate(zip(coords, tangents, strict=False)):
            coord3 = np.pad(coord, (0, max(0, 3 - coord.shape[0])), constant_values=0.0)[:3]
            tangent3 = np.pad(tangent, (0, max(0, 3 - tangent.shape[0])), constant_values=0.0)[:3]
            writer.writerow([i, int(path_ids[i]), *coord3.tolist(), *tangent3.tolist()])


def write_flux_path_prediction_csv(
    path: Path,
    coords: np.ndarray,
    tangents: np.ndarray,
    path_ids: np.ndarray,
    velocity: np.ndarray,
    target_velocity: float,
) -> None:
    if coords.shape[0] == 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["station", "path_id", "x_norm", "y_norm", "z_norm", "path_velocity", "target_velocity"])
        for i, (coord, value) in enumerate(zip(coords, velocity.reshape(-1), strict=False)):
            coord3 = np.pad(coord, (0, max(0, 3 - coord.shape[0])), constant_values=0.0)[:3]
            writer.writerow([i, int(path_ids[i]), *coord3.tolist(), float(value), float(target_velocity)])


def segment_inside_mask(mesh, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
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


def build_flux_path(
    interior_points_norm: np.ndarray,
    interior_points_raw: np.ndarray,
    data: SampleData,
    dim: int,
    station_count: int,
    max_points: int,
    k: int,
    waypoint_x_quantile: float,
    path_count: int,
    wall_mesh=None,
    wall_check_chunk_size: int = 200000,
    seed: int = 1234,
) -> FluxPathData:
    if station_count <= 0:
        return FluxPathData(
            coords_norm=np.zeros((0, dim), dtype=np.float32),
            tangents=np.zeros((0, dim), dtype=np.float32),
            path_norm=np.zeros((0, dim), dtype=np.float32),
            path_ids=np.zeros((0,), dtype=np.int32),
        )
    if not SCIPY_OK:
        raise RuntimeError("Flux-aware path constraints require scipy.")
    if interior_points_norm.shape[0] < 4:
        raise RuntimeError("Not enough interior points to build a flux path.")

    rng = np.random.default_rng(seed)
    points = interior_points_norm[:, :dim].astype(np.float64)
    raw_points = interior_points_raw.astype(np.float64)
    if points.shape[0] > max_points:
        idx = rng.choice(points.shape[0], size=int(max_points), replace=False)
        points = points[idx]
        raw_points = raw_points[idx]

    tree = cKDTree(points)
    start = int(tree.query(data.inlet_center_norm[:dim].astype(np.float64), k=1)[1])
    end = int(tree.query(data.outlet_center_norm[:dim].astype(np.float64), k=1)[1])
    x_threshold = float(np.quantile(points[:, 0], float(np.clip(waypoint_x_quantile, 0.0, 1.0))))
    candidates = np.flatnonzero(points[:, 0] >= x_threshold)
    if candidates.size == 0:
        candidates = np.asarray([int(np.argmax(points[:, 0]))], dtype=np.int64)

    nn_k = min(max(int(k), 2) + 1, points.shape[0])
    dist, ind = tree.query(points, k=nn_k, workers=-1)
    rows = np.repeat(np.arange(points.shape[0]), nn_k - 1)
    cols = ind[:, 1:].reshape(-1)
    weights = dist[:, 1:].reshape(-1)
    if wall_mesh is not None:
        keep = np.zeros(rows.shape[0], dtype=bool)
        chunk_size = max(1, int(wall_check_chunk_size))
        for start_chunk in range(0, rows.shape[0], chunk_size):
            end_chunk = min(start_chunk + chunk_size, rows.shape[0])
            keep[start_chunk:end_chunk] = segment_inside_mask(
                wall_mesh,
                raw_points[rows[start_chunk:end_chunk]],
                raw_points[cols[start_chunk:end_chunk]],
            )
        rows = rows[keep]
        cols = cols[keep]
        weights = weights[keep]
        print(
            "[flux_path] "
            f"wall_aware_edges={rows.shape[0]} keep_fraction={float(keep.mean()) if keep.shape[0] else 0.0:.4f}",
            flush=True,
        )
        if rows.shape[0] == 0:
            raise RuntimeError("Wall-aware flux graph has no valid edges.")
    graph = coo_matrix(
        (np.r_[weights, weights], (np.r_[rows, cols], np.r_[cols, rows])),
        shape=(points.shape[0], points.shape[0]),
    ).tocsr()

    if dim > 1 and candidates.size > 1:
        quantiles = np.linspace(0.1, 0.9, max(1, int(path_count)))
        y_targets = np.quantile(points[candidates, 1], quantiles)
        waypoint_ids = []
        for target in y_targets:
            local = np.abs(points[candidates, 1] - float(target))
            waypoint_ids.append(int(candidates[np.argmin(local)]))
        waypoint_ids = list(dict.fromkeys(waypoint_ids))
    else:
        waypoint_ids = [int(candidates[np.argmax(points[candidates, 0])])]

    _, pred_start = dijkstra(graph, directed=False, indices=start, return_predecessors=True)
    coords_parts = []
    tangent_parts = []
    path_parts = []
    station_path_ids = []
    for path_id, waypoint in enumerate(waypoint_ids):
        path_a = reconstruct_path(pred_start, start, waypoint)
        _, pred_waypoint = dijkstra(graph, directed=False, indices=waypoint, return_predecessors=True)
        path_b = reconstruct_path(pred_waypoint, waypoint, end)
        if not path_a or not path_b:
            continue
        graph_path_ids = path_a + path_b[1:]
        path = points[np.asarray(graph_path_ids, dtype=np.int64)]
        coords, tangents = resample_polyline(path, station_count)
        if coords.shape[0] == 0:
            continue
        coords_parts.append(coords)
        tangent_parts.append(tangents)
        path_parts.append(path.astype(np.float32))
        station_path_ids.append(np.full(coords.shape[0], path_id, dtype=np.int32))
        print(
            "[flux_path] "
            f"path_id={path_id} stations={coords.shape[0]} waypoint={points[waypoint].tolist()}",
            flush=True,
        )
    if not coords_parts:
        raise RuntimeError("Could not build any inlet -> downstream waypoint -> outlet flux paths.")
    coords = np.vstack(coords_parts).astype(np.float32)
    tangents = np.vstack(tangent_parts).astype(np.float32)
    station_ids = np.concatenate(station_path_ids).astype(np.int32)
    path = np.vstack(path_parts).astype(np.float32)
    print(
        "[flux_path] "
        f"paths={len(coords_parts)} stations={coords.shape[0]} graph_points={points.shape[0]} k={int(k)} "
        f"start={points[start].tolist()} end={points[end].tolist()}",
        flush=True,
    )
    return FluxPathData(coords_norm=coords, tangents=tangents, path_norm=path, path_ids=station_ids)


def repeat_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def first_grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]


def model_output_size(dim: int, turbulence_model: str) -> int:
    base = 4 if dim == 3 else 3
    return base + 2 if turbulence_model == "k-epsilon" else base


def flow_fields(
    model: nn.Module,
    coords: torch.Tensor,
    dim: int,
    turbulence_model: str,
    c_mu: float,
    eps_floor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    out = model(coords[:, :dim])
    u = out[:, 0:1]
    v = out[:, 1:2]
    if dim == 3:
        w = out[:, 2:3]
        p = out[:, 3:4]
        turb_start = 4
    else:
        w = torch.zeros_like(u)
        p = out[:, 2:3]
        turb_start = 3

    if turbulence_model != "k-epsilon":
        return u, v, w, p, None, None, None

    k = F.softplus(out[:, turb_start : turb_start + 1]) + float(eps_floor)
    ep = F.softplus(out[:, turb_start + 1 : turb_start + 2]) + float(eps_floor)
    nu_t = float(c_mu) * k.square() / ep
    return u, v, w, p, k, ep, nu_t


def raw_grad(y: torch.Tensor, coords: torch.Tensor, inv_range: torch.Tensor, dim: int) -> torch.Tensor:
    return first_grad(y, coords)[:, :dim] * inv_range[:dim]


def raw_divergence(
    flux: list[torch.Tensor],
    coords: torch.Tensor,
    inv_range: torch.Tensor,
) -> torch.Tensor:
    return sum(first_grad(component, coords)[:, i : i + 1] * inv_range[i] for i, component in enumerate(flux))


def physics_residual(
    model: nn.Module,
    coords: torch.Tensor,
    dim: int,
    inv_range: torch.Tensor,
    nu: float,
    rho: float,
    turbulence_model: str,
    c_mu: float,
    sigma_k: float,
    sigma_epsilon: float,
    c_epsilon1: float,
    c_epsilon2: float,
    eps_floor: float,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    coords = coords.detach().clone().requires_grad_(True)
    u, v, w, p, k, ep, nu_t = flow_fields(model, coords, dim, turbulence_model, c_mu, eps_floor)

    fields = [u, v, p] if dim == 2 else [u, v, w, p]
    grads = [raw_grad(field, coords, inv_range, dim) for field in fields]
    if dim == 2:
        grad_u, grad_v, grad_p = grads
        u_x, u_y = grad_u[:, 0:1], grad_u[:, 1:2]
        v_x, v_y = grad_v[:, 0:1], grad_v[:, 1:2]
        p_x, p_y = grad_p[:, 0:1], grad_p[:, 1:2]
        continuity = u_x + v_y

        nu_eff = float(nu) if nu_t is None else float(nu) + nu_t
        u_diff = raw_divergence([nu_eff * u_x, nu_eff * u_y], coords, inv_range)
        v_diff = raw_divergence([nu_eff * v_x, nu_eff * v_y], coords, inv_range)
        mom_x = u * u_x + v * u_y + p_x / rho - u_diff
        mom_y = u * v_x + v * v_y + p_y / rho - v_diff
        terms = {
            "continuity": torch.mean(continuity.square()),
            "momentum_x": torch.mean(mom_x.square()),
            "momentum_y": torch.mean(mom_y.square()),
        }
        if turbulence_model == "k-epsilon":
            assert k is not None and ep is not None and nu_t is not None
            grad_k = raw_grad(k, coords, inv_range, dim)
            grad_ep = raw_grad(ep, coords, inv_range, dim)
            k_x, k_y = grad_k[:, 0:1], grad_k[:, 1:2]
            ep_x, ep_y = grad_ep[:, 0:1], grad_ep[:, 1:2]
            p_k = nu_t * (2.0 * (u_x.square() + v_y.square()) + (u_y + v_x).square())
            k_diff = raw_divergence(
                [(float(nu) + nu_t / float(sigma_k)) * k_x, (float(nu) + nu_t / float(sigma_k)) * k_y],
                coords,
                inv_range,
            )
            ep_diff = raw_divergence(
                [
                    (float(nu) + nu_t / float(sigma_epsilon)) * ep_x,
                    (float(nu) + nu_t / float(sigma_epsilon)) * ep_y,
                ],
                coords,
                inv_range,
            )
            k_eq = u * k_x + v * k_y - k_diff - p_k + ep
            ep_eq = u * ep_x + v * ep_y - ep_diff - (float(c_epsilon1) * p_k - float(c_epsilon2) * ep) * ep / k
            terms["k_equation"] = torch.mean(k_eq.square())
            terms["epsilon_equation"] = torch.mean(ep_eq.square())
    else:
        grad_u, grad_v, grad_w, grad_p = grads
        u_x, u_y, u_z = grad_u[:, 0:1], grad_u[:, 1:2], grad_u[:, 2:3]
        v_x, v_y, v_z = grad_v[:, 0:1], grad_v[:, 1:2], grad_v[:, 2:3]
        w_x, w_y, w_z = grad_w[:, 0:1], grad_w[:, 1:2], grad_w[:, 2:3]
        p_x, p_y, p_z = grad_p[:, 0:1], grad_p[:, 1:2], grad_p[:, 2:3]
        continuity = u_x + v_y + w_z

        nu_eff = float(nu) if nu_t is None else float(nu) + nu_t
        u_diff = raw_divergence([nu_eff * u_x, nu_eff * u_y, nu_eff * u_z], coords, inv_range)
        v_diff = raw_divergence([nu_eff * v_x, nu_eff * v_y, nu_eff * v_z], coords, inv_range)
        w_diff = raw_divergence([nu_eff * w_x, nu_eff * w_y, nu_eff * w_z], coords, inv_range)
        mom_x = u * u_x + v * u_y + w * u_z + p_x / rho - u_diff
        mom_y = u * v_x + v * v_y + w * v_z + p_y / rho - v_diff
        mom_z = u * w_x + v * w_y + w * w_z + p_z / rho - w_diff
        terms = {
            "continuity": torch.mean(continuity.square()),
            "momentum_x": torch.mean(mom_x.square()),
            "momentum_y": torch.mean(mom_y.square()),
            "momentum_z": torch.mean(mom_z.square()),
        }
        if turbulence_model == "k-epsilon":
            assert k is not None and ep is not None and nu_t is not None
            grad_k = raw_grad(k, coords, inv_range, dim)
            grad_ep = raw_grad(ep, coords, inv_range, dim)
            k_x, k_y, k_z = grad_k[:, 0:1], grad_k[:, 1:2], grad_k[:, 2:3]
            ep_x, ep_y, ep_z = grad_ep[:, 0:1], grad_ep[:, 1:2], grad_ep[:, 2:3]
            p_k = nu_t * (
                2.0 * (u_x.square() + v_y.square() + w_z.square())
                + (u_y + v_x).square()
                + (u_z + w_x).square()
                + (v_z + w_y).square()
            )
            k_diff = raw_divergence(
                [
                    (float(nu) + nu_t / float(sigma_k)) * k_x,
                    (float(nu) + nu_t / float(sigma_k)) * k_y,
                    (float(nu) + nu_t / float(sigma_k)) * k_z,
                ],
                coords,
                inv_range,
            )
            ep_diff = raw_divergence(
                [
                    (float(nu) + nu_t / float(sigma_epsilon)) * ep_x,
                    (float(nu) + nu_t / float(sigma_epsilon)) * ep_y,
                    (float(nu) + nu_t / float(sigma_epsilon)) * ep_z,
                ],
                coords,
                inv_range,
            )
            k_eq = u * k_x + v * k_y + w * k_z - k_diff - p_k + ep
            ep_eq = (
                u * ep_x
                + v * ep_y
                + w * ep_z
                - ep_diff
                - (float(c_epsilon1) * p_k - float(c_epsilon2) * ep) * ep / k
            )
            terms["k_equation"] = torch.mean(k_eq.square())
            terms["epsilon_equation"] = torch.mean(ep_eq.square())

    return terms, {key: float(value.detach().cpu()) for key, value in terms.items()}


def velocity_pressure(
    model: nn.Module,
    coords: torch.Tensor,
    dim: int,
    turbulence_model: str = "laminar",
    c_mu: float = 0.09,
    eps_floor: float = 1.0e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    u, v, w, p, _, _, _ = flow_fields(model, coords, dim, turbulence_model, c_mu, eps_floor)
    return u, v, w, p


def mse_to_value(pred: torch.Tensor, value: float) -> torch.Tensor:
    return torch.mean((pred - float(value)) ** 2)


def write_loss_csv(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_prediction_summary(path: Path, point_type: np.ndarray, fields: dict[str, np.ndarray]) -> None:
    labels = {1: "wall", 2: "inside", 3: "inlet", 4: "outlet"}
    rows = []
    for code, name in labels.items():
        mask = point_type == code
        if not np.any(mask):
            continue
        row: dict[str, float | int | str] = {"region": name, "count": int(mask.sum())}
        for field_name, values in fields.items():
            vals = np.asarray(values[mask], dtype=np.float64).reshape(-1)
            row[f"{field_name}_mean"] = float(np.mean(vals))
            row[f"{field_name}_p05"] = float(np.percentile(vals, 5))
            row[f"{field_name}_p50"] = float(np.percentile(vals, 50))
            row[f"{field_name}_p95"] = float(np.percentile(vals, 95))
        rows.append(row)

    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def run_step_inference(
    model: nn.Module,
    data: SampleData,
    dim: int,
    turbulence_model: str,
    inference_batch: int,
    workers: int,
    out_dir: Path,
    step: int,
    rho: float,
    c_mu: float,
    eps_floor: float,
    plot_max_points: int,
    flux_path: FluxPathData | None = None,
    flux_path_velocity: float = 0.0,
) -> None:
    step_dir = out_dir / f"inference_step_{step:08d}"
    step_dir.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    pred_npz = run_inference(
        model,
        data,
        dim,
        turbulence_model,
        inference_batch,
        workers,
        step_dir,
        rho=rho,
        c_mu=c_mu,
        eps_floor=eps_floor,
    )
    plot_fields(pred_npz, step_dir, plot_max_points)
    if flux_path is not None and flux_path.coords_norm.shape[0] > 0:
        coords = torch.from_numpy(flux_path.coords_norm.astype(np.float32)).to(next(model.parameters()).device)
        tangents = torch.from_numpy(flux_path.tangents.astype(np.float32)).to(next(model.parameters()).device)
        u, v, w, _, _, _, _ = flow_fields(model, coords, dim, turbulence_model, c_mu, eps_floor)
        vec = torch.cat([u, v] if dim == 2 else [u, v, w], dim=1)
        path_velocity = torch.sum(vec * tangents, dim=1).detach().cpu().numpy()
        write_flux_path_prediction_csv(
            step_dir / "flux_path_prediction.csv",
            flux_path.coords_norm,
            flux_path.tangents,
            flux_path.path_ids,
            path_velocity,
            target_velocity=flux_path_velocity,
        )
    if was_training:
        model.train()


@torch.no_grad()
def run_inference(
    model: nn.Module,
    data: SampleData,
    dim: int,
    turbulence_model: str,
    batch_size: int,
    workers: int,
    out_dir: Path,
    rho: float,
    c_mu: float,
    eps_floor: float,
) -> Path:
    device = next(model.parameters()).device
    loader = make_loader(data.xyz_norm, batch_size=batch_size, workers=workers, shuffle=False)
    model.eval()
    u_parts, v_parts, w_parts, p_parts = [], [], [], []
    k_parts, ep_parts, nu_t_parts = [], [], []
    for (coords,) in loader:
        coords = coords.to(device, non_blocking=True)
        u, v, w, p, k, ep, nu_t = flow_fields(model, coords, dim, turbulence_model, c_mu, eps_floor)
        u_parts.append(u.cpu().numpy())
        v_parts.append(v.cpu().numpy())
        w_parts.append(w.cpu().numpy())
        p_parts.append(p.cpu().numpy())
        if turbulence_model == "k-epsilon":
            assert k is not None and ep is not None and nu_t is not None
            k_parts.append(k.cpu().numpy())
            ep_parts.append(ep.cpu().numpy())
            nu_t_parts.append(nu_t.cpu().numpy())

    u = np.concatenate(u_parts, axis=0).reshape(-1).astype(np.float32)
    v = np.concatenate(v_parts, axis=0).reshape(-1).astype(np.float32)
    w = np.concatenate(w_parts, axis=0).reshape(-1).astype(np.float32)
    p = np.concatenate(p_parts, axis=0).reshape(-1).astype(np.float32)
    speed_uv = np.sqrt(u * u + v * v).astype(np.float32)
    speed_uvw = np.sqrt(u * u + v * v + w * w).astype(np.float32)
    dynamic_pressure = (0.5 * float(rho) * speed_uvw * speed_uvw).astype(np.float32)
    total_pressure = (p + dynamic_pressure).astype(np.float32)
    extra_fields = {"turbulence_model": np.asarray(turbulence_model, dtype="U16")}
    if turbulence_model == "k-epsilon":
        extra_fields.update(
            {
                "k": np.concatenate(k_parts, axis=0).reshape(-1).astype(np.float32),
                "epsilon": np.concatenate(ep_parts, axis=0).reshape(-1).astype(np.float32),
                "nu_t": np.concatenate(nu_t_parts, axis=0).reshape(-1).astype(np.float32),
            }
        )

    out_npz = out_dir / "npz_pinn_flow_prediction.npz"
    np.savez_compressed(
        out_npz,
        xyz_norm=data.xyz_norm,
        xyz_raw=data.xyz_raw,
        point_type=data.point_type.astype(np.int32),
        u=u,
        v=v,
        w=w,
        p=p,
        static_pressure=p,
        dynamic_pressure=dynamic_pressure,
        total_pressure=total_pressure,
        pressure=total_pressure,
        pressure_kind=np.asarray("total", dtype="U5"),
        speed_uv=speed_uv,
        speed_uvw=speed_uvw,
        normalization_min=data.normalization_min,
        normalization_range=data.normalization_range,
        inlet_center_norm=data.inlet_center_norm,
        outlet_center_norm=data.outlet_center_norm,
        inlet_dir=data.inlet_dir,
        outlet_dir=data.outlet_dir,
        **extra_fields,
    )
    print(f"[infer] wrote {out_npz} with total pressure as pressure", flush=True)
    write_prediction_summary(
        out_dir / "npz_pinn_prediction_summary.csv",
        data.point_type.astype(np.int32),
        {
            "speed_uvw": speed_uvw,
            "static_pressure": p,
            "dynamic_pressure": dynamic_pressure,
            "total_pressure": total_pressure,
        },
    )
    inlet = data.point_type == 3
    outlet = data.point_type == 4
    if np.any(inlet) and np.any(outlet):
        print(
            "[infer] pressure means "
            f"total inlet={float(total_pressure[inlet].mean()):.6g} "
            f"outlet={float(total_pressure[outlet].mean()):.6g} "
            f"static inlet={float(p[inlet].mean()):.6g} "
            f"outlet={float(p[outlet].mean()):.6g}",
            flush=True,
        )
    return out_npz


def plot_fields(pred_npz: Path, out_dir: Path, max_points: int) -> None:
    with np.load(pred_npz, allow_pickle=False) as data:
        xyz = np.asarray(data["xyz_raw"], dtype=np.float32)
        fields = {
            "u": np.asarray(data["u"], dtype=np.float32),
            "v": np.asarray(data["v"], dtype=np.float32),
            "speed_uvw": np.asarray(data["speed_uvw"] if "speed_uvw" in data else data["speed_uv"], dtype=np.float32),
            "static_pressure": np.asarray(data["static_pressure"] if "static_pressure" in data else data["p"], dtype=np.float32),
            "dynamic_pressure": np.asarray(data["dynamic_pressure"], dtype=np.float32),
            "total_pressure": np.asarray(data["total_pressure"] if "total_pressure" in data else data["pressure"], dtype=np.float32),
        }
        for key in ("k", "epsilon", "nu_t"):
            if key in data:
                fields[key] = np.asarray(data[key], dtype=np.float32)

    n = xyz.shape[0]
    if n > max_points:
        rng = np.random.default_rng(1234)
        idx = rng.choice(n, size=max_points, replace=False)
    else:
        idx = np.arange(n)
    xyz_p = xyz[idx]

    for name, values in fields.items():
        values_p = values[idx]
        png = out_dir / f"npz_pinn_{name}_scatter3d.png"
        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection="3d")
        sc = ax.scatter(xyz_p[:, 0], xyz_p[:, 1], xyz_p[:, 2], c=values_p, s=2.0, cmap="turbo", linewidths=0)
        ax.set_title(name)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_box_aspect(np.maximum(np.ptp(xyz_p, axis=0), 1.0e-6))
        fig.colorbar(sc, ax=ax, pad=0.08, shrink=0.75)
        fig.tight_layout()
        fig.savefig(png, dpi=220)
        plt.close(fig)
        print(f"[plot] wrote {png}", flush=True)

        if PLOTLY_OK:
            html = out_dir / f"npz_pinn_{name}_scatter3d.html"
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


def cfg_select(cfg, key: str, default):
    if cfg is None:
        return default
    return OmegaConf.select(cfg, key, default=default)


def arg_or_cfg(value, cfg, key: str, default):
    return cfg_select(cfg, key, default) if value is None else value


def load_checkpoint(path: Path, device: torch.device | str):
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=device, weights_only=False)


def checkpoint_architecture(ckpt: dict) -> tuple[int | None, int | None, int | None, int | None]:
    weights = [
        tensor
        for name, tensor in ckpt["model"].items()
        if name.startswith("net.") and name.endswith(".weight")
    ]
    if not weights:
        return None, None, None, None
    in_dim = int(weights[0].shape[1])
    hidden = int(weights[0].shape[0])
    layers = max(1, len(weights) - 1)
    out_dim = int(weights[-1].shape[0])
    return in_dim, hidden, layers, out_dim


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a deterministic steady incompressible Navier-Stokes PINN from generated STL sample NPZ points."
    )
    parser.add_argument("--npz", default=DEFAULT_NPZ, help="Input sample NPZ with surface_norm and inside_norm.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Optional YAML config to reuse hyperparameters.")
    parser.add_argument("--output-dir", default=None, help="Directory for checkpoints, loss CSV, predictions, and plots.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint to load for --eval-only. Defaults to output-dir/npz_pinn_flow_model.pt.")
    parser.add_argument("--eval-only", action="store_true", help="Load a checkpoint, run inference, and regenerate plots without training.")
    parser.add_argument("--dim", type=int, choices=[2, 3], default=None, help="Use 2D or 3D steady Navier-Stokes residual.")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--activation", default=None)
    parser.add_argument(
        "--turbulence-model",
        choices=["laminar", "k-epsilon"],
        default=None,
        help="Governing equation set. Defaults to k-epsilon RANS.",
    )
    parser.add_argument("--nu", type=float, default=None)
    parser.add_argument("--rho", type=float, default=None)
    parser.add_argument("--inlet-velocity", type=float, default=None)
    parser.add_argument(
        "--outlet-velocity",
        type=float,
        default=None,
        help="Optional target outlet speed along the inferred outward outlet direction. Defaults to inlet velocity.",
    )
    parser.add_argument(
        "--inlet-normal",
        default=None,
        help="Optional physical-space inlet velocity direction as 'x,y,z'. Overrides auto detection.",
    )
    parser.add_argument(
        "--inlet-direction-source",
        choices=["auto", "sidecar", "centerline", "interior"],
        default=None,
        help="How to choose inlet direction when --inlet-normal is not set.",
    )
    parser.add_argument("--outlet-pressure", type=float, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--interior-batch", type=int, default=None)
    parser.add_argument("--wall-batch", type=int, default=None)
    parser.add_argument("--inlet-batch", type=int, default=None)
    parser.add_argument("--outlet-batch", type=int, default=None)
    parser.add_argument("--inference-batch", type=int, default=None)
    parser.add_argument(
        "--inference-every",
        type=int,
        default=None,
        help="Run inference and save step-labeled plots every N training steps. Use 0 to disable.",
    )
    parser.add_argument("--port-radius-norm", type=float, default=None)
    parser.add_argument("--min-port-points", type=int, default=None)
    parser.add_argument("--interior-port-radius-norm", type=float, default=None)
    parser.add_argument("--interior-port-sample-weight", type=float, default=None)
    parser.add_argument("--print-every", type=int, default=None)
    parser.add_argument("--plot-max-points", type=int, default=None)
    parser.add_argument("--wall-weight", type=float, default=None)
    parser.add_argument("--inlet-weight", type=float, default=None)
    parser.add_argument("--outlet-weight", type=float, default=None)
    parser.add_argument("--outlet-velocity-weight", type=float, default=None)
    parser.add_argument("--flux-balance-weight", type=float, default=None)
    parser.add_argument("--flux-path-weight", type=float, default=None)
    parser.add_argument("--flux-path-stations", type=int, default=None)
    parser.add_argument("--flux-path-max-points", type=int, default=None)
    parser.add_argument("--flux-path-k", type=int, default=None)
    parser.add_argument("--flux-path-count", type=int, default=None)
    parser.add_argument("--flux-path-stl", default=None)
    parser.add_argument("--flux-path-wall-aware", action="store_true", default=None)
    parser.add_argument("--flux-path-wall-check-chunk-size", type=int, default=None)
    parser.add_argument("--flux-path-velocity-fraction", type=float, default=None)
    parser.add_argument("--flux-path-waypoint-x-quantile", type=float, default=None)
    parser.add_argument("--total-pressure-drop-weight", type=float, default=None)
    parser.add_argument("--total-pressure-drop-margin", type=float, default=None)
    parser.add_argument("--interior-speed-weight", type=float, default=None)
    parser.add_argument("--interior-speed-fraction", type=float, default=None)
    parser.add_argument("--continuity-weight", type=float, default=None)
    parser.add_argument("--momentum-weight", type=float, default=None)
    parser.add_argument("--k-equation-weight", type=float, default=None)
    parser.add_argument("--epsilon-equation-weight", type=float, default=None)
    parser.add_argument("--turbulence-inlet-weight", type=float, default=None)
    parser.add_argument("--turbulence-wall-weight", type=float, default=None)
    parser.add_argument("--pressure-anchor-weight", type=float, default=None)
    parser.add_argument("--pressure-anchor-value", type=float, default=None)
    parser.add_argument("--turbulence-intensity", type=float, default=None)
    parser.add_argument("--turbulence-length-scale", type=float, default=None)
    parser.add_argument("--c-mu", type=float, default=None)
    parser.add_argument("--sigma-k", type=float, default=None)
    parser.add_argument("--sigma-epsilon", type=float, default=None)
    parser.add_argument("--c-epsilon1", type=float, default=None)
    parser.add_argument("--c-epsilon2", type=float, default=None)
    parser.add_argument("--epsilon-floor", type=float, default=None)
    parser.add_argument("--scheduler-gamma", type=float, default=None)
    parser.add_argument(
        "--scheduler-step-every",
        type=int,
        default=None,
        help="Apply exponential LR decay every N optimizer steps instead of every step.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = OmegaConf.load(args.config) if args.config and Path(args.config).exists() else None

    out_dir = Path(
        args.output_dir
        or "/home/parsa/projects/physicsnemo-sym/outputs/train_pinn_from_npz_samples"
    ).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else out_dir / "npz_pinn_flow_model.pt"
    eval_ckpt = load_checkpoint(checkpoint_path, "cpu") if args.eval_only else None
    ckpt_dim, ckpt_hidden, ckpt_layers, ckpt_out_dim = (
        checkpoint_architecture(eval_ckpt) if eval_ckpt is not None else (None, None, None, None)
    )

    max_steps = int(arg_or_cfg(args.max_steps, cfg, "training.max_steps", 20000))
    print_every = int(arg_or_cfg(args.print_every, cfg, "training.print_stats_freq", 100))
    lr = float(arg_or_cfg(args.lr, cfg, "optimizer.lr", 1.0e-4))
    hidden = int(ckpt_hidden or arg_or_cfg(args.hidden, cfg, "arch.fully_connected.layer_size", 256))
    layers = int(ckpt_layers or arg_or_cfg(args.layers, cfg, "arch.fully_connected.nr_layers", 6))
    activation = str(arg_or_cfg(args.activation, cfg, "arch.fully_connected.activation_fn", "silu"))
    dim = (
        int(eval_ckpt.get("dim", eval_ckpt.get("args", {}).get("dim", ckpt_dim or 2)))
        if eval_ckpt is not None
        else int(arg_or_cfg(args.dim, cfg, "custom.dim", 2))
    )
    if eval_ckpt is not None:
        turbulence_model = str(eval_ckpt.get("turbulence_model", eval_ckpt.get("args", {}).get("turbulence_model", "")))
        if turbulence_model not in {"laminar", "k-epsilon"}:
            turbulence_model = "k-epsilon" if ckpt_out_dim == model_output_size(dim, "k-epsilon") else "laminar"
    else:
        turbulence_model = str(arg_or_cfg(args.turbulence_model, cfg, "custom.turbulence_model", "k-epsilon"))
    if turbulence_model not in {"laminar", "k-epsilon"}:
        raise ValueError("--turbulence-model must be one of: laminar, k-epsilon")
    nu = float(arg_or_cfg(args.nu, cfg, "custom.nu", 7.0e-5))
    rho = float(arg_or_cfg(args.rho, cfg, "custom.rho", 1.0))
    c_mu = float(arg_or_cfg(args.c_mu, cfg, "custom.c_mu", 0.09))
    sigma_k = float(arg_or_cfg(args.sigma_k, cfg, "custom.sigma_k", 1.0))
    sigma_epsilon = float(arg_or_cfg(args.sigma_epsilon, cfg, "custom.sigma_epsilon", 1.3))
    c_epsilon1 = float(arg_or_cfg(args.c_epsilon1, cfg, "custom.c_epsilon1", 1.44))
    c_epsilon2 = float(arg_or_cfg(args.c_epsilon2, cfg, "custom.c_epsilon2", 1.92))
    eps_floor = float(arg_or_cfg(args.epsilon_floor, cfg, "custom.epsilon_floor", 1.0e-8))
    inlet_velocity = float(arg_or_cfg(args.inlet_velocity, cfg, "custom.inlet_max_vel", 2.29))
    outlet_velocity = float(arg_or_cfg(args.outlet_velocity, cfg, "custom.outlet_max_vel", inlet_velocity))
    outlet_pressure = float(arg_or_cfg(args.outlet_pressure, cfg, "custom.outlet_p", 0.0))
    pressure_anchor_value = float(arg_or_cfg(args.pressure_anchor_value, cfg, "custom.pressure_anchor_value", 0.0))
    inlet_direction_source = str(
        arg_or_cfg(args.inlet_direction_source, cfg, "custom.inlet_direction_source", "auto")
    )
    inlet_normal_override = parse_vector3(
        args.inlet_normal if args.inlet_normal is not None else cfg_select(cfg, "custom.inlet_normal", None),
        "inlet_normal",
    )
    batch_interior = int(arg_or_cfg(args.interior_batch, cfg, "batch_size.interior", 2048))
    batch_wall = int(arg_or_cfg(args.wall_batch, cfg, "batch_size.wall", 2048))
    batch_inlet = int(arg_or_cfg(args.inlet_batch, cfg, "batch_size.inlet", 256))
    batch_outlet = int(arg_or_cfg(args.outlet_batch, cfg, "batch_size.outlet", 256))
    inference_batch = int(arg_or_cfg(args.inference_batch, cfg, "custom.inference.batch_size", 65536))
    inference_every = int(arg_or_cfg(args.inference_every, cfg, "custom.inference.every_steps", 0))
    plot_max_points = int(arg_or_cfg(args.plot_max_points, cfg, "custom.inference.max_plot_points", 50000))
    port_radius_norm = arg_or_cfg(args.port_radius_norm, cfg, "custom.port_radius_norm", None)
    min_port_points = int(arg_or_cfg(args.min_port_points, cfg, "custom.min_port_points", 256))
    interior_port_radius_norm = float(
        arg_or_cfg(args.interior_port_radius_norm, cfg, "custom.interior_port_radius_norm", 0.0)
    )
    interior_port_sample_weight = float(
        arg_or_cfg(args.interior_port_sample_weight, cfg, "custom.interior_port_sample_weight", 1.0)
    )
    total_pressure_drop_margin = float(
        arg_or_cfg(args.total_pressure_drop_margin, cfg, "custom.total_pressure_drop_margin", 0.0)
    )
    interior_speed_fraction = float(
        arg_or_cfg(args.interior_speed_fraction, cfg, "custom.interior_speed_fraction", 0.05)
    )
    flux_path_stations = int(arg_or_cfg(args.flux_path_stations, cfg, "custom.flux_path_stations", 0))
    flux_path_max_points = int(arg_or_cfg(args.flux_path_max_points, cfg, "custom.flux_path_max_points", 20000))
    flux_path_k = int(arg_or_cfg(args.flux_path_k, cfg, "custom.flux_path_k", 16))
    flux_path_count = int(arg_or_cfg(args.flux_path_count, cfg, "custom.flux_path_count", 3))
    flux_path_wall_aware = bool(arg_or_cfg(args.flux_path_wall_aware, cfg, "custom.flux_path_wall_aware", False))
    flux_path_wall_check_chunk_size = int(
        arg_or_cfg(args.flux_path_wall_check_chunk_size, cfg, "custom.flux_path_wall_check_chunk_size", 200000)
    )
    flux_path_stl = arg_or_cfg(args.flux_path_stl, cfg, "custom.flux_path_stl", None)
    flux_path_velocity_fraction = float(
        arg_or_cfg(args.flux_path_velocity_fraction, cfg, "custom.flux_path_velocity_fraction", 0.25)
    )
    flux_path_waypoint_x_quantile = float(
        arg_or_cfg(args.flux_path_waypoint_x_quantile, cfg, "custom.flux_path_waypoint_x_quantile", 0.95)
    )
    turbulence_intensity = float(
        arg_or_cfg(args.turbulence_intensity, cfg, "custom.turbulence_intensity", 0.05)
    )
    turbulence_length_scale_arg = arg_or_cfg(args.turbulence_length_scale, cfg, "custom.turbulence_length_scale", None)

    weights = {
        "wall": float(arg_or_cfg(args.wall_weight, cfg, "custom.wall_weight", 20.0)),
        "inlet": float(arg_or_cfg(args.inlet_weight, cfg, "custom.inlet_weight", 100.0)),
        "outlet": float(arg_or_cfg(args.outlet_weight, cfg, "custom.outlet_weight", 1.0)),
        "outlet_velocity": float(arg_or_cfg(args.outlet_velocity_weight, cfg, "custom.outlet_velocity_weight", 0.0)),
        "flux_balance": float(arg_or_cfg(args.flux_balance_weight, cfg, "custom.flux_balance_weight", 0.0)),
        "flux_path": float(arg_or_cfg(args.flux_path_weight, cfg, "custom.flux_path_weight", 0.0)),
        "total_pressure_drop": float(
            arg_or_cfg(args.total_pressure_drop_weight, cfg, "custom.total_pressure_drop_weight", 0.0)
        ),
        "interior_speed": float(arg_or_cfg(args.interior_speed_weight, cfg, "custom.interior_speed_weight", 0.0)),
        "continuity": float(arg_or_cfg(args.continuity_weight, cfg, "custom.continuity_weight", 1.0)),
        "momentum": float(arg_or_cfg(args.momentum_weight, cfg, "custom.momentum_weight", 1.0)),
        "k_equation": float(arg_or_cfg(args.k_equation_weight, cfg, "custom.k_equation_weight", 1.0)),
        "epsilon_equation": float(arg_or_cfg(args.epsilon_equation_weight, cfg, "custom.epsilon_equation_weight", 0.1)),
        "turbulence_inlet": float(arg_or_cfg(args.turbulence_inlet_weight, cfg, "custom.turbulence_inlet_weight", 10.0)),
        "turbulence_wall": float(arg_or_cfg(args.turbulence_wall_weight, cfg, "custom.turbulence_wall_weight", 1.0)),
        "pressure_anchor": float(arg_or_cfg(args.pressure_anchor_weight, cfg, "custom.pressure_anchor_weight", 0.001)),
    }

    data = load_npz_samples(
        args.npz,
        port_radius_norm=port_radius_norm,
        min_port_points=min_port_points,
        dim=dim,
        inlet_normal_override=inlet_normal_override,
        inlet_direction_source=inlet_direction_source,
    )

    masks = {
        "wall": data.point_type == 1,
        "inside": data.point_type == 2,
        "inlet": data.point_type == 3,
        "outlet": data.point_type == 4,
    }
    workers = max(0, int(args.workers))
    wall_loader = repeat_loader(make_loader(data.xyz_norm[masks["wall"]], batch_wall, workers))
    interior_points = data.xyz_norm[masks["inside"]]
    interior_points_raw = data.xyz_raw[masks["inside"]]
    interior_weights = interior_port_weights(
        interior_points,
        data,
        dim,
        radius_norm=interior_port_radius_norm,
        port_weight=interior_port_sample_weight,
    )
    interior_loader = repeat_loader(make_weighted_loader(interior_points, interior_weights, batch_interior, workers))
    inlet_loader = repeat_loader(make_loader(data.xyz_norm[masks["inlet"]], batch_inlet, workers))
    outlet_loader = repeat_loader(make_loader(data.xyz_norm[masks["outlet"]], batch_outlet, workers))
    flux_path = FluxPathData(
        coords_norm=np.zeros((0, dim), dtype=np.float32),
        tangents=np.zeros((0, dim), dtype=np.float32),
        path_norm=np.zeros((0, dim), dtype=np.float32),
        path_ids=np.zeros((0,), dtype=np.int32),
    )
    if weights["flux_path"] > 0.0 and flux_path_stations > 0:
        wall_mesh = None
        if flux_path_wall_aware:
            stl_path = resolve_flux_path_stl(args.npz, flux_path_stl)
            if stl_path is None:
                raise RuntimeError("Set custom.flux_path_stl or provide a sample JSON with stl_path for wall-aware paths.")
            wall_mesh = load_mesh(str(stl_path))
            print(f"[flux_path] using wall-aware STL {stl_path}", flush=True)
        flux_path = build_flux_path(
            interior_points,
            interior_points_raw,
            data,
            dim,
            station_count=flux_path_stations,
            max_points=flux_path_max_points,
            k=flux_path_k,
            waypoint_x_quantile=flux_path_waypoint_x_quantile,
            path_count=flux_path_count,
            wall_mesh=wall_mesh,
            wall_check_chunk_size=flux_path_wall_check_chunk_size,
        )
        write_flux_path_csv(out_dir / "flux_path_stations.csv", flux_path.coords_norm, flux_path.tangents, flux_path.path_ids)
    positive_lengths = data.normalization_range[:dim][data.normalization_range[:dim] > 1.0e-12]
    default_length_scale = 0.07 * float(np.min(positive_lengths)) if positive_lengths.size else 0.01
    turbulence_length_scale = (
        float(turbulence_length_scale_arg) if turbulence_length_scale_arg is not None else default_length_scale
    )
    inlet_k_value = 1.5 * (inlet_velocity * turbulence_intensity) ** 2
    inlet_epsilon_value = (c_mu**0.75) * (max(inlet_k_value, eps_floor) ** 1.5) / max(turbulence_length_scale, 1.0e-12)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP(
        in_dim=dim,
        out_dim=model_output_size(dim, turbulence_model),
        hidden=hidden,
        layers=layers,
        activation=activation,
    ).to(device)
    if eval_ckpt is not None:
        model.load_state_dict(eval_ckpt["model"])
        print(f"[eval] loaded checkpoint {checkpoint_path}", flush=True)
        pred_npz = run_inference(
            model,
            data,
            dim,
            turbulence_model,
            inference_batch,
            workers,
            out_dir,
            rho=rho,
            c_mu=c_mu,
            eps_floor=eps_floor,
        )
        plot_fields(pred_npz, out_dir, plot_max_points)
        return
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler_gamma = float(arg_or_cfg(args.scheduler_gamma, cfg, "scheduler.gamma", 1.0))
    scheduler_step_every = int(
        arg_or_cfg(args.scheduler_step_every, cfg, "scheduler.step_every", 100)
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer,
        gamma=scheduler_gamma,
    )
    inv_range = torch.tensor(1.0 / np.maximum(data.normalization_range, 1.0e-12), dtype=torch.float32, device=device)
    inlet_dir_active = unit(data.inlet_dir[:dim])
    outlet_dir_active = unit(data.outlet_dir[:dim])
    inlet_target = torch.tensor(inlet_dir_active * inlet_velocity, dtype=torch.float32, device=device).view(1, -1)
    outlet_target = torch.tensor(outlet_dir_active * outlet_velocity, dtype=torch.float32, device=device).view(1, -1)
    inlet_dir_tensor = torch.tensor(inlet_dir_active, dtype=torch.float32, device=device).view(1, -1)
    outlet_dir_tensor = torch.tensor(outlet_dir_active, dtype=torch.float32, device=device).view(1, -1)
    inlet_center_tensor = torch.tensor(data.inlet_center_norm[:dim], dtype=torch.float32, device=device).view(1, -1)
    outlet_center_tensor = torch.tensor(data.outlet_center_norm[:dim], dtype=torch.float32, device=device).view(1, -1)
    interior_speed_floor = float(max(0.0, interior_speed_fraction) * inlet_velocity)
    interior_speed_radius = float(interior_port_radius_norm) if interior_port_radius_norm > 0.0 else float(port_radius_norm or 0.0)
    flux_path_coords = torch.from_numpy(flux_path.coords_norm.astype(np.float32)).to(device)
    flux_path_tangents = torch.from_numpy(flux_path.tangents.astype(np.float32)).to(device)
    flux_path_velocity = float(max(0.0, flux_path_velocity_fraction) * inlet_velocity)
    inlet_k_target = torch.tensor(inlet_k_value, dtype=torch.float32, device=device)
    inlet_epsilon_target = torch.tensor(inlet_epsilon_value, dtype=torch.float32, device=device)

    anchor = torch.from_numpy(data.xyz_norm[masks["inside"]][[0]].astype(np.float32)).to(device)
    history: list[dict[str, float]] = []
    t0 = time.time()
    print(
        "[train] "
        f"steps={max_steps} dim={dim} turbulence_model={turbulence_model} device={device} workers={workers} lr={lr} "
        f"nu={nu} rho={rho} inlet_velocity={inlet_velocity} outlet_velocity={outlet_velocity} "
        f"inlet_k={inlet_k_value:.4e} inlet_epsilon={inlet_epsilon_value:.4e} "
        f"scheduler_gamma={scheduler_gamma} scheduler_step_every={scheduler_step_every}",
        flush=True,
    )

    for step in range(1, max_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        interior = next(interior_loader)[0].to(device, non_blocking=True)
        wall = next(wall_loader)[0].to(device, non_blocking=True)
        inlet = next(inlet_loader)[0].to(device, non_blocking=True)
        outlet = next(outlet_loader)[0].to(device, non_blocking=True)

        pde_terms, pde_parts = physics_residual(
            model,
            interior,
            dim,
            inv_range,
            nu=nu,
            rho=rho,
            turbulence_model=turbulence_model,
            c_mu=c_mu,
            sigma_k=sigma_k,
            sigma_epsilon=sigma_epsilon,
            c_epsilon1=c_epsilon1,
            c_epsilon2=c_epsilon2,
            eps_floor=eps_floor,
        )
        u_w, v_w, w_w, _, k_w, _, _ = flow_fields(model, wall, dim, turbulence_model, c_mu, eps_floor)
        wall_loss = torch.mean(u_w.square() + v_w.square() + w_w.square())
        turbulence_wall_loss = torch.zeros((), dtype=torch.float32, device=device)
        if turbulence_model == "k-epsilon":
            assert k_w is not None
            turbulence_wall_loss = torch.mean(k_w.square())

        u_i, v_i, w_i, p_i, k_i, ep_i, _ = flow_fields(model, inlet, dim, turbulence_model, c_mu, eps_floor)
        inlet_pred = torch.cat([u_i, v_i] if dim == 2 else [u_i, v_i, w_i], dim=1)
        inlet_loss = torch.mean((inlet_pred - inlet_target) ** 2)
        turbulence_inlet_loss = torch.zeros((), dtype=torch.float32, device=device)
        if turbulence_model == "k-epsilon":
            assert k_i is not None and ep_i is not None
            turbulence_inlet_loss = torch.mean((k_i - inlet_k_target) ** 2) + torch.mean(
                (ep_i - inlet_epsilon_target) ** 2
            )

        u_o, v_o, w_o, p_o, _, _, _ = flow_fields(model, outlet, dim, turbulence_model, c_mu, eps_floor)
        outlet_loss = mse_to_value(p_o, outlet_pressure)
        outlet_pred = torch.cat([u_o, v_o] if dim == 2 else [u_o, v_o, w_o], dim=1)
        outlet_velocity_loss = torch.mean((outlet_pred - outlet_target) ** 2)
        inlet_flux = torch.mean(torch.sum(inlet_pred * inlet_dir_tensor, dim=1, keepdim=True))
        outlet_flux = torch.mean(torch.sum(outlet_pred * outlet_dir_tensor, dim=1, keepdim=True))
        flux_balance_loss = (inlet_flux - outlet_flux).square()
        inlet_total_pressure = p_o.new_tensor(0.0)
        outlet_total_pressure = p_o.new_tensor(0.0)
        total_pressure_drop_loss = p_o.new_tensor(0.0)
        if weights["total_pressure_drop"] > 0.0:
            inlet_speed2 = torch.sum(inlet_pred.square(), dim=1, keepdim=True)
            outlet_speed2 = torch.sum(outlet_pred.square(), dim=1, keepdim=True)
            inlet_total_pressure = torch.mean(p_i + 0.5 * float(rho) * inlet_speed2)
            outlet_total_pressure = torch.mean(p_o + 0.5 * float(rho) * outlet_speed2)
            total_pressure_drop_loss = F.relu(
                outlet_total_pressure - inlet_total_pressure + float(total_pressure_drop_margin)
            ).square()

        interior_speed_loss = p_o.new_tensor(0.0)
        interior_speed_mean = p_o.new_tensor(0.0)
        if weights["interior_speed"] > 0.0 and interior_speed_floor > 0.0:
            u_f, v_f, w_f, _, _, _, _ = flow_fields(model, interior, dim, turbulence_model, c_mu, eps_floor)
            interior_vec = torch.cat([u_f, v_f] if dim == 2 else [u_f, v_f, w_f], dim=1)
            interior_speed = torch.linalg.norm(interior_vec, dim=1, keepdim=True)
            if interior_speed_radius > 0.0:
                dist_in = torch.linalg.norm(interior[:, :dim] - inlet_center_tensor, dim=1, keepdim=True)
                dist_out = torch.linalg.norm(interior[:, :dim] - outlet_center_tensor, dim=1, keepdim=True)
                speed_mask = (dist_in > interior_speed_radius) & (dist_out > interior_speed_radius)
            else:
                speed_mask = torch.ones_like(interior_speed, dtype=torch.bool)
            if torch.any(speed_mask):
                interior_speed_far = interior_speed[speed_mask]
                interior_speed_mean = torch.mean(interior_speed_far)
                interior_speed_loss = torch.mean(F.relu(float(interior_speed_floor) - interior_speed_far).square())

        flux_path_loss = p_o.new_tensor(0.0)
        flux_path_mean = p_o.new_tensor(0.0)
        if weights["flux_path"] > 0.0 and flux_path_coords.shape[0] > 0 and flux_path_velocity > 0.0:
            u_fp, v_fp, w_fp, _, _, _, _ = flow_fields(model, flux_path_coords, dim, turbulence_model, c_mu, eps_floor)
            flux_path_vec = torch.cat([u_fp, v_fp] if dim == 2 else [u_fp, v_fp, w_fp], dim=1)
            path_velocity = torch.sum(flux_path_vec * flux_path_tangents, dim=1, keepdim=True)
            flux_path_mean = torch.mean(path_velocity)
            flux_path_loss = torch.mean(F.relu(float(flux_path_velocity) - path_velocity).square())

        _, _, _, p_a, _, _, _ = flow_fields(model, anchor, dim, turbulence_model, c_mu, eps_floor)
        anchor_loss = mse_to_value(p_a, pressure_anchor_value)

        loss = weights["continuity"] * pde_terms["continuity"]
        loss = loss + weights["momentum"] * sum(v for k, v in pde_terms.items() if k.startswith("momentum_"))
        if turbulence_model == "k-epsilon":
            loss = loss + weights["k_equation"] * pde_terms["k_equation"]
            loss = loss + weights["epsilon_equation"] * pde_terms["epsilon_equation"]
        loss = loss + weights["wall"] * wall_loss
        loss = loss + weights["inlet"] * inlet_loss
        loss = loss + weights["outlet"] * outlet_loss
        loss = loss + weights["outlet_velocity"] * outlet_velocity_loss
        loss = loss + weights["flux_balance"] * flux_balance_loss
        loss = loss + weights["flux_path"] * flux_path_loss
        loss = loss + weights["total_pressure_drop"] * total_pressure_drop_loss
        loss = loss + weights["interior_speed"] * interior_speed_loss
        loss = loss + weights["turbulence_inlet"] * turbulence_inlet_loss
        loss = loss + weights["turbulence_wall"] * turbulence_wall_loss
        loss = loss + weights["pressure_anchor"] * anchor_loss
        loss.backward()
        optimizer.step()
        if scheduler_step_every > 0 and step % scheduler_step_every == 0:
            scheduler.step()

        if step == 1 or step % print_every == 0 or step == max_steps:
            row = {
                "step": float(step),
                "loss": float(loss.detach().cpu()),
                "wall": float(wall_loss.detach().cpu()),
                "inlet": float(inlet_loss.detach().cpu()),
                "outlet": float(outlet_loss.detach().cpu()),
                "outlet_velocity": float(outlet_velocity_loss.detach().cpu()),
                "flux_balance": float(flux_balance_loss.detach().cpu()),
                "flux_path": float(flux_path_loss.detach().cpu()),
                "flux_path_mean": float(flux_path_mean.detach().cpu()),
                "total_pressure_drop": float(total_pressure_drop_loss.detach().cpu()),
                "inlet_total_pressure": float(inlet_total_pressure.detach().cpu()),
                "outlet_total_pressure": float(outlet_total_pressure.detach().cpu()),
                "interior_speed": float(interior_speed_loss.detach().cpu()),
                "interior_speed_mean": float(interior_speed_mean.detach().cpu()),
                "turbulence_inlet": float(turbulence_inlet_loss.detach().cpu()),
                "turbulence_wall": float(turbulence_wall_loss.detach().cpu()),
                "inlet_flux": float(inlet_flux.detach().cpu()),
                "outlet_flux": float(outlet_flux.detach().cpu()),
                "pressure_anchor": float(anchor_loss.detach().cpu()),
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_s": float(time.time() - t0),
            }
            row.update(pde_parts)
            history.append(row)
            print(
                "[train] "
                f"step={step} loss={row['loss']:.4e} cont={row['continuity']:.3e} "
                f"wall={row['wall']:.3e} inlet={row['inlet']:.3e} outlet_p={row['outlet']:.3e} "
                f"outlet_u={row['outlet_velocity']:.3e} flux={row['flux_balance']:.3e} "
                f"path={row['flux_path_mean']:.3e} "
                f"tp_drop={row['total_pressure_drop']:.3e} int_u={row['interior_speed_mean']:.3e} "
                f"k={row.get('k_equation', 0.0):.3e} ep={row.get('epsilon_equation', 0.0):.3e}",
                flush=True,
            )
        if inference_every > 0 and step % inference_every == 0 and step != max_steps:
            print(f"[infer] running step inference at step={step}", flush=True)
            run_step_inference(
                model,
                data,
                dim,
                turbulence_model,
                inference_batch,
                workers,
                out_dir,
                step,
                rho=rho,
                c_mu=c_mu,
                eps_floor=eps_floor,
                plot_max_points=plot_max_points,
                flux_path=flux_path,
                flux_path_velocity=flux_path_velocity,
            )

    ckpt = out_dir / "npz_pinn_flow_model.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "args": vars(args),
            "normalization_min": data.normalization_min,
            "normalization_range": data.normalization_range,
            "dim": dim,
            "turbulence_model": turbulence_model,
        },
        ckpt,
    )
    print(f"[train] wrote checkpoint {ckpt}", flush=True)
    write_loss_csv(out_dir / "npz_pinn_loss_history.csv", history)
    pred_npz = run_inference(
        model,
        data,
        dim,
        turbulence_model,
        inference_batch,
        workers,
        out_dir,
        rho=rho,
        c_mu=c_mu,
        eps_floor=eps_floor,
    )
    plot_fields(pred_npz, out_dir, plot_max_points)


if __name__ == "__main__":
    main()
