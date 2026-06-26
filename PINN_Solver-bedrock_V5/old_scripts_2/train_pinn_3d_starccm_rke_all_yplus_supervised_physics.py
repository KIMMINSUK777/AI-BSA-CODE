#!/usr/bin/env python3
"""
STAR-CCM-informed deterministic 3D PINN for CASE4.

Inputs are x/y/z. Supervised labels are the exported STAR-CCM+ velocity and
pressure fields, while k, epsilon, temperature, turbulent viscosity, and
effective viscosity are learned as latent physics fields. The residual mirrors
the available CASE4 .sim metadata as closely as possible without a STAR-CCM+
API export: steady segregated RANS flow, realizable two-layer k-epsilon
constants, all-y+ wall-treatment constants, and LLC-10 coolant property
polynomials.
"""

from __future__ import annotations

import argparse
import csv
import glob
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
from scipy.spatial import cKDTree
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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

try:
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    VTK_OK = True
except Exception:
    vtk = None
    vtk_to_numpy = None
    VTK_OK = False


DEFAULT_CASE = "/home/parsa/projects/physicsnemo-sym/data/starccm-results/CASE4_4p3T__Study_Data_P_V.case"
DEFAULT_CONFIG = "/home/parsa/projects/physicsnemo-sym/conf/config_3d_starccm_rke_all_yplus_supervised_physics.yaml"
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
OUTPUT_NAMES = ["u", "v", "w", "p", "k", "epsilon", "temperature"]


@dataclass
class StarCCMLabels:
    xyz_raw: np.ndarray
    xyz_norm: np.ndarray
    y_raw: np.ndarray
    y_norm: np.ndarray
    label_mean: np.ndarray
    label_scale: np.ndarray
    normalization_min: np.ndarray
    normalization_range: np.ndarray
    geometry_bounds: np.ndarray
    block_name: str
    feature_mean: np.ndarray | None = None
    feature_scale: np.ndarray | None = None
    feature_names: list[str] | None = None
    source_id: np.ndarray | None = None
    label_mask: np.ndarray | None = None


@dataclass(frozen=True)
class StarCCMPhysicsConfig:
    starccm_version: str = "2402.0001 / 19.02.013"
    physics_continuum: str = "02.Coolant(LLC-10) - Steady"
    region_name: str = "0.coolant (LLC-10)"
    turbulence_model: str = "RkeTwoLayerTurbModel"
    wall_treatment: str = "KeTwoLayerAllYplusWallTreatment"
    inlet_temperature_k: float = 298.15
    inlet_mass_flow_lpm: float = 25.0
    density_slope: float = -0.00060
    density_offset: float = 1.25489
    viscosity_a: float = 8.33257e-7
    viscosity_b: float = -5.82114722e-4
    viscosity_c: float = 0.103031682628
    pr_a: float = -3.653e-7
    pr_b: float = 1.1588e-4
    pr_c: float = -1.864e-2
    pr_d: float = 1.8308
    turbulent_prandtl: float = 0.9
    c_mu: float = 0.09
    c1e: float = 1.44
    c2e: float = 1.90
    c4e: float = 0.0
    sigma_k: float = 1.0
    sigma_e: float = 1.2
    tke_floor: float = 1.0e-10
    tdr_floor: float = 1.0e-10
    reynolds_star: float = 60.0
    delta_reynolds_star: float = 10.0
    kappa: float = 0.42
    wall_function_e: float = 9.0
    iterative_ustar: bool = False
    yap_correction: bool = False
    realizability_option: int = 1
    two_layer_option: int = 1
    max_turbulent_viscosity_ratio: float = 1.0e5
    turbulent_viscosity_ratio_reference: float = 10.0
    turbulence_intensity_reference: float = 0.05
    latent_tke_scale: float = 0.0
    latent_tdr_scale: float = 0.0
    latent_temperature_scale_k: float = 20.0
    use_variable_density_continuity: bool = True
    use_symmetric_viscous_stress: bool = True

    def reference_density(self) -> float:
        return (self.density_slope * self.inlet_temperature_k + self.density_offset) * 1000.0

    def reference_viscosity(self) -> float:
        t = self.inlet_temperature_k
        return self.viscosity_a * t * t + self.viscosity_b * t + self.viscosity_c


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
        modules: list[nn.Module] = [nn.Linear(in_dim, hidden), act_cls()]
        for _ in range(max(0, layers - 1)):
            modules.extend([nn.Linear(hidden, hidden), act_cls()])
        modules.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*modules)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FourierFeatureMLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden: int,
        layers: int,
        activation: str,
        num_frequencies: int,
        max_frequency: float,
        include_input: bool = True,
    ) -> None:
        super().__init__()
        self.include_input = bool(include_input)
        self.num_frequencies = max(0, int(num_frequencies))
        if self.num_frequencies > 0:
            frequencies = torch.logspace(0.0, np.log10(float(max_frequency)), self.num_frequencies)
        else:
            frequencies = torch.empty(0)
        self.register_buffer("frequencies", frequencies.float())
        encoded_dim = (in_dim if self.include_input else 0) + 2 * in_dim * self.num_frequencies
        self.mlp = MLP(encoded_dim, out_dim, hidden=hidden, layers=layers, activation=activation)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        parts = [x] if self.include_input else []
        if self.num_frequencies > 0:
            xb = x.unsqueeze(-1) * self.frequencies.view(1, 1, -1) * (2.0 * np.pi)
            parts.extend([torch.sin(xb).flatten(1), torch.cos(xb).flatten(1)])
        return torch.cat(parts, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.encode(x))


def cfg_select(cfg, key: str, default):
    if cfg is None:
        return default
    return OmegaConf.select(cfg, key, default=default)


def arg_or_cfg(value, cfg, key: str, default):
    return cfg_select(cfg, key, default) if value is None else value


def load_starccm_physics_config(cfg) -> StarCCMPhysicsConfig:
    kwargs = {}
    for field_name in StarCCMPhysicsConfig.__dataclass_fields__:
        kwargs[field_name] = cfg_select(
            cfg,
            f"custom.starccm_physics.{field_name}",
            getattr(StarCCMPhysicsConfig(), field_name),
        )
    return StarCCMPhysicsConfig(**kwargs)


def make_loader(*arrays: np.ndarray, batch_size: int, workers: int, shuffle: bool = True) -> DataLoader:
    tensors = [torch.from_numpy(np.asarray(arr, dtype=np.float32)) for arr in arrays]
    n = int(tensors[0].shape[0])
    return DataLoader(
        TensorDataset(*tensors),
        batch_size=min(int(batch_size), n),
        shuffle=shuffle,
        num_workers=max(0, int(workers)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(workers) > 0,
        drop_last=False,
    )


def repeat_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def get_block_name(multiblock, block_id: int) -> str:
    meta = multiblock.GetMetaData(block_id)
    if meta is not None and meta.Has(vtk.vtkCompositeDataSet.NAME()):
        return str(meta.Get(vtk.vtkCompositeDataSet.NAME()))
    return f"block_{block_id}"


def read_starccm_block_bounds(case_file: Path, block_id: int) -> tuple[np.ndarray, str]:
    if not VTK_OK:
        raise RuntimeError("VTK is required to read the StarCCM EnSight case file.")
    reader = vtk.vtkEnSightGoldBinaryReader()
    reader.SetCaseFileName(str(case_file))
    reader.Update()
    output = reader.GetOutput()
    if block_id < 0 or block_id >= output.GetNumberOfBlocks():
        raise ValueError(f"block_id={block_id} outside available range 0..{output.GetNumberOfBlocks() - 1}")
    block = output.GetBlock(block_id)
    if block is None:
        raise RuntimeError(f"VTK returned an empty block for block_id={block_id}")
    bounds = np.asarray(block.GetBounds(), dtype=np.float32)
    name = get_block_name(output, block_id)
    return bounds, name


def bounds_mask(xyz: np.ndarray, bounds: np.ndarray, tolerance: float) -> np.ndarray:
    tol = float(tolerance)
    lo = np.asarray([bounds[0], bounds[2], bounds[4]], dtype=np.float32) - tol
    hi = np.asarray([bounds[1], bounds[3], bounds[5]], dtype=np.float32) + tol
    return ((xyz >= lo.reshape(1, 3)) & (xyz <= hi.reshape(1, 3))).all(axis=1)


def read_starccm_case_with_vtk(case_file: Path, block_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if not VTK_OK:
        raise RuntimeError("VTK is required to read the StarCCM EnSight case file.")
    if not case_file.exists():
        raise FileNotFoundError(f"StarCCM case file not found: {case_file}")

    reader = vtk.vtkEnSightGoldBinaryReader()
    reader.SetCaseFileName(str(case_file))
    reader.ReadAllVariablesOn()
    reader.Update()
    output = reader.GetOutput()
    if block_id < 0 or block_id >= output.GetNumberOfBlocks():
        raise ValueError(f"block_id={block_id} outside available range 0..{output.GetNumberOfBlocks() - 1}")
    block = output.GetBlock(block_id)
    if block is None:
        raise RuntimeError(f"VTK returned an empty block for block_id={block_id}")

    bounds = np.asarray(block.GetBounds(), dtype=np.float32)
    centers = vtk.vtkCellCenters()
    centers.SetInputData(block)
    centers.VertexCellsOff()
    centers.Update()
    center_output = centers.GetOutput()
    xyz = vtk_to_numpy(center_output.GetPoints().GetData()).astype(np.float32, copy=True)

    cell_data = block.GetCellData()
    pressure = vtk_to_numpy(cell_data.GetArray("Pressure")).astype(np.float32, copy=True).reshape(-1, 1)
    velocity = vtk_to_numpy(cell_data.GetArray("Velocity")).astype(np.float32, copy=True)
    if velocity.ndim != 2 or velocity.shape[1] != 3:
        velocity = velocity.reshape(-1, 3)
    labels = np.concatenate([velocity, pressure], axis=1).astype(np.float32)
    name = get_block_name(output, block_id)
    print(
        "[starccm] "
        f"block={block_id} name={name!r} points={block.GetNumberOfPoints()} cells={block.GetNumberOfCells()} "
        f"labels={labels.shape}",
        flush=True,
    )
    return xyz, labels, bounds, name


def load_starccm_labels(
    case_file: str,
    cache_npz: str | None,
    block_id: int,
    max_points: int,
    seed: int,
    rebuild_cache: bool,
    geometry_filter_tolerance: float,
) -> StarCCMLabels:
    case_path = Path(case_file).expanduser().resolve()
    cache_path = Path(cache_npz).expanduser().resolve() if cache_npz else None
    if cache_path is not None and cache_path.exists() and not rebuild_cache:
        print(f"[starccm] loading cached labels {cache_path}", flush=True)
        with np.load(cache_path, allow_pickle=False) as data:
            xyz_raw = np.asarray(data["xyz_raw"], dtype=np.float32)
            y_raw = np.asarray(data["y_raw"], dtype=np.float32)
            block_name = str(data["block_name"])
            if "geometry_bounds" in data:
                geometry_bounds = np.asarray(data["geometry_bounds"], dtype=np.float32)
            else:
                geometry_bounds, block_name = read_starccm_block_bounds(case_path, block_id=block_id)
    else:
        xyz_raw, y_raw, geometry_bounds, block_name = read_starccm_case_with_vtk(case_path, block_id=block_id)
        finite = np.isfinite(xyz_raw).all(axis=1) & np.isfinite(y_raw).all(axis=1)
        finite &= np.abs(y_raw[:, 3]) < 1.0e7
        finite &= np.linalg.norm(y_raw[:, :3], axis=1) < 1.0e3
        xyz_raw = xyz_raw[finite]
        y_raw = y_raw[finite]
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_path,
                xyz_raw=xyz_raw,
                y_raw=y_raw,
                geometry_bounds=geometry_bounds,
                block_name=np.asarray(block_name),
            )
            print(f"[starccm] wrote cache {cache_path}", flush=True)

    before_bounds = int(xyz_raw.shape[0])
    inside_bounds = bounds_mask(xyz_raw, geometry_bounds, geometry_filter_tolerance)
    if not np.all(inside_bounds):
        xyz_raw = xyz_raw[inside_bounds]
        y_raw = y_raw[inside_bounds]
        print(
            "[starccm][filter] "
            f"removed {before_bounds - int(xyz_raw.shape[0])} cell centers outside true geometry bounds "
            f"bounds={geometry_bounds.tolist()} tolerance={float(geometry_filter_tolerance):.6g}",
            flush=True,
        )

    if max_points > 0 and xyz_raw.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(xyz_raw.shape[0], size=int(max_points), replace=False)
        xyz_raw = xyz_raw[idx]
        y_raw = y_raw[idx]
        print(f"[starccm] sampled {max_points} labeled cells from cache/full block", flush=True)

    norm_min = xyz_raw.min(axis=0).astype(np.float32)
    norm_range = np.maximum(xyz_raw.max(axis=0) - norm_min, 1.0e-12).astype(np.float32)
    xyz_norm = ((xyz_raw - norm_min) / norm_range).astype(np.float32)

    label_mean = y_raw.mean(axis=0).astype(np.float32)
    label_scale = y_raw.std(axis=0).astype(np.float32)
    label_scale = np.maximum(label_scale, np.asarray([0.25, 0.25, 0.05, 1000.0], dtype=np.float32))
    y_norm = ((y_raw - label_mean) / label_scale).astype(np.float32)

    speed = np.linalg.norm(y_raw[:, :3], axis=1)
    print(
        "[starccm] stats "
        f"n={xyz_raw.shape[0]} p_mean={float(y_raw[:,3].mean()):.6g} p_min={float(y_raw[:,3].min()):.6g} "
        f"p_max={float(y_raw[:,3].max()):.6g} speed_mean={float(speed.mean()):.6g} "
        f"speed_p95={float(np.percentile(speed, 95)):.6g}",
        flush=True,
    )
    return StarCCMLabels(
        xyz_raw=xyz_raw,
        xyz_norm=xyz_norm,
        y_raw=y_raw,
        y_norm=y_norm,
        label_mean=label_mean,
        label_scale=label_scale,
        normalization_min=norm_min,
        normalization_range=norm_range,
        geometry_bounds=geometry_bounds,
        block_name=block_name,
        label_mask=np.ones((xyz_raw.shape[0],), dtype=bool),
    )


def expand_unified_data_paths(unified_paths: list[str]) -> list[Path]:
    """Resolve NPZ inputs, directories, globs, or local-chart manifest JSON files."""
    paths: list[Path] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        resolved = path.expanduser().resolve()
        key = str(resolved)
        if key not in seen:
            paths.append(resolved)
            seen.add(key)

    for raw in unified_paths:
        text = str(raw).strip()
        if not text:
            continue
        if any(char in text for char in "*?[]"):
            for match in sorted(glob.glob(text)):
                candidate = Path(match)
                if candidate.suffix.lower() == ".npz":
                    add(candidate)
            continue

        path = Path(text).expanduser()
        if path.is_dir():
            manifest = path / "local_chart_enriched_manifest.json"
            if manifest.exists():
                with manifest.open("r", encoding="utf-8") as file:
                    data = json.load(file)
                for item in data.get("outputs", []):
                    add(Path(item))
            else:
                for item in sorted(path.glob("*.npz")):
                    add(item)
            continue

        if path.suffix.lower() == ".json":
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)
            base = path.parent
            for item in data.get("outputs", []):
                candidate = Path(item)
                add(candidate if candidate.is_absolute() else base / candidate)
            continue

        add(path)

    return paths


def load_unified_enriched_labels(
    unified_paths: list[str],
    max_points: int,
    seed: int,
    include_unlabeled: bool = False,
) -> StarCCMLabels:
    """Load unified enriched STAR-CCM NPZs built by build_unified_starccm_enriched_data.py.

    The unified files already contain normalized feature inputs and normalized
    labels with shared statistics across internal/external sources.
    """
    paths = expand_unified_data_paths(unified_paths)
    if not paths:
        raise ValueError("custom.unified_data_paths is empty.")

    feature_parts: list[np.ndarray] = []
    raw_feature_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    raw_label_parts: list[np.ndarray] = []
    source_parts: list[np.ndarray] = []
    label_mask_parts: list[np.ndarray] = []
    feature_center = None
    feature_scale = None
    label_center = None
    label_scale = None
    feature_names: list[str] | None = None

    source_offset = 0
    for path in paths:
        print(f"[unified] loading {path}", flush=True)
        with np.load(path, allow_pickle=False) as data:
            required = {"enriched_features", "labels", "label_mask", "feature_center", "feature_scale", "label_center", "label_scale"}
            missing = sorted(required.difference(data.files))
            if missing:
                raise KeyError(f"{path} is missing keys required for unified training: {missing}")
            stored_mask = np.asarray(data["label_mask"], dtype=bool)
            mask = np.ones_like(stored_mask, dtype=bool) if include_unlabeled else stored_mask
            features = np.asarray(data["enriched_features"], dtype=np.float32)[mask]
            labels = np.asarray(data["labels"], dtype=np.float32)[mask]
            if "raw_features" in data:
                raw_features = np.asarray(data["raw_features"], dtype=np.float32)[mask]
            else:
                raw_features = features
            if "raw_labels" in data:
                raw_labels = np.asarray(data["raw_labels"], dtype=np.float32)[mask]
            else:
                raw_labels = labels
            if "source_id" in data:
                source_id = np.asarray(data["source_id"], dtype=np.int32)[mask] + source_offset
                source_offset = int(source_id.max()) + 1 if source_id.size else source_offset
            else:
                source_id = np.full((features.shape[0],), source_offset, dtype=np.int32)
                source_offset += 1
            label_mask = stored_mask[mask]

            current_feature_center = np.asarray(data["feature_center"], dtype=np.float32)
            current_feature_scale = np.asarray(data["feature_scale"], dtype=np.float32)
            current_label_center = np.asarray(data["label_center"], dtype=np.float32)
            current_label_scale = np.asarray(data["label_scale"], dtype=np.float32)
            if feature_center is None:
                feature_center = current_feature_center
                feature_scale = current_feature_scale
                label_center = current_label_center
                label_scale = current_label_scale
                feature_names = [str(x) for x in data["feature_names"].tolist()] if "feature_names" in data else None
            else:
                if not np.allclose(feature_center, current_feature_center, rtol=1.0e-5, atol=1.0e-7):
                    raise ValueError(f"{path} has feature_center different from the first unified file.")
                if not np.allclose(feature_scale, current_feature_scale, rtol=1.0e-5, atol=1.0e-7):
                    raise ValueError(f"{path} has feature_scale different from the first unified file.")
                if not np.allclose(label_center, current_label_center, rtol=1.0e-5, atol=1.0e-7):
                    raise ValueError(f"{path} has label_center different from the first unified file.")
                if not np.allclose(label_scale, current_label_scale, rtol=1.0e-5, atol=1.0e-7):
                    raise ValueError(f"{path} has label_scale different from the first unified file.")

        finite = np.isfinite(features).all(axis=1) & np.isfinite(labels).all(axis=1)
        finite &= np.isfinite(raw_features[:, :3]).all(axis=1) & np.isfinite(raw_labels).all(axis=1)
        if not np.all(finite):
            print(f"[unified][filter] removed {int((~finite).sum())} non-finite rows from {path}", flush=True)
            features = features[finite]
            labels = labels[finite]
            raw_features = raw_features[finite]
            raw_labels = raw_labels[finite]
            source_id = source_id[finite]
            label_mask = label_mask[finite]
        feature_parts.append(features)
        label_parts.append(labels)
        raw_feature_parts.append(raw_features)
        raw_label_parts.append(raw_labels)
        source_parts.append(source_id)
        label_mask_parts.append(label_mask)
        print(f"[unified] {path.name}: labeled rows={features.shape[0]}", flush=True)

    xyz_norm = np.concatenate(feature_parts, axis=0).astype(np.float32)
    y_norm = np.concatenate(label_parts, axis=0).astype(np.float32)
    raw_features_all = np.concatenate(raw_feature_parts, axis=0).astype(np.float32)
    y_raw = np.concatenate(raw_label_parts, axis=0).astype(np.float32)
    source_id = np.concatenate(source_parts, axis=0).astype(np.int32)
    label_mask = np.concatenate(label_mask_parts, axis=0).astype(bool)
    xyz_raw = raw_features_all[:, :3].astype(np.float32)

    if max_points > 0 and xyz_norm.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(xyz_norm.shape[0], size=int(max_points), replace=False)
        xyz_norm = xyz_norm[idx]
        y_norm = y_norm[idx]
        xyz_raw = xyz_raw[idx]
        y_raw = y_raw[idx]
        source_id = source_id[idx]
        label_mask = label_mask[idx]
        print(f"[unified] sampled {max_points} labeled rows from combined unified datasets", flush=True)

    speed = np.linalg.norm(y_raw[:, :3], axis=1)
    print(
        "[unified] stats "
        f"n={xyz_norm.shape[0]} input_dim={xyz_norm.shape[1]} p_mean={float(y_raw[:,3].mean()):.6g} "
        f"p_min={float(y_raw[:,3].min()):.6g} p_max={float(y_raw[:,3].max()):.6g} "
        f"speed_mean={float(speed.mean()):.6g} speed_p95={float(np.percentile(speed, 95)):.6g}",
        flush=True,
    )
    assert feature_center is not None and feature_scale is not None and label_center is not None and label_scale is not None
    geometry_bounds = np.asarray(
        [xyz_raw[:, 0].min(), xyz_raw[:, 0].max(), xyz_raw[:, 1].min(), xyz_raw[:, 1].max(), xyz_raw[:, 2].min(), xyz_raw[:, 2].max()],
        dtype=np.float32,
    )
    return StarCCMLabels(
        xyz_raw=xyz_raw,
        xyz_norm=xyz_norm,
        y_raw=y_raw,
        y_norm=y_norm,
        label_mean=label_center.astype(np.float32),
        label_scale=label_scale.astype(np.float32),
        normalization_min=feature_center[:3].astype(np.float32),
        normalization_range=feature_scale[:3].astype(np.float32),
        geometry_bounds=geometry_bounds,
        block_name="unified_internal_external_enriched",
        feature_mean=feature_center.astype(np.float32),
        feature_scale=feature_scale.astype(np.float32),
        feature_names=feature_names,
        source_id=source_id,
        label_mask=label_mask,
    )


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
        accepted = pts[inside]
        if accepted.shape[0]:
            collected.append(accepted)
            total += int(accepted.shape[0])
    if not collected:
        return np.zeros((0, 3), dtype=np.float32)
    return np.concatenate(collected, axis=0)[:n].astype(np.float32)


def build_geometry_features(xyz: np.ndarray, wall_distance: np.ndarray, wall_proximity: np.ndarray, low_x_fraction: float) -> np.ndarray:
    inlet, outlet = estimate_port_centers(xyz, low_x_fraction)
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

    wall_scale = np.nanpercentile(wall_distance, 95) if np.isfinite(wall_distance).any() else np.nan
    if not np.isfinite(wall_scale) or wall_scale <= 0.0:
        wall_scale = max(float(np.nanpercentile(radial, 95)), 1.0e-6)
    missing_prox = ~np.isfinite(wall_proximity)
    wall_proximity = wall_proximity.astype(np.float32, copy=True)
    wall_proximity[missing_prox] = np.exp(-np.nan_to_num(wall_distance[missing_prox], nan=wall_scale) / wall_scale)
    signed_distance_proxy = np.nan_to_num(wall_distance, nan=wall_scale).astype(np.float32)

    return np.column_stack(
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


def load_geometry_inference_points(
    geometry_file: str,
    feature_center: np.ndarray,
    feature_scale: np.ndarray,
    label_center: np.ndarray,
    label_scale: np.ndarray,
    max_points: int,
    seed: int,
    surface_samples: int,
    volume_samples: int,
    low_x_fraction: float,
) -> StarCCMLabels:
    if not TRIMESH_OK:
        raise RuntimeError("trimesh is required for custom.inference.geometry_file STEP/STL/STP inference.")
    path = Path(geometry_file).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Inference geometry file not found: {path}")
    mesh = trimesh.load_mesh(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Could not load {path} as a trimesh mesh")

    rng = np.random.default_rng(seed)
    surface_n = max(0, int(surface_samples))
    volume_n = max(0, int(volume_samples))
    surface, _ = trimesh.sample.sample_surface(mesh, surface_n, seed=int(rng.integers(0, 2**31 - 1)))
    surface = np.asarray(surface, dtype=np.float32)
    volume = np.zeros((0, 3), dtype=np.float32)
    if volume_n > 0 and bool(mesh.is_watertight):
        volume = sample_mesh_volume(mesh, volume_n, rng)
    xyz_raw = np.concatenate([surface, volume], axis=0).astype(np.float32)
    if xyz_raw.shape[0] == 0:
        raise ValueError(f"Inference geometry produced zero sampled points: {path}")

    wall_distance = np.zeros((xyz_raw.shape[0],), dtype=np.float32)
    if volume.shape[0]:
        tree = cKDTree(surface)
        wall_distance[surface.shape[0] :] = tree.query(volume, workers=-1)[0].astype(np.float32)
    wall_scale = max(float(np.nanpercentile(wall_distance, 95)), 1.0e-8)
    wall_proximity = np.exp(-wall_distance / wall_scale).astype(np.float32)
    raw_features = build_geometry_features(xyz_raw, wall_distance, wall_proximity, low_x_fraction)
    if raw_features.shape[1] != feature_center.shape[0]:
        raise ValueError(
            "custom.inference.geometry_file produced "
            f"{raw_features.shape[1]} features, but the trained dataset expects {feature_center.shape[0]}. "
            "STEP/STL geometry-only inference currently builds the legacy 10-feature representation. "
            "For local-chart models, set custom.inference.geometry_file: null and use "
            "custom.inference.unified_data_paths with a local-chart NPZ built by "
            "build_local_chart_starccm_enriched_data.py."
        )

    if max_points > 0 and raw_features.shape[0] > max_points:
        idx = rng.choice(raw_features.shape[0], size=int(max_points), replace=False)
        raw_features = raw_features[idx]
        xyz_raw = xyz_raw[idx]
    filled = np.where(np.isfinite(raw_features), raw_features, feature_center.reshape(1, -1)).astype(np.float32)
    xyz_norm = ((filled - feature_center.reshape(1, -1)) / feature_scale.reshape(1, -1)).astype(np.float32)
    y_raw = np.zeros((xyz_norm.shape[0], 4), dtype=np.float32)
    y_norm = np.zeros_like(y_raw)
    geometry_bounds = np.asarray(
        [xyz_raw[:, 0].min(), xyz_raw[:, 0].max(), xyz_raw[:, 1].min(), xyz_raw[:, 1].max(), xyz_raw[:, 2].min(), xyz_raw[:, 2].max()],
        dtype=np.float32,
    )
    print(
        f"[infer][geometry] loaded {path} points={xyz_norm.shape[0]} surface={surface.shape[0]} volume={volume.shape[0]}",
        flush=True,
    )
    return StarCCMLabels(
        xyz_raw=xyz_raw,
        xyz_norm=xyz_norm,
        y_raw=y_raw,
        y_norm=y_norm,
        label_mean=label_center.astype(np.float32),
        label_scale=label_scale.astype(np.float32),
        normalization_min=feature_center[:3].astype(np.float32),
        normalization_range=feature_scale[:3].astype(np.float32),
        geometry_bounds=geometry_bounds,
        block_name=path.stem,
        feature_mean=feature_center.astype(np.float32),
        feature_scale=feature_scale.astype(np.float32),
        feature_names=FEATURE_NAMES,
        source_id=np.zeros((xyz_norm.shape[0],), dtype=np.int32),
        label_mask=np.zeros((xyz_norm.shape[0],), dtype=bool),
    )


def first_grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if not y.requires_grad:
        return torch.zeros_like(x)
    grad = torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
        allow_unused=True,
    )[0]
    if grad is None:
        return torch.zeros_like(x)
    return grad


def denormalized_output(
    model: nn.Module,
    coords: torch.Tensor,
    label_mean: torch.Tensor,
    label_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out_norm = model(coords)
    out = out_norm[:, :4] * label_scale.view(1, 4) + label_mean.view(1, 4)
    return out_norm, out[:, 0:1], out[:, 1:2], out[:, 2:3], out[:, 3:4]


def raw_grad(y: torch.Tensor, coords_norm: torch.Tensor, inv_range: torch.Tensor) -> torch.Tensor:
    grad = first_grad(y, coords_norm)
    n_spatial = int(inv_range.numel())
    return grad[:, :n_spatial] * inv_range.view(1, n_spatial)


def raw_divergence(flux: list[torch.Tensor], coords_norm: torch.Tensor, inv_range: torch.Tensor) -> torch.Tensor:
    return sum(first_grad(component, coords_norm)[:, i : i + 1] * inv_range[i] for i, component in enumerate(flux[: int(inv_range.numel())]))


def material_properties(
    temperature: torch.Tensor,
    physics_cfg: StarCCMPhysicsConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rho = (float(physics_cfg.density_slope) * temperature + float(physics_cfg.density_offset)) * 1000.0
    mu = (
        float(physics_cfg.viscosity_a) * temperature.square()
        + float(physics_cfg.viscosity_b) * temperature
        + float(physics_cfg.viscosity_c)
    )
    celsius = temperature - 273.15
    pr_log10 = (
        float(physics_cfg.pr_a) * celsius.pow(3)
        + float(physics_cfg.pr_b) * celsius.square()
        + float(physics_cfg.pr_c) * celsius
        + float(physics_cfg.pr_d)
    )
    rho = torch.clamp(rho, min=1.0)
    mu = torch.clamp(mu, min=1.0e-7)
    pr = torch.clamp(torch.pow(torch.full_like(pr_log10, 10.0), pr_log10), min=0.05, max=500.0)
    nu = mu / rho
    return rho, mu, nu, pr


def decode_starccm_output(
    model: nn.Module,
    coords: torch.Tensor,
    label_mean: torch.Tensor,
    label_scale: torch.Tensor,
    physics_cfg: StarCCMPhysicsConfig,
    tke_scale: float,
    tdr_scale: float,
    temperature_scale: float,
) -> dict[str, torch.Tensor]:
    out_norm = model(coords)
    uvwp = out_norm[:, :4] * label_scale.view(1, 4) + label_mean.view(1, 4)
    k = F.softplus(out_norm[:, 4:5]) * float(max(tke_scale, 1.0e-12)) + float(physics_cfg.tke_floor)
    epsilon = F.softplus(out_norm[:, 5:6]) * float(max(tdr_scale, 1.0e-12)) + float(physics_cfg.tdr_floor)
    temperature = float(physics_cfg.inlet_temperature_k) + float(temperature_scale) * torch.tanh(out_norm[:, 6:7])
    rho, mu, nu, pr = material_properties(temperature, physics_cfg)
    nu_t_unlimited = float(physics_cfg.c_mu) * k.square() / torch.clamp(epsilon, min=float(physics_cfg.tdr_floor))
    nu_t_limit = float(physics_cfg.max_turbulent_viscosity_ratio) * nu
    nu_t = torch.minimum(nu_t_unlimited, nu_t_limit)
    return {
        "out_norm": out_norm,
        "u": uvwp[:, 0:1],
        "v": uvwp[:, 1:2],
        "w": uvwp[:, 2:3],
        "p": uvwp[:, 3:4],
        "k": k,
        "epsilon": epsilon,
        "temperature": temperature,
        "rho": rho,
        "mu": mu,
        "nu": nu,
        "pr": pr,
        "nu_t": nu_t,
        "nu_t_unlimited": nu_t_unlimited,
        "nu_eff": nu + nu_t,
        "turbulent_viscosity_ratio": nu_t / torch.clamp(nu, min=1.0e-12),
    }


def physics_residual(
    model: nn.Module,
    coords_norm: torch.Tensor,
    inv_range: torch.Tensor,
    label_mean: torch.Tensor,
    label_scale: torch.Tensor,
    physics_cfg: StarCCMPhysicsConfig,
    tke_scale: float,
    tdr_scale: float,
    temperature_scale: float,
    friction_factor: float,
    continuity_scale: float,
    momentum_scale: float,
    k_scale: float,
    epsilon_scale: float,
    energy_scale: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    coords = coords_norm.detach().clone().requires_grad_(True)
    decoded = decode_starccm_output(
        model,
        coords,
        label_mean,
        label_scale,
        physics_cfg,
        tke_scale=tke_scale,
        tdr_scale=tdr_scale,
        temperature_scale=temperature_scale,
    )
    u = decoded["u"]
    v = decoded["v"]
    w = decoded["w"]
    p = decoded["p"]
    k = decoded["k"]
    epsilon = decoded["epsilon"]
    temperature = decoded["temperature"]
    rho = decoded["rho"]
    nu = decoded["nu"]
    nu_t = decoded["nu_t"]
    nu_eff = decoded["nu_eff"]
    pr = decoded["pr"]

    grad_u = raw_grad(u, coords, inv_range)
    grad_v = raw_grad(v, coords, inv_range)
    grad_w = raw_grad(w, coords, inv_range)
    grad_p = raw_grad(p, coords, inv_range)
    grad_k = raw_grad(k, coords, inv_range)
    grad_epsilon = raw_grad(epsilon, coords, inv_range)
    grad_temperature = raw_grad(temperature, coords, inv_range)
    u_x, u_y, u_z = grad_u[:, 0:1], grad_u[:, 1:2], grad_u[:, 2:3]
    v_x, v_y, v_z = grad_v[:, 0:1], grad_v[:, 1:2], grad_v[:, 2:3]
    w_x, w_y, w_z = grad_w[:, 0:1], grad_w[:, 1:2], grad_w[:, 2:3]
    p_x, p_y, p_z = grad_p[:, 0:1], grad_p[:, 1:2], grad_p[:, 2:3]
    k_x, k_y, k_z = grad_k[:, 0:1], grad_k[:, 1:2], grad_k[:, 2:3]
    e_x, e_y, e_z = grad_epsilon[:, 0:1], grad_epsilon[:, 1:2], grad_epsilon[:, 2:3]
    t_x, t_y, t_z = grad_temperature[:, 0:1], grad_temperature[:, 1:2], grad_temperature[:, 2:3]

    rho_ref = float(max(physics_cfg.reference_density(), 1.0e-12))
    if bool(physics_cfg.use_variable_density_continuity):
        continuity = raw_divergence([rho * u, rho * v, rho * w], coords, inv_range) / rho_ref
    else:
        continuity = u_x + v_y + w_z

    if bool(physics_cfg.use_symmetric_viscous_stress):
        tau_xx = 2.0 * nu_eff * u_x
        tau_xy = nu_eff * (u_y + v_x)
        tau_xz = nu_eff * (u_z + w_x)
        tau_yy = 2.0 * nu_eff * v_y
        tau_yz = nu_eff * (v_z + w_y)
        tau_zz = 2.0 * nu_eff * w_z
        u_diff = raw_divergence([tau_xx, tau_xy, tau_xz], coords, inv_range)
        v_diff = raw_divergence([tau_xy, tau_yy, tau_yz], coords, inv_range)
        w_diff = raw_divergence([tau_xz, tau_yz, tau_zz], coords, inv_range)
    else:
        u_diff = raw_divergence([nu_eff * u_x, nu_eff * u_y, nu_eff * u_z], coords, inv_range)
        v_diff = raw_divergence([nu_eff * v_x, nu_eff * v_y, nu_eff * v_z], coords, inv_range)
        w_diff = raw_divergence([nu_eff * w_x, nu_eff * w_y, nu_eff * w_z], coords, inv_range)
    speed = torch.sqrt(u.square() + v.square() + w.square() + 1.0e-12)
    mom_x = u * u_x + v * u_y + w * u_z + p_x / rho - u_diff + float(friction_factor) * speed * u
    mom_y = u * v_x + v * v_y + w * v_z + p_y / rho - v_diff + float(friction_factor) * speed * v
    mom_z = u * w_x + v * w_y + w * w_z + p_z / rho - w_diff + float(friction_factor) * speed * w

    s11 = u_x
    s22 = v_y
    s33 = w_z
    s12 = 0.5 * (u_y + v_x)
    s13 = 0.5 * (u_z + w_x)
    s23 = 0.5 * (v_z + w_y)
    strain_double_dot = 2.0 * (s11.square() + s22.square() + s33.square() + 2.0 * (s12.square() + s13.square() + s23.square()))
    production_k = torch.clamp(nu_t * strain_double_dot, min=0.0)

    k_diffusivity = nu + nu_t / float(physics_cfg.sigma_k)
    epsilon_diffusivity = nu + nu_t / float(physics_cfg.sigma_e)
    k_diff = raw_divergence([k_diffusivity * k_x, k_diffusivity * k_y, k_diffusivity * k_z], coords, inv_range)
    epsilon_diff = raw_divergence(
        [epsilon_diffusivity * e_x, epsilon_diffusivity * e_y, epsilon_diffusivity * e_z],
        coords,
        inv_range,
    )
    k_adv = u * k_x + v * k_y + w * k_z
    epsilon_adv = u * e_x + v * e_y + w * e_z
    k_safe = torch.clamp(k, min=float(physics_cfg.tke_floor))
    epsilon_residual = (
        epsilon_adv
        - epsilon_diff
        - float(physics_cfg.c1e) * production_k * epsilon / k_safe
        + float(physics_cfg.c2e) * epsilon.square() / k_safe
    )
    k_residual = k_adv - k_diff - production_k + epsilon

    alpha_eff = nu / pr + nu_t / float(physics_cfg.turbulent_prandtl)
    temperature_diff = raw_divergence([alpha_eff * t_x, alpha_eff * t_y, alpha_eff * t_z], coords, inv_range)
    temperature_adv = u * t_x + v * t_y + w * t_z
    energy_residual = temperature_adv - temperature_diff

    cont_norm = continuity / float(max(continuity_scale, 1.0e-12))
    mom_x_norm = mom_x / float(max(momentum_scale, 1.0e-12))
    mom_y_norm = mom_y / float(max(momentum_scale, 1.0e-12))
    mom_z_norm = mom_z / float(max(momentum_scale, 1.0e-12))
    k_norm = k_residual / float(max(k_scale, 1.0e-12))
    epsilon_norm = epsilon_residual / float(max(epsilon_scale, 1.0e-12))
    energy_norm = energy_residual / float(max(energy_scale, 1.0e-12))
    log_tvr = torch.log1p(decoded["turbulent_viscosity_ratio"])
    log_ref_tvr = np.log1p(float(max(physics_cfg.turbulent_viscosity_ratio_reference, 1.0e-12)))
    tvr_target = (log_tvr - float(log_ref_tvr)) / float(max(log_ref_tvr, 1.0e-12))
    temperature_reference = (temperature - float(physics_cfg.inlet_temperature_k)) / float(max(temperature_scale, 1.0e-12))
    terms = {
        "continuity": torch.mean(cont_norm.square()),
        "momentum_x": torch.mean(mom_x_norm.square()),
        "momentum_y": torch.mean(mom_y_norm.square()),
        "momentum_z": torch.mean(mom_z_norm.square()),
        "k_equation": torch.mean(k_norm.square()),
        "epsilon_equation": torch.mean(epsilon_norm.square()),
        "energy": torch.mean(energy_norm.square()),
        "temperature_reference": torch.mean(temperature_reference.square()),
        "turbulent_viscosity_ratio": torch.mean(tvr_target.square()),
        "continuity_raw": torch.mean(continuity.square()),
        "momentum_x_raw": torch.mean(mom_x.square()),
        "momentum_y_raw": torch.mean(mom_y.square()),
        "momentum_z_raw": torch.mean(mom_z.square()),
        "k_equation_raw": torch.mean(k_residual.square()),
        "epsilon_equation_raw": torch.mean(epsilon_residual.square()),
        "energy_raw": torch.mean(energy_residual.square()),
        "rho_mean": torch.mean(rho),
        "mu_mean": torch.mean(decoded["mu"]),
        "nu_t_mean": torch.mean(nu_t),
        "nu_eff_mean": torch.mean(nu_eff),
        "tvr_mean": torch.mean(decoded["turbulent_viscosity_ratio"]),
        "temperature_mean": torch.mean(temperature),
        "tke_mean": torch.mean(k),
        "tdr_mean": torch.mean(epsilon),
    }
    total = (
        terms["continuity"]
        + terms["momentum_x"]
        + terms["momentum_y"]
        + terms["momentum_z"]
        + terms["k_equation"]
        + terms["epsilon_equation"]
        + terms["energy"]
    )
    return total, terms


def write_loss_csv(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(path: Path, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    names = ["u", "v", "w", "p"]
    rows = []
    for i, name in enumerate(names):
        err = y_pred[:, i] - y_true[:, i]
        rows.append(
            {
                "field": name,
                "true_mean": float(np.mean(y_true[:, i])),
                "pred_mean": float(np.mean(y_pred[:, i])),
                "mae": float(np.mean(np.abs(err))),
                "rmse": float(np.sqrt(np.mean(err * err))),
                "true_p05": float(np.percentile(y_true[:, i], 5)),
                "true_p50": float(np.percentile(y_true[:, i], 50)),
                "true_p95": float(np.percentile(y_true[:, i], 95)),
            }
        )
    speed_true = np.linalg.norm(y_true[:, :3], axis=1)
    speed_pred = np.linalg.norm(y_pred[:, :3], axis=1)
    err = speed_pred - speed_true
    rows.append(
        {
            "field": "speed_uvw",
            "true_mean": float(np.mean(speed_true)),
            "pred_mean": float(np.mean(speed_pred)),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err * err))),
            "true_p05": float(np.percentile(speed_true, 5)),
            "true_p50": float(np.percentile(speed_true, 50)),
            "true_p95": float(np.percentile(speed_true, 95)),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def run_inference(
    model: nn.Module,
    data: StarCCMLabels,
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
    pred_parts: list[np.ndarray] = []
    latent_parts: dict[str, list[np.ndarray]] = {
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
    }
    for (coords,) in loader:
        coords = coords.to(device, non_blocking=True)
        decoded = decode_starccm_output(
            model,
            coords,
            label_mean,
            label_scale,
            physics_cfg,
            tke_scale=tke_scale,
            tdr_scale=tdr_scale,
            temperature_scale=temperature_scale,
        )
        out = torch.cat([decoded["u"], decoded["v"], decoded["w"], decoded["p"]], dim=1)
        pred_parts.append(out.cpu().numpy())
        for name in latent_parts:
            latent_parts[name].append(decoded[name].cpu().numpy())
    pred = np.concatenate(pred_parts, axis=0).astype(np.float32)
    latent = {name: np.concatenate(parts, axis=0).reshape(-1).astype(np.float32) for name, parts in latent_parts.items()}
    speed = np.linalg.norm(pred[:, :3], axis=1).astype(np.float32)
    dynamic_pressure = (0.5 * latent["rho"] * speed * speed).astype(np.float32)
    total_pressure = (pred[:, 3] + dynamic_pressure).astype(np.float32)
    label_mask = data.label_mask
    has_labels = bool(label_mask is None or np.asarray(label_mask, dtype=bool).any())

    pred_data: dict[str, np.ndarray] = {
        "xyz_raw": data.xyz_raw,
        "xyz_norm": data.xyz_norm,
        "u": pred[:, 0],
        "v": pred[:, 1],
        "w": pred[:, 2],
        "p": pred[:, 3],
        "static_pressure": pred[:, 3],
        "dynamic_pressure": dynamic_pressure,
        "total_pressure": total_pressure,
        "pressure": total_pressure,
        "speed_uvw": speed,
        "turbulent_kinetic_energy": latent["k"],
        "turbulent_dissipation_rate": latent["epsilon"],
        "temperature": latent["temperature"],
        "density": latent["rho"],
        "dynamic_viscosity": latent["mu"],
        "kinematic_viscosity": latent["nu"],
        "turbulent_viscosity": latent["rho"] * latent["nu_t"],
        "turbulent_kinematic_viscosity": latent["nu_t"],
        "effective_viscosity": latent["rho"] * latent["nu_eff"],
        "effective_kinematic_viscosity": latent["nu_eff"],
        "turbulent_viscosity_ratio": latent["turbulent_viscosity_ratio"],
        "prandtl_number": latent["pr"],
        "normalization_min": data.normalization_min,
        "normalization_range": data.normalization_range,
        "geometry_bounds": data.geometry_bounds,
        "label_mean": data.label_mean,
        "label_scale": data.label_scale,
        "block_name": np.asarray(data.block_name),
        "transient": np.asarray(False),
        "output_order": np.asarray(OUTPUT_NAMES),
    }
    if has_labels:
        true_speed = np.linalg.norm(data.y_raw[:, :3], axis=1).astype(np.float32)
        true_dynamic_pressure = (0.5 * np.float32(physics_cfg.reference_density()) * true_speed * true_speed).astype(np.float32)
        true_total_pressure = (data.y_raw[:, 3] + true_dynamic_pressure).astype(np.float32)
        pred_data.update(
            {
                "true_u": data.y_raw[:, 0],
                "true_v": data.y_raw[:, 1],
                "true_w": data.y_raw[:, 2],
                "true_p": data.y_raw[:, 3],
                "true_static_pressure": data.y_raw[:, 3],
                "true_dynamic_pressure": true_dynamic_pressure,
                "true_total_pressure": true_total_pressure,
                "true_speed_uvw": true_speed,
            }
        )
    if save_npz:
        out_npz = out_dir / "starccm_pinn_prediction.npz"
        np.savez_compressed(out_npz, **pred_data)
        print(f"[infer] wrote {out_npz}", flush=True)
    else:
        print("[infer] skipped starccm_pinn_prediction.npz because save_npz=false", flush=True)
    if has_labels:
        write_summary_csv(out_dir / "starccm_pinn_prediction_summary.csv", data.y_raw, pred)
    else:
        print("[infer] skipped true-label summary because inference geometry has no STAR labels", flush=True)
    return pred_data


def plot_fields(data: dict[str, np.ndarray], out_dir: Path, max_points: int) -> None:
    xyz = np.asarray(data["xyz_raw"], dtype=np.float32)
    fields = {
        "pred_speed_uvw": np.asarray(data["speed_uvw"], dtype=np.float32),
        "pred_static_pressure": np.asarray(data["static_pressure"], dtype=np.float32),
        "pred_total_pressure": np.asarray(data["total_pressure"], dtype=np.float32),
        "pred_u": np.asarray(data["u"], dtype=np.float32),
        "pred_v": np.asarray(data["v"], dtype=np.float32),
        "pred_w": np.asarray(data["w"], dtype=np.float32),
    }
    if "true_u" in data:
        fields.update(
            {
                "true_speed_uvw": np.asarray(data["true_speed_uvw"], dtype=np.float32),
                "speed_abs_error": np.abs(np.asarray(data["speed_uvw"], dtype=np.float32) - np.asarray(data["true_speed_uvw"], dtype=np.float32)),
                "true_static_pressure": np.asarray(data.get("true_static_pressure", data["true_p"]), dtype=np.float32),
                "pressure_abs_error": np.abs(np.asarray(data["static_pressure"], dtype=np.float32) - np.asarray(data["true_p"], dtype=np.float32)),
                "true_total_pressure": np.asarray(data["true_total_pressure"], dtype=np.float32),
                "total_pressure_abs_error": np.abs(np.asarray(data["total_pressure"], dtype=np.float32) - np.asarray(data["true_total_pressure"], dtype=np.float32)),
                "true_u": np.asarray(data["true_u"], dtype=np.float32),
                "u_abs_error": np.abs(np.asarray(data["u"], dtype=np.float32) - np.asarray(data["true_u"], dtype=np.float32)),
                "true_v": np.asarray(data["true_v"], dtype=np.float32),
                "v_abs_error": np.abs(np.asarray(data["v"], dtype=np.float32) - np.asarray(data["true_v"], dtype=np.float32)),
                "true_w": np.asarray(data["true_w"], dtype=np.float32),
                "w_abs_error": np.abs(np.asarray(data["w"], dtype=np.float32) - np.asarray(data["true_w"], dtype=np.float32)),
            }
        )
    for optional_name in [
        "turbulent_kinetic_energy",
        "turbulent_dissipation_rate",
        "temperature",
        "density",
        "dynamic_viscosity",
        "turbulent_viscosity",
        "effective_viscosity",
        "turbulent_viscosity_ratio",
        "prandtl_number",
    ]:
        if optional_name in data:
            fields[f"pred_{optional_name}"] = np.asarray(data[optional_name], dtype=np.float32)

    n = xyz.shape[0]
    if n > max_points:
        rng = np.random.default_rng(1234)
        idx = rng.choice(n, size=int(max_points), replace=False)
    else:
        idx = np.arange(n)
    xyz_p = xyz[idx]
    aspect = np.maximum(np.ptp(xyz_p, axis=0), 1.0e-6)

    for name, values in fields.items():
        values_p = values[idx]
        png = out_dir / f"starccm_pinn_{name}_scatter3d.png"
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
            html = out_dir / f"starccm_pinn_{name}_scatter3d.html"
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


def load_checkpoint(path: Path, device: torch.device | str):
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=device, weights_only=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a steady 3D PINN from StarCCM labels plus physics residual.")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--case-file", default=None)
    parser.add_argument("--cache-npz", default=None)
    parser.add_argument("--unified-data", nargs="*", default=None, help="Unified enriched NPZ files to train on.")
    parser.add_argument(
        "--inference-unified-data",
        nargs="*",
        default=None,
        help="Unified enriched NPZ files to use for inference/plots. Defaults to the training data.",
    )
    parser.add_argument("--inference-case-file", default=None, help="EnSight .case file to use for inference/plots.")
    parser.add_argument("--inference-cache-npz", default=None, help="Cached labels NPZ to use for inference/plots.")
    parser.add_argument("--inference-block-id", type=int, default=None, help="VTK block to use for inference/plots.")
    parser.add_argument("--inference-geometry-file", default=None, help="STEP/STP/STL geometry file to sample for prediction-only inference plots.")
    parser.add_argument("--inference-surface-samples", type=int, default=None, help="Surface points sampled from --inference-geometry-file.")
    parser.add_argument("--inference-volume-samples", type=int, default=None, help="Interior points sampled from watertight --inference-geometry-file.")
    parser.add_argument(
        "--max-inference-points",
        type=int,
        default=None,
        help="Subsample inference labels after loading. <=0 uses all.",
    )
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--block-id", type=int, default=None, help="VTK block to use. 0 is the coolant volume.")
    parser.add_argument("--max-label-points", type=int, default=None, help="Subsample labels after loading/cache. <=0 uses all.")
    parser.add_argument(
        "--geometry-filter-tolerance",
        type=float,
        default=None,
        help="Raw-coordinate tolerance for rejecting VTK cell centers outside the true geometry bounds.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--eval-only", action="store_true")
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
    parser.add_argument("--data-weight", type=float, default=None)
    parser.add_argument("--continuity-weight", type=float, default=None)
    parser.add_argument("--momentum-weight", type=float, default=None)
    parser.add_argument("--physics-warmup-steps", type=int, default=None)
    parser.add_argument("--data-pretrain-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--physics-batch-size", type=int, default=None)
    parser.add_argument("--inference-batch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--print-every", type=int, default=None)
    parser.add_argument("--inference-every", type=int, default=None)
    parser.add_argument(
        "--save-npz",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Save the large starccm_pinn_prediction.npz inference file.",
    )
    parser.add_argument("--plot-max-points", type=int, default=None)
    parser.add_argument("--scheduler-gamma", type=float, default=None)
    parser.add_argument("--scheduler-step-every", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = OmegaConf.load(args.config) if args.config and Path(args.config).exists() else None
    physics_cfg = load_starccm_physics_config(cfg)
    seed = int(arg_or_cfg(args.seed, cfg, "custom.seed", 1234))
    np.random.seed(seed)
    torch.manual_seed(seed)

    out_dir = Path(
        args.output_dir
        or cfg_select(
            cfg,
            "custom.output_dir",
            "/home/parsa/projects/physicsnemo-sym/outputs/train_3d_starccm_rke_all_yplus_supervised_physics",
        )
    ).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    max_label_points = int(arg_or_cfg(args.max_label_points, cfg, "custom.max_label_points", 500000))
    unified_paths = args.unified_data
    if unified_paths is None:
        cfg_unified = cfg_select(cfg, "custom.unified_data_paths", [])
        unified_paths = list(cfg_unified) if cfg_unified else []
    if unified_paths:
        data = load_unified_enriched_labels(
            unified_paths=[str(path) for path in unified_paths],
            max_points=max_label_points,
            seed=seed,
        )
    else:
        data = load_starccm_labels(
            case_file=str(arg_or_cfg(args.case_file, cfg, "custom.case_file", DEFAULT_CASE)),
            cache_npz=arg_or_cfg(args.cache_npz, cfg, "custom.cache_npz", str(out_dir / "starccm_volume_labels_cache.npz")),
            block_id=int(arg_or_cfg(args.block_id, cfg, "custom.block_id", 0)),
            max_points=max_label_points,
            seed=seed,
            rebuild_cache=bool(args.rebuild_cache),
            geometry_filter_tolerance=float(
                arg_or_cfg(args.geometry_filter_tolerance, cfg, "custom.geometry_filter_tolerance", 1.0e-6)
            ),
        )

    max_inference_points = int(arg_or_cfg(args.max_inference_points, cfg, "custom.inference.max_points", max_label_points))
    inference_unified_paths = args.inference_unified_data
    if inference_unified_paths is None:
        cfg_inference_unified = cfg_select(cfg, "custom.inference.unified_data_paths", [])
        inference_unified_paths = list(cfg_inference_unified) if cfg_inference_unified else []
    inference_case_file = arg_or_cfg(args.inference_case_file, cfg, "custom.inference.case_file", None)
    inference_cache_npz = arg_or_cfg(args.inference_cache_npz, cfg, "custom.inference.cache_npz", None)
    inference_block_id = int(arg_or_cfg(args.inference_block_id, cfg, "custom.inference.block_id", cfg_select(cfg, "custom.block_id", 0)))
    inference_geometry_file = arg_or_cfg(args.inference_geometry_file, cfg, "custom.inference.geometry_file", None)
    if inference_geometry_file:
        if data.feature_mean is None or data.feature_scale is None:
            raise ValueError("custom.inference.geometry_file requires enriched training data with feature_mean/feature_scale.")
        inference_data = load_geometry_inference_points(
            geometry_file=str(inference_geometry_file),
            feature_center=data.feature_mean,
            feature_scale=data.feature_scale,
            label_center=data.label_mean,
            label_scale=data.label_scale,
            max_points=max_inference_points,
            seed=seed,
            surface_samples=int(arg_or_cfg(args.inference_surface_samples, cfg, "custom.inference.surface_samples", 250000)),
            volume_samples=int(arg_or_cfg(args.inference_volume_samples, cfg, "custom.inference.volume_samples", 150000)),
            low_x_fraction=float(cfg_select(cfg, "custom.inference.low_x_fraction", 0.003)),
        )
    elif inference_unified_paths:
        inference_data = load_unified_enriched_labels(
            unified_paths=[str(path) for path in inference_unified_paths],
            max_points=max_inference_points,
            seed=seed,
            include_unlabeled=True,
        )
    elif inference_case_file or inference_cache_npz:
        inference_data = load_starccm_labels(
            case_file=str(inference_case_file or arg_or_cfg(args.case_file, cfg, "custom.case_file", DEFAULT_CASE)),
            cache_npz=inference_cache_npz,
            block_id=inference_block_id,
            max_points=max_inference_points,
            seed=seed,
            rebuild_cache=bool(args.rebuild_cache),
            geometry_filter_tolerance=float(
                arg_or_cfg(args.geometry_filter_tolerance, cfg, "custom.geometry_filter_tolerance", 1.0e-6)
            ),
        )
    else:
        inference_data = data

    max_steps = int(arg_or_cfg(args.max_steps, cfg, "training.max_steps", 20000))
    print_every = int(arg_or_cfg(args.print_every, cfg, "training.print_stats_freq", 100))
    lr = float(arg_or_cfg(args.lr, cfg, "optimizer.lr", 1.0e-4))
    hidden = int(arg_or_cfg(args.hidden, cfg, "arch.fully_connected.layer_size", 256))
    layers = int(arg_or_cfg(args.layers, cfg, "arch.fully_connected.nr_layers", 6))
    activation = str(arg_or_cfg(args.activation, cfg, "arch.fully_connected.activation_fn", "silu"))
    fourier_features = int(arg_or_cfg(args.fourier_features, cfg, "custom.fourier_features", 0))
    fourier_max_frequency = float(arg_or_cfg(args.fourier_max_frequency, cfg, "custom.fourier_max_frequency", 16.0))
    input_dim = int(cfg_select(cfg, "custom.input_dim", int(data.xyz_norm.shape[1])))
    if int(data.xyz_norm.shape[1]) != input_dim:
        raise ValueError(f"Training data has input_dim={data.xyz_norm.shape[1]}, but config custom.input_dim={input_dim}")
    if int(inference_data.xyz_norm.shape[1]) != input_dim:
        raise ValueError(
            f"Inference data has input_dim={inference_data.xyz_norm.shape[1]}, but the model expects input_dim={input_dim}. "
            "For enriched unified training, use an enriched single-geometry NPZ for inference, not a raw 3-column .case export."
        )
    if inference_data is not data and data.feature_mean is not None and inference_data.feature_mean is not None:
        if not np.allclose(data.feature_mean, inference_data.feature_mean, rtol=1.0e-5, atol=1.0e-7):
            raise ValueError(
                "Inference enriched NPZ uses different feature_center statistics than the training data. "
                "Build the single-geometry inference NPZ with the same normalization statistics as the training unified data."
            )
        if not np.allclose(data.feature_scale, inference_data.feature_scale, rtol=1.0e-5, atol=1.0e-7):
            raise ValueError(
                "Inference enriched NPZ uses different feature_scale statistics than the training data. "
                "Build the single-geometry inference NPZ with the same normalization statistics as the training unified data."
            )
    nu = float(arg_or_cfg(args.nu, cfg, "custom.nu", physics_cfg.reference_viscosity() / physics_cfg.reference_density()))
    rho = float(arg_or_cfg(args.rho, cfg, "custom.rho", physics_cfg.reference_density()))
    friction_factor = float(arg_or_cfg(args.friction_factor, cfg, "custom.friction_factor", 0.0))
    weights = {
        "data": float(arg_or_cfg(args.data_weight, cfg, "custom.data_weight", 1.0)),
        "continuity": float(arg_or_cfg(args.continuity_weight, cfg, "custom.continuity_weight", 1.0)),
        "momentum": float(arg_or_cfg(args.momentum_weight, cfg, "custom.momentum_weight", 1.0)),
        "k_equation": float(cfg_select(cfg, "custom.k_equation_weight", 0.0)),
        "epsilon_equation": float(cfg_select(cfg, "custom.epsilon_equation_weight", 0.0)),
        "energy": float(cfg_select(cfg, "custom.energy_weight", 0.0)),
        "temperature_reference": float(cfg_select(cfg, "custom.temperature_reference_weight", 0.0)),
        "turbulent_viscosity_ratio": float(cfg_select(cfg, "custom.turbulent_viscosity_ratio_weight", 0.0)),
    }
    data_pretrain_steps = int(arg_or_cfg(args.data_pretrain_steps, cfg, "custom.data_pretrain_steps", 5000))
    physics_warmup_steps = int(arg_or_cfg(args.physics_warmup_steps, cfg, "custom.physics_warmup_steps", 10000))
    batch_size = int(arg_or_cfg(args.batch_size, cfg, "batch_size.data", 8192))
    physics_batch_size = int(arg_or_cfg(args.physics_batch_size, cfg, "batch_size.physics", batch_size))
    inference_batch = int(arg_or_cfg(args.inference_batch, cfg, "custom.inference.batch_size", 65536))
    workers = int(arg_or_cfg(args.workers, cfg, "custom.workers", 4))
    inference_every = int(arg_or_cfg(args.inference_every, cfg, "custom.inference.every_steps", 0))
    save_npz = bool(arg_or_cfg(args.save_npz, cfg, "custom.inference.save_npz", False))
    plot_max_points = int(arg_or_cfg(args.plot_max_points, cfg, "custom.inference.max_plot_points", 50000))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dim = int(cfg_select(cfg, "custom.output_dim", len(OUTPUT_NAMES)))
    if output_dim != len(OUTPUT_NAMES):
        raise ValueError(f"This STAR-informed trainer expects output_dim={len(OUTPUT_NAMES)} ({OUTPUT_NAMES}), got {output_dim}")
    if fourier_features > 0:
        model = FourierFeatureMLP(
            input_dim,
            output_dim,
            hidden=hidden,
            layers=layers,
            activation=activation,
            num_frequencies=fourier_features,
            max_frequency=fourier_max_frequency,
        ).to(device)
    else:
        model = MLP(input_dim, output_dim, hidden=hidden, layers=layers, activation=activation).to(device)
    label_mean = torch.tensor(data.label_mean, dtype=torch.float32, device=device)
    label_scale = torch.tensor(data.label_scale, dtype=torch.float32, device=device)
    inv_range = torch.tensor(1.0 / np.maximum(data.normalization_range[:3], 1.0e-12), dtype=torch.float32, device=device)
    speed = np.linalg.norm(data.y_raw[:, :3], axis=1)
    characteristic_u = max(float(np.percentile(speed, 95)), 1.0e-6)
    characteristic_l = max(float(np.min(data.normalization_range)), 1.0e-6)
    pressure_span = max(float(np.percentile(data.y_raw[:, 3], 95) - np.percentile(data.y_raw[:, 3], 5)), 1.0)
    continuity_scale = characteristic_u / characteristic_l
    momentum_scale = characteristic_u * characteristic_u / characteristic_l + pressure_span / max(rho * characteristic_l, 1.0e-12)
    tke_scale = float(physics_cfg.latent_tke_scale)
    if tke_scale <= 0.0:
        tke_scale = 1.5 * (float(physics_cfg.turbulence_intensity_reference) * characteristic_u) ** 2
    tdr_scale = float(physics_cfg.latent_tdr_scale)
    if tdr_scale <= 0.0:
        tdr_scale = float(physics_cfg.c_mu) * tke_scale * tke_scale / max(
            nu * float(physics_cfg.turbulent_viscosity_ratio_reference),
            1.0e-12,
        )
    temperature_scale = float(max(physics_cfg.latent_temperature_scale_k, 1.0e-6))
    k_residual_scale = characteristic_u * max(tke_scale, 1.0e-12) / characteristic_l + max(tdr_scale, 1.0e-12)
    epsilon_residual_scale = characteristic_u * max(tdr_scale, 1.0e-12) / characteristic_l + max(
        tdr_scale * tdr_scale / max(tke_scale, 1.0e-12),
        1.0e-12,
    )
    energy_scale = characteristic_u * temperature_scale / characteristic_l
    checkpoint_path = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else out_dir / "starccm_pinn_model.pt"

    if args.eval_only:
        ckpt = load_checkpoint(checkpoint_path, device)
        model.load_state_dict(ckpt["model"])
        print(f"[eval] loaded {checkpoint_path}", flush=True)
        pred_data = run_inference(
            model,
            inference_data,
            inference_batch,
            workers,
            out_dir,
            label_mean,
            label_scale,
            physics_cfg=physics_cfg,
            tke_scale=tke_scale,
            tdr_scale=tdr_scale,
            temperature_scale=temperature_scale,
            save_npz=save_npz,
        )
        plot_fields(pred_data, out_dir, plot_max_points)
        return

    data_loader = repeat_loader(make_loader(data.xyz_norm, data.y_norm, batch_size=batch_size, workers=workers, shuffle=True))
    physics_loader = repeat_loader(make_loader(data.xyz_norm, batch_size=physics_batch_size, workers=workers, shuffle=True))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler_gamma = float(arg_or_cfg(args.scheduler_gamma, cfg, "scheduler.gamma", 1.0))
    scheduler_step_every = int(arg_or_cfg(args.scheduler_step_every, cfg, "scheduler.step_every", 100))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=scheduler_gamma)

    print(
        "[train] "
        f"steps={max_steps} device={device} n={data.xyz_norm.shape[0]} input_dim={input_dim} block={data.block_name!r} "
        f"inference_n={inference_data.xyz_norm.shape[0]} inference_block={inference_data.block_name!r} "
        f"lr={lr} hidden={hidden} layers={layers} activation={activation} fourier={fourier_features} "
        f"fourier_max_frequency={fourier_max_frequency} rho_ref={rho:.6g} nu_ref={nu:.6g} weights={weights} "
        f"star_model={physics_cfg.turbulence_model}/{physics_cfg.wall_treatment} "
        f"tke_scale={tke_scale:.6g} tdr_scale={tdr_scale:.6g} temperature_scale={temperature_scale:.6g} "
        f"data_pretrain_steps={data_pretrain_steps} physics_warmup_steps={physics_warmup_steps} "
        f"continuity_scale={continuity_scale:.6g} momentum_scale={momentum_scale:.6g} "
        f"k_scale={k_residual_scale:.6g} epsilon_scale={epsilon_residual_scale:.6g} energy_scale={energy_scale:.6g} "
        f"friction_factor={friction_factor}",
        flush=True,
    )

    history: list[dict[str, float]] = []
    t0 = time.time()
    for step in range(1, max_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if step <= data_pretrain_steps:
            physics_scale = 0.0
        elif physics_warmup_steps <= 0:
            physics_scale = 1.0
        else:
            ramp = min(1.0, float(step - data_pretrain_steps) / float(max(1, physics_warmup_steps)))
            physics_scale = ramp * ramp * (3.0 - 2.0 * ramp)

        coords, target = next(data_loader)
        coords = coords.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        pred_norm = model(coords)
        data_loss = torch.mean((pred_norm[:, :4] - target).square())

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
        momentum_loss = pde_terms["momentum_x"] + pde_terms["momentum_y"] + pde_terms["momentum_z"]
        turbulence_loss = weights["k_equation"] * pde_terms["k_equation"]
        turbulence_loss = turbulence_loss + weights["epsilon_equation"] * pde_terms["epsilon_equation"]
        thermal_loss = weights["energy"] * pde_terms["energy"]
        auxiliary_loss = weights["temperature_reference"] * pde_terms["temperature_reference"]
        auxiliary_loss = auxiliary_loss + weights["turbulent_viscosity_ratio"] * pde_terms["turbulent_viscosity_ratio"]
        loss = weights["data"] * data_loss
        loss = loss + physics_scale * weights["continuity"] * pde_terms["continuity"]
        loss = loss + physics_scale * weights["momentum"] * momentum_loss
        loss = loss + physics_scale * turbulence_loss
        loss = loss + physics_scale * thermal_loss
        loss = loss + physics_scale * auxiliary_loss
        loss.backward()
        optimizer.step()
        if scheduler_step_every > 0 and step % scheduler_step_every == 0:
            scheduler.step()

        if step == 1 or step % print_every == 0 or step == max_steps:
            row = {
                "step": float(step),
                "loss": float(loss.detach().cpu()),
                "data": float(data_loss.detach().cpu()),
                "continuity": float(pde_terms["continuity"].detach().cpu()),
                "momentum_x": float(pde_terms["momentum_x"].detach().cpu()),
                "momentum_y": float(pde_terms["momentum_y"].detach().cpu()),
                "momentum_z": float(pde_terms["momentum_z"].detach().cpu()),
                "k_equation": float(pde_terms["k_equation"].detach().cpu()),
                "epsilon_equation": float(pde_terms["epsilon_equation"].detach().cpu()),
                "energy": float(pde_terms["energy"].detach().cpu()),
                "temperature_reference": float(pde_terms["temperature_reference"].detach().cpu()),
                "turbulent_viscosity_ratio": float(pde_terms["turbulent_viscosity_ratio"].detach().cpu()),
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
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_s": float(time.time() - t0),
            }
            history.append(row)
            print(
                "[train] "
                f"step={step} loss={row['loss']:.4e} data={row['data']:.3e} cont={row['continuity']:.3e} "
                f"mom=({row['momentum_x']:.3e},{row['momentum_y']:.3e},{row['momentum_z']:.3e}) "
                f"k={row['k_equation']:.3e} eps={row['epsilon_equation']:.3e} T={row['energy']:.3e} "
                f"tvr_mean={row['tvr_mean']:.3e} Tmean={row['temperature_mean']:.2f} "
                f"physics_scale={physics_scale:.3f} "
                f"lr={row['lr']:.3e}",
                flush=True,
            )
            write_loss_csv(out_dir / "starccm_pinn_loss_history.csv", history)

        if inference_every > 0 and step % inference_every == 0 and step != max_steps:
            step_dir = out_dir / f"inference_step_{step:08d}"
            step_dir.mkdir(parents=True, exist_ok=True)
            pred_data = run_inference(
                model,
                inference_data,
                inference_batch,
                workers,
                step_dir,
                label_mean,
                label_scale,
                physics_cfg=physics_cfg,
                tke_scale=tke_scale,
                tdr_scale=tdr_scale,
                temperature_scale=temperature_scale,
                save_npz=save_npz,
            )
            plot_fields(pred_data, step_dir, plot_max_points)

    torch.save(
        {
            "model": model.state_dict(),
            "normalization_min": data.normalization_min,
            "normalization_range": data.normalization_range,
            "feature_mean": data.feature_mean,
            "feature_scale": data.feature_scale,
            "feature_names": data.feature_names,
            "label_mean": data.label_mean,
            "label_scale": data.label_scale,
            "block_name": data.block_name,
            "inference_block_name": inference_data.block_name,
            "args": vars(args),
            "steady": True,
            "dim": 3,
            "input_dim": input_dim,
            "output_order": OUTPUT_NAMES,
            "starccm_physics": physics_cfg.__dict__,
            "latent_scales": {
                "tke_scale": tke_scale,
                "tdr_scale": tdr_scale,
                "temperature_scale": temperature_scale,
            },
        },
        checkpoint_path,
    )
    print(f"[train] wrote checkpoint {checkpoint_path}", flush=True)
    write_loss_csv(out_dir / "starccm_pinn_loss_history.csv", history)
    pred_data = run_inference(
        model,
        inference_data,
        inference_batch,
        workers,
        out_dir,
        label_mean,
        label_scale,
        physics_cfg=physics_cfg,
        tke_scale=tke_scale,
        tdr_scale=tdr_scale,
        temperature_scale=temperature_scale,
        save_npz=save_npz,
    )
    plot_fields(pred_data, out_dir, plot_max_points)
    meta = {
        "case_file": str(arg_or_cfg(args.case_file, cfg, "custom.case_file", DEFAULT_CASE)),
        "block_name": data.block_name,
        "num_points": int(data.xyz_norm.shape[0]),
        "geometry_bounds": data.geometry_bounds.tolist(),
        "inference_block_name": inference_data.block_name,
        "inference_num_points": int(inference_data.xyz_norm.shape[0]),
        "inference_geometry_bounds": inference_data.geometry_bounds.tolist(),
        "input_dim": input_dim,
        "feature_names": data.feature_names,
        "unified_data_paths": [str(path) for path in unified_paths],
        "inference_unified_data_paths": [str(path) for path in inference_unified_paths],
        "inference_geometry_file": str(inference_geometry_file) if inference_geometry_file else "",
        "inference_case_file": str(inference_case_file) if inference_case_file else "",
        "inference_cache_npz": str(inference_cache_npz) if inference_cache_npz else "",
        "label_order": ["u", "v", "w", "p"],
        "output_order": OUTPUT_NAMES,
        "steady": True,
        "losses_enabled": weights,
        "starccm_physics": physics_cfg.__dict__,
        "starccm_sim_source": "/home/parsa/projects/physicsnemo-sym/data/starccm-results/CASE4_4p3T.sim",
        "starccm_models_seen_in_sim": [
            "ThreeDimensionalModel",
            "GradientsModel",
            "SingleComponentLiquidModel",
            "SegregatedFlowModel",
            "TurbulentModel",
            "RansTurbulenceModel",
            "KEpsilonTurbulence",
            "RkeTwoLayerTurbModel",
            "WallDistanceModel",
            "KeTwoLayerAllYplusWallTreatment",
            "SegregatedFluidTemperatureModel",
            "HeatExchangerModel",
            "PolynomialDensityModel",
            "EffectiveViscosityModel",
            "GravityModel",
            "VolumePorosityModel",
        ],
        "numerics_from_sim": {
            "flow_upwind_option": 1,
            "turbulence_upwind_option": 1,
            "bounded_central_upwind_factor": 0.15,
            "dissipation_factor": 0.5,
            "secondary_gradient_option": 0,
            "limit_grad_var_by_beta": True,
            "use_tvb_gradient_limiting": False,
            "max_reconstruction_coefficient": 1,
        },
        "latent_scales": {
            "tke_scale": tke_scale,
            "tdr_scale": tdr_scale,
            "temperature_scale": temperature_scale,
            "k_residual_scale": k_residual_scale,
            "epsilon_residual_scale": epsilon_residual_scale,
            "energy_scale": energy_scale,
        },
        "limitations": [
            "The current EnSight export provides supervised labels for velocity and pressure only.",
            "WallDistance, TurbulentViscosity, Tke, Tdr, and Temperature are latent fields unless exported separately.",
            "The all-y+ wall-function constants are recorded, but exact wall-law residuals require wall-distance and wall-face data.",
        ],
    }
    (out_dir / "starccm_pinn_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
