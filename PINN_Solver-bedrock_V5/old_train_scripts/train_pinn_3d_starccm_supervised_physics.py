#!/usr/bin/env python3
"""
Deterministic 3D PINN for the CASE4 StarCCM result set.

The model is steady-state only: inputs are x/y/z and outputs are u/v/w/p.
Training combines two losses:
  1. supervised loss against StarCCM cell-centered velocity and pressure labels
  2. steady incompressible Navier-Stokes residual loss on the same cell centers

The StarCCM EnSight Gold export is read with VTK so the labels stay aligned with
the true cell centers used by STAR-CCM+.
"""

from __future__ import annotations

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
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    VTK_OK = True
except Exception:
    vtk = None
    vtk_to_numpy = None
    VTK_OK = False


DEFAULT_CASE = "/home/parsa/projects/physicsnemo-sym/data/starccm-results/CASE4_4p3T__Study_Data_P_V.case"
DEFAULT_CONFIG = "/home/parsa/projects/physicsnemo-sym/conf/config_3d_starccm_supervised_physics.yaml"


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
    )


def first_grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]


def denormalized_output(
    model: nn.Module,
    coords: torch.Tensor,
    label_mean: torch.Tensor,
    label_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out_norm = model(coords)
    out = out_norm * label_scale.view(1, 4) + label_mean.view(1, 4)
    return out_norm, out[:, 0:1], out[:, 1:2], out[:, 2:3], out[:, 3:4]


def raw_grad(y: torch.Tensor, coords_norm: torch.Tensor, inv_range: torch.Tensor) -> torch.Tensor:
    return first_grad(y, coords_norm) * inv_range.view(1, 3)


def raw_divergence(flux: list[torch.Tensor], coords_norm: torch.Tensor, inv_range: torch.Tensor) -> torch.Tensor:
    return sum(first_grad(component, coords_norm)[:, i : i + 1] * inv_range[i] for i, component in enumerate(flux))


def physics_residual(
    model: nn.Module,
    coords_norm: torch.Tensor,
    inv_range: torch.Tensor,
    label_mean: torch.Tensor,
    label_scale: torch.Tensor,
    nu: float,
    rho: float,
    friction_factor: float,
    continuity_scale: float,
    momentum_scale: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    coords = coords_norm.detach().clone().requires_grad_(True)
    _, u, v, w, p = denormalized_output(model, coords, label_mean, label_scale)

    grad_u = raw_grad(u, coords, inv_range)
    grad_v = raw_grad(v, coords, inv_range)
    grad_w = raw_grad(w, coords, inv_range)
    grad_p = raw_grad(p, coords, inv_range)
    u_x, u_y, u_z = grad_u[:, 0:1], grad_u[:, 1:2], grad_u[:, 2:3]
    v_x, v_y, v_z = grad_v[:, 0:1], grad_v[:, 1:2], grad_v[:, 2:3]
    w_x, w_y, w_z = grad_w[:, 0:1], grad_w[:, 1:2], grad_w[:, 2:3]
    p_x, p_y, p_z = grad_p[:, 0:1], grad_p[:, 1:2], grad_p[:, 2:3]

    continuity = u_x + v_y + w_z
    u_diff = raw_divergence([float(nu) * u_x, float(nu) * u_y, float(nu) * u_z], coords, inv_range)
    v_diff = raw_divergence([float(nu) * v_x, float(nu) * v_y, float(nu) * v_z], coords, inv_range)
    w_diff = raw_divergence([float(nu) * w_x, float(nu) * w_y, float(nu) * w_z], coords, inv_range)
    speed = torch.sqrt(u.square() + v.square() + w.square() + 1.0e-12)
    mom_x = u * u_x + v * u_y + w * u_z + p_x / float(rho) - u_diff + float(friction_factor) * speed * u
    mom_y = u * v_x + v * v_y + w * v_z + p_y / float(rho) - v_diff + float(friction_factor) * speed * v
    mom_z = u * w_x + v * w_y + w * w_z + p_z / float(rho) - w_diff + float(friction_factor) * speed * w

    cont_norm = continuity / float(max(continuity_scale, 1.0e-12))
    mom_x_norm = mom_x / float(max(momentum_scale, 1.0e-12))
    mom_y_norm = mom_y / float(max(momentum_scale, 1.0e-12))
    mom_z_norm = mom_z / float(max(momentum_scale, 1.0e-12))
    terms = {
        "continuity": torch.mean(cont_norm.square()),
        "momentum_x": torch.mean(mom_x_norm.square()),
        "momentum_y": torch.mean(mom_y_norm.square()),
        "momentum_z": torch.mean(mom_z_norm.square()),
        "continuity_raw": torch.mean(continuity.square()),
        "momentum_x_raw": torch.mean(mom_x.square()),
        "momentum_y_raw": torch.mean(mom_y.square()),
        "momentum_z_raw": torch.mean(mom_z.square()),
    }
    return terms["continuity"] + terms["momentum_x"] + terms["momentum_y"] + terms["momentum_z"], terms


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
    rho: float,
    save_npz: bool,
) -> dict[str, np.ndarray]:
    device = next(model.parameters()).device
    model.eval()
    loader = make_loader(data.xyz_norm, batch_size=batch_size, workers=workers, shuffle=False)
    pred_parts = []
    for (coords,) in loader:
        coords = coords.to(device, non_blocking=True)
        out_norm = model(coords)
        out = out_norm * label_scale.view(1, 4) + label_mean.view(1, 4)
        pred_parts.append(out.cpu().numpy())
    pred = np.concatenate(pred_parts, axis=0).astype(np.float32)
    speed = np.linalg.norm(pred[:, :3], axis=1).astype(np.float32)
    true_speed = np.linalg.norm(data.y_raw[:, :3], axis=1).astype(np.float32)
    rho_np = np.float32(rho)
    dynamic_pressure = (0.5 * rho_np * speed * speed).astype(np.float32)
    true_dynamic_pressure = (0.5 * rho_np * true_speed * true_speed).astype(np.float32)
    total_pressure = (pred[:, 3] + dynamic_pressure).astype(np.float32)
    true_total_pressure = (data.y_raw[:, 3] + true_dynamic_pressure).astype(np.float32)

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
        "true_u": data.y_raw[:, 0],
        "true_v": data.y_raw[:, 1],
        "true_w": data.y_raw[:, 2],
        "true_p": data.y_raw[:, 3],
        "true_static_pressure": data.y_raw[:, 3],
        "true_dynamic_pressure": true_dynamic_pressure,
        "true_total_pressure": true_total_pressure,
        "true_speed_uvw": true_speed,
        "normalization_min": data.normalization_min,
        "normalization_range": data.normalization_range,
        "geometry_bounds": data.geometry_bounds,
        "label_mean": data.label_mean,
        "label_scale": data.label_scale,
        "block_name": np.asarray(data.block_name),
        "transient": np.asarray(False),
    }
    if save_npz:
        out_npz = out_dir / "starccm_pinn_prediction.npz"
        np.savez_compressed(out_npz, **pred_data)
        print(f"[infer] wrote {out_npz}", flush=True)
    else:
        print("[infer] skipped starccm_pinn_prediction.npz because save_npz=false", flush=True)
    write_summary_csv(out_dir / "starccm_pinn_prediction_summary.csv", data.y_raw, pred)
    return pred_data


def plot_fields(data: dict[str, np.ndarray], out_dir: Path, max_points: int) -> None:
    xyz = np.asarray(data["xyz_raw"], dtype=np.float32)
    fields = {
        "pred_speed_uvw": np.asarray(data["speed_uvw"], dtype=np.float32),
        "true_speed_uvw": np.asarray(data["true_speed_uvw"], dtype=np.float32),
        "speed_abs_error": np.abs(np.asarray(data["speed_uvw"], dtype=np.float32) - np.asarray(data["true_speed_uvw"], dtype=np.float32)),
        "pred_static_pressure": np.asarray(data["static_pressure"], dtype=np.float32),
        "true_static_pressure": np.asarray(data.get("true_static_pressure", data["true_p"]), dtype=np.float32),
        "pressure_abs_error": np.abs(np.asarray(data["static_pressure"], dtype=np.float32) - np.asarray(data["true_p"], dtype=np.float32)),
        "pred_total_pressure": np.asarray(data["total_pressure"], dtype=np.float32),
        "true_total_pressure": np.asarray(data["true_total_pressure"], dtype=np.float32),
        "total_pressure_abs_error": np.abs(np.asarray(data["total_pressure"], dtype=np.float32) - np.asarray(data["true_total_pressure"], dtype=np.float32)),
        "pred_u": np.asarray(data["u"], dtype=np.float32),
        "true_u": np.asarray(data["true_u"], dtype=np.float32),
        "u_abs_error": np.abs(np.asarray(data["u"], dtype=np.float32) - np.asarray(data["true_u"], dtype=np.float32)),
        "pred_v": np.asarray(data["v"], dtype=np.float32),
        "true_v": np.asarray(data["true_v"], dtype=np.float32),
        "v_abs_error": np.abs(np.asarray(data["v"], dtype=np.float32) - np.asarray(data["true_v"], dtype=np.float32)),
        "pred_w": np.asarray(data["w"], dtype=np.float32),
        "true_w": np.asarray(data["true_w"], dtype=np.float32),
        "w_abs_error": np.abs(np.asarray(data["w"], dtype=np.float32) - np.asarray(data["true_w"], dtype=np.float32)),
    }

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
    seed = int(arg_or_cfg(args.seed, cfg, "custom.seed", 1234))
    np.random.seed(seed)
    torch.manual_seed(seed)

    out_dir = Path(
        args.output_dir or cfg_select(cfg, "custom.output_dir", "/home/parsa/projects/physicsnemo-sym/outputs/train_3d_starccm_supervised_physics")
    ).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_starccm_labels(
        case_file=str(arg_or_cfg(args.case_file, cfg, "custom.case_file", DEFAULT_CASE)),
        cache_npz=arg_or_cfg(args.cache_npz, cfg, "custom.cache_npz", str(out_dir / "starccm_volume_labels_cache.npz")),
        block_id=int(arg_or_cfg(args.block_id, cfg, "custom.block_id", 0)),
        max_points=int(arg_or_cfg(args.max_label_points, cfg, "custom.max_label_points", 500000)),
        seed=seed,
        rebuild_cache=bool(args.rebuild_cache),
        geometry_filter_tolerance=float(
            arg_or_cfg(args.geometry_filter_tolerance, cfg, "custom.geometry_filter_tolerance", 1.0e-6)
        ),
    )

    max_steps = int(arg_or_cfg(args.max_steps, cfg, "training.max_steps", 20000))
    print_every = int(arg_or_cfg(args.print_every, cfg, "training.print_stats_freq", 100))
    lr = float(arg_or_cfg(args.lr, cfg, "optimizer.lr", 1.0e-4))
    hidden = int(arg_or_cfg(args.hidden, cfg, "arch.fully_connected.layer_size", 256))
    layers = int(arg_or_cfg(args.layers, cfg, "arch.fully_connected.nr_layers", 6))
    activation = str(arg_or_cfg(args.activation, cfg, "arch.fully_connected.activation_fn", "silu"))
    fourier_features = int(arg_or_cfg(args.fourier_features, cfg, "custom.fourier_features", 0))
    fourier_max_frequency = float(arg_or_cfg(args.fourier_max_frequency, cfg, "custom.fourier_max_frequency", 16.0))
    nu = float(arg_or_cfg(args.nu, cfg, "custom.nu", 7.0e-5))
    rho = float(arg_or_cfg(args.rho, cfg, "custom.rho", 1.0))
    friction_factor = float(arg_or_cfg(args.friction_factor, cfg, "custom.friction_factor", 0.0))
    weights = {
        "data": float(arg_or_cfg(args.data_weight, cfg, "custom.data_weight", 1.0)),
        "continuity": float(arg_or_cfg(args.continuity_weight, cfg, "custom.continuity_weight", 1.0)),
        "momentum": float(arg_or_cfg(args.momentum_weight, cfg, "custom.momentum_weight", 1.0)),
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
    if fourier_features > 0:
        model = FourierFeatureMLP(
            3,
            4,
            hidden=hidden,
            layers=layers,
            activation=activation,
            num_frequencies=fourier_features,
            max_frequency=fourier_max_frequency,
        ).to(device)
    else:
        model = MLP(3, 4, hidden=hidden, layers=layers, activation=activation).to(device)
    label_mean = torch.tensor(data.label_mean, dtype=torch.float32, device=device)
    label_scale = torch.tensor(data.label_scale, dtype=torch.float32, device=device)
    inv_range = torch.tensor(1.0 / np.maximum(data.normalization_range, 1.0e-12), dtype=torch.float32, device=device)
    speed = np.linalg.norm(data.y_raw[:, :3], axis=1)
    characteristic_u = max(float(np.percentile(speed, 95)), 1.0e-6)
    characteristic_l = max(float(np.min(data.normalization_range)), 1.0e-6)
    pressure_span = max(float(np.percentile(data.y_raw[:, 3], 95) - np.percentile(data.y_raw[:, 3], 5)), 1.0)
    continuity_scale = characteristic_u / characteristic_l
    momentum_scale = characteristic_u * characteristic_u / characteristic_l + pressure_span / max(rho * characteristic_l, 1.0e-12)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else out_dir / "starccm_pinn_model.pt"

    if args.eval_only:
        ckpt = load_checkpoint(checkpoint_path, device)
        model.load_state_dict(ckpt["model"])
        print(f"[eval] loaded {checkpoint_path}", flush=True)
        pred_data = run_inference(
            model,
            data,
            inference_batch,
            workers,
            out_dir,
            label_mean,
            label_scale,
            rho=rho,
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
        f"steps={max_steps} device={device} n={data.xyz_norm.shape[0]} block={data.block_name!r} "
        f"lr={lr} hidden={hidden} layers={layers} activation={activation} fourier={fourier_features} "
        f"fourier_max_frequency={fourier_max_frequency} nu={nu} rho={rho} weights={weights} "
        f"data_pretrain_steps={data_pretrain_steps} physics_warmup_steps={physics_warmup_steps} "
        f"continuity_scale={continuity_scale:.6g} momentum_scale={momentum_scale:.6g} "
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
        data_loss = torch.mean((pred_norm - target).square())

        (physics_coords,) = next(physics_loader)
        physics_coords = physics_coords.to(device, non_blocking=True)
        _, pde_terms = physics_residual(
            model,
            physics_coords,
            inv_range,
            label_mean,
            label_scale,
            nu=nu,
            rho=rho,
            friction_factor=friction_factor,
            continuity_scale=continuity_scale,
            momentum_scale=momentum_scale,
        )
        momentum_loss = pde_terms["momentum_x"] + pde_terms["momentum_y"] + pde_terms["momentum_z"]
        loss = weights["data"] * data_loss
        loss = loss + physics_scale * weights["continuity"] * pde_terms["continuity"]
        loss = loss + physics_scale * weights["momentum"] * momentum_loss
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
                "continuity_raw": float(pde_terms["continuity_raw"].detach().cpu()),
                "momentum_x_raw": float(pde_terms["momentum_x_raw"].detach().cpu()),
                "momentum_y_raw": float(pde_terms["momentum_y_raw"].detach().cpu()),
                "momentum_z_raw": float(pde_terms["momentum_z_raw"].detach().cpu()),
                "physics_scale": float(physics_scale),
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_s": float(time.time() - t0),
            }
            history.append(row)
            print(
                "[train] "
                f"step={step} loss={row['loss']:.4e} data={row['data']:.3e} cont={row['continuity']:.3e} "
                f"mom=({row['momentum_x']:.3e},{row['momentum_y']:.3e},{row['momentum_z']:.3e}) "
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
                data,
                inference_batch,
                workers,
                step_dir,
                label_mean,
                label_scale,
                rho=rho,
                save_npz=save_npz,
            )
            plot_fields(pred_data, step_dir, plot_max_points)

    torch.save(
        {
            "model": model.state_dict(),
            "normalization_min": data.normalization_min,
            "normalization_range": data.normalization_range,
            "label_mean": data.label_mean,
            "label_scale": data.label_scale,
            "block_name": data.block_name,
            "args": vars(args),
            "steady": True,
            "dim": 3,
        },
        checkpoint_path,
    )
    print(f"[train] wrote checkpoint {checkpoint_path}", flush=True)
    write_loss_csv(out_dir / "starccm_pinn_loss_history.csv", history)
    pred_data = run_inference(
        model,
        data,
        inference_batch,
        workers,
        out_dir,
        label_mean,
        label_scale,
        rho=rho,
        save_npz=save_npz,
    )
    plot_fields(pred_data, out_dir, plot_max_points)
    meta = {
        "case_file": str(arg_or_cfg(args.case_file, cfg, "custom.case_file", DEFAULT_CASE)),
        "block_name": data.block_name,
        "num_points": int(data.xyz_norm.shape[0]),
        "geometry_bounds": data.geometry_bounds.tolist(),
        "label_order": ["u", "v", "w", "p"],
        "steady": True,
        "losses_enabled": weights,
    }
    (out_dir / "starccm_pinn_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
