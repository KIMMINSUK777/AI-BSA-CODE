#!/usr/bin/env python3
"""
Physics-only fine-tuning for the STAR-CCM-informed 3D PINN.

This script starts from a supervised checkpoint produced by
train_pinn_3d_starccm_rke_all_yplus_supervised_physics.py, loads a new geometry
from an STL, STEP, or generated sample NPZ, and fine-tunes only with the same
STAR-informed RANS/k-epsilon/energy residuals.  No supervised u/v/w/p labels are
used.

To keep fine-tuning conservative, the loss includes:
  * physics residuals on new-geometry interior points,
  * optional output consistency with a frozen copy of the checkpoint,
  * optional parameter drift regularization from the checkpoint weights.
"""

from __future__ import annotations

import argparse
import csv
import json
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
    load_checkpoint,
    load_starccm_physics_config,
    make_loader,
    physics_residual,
    repeat_loader,
    write_loss_csv,
)


DEFAULT_OUTPUT_DIR = "/home/parsa/projects/physicsnemo-sym/outputs/finetune_3d_starccm_rke_all_yplus_physics_only"


@dataclass
class GeometrySamples:
    xyz_raw: np.ndarray
    xyz_norm: np.ndarray
    normalization_min: np.ndarray
    normalization_range: np.ndarray
    geometry_bounds: np.ndarray
    source: str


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
    mesh.merge_vertices()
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


def sample_mesh_interior(mesh, n: int, seed: int, chunk_size: int) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    if not bool(mesh.is_watertight):
        raise RuntimeError(
            "Interior physics sampling requires a watertight STL/STEP mesh. "
            "Use a watertight closed geometry or provide --geometry-npz with inside_norm/inside_raw samples."
        )
    rng = np.random.default_rng(seed)
    bounds = np.asarray(mesh.bounds, dtype=np.float32)
    accepted: list[np.ndarray] = []
    total = 0
    while total < n:
        remaining = n - total
        candidates_n = max(int(chunk_size), remaining * 3)
        candidates = rng.uniform(bounds[0], bounds[1], size=(candidates_n, 3)).astype(np.float32)
        mask = mesh.contains(candidates)
        pts = candidates[mask]
        if pts.shape[0] == 0:
            continue
        pts = pts[:remaining]
        accepted.append(pts)
        total += int(pts.shape[0])
        print(f"[geometry] sampled interior {total}/{n}", flush=True)
    return np.vstack(accepted).astype(np.float32)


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
) -> GeometrySamples:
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
                raise KeyError(f"{path} must contain inside_norm/inside_raw or xyz_norm/xyz_raw. Keys: {data.files}")

            if "normalization_min" in data and "normalization_range" in data:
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
        xyz_raw = sample_mesh_interior(mesh, n=int(n_inside), seed=seed, chunk_size=interior_chunk_size)
        norm_min, norm_range = compute_normalization_from_points(np.asarray(mesh.vertices, dtype=np.float32), normalization)
        xyz_norm = normalize_points(xyz_raw, norm_min, norm_range)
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


def parameter_drift_loss(model: torch.nn.Module, reference: dict[str, torch.Tensor]) -> torch.Tensor:
    pieces = []
    for name, param in model.named_parameters():
        if name in reference:
            pieces.append(torch.mean((param - reference[name]).square()))
    if not pieces:
        return next(model.parameters()).new_tensor(0.0)
    return torch.stack(pieces).mean()


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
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
    device = next(model.parameters()).device
    model.eval()
    loader = make_loader(data.xyz_norm, batch_size=batch_size, workers=workers, shuffle=False)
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


def prepare_case4_pressure_boxes(
    xyz: np.ndarray,
    inlet_center: list[float] | tuple[float, ...] | np.ndarray,
    outlet_center: list[float] | tuple[float, ...] | np.ndarray,
    box_half_widths: list[float] | tuple[float, ...] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    inlet_center_arr = np.asarray(inlet_center, dtype=np.float32).reshape(1, 3)
    outlet_center_arr = np.asarray(outlet_center, dtype=np.float32).reshape(1, 3)
    box_half_widths_arr = np.asarray(box_half_widths, dtype=np.float32).reshape(1, 3)

    # CASE4 STEP coordinates are in mm, while the original config stores the
    # port centers in m. Scale the configured pressure boxes to the geometry
    # coordinate system so the sparse shortcut/bridge points are not pulled into
    # broad end-slab averaging.
    geometry_span = float(np.max(np.ptp(xyz, axis=0)))
    configured_span = float(
        max(
            np.max(np.abs(inlet_center_arr)),
            np.max(np.abs(outlet_center_arr)),
            np.max(np.abs(box_half_widths_arr)),
        )
    )
    scale = 1000.0 if geometry_span > 100.0 and configured_span < 10.0 else 1.0
    if scale != 1.0:
        inlet_center_arr = inlet_center_arr * scale
        outlet_center_arr = outlet_center_arr * scale
        box_half_widths_arr = box_half_widths_arr * scale
        print(
            "[pressure_drop] CASE4 temporary filter scaled configured pressure boxes by 1000 "
            "to match STEP mm coordinates.",
            flush=True,
        )
    return inlet_center_arr, outlet_center_arr, box_half_widths_arr, scale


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
        inlet_center_arr, outlet_center_arr, box_half_widths_arr, pressure_box_scale = prepare_case4_pressure_boxes(
            xyz,
            inlet_center,
            outlet_center,
            box_half_widths,
        )
        if np.any(box_half_widths_arr <= 0.0):
            raise ValueError(f"pressure_drop box_half_widths must be positive, got {box_half_widths}")
        inlet_mask = (np.abs(xyz - inlet_center_arr) <= box_half_widths_arr).all(axis=1)
        outlet_mask = (np.abs(xyz - outlet_center_arr) <= box_half_widths_arr).all(axis=1)
        mode = "case4_filtered_coordinate_boxes"
        requested_box_counts = (int(np.count_nonzero(inlet_mask)), int(np.count_nonzero(outlet_mask)))
        if requested_box_counts[0] == 0 or requested_box_counts[1] == 0:
            raise ValueError(
                "CASE4 pressure filter selected no points inside the configured port boxes: "
                f"inlet_n={requested_box_counts[0]} outlet_n={requested_box_counts[1]} "
                f"scaled_inlet_center={inlet_center_arr.reshape(-1).tolist()} "
                f"scaled_outlet_center={outlet_center_arr.reshape(-1).tolist()} "
                f"scaled_box_half_widths={box_half_widths_arr.reshape(-1).tolist()}. "
                "Not falling back to broad axis slabs because those include the shortcut points."
            )
    else:
        pressure_box_scale = 1.0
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
                "inlet_center": "" if inlet_center is None else [float(x) for x in inlet_center_arr.reshape(-1)],
                "outlet_center": "" if outlet_center is None else [float(x) for x in outlet_center_arr.reshape(-1)],
                "box_half_widths": "" if box_half_widths is None else [float(x) for x in box_half_widths_arr.reshape(-1)],
                "pressure_box_scale_applied": pressure_box_scale,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a STAR-CCM-informed 3D PINN on new geometry using physics only.")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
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
    parser.add_argument("--step-tessellation-tolerance", type=float, default=None)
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
    parser.add_argument("--consistency-warmup-steps", type=int, default=None)
    parser.add_argument("--parameter-drift-weight", type=float, default=None)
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
    seed = int(arg_or_cfg(args.seed, cfg, "custom.seed", 1234))
    np.random.seed(seed)
    torch.manual_seed(seed)

    out_dir = Path(args.output_dir or cfg_select(cfg, "custom.finetune_output_dir", DEFAULT_OUTPUT_DIR)).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_geometry_samples(
        geometry_npz=args.geometry_npz,
        stl=args.stl,
        step=args.step,
        normalization=str(arg_or_cfg(args.normalization, cfg, "custom.finetune_geometry_normalization", "isotropic")),
        n_inside=int(arg_or_cfg(args.n_inside, cfg, "custom.finetune_n_inside", 100000)),
        max_points=int(arg_or_cfg(args.max_points, cfg, "custom.finetune_max_points", 100000)),
        seed=seed,
        interior_chunk_size=int(arg_or_cfg(args.interior_chunk_size, cfg, "custom.finetune_interior_chunk_size", 200000)),
        step_tessellation_tolerance=float(
            arg_or_cfg(args.step_tessellation_tolerance, cfg, "custom.step_tessellation_tolerance", 1.0e-3)
        ),
    )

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
    model = build_model(output_dim, hidden, layers, activation, fourier_features, fourier_max_frequency, device)
    reference_model = build_model(output_dim, hidden, layers, activation, fourier_features, fourier_max_frequency, device)
    model.load_state_dict(ckpt["model"])
    reference_model.load_state_dict(ckpt["model"])
    reference_model.eval()
    for param in reference_model.parameters():
        param.requires_grad_(False)

    reference_params = {name: param.detach().clone() for name, param in model.named_parameters()}
    label_mean_np = np.asarray(ckpt["label_mean"], dtype=np.float32)
    label_scale_np = np.asarray(ckpt["label_scale"], dtype=np.float32)
    label_mean = torch.tensor(label_mean_np, dtype=torch.float32, device=device)
    label_scale = torch.tensor(label_scale_np, dtype=torch.float32, device=device)
    inv_range = torch.tensor(1.0 / np.maximum(data.normalization_range, 1.0e-12), dtype=torch.float32, device=device)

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
        "consistency": float(arg_or_cfg(args.consistency_weight, cfg, "custom.finetune_consistency_weight", 0.1)),
        "parameter_drift": float(arg_or_cfg(args.parameter_drift_weight, cfg, "custom.finetune_parameter_drift_weight", 1.0e-4)),
    }
    physics_warmup_steps = int(arg_or_cfg(args.physics_warmup_steps, cfg, "custom.finetune_physics_warmup_steps", 2000))
    consistency_warmup_steps = int(arg_or_cfg(args.consistency_warmup_steps, cfg, "custom.finetune_consistency_warmup_steps", 0))
    physics_batch_size = int(arg_or_cfg(args.physics_batch_size, cfg, "batch_size.physics", 2048))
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

    # Use checkpoint latent scales when available so latent k/epsilon/T decode exactly
    # as in the supervised run; fall back to the original auto-scaling rule.
    latent_scales = ckpt.get("latent_scales", {}) if isinstance(ckpt, dict) else {}
    characteristic_u = max(float(np.linalg.norm(label_mean_np[:3])), float(np.max(label_scale_np[:3])), 1.0e-6)
    characteristic_l = max(float(np.min(data.normalization_range)), 1.0e-6)
    pressure_span = max(float(label_scale_np[3]), 1.0)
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
        plot_fields(pred_data, out_dir, plot_max_points)
        return

    physics_loader = repeat_loader(make_loader(data.xyz_norm, batch_size=physics_batch_size, workers=workers, shuffle=True))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler_gamma = float(arg_or_cfg(args.scheduler_gamma, cfg, "custom.finetune_scheduler_gamma", cfg_select(cfg, "scheduler.gamma", 1.0)))
    scheduler_step_every = int(arg_or_cfg(args.scheduler_step_every, cfg, "scheduler.step_every", 100))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=scheduler_gamma)

    print(
        "[finetune] "
        f"checkpoint={ckpt_path} output={output_checkpoint} steps={max_steps} device={device} n={data.xyz_norm.shape[0]} "
        f"lr={lr} hidden={hidden} layers={layers} activation={activation} fourier={fourier_features} "
        f"weights={weights} warmup={physics_warmup_steps} consistency_warmup={consistency_warmup_steps} "
        f"rho_ref={rho:.6g} nu_ref={nu:.6g} tke_scale={tke_scale:.6g} tdr_scale={tdr_scale:.6g} "
        f"temperature_scale={temperature_scale:.6g} continuity_scale={continuity_scale:.6g} "
        f"momentum_scale={momentum_scale:.6g}",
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
        if consistency_warmup_steps <= 0:
            consistency_scale = 1.0
        else:
            ramp = min(1.0, float(step_idx) / float(max(1, consistency_warmup_steps)))
            consistency_scale = ramp * ramp * (3.0 - 2.0 * ramp)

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

        with torch.no_grad():
            reference_out = reference_model(physics_coords)
        current_out = model(physics_coords)
        consistency_loss = torch.mean((current_out - reference_out).square())
        drift_loss = parameter_drift_loss(model, reference_params)

        loss = physics_scale * weights["continuity"] * pde_terms["continuity"]
        loss = loss + physics_scale * weights["momentum"] * momentum_loss
        loss = loss + physics_scale * turbulence_loss
        loss = loss + physics_scale * thermal_loss
        loss = loss + physics_scale * auxiliary_loss
        loss = loss + consistency_scale * weights["consistency"] * consistency_loss
        loss = loss + weights["parameter_drift"] * drift_loss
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
                "consistency": float(consistency_loss.detach().cpu()),
                "parameter_drift": float(drift_loss.detach().cpu()),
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
                "consistency_scale": float(consistency_scale),
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_s": float(time.time() - t0),
            }
            history.append(row)
            print(
                "[finetune] "
                f"step={step_idx} loss={row['loss']:.4e} cont={row['continuity']:.3e} "
                f"mom=({row['momentum_x']:.3e},{row['momentum_y']:.3e},{row['momentum_z']:.3e}) "
                f"k={row['k_equation']:.3e} eps={row['epsilon_equation']:.3e} T={row['energy']:.3e} "
                f"cons={row['consistency']:.3e} drift={row['parameter_drift']:.3e} "
                f"physics_scale={physics_scale:.3f} lr={row['lr']:.3e}",
                flush=True,
            )
            write_loss_csv(out_dir / "physics_only_finetune_loss_history.csv", history)

        if inference_every > 0 and step_idx % inference_every == 0 and step_idx != max_steps:
            step_dir = out_dir / f"inference_step_{step_idx:08d}"
            pred_data = run_inference(
                model,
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
            plot_fields(pred_data, step_dir, plot_max_points)

    torch.save(
        {
            "model": model.state_dict(),
            "normalization_min": data.normalization_min,
            "normalization_range": data.normalization_range,
            "geometry_bounds": data.geometry_bounds,
            "label_mean": label_mean_np,
            "label_scale": label_scale_np,
            "source_checkpoint": str(ckpt_path),
            "source_geometry": data.source,
            "args": vars(args),
            "steady": True,
            "dim": 3,
            "output_order": OUTPUT_NAMES,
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
                "parameter_drift_weight": weights["parameter_drift"],
            },
        },
        output_checkpoint,
    )
    print(f"[finetune] wrote checkpoint {output_checkpoint}", flush=True)
    write_loss_csv(out_dir / "physics_only_finetune_loss_history.csv", history)

    pred_data = run_inference(
        model,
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
    plot_fields(pred_data, out_dir, plot_max_points)
    meta = {
        "mode": "physics_only_finetune",
        "source_checkpoint": str(ckpt_path),
        "output_checkpoint": str(output_checkpoint),
        "source_geometry": data.source,
        "num_points": int(data.xyz_norm.shape[0]),
        "normalization_min": data.normalization_min.tolist(),
        "normalization_range": data.normalization_range.tolist(),
        "geometry_bounds": data.geometry_bounds.tolist(),
        "losses_enabled": weights,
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
            "The checkpoint label_mean/label_scale are reused to preserve the original physical output units.",
            "The new geometry normalization_range is used for spatial derivatives in the physics residual.",
            "Output consistency and parameter drift penalties keep the model close to the supervised checkpoint.",
        ],
    }
    (out_dir / "physics_only_finetune_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
