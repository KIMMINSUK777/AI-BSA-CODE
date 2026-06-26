# SPDX-FileCopyrightText: Copyright (c) 2023 - 2024 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

# Keep device selection user-controlled. Set CUDA_VISIBLE_DEVICES outside this
# script if a specific GPU should be selected.
# Reduce CUDA allocator fragmentation risk that can present as OOM.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import csv
import glob
import json
import re
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import trimesh
from omegaconf import OmegaConf
from sympy import Max, Symbol, sqrt

import physicsnemo.sym
import physicsnemo.sym.geometry.tessellation as tessellation_module
from physicsnemo.sym.domain import Domain
from physicsnemo.sym.domain.constraint import (
    IntegralBoundaryConstraint,
    PointwiseBoundaryConstraint,
    PointwiseConstraint,
    PointwiseInteriorConstraint,
)
from physicsnemo.sym.domain.monitor import PointwiseMonitor
from physicsnemo.sym.domain.validator import PointwiseValidator
from physicsnemo.sym.eq.pdes.basic import NormalDotVec
from physicsnemo.sym.eq.pdes.navier_stokes import NavierStokes
from physicsnemo.sym.geometry.tessellation import Tessellation
from physicsnemo.sym.hydra import PhysicsNeMoConfig, instantiate_arch, to_absolute_path
from physicsnemo.sym.key import Key
from physicsnemo.sym.node import Node
from physicsnemo.sym.solver import Solver
from physicsnemo.sym.utils.io import csv_to_dict
from physicsnemo.sym.utils.io.vtk import var_to_polyvtk

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _MATPLOTLIB_OK = True
except Exception as _matplotlib_exc:
    plt = None
    _MATPLOTLIB_OK = False
    _MATPLOTLIB_IMPORT_ERROR = _matplotlib_exc

try:
    import plotly.graph_objects as go

    _PLOTLY_OK = True
except Exception as _plotly_exc:
    go = None
    _PLOTLY_OK = False
    _PLOTLY_IMPORT_ERROR = _plotly_exc


def _patch_tessellation_sdf_compat() -> None:
    """Bridge legacy tessellation NumPy inputs to the newer torch SDF op.

    Default to winding-number sign for robust inside/outside classification on complex meshes.
    Set PN_FORCE_SDF_WINDING=0 to disable this override.
    """
    if getattr(tessellation_module, "_kait_sdf_compat_patched", False):
        return

    if not hasattr(tessellation_module, "signed_distance_field"):
        # Some PhysicsNeMo builds don't expose this symbol in
        # physicsnemo.sym.geometry.tessellation. In that case there is
        # nothing to patch and we should continue without failing.
        tessellation_module._kait_sdf_compat_patched = True
        print(
            "[stage] tessellation.signed_distance_field not found; "
            "skipping SDF compatibility patch",
            flush=True,
        )
        return

    force_winding = os.environ.get("PN_FORCE_SDF_WINDING", "1").strip().lower() not in {"0", "false", "no", "off"}
    _torch_sdf = tessellation_module.signed_distance_field

    def _signed_distance_field_compat(
        mesh_vertices,
        mesh_indices,
        input_points,
        max_dist=1e8,
        include_hit_points=False,
        use_sign_winding_number=False,
        **_,
    ):
        mesh_vertices_t = torch.as_tensor(mesh_vertices, dtype=torch.float32)
        mesh_indices_t = torch.as_tensor(mesh_indices, dtype=torch.int32).reshape(-1)
        input_points_t = torch.as_tensor(input_points, dtype=torch.float32).reshape(-1, 3)

        sdf_t, hit_points_t = _torch_sdf(
            mesh_vertices_t,
            mesh_indices_t,
            input_points_t,
            max_dist=float(max_dist),
            use_sign_winding_number=bool(use_sign_winding_number) or force_winding,
        )

        sdf = sdf_t.detach().cpu().numpy()
        hit_points = hit_points_t.detach().cpu().numpy()
        if include_hit_points:
            return sdf, hit_points
        return sdf

    tessellation_module.signed_distance_field = _signed_distance_field_compat
    tessellation_module._kait_sdf_compat_patched = True
    print(f"[stage] SDF winding-sign override active: {force_winding}", flush=True)


def _try_get_solver_step(solver) -> int | None:
    """Best-effort extraction of a step counter from common solver attributes."""
    candidate_paths = [
        ("global_step",),
        ("step",),
        ("current_step",),
        ("trainer", "global_step"),
        ("trainer", "step"),
    ]

    for path in candidate_paths:
        value = solver
        found = True
        for name in path:
            if not hasattr(value, name):
                found = False
                break
            value = getattr(value, name)
        if not found:
            continue

        # Never call callables here. Some attributes (e.g. optimizer.step)
        # are mutating methods; invoking them from heartbeat polling can
        # silently change model weights during training.
        if callable(value):
            continue

        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                value = value.item()
            else:
                continue

        if isinstance(value, (int, np.integer)):
            return int(value)

    return None


def _start_solver_heartbeat(solver, interval_s: float = 30.0):
    """Print periodic liveness updates while slv.solve() is running."""
    stop_event = threading.Event()
    started_at = time.time()

    def _heartbeat_worker():
        while not stop_event.wait(interval_s):
            elapsed = time.time() - started_at
            step = _try_get_solver_step(solver)
            step_str = f"{step}" if step is not None else "unknown"
            print(
                f"[heartbeat] solver running | elapsed={elapsed:.1f}s | step={step_str}",
                flush=True,
            )

    thread = threading.Thread(target=_heartbeat_worker, daemon=True, name="solver-heartbeat")
    thread.start()
    return stop_event, thread, started_at


def _stage_log(message: str, started_at: float):
    print(f"[stage] +{time.time() - started_at:.1f}s | {message}", flush=True)


def _safe_getcwd() -> str:
    try:
        return os.getcwd()
    except FileNotFoundError:
        # Hydra can run from ephemeral directories that disappear mid-run.
        return str(Path(__file__).resolve().parent)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if raw == "":
        return float(default)
    try:
        return float(raw)
    except ValueError:
        warnings.warn(f"Invalid float for {name}='{raw}', using default {default}")
        return float(default)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if raw == "":
        return int(default)
    try:
        return int(raw)
    except ValueError:
        warnings.warn(f"Invalid int for {name}='{raw}', using default {default}")
        return int(default)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw == "":
        return bool(default)
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    warnings.warn(f"Invalid bool for {name}='{raw}', using default {default}")
    return bool(default)


def _env_is_set(name: str) -> bool:
    return os.environ.get(name, "").strip() != ""


def _env_choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    raw = os.environ.get(name, "").strip().lower()
    if raw == "":
        return str(default)
    if raw in choices:
        return raw
    warnings.warn(
        f"Invalid value for {name}='{raw}', using default '{default}'. "
        f"Allowed: {choices}"
    )
    return str(default)


def _parse_flux_section_directions(raw: str) -> list[str]:
    """Parse PN_FLUX_SECTION_DIRECTIONS tokens.

    Example: "-x,-x,skip,-y"
    Allowed tokens: normal,+normal,-normal,+x,-x,+y,-y,+z,-z,skip
    """
    text = str(raw or "").strip()
    if text == "":
        return []
    tokens = [t.strip().lower() for t in text.split(",") if t.strip()]
    allowed = {"normal", "+normal", "-normal", "+x", "-x", "+y", "-y", "+z", "-z", "skip"}
    cleaned: list[str] = []
    for tok in tokens:
        if tok not in allowed:
            warnings.warn(
                f"Ignoring invalid PN_FLUX_SECTION_DIRECTIONS token '{tok}'. "
                f"Allowed: {sorted(allowed)}"
            )
            continue
        cleaned.append(tok)
    return cleaned


def _sanitize_flux_direction_tokens(tokens: list[object], context: str) -> list[str]:
    allowed = {"normal", "+normal", "-normal", "+x", "-x", "+y", "-y", "+z", "-z", "skip"}
    cleaned: list[str] = []
    for i, tok in enumerate(tokens):
        value = str(tok).strip().lower()
        if value == "":
            continue
        if value not in allowed:
            warnings.warn(
                f"Ignoring invalid {context}[{i}]='{tok}'. Allowed: {sorted(allowed)}"
            )
            continue
        cleaned.append(value)
    return cleaned


def _integral_index_from_path(path: str) -> int | None:
    base = os.path.basename(str(path))
    m = re.search(r"_integral_(\d+)\.stl$", base, flags=re.IGNORECASE)
    if not m:
        return None
    return int(m.group(1))


def _load_manifest_flux_section_directions(
    point_path: str,
    closed_stl_path: str | None = None,
    preferred_prefix: str | None = None,
) -> list[str]:
    """Load integral flow overrides from a splitter manifest, if available."""
    manifest_paths = sorted(glob.glob(os.path.join(point_path, "manifest*.json")))
    if not manifest_paths:
        return []

    if preferred_prefix:
        preferred_prefix_l = preferred_prefix.lower()
        manifest_paths = sorted(
            manifest_paths,
            key=lambda p: (
                0 if preferred_prefix_l in os.path.basename(p).lower() else 1,
                len(os.path.basename(p)),
                os.path.basename(p),
                p,
            ),
        )

    closed_target = str(Path(closed_stl_path).resolve()) if closed_stl_path else None
    for manifest_path in manifest_paths:
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            warnings.warn(f"Could not parse manifest '{manifest_path}': {exc}")
            continue

        out_closed = (
            payload.get("output_files", {})
            .get("closed")
        )
        if closed_target and out_closed:
            try:
                if str(Path(out_closed).resolve()) != closed_target:
                    continue
            except Exception:
                continue

        selection = payload.get("selection", {})
        section_details = selection.get("section_details")
        overrides = None
        if isinstance(section_details, dict):
            overrides = section_details.get("integral_flow_overrides")
        if not isinstance(overrides, list):
            integral_selection = selection.get("integral_selection")
            if isinstance(integral_selection, dict):
                overrides = integral_selection.get("integral_flow_overrides")
        if not isinstance(overrides, list):
            continue

        cleaned = _sanitize_flux_direction_tokens(
            overrides,
            context=f"integral_flow_overrides@{os.path.basename(manifest_path)}",
        )
        if not cleaned:
            continue

        print(
            f"[stage] loaded manifest integral flow overrides from {manifest_path}: {cleaned}",
            flush=True,
        )
        return cleaned

    return []


def _resolve_stl_paths(
    point_path: str,
    preferred_prefix: str | None = None,
    explicit_closed_stl: str | None = None,
) -> dict[str, str]:
    """Resolve required inlet/outlet/noslip/closed STL files without name hardcoding."""
    keys = ("inlet", "outlet", "noslip", "closed")
    resolved: dict[str, str] = {}
    preferred_prefix = str(preferred_prefix or "").strip()

    for key in keys:
        name_candidates = [key]
        if key == "noslip":
            # Common alternate naming for no-slip boundary.
            name_candidates.append("wall")

        if preferred_prefix:
            prefixed_matches = [
                os.path.join(point_path, f"{preferred_prefix}_{name}.stl")
                for name in name_candidates
                if os.path.isfile(os.path.join(point_path, f"{preferred_prefix}_{name}.stl"))
            ]
            if len(prefixed_matches) == 0:
                raise FileNotFoundError(
                    f"Missing required prefixed STL for '{key}' in {point_path}. "
                    f"Expected one of {[f'{preferred_prefix}_{n}.stl' for n in name_candidates]} "
                    f"because PN_STL_PREFIX='{preferred_prefix}'."
                )
            resolved[key] = sorted(prefixed_matches, key=lambda p: (len(os.path.basename(p)), os.path.basename(p), p))[0]
            continue

        direct_matches = [
            os.path.join(point_path, f"{name}.stl")
            for name in name_candidates
            if os.path.isfile(os.path.join(point_path, f"{name}.stl"))
        ]
        if len(direct_matches) > 0:
            resolved[key] = sorted(direct_matches, key=lambda p: (len(os.path.basename(p)), os.path.basename(p), p))[0]
            continue

        pattern_matches = []
        for name in name_candidates:
            pattern_matches.extend(glob.glob(os.path.join(point_path, f"*_{name}.stl")))
        matches = sorted(set(pattern_matches))
        if len(matches) == 1:
            resolved[key] = matches[0]
            continue
        if len(matches) > 1:
            # Deterministic choice: shortest basename, then lexicographic path.
            matches_sorted = sorted(matches, key=lambda m: (len(os.path.basename(m)), os.path.basename(m), m))
            resolved[key] = matches_sorted[0]
            print(
                f"[stage] Multiple matches for {key} STL; using '{resolved[key]}' from {matches}",
                flush=True,
            )
            continue

        if key == "closed" and explicit_closed_stl and os.path.isfile(str(explicit_closed_stl)):
            resolved[key] = str(explicit_closed_stl)
            print(
                f"[stage] using explicit closed STL fallback: {resolved[key]}",
                flush=True,
            )
            continue

        raise FileNotFoundError(
            f"Missing required STL for '{key}' in {point_path}. "
            f"Expected one of {[f'{n}.stl' for n in name_candidates]} "
            f"or one of patterns {[f'*_{n}.stl' for n in name_candidates]}"
        )

    return resolved


def _resolve_optional_stl_path(point_path: str, key: str) -> str | None:
    """Resolve optional STL by key name (e.g., 'integral')."""
    direct = os.path.join(point_path, f"{key}.stl")
    if os.path.isfile(direct):
        return direct

    pattern = os.path.join(point_path, f"*_{key}.stl")
    matches = sorted(glob.glob(pattern))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        matches_sorted = sorted(matches, key=lambda m: (len(os.path.basename(m)), os.path.basename(m), m))
        chosen = matches_sorted[0]
        print(
            f"[stage] Multiple matches for optional {key} STL; using '{chosen}' from {matches}",
            flush=True,
        )
        return chosen
    return None


def _infer_stl_prefix(path: str, key: str) -> str | None:
    base = os.path.basename(path)
    suffix = f"_{key}.stl"
    if not base.endswith(suffix):
        return None
    return base[: -len(suffix)]


def _resolve_optional_stl_paths(point_path: str, key: str, preferred_prefix: str | None = None) -> list[str]:
    """Resolve optional STL list for key, preferring indexed files like *_key_0.stl.

    If preferred_prefix is provided, only that family is used when present.
    """

    def _sort_key(path: str):
        base = os.path.basename(path)
        m = re.search(rf"_{re.escape(key)}_(\d+)\.stl$", base)
        if m:
            return (0, int(m.group(1)), len(base), base, path)
        return (1, 10**9, len(base), base, path)

    seen: set[str] = set()
    resolved: list[str] = []

    if preferred_prefix:
        preferred_indexed_pattern = os.path.join(point_path, f"{preferred_prefix}_{key}_*.stl")
        preferred_single = os.path.join(point_path, f"{preferred_prefix}_{key}.stl")
        preferred_indexed = sorted(glob.glob(preferred_indexed_pattern), key=_sort_key)
        preferred_single_exists = os.path.isfile(preferred_single)
        if preferred_indexed:
            for p in preferred_indexed:
                if p not in seen:
                    seen.add(p)
                    resolved.append(p)
            return resolved
        if preferred_single_exists:
            if preferred_single not in seen:
                seen.add(preferred_single)
                resolved.append(preferred_single)
            return resolved

    indexed_pattern = os.path.join(point_path, f"*_{key}_*.stl")
    indexed_matches = sorted(glob.glob(indexed_pattern), key=_sort_key)
    if indexed_matches:
        for p in indexed_matches:
            if p not in seen:
                seen.add(p)
                resolved.append(p)
        return resolved

    single_match = _resolve_optional_stl_path(point_path, key)
    if single_match and single_match not in seen:
        seen.add(single_match)
        resolved.append(single_match)

    return resolved


def _compute_normalization_from_closed_stl(
    closed_stl_path: str,
    target_extent: float = 2.0,
) -> tuple[
    tuple[float, float, float],
    float,
    tuple[float, float, float],
    tuple[float, float, float],
]:
    """Compute center/scale so largest closed-domain extent maps to target_extent."""
    closed_mesh = trimesh.load(closed_stl_path, force="mesh", process=True)
    if not isinstance(closed_mesh, trimesh.Trimesh) or closed_mesh.vertices.shape[0] == 0:
        raise RuntimeError(f"Invalid closed STL mesh: {closed_stl_path}")

    bounds = np.asarray(closed_mesh.bounds, dtype=np.float64)
    mins = bounds[0]
    maxs = bounds[1]
    extents = maxs - mins

    center = 0.5 * (mins + maxs)
    max_extent = float(np.max(extents))
    if max_extent < 1.0e-12:
        raise RuntimeError(f"Closed STL has degenerate bounds: {closed_stl_path}")

    scale = float(target_extent) / max_extent
    mesh_centroid = np.mean(np.asarray(closed_mesh.vertices, dtype=np.float64), axis=0)

    return (
        (float(center[0]), float(center[1]), float(center[2])),
        float(scale),
        (float(mesh_centroid[0]), float(mesh_centroid[1]), float(mesh_centroid[2])),
        (float(extents[0]), float(extents[1]), float(extents[2])),
    )


def _compute_surface_area_from_stl(stl_path: str, norm_scale: float) -> float:
    """Compute normalized surface area from an STL."""
    mesh = trimesh.load(stl_path, force="mesh", process=True)
    if not isinstance(mesh, trimesh.Trimesh) or mesh.faces.shape[0] == 0:
        raise RuntimeError(f"Invalid STL mesh for area computation: {stl_path}")
    return float(mesh.area) * float(norm_scale) ** 2


def _compute_surface_xy_spans_from_stl(stl_path: str) -> tuple[float, float, float, float]:
    """Return (x_min, x_max, y_min, y_max) in raw STL coordinates."""
    mesh = trimesh.load(stl_path, force="mesh", process=True)
    if not isinstance(mesh, trimesh.Trimesh) or mesh.vertices.shape[0] == 0:
        raise RuntimeError(f"Invalid STL mesh for span computation: {stl_path}")
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    return (
        float(bounds[0, 0]),
        float(bounds[1, 0]),
        float(bounds[0, 1]),
        float(bounds[1, 1]),
    )


def _write_geometry_runtime_metadata(
    network_dir: str,
    stl_paths: dict[str, str],
    center: tuple[float, float, float],
    scale: float,
    inlet_normal: tuple[float, float, float],
    inlet_center: tuple[float, float, float],
    inlet_radius: float,
    inlet_area: float,
    fluid_centroid_raw: tuple[float, float, float],
    inlet_profile_mode: str,
    closed_extents_raw: tuple[float, float, float],
    thinness_ratio: float,
) -> None:
    """Persist geometry-dependent runtime parameters for downstream visualization/inference."""
    out_dir = Path(network_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "stl_paths": {k: str(Path(v).resolve()) for k, v in stl_paths.items()},
        "normalization": {
            "center": [float(center[0]), float(center[1]), float(center[2])],
            "scale": float(scale),
            "target_extent": 2.0,
            "closed_extents_raw": [
                float(closed_extents_raw[0]),
                float(closed_extents_raw[1]),
                float(closed_extents_raw[2]),
            ],
            "thinness_ratio_min_over_max": float(thinness_ratio),
        },
        "inlet_profile": {
            "mode": str(inlet_profile_mode),
            "normal": [float(inlet_normal[0]), float(inlet_normal[1]), float(inlet_normal[2])],
            "center_normalized": [
                float(inlet_center[0]),
                float(inlet_center[1]),
                float(inlet_center[2]),
            ],
            "radius_normalized": float(inlet_radius),
            "area_normalized": float(inlet_area),
        },
        "fluid_centroid_raw": [
            float(fluid_centroid_raw[0]),
            float(fluid_centroid_raw[1]),
            float(fluid_centroid_raw[2]),
        ],
    }

    out_path = out_dir / "geometry_runtime.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[stage] wrote runtime geometry metadata: {out_path}", flush=True)


class _ResidualFlowNet(torch.nn.Module):
    def __init__(
        self,
        base_net: torch.nn.Module,
        delta_net: torch.nn.Module,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        self.base_net = base_net
        self.delta_net = delta_net
        self.residual_scale = float(residual_scale)

    def forward(self, inputs):
        out_base = self.base_net(inputs)
        out_delta = self.delta_net(inputs)
        return {
            "u": out_base["u_base"] + self.residual_scale * out_delta["u_delta"],
            "v": out_base["v_base"] + self.residual_scale * out_delta["v_delta"],
            "w": out_base["w_base"] + self.residual_scale * out_delta["w_delta"],
            "p": out_base["p_base"] + self.residual_scale * out_delta["p_delta"],
        }


def _load_checkpoint_state(model: torch.nn.Module, cfg: PhysicsNeMoConfig) -> None:
    ckpt_name = getattr(model, "checkpoint_filename", None)
    if ckpt_name is None:
        raise RuntimeError("Eval mode requires checkpoint filename on model.")

    net_dir_candidates = []

    cfg_network_dir = str(getattr(cfg, "network_dir", "")).strip()
    if cfg_network_dir:
        net_dir_candidates.append(Path(to_absolute_path(cfg_network_dir)))

    script_output_dir = Path(__file__).resolve().parent / "outputs" / Path(__file__).stem
    net_dir_candidates.append(script_output_dir)

    seen_dirs = []
    for net_dir in net_dir_candidates:
        if net_dir in seen_dirs:
            continue
        seen_dirs.append(net_dir)
        ckpt_path = net_dir / ckpt_name
        if ckpt_path.exists():
            state = torch.load(str(ckpt_path), map_location="cpu")
            model.load_state_dict(state, strict=True)
            print(f"[OK] loaded eval checkpoint for inference: {ckpt_path}", flush=True)
            return

    searched = ", ".join(str(net_dir / ckpt_name) for net_dir in seen_dirs)
    raise FileNotFoundError(
        "Eval mode requires checkpoint, but not found. Searched: "
        + searched
    )


def ensure_eval_checkpoint_loaded(flow_net, cfg: PhysicsNeMoConfig) -> None:
    run_mode = str(getattr(cfg, "run_mode", "train")).lower()
    if run_mode != "eval":
        return

    if isinstance(flow_net, _ResidualFlowNet):
        _load_checkpoint_state(flow_net.base_net, cfg)
        _load_checkpoint_state(flow_net.delta_net, cfg)
        return

    _load_checkpoint_state(flow_net, cfg)


def _denormalize_xyz(xyz_norm: np.ndarray, center, scale: float) -> np.ndarray:
    center_arr = np.asarray(center, dtype=np.float32).reshape(1, 3)
    return (xyz_norm / float(scale)) + center_arr


def _write_3d_inference_json(
    out_json_path: str,
    xyz_norm: np.ndarray,
    xyz_raw: np.ndarray,
    fields_dict,
    point_type: np.ndarray,
    center,
    scale: float,
) -> None:
    payload = {
        "meta": {
            "dims": 3,
            "n_points": int(xyz_norm.shape[0]),
            "center_raw": [float(center[0]), float(center[1]), float(center[2])],
            "scale": float(scale),
            "point_type_map": {"wall": 1, "inside": 2, "inlet": 3, "outlet": 4},
        },
        "xyz_norm": xyz_norm.astype(np.float32).tolist(),
        "xyz_raw": xyz_raw.astype(np.float32).tolist(),
        "point_type": point_type.astype(np.int32).tolist(),
        "fields": {
            "u": fields_dict["u"].reshape(-1).astype(np.float32).tolist(),
            "v": fields_dict["v"].reshape(-1).astype(np.float32).tolist(),
            "w": fields_dict["w"].reshape(-1).astype(np.float32).tolist(),
            "p": fields_dict["p"].reshape(-1).astype(np.float32).tolist(),
        },
    }
    with open(out_json_path, "w") as f:
        json.dump(payload, f)


def run_full_geometry_inference_3d(
    cfg: PhysicsNeMoConfig,
    flow_net,
    interior_mesh,
    center,
    scale: float,
    output_stem: str,
    wall_mesh=None,
    inlet_mesh=None,
    outlet_mesh=None,
) -> None:
    custom_cfg = getattr(cfg, "custom", None)
    inf_cfg = getattr(custom_cfg, "inference", None)
    if inf_cfg is None:
        inf_cfg = getattr(cfg, "inference", None)
    n_wall = int(getattr(inf_cfg, "wall_points", getattr(inf_cfg, "boundary_points", 60000)))
    n_interior = int(getattr(inf_cfg, "interior_points", 240000))
    n_inlet = int(getattr(inf_cfg, "inlet_points", 10000))
    n_outlet = int(getattr(inf_cfg, "outlet_points", 10000))
    batch_size = int(getattr(inf_cfg, "batch_size", 65536))
    quasirandom = bool(getattr(inf_cfg, "quasirandom", False))
    enforce_wall_noslip = bool(getattr(inf_cfg, "enforce_wall_noslip", True))
    include_ports = bool(getattr(inf_cfg, "include_ports", True))

    if wall_mesh is None:
        raise ValueError("wall_mesh is required for split-STL inference.")

    wall = wall_mesh.sample_boundary(n_wall, quasirandom=quasirandom)
    inside = interior_mesh.sample_interior(n_interior, quasirandom=quasirandom)

    xyz_wall = np.concatenate(
        [wall["x"], wall["y"], wall["z"]], axis=1
    ).astype(np.float32)
    xyz_inside = np.concatenate(
        [inside["x"], inside["y"], inside["z"]], axis=1
    ).astype(np.float32)
    xyz_parts = [xyz_wall, xyz_inside]
    type_parts = [
        np.full((xyz_wall.shape[0],), 1, dtype=np.int32),  # wall
        np.full((xyz_inside.shape[0],), 2, dtype=np.int32),  # inside
    ]

    if include_ports and inlet_mesh is not None and n_inlet > 0:
        inlet = inlet_mesh.sample_boundary(n_inlet, quasirandom=quasirandom)
        xyz_inlet = np.concatenate([inlet["x"], inlet["y"], inlet["z"]], axis=1).astype(np.float32)
        xyz_parts.append(xyz_inlet)
        type_parts.append(np.full((xyz_inlet.shape[0],), 3, dtype=np.int32))  # inlet

    if include_ports and outlet_mesh is not None and n_outlet > 0:
        outlet = outlet_mesh.sample_boundary(n_outlet, quasirandom=quasirandom)
        xyz_outlet = np.concatenate([outlet["x"], outlet["y"], outlet["z"]], axis=1).astype(np.float32)
        xyz_parts.append(xyz_outlet)
        type_parts.append(np.full((xyz_outlet.shape[0],), 4, dtype=np.int32))  # outlet

    xyz_all = np.vstack(xyz_parts).astype(np.float32)
    point_type = np.concatenate(type_parts, axis=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flow_net = flow_net.to(device).eval()

    n = int(xyz_all.shape[0])
    pred = {
        "u": np.zeros((n,), dtype=np.float32),
        "v": np.zeros((n,), dtype=np.float32),
        "w": np.zeros((n,), dtype=np.float32),
        "p": np.zeros((n,), dtype=np.float32),
    }

    with torch.no_grad():
        for s0 in range(0, n, batch_size):
            s1 = min(s0 + batch_size, n)
            out = flow_net(
                {
                    "x": torch.from_numpy(xyz_all[s0:s1, 0:1]).to(device),
                    "y": torch.from_numpy(xyz_all[s0:s1, 1:2]).to(device),
                    "z": torch.from_numpy(xyz_all[s0:s1, 2:3]).to(device),
                }
            )
            pred["u"][s0:s1] = out["u"].detach().cpu().numpy().reshape(-1)
            pred["v"][s0:s1] = out["v"].detach().cpu().numpy().reshape(-1)
            pred["w"][s0:s1] = out["w"].detach().cpu().numpy().reshape(-1)
            pred["p"][s0:s1] = out["p"].detach().cpu().numpy().reshape(-1)

    if enforce_wall_noslip:
        wall_mask = point_type == 1
        pred["u"][wall_mask] = 0.0
        pred["v"][wall_mask] = 0.0
        pred["w"][wall_mask] = 0.0

    xyz_raw = _denormalize_xyz(xyz_all, center=center, scale=scale).astype(np.float32)

    if bool(getattr(inf_cfg, "save_json", True)):
        out_json = output_stem + "_pred_flow_steady_3d.json"
        _write_3d_inference_json(
            out_json_path=out_json,
            xyz_norm=xyz_all,
            xyz_raw=xyz_raw,
            fields_dict=pred,
            point_type=point_type,
            center=center,
            scale=scale,
        )
        print(f"[OK] wrote 3D inference json to: {out_json}", flush=True)

    if bool(getattr(inf_cfg, "save_npz", True)):
        out_npz = output_stem + "_pred_flow_steady_3d.npz"
        np.savez(
            out_npz,
            xyz_norm=xyz_all,
            xyz_raw=xyz_raw,
            point_type=point_type.astype(np.int32),
            u=pred["u"].astype(np.float32),
            v=pred["v"].astype(np.float32),
            w=pred["w"].astype(np.float32),
            p=pred["p"].astype(np.float32),
        )
        print(f"[OK] wrote 3D inference npz to: {out_npz}", flush=True)

    if bool(getattr(inf_cfg, "save_vtk", True)):
        out_vtk = output_stem + "_pred_flow_steady_3d"
        var_to_polyvtk(
            {
                "x": xyz_raw[:, 0:1].astype(np.float32),
                "y": xyz_raw[:, 1:2].astype(np.float32),
                "z": xyz_raw[:, 2:3].astype(np.float32),
                "u": pred["u"][:, None].astype(np.float32),
                "v": pred["v"][:, None].astype(np.float32),
                "w": pred["w"][:, None].astype(np.float32),
                "p": pred["p"][:, None].astype(np.float32),
                "point_type": point_type[:, None].astype(np.int32),
            },
            out_vtk,
        )
        print(f"[OK] wrote 3D inference vtk to: {out_vtk}.vtp", flush=True)


def _compute_inlet_profile_from_stl(
    inlet_stl_path: str,
    closed_stl_path: str,
    norm_center: tuple[float, float, float],
    norm_scale: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float]:
    """Estimate inlet center/normal/radius from STL and map center into normalized coords."""
    inlet_mesh = trimesh.load(inlet_stl_path, force="mesh", process=True)
    closed_mesh = trimesh.load(closed_stl_path, force="mesh", process=True)

    if not isinstance(inlet_mesh, trimesh.Trimesh) or inlet_mesh.faces.shape[0] == 0:
        raise RuntimeError(f"Invalid inlet STL mesh: {inlet_stl_path}")
    if not isinstance(closed_mesh, trimesh.Trimesh) or closed_mesh.vertices.shape[0] == 0:
        raise RuntimeError(f"Invalid closed STL mesh: {closed_stl_path}")

    tri_areas = inlet_mesh.area_faces
    tri_centers = inlet_mesh.triangles_center
    inlet_center_raw = np.average(tri_centers, axis=0, weights=tri_areas)

    normal_raw = np.average(inlet_mesh.face_normals, axis=0, weights=tri_areas)
    norm = float(np.linalg.norm(normal_raw))
    if norm < 1.0e-12:
        # Fallback: plane normal from SVD of inlet vertices.
        verts = np.asarray(inlet_mesh.vertices, dtype=np.float64)
        verts_centered = verts - np.mean(verts, axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(verts_centered, full_matrices=False)
        normal_raw = vh[-1]
        norm = float(np.linalg.norm(normal_raw))
        if norm < 1.0e-12:
            raise RuntimeError("Could not determine inlet normal from STL")
    normal_raw = normal_raw / norm

    closed_center_raw = np.mean(np.asarray(closed_mesh.vertices, dtype=np.float64), axis=0)
    to_domain = closed_center_raw - inlet_center_raw
    if float(np.dot(normal_raw, to_domain)) < 0.0:
        normal_raw = -normal_raw

    norm_center_arr = np.asarray(norm_center, dtype=np.float64)
    inlet_center_norm = (inlet_center_raw - norm_center_arr) * float(norm_scale)
    inlet_area_norm = float(inlet_mesh.area) * float(norm_scale) ** 2
    inlet_radius_norm = float(np.sqrt(max(inlet_area_norm, 1.0e-18) / np.pi))

    return (
        (float(normal_raw[0]), float(normal_raw[1]), float(normal_raw[2])),
        (
            float(inlet_center_norm[0]),
            float(inlet_center_norm[1]),
            float(inlet_center_norm[2]),
        ),
        float(inlet_radius_norm),
        float(inlet_area_norm),
    )


def _compute_surface_profile_from_stl(
    surface_stl_path: str,
    closed_stl_path: str,
    norm_center: tuple[float, float, float],
    norm_scale: float,
    orient_into_domain: bool = False,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float]:
    """Estimate surface center/normal/radius from an STL and map center into normalized coords."""
    surface_mesh = trimesh.load(surface_stl_path, force="mesh", process=True)
    closed_mesh = trimesh.load(closed_stl_path, force="mesh", process=True)

    if not isinstance(surface_mesh, trimesh.Trimesh) or surface_mesh.faces.shape[0] == 0:
        raise RuntimeError(f"Invalid surface STL mesh: {surface_stl_path}")
    if not isinstance(closed_mesh, trimesh.Trimesh) or closed_mesh.vertices.shape[0] == 0:
        raise RuntimeError(f"Invalid closed STL mesh: {closed_stl_path}")

    tri_areas = surface_mesh.area_faces
    tri_centers = surface_mesh.triangles_center
    surface_center_raw = np.average(tri_centers, axis=0, weights=tri_areas)

    normal_raw = np.average(surface_mesh.face_normals, axis=0, weights=tri_areas)
    norm = float(np.linalg.norm(normal_raw))
    if norm < 1.0e-12:
        verts = np.asarray(surface_mesh.vertices, dtype=np.float64)
        verts_centered = verts - np.mean(verts, axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(verts_centered, full_matrices=False)
        normal_raw = vh[-1]
        norm = float(np.linalg.norm(normal_raw))
        if norm < 1.0e-12:
            raise RuntimeError(f"Could not determine surface normal from STL: {surface_stl_path}")
    normal_raw = normal_raw / norm

    if orient_into_domain:
        closed_center_raw = np.mean(np.asarray(closed_mesh.vertices, dtype=np.float64), axis=0)
        to_domain = closed_center_raw - surface_center_raw
        if float(np.dot(normal_raw, to_domain)) < 0.0:
            normal_raw = -normal_raw

    norm_center_arr = np.asarray(norm_center, dtype=np.float64)
    surface_center_norm = (surface_center_raw - norm_center_arr) * float(norm_scale)
    surface_area_norm = float(surface_mesh.area) * float(norm_scale) ** 2
    surface_radius_norm = float(np.sqrt(max(surface_area_norm, 1.0e-18) / np.pi))

    return (
        (float(normal_raw[0]), float(normal_raw[1]), float(normal_raw[2])),
        (
            float(surface_center_norm[0]),
            float(surface_center_norm[1]),
            float(surface_center_norm[2]),
        ),
        float(surface_radius_norm),
        float(surface_area_norm),
    )


def _make_port_marker_sphere(center: np.ndarray, radius: float, color: str, name: str):
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=float(radius))
    sphere.apply_translation(center)
    return go.Mesh3d(
        x=sphere.vertices[:, 0],
        y=sphere.vertices[:, 1],
        z=sphere.vertices[:, 2],
        i=sphere.faces[:, 0],
        j=sphere.faces[:, 1],
        k=sphere.faces[:, 2],
        color=color,
        opacity=1.0,
        name=name,
        showscale=False,
    )


def _make_port_marker_arrow(center: np.ndarray, direction: np.ndarray, length: float, color: str, name: str):
    direction = np.asarray(direction, dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm < 1.0e-12:
        raise RuntimeError(f"Cannot draw arrow for zero-length direction: {name}")
    direction = direction / norm
    end = center + direction * float(length)
    return go.Scatter3d(
        x=[float(center[0]), float(end[0])],
        y=[float(center[1]), float(end[1])],
        z=[float(center[2]), float(end[2])],
        mode="lines+markers",
        line=dict(color=color, width=8),
        marker=dict(size=4, color=color),
        name=name,
    )


def _write_port_detection_plot(
    *,
    closed_stl_path: str,
    inlet_stl_path: str,
    outlet_stl_path: str,
    inlet_center_norm: tuple[float, float, float],
    inlet_normal: tuple[float, float, float],
    outlet_center_norm: tuple[float, float, float],
    outlet_normal: tuple[float, float, float],
    norm_center: tuple[float, float, float],
    norm_scale: float,
    output_html_path: str,
    output_json_path: str,
) -> None:
    if not _PLOTLY_OK:
        warnings.warn(
            f"Plotly not available; skipping inlet/outlet geometry plot ({_PLOTLY_IMPORT_ERROR})"
        )
        return

    mesh = trimesh.load(closed_stl_path, force="mesh", process=True)
    if not isinstance(mesh, trimesh.Trimesh) or mesh.vertices.shape[0] == 0 or mesh.faces.shape[0] == 0:
        raise RuntimeError(f"Invalid closed STL mesh for plotting: {closed_stl_path}")

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    max_extent = float(np.max(bbox_max - bbox_min))

    sphere_radius = 0.02 * max_extent
    arrow_length = 0.08 * max_extent

    inlet_center_raw = _denormalize_xyz(
        np.asarray(inlet_center_norm, dtype=np.float32).reshape(1, 3),
        center=norm_center,
        scale=norm_scale,
    ).reshape(3)
    outlet_center_raw = _denormalize_xyz(
        np.asarray(outlet_center_norm, dtype=np.float32).reshape(1, 3),
        center=norm_center,
        scale=norm_scale,
    ).reshape(3)

    mesh_trace = go.Mesh3d(
        x=verts[:, 0],
        y=verts[:, 1],
        z=verts[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        color="lightblue",
        opacity=0.35,
        name="closed_stl",
        flatshading=True,
    )

    inlet_stl_mesh = trimesh.load(inlet_stl_path, force="mesh", process=True)
    outlet_stl_mesh = trimesh.load(outlet_stl_path, force="mesh", process=True)
    port_traces = []
    for mesh_obj, name, color in (
        (inlet_stl_mesh, "inlet_stl", "rgba(220,20,60,0.55)"),
        (outlet_stl_mesh, "outlet_stl", "rgba(255,140,0,0.55)"),
    ):
        if isinstance(mesh_obj, trimesh.Trimesh) and mesh_obj.faces.shape[0] > 0:
            port_traces.append(
                go.Mesh3d(
                    x=mesh_obj.vertices[:, 0],
                    y=mesh_obj.vertices[:, 1],
                    z=mesh_obj.vertices[:, 2],
                    i=mesh_obj.faces[:, 0],
                    j=mesh_obj.faces[:, 1],
                    k=mesh_obj.faces[:, 2],
                    color=color,
                    opacity=0.55,
                    name=name,
                    flatshading=True,
                    showscale=False,
                )
            )

    fig = go.Figure(
        data=[
            mesh_trace,
            *port_traces,
            _make_port_marker_sphere(inlet_center_raw, sphere_radius, "red", "inlet_center"),
            _make_port_marker_sphere(outlet_center_raw, sphere_radius, "orange", "outlet_center"),
            _make_port_marker_arrow(
                inlet_center_raw,
                np.asarray(inlet_normal, dtype=np.float64),
                arrow_length,
                "red",
                "inlet_normal",
            ),
            _make_port_marker_arrow(
                outlet_center_raw,
                np.asarray(outlet_normal, dtype=np.float64),
                arrow_length,
                "orange",
                "outlet_normal",
            ),
            go.Scatter3d(
                x=[float(inlet_center_raw[0]), float(outlet_center_raw[0])],
                y=[float(inlet_center_raw[1]), float(outlet_center_raw[1])],
                z=[float(inlet_center_raw[2]), float(outlet_center_raw[2])],
                mode="markers+text",
                marker=dict(size=5, color=["red", "orange"]),
                text=["inlet", "outlet"],
                textposition="top center",
                name="port_labels",
            ),
        ]
    )

    fig.update_layout(
        title="Detected Inlet/Outlet from STL",
        scene=dict(
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="z",
            aspectmode="data",
        ),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=40, b=0),
    )

    out_dir = Path(output_html_path).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_html_path)

    payload = {
        "closed_stl_path": str(Path(closed_stl_path).resolve()),
        "inlet_stl_path": str(Path(inlet_stl_path).resolve()),
        "outlet_stl_path": str(Path(outlet_stl_path).resolve()),
        "normalization": {
            "center": [float(norm_center[0]), float(norm_center[1]), float(norm_center[2])],
            "scale": float(norm_scale),
        },
        "inlet": {
            "center_normalized": [float(v) for v in inlet_center_norm],
            "center_raw": [float(v) for v in inlet_center_raw.tolist()],
            "normal": [float(v) for v in inlet_normal],
        },
        "outlet": {
            "center_normalized": [float(v) for v in outlet_center_norm],
            "center_raw": [float(v) for v in outlet_center_raw.tolist()],
            "normal": [float(v) for v in outlet_normal],
        },
    }
    Path(output_json_path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[stage] wrote inlet/outlet plot html: {output_html_path}", flush=True)
    print(f"[stage] wrote inlet/outlet plot json: {output_json_path}", flush=True)


def _pick_existing_column(fieldnames: list[str], candidates: list[str], label: str) -> str:
    for cand in candidates:
        if cand in fieldnames:
            return cand
    raise KeyError(
        f"Could not find CSV column for {label}. "
        f"Tried: {candidates}. Available columns: {fieldnames}"
    )


def _load_supervision_csv_samples(
    *,
    csv_path: str,
    max_samples: int,
    seed: int,
    bounds_min: tuple[float, float, float] | None = None,
    bounds_max: tuple[float, float, float] | None = None,
    bbox_tol: float = 0.0,
    sample_mode: str = "head",
    include_w: bool = False,
    pressure_scale: float = 1.0,
    drop_nonfinite: bool = True,
) -> dict[str, np.ndarray]:
    csv_path = str(csv_path)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Supervision CSV not found: {csv_path}")

    max_samples = int(max(1, max_samples))
    sample_mode = str(sample_mode).strip().lower()
    if sample_mode not in {"head", "reservoir"}:
        raise ValueError(f"Unsupported sample_mode='{sample_mode}', expected head|reservoir")

    rng = np.random.default_rng(int(seed))
    rows: list[tuple[float, float, float, float, float, float, float]] = []
    total_rows = 0
    parsed_rows = 0
    bbox_rejected_rows = 0
    nonfinite_rejected_rows = 0

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise RuntimeError(f"CSV has no header row: {csv_path}")
        fieldnames = [str(x).strip() for x in reader.fieldnames]

        col_x = _pick_existing_column(fieldnames, ["X (m)", "Points:0", "x", "X"], "x")
        col_y = _pick_existing_column(fieldnames, ["Y (m)", "Points:1", "y", "Y"], "y")
        col_z = _pick_existing_column(fieldnames, ["Z (m)", "Points:2", "z", "Z"], "z")
        col_u = _pick_existing_column(fieldnames, ["Velocity[i] (m/s)", "U:0", "u", "U"], "u")
        col_v = _pick_existing_column(fieldnames, ["Velocity[j] (m/s)", "U:1", "v", "V"], "v")
        col_p = _pick_existing_column(
            fieldnames,
            ["Pressure (Pa)", "Static Pressure (Pa)", "p", "P"],
            "p",
        )

        col_w = None
        if include_w:
            col_w = _pick_existing_column(fieldnames, ["Velocity[k] (m/s)", "U:2", "w", "W"], "w")

        bmin = np.asarray(bounds_min, dtype=np.float64) if bounds_min is not None else None
        bmax = np.asarray(bounds_max, dtype=np.float64) if bounds_max is not None else None
        tol = float(max(bbox_tol, 0.0))

        for r in reader:
            total_rows += 1
            try:
                x = float(r[col_x])
                y = float(r[col_y])
                z = float(r[col_z])
                u = float(r[col_u])
                v = float(r[col_v])
                p = float(r[col_p])
                w = float(r[col_w]) if col_w is not None else 0.0
            except Exception:
                continue

            if drop_nonfinite:
                vals = (x, y, z, u, v, p) if col_w is None else (x, y, z, u, v, w, p)
                if not all(np.isfinite(val) for val in vals):
                    nonfinite_rejected_rows += 1
                    continue

            p *= float(pressure_scale)

            if bmin is not None and bmax is not None:
                if (
                    x < (bmin[0] - tol)
                    or x > (bmax[0] + tol)
                    or y < (bmin[1] - tol)
                    or y > (bmax[1] + tol)
                    or z < (bmin[2] - tol)
                    or z > (bmax[2] + tol)
                ):
                    bbox_rejected_rows += 1
                    continue

            parsed_rows += 1
            row = (x, y, z, u, v, w, p)
            if sample_mode == "head":
                if len(rows) < max_samples:
                    rows.append(row)
                if len(rows) >= max_samples:
                    break
            else:
                if len(rows) < max_samples:
                    rows.append(row)
                else:
                    j = int(rng.integers(0, parsed_rows))
                    if j < max_samples:
                        rows[j] = row

    if len(rows) <= 0:
        raise RuntimeError(
            "No usable supervision rows parsed from CSV after filtering. "
            f"path={csv_path}, total_rows={total_rows}, parsed_rows={parsed_rows}"
        )

    arr = np.asarray(rows, dtype=np.float32)
    out = {
        "x": arr[:, 0:1],
        "y": arr[:, 1:2],
        "z": arr[:, 2:3],
        "u": arr[:, 3:4],
        "v": arr[:, 4:5],
        "w": arr[:, 5:6],
        "p": arr[:, 6:7],
        "n_total_rows": np.asarray([[float(total_rows)]], dtype=np.float32),
        "n_parsed_rows": np.asarray([[float(parsed_rows)]], dtype=np.float32),
        "n_bbox_rejected_rows": np.asarray([[float(bbox_rejected_rows)]], dtype=np.float32),
        "n_nonfinite_rejected_rows": np.asarray([[float(nonfinite_rejected_rows)]], dtype=np.float32),
        "n_sampled_rows": np.asarray([[float(arr.shape[0])]], dtype=np.float32),
    }
    return out


def _load_cluster_stage_manifest(manifest_path: str) -> dict:
    manifest_path = str(manifest_path)
    if not manifest_path:
        raise ValueError("Cluster stage manifest path is empty.")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Cluster stage manifest not found: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if int(payload.get("num_clusters", 0)) < 1:
        raise RuntimeError(f"Invalid cluster stage manifest (num_clusters < 1): {manifest_path}")
    cluster_files = payload.get("cluster_files", [])
    if not isinstance(cluster_files, list) or len(cluster_files) < int(payload["num_clusters"]):
        raise RuntimeError(f"Cluster stage manifest is missing cluster file entries: {manifest_path}")
    return payload


def _split_stage_steps(total_steps: int, num_stages: int, override_csv: str = "") -> list[int]:
    total_steps = int(max(total_steps, 0))
    num_stages = int(max(num_stages, 1))
    override_csv = str(override_csv).strip()
    if override_csv:
        pieces = [p.strip() for p in override_csv.split(",") if p.strip()]
        if len(pieces) != num_stages:
            raise ValueError(
                f"PN_CLUSTER_STAGE_STEPS expects {num_stages} comma-separated values, got {len(pieces)}"
            )
        vals = [max(0, int(p)) for p in pieces]
        if sum(vals) <= 0:
            raise ValueError("PN_CLUSTER_STAGE_STEPS sum must be positive.")
        return vals

    base = total_steps // num_stages
    rem = total_steps % num_stages
    return [base + (1 if i < rem else 0) for i in range(num_stages)]


def _load_cluster_stage_arrays(
    manifest: dict,
    max_cluster: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    entries = sorted(
        (
            entry
            for entry in manifest.get("cluster_files", [])
            if int(entry.get("cluster_id", -1)) <= int(max_cluster)
        ),
        key=lambda x: int(x.get("cluster_id", -1)),
    )
    if not entries:
        raise RuntimeError(f"No cluster dataset entries found up to stage cluster {max_cluster}.")

    wall_parts: dict[str, list[np.ndarray]] = {"x": [], "y": [], "z": [], "area": []}
    interior_parts: dict[str, list[np.ndarray]] = {"x": [], "y": [], "z": [], "area": []}

    for entry in entries:
        npz_path = str(entry.get("npz_path", "")).strip()
        if not npz_path or not os.path.exists(npz_path):
            raise FileNotFoundError(f"Cluster dataset npz missing: {npz_path}")
        with np.load(npz_path) as data:
            wall_parts["x"].append(np.asarray(data["wall_x"], dtype=np.float32))
            wall_parts["y"].append(np.asarray(data["wall_y"], dtype=np.float32))
            wall_parts["z"].append(np.asarray(data["wall_z"], dtype=np.float32))
            wall_parts["area"].append(np.asarray(data["wall_area"], dtype=np.float32))
            interior_parts["x"].append(np.asarray(data["interior_x"], dtype=np.float32))
            interior_parts["y"].append(np.asarray(data["interior_y"], dtype=np.float32))
            interior_parts["z"].append(np.asarray(data["interior_z"], dtype=np.float32))
            interior_parts["area"].append(np.asarray(data["interior_area"], dtype=np.float32))

    wall_invar = {k: np.concatenate(v, axis=0).astype(np.float32) for k, v in wall_parts.items()}
    interior_invar = {k: np.concatenate(v, axis=0).astype(np.float32) for k, v in interior_parts.items()}
    return wall_invar, interior_invar


def _validate_cluster_manifest_against_geometry(
    manifest: dict,
    *,
    closed_stl_path: str,
    center: tuple[float, float, float],
    scale: float,
    atol: float = 1.0e-6,
) -> None:
    manifest_closed = str(manifest.get("closed_stl_path", "")).strip()
    if manifest_closed and os.path.abspath(manifest_closed) != os.path.abspath(closed_stl_path):
        warnings.warn(
            "Cluster stage manifest closed STL does not match current run. "
            f"manifest={manifest_closed} | current={closed_stl_path}"
        )
    norm = manifest.get("normalization", {})
    center_manifest = np.asarray(norm.get("center_raw", []), dtype=np.float64).reshape(-1)
    if center_manifest.size == 3:
        center_now = np.asarray(center, dtype=np.float64).reshape(3)
        if not np.allclose(center_manifest, center_now, atol=atol, rtol=0.0):
            raise RuntimeError(
                "Cluster stage manifest normalization center does not match current geometry normalization."
            )
    scale_manifest = norm.get("scale")
    if scale_manifest is not None:
        if not np.isclose(float(scale_manifest), float(scale), atol=atol, rtol=0.0):
            raise RuntimeError(
                "Cluster stage manifest normalization scale does not match current geometry normalization."
            )


def _split_train_val_indices(n: int, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    n = int(n)
    if n <= 1:
        idx = np.arange(n, dtype=np.int64)
        return idx, np.zeros((0,), dtype=np.int64)
    vf = float(np.clip(val_fraction, 0.0, 0.95))
    n_val = int(round(float(n) * vf))
    n_val = min(max(n_val, 0), n - 1)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n).astype(np.int64)
    if n_val <= 0:
        return perm, np.zeros((0,), dtype=np.int64)
    return perm[n_val:], perm[:n_val]


class _LossPlotRecorder:
    def __init__(self, network_dir: str, plot_every: int = 20):
        self.network_dir = network_dir
        self.plot_every = max(1, int(plot_every))
        self.csv_path = os.path.join(network_dir, "loss_history.csv")
        self.png_path = os.path.join(network_dir, "loss_live.png")
        self.series: dict[str, list[tuple[int, float]]] = {}
        self.points_since_plot = 0
        self.failed = False
        self._lock = threading.Lock()
        self.enabled = _MATPLOTLIB_OK

        if not self.enabled:
            warnings.warn(
                f"Matplotlib not available; disabling loss plotting ({_MATPLOTLIB_IMPORT_ERROR})"
            )
            return

        os.makedirs(network_dir, exist_ok=True)
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["step", "tag", "value"])

        print(f"[loss_plot] csv={self.csv_path}", flush=True)
        print(f"[loss_plot] png={self.png_path}", flush=True)

    def record(self, tag: str, scalar_value, global_step) -> None:
        if not self.enabled or self.failed:
            return
        if not tag.startswith("Train/loss_"):
            return

        try:
            step = int(global_step) if global_step is not None else -1
            if isinstance(scalar_value, torch.Tensor):
                if scalar_value.numel() != 1:
                    return
                value = float(scalar_value.detach().cpu().item())
            else:
                value = float(scalar_value)
        except Exception:
            return

        try:
            with self._lock:
                self.series.setdefault(tag, []).append((step, value))
                with open(self.csv_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([step, tag, value])
                self.points_since_plot += 1
                if self.points_since_plot >= self.plot_every:
                    self.points_since_plot = 0
                    self._write_plot_locked()
        except Exception as exc:
            self.failed = True
            warnings.warn(f"Loss plotting disabled after runtime error: {exc}")

    def finalize(self) -> None:
        if not self.enabled or self.failed:
            return
        with self._lock:
            self._write_plot_locked()

    def _write_plot_locked(self) -> None:
        if not self.series:
            return

        fig, ax = plt.subplots(figsize=(10, 5), dpi=120)
        try:
            all_values = []
            for tag in sorted(self.series):
                points = self.series[tag]
                if not points:
                    continue
                steps, values = zip(*points)
                label = tag.replace("Train/", "")
                ax.plot(steps, values, label=label, linewidth=1.5)
                all_values.extend(values)

            if not all_values:
                return
            if all(v > 0.0 for v in all_values):
                ax.set_yscale("log")

            ax.set_title("Training Loss")
            ax.set_xlabel("Step")
            ax.set_ylabel("Loss")
            ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
            ax.legend(loc="best", fontsize=8)
            fig.tight_layout()
            fig.savefig(self.png_path)
        finally:
            plt.close(fig)


_LOSS_PLOT_SPLIT_CACHE = {
    "step": None,
    "losses": None,
}


def _wrap_domain_compute_losses_for_split(domain) -> None:
    if getattr(domain, "_kait_loss_split_wrapped", False):
        return

    original_compute = domain.compute_losses

    def _is_cuda_capture_active() -> bool:
        # Guard host-side scalar conversion while CUDA graphs are capturing.
        try:
            return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
        except Exception:
            return False

    def _to_logging_scalar(value):
        """Convert loss values to plain floats for split-loss logging cache."""
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                t = value.detach()
                if t.is_cuda and _is_cuda_capture_active():
                    return None
                return float(t.item())
            return None
        try:
            return float(value)
        except Exception:
            return None

    def _compute_losses_with_split(step: int):
        if getattr(domain, "ntk", None) is not None:
            losses = original_compute(step)
            _LOSS_PLOT_SPLIT_CACHE["step"] = step
            _LOSS_PLOT_SPLIT_CACHE["losses"] = None
            return losses

        losses = {}
        per_constraint = {}

        for key, constraint in domain.constraints.items():
            torch.cuda.nvtx.range_push(f"Constraint Forward: {key}")
            constraint.forward()
            torch.cuda.nvtx.range_pop()

        for key, constraint in domain.constraints.items():
            constraint_losses = {}
            for loss_key, value in constraint.loss(step).items():
                # Store immutable scalar snapshots for logging so we never
                # alias tensors that are later updated by aggregation.
                scalar = _to_logging_scalar(value)
                if scalar is not None:
                    constraint_losses[loss_key] = scalar
                if loss_key not in losses:
                    losses[loss_key] = value
                else:
                    # Avoid in-place tensor mutation. In-place += can alias
                    # the first constraint tensor and corrupt split logs.
                    losses[loss_key] = losses[loss_key] + value
            per_constraint[key] = constraint_losses

        _LOSS_PLOT_SPLIT_CACHE["step"] = step
        _LOSS_PLOT_SPLIT_CACHE["losses"] = per_constraint
        return losses

    domain.compute_losses = _compute_losses_with_split
    domain._kait_loss_split_wrapped = True


class _LossPlotManager:
    def __init__(self, plot_every: int, fallback_dir: str):
        self.plot_every = max(1, int(plot_every))
        self.fallback_dir = fallback_dir
        self._recorders: dict[str, _LossPlotRecorder] = {}
        self._lock = threading.Lock()

    def _get_recorder(self, network_dir: str) -> _LossPlotRecorder:
        key = str(network_dir)
        with self._lock:
            recorder = self._recorders.get(key)
            if recorder is None:
                recorder = _LossPlotRecorder(network_dir=key, plot_every=self.plot_every)
                self._recorders[key] = recorder
        return recorder

    def record(self, network_dir: str, tag: str, scalar_value, global_step) -> None:
        recorder = self._get_recorder(network_dir or self.fallback_dir)
        recorder.record(tag, scalar_value, global_step)

    def finalize(self) -> None:
        with self._lock:
            recorders = list(self._recorders.values())
        for recorder in recorders:
            recorder.finalize()


def _enable_loss_plotting(solver, plot_every: int, enabled: bool):
    if not enabled:
        print("[loss_plot] disabled by PN_LOSS_PLOT_ENABLE", flush=True)
        return None

    if not _MATPLOTLIB_OK:
        warnings.warn(
            f"Matplotlib not available; disabling loss plotting ({_MATPLOTLIB_IMPORT_ERROR})"
        )
        return None

    fallback_dir = str(getattr(solver, "network_dir", _safe_getcwd()))
    manager = _LossPlotManager(plot_every=plot_every, fallback_dir=fallback_dir)

    split_env = os.environ.get("PN_LOSS_PLOT_SPLIT", "1").strip().lower()
    split_enabled = split_env not in {"0", "false", "no", "off"}
    alias_env = os.environ.get("PN_LOSS_PLOT_SPLIT_ALIAS_NOSLIP", "1").strip().lower()
    alias_noslip_enabled = alias_env not in {"0", "false", "no", "off"}
    if split_enabled:
        _wrap_domain_compute_losses_for_split(getattr(solver, "domain", None) or getattr(solver, "_domain", None) or solver.domain)

    def _record_split_losses_if_ready(global_step):
        if not split_enabled:
            return
        step = int(global_step) if global_step is not None else None
        if step is None:
            return
        cache_step = _LOSS_PLOT_SPLIT_CACHE.get("step")
        if cache_step != step:
            return
        split_losses = _LOSS_PLOT_SPLIT_CACHE.get("losses")
        if not split_losses:
            return
        for cname, losses in split_losses.items():
            if not losses:
                continue
            for loss_key, value in losses.items():
                tag = f"Train/loss_{loss_key}@{cname}"
                manager.record(fallback_dir, tag, value, step)
                if alias_noslip_enabled and cname == "no_slip":
                    alias_tag = f"Train/loss_{loss_key}_no_slip"
                    manager.record(fallback_dir, alias_tag, value, step)

    writer = getattr(solver, "writer", None)
    if writer is not None and hasattr(writer, "add_scalar"):
        original_add_scalar = writer.add_scalar

        def _add_scalar_wrapped(tag, scalar_value, global_step=None, *args, **kwargs):
            result = original_add_scalar(tag, scalar_value, global_step, *args, **kwargs)
            manager.record(fallback_dir, tag, scalar_value, global_step)
            if tag == "Train/loss_aggregated":
                _record_split_losses_if_ready(global_step)
            return result

        writer.add_scalar = _add_scalar_wrapped
        print("[loss_plot] attached to pre-existing solver writer", flush=True)
        return manager

    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception as exc:
        warnings.warn(f"Loss plotting disabled: unable to import SummaryWriter ({exc})")
        return None

    if not getattr(SummaryWriter, "_kait_loss_plot_patched", False):
        original_add_scalar = SummaryWriter.add_scalar

        def _add_scalar_patched(self, tag, scalar_value, global_step=None, *args, **kwargs):
            result = original_add_scalar(self, tag, scalar_value, global_step, *args, **kwargs)
            cfg = getattr(SummaryWriter, "_kait_loss_plot_cfg", None)
            if not cfg or not cfg.get("enabled", False):
                return result

            cfg_manager = cfg.get("manager")
            if cfg_manager is None:
                return result

            log_dir = str(getattr(self, "log_dir", cfg.get("fallback_dir", _safe_getcwd())))
            cfg_manager.record(log_dir, tag, scalar_value, global_step)
            if tag == "Train/loss_aggregated":
                _record_split_losses_if_ready(global_step)
            return result

        SummaryWriter.add_scalar = _add_scalar_patched
        SummaryWriter._kait_loss_plot_patched = True

    SummaryWriter._kait_loss_plot_cfg = {
        "enabled": True,
        "manager": manager,
        "fallback_dir": fallback_dir,
    }
    print("[loss_plot] attached via SummaryWriter class hook", flush=True)
    return manager


@physicsnemo.sym.main(config_path="conf", config_name="config_3d_flow")
def run(cfg: PhysicsNeMoConfig) -> None:
    _patch_tessellation_sdf_compat()

    run_started = time.time()
    _stage_log("run() entered", run_started)

    autograd_anomaly = _env_bool("PN_AUTOGRAD_DETECT_ANOMALY", False)
    if autograd_anomaly:
        torch.autograd.set_detect_anomaly(True)
        print("[stage] autograd anomaly detection enabled", flush=True)

    disable_weight_norm = _env_bool("PN_DISABLE_WEIGHT_NORM", True)
    if disable_weight_norm:
        try:
            cfg.arch.fully_connected.weight_norm = False
            print("[stage] forcing fully_connected.weight_norm=False", flush=True)
        except Exception as exc:
            warnings.warn(
                f"PN_DISABLE_WEIGHT_NORM=1 set, but could not apply fully_connected.weight_norm override: {exc}"
            )
    try:
        print(
            f"[stage] effective fully_connected.weight_norm={bool(cfg.arch.fully_connected.weight_norm)}",
            flush=True,
        )
    except Exception:
        pass

    # read stl files to make geometry
    _stage_log("loading STL meshes", run_started)
    stl_path_cfg = str(OmegaConf.select(cfg, "custom.stl_path", default="")).strip()
    point_path_env = os.environ.get("PN_STL_DIR", "").strip()
    if point_path_env:
        point_path = to_absolute_path(point_path_env)
    else:
        point_path = to_absolute_path(str(Path(stl_path_cfg).parent)) if stl_path_cfg else to_absolute_path("./split")

    stl_prefix_env = os.environ.get("PN_STL_PREFIX", "").strip()
    if not stl_prefix_env:
        stl_path_cfg = str(OmegaConf.select(cfg, "custom.stl_path", default="")).strip()
        if stl_path_cfg:
            candidate_prefix = Path(stl_path_cfg).stem
            if (
                os.path.isfile(os.path.join(point_path, f"{candidate_prefix}_inlet.stl"))
                and os.path.isfile(os.path.join(point_path, f"{candidate_prefix}_outlet.stl"))
                and (
                    os.path.isfile(os.path.join(point_path, f"{candidate_prefix}_noslip.stl"))
                    or os.path.isfile(os.path.join(point_path, f"{candidate_prefix}_wall.stl"))
                )
                and os.path.isfile(os.path.join(point_path, f"{candidate_prefix}_closed.stl"))
            ):
                stl_prefix_env = candidate_prefix

    stl_paths = _resolve_stl_paths(
        point_path,
        preferred_prefix=stl_prefix_env or None,
        explicit_closed_stl=stl_path_cfg if stl_path_cfg else None,
    )
    if stl_prefix_env:
        print(f"[stage] requested STL prefix via PN_STL_PREFIX={stl_prefix_env}", flush=True)
    active_prefix = _infer_stl_prefix(stl_paths["closed"], "closed")
    if active_prefix:
        print(f"[stage] active STL prefix inferred: {active_prefix}", flush=True)
    integral_stl_paths = _resolve_optional_stl_paths(
        point_path, "integral", preferred_prefix=active_prefix
    )
    for key, stl_path in stl_paths.items():
        print(f"[stage] using {key} STL: {stl_path}", flush=True)
    if integral_stl_paths:
        print(f"[stage] found optional integral STLs ({len(integral_stl_paths)}):", flush=True)
        for i, p in enumerate(integral_stl_paths):
            print(f"[stage]   integral[{i}]={p}", flush=True)
    else:
        print("[stage] optional integral STL(s) not found; outlet STL will be used for flux integral", flush=True)

    inlet_mesh = Tessellation.from_stl(stl_paths["inlet"], airtight=False)
    outlet_mesh = Tessellation.from_stl(stl_paths["outlet"], airtight=False)
    noslip_mesh = Tessellation.from_stl(stl_paths["noslip"], airtight=False)
    interior_mesh = Tessellation.from_stl(stl_paths["closed"], airtight=True)
    use_integral_stl = _env_bool("PN_USE_INTEGRAL_STL", True)
    flux_section_count_requested = int(max(0, _env_int("PN_FLUX_SECTION_COUNT", 0)))
    flux_area_floor_ratio = _env_float("PN_FLUX_AREA_FLOOR_RATIO", 0.8)
    if not (0.0 < float(flux_area_floor_ratio) <= 1.0):
        warnings.warn(
            f"Invalid PN_FLUX_AREA_FLOOR_RATIO={flux_area_floor_ratio}; using 0.8"
        )
        flux_area_floor_ratio = 0.8
    flux_weight_mode = _env_choice("PN_FLUX_WEIGHT_MODE", "split_total", ("split_total", "per_constraint"))
    flux_section_directions = _parse_flux_section_directions(
        os.environ.get("PN_FLUX_SECTION_DIRECTIONS", "")
    )
    manifest_flux_section_directions: list[str] = []
    if not flux_section_directions:
        manifest_flux_section_directions = _load_manifest_flux_section_directions(
            point_path=point_path,
            closed_stl_path=stl_paths["closed"],
            preferred_prefix=active_prefix,
        )
    if flux_section_directions:
        print(
            f"[stage] using PN_FLUX_SECTION_DIRECTIONS={flux_section_directions}",
            flush=True,
        )
    elif manifest_flux_section_directions:
        print(
            f"[stage] using manifest integral flow overrides={manifest_flux_section_directions}",
            flush=True,
        )

    integral_flux_mesh_candidates: list[Tessellation] = []
    integral_flux_stl_candidates: list[str] = []
    if use_integral_stl and integral_stl_paths:
        for path in integral_stl_paths:
            integral_flux_mesh_candidates.append(Tessellation.from_stl(path, airtight=False))
            integral_flux_stl_candidates.append(path)
        print(
            f"[stage] flux integral candidates loaded from optional STL list: {len(integral_flux_stl_candidates)}",
            flush=True,
        )
    elif use_integral_stl:
        print(
            "[stage] PN_USE_INTEGRAL_STL=1 but no integral STL candidates were found; "
            "will fall back to outlet surface",
            flush=True,
        )
    else:
        print("[stage] PN_USE_INTEGRAL_STL=0; outlet surface will be used for flux integral", flush=True)
    _stage_log("STL meshes loaded", run_started)

    # params
    cfg_nu = float(OmegaConf.select(cfg, "custom.nu", default=1.0e-6))
    cfg_inlet_vel = float(OmegaConf.select(cfg, "custom.inlet_max_vel", default=1.5))
    cfg_w_inlet = float(OmegaConf.select(cfg, "custom.inlet_weight", default=5000.0))
    cfg_w_outlet = float(OmegaConf.select(cfg, "custom.outlet_weight", default=250.0))
    cfg_w_wall = float(OmegaConf.select(cfg, "custom.wall_weight", default=500.0))
    cfg_w_interior = float(OmegaConf.select(cfg, "custom.momentum_weight", default=1.0))
    cfg_w_outlet_flux = float(OmegaConf.select(cfg, "custom.outlet_flux_weight", default=20000.0))
    cfg_inlet_profile = str(OmegaConf.select(cfg, "custom.inlet_profile", default="uniform")).strip().lower()
    if cfg_inlet_profile not in {"uniform", "parabolic"}:
        cfg_inlet_profile = "uniform"
    cfg_use_outlet_flux = bool(OmegaConf.select(cfg, "custom.use_outlet_flux", default=True))
    cfg_auto_flow_rebalance = bool(OmegaConf.select(cfg, "custom.auto_flow_rebalance", default=True))
    cfg_auto_thin_batch_rebalance = bool(
        OmegaConf.select(cfg, "custom.auto_thin_batch_rebalance", default=True)
    )
    cfg_auto_thin_weight_rebalance = bool(
        OmegaConf.select(cfg, "custom.auto_thin_weight_rebalance", default=True)
    )

    nu = _env_float("PN_NU", cfg_nu)  # physical viscosity
    inlet_vel = _env_float("PN_INLET_VEL", cfg_inlet_vel)
    w_inlet = _env_float("PN_W_INLET", cfg_w_inlet)
    w_outlet_p = _env_float("PN_W_OUTLET_P", cfg_w_outlet)
    w_noslip = _env_float("PN_W_NOSLIP", cfg_w_wall)
    w_interior = _env_float("PN_W_INTERIOR", cfg_w_interior)
    vel_mag_cap = float(max(_env_float("PN_VEL_MAG_CAP", 0.0), 0.0))
    w_vel_cap = float(max(_env_float("PN_W_VEL_CAP", 100.0), 0.0))
    use_outlet_flux_constraint = _env_bool("PN_USE_OUTLET_FLUX", cfg_use_outlet_flux)
    disable_inlet_bc = _env_bool("PN_DISABLE_INLET_BC", False)
    w_outlet_flux = _env_float("PN_W_OUTLET_FLUX", cfg_w_outlet_flux)
    auto_flow_rebalance = _env_bool("PN_AUTO_FLOW_REBALANCE", cfg_auto_flow_rebalance)
    thin_aspect_threshold = _env_float("PN_THIN_ASPECT_THRESHOLD", 0.02)
    auto_thin_batch_rebalance = _env_bool(
        "PN_AUTO_THIN_BATCH_REBALANCE", cfg_auto_thin_batch_rebalance
    )
    auto_thin_weight_rebalance = _env_bool(
        "PN_AUTO_THIN_WEIGHT_REBALANCE", cfg_auto_thin_weight_rebalance
    )
    thin_interior_batch_mult = _env_float("PN_THIN_INTERIOR_BATCH_MULT", 2.0)
    thin_noslip_batch_mult = _env_float("PN_THIN_NOSLIP_BATCH_MULT", 0.7)
    thin_interior_weight_mult = _env_float("PN_THIN_W_INTERIOR_MULT", 4.0)
    thin_inlet_weight_mult = _env_float("PN_THIN_W_INLET_MULT", 0.35)
    thin_noslip_weight_mult = _env_float("PN_THIN_W_NOSLIP_MULT", 0.7)
    default_inlet_profile = cfg_inlet_profile
    inlet_profile_mode = _env_choice("PN_INLET_PROFILE", default_inlet_profile, ("uniform", "parabolic"))
    training_mode = _env_choice("PN_TRAINING_MODE", "physics", ("physics", "supervised"))
    # Default to streaming collocation points (faster startup, lower RAM).
    # Set PN_FIXED_DATASET=1 to restore pre-sampled fixed datasets.
    constraint_fixed_dataset = _env_bool("PN_FIXED_DATASET", False)
    # Optional localized supervision in physics mode (e.g., enforce inlet-tube region from CSV).
    local_sup_enable = _env_bool("PN_LOCAL_SUP_ENABLE", False)
    local_sup_x_lt = _env_float("PN_LOCAL_SUP_X_LT", 0.6)
    # Optional extra spatial gate for local supervision; disabled by default.
    local_sup_y_lt = _env_float("PN_LOCAL_SUP_Y_LT", float("inf"))
    local_sup_csv_path = to_absolute_path(
        os.environ.get("PN_LOCAL_SUP_CSV", os.environ.get("PN_SUPERVISION_CSV", "./CASE1_all.csv"))
    )
    local_sup_max_samples = int(max(1, _env_int("PN_LOCAL_SUP_MAX_SAMPLES", _env_int("PN_SUP_MAX_SAMPLES", 250000))))
    local_sup_seed = int(_env_int("PN_LOCAL_SUP_SEED", _env_int("PN_SUP_SEED", 1337)))
    local_sup_sample_mode_default = str(os.environ.get("PN_SUP_SAMPLE_MODE", "head")).strip().lower()
    if local_sup_sample_mode_default not in {"head", "reservoir"}:
        local_sup_sample_mode_default = "head"
    local_sup_sample_mode = _env_choice("PN_LOCAL_SUP_SAMPLE_MODE", local_sup_sample_mode_default, ("head", "reservoir"))
    local_sup_include_w = _env_bool("PN_LOCAL_SUP_INCLUDE_W", True)
    local_sup_use_p = _env_bool("PN_LOCAL_SUP_USE_P", True)
    local_sup_pressure_unit = _env_choice("PN_LOCAL_SUP_PRESSURE_UNIT", "bar", ("pa", "bar"))
    local_sup_pressure_scale = 1.0e-5 if local_sup_pressure_unit == "bar" else 1.0
    local_sup_drop_nonfinite = _env_bool("PN_LOCAL_SUP_DROP_NONFINITE", True)
    local_sup_bbox_tol = _env_float("PN_LOCAL_SUP_BBOX_TOL", 1.0e-6)
    local_sup_batch_size = int(max(32, _env_int("PN_LOCAL_SUP_BATCH_SIZE", 4096)))
    local_sup_w_u = _env_float("PN_LOCAL_SUP_W_U", 1.0)
    local_sup_w_v = _env_float("PN_LOCAL_SUP_W_V", 1.0)
    local_sup_w_w = _env_float("PN_LOCAL_SUP_W_W", 1.0)
    local_sup_w_p = _env_float("PN_LOCAL_SUP_W_P", 1.0)
    cluster_stage_enable = _env_bool("PN_CLUSTER_STAGE_ENABLE", False)
    cluster_stage_manifest_path = os.environ.get("PN_CLUSTER_STAGE_MANIFEST", "").strip()
    if cluster_stage_manifest_path:
        cluster_stage_manifest_path = to_absolute_path(cluster_stage_manifest_path)
    cluster_stage_steps_override = os.environ.get("PN_CLUSTER_STAGE_STEPS", "").strip()
    cluster_stage_start = int(max(0, _env_int("PN_CLUSTER_STAGE_START", 0)))
    print(f"[stage] constraint fixed_dataset={constraint_fixed_dataset}", flush=True)
    if training_mode == "supervised" and use_outlet_flux_constraint:
        print(
            "[stage] supervised mode selected: disabling outlet flux constraints for this run.",
            flush=True,
        )
        use_outlet_flux_constraint = False

    # inlet velocity profile
    def circular_parabola(x, y, z, center, normal, radius, max_vel):
        centered_x = x - center[0]
        centered_y = y - center[1]
        centered_z = z - center[2]
        distance = sqrt(centered_x**2 + centered_y**2 + centered_z**2)
        parabola = max_vel * Max((1 - (distance / radius) ** 2), 0)
        return normal[0] * parabola, normal[1] * parabola, normal[2] * parabola

    def uniform_plug(normal, max_vel):
        return normal[0] * max_vel, normal[1] * max_vel, normal[2] * max_vel

    # normalize meshes
    def normalize_mesh(mesh, center, scale):
        mesh = mesh.translate([-c for c in center])
        mesh = mesh.scale(scale)
        return mesh

    # normalize invars
    def normalize_invar(invar, center, scale, dims=2):
        invar["x"] -= center[0]
        invar["y"] -= center[1]
        invar["z"] -= center[2]
        invar["x"] *= scale
        invar["y"] *= scale
        invar["z"] *= scale
        if "area" in invar.keys():
            invar["area"] *= scale**dims
        return invar

    # scale and normalize mesh and openfoam data
    _stage_log("normalizing meshes", run_started)
    center, scale, fluid_centroid_raw, closed_extents_raw = _compute_normalization_from_closed_stl(stl_paths["closed"])
    max_extent = max(float(max(closed_extents_raw)), 1.0e-12)
    min_extent = float(min(closed_extents_raw))
    thinness_ratio = min_extent / max_extent
    is_thin_geometry = thinness_ratio < float(thin_aspect_threshold)
    print(
        "[stage] normalization from closed STL | "
        f"center={center} | scale={scale:.9f} | fluid_centroid_raw={fluid_centroid_raw} | "
        f"extents_raw={closed_extents_raw} | thinness_ratio={thinness_ratio:.6f}",
        flush=True,
    )
    cluster_stage_manifest = None
    cluster_stage_dataset_cache: dict[int, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    if cluster_stage_enable:
        if not cluster_stage_manifest_path:
            raise ValueError("PN_CLUSTER_STAGE_ENABLE=1 requires PN_CLUSTER_STAGE_MANIFEST to be set.")
        cluster_stage_manifest = _load_cluster_stage_manifest(cluster_stage_manifest_path)
        _validate_cluster_manifest_against_geometry(
            cluster_stage_manifest,
            closed_stl_path=stl_paths["closed"],
            center=center,
            scale=scale,
        )
        print(
            "[stage] cluster curriculum enabled | "
            f"manifest={cluster_stage_manifest_path} | "
            f"num_clusters={int(cluster_stage_manifest['num_clusters'])} | "
            f"start_stage={cluster_stage_start}",
            flush=True,
        )
    inlet_mesh = normalize_mesh(inlet_mesh, center, scale)
    outlet_mesh = normalize_mesh(outlet_mesh, center, scale)
    noslip_mesh = normalize_mesh(noslip_mesh, center, scale)
    interior_mesh = normalize_mesh(interior_mesh, center, scale)
    integral_flux_mesh_candidates = [
        normalize_mesh(mesh, center, scale) for mesh in integral_flux_mesh_candidates
    ]
    _stage_log("mesh normalization complete", run_started)

    # geom params (computed from current STL geometry, not hardcoded)
    inlet_normal, inlet_center, inlet_radius, inlet_area = _compute_inlet_profile_from_stl(
        inlet_stl_path=stl_paths["inlet"],
        closed_stl_path=stl_paths["closed"],
        norm_center=center,
        norm_scale=scale,
    )
    print(
        "[stage] inlet profile from STL | "
        f"normal={inlet_normal} | center={inlet_center} | "
        f"radius={inlet_radius:.6f} | area={inlet_area:.6f}",
        flush=True,
    )
    outlet_normal_plot, outlet_center_plot, outlet_radius_plot, outlet_area_plot = _compute_surface_profile_from_stl(
        surface_stl_path=stl_paths["outlet"],
        closed_stl_path=stl_paths["closed"],
        norm_center=center,
        norm_scale=scale,
        orient_into_domain=False,
    )
    print(
        "[stage] outlet surface from STL | "
        f"normal={outlet_normal_plot} | center={outlet_center_plot} | "
        f"radius={outlet_radius_plot:.6f} | area={outlet_area_plot:.6f}",
        flush=True,
    )
    print(
        "[stage] training params | "
        f"nu={nu} | inlet_vel={inlet_vel} | "
        f"inlet_profile_mode={inlet_profile_mode} | "
        f"disable_inlet_bc={disable_inlet_bc} | "
        f"weights(inlet={w_inlet}, outlet_p={w_outlet_p}, noslip={w_noslip}, interior={w_interior}, outlet_flux={w_outlet_flux}) | "
        f"use_outlet_flux={use_outlet_flux_constraint}",
        flush=True,
    )
    if vel_mag_cap > 0.0:
        print(
            "[stage] velocity cap penalty enabled | "
            f"vel_mag_cap={vel_mag_cap:.6g} | w_vel_cap={w_vel_cap:.6g}",
            flush=True,
        )

    if is_thin_geometry and auto_thin_weight_rebalance:
        if not _env_is_set("PN_W_INTERIOR"):
            w_interior *= float(thin_interior_weight_mult)
        if not _env_is_set("PN_W_INLET"):
            w_inlet *= float(thin_inlet_weight_mult)
        if not _env_is_set("PN_W_NOSLIP"):
            w_noslip *= float(thin_noslip_weight_mult)
        print(
            "[stage] thin-geometry weight rebalance active | "
            f"weights(inlet={w_inlet}, outlet_p={w_outlet_p}, noslip={w_noslip}, interior={w_interior}, outlet_flux={w_outlet_flux})",
            flush=True,
        )

    if auto_flow_rebalance:
        if not _env_is_set("PN_W_INLET"):
            w_inlet = min(float(w_inlet), 1000.0)
        if not _env_is_set("PN_W_INTERIOR"):
            w_interior = max(float(w_interior), 5.0)
        if not _env_is_set("PN_W_OUTLET_FLUX"):
            w_outlet_flux = max(float(w_outlet_flux), 20000.0)
        print(
            "[stage] flow rebalance active | "
            f"weights(inlet={w_inlet}, outlet_p={w_outlet_p}, noslip={w_noslip}, interior={w_interior}, outlet_flux={w_outlet_flux})",
            flush=True,
        )

    write_port_plot = _env_bool("PN_WRITE_PORT_PLOT", True)
    if write_port_plot:
        plot_output_dir = Path(
            os.environ.get(
                "PN_PORT_PLOT_DIR",
                str(Path(__file__).resolve().parent / "outputs" / Path(__file__).stem),
            )
        )
        plot_stem = os.environ.get(
            "PN_PORT_PLOT_STEM",
            f"{Path(stl_paths['closed']).stem}_detected_ports",
        ).strip() or f"{Path(stl_paths['closed']).stem}_detected_ports"
        port_plot_html = str((plot_output_dir / f"{plot_stem}.html").resolve())
        port_plot_json = str((plot_output_dir / f"{plot_stem}.json").resolve())
        try:
            _write_port_detection_plot(
                closed_stl_path=stl_paths["closed"],
                inlet_stl_path=stl_paths["inlet"],
                outlet_stl_path=stl_paths["outlet"],
                inlet_center_norm=inlet_center,
                inlet_normal=inlet_normal,
                outlet_center_norm=outlet_center_plot,
                outlet_normal=outlet_normal_plot,
                norm_center=center,
                norm_scale=scale,
                output_html_path=port_plot_html,
                output_json_path=port_plot_json,
            )
        except Exception as exc:
            warnings.warn(f"Failed to write inlet/outlet geometry plot: {exc}")
    else:
        print("[stage] PN_WRITE_PORT_PLOT=0; skipping inlet/outlet geometry plot", flush=True)

    min_bs_inlet = int(max(1, _env_int("PN_MIN_BS_INLET", 16)))
    min_bs_outlet = int(max(1, _env_int("PN_MIN_BS_OUTLET", 16)))
    min_bs_noslip = int(max(1, _env_int("PN_MIN_BS_NOSLIP", 64)))
    min_bs_interior = int(max(1, _env_int("PN_MIN_BS_INTERIOR", 128)))
    min_integral_batch_size = int(max(1, _env_int("PN_MIN_INTEGRAL_BATCH_SIZE", 16)))

    cfg_bs_inlet = int(OmegaConf.select(cfg, "batch_size.inlet", default=min_bs_inlet))
    cfg_bs_outlet = int(OmegaConf.select(cfg, "batch_size.outlet", default=min_bs_outlet))
    cfg_bs_noslip = int(
        OmegaConf.select(
            cfg,
            "batch_size.no_slip",
            default=OmegaConf.select(cfg, "batch_size.wall", default=min_bs_noslip),
        )
    )
    cfg_bs_interior = int(OmegaConf.select(cfg, "batch_size.interior", default=min_bs_interior))

    batch_inlet = int(max(min_bs_inlet, cfg_bs_inlet))
    batch_outlet = int(max(min_bs_outlet, cfg_bs_outlet))
    batch_no_slip = int(max(min_bs_noslip, cfg_bs_noslip))
    batch_interior = int(max(min_bs_interior, cfg_bs_interior))
    if is_thin_geometry and auto_thin_batch_rebalance:
        if not _env_is_set("PN_BS_INTERIOR"):
            batch_interior = int(max(batch_interior, round(batch_interior * float(thin_interior_batch_mult))))
        if not _env_is_set("PN_BS_NOSLIP"):
            batch_no_slip = int(max(min_bs_noslip, round(batch_no_slip * float(thin_noslip_batch_mult))))
        print(
            "[stage] thin-geometry batch rebalance active | "
            f"batch_size(inlet={batch_inlet}, outlet={batch_outlet}, no_slip={batch_no_slip}, interior={batch_interior})",
            flush=True,
        )

    batch_inlet = int(max(min_bs_inlet, _env_int("PN_BS_INLET", batch_inlet)))
    batch_outlet = int(max(min_bs_outlet, _env_int("PN_BS_OUTLET", batch_outlet)))
    batch_no_slip = int(max(min_bs_noslip, _env_int("PN_BS_NOSLIP", batch_no_slip)))
    batch_interior = int(max(min_bs_interior, _env_int("PN_BS_INTERIOR", batch_interior)))
    integral_batch_size = int(max(min_integral_batch_size, _env_int("PN_INTEGRAL_BATCH_SIZE", batch_outlet)))
    integral_constraint_batch = int(max(1, _env_int("PN_INTEGRAL_CONSTRAINT_BATCH", 1)))
    outlet_flux_sign = _env_float("PN_OUTLET_FLUX_SIGN", 1.0)

    if auto_flow_rebalance and use_outlet_flux_constraint:
        if not _env_is_set("PN_INTEGRAL_BATCH_SIZE"):
            integral_batch_size = int(max(integral_batch_size, 512))
        if not _env_is_set("PN_INTEGRAL_CONSTRAINT_BATCH"):
            integral_constraint_batch = int(max(integral_constraint_batch, 4))
        print(
            "[stage] flow rebalance integral sampling | "
            f"integral_batch={integral_batch_size}, integral_constraint_batch={integral_constraint_batch}",
            flush=True,
        )

    batch_scale = max(1.0e-6, _env_float("PN_BS_SCALE", 1.0))
    if abs(batch_scale - 1.0) > 1.0e-9:
        batch_inlet = int(max(min_bs_inlet, round(batch_inlet * batch_scale)))
        batch_outlet = int(max(min_bs_outlet, round(batch_outlet * batch_scale)))
        batch_no_slip = int(max(min_bs_noslip, round(batch_no_slip * batch_scale)))
        batch_interior = int(max(min_bs_interior, round(batch_interior * batch_scale)))
        integral_batch_size = int(max(min_integral_batch_size, round(integral_batch_size * batch_scale)))
        print(
            "[stage] global batch scaling applied | "
            f"scale={batch_scale:.4f} | "
            f"inlet={batch_inlet}, outlet={batch_outlet}, no_slip={batch_no_slip}, interior={batch_interior}, integral_batch={integral_batch_size}",
            flush=True,
        )

    if _env_bool("PN_AUTO_BATCH_CAP", True):
        cap_inlet = int(max(min_bs_inlet, _env_int("PN_BS_CAP_INLET", 64)))
        cap_outlet = int(max(min_bs_outlet, _env_int("PN_BS_CAP_OUTLET", 64)))
        cap_noslip = int(max(min_bs_noslip, _env_int("PN_BS_CAP_NOSLIP", 256)))
        cap_interior = int(max(min_bs_interior, _env_int("PN_BS_CAP_INTERIOR", 512)))
        cap_integral = int(max(min_integral_batch_size, _env_int("PN_INTEGRAL_BATCH_CAP", 512)))

        uncapped = (batch_inlet, batch_outlet, batch_no_slip, batch_interior, integral_batch_size)
        batch_inlet = min(batch_inlet, cap_inlet)
        batch_outlet = min(batch_outlet, cap_outlet)
        batch_no_slip = min(batch_no_slip, cap_noslip)
        batch_interior = min(batch_interior, cap_interior)
        integral_batch_size = min(integral_batch_size, cap_integral)
        capped = (batch_inlet, batch_outlet, batch_no_slip, batch_interior, integral_batch_size)
        if capped != uncapped:
            print(
                "[stage] OOM guard batch caps applied | "
                f"caps(inlet={cap_inlet}, outlet={cap_outlet}, no_slip={cap_noslip}, interior={cap_interior}, integral_batch={cap_integral})",
                flush=True,
            )

    print(
        "[stage] effective batch sizes | "
        f"inlet={batch_inlet}, outlet={batch_outlet}, no_slip={batch_no_slip}, interior={batch_interior}, "
        f"integral_batch={integral_batch_size}",
        flush=True,
    )
    outlet_surface_area = _compute_surface_area_from_stl(stl_paths["outlet"], scale)
    selected_flux_surface_meshes = [outlet_mesh]
    selected_flux_surface_paths = [stl_paths["outlet"]]
    selected_flux_surface_areas = [outlet_surface_area]

    if use_outlet_flux_constraint and use_integral_stl and integral_flux_mesh_candidates:
        min_flux_area = float(flux_area_floor_ratio) * float(outlet_surface_area)
        candidate_triples: list[tuple[Tessellation, str, float]] = []
        for mesh, path in zip(integral_flux_mesh_candidates, integral_flux_stl_candidates):
            area_norm = _compute_surface_area_from_stl(path, scale)
            if area_norm >= min_flux_area:
                candidate_triples.append((mesh, path, area_norm))
            else:
                print(
                    "[stage] skipping integral candidate below area floor | "
                    f"path={path} | area={area_norm:.6f} | min_required={min_flux_area:.6f}",
                    flush=True,
                )

        if candidate_triples:
            desired_count = flux_section_count_requested if flux_section_count_requested > 0 else len(candidate_triples)
            if desired_count > len(candidate_triples):
                warnings.warn(
                    f"Requested PN_FLUX_SECTION_COUNT={desired_count}, but only {len(candidate_triples)} "
                    f"integral STL candidates satisfy area floor ratio={flux_area_floor_ratio}. Using {len(candidate_triples)}."
                )
            keep_count = max(1, min(desired_count, len(candidate_triples)))
            kept = candidate_triples[:keep_count]
            selected_flux_surface_meshes = [m for m, _, _ in kept]
            selected_flux_surface_paths = [p for _, p, _ in kept]
            selected_flux_surface_areas = [a for _, _, a in kept]
            print(
                "[stage] selected flux sections from integral STL candidates | "
                f"count={len(selected_flux_surface_meshes)} | "
                f"weight_mode={flux_weight_mode}",
                flush=True,
            )
            for i, (p, a) in enumerate(zip(selected_flux_surface_paths, selected_flux_surface_areas)):
                print(
                    f"[stage]   flux_section[{i}]={p} | area={a:.6f}",
                    flush=True,
                )
        else:
            warnings.warn(
                "No integral STL candidates passed PN_FLUX_AREA_FLOOR_RATIO; "
                "falling back to outlet STL for flux constraint."
            )
    elif use_outlet_flux_constraint and not use_integral_stl:
        print(
            "[stage] flux section selection: using outlet STL only (PN_USE_INTEGRAL_STL=0)",
            flush=True,
        )

    flux_sections: list[dict[str, object]] = []
    if (
        not flux_section_directions
        and not manifest_flux_section_directions
        and len(selected_flux_surface_paths) >= 4
    ):
        flux_section_directions = ["-x", "-x", "skip", "-y"] + [
            "normal" for _ in range(len(selected_flux_surface_paths) - 4)
        ]
        print(
            "[stage] PN_FLUX_SECTION_DIRECTIONS not set; applying default directional layout "
            "for first 4 sections: ['-x', '-x', 'skip', '-y']",
            flush=True,
        )
    if flux_section_directions and len(flux_section_directions) > len(selected_flux_surface_paths):
        warnings.warn(
            f"PN_FLUX_SECTION_DIRECTIONS has {len(flux_section_directions)} entries, "
            f"but only {len(selected_flux_surface_paths)} flux section(s) are available. Extra entries are ignored."
        )
    for i, (mesh_i, path_i, area_i) in enumerate(
        zip(selected_flux_surface_meshes, selected_flux_surface_paths, selected_flux_surface_areas)
    ):
        source_idx = _integral_index_from_path(path_i)
        source_idx_for_logs = int(source_idx) if source_idx is not None else int(i)

        if i < len(flux_section_directions):
            direction_i = flux_section_directions[i]
        elif (
            source_idx is not None
            and source_idx < len(manifest_flux_section_directions)
        ):
            direction_i = manifest_flux_section_directions[source_idx]
        else:
            direction_i = "normal"

        x_min, x_max, y_min, y_max = _compute_surface_xy_spans_from_stl(path_i)
        if direction_i == "skip":
            print(
                "[stage] skipping configured flux section | "
                f"idx={source_idx_for_logs} | surface={os.path.basename(path_i)} | "
                f"x_span=[{x_min:.3f},{x_max:.3f}] | y_span=[{y_min:.3f},{y_max:.3f}]",
                flush=True,
            )
            continue
        flux_sections.append(
            {
                "source_idx": source_idx_for_logs,
                "mesh": mesh_i,
                "path": path_i,
                "area": float(area_i),
                "direction": direction_i,
                "x_span": (float(x_min), float(x_max)),
                "y_span": (float(y_min), float(y_max)),
            }
        )
        print(
            "[stage] active flux section | "
            f"idx={source_idx_for_logs} | direction={direction_i} | surface={os.path.basename(path_i)} | "
            f"x_span=[{x_min:.3f},{x_max:.3f}] | y_span=[{y_min:.3f},{y_max:.3f}]",
            flush=True,
        )

    if use_outlet_flux_constraint and not flux_sections:
        warnings.warn(
            "All configured flux sections were skipped. Disabling outlet flux constraints for this run."
        )
        use_outlet_flux_constraint = False

    # make domain
    _stage_log("building domain/nodes", run_started)
    domain = Domain()

    # make list of nodes to unroll graph on
    ns = NavierStokes(nu=nu * scale, rho=1.0, dim=3, time=False)
    normal_dot_vel = NormalDotVec(["u", "v", "w"])
    residual_adapter_enable = _env_bool("PN_RESIDUAL_ADAPTER_ENABLE", False)
    residual_scale = float(_env_float("PN_RESIDUAL_SCALE", 1.0))
    residual_freeze_base = _env_bool("PN_RESIDUAL_FREEZE_BASE", True)
    residual_base_node_name = os.environ.get("PN_RESIDUAL_BASE_NODE_NAME", "flow_network").strip() or "flow_network"
    residual_delta_node_name = (
        os.environ.get("PN_RESIDUAL_DELTA_NODE_NAME", "flow_network_residual").strip() or "flow_network_residual"
    )

    flow_net = None
    if residual_adapter_enable:
        if residual_base_node_name == residual_delta_node_name:
            raise ValueError(
                "PN_RESIDUAL_BASE_NODE_NAME and PN_RESIDUAL_DELTA_NODE_NAME must be different "
                f"(both were '{residual_base_node_name}')."
            )
        flow_base_net = instantiate_arch(
            input_keys=[Key("x"), Key("y"), Key("z")],
            output_keys=[Key("u_base"), Key("v_base"), Key("w_base"), Key("p_base")],
            cfg=cfg.arch.fully_connected,
        )
        flow_delta_net = instantiate_arch(
            input_keys=[Key("x"), Key("y"), Key("z")],
            output_keys=[Key("u_delta"), Key("v_delta"), Key("w_delta"), Key("p_delta")],
            cfg=cfg.arch.fully_connected,
        )
        if residual_freeze_base:
            for p in flow_base_net.parameters():
                p.requires_grad_(False)

        flow_prediction_nodes = [
            flow_base_net.make_node(
                name=residual_base_node_name,
                optimize=not residual_freeze_base,
            ),
            flow_delta_net.make_node(name=residual_delta_node_name, optimize=True),
            Node.from_sympy(Symbol("u_base") + residual_scale * Symbol("u_delta"), "u"),
            Node.from_sympy(Symbol("v_base") + residual_scale * Symbol("v_delta"), "v"),
            Node.from_sympy(Symbol("w_base") + residual_scale * Symbol("w_delta"), "w"),
            Node.from_sympy(Symbol("p_base") + residual_scale * Symbol("p_delta"), "p"),
        ]
        print(
            "[stage] residual adapter enabled | "
            f"base_node={residual_base_node_name} | delta_node={residual_delta_node_name} | "
            f"scale={residual_scale:.6g} | freeze_base={residual_freeze_base}",
            flush=True,
        )
    else:
        flow_net = instantiate_arch(
            input_keys=[Key("x"), Key("y"), Key("z")],
            output_keys=[Key("u"), Key("v"), Key("w"), Key("p")],
            cfg=cfg.arch.fully_connected,
        )
        flow_prediction_nodes = [flow_net.make_node(name="flow_network")]

    if vel_mag_cap > 0.0:
        vel_mag = sqrt(Symbol("u") ** 2 + Symbol("v") ** 2 + Symbol("w") ** 2 + 1.0e-12)
        vel_over_cap = vel_mag - float(vel_mag_cap)
        # CUDA-graph-safe smooth ReLU: 0.5 * (x + sqrt(x^2 + eps))
        vel_cap_excess = 0.5 * (vel_over_cap + sqrt(vel_over_cap**2 + 1.0e-12))
        flow_prediction_nodes = list(flow_prediction_nodes) + [
            Node.from_sympy(vel_cap_excess, "vel_cap_excess")
        ]

    nodes = (
        ns.make_nodes()
        + normal_dot_vel.make_nodes()
        + flow_prediction_nodes
    )
    _stage_log("nodes ready", run_started)

    if training_mode == "supervised":
        sup_csv_path = to_absolute_path(os.environ.get("PN_SUPERVISION_CSV", "./CASE1_all.csv"))
        sup_max_samples = int(max(1, _env_int("PN_SUP_MAX_SAMPLES", 250000)))
        sup_seed = int(_env_int("PN_SUP_SEED", 1337))
        sup_sample_mode = _env_choice("PN_SUP_SAMPLE_MODE", "head", ("head", "reservoir"))
        sup_include_w = _env_bool("PN_SUP_INCLUDE_W", True)
        sup_pressure_unit = _env_choice("PN_SUP_PRESSURE_UNIT", "bar", ("pa", "bar"))
        sup_pressure_scale = 1.0e-5 if sup_pressure_unit == "bar" else 1.0
        sup_drop_nonfinite = _env_bool("PN_SUP_DROP_NONFINITE", True)
        sup_bbox_tol = _env_float("PN_SUP_BBOX_TOL", 1.0e-6)
        sup_val_frac = float(np.clip(_env_float("PN_SUP_VAL_FRAC", 0.05), 0.0, 0.95))
        sup_batch_size = int(max(32, _env_int("PN_SUP_BATCH_SIZE", 4096)))
        sup_val_batch_size = int(max(32, _env_int("PN_SUP_VAL_BATCH_SIZE", 8192)))
        sup_w_u = _env_float("PN_SUP_W_U", 1.0)
        sup_w_v = _env_float("PN_SUP_W_V", 1.0)
        sup_w_p = _env_float("PN_SUP_W_P", 1.0)
        sup_w_w = _env_float("PN_SUP_W_W", 1.0)
        sup_auto_balance = _env_bool("PN_SUP_AUTO_BALANCE", True)
        sup_auto_clip_min = max(_env_float("PN_SUP_AUTO_CLIP_MIN", 0.1), 1.0e-9)
        sup_auto_clip_max = max(_env_float("PN_SUP_AUTO_CLIP_MAX", 10.0), sup_auto_clip_min)
        sup_auto_eps = max(_env_float("PN_SUP_AUTO_EPS", 1.0e-12), 1.0e-18)
        sup_stage2_weight_scale = float(max(_env_float("PN_SUP_STAGE2_WEIGHT_SCALE", 1.0), 0.0))

        center_np = np.asarray(center, dtype=np.float64)
        extents_np = np.asarray(closed_extents_raw, dtype=np.float64)
        bounds_min = tuple((center_np - 0.5 * extents_np).tolist())
        bounds_max = tuple((center_np + 0.5 * extents_np).tolist())

        _stage_log("loading supervision CSV", run_started)
        sup = _load_supervision_csv_samples(
            csv_path=sup_csv_path,
            max_samples=sup_max_samples,
            seed=sup_seed,
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            bbox_tol=sup_bbox_tol,
            sample_mode=sup_sample_mode,
            include_w=sup_include_w,
            pressure_scale=sup_pressure_scale,
            drop_nonfinite=sup_drop_nonfinite,
        )
        n_sup = int(sup["x"].shape[0])
        print(
            "[stage] supervision samples loaded | "
            f"path={sup_csv_path} | sampled={n_sup} | "
            f"total_rows={int(sup['n_total_rows'][0,0])} | "
            f"parsed_rows={int(sup['n_parsed_rows'][0,0])} | "
            f"bbox_rejected={int(sup['n_bbox_rejected_rows'][0,0])} | "
            f"nonfinite_rejected={int(sup['n_nonfinite_rejected_rows'][0,0])} | "
            f"sample_mode={sup_sample_mode} | pressure_unit={sup_pressure_unit}",
            flush=True,
        )
        if n_sup <= 0:
            raise RuntimeError("No supervision samples were loaded from CSV.")

        invar_all = {"x": sup["x"].copy(), "y": sup["y"].copy(), "z": sup["z"].copy()}
        invar_all = normalize_invar(invar_all, center, scale, dims=3)
        outvar_all = {
            "u": sup["u"].copy(),
            "v": sup["v"].copy(),
            "p": sup["p"].copy(),
        }
        if sup_include_w:
            outvar_all["w"] = sup["w"].copy()

        train_idx, val_idx = _split_train_val_indices(n_sup, val_fraction=sup_val_frac, seed=sup_seed + 11)
        invar_train = {k: v[train_idx] for k, v in invar_all.items()}
        outvar_train = {k: v[train_idx] for k, v in outvar_all.items()}
        invar_val = {k: v[val_idx] for k, v in invar_all.items()}
        outvar_val = {k: v[val_idx] for k, v in outvar_all.items()}

        print(
            "[stage] supervision split | "
            f"train={int(train_idx.shape[0])} | val={int(val_idx.shape[0])} | "
            f"targets={list(outvar_train.keys())}",
            flush=True,
        )

        target_mean_sq: dict[str, float] = {}
        target_auto_factor: dict[str, float] = {}
        for key, val in outvar_train.items():
            arr = np.asarray(val, dtype=np.float64).reshape(-1)
            mean_sq = float(np.mean(np.square(arr))) if arr.size > 0 else 0.0
            target_mean_sq[key] = mean_sq
            target_auto_factor[key] = 1.0

        valid_ms = [ms for ms in target_mean_sq.values() if np.isfinite(ms) and ms > sup_auto_eps]
        if sup_auto_balance and len(valid_ms) > 0:
            ref_ms = float(np.median(np.asarray(valid_ms, dtype=np.float64)))
            for key, mean_sq in target_mean_sq.items():
                if not np.isfinite(mean_sq) or mean_sq <= sup_auto_eps:
                    target_auto_factor[key] = 1.0
                    continue
                raw = ref_ms / mean_sq
                target_auto_factor[key] = float(np.clip(raw, sup_auto_clip_min, sup_auto_clip_max))

        target_rms_str = ", ".join(
            f"{k}:{np.sqrt(max(v, 0.0)):.6g}" for k, v in sorted(target_mean_sq.items())
        )
        auto_factor_str = ", ".join(
            f"{k}:{target_auto_factor.get(k, 1.0):.6g}" for k in sorted(target_auto_factor.keys())
        )
        print(
            "[stage] supervision scaling | "
            f"target_rms={{{target_rms_str}}} | "
            f"auto_balance={sup_auto_balance} | auto_clip=[{sup_auto_clip_min:.3g}, {sup_auto_clip_max:.3g}] | "
            f"auto_factors={{{auto_factor_str}}}",
            flush=True,
        )

        sup_nodes = list(flow_prediction_nodes)
        sup_base_weight_cfg = {
            "u": float(sup_w_u),
            "v": float(sup_w_v),
            "p": float(sup_w_p),
        }
        if "w" in outvar_train:
            sup_base_weight_cfg["w"] = float(sup_w_w)
        sup_effective_weight = {
            key: float(sup_base_weight_cfg[key]) * float(target_auto_factor.get(key, 1.0))
            for key in sup_base_weight_cfg.keys()
        }
        sup_effective_weight_str = ", ".join(
            f"{k}:{float(v):.6g}" for k, v in sorted(sup_effective_weight.items())
        )
        print(f"[stage] supervision effective weights={{{sup_effective_weight_str}}}", flush=True)

        def _add_supervised_constraint(d: Domain, weight_scale: float, tag: str) -> None:
            weight_scale = float(max(weight_scale, 0.0))
            if weight_scale <= 0.0:
                return
            lw = {
                key: np.full_like(val, float(sup_effective_weight[key]) * weight_scale, dtype=np.float32)
                for key, val in outvar_train.items()
            }
            sup_constraint = PointwiseConstraint.from_numpy(
                nodes=sup_nodes,
                invar=invar_train,
                outvar=outvar_train,
                batch_size=min(sup_batch_size, int(invar_train["x"].shape[0])),
                lambda_weighting=lw,
                shuffle=True,
            )
            d.add_constraint(sup_constraint, tag)
            if int(val_idx.shape[0]) > 0:
                validator = PointwiseValidator(
                    nodes=sup_nodes,
                    invar=invar_val,
                    true_outvar=outvar_val,
                    batch_size=min(sup_val_batch_size, int(invar_val["x"].shape[0])),
                )
                d.add_validator(validator)

        def make_supervised_domain(weight_scale: float = 1.0) -> Domain:
            d = Domain()
            _add_supervised_constraint(d, weight_scale=weight_scale, tag="supervised_uvp")
            return d

        def make_stage3_hybrid_domain(physics_scale: float, supervised_scale: float) -> Domain:
            d = Domain()
            physics_scale = float(max(physics_scale, 0.0))
            _add_supervised_constraint(
                d,
                weight_scale=float(max(supervised_scale, 0.0)),
                tag="supervised_stage3_transition",
            )

            # add constraints to solver
            # inlet
            if inlet_profile_mode == "parabolic":
                u, v, w = circular_parabola(
                    Symbol("x"),
                    Symbol("y"),
                    Symbol("z"),
                    center=inlet_center,
                    normal=inlet_normal,
                    radius=inlet_radius,
                    max_vel=inlet_vel,
                )
            else:
                u, v, w = uniform_plug(
                    normal=inlet_normal,
                    max_vel=inlet_vel,
                )
            if not disable_inlet_bc:
                inlet = PointwiseBoundaryConstraint(
                    nodes=nodes,
                    geometry=inlet_mesh,
                    outvar={"u": u, "v": v, "w": w},
                    batch_size=batch_inlet,
                    fixed_dataset=constraint_fixed_dataset,
                    lambda_weighting={
                        "u": float(w_inlet) * physics_scale,
                        "v": float(w_inlet) * physics_scale,
                        "w": float(w_inlet) * physics_scale,
                    },
                )
                d.add_constraint(inlet, "inlet")

            # outlet
            outlet = PointwiseBoundaryConstraint(
                nodes=nodes,
                geometry=outlet_mesh,
                outvar={"p": 0},
                batch_size=batch_outlet,
                fixed_dataset=constraint_fixed_dataset,
                lambda_weighting={"p": float(w_outlet_p) * physics_scale},
            )
            d.add_constraint(outlet, "outlet")

            if use_outlet_flux_constraint and physics_scale > 0.0:
                inlet_speed_mean_factor = 0.5 if inlet_profile_mode == "parabolic" else 1.0
                target_outlet_flux = (
                    float(outlet_flux_sign)
                    * float(inlet_vel)
                    * float(inlet_area)
                    * float(inlet_speed_mean_factor)
                )
                target_outlet_flux_mag = abs(float(target_outlet_flux))
                n_flux_sections = max(1, len(flux_sections))
                if flux_weight_mode == "split_total":
                    per_flux_weight = (float(w_outlet_flux) * physics_scale) / float(n_flux_sections)
                else:
                    per_flux_weight = float(w_outlet_flux) * physics_scale
                axis_to_var = {"x": "u", "y": "v", "z": "w"}
                for j, section in enumerate(flux_sections):
                    flux_mesh_i = section["mesh"]
                    flux_area_i = float(section["area"])
                    direction_i = str(section["direction"]).lower()
                    if direction_i in {"normal", "+normal", "-normal"}:
                        if direction_i == "normal":
                            target_i = float(target_outlet_flux)
                        elif direction_i == "+normal":
                            target_i = float(target_outlet_flux_mag)
                        else:
                            target_i = -float(target_outlet_flux_mag)
                        out_key = "normal_dot_vel"
                    else:
                        sign_i = 1.0 if direction_i.startswith("+") else -1.0
                        axis_i = direction_i[-1]
                        out_key = axis_to_var.get(axis_i, "normal_dot_vel")
                        target_i = sign_i * float(target_outlet_flux_mag)
                    outlet_flux_constraint = IntegralBoundaryConstraint(
                        nodes=nodes,
                        geometry=flux_mesh_i,
                        outvar={out_key: target_i},
                        batch_size=integral_constraint_batch,
                        integral_batch_size=integral_batch_size,
                        fixed_dataset=constraint_fixed_dataset,
                        lambda_weighting={out_key: per_flux_weight},
                    )
                    name = "outlet_flux" if j == 0 else f"outlet_flux_{j}"
                    d.add_constraint(outlet_flux_constraint, name)

            # no slip
            no_slip = PointwiseBoundaryConstraint(
                nodes=nodes,
                geometry=noslip_mesh,
                outvar={"u": 0, "v": 0, "w": 0},
                batch_size=batch_no_slip,
                fixed_dataset=constraint_fixed_dataset,
                lambda_weighting={
                    "u": float(w_noslip) * physics_scale,
                    "v": float(w_noslip) * physics_scale,
                    "w": float(w_noslip) * physics_scale,
                },
            )
            d.add_constraint(no_slip, "no_slip")

            # interior
            interior_outvar = {"continuity": 0, "momentum_x": 0, "momentum_y": 0, "momentum_z": 0}
            interior_lambda_weighting = {
                "continuity": float(w_interior) * physics_scale,
                "momentum_x": float(w_interior) * physics_scale,
                "momentum_y": float(w_interior) * physics_scale,
                "momentum_z": float(w_interior) * physics_scale,
            }
            if vel_mag_cap > 0.0:
                interior_outvar["vel_cap_excess"] = 0
                interior_lambda_weighting["vel_cap_excess"] = float(w_vel_cap) * physics_scale
            interior = PointwiseInteriorConstraint(
                nodes=nodes,
                geometry=interior_mesh,
                outvar=interior_outvar,
                batch_size=batch_interior,
                fixed_dataset=constraint_fixed_dataset,
                lambda_weighting=interior_lambda_weighting,
            )
            d.add_constraint(interior, "interior")
            return d

        base_network_dir = str(getattr(cfg, "network_dir", "."))
        total_steps = int(max(getattr(cfg.training, "max_steps", 1), 1))
        default_stage1 = max(1, total_steps // 2)
        default_stage2 = max(total_steps - default_stage1, 0)
        stage1_steps = int(max(0, _env_int("PN_STAGE1_SUP_STEPS", default_stage1)))
        stage2_steps = int(max(0, _env_int("PN_STAGE2_SUP_STEPS", default_stage2)))
        stage3_enable = _env_bool("PN_STAGE3_ENABLE", False)
        stage3_steps = int(max(0, _env_int("PN_STAGE3_STEPS", 0)))
        stage3_phases = int(max(2, _env_int("PN_STAGE3_PHASES", 8)))
        stage3_ramp_frac = float(np.clip(_env_float("PN_STAGE3_RAMP_FRAC", 0.6), 0.0, 1.0))
        stage3_physics_start = float(max(_env_float("PN_STAGE3_PHYSICS_START", 0.05), 0.0))
        stage3_supervised_start = float(max(_env_float("PN_STAGE3_SUPERVISED_START", 1.0), 0.0))
        stage3_supervised_floor = float(max(_env_float("PN_STAGE3_SUPERVISED_FLOOR", 0.0), 0.0))
        stage3_init_source = _env_choice("PN_STAGE3_INIT_SOURCE", "stage1", ("stage1", "stage2", "last"))
        stage3_init_dir_env = os.environ.get("PN_STAGE3_INIT_DIR", "").strip()
        stage4_enable = _env_bool("PN_STAGE4_ENABLE", False)
        stage4_steps = int(max(0, _env_int("PN_STAGE4_STEPS", 0)))
        stage4_init_source = _env_choice("PN_STAGE4_INIT_SOURCE", "last", ("stage1", "stage2", "stage3", "last"))
        stage4_init_dir_env = os.environ.get("PN_STAGE4_INIT_DIR", "").strip()
        freeze_last_from_stage2 = _env_bool("PN_FREEZE_ALL_BUT_LAST_FROM_STAGE2", False)
        freeze_last_from_stage3 = _env_bool("PN_FREEZE_ALL_BUT_LAST_FROM_STAGE3", False)
        train_last_hidden_from_stage2 = int(max(0, _env_int("PN_TRAIN_LAST_HIDDEN_LAYERS_FROM_STAGE2", 0)))
        train_last_hidden_from_stage3 = int(max(0, _env_int("PN_TRAIN_LAST_HIDDEN_LAYERS_FROM_STAGE3", 0)))

        def _set_all_layers_trainable(model) -> None:
            for p in model.parameters():
                p.requires_grad_(True)

        def _freeze_all_but_last_layer(model) -> None:
            for p in model.parameters():
                p.requires_grad_(False)
            final_layer = getattr(getattr(model, "_impl", None), "final_layer", None)
            if final_layer is None:
                warnings.warn(
                    "PN_FREEZE_ALL_BUT_LAST_* requested, but flow_net final_layer was not found. "
                    "Keeping all layers trainable."
                )
                _set_all_layers_trainable(model)
                return
            for p in final_layer.parameters():
                p.requires_grad_(True)

        def _freeze_all_but_tail_hidden_layers(model, n_last_hidden: int) -> None:
            n_last_hidden = int(max(0, n_last_hidden))
            for p in model.parameters():
                p.requires_grad_(False)
            impl = getattr(model, "_impl", None)
            layers = getattr(impl, "layers", None)
            final_layer = getattr(impl, "final_layer", None)
            if layers is None or final_layer is None:
                warnings.warn(
                    "PN_TRAIN_LAST_HIDDEN_LAYERS_FROM_STAGE* requested, but flow_net hidden/final layers "
                    "were not found. Keeping all layers trainable."
                )
                _set_all_layers_trainable(model)
                return

            n_total_hidden = int(len(layers))
            start_idx = max(0, n_total_hidden - n_last_hidden)
            for i in range(start_idx, n_total_hidden):
                for p in layers[i].parameters():
                    p.requires_grad_(True)
            for p in final_layer.parameters():
                p.requires_grad_(True)

        def _configure_trainable_params_for_stage(stage_name: str) -> None:
            if not (
                freeze_last_from_stage2
                or freeze_last_from_stage3
                or train_last_hidden_from_stage2 > 0
                or train_last_hidden_from_stage3 > 0
            ):
                return
            if residual_adapter_enable:
                warnings.warn(
                    "PN_FREEZE_ALL_BUT_LAST_* / PN_TRAIN_LAST_HIDDEN_LAYERS_FROM_STAGE* "
                    "is only supported for non-residual flow_net. "
                    "Residual adapter run will ignore this freeze setting."
                )
                return
            if flow_net is None:
                return
            freeze_this_stage = False
            n_last_hidden_this_stage = 0
            if freeze_last_from_stage2 and (
                stage_name.startswith("stage2_")
                or stage_name.startswith("stage3_")
                or stage_name.startswith("stage4_")
            ):
                freeze_this_stage = True
            if freeze_last_from_stage3 and (
                stage_name.startswith("stage3_")
                or stage_name.startswith("stage4_")
            ):
                freeze_this_stage = True
            if train_last_hidden_from_stage2 > 0 and (
                stage_name.startswith("stage2_")
                or stage_name.startswith("stage3_")
                or stage_name.startswith("stage4_")
            ):
                n_last_hidden_this_stage = max(n_last_hidden_this_stage, train_last_hidden_from_stage2)
            if train_last_hidden_from_stage3 > 0 and (
                stage_name.startswith("stage3_")
                or stage_name.startswith("stage4_")
            ):
                n_last_hidden_this_stage = max(n_last_hidden_this_stage, train_last_hidden_from_stage3)

            if n_last_hidden_this_stage > 0:
                _freeze_all_but_tail_hidden_layers(flow_net, n_last_hidden=n_last_hidden_this_stage)
                mode = f"tail_hidden_layers_plus_final(n_last_hidden={n_last_hidden_this_stage})"
            elif freeze_this_stage:
                _freeze_all_but_last_layer(flow_net)
                mode = "last_layer_only"
            else:
                _set_all_layers_trainable(flow_net)
                mode = "all_layers"

            n_total = 0
            n_trainable = 0
            for p in flow_net.parameters():
                n_total += p.numel()
                if p.requires_grad:
                    n_trainable += p.numel()
            print(
                "[stage] trainable params config | "
                f"stage={stage_name} | mode={mode} | trainable={n_trainable} / total={n_total}",
                flush=True,
            )

        def split_steps(total: int, parts: int) -> list[int]:
            total = int(max(total, 0))
            parts = int(max(parts, 1))
            base = total // parts
            rem = total % parts
            return [base + (1 if i < rem else 0) for i in range(parts)]

        def make_stage_cfg(stage_name: str, max_steps: int, init_dir: str = "") -> PhysicsNeMoConfig:
            c = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
            c.training.max_steps = int(max_steps)
            c.network_dir = str(Path(base_network_dir) / stage_name)
            c.initialization_network_dir = str(init_dir) if init_dir else ""
            return c

        def solve_stage(stage_cfg: PhysicsNeMoConfig, stage_domain: Domain, stage_name: str) -> str:
            _configure_trainable_params_for_stage(stage_name)
            _stage_log(f"creating solver object ({stage_name})", run_started)
            slv = Solver(stage_cfg, stage_domain)
            _stage_log(f"solver object ready ({stage_name})", run_started)

            _write_geometry_runtime_metadata(
                network_dir=str(getattr(slv, "network_dir", _safe_getcwd())),
                stl_paths=stl_paths,
                center=center,
                scale=scale,
                inlet_normal=inlet_normal,
                inlet_center=inlet_center,
                inlet_radius=inlet_radius,
                inlet_area=inlet_area,
                fluid_centroid_raw=fluid_centroid_raw,
                inlet_profile_mode=inlet_profile_mode,
                closed_extents_raw=closed_extents_raw,
                thinness_ratio=thinness_ratio,
            )

            plot_every = 20
            plot_every_str = os.environ.get("PN_LOSS_PLOT_EVERY")
            if plot_every_str:
                try:
                    plot_every = max(1, int(plot_every_str))
                except ValueError:
                    print(
                        f"[loss_plot] Invalid PN_LOSS_PLOT_EVERY='{plot_every_str}', using 20",
                        flush=True,
                    )

            loss_plot_enable_env = os.environ.get("PN_LOSS_PLOT_ENABLE", "1").strip().lower()
            loss_plot_enabled = loss_plot_enable_env not in {"0", "false", "no", "off"}
            loss_plot_manager = _enable_loss_plotting(
                solver=slv,
                plot_every=plot_every,
                enabled=loss_plot_enabled,
            )

            interval_s = 30.0
            interval_str = os.environ.get("PN_HEARTBEAT_SECS")
            if interval_str:
                try:
                    interval_s = max(5.0, float(interval_str))
                except ValueError:
                    print(
                        f"[heartbeat] Invalid PN_HEARTBEAT_SECS='{interval_str}', using 30.0s",
                        flush=True,
                    )

            print(
                f"[heartbeat] starting solver ({stage_name}) with heartbeat every {interval_s:.1f}s",
                flush=True,
            )
            stop_event, heartbeat_thread, started_at = _start_solver_heartbeat(slv, interval_s)
            try:
                slv.solve()
            finally:
                if loss_plot_manager is not None:
                    loss_plot_manager.finalize()
                stop_event.set()
                heartbeat_thread.join(timeout=1.0)
                total_elapsed = time.time() - started_at
                print(
                    f"[heartbeat] solver exited ({stage_name}) | total_elapsed={total_elapsed:.1f}s",
                    flush=True,
                )
            return str(getattr(slv, "network_dir", stage_cfg.network_dir))

        print(
            "[stage] supervised training plan | "
            f"stage1_steps={stage1_steps} | stage2_steps={stage2_steps} | "
            f"stage3_enabled={stage3_enable} | stage3_steps={stage3_steps} | "
            f"stage4_enabled={stage4_enable} | stage4_steps={stage4_steps}",
            flush=True,
        )
        last_stage_dir = ""
        stage1_dir_default = str(Path(base_network_dir) / "stage1_supervised_uvp")
        stage2_dir_default = str(Path(base_network_dir) / "stage2_supervised_uvp_refine")
        if stage1_steps > 0:
            stage1_cfg = make_stage_cfg("stage1_supervised_uvp", stage1_steps, init_dir="")
            stage1_domain = make_supervised_domain(weight_scale=1.0)
            last_stage_dir = solve_stage(stage1_cfg, stage1_domain, "stage1_supervised_uvp")

        if stage2_steps > 0:
            stage2_cfg = make_stage_cfg(
                "stage2_supervised_uvp_refine",
                stage2_steps,
                init_dir=last_stage_dir,
            )
            stage2_domain = make_supervised_domain(weight_scale=sup_stage2_weight_scale)
            last_stage_dir = solve_stage(stage2_cfg, stage2_domain, "stage2_supervised_uvp_refine")

        if stage3_enable and stage3_steps > 0:
            if stage3_init_dir_env:
                stage3_init_dir = to_absolute_path(stage3_init_dir_env)
            elif stage3_init_source == "stage1":
                stage3_init_dir = stage1_dir_default
            elif stage3_init_source == "stage2":
                stage3_init_dir = stage2_dir_default
            else:
                stage3_init_dir = last_stage_dir

            if not os.path.exists(stage3_init_dir):
                print(
                    "[stage] stage3 init dir missing, falling back to last_stage_dir | "
                    f"requested={stage3_init_dir} | fallback={last_stage_dir}",
                    flush=True,
                )
                stage3_init_dir = last_stage_dir

            n_ramp = int(max(1, min(stage3_phases - 1, round(stage3_phases * stage3_ramp_frac))))
            n_decay = int(max(1, stage3_phases - n_ramp))
            phase_kinds = (["onramp"] * n_ramp) + (["decay"] * n_decay)
            phase_steps = split_steps(stage3_steps, len(phase_kinds))
            plan_parts: list[str] = []
            for i, kind in enumerate(phase_kinds):
                if kind == "onramp":
                    t = float(i + 1) / float(max(n_ramp, 1))
                    physics_scale_i = stage3_physics_start + (1.0 - stage3_physics_start) * t
                    supervised_scale_i = stage3_supervised_start
                else:
                    j = i - n_ramp
                    t = float(j + 1) / float(max(n_decay, 1))
                    physics_scale_i = 1.0
                    supervised_scale_i = max(
                        stage3_supervised_floor,
                        stage3_supervised_start * (1.0 - t),
                    )
                plan_parts.append(
                    f"{i+1}:{kind}:steps={phase_steps[i]}:phys={physics_scale_i:.3f}:sup={supervised_scale_i:.3f}"
                )
            print(
                "[stage] stage3 hybrid plan | "
                f"init={stage3_init_dir} | phases={len(phase_kinds)} | "
                + " | ".join(plan_parts),
                flush=True,
            )

            init_dir_i = stage3_init_dir
            for i, kind in enumerate(phase_kinds):
                steps_i = int(phase_steps[i])
                if steps_i <= 0:
                    continue
                if kind == "onramp":
                    t = float(i + 1) / float(max(n_ramp, 1))
                    physics_scale_i = stage3_physics_start + (1.0 - stage3_physics_start) * t
                    supervised_scale_i = stage3_supervised_start
                else:
                    j = i - n_ramp
                    t = float(j + 1) / float(max(n_decay, 1))
                    physics_scale_i = 1.0
                    supervised_scale_i = max(
                        stage3_supervised_floor,
                        stage3_supervised_start * (1.0 - t),
                    )

                stage_name_i = f"stage3_{kind}_{i+1:02d}"
                stage_cfg_i = make_stage_cfg(stage_name_i, steps_i, init_dir=init_dir_i)
                stage_domain_i = make_stage3_hybrid_domain(
                    physics_scale=float(physics_scale_i),
                    supervised_scale=float(supervised_scale_i),
                )
                print(
                    "[stage] stage3 phase launch | "
                    f"name={stage_name_i} | steps={steps_i} | "
                    f"physics_scale={physics_scale_i:.6f} | supervised_scale={supervised_scale_i:.6f}",
                    flush=True,
                )
                last_stage_dir = solve_stage(stage_cfg_i, stage_domain_i, stage_name_i)
                init_dir_i = last_stage_dir

        if stage4_enable and stage4_steps > 0:
            if stage4_init_dir_env:
                stage4_init_dir = to_absolute_path(stage4_init_dir_env)
            elif stage4_init_source == "stage1":
                stage4_init_dir = stage1_dir_default
            elif stage4_init_source == "stage2":
                stage4_init_dir = stage2_dir_default
            elif stage4_init_source == "stage3":
                stage4_init_dir = last_stage_dir
            else:
                stage4_init_dir = last_stage_dir

            if not stage4_init_dir or not os.path.exists(stage4_init_dir):
                print(
                    "[stage] stage4 init dir missing, falling back to last_stage_dir | "
                    f"requested={stage4_init_dir} | fallback={last_stage_dir}",
                    flush=True,
                )
                stage4_init_dir = last_stage_dir

            stage4_name = "stage4_physics_only"
            stage4_cfg = make_stage_cfg(stage4_name, stage4_steps, init_dir=stage4_init_dir)
            stage4_domain = make_stage3_hybrid_domain(
                physics_scale=1.0,
                supervised_scale=0.0,
            )
            print(
                "[stage] stage4 launch | "
                f"name={stage4_name} | steps={stage4_steps} | physics_scale=1.000000 | supervised_scale=0.000000",
                flush=True,
            )
            last_stage_dir = solve_stage(stage4_cfg, stage4_domain, stage4_name)

        print(
            f"[stage] supervised training complete | final_network_dir={last_stage_dir}",
            flush=True,
        )
        return

    def _add_physics_constraints(
        d: Domain,
        *,
        physics_scale: float = 1.0,
        stage_cluster_max: int | None = None,
    ) -> None:
        physics_scale = float(max(physics_scale, 0.0))
        using_cluster_stage = cluster_stage_enable and stage_cluster_max is not None

        if inlet_profile_mode == "parabolic":
            u, v, w = circular_parabola(
                Symbol("x"),
                Symbol("y"),
                Symbol("z"),
                center=inlet_center,
                normal=inlet_normal,
                radius=inlet_radius,
                max_vel=inlet_vel,
            )
        else:
            u, v, w = uniform_plug(normal=inlet_normal, max_vel=inlet_vel)

        if not disable_inlet_bc:
            inlet = PointwiseBoundaryConstraint(
                nodes=nodes,
                geometry=inlet_mesh,
                outvar={"u": u, "v": v, "w": w},
                batch_size=batch_inlet,
                fixed_dataset=constraint_fixed_dataset,
                lambda_weighting={
                    "u": float(w_inlet) * physics_scale,
                    "v": float(w_inlet) * physics_scale,
                    "w": float(w_inlet) * physics_scale,
                },
            )
            d.add_constraint(inlet, "inlet")
        else:
            print("[stage] PN_DISABLE_INLET_BC=1: inlet velocity boundary condition is disabled", flush=True)

        outlet = PointwiseBoundaryConstraint(
            nodes=nodes,
            geometry=outlet_mesh,
            outvar={"p": 0},
            batch_size=batch_outlet,
            fixed_dataset=constraint_fixed_dataset,
            lambda_weighting={"p": float(w_outlet_p) * physics_scale},
        )
        d.add_constraint(outlet, "outlet")

        if use_outlet_flux_constraint and physics_scale > 0.0:
            inlet_speed_mean_factor = 0.5 if inlet_profile_mode == "parabolic" else 1.0
            target_outlet_flux = float(outlet_flux_sign) * float(inlet_vel) * float(inlet_area) * float(inlet_speed_mean_factor)
            target_outlet_flux_mag = abs(float(target_outlet_flux))
            n_flux_sections = max(1, len(flux_sections))
            if flux_weight_mode == "split_total":
                per_flux_weight = (float(w_outlet_flux) * physics_scale) / float(n_flux_sections)
            else:
                per_flux_weight = float(w_outlet_flux) * physics_scale
            axis_to_var = {"x": "u", "y": "v", "z": "w"}
            for j, section in enumerate(flux_sections):
                flux_mesh_i = section["mesh"]
                direction_i = str(section["direction"]).lower()
                if direction_i in {"normal", "+normal", "-normal"}:
                    if direction_i == "normal":
                        target_i = float(target_outlet_flux)
                    elif direction_i == "+normal":
                        target_i = float(target_outlet_flux_mag)
                    else:
                        target_i = -float(target_outlet_flux_mag)
                    out_key = "normal_dot_vel"
                else:
                    sign_i = 1.0 if direction_i.startswith("+") else -1.0
                    axis_i = direction_i[-1]
                    out_key = axis_to_var.get(axis_i, "normal_dot_vel")
                    target_i = sign_i * float(target_outlet_flux_mag)
                outlet_flux_constraint = IntegralBoundaryConstraint(
                    nodes=nodes,
                    geometry=flux_mesh_i,
                    outvar={out_key: target_i},
                    batch_size=integral_constraint_batch,
                    integral_batch_size=integral_batch_size,
                    fixed_dataset=constraint_fixed_dataset,
                    lambda_weighting={out_key: per_flux_weight},
                )
                name = "outlet_flux" if j == 0 else f"outlet_flux_{j}"
                d.add_constraint(outlet_flux_constraint, name)

        if using_cluster_stage:
            stage_cluster_max = int(stage_cluster_max)
            if stage_cluster_max not in cluster_stage_dataset_cache:
                cluster_stage_dataset_cache[stage_cluster_max] = _load_cluster_stage_arrays(
                    cluster_stage_manifest,
                    max_cluster=stage_cluster_max,
                )
            wall_invar, interior_invar = cluster_stage_dataset_cache[stage_cluster_max]
            print(
                "[stage] staged cluster dataset | "
                f"stage_cluster_max={stage_cluster_max} | "
                f"wall_points={int(wall_invar['x'].shape[0])} | "
                f"interior_points={int(interior_invar['x'].shape[0])}",
                flush=True,
            )

            wall_zero = np.zeros_like(wall_invar["x"], dtype=np.float32)
            wall_outvar = {"u": wall_zero.copy(), "v": wall_zero.copy(), "w": wall_zero.copy()}
            wall_lw = {
                "u": np.full_like(wall_zero, float(w_noslip) * physics_scale, dtype=np.float32),
                "v": np.full_like(wall_zero, float(w_noslip) * physics_scale, dtype=np.float32),
                "w": np.full_like(wall_zero, float(w_noslip) * physics_scale, dtype=np.float32),
            }
            no_slip = PointwiseConstraint.from_numpy(
                nodes=nodes,
                invar=wall_invar,
                outvar=wall_outvar,
                batch_size=min(batch_no_slip, int(wall_invar["x"].shape[0])),
                lambda_weighting=wall_lw,
                shuffle=True,
            )
            d.add_constraint(no_slip, "no_slip")

            interior_zero = np.zeros_like(interior_invar["x"], dtype=np.float32)
            interior_outvar = {
                "continuity": interior_zero.copy(),
                "momentum_x": interior_zero.copy(),
                "momentum_y": interior_zero.copy(),
                "momentum_z": interior_zero.copy(),
            }
            interior_lw = {
                "continuity": np.full_like(interior_zero, float(w_interior) * physics_scale, dtype=np.float32),
                "momentum_x": np.full_like(interior_zero, float(w_interior) * physics_scale, dtype=np.float32),
                "momentum_y": np.full_like(interior_zero, float(w_interior) * physics_scale, dtype=np.float32),
                "momentum_z": np.full_like(interior_zero, float(w_interior) * physics_scale, dtype=np.float32),
            }
            if vel_mag_cap > 0.0:
                interior_outvar["vel_cap_excess"] = interior_zero.copy()
                interior_lw["vel_cap_excess"] = np.full_like(
                    interior_zero,
                    float(w_vel_cap) * physics_scale,
                    dtype=np.float32,
                )
            interior = PointwiseConstraint.from_numpy(
                nodes=nodes,
                invar=interior_invar,
                outvar=interior_outvar,
                batch_size=min(batch_interior, int(interior_invar["x"].shape[0])),
                lambda_weighting=interior_lw,
                shuffle=True,
            )
            d.add_constraint(interior, "interior")
        else:
            no_slip = PointwiseBoundaryConstraint(
                nodes=nodes,
                geometry=noslip_mesh,
                outvar={"u": 0, "v": 0, "w": 0},
                batch_size=batch_no_slip,
                fixed_dataset=constraint_fixed_dataset,
                lambda_weighting={
                    "u": float(w_noslip) * physics_scale,
                    "v": float(w_noslip) * physics_scale,
                    "w": float(w_noslip) * physics_scale,
                },
            )
            d.add_constraint(no_slip, "no_slip")

            _stage_log("building interior constraint (can be slow)", run_started)
            interior_outvar = {"continuity": 0, "momentum_x": 0, "momentum_y": 0, "momentum_z": 0}
            interior_lambda_weighting = {
                "continuity": float(w_interior) * physics_scale,
                "momentum_x": float(w_interior) * physics_scale,
                "momentum_y": float(w_interior) * physics_scale,
                "momentum_z": float(w_interior) * physics_scale,
            }
            if vel_mag_cap > 0.0:
                interior_outvar["vel_cap_excess"] = 0
                interior_lambda_weighting["vel_cap_excess"] = float(w_vel_cap) * physics_scale
            interior = PointwiseInteriorConstraint(
                nodes=nodes,
                geometry=interior_mesh,
                outvar=interior_outvar,
                batch_size=batch_interior,
                fixed_dataset=constraint_fixed_dataset,
                lambda_weighting=interior_lambda_weighting,
            )
            d.add_constraint(interior, "interior")
            _stage_log("interior constraint ready", run_started)

        if local_sup_enable:
            center_np = np.asarray(center, dtype=np.float64)
            extents_np = np.asarray(closed_extents_raw, dtype=np.float64)
            bounds_min = tuple((center_np - 0.5 * extents_np).tolist())
            bounds_max = tuple((center_np + 0.5 * extents_np).tolist())
            _stage_log("loading local supervision CSV (physics mode)", run_started)
            local_sup = _load_supervision_csv_samples(
                csv_path=local_sup_csv_path,
                max_samples=local_sup_max_samples,
                seed=local_sup_seed,
                bounds_min=bounds_min,
                bounds_max=bounds_max,
                bbox_tol=local_sup_bbox_tol,
                sample_mode=local_sup_sample_mode,
                include_w=local_sup_include_w,
                pressure_scale=local_sup_pressure_scale,
                drop_nonfinite=local_sup_drop_nonfinite,
            )
            x_raw = np.asarray(local_sup["x"], dtype=np.float32).reshape(-1)
            y_raw = np.asarray(local_sup["y"], dtype=np.float32).reshape(-1)
            mask = x_raw < float(local_sup_x_lt)
            use_y_lt = bool(np.isfinite(float(local_sup_y_lt)))
            if use_y_lt:
                mask = np.logical_and(mask, y_raw < float(local_sup_y_lt))
            n_total_local = int(x_raw.shape[0])
            n_kept_local = int(np.count_nonzero(mask))
            y_lt_desc = f"{float(local_sup_y_lt):.6f}" if use_y_lt else "off"
            print(
                "[stage] local supervision mask | "
                f"x_lt={float(local_sup_x_lt):.6f} | y_lt={y_lt_desc} | "
                f"kept={n_kept_local} / sampled={n_total_local} | "
                f"csv={local_sup_csv_path}",
                flush=True,
            )
            if n_kept_local <= 0:
                warnings.warn(
                    "PN_LOCAL_SUP_ENABLE=1 but no local supervision points matched the local mask. "
                    f"x_lt={float(local_sup_x_lt):.6f}, y_lt={y_lt_desc}, sampled={n_total_local}"
                )
            else:
                invar_local = {
                    "x": local_sup["x"][mask].copy(),
                    "y": local_sup["y"][mask].copy(),
                    "z": local_sup["z"][mask].copy(),
                }
                invar_local = normalize_invar(invar_local, center, scale, dims=3)
                outvar_local = {
                    "u": local_sup["u"][mask].copy(),
                    "v": local_sup["v"][mask].copy(),
                }
                if local_sup_include_w:
                    outvar_local["w"] = local_sup["w"][mask].copy()
                if local_sup_use_p:
                    outvar_local["p"] = local_sup["p"][mask].copy()

                sup_weight_cfg = {
                    "u": float(local_sup_w_u),
                    "v": float(local_sup_w_v),
                    "w": float(local_sup_w_w),
                    "p": float(local_sup_w_p),
                }
                local_lw = {
                    key: np.full_like(val, sup_weight_cfg[key], dtype=np.float32)
                    for key, val in outvar_local.items()
                }
                local_sup_constraint = PointwiseConstraint.from_numpy(
                    nodes=list(flow_prediction_nodes),
                    invar=invar_local,
                    outvar=outvar_local,
                    batch_size=min(local_sup_batch_size, int(invar_local["x"].shape[0])),
                    lambda_weighting=local_lw,
                    shuffle=True,
                )
                d.add_constraint(local_sup_constraint, "local_supervision_x_region")

    if cluster_stage_enable:
        num_stage_clusters = int(cluster_stage_manifest["num_clusters"])
        stage_steps = _split_stage_steps(
            int(max(getattr(cfg.training, "max_steps", 1), 1)),
            num_stage_clusters,
            override_csv=cluster_stage_steps_override,
        )
        base_network_dir = str(getattr(cfg, "network_dir", "."))
        init_dir = str(getattr(cfg, "initialization_network_dir", "")).strip()
        print(
            "[stage] cluster curriculum plan | "
            f"num_clusters={num_stage_clusters} | stage_steps={stage_steps} | "
            f"start_stage={cluster_stage_start}",
            flush=True,
        )
        for stage_idx in range(cluster_stage_start, num_stage_clusters):
            steps_i = int(stage_steps[stage_idx])
            if steps_i <= 0:
                continue
            stage_name = f"stage_cluster_{stage_idx:02d}"
            cfg_i = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
            cfg_i.training.max_steps = steps_i
            cfg_i.network_dir = str(Path(base_network_dir) / stage_name)
            cfg_i.initialization_network_dir = str(init_dir) if init_dir else ""
            stage_domain = Domain()
            _add_physics_constraints(stage_domain, physics_scale=1.0, stage_cluster_max=stage_idx)
            _stage_log(f"creating solver object ({stage_name})", run_started)
            slv = Solver(cfg_i, stage_domain)
            _stage_log(f"solver object ready ({stage_name})", run_started)
            _write_geometry_runtime_metadata(
                network_dir=str(getattr(slv, "network_dir", _safe_getcwd())),
                stl_paths=stl_paths,
                center=center,
                scale=scale,
                inlet_normal=inlet_normal,
                inlet_center=inlet_center,
                inlet_radius=inlet_radius,
                inlet_area=inlet_area,
                fluid_centroid_raw=fluid_centroid_raw,
                inlet_profile_mode=inlet_profile_mode,
                closed_extents_raw=closed_extents_raw,
                thinness_ratio=thinness_ratio,
            )
            interval_s = 30.0
            interval_str = os.environ.get("PN_HEARTBEAT_SECS")
            if interval_str:
                try:
                    interval_s = max(5.0, float(interval_str))
                except ValueError:
                    pass
            print(
                "[stage] cluster stage launch | "
                f"name={stage_name} | steps={steps_i} | init_dir={cfg_i.initialization_network_dir or 'none'}",
                flush=True,
            )
            stop_event, heartbeat_thread, started_at = _start_solver_heartbeat(slv, interval_s)
            try:
                slv.solve()
            finally:
                stop_event.set()
                heartbeat_thread.join(timeout=1.0)
                total_elapsed = time.time() - started_at
                print(
                    f"[heartbeat] solver exited ({stage_name}) | total_elapsed={total_elapsed:.1f}s",
                    flush=True,
                )
            init_dir = str(getattr(slv, "network_dir", cfg_i.network_dir))
        print(f"[stage] cluster curriculum complete | final_network_dir={init_dir}", flush=True)
        return

    _add_physics_constraints(domain, physics_scale=1.0, stage_cluster_max=None)

    # add validation data (optional, set PN_VALIDATION_CSV to enable a custom file)
    file_path = os.environ.get("PN_VALIDATION_CSV", "").strip() or "./openfoam/reference_solution.csv"
    if os.path.exists(to_absolute_path(file_path)):
        validator_batch_size = int(max(64, _env_int("PN_VALIDATOR_BATCH_SIZE", 1024)))
        mapping = {
            "Points:0": "x",
            "Points:1": "y",
            "Points:2": "z",
            "U:0": "u",
            "U:1": "v",
            "U:2": "w",
            "p": "p",
        }
        openfoam_var = csv_to_dict(to_absolute_path(file_path), mapping)
        openfoam_invar = {
            key: value for key, value in openfoam_var.items() if key in ["x", "y", "z"]
        }
        openfoam_invar = normalize_invar(openfoam_invar, center, scale, dims=3)
        openfoam_outvar = {
            key: value
            for key, value in openfoam_var.items()
            if key in ["u", "v", "w", "p"]
        }
        sample_count = int(np.asarray(openfoam_invar["x"]).shape[0])
        validator_batch_size = max(1, min(validator_batch_size, sample_count))
        print(f"[stage] validator batch_size={validator_batch_size} | samples={sample_count}", flush=True)
        openfoam_validator = PointwiseValidator(
            nodes=nodes,
            invar=openfoam_invar,
            true_outvar=openfoam_outvar,
            batch_size=validator_batch_size,
        )
        domain.add_validator(openfoam_validator)
    else:
        warnings.warn(
            f"Validation CSV '{file_path}' does not exist. "
            "Skipping validators. Set PN_VALIDATION_CSV to a valid CSV path if needed."
        )

    # add monitors for pressure and speed at inlet/outlet
    pressure_monitor = PointwiseMonitor(
        inlet_mesh.sample_boundary(64),
        output_names=["u", "v", "w", "p"],
        metrics={
            "pressure_drop": lambda var: torch.mean(var["p"]),
            "inlet_speed_mean": lambda var: torch.mean(
                torch.sqrt(var["u"] ** 2 + var["v"] ** 2 + var["w"] ** 2)
            ),
            "inlet_normal_dot_vel_mean": lambda var: torch.mean(
                var["u"] * var["normal_x"] + var["v"] * var["normal_y"] + var["w"] * var["normal_z"]
            ),
        },
        nodes=nodes,
    )
    domain.add_monitor(pressure_monitor)

    for j, section in enumerate(flux_sections):
        i = int(section["source_idx"])
        flux_mesh_i = section["mesh"]
        flux_path_i = str(section["path"])
        flux_area_i = float(section["area"])
        direction_i = str(section["direction"]).lower()
        metrics_i = {
            f"outlet_p_mean_{i}": lambda var: torch.mean(var["p"]),
            f"outlet_speed_mean_{i}": lambda var: torch.mean(
                torch.sqrt(var["u"] ** 2 + var["v"] ** 2 + var["w"] ** 2)
            ),
            f"outlet_normal_dot_vel_mean_{i}": lambda var: torch.mean(
                var["u"] * var["normal_x"] + var["v"] * var["normal_y"] + var["w"] * var["normal_z"]
            ),
            f"outlet_flux_estimate_{i}": (
                lambda var, area=float(flux_area_i): torch.mean(
                    var["u"] * var["normal_x"] + var["v"] * var["normal_y"] + var["w"] * var["normal_z"]
                )
                * area
            ),
        }
        if direction_i in {"+x", "-x", "+y", "-y", "+z", "-z"}:
            axis_key = {"x": "u", "y": "v", "z": "w"}[direction_i[-1]]
            metrics_i[f"outlet_directional_mean_{i}"] = (
                lambda var, key=axis_key: torch.mean(var[key])
            )

        if j == 0:
            # Backward-compatible metric names mapped to section 0.
            metrics_i.update(
                {
                    "outlet_p_mean": lambda var: torch.mean(var["p"]),
                    "outlet_speed_mean": lambda var: torch.mean(
                        torch.sqrt(var["u"] ** 2 + var["v"] ** 2 + var["w"] ** 2)
                    ),
                    "outlet_normal_dot_vel_mean": lambda var: torch.mean(
                        var["u"] * var["normal_x"] + var["v"] * var["normal_y"] + var["w"] * var["normal_z"]
                    ),
                    "outlet_flux_estimate": (
                        lambda var, area=float(flux_area_i): torch.mean(
                            var["u"] * var["normal_x"] + var["v"] * var["normal_y"] + var["w"] * var["normal_z"]
                        )
                        * area
                    ),
                }
            )

        outlet_monitor = PointwiseMonitor(
            flux_mesh_i.sample_boundary(64),
            output_names=["u", "v", "w", "p"],
            metrics=metrics_i,
            nodes=nodes,
        )
        domain.add_monitor(outlet_monitor)
        print(
            f"[stage] added outlet monitor section {i} on {os.path.basename(flux_path_i)}",
            flush=True,
        )

    # make solver
    _stage_log("creating solver object", run_started)
    slv = Solver(cfg, domain)
    _stage_log("solver object ready", run_started)

    _write_geometry_runtime_metadata(
        network_dir=str(getattr(slv, "network_dir", _safe_getcwd())),
        stl_paths=stl_paths,
        center=center,
        scale=scale,
        inlet_normal=inlet_normal,
        inlet_center=inlet_center,
        inlet_radius=inlet_radius,
        inlet_area=inlet_area,
        fluid_centroid_raw=fluid_centroid_raw,
        inlet_profile_mode=inlet_profile_mode,
        closed_extents_raw=closed_extents_raw,
        thinness_ratio=thinness_ratio,
    )

    plot_every = 20
    plot_every_str = os.environ.get("PN_LOSS_PLOT_EVERY")
    if plot_every_str:
        try:
            plot_every = max(1, int(plot_every_str))
        except ValueError:
            print(
                f"[loss_plot] Invalid PN_LOSS_PLOT_EVERY='{plot_every_str}', using 20",
                flush=True,
            )

    loss_plot_enable_env = os.environ.get("PN_LOSS_PLOT_ENABLE", "1").strip().lower()
    loss_plot_enabled = loss_plot_enable_env not in {"0", "false", "no", "off"}
    loss_plot_manager = _enable_loss_plotting(
        solver=slv,
        plot_every=plot_every,
        enabled=loss_plot_enabled,
    )

    interval_s = 30.0
    interval_str = os.environ.get("PN_HEARTBEAT_SECS")
    if interval_str:
        try:
            interval_s = max(5.0, float(interval_str))
        except ValueError:
            print(
                f"[heartbeat] Invalid PN_HEARTBEAT_SECS='{interval_str}', using 30.0s",
                flush=True,
            )

    print(f"[heartbeat] starting solver with heartbeat every {interval_s:.1f}s", flush=True)
    stop_event, heartbeat_thread, started_at = _start_solver_heartbeat(slv, interval_s)

    # start solver
    _stage_log("calling slv.solve()", run_started)
    try:
        slv.solve()

        run_mode = str(getattr(cfg, "run_mode", "train")).lower()
        if run_mode == "eval":
            if residual_adapter_enable:
                flow_net = _ResidualFlowNet(flow_base_net, flow_delta_net, residual_scale)

            ensure_eval_checkpoint_loaded(flow_net, cfg)

            custom_cfg = getattr(cfg, "custom", None)
            inf_cfg = getattr(custom_cfg, "inference", None) if custom_cfg is not None else None
            if inf_cfg is None:
                inf_cfg = getattr(cfg, "inference", None)

            if bool(getattr(inf_cfg, "enabled", True)):
                output_stem = str(Path(stl_paths["closed"]).with_suffix(""))
                run_full_geometry_inference_3d(
                    cfg=cfg,
                    flow_net=flow_net,
                    interior_mesh=interior_mesh,
                    wall_mesh=noslip_mesh,
                    inlet_mesh=inlet_mesh,
                    outlet_mesh=outlet_mesh,
                    center=center,
                    scale=scale,
                    output_stem=output_stem,
                )
    finally:
        if loss_plot_manager is not None:
            loss_plot_manager.finalize()
        stop_event.set()
        heartbeat_thread.join(timeout=1.0)
        total_elapsed = time.time() - started_at
        print(f"[heartbeat] solver exited | total_elapsed={total_elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    run()
