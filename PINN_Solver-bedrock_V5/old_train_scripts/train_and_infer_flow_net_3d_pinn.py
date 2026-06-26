import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import trimesh

import physicsnemo.sym
from omegaconf import OmegaConf
from physicsnemo.sym.domain import Domain
from physicsnemo.sym.domain.constraint import (
    IntegralBoundaryConstraint,
    PointwiseBoundaryConstraint,
    PointwiseConstraint,
    PointwiseInteriorConstraint,
)
from physicsnemo.sym.eq.pdes.basic import NormalDotVec
from physicsnemo.sym.eq.pdes.navier_stokes import NavierStokes
from physicsnemo.sym.geometry.tessellation import Tessellation
from physicsnemo.sym.hydra import PhysicsNeMoConfig, instantiate_arch, to_absolute_path
from physicsnemo.sym.key import Key
from physicsnemo.sym.solver import Solver
from physicsnemo.sym.utils.io.vtk import var_to_polyvtk
from sympy import Max, Symbol, sqrt


def normalize_mesh(mesh, center, scale):
    mesh = mesh.translate([-center[0], -center[1], -center[2]])
    mesh = mesh.scale(scale)
    return mesh


def normalize_point(point_xyz, center, scale):
    return (
        (point_xyz[0] - center[0]) * scale,
        (point_xyz[1] - center[1]) * scale,
        (point_xyz[2] - center[2]) * scale,
    )


def circular_parabola_on_patch(x, y, z, center, normal, radius, max_vel):
    dx = x - center[0]
    dy = y - center[1]
    dz = z - center[2]

    plane_dist = dx * normal[0] + dy * normal[1] + dz * normal[2]
    tx = dx - plane_dist * normal[0]
    ty = dy - plane_dist * normal[1]
    tz = dz - plane_dist * normal[2]

    r = sqrt(tx**2 + ty**2 + tz**2)
    vel = max_vel * Max(1 - (r / radius) ** 2, 0)

    u = normal[0] * vel
    v = normal[1] * vel
    w = normal[2] * vel
    return u, v, w


def prepare_train_network_dir(cfg: PhysicsNeMoConfig) -> None:
    run_mode = str(getattr(cfg, "run_mode", "train")).lower()
    if run_mode != "train":
        return

    custom_cfg = getattr(cfg, "custom", None)
    fresh_start = bool(getattr(custom_cfg, "fresh_start", False))

    net_dir = Path(to_absolute_path(str(cfg.network_dir)))
    net_dir.mkdir(parents=True, exist_ok=True)

    ckpts = list(net_dir.glob("flow_network*.pth")) + list(net_dir.glob("optim_checkpoint*.pth"))
    if not ckpts:
        print(f"[INFO] training starts fresh; no checkpoint found in {net_dir}")
        return

    if fresh_start:
        stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        backup_dir = net_dir / f"_backup_before_fresh_start_{stamp}"
        backup_dir.mkdir(parents=True, exist_ok=True)
        for ckpt in ckpts:
            shutil.move(str(ckpt), str(backup_dir / ckpt.name))
        print(f"[INFO] moved existing checkpoints to: {backup_dir}")
        print("[INFO] fresh-start training enabled (custom.fresh_start=true)")
    else:
        print(f"[INFO] found existing checkpoints in {net_dir}; training will resume.")
        print("[INFO] set custom.fresh_start=true to start from scratch.")


def ensure_eval_checkpoint_loaded(flow_net, cfg: PhysicsNeMoConfig) -> None:
    run_mode = str(getattr(cfg, "run_mode", "train")).lower()
    if run_mode != "eval":
        return

    ckpt_name = getattr(flow_net, "checkpoint_filename", None)
    if ckpt_name is None:
        raise RuntimeError("Flow network checkpoint filename is not set.")

    net_dir = Path(to_absolute_path(str(cfg.network_dir)))
    ckpt_candidates = [net_dir / ckpt_name]
    stage_dirs = sorted(
        [path for path in net_dir.glob("stage_cluster_*") if path.is_dir()],
        key=lambda path: path.name,
    )
    if stage_dirs:
        ckpt_candidates.extend(path / ckpt_name for path in reversed(stage_dirs))

    ckpt_path = None
    for candidate in ckpt_candidates:
        if candidate.exists():
            ckpt_path = candidate
            break

    if ckpt_path is None:
        searched = ", ".join(str(path) for path in ckpt_candidates)
        raise FileNotFoundError(f"Eval mode requires checkpoint, but not found. Searched: {searched}")

    state = torch.load(str(ckpt_path), map_location="cpu")
    flow_net.load_state_dict(state, strict=True)
    print(f"[OK] loaded eval checkpoint for inference: {ckpt_path}")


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
    with open(out_json_path, "w", encoding="utf-8") as file:
        json.dump(payload, file)


def _load_cluster_stage_manifest(manifest_path: str) -> dict:
    manifest_path = str(manifest_path)
    if not manifest_path:
        raise ValueError("Stage-wise mode requires a non-empty manifest path.")
    if not Path(manifest_path).exists():
        raise FileNotFoundError(f"Cluster stage manifest not found: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as file:
        payload = json.load(file)
    if int(payload.get("num_clusters", 0)) < 1:
        raise RuntimeError(f"Invalid cluster manifest (num_clusters < 1): {manifest_path}")
    return payload


def _split_stage_steps(total_steps: int, num_stages: int, explicit_steps=None) -> list[int]:
    total_steps = int(max(total_steps, 0))
    num_stages = int(max(num_stages, 1))
    if explicit_steps:
        vals = [int(max(0, step)) for step in explicit_steps]
        if len(vals) != num_stages:
            raise ValueError(f"stage_steps must have exactly {num_stages} entries, got {len(vals)}")
        return vals
    base = total_steps // num_stages
    rem = total_steps % num_stages
    return [base + (1 if idx < rem else 0) for idx in range(num_stages)]


def _load_stage_arrays(manifest: dict, max_cluster: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    entries = sorted(
        (
            entry
            for entry in manifest.get("cluster_files", [])
            if int(entry.get("cluster_id", -1)) <= int(max_cluster)
        ),
        key=lambda entry: int(entry.get("cluster_id", -1)),
    )
    if not entries:
        raise RuntimeError(f"No cluster files found for stage max_cluster={max_cluster}")

    wall_parts = {"x": [], "y": [], "z": [], "area": []}
    interior_parts = {"x": [], "y": [], "z": [], "area": []}
    for entry in entries:
        npz_path = str(entry.get("npz_path", "")).strip()
        if not npz_path or not Path(npz_path).exists():
            raise FileNotFoundError(f"Cluster shard missing: {npz_path}")
        with np.load(npz_path) as data:
            wall_parts["x"].append(np.asarray(data["wall_x"], dtype=np.float32))
            wall_parts["y"].append(np.asarray(data["wall_y"], dtype=np.float32))
            wall_parts["z"].append(np.asarray(data["wall_z"], dtype=np.float32))
            wall_parts["area"].append(np.asarray(data["wall_area"], dtype=np.float32))
            interior_parts["x"].append(np.asarray(data["interior_x"], dtype=np.float32))
            interior_parts["y"].append(np.asarray(data["interior_y"], dtype=np.float32))
            interior_parts["z"].append(np.asarray(data["interior_z"], dtype=np.float32))
            interior_parts["area"].append(np.asarray(data["interior_area"], dtype=np.float32))

    wall_invar = {key: np.concatenate(val, axis=0).astype(np.float32) for key, val in wall_parts.items()}
    interior_invar = {key: np.concatenate(val, axis=0).astype(np.float32) for key, val in interior_parts.items()}
    return wall_invar, interior_invar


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

    xyz_wall = np.concatenate([wall["x"], wall["y"], wall["z"]], axis=1).astype(np.float32)
    xyz_inside = np.concatenate([inside["x"], inside["y"], inside["z"]], axis=1).astype(np.float32)
    xyz_parts = [xyz_wall, xyz_inside]
    type_parts = [
        np.full((xyz_wall.shape[0],), 1, dtype=np.int32),
        np.full((xyz_inside.shape[0],), 2, dtype=np.int32),
    ]

    if include_ports and inlet_mesh is not None and n_inlet > 0:
        inlet = inlet_mesh.sample_boundary(n_inlet, quasirandom=quasirandom)
        xyz_inlet = np.concatenate([inlet["x"], inlet["y"], inlet["z"]], axis=1).astype(np.float32)
        xyz_parts.append(xyz_inlet)
        type_parts.append(np.full((xyz_inlet.shape[0],), 3, dtype=np.int32))

    if include_ports and outlet_mesh is not None and n_outlet > 0:
        outlet = outlet_mesh.sample_boundary(n_outlet, quasirandom=quasirandom)
        xyz_outlet = np.concatenate([outlet["x"], outlet["y"], outlet["z"]], axis=1).astype(np.float32)
        xyz_parts.append(xyz_outlet)
        type_parts.append(np.full((xyz_outlet.shape[0],), 4, dtype=np.int32))

    xyz_all = np.vstack(xyz_parts).astype(np.float32)
    point_type = np.concatenate(type_parts, axis=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flow_net = flow_net.to(device).eval()

    n_points = int(xyz_all.shape[0])
    pred = {
        "u": np.zeros((n_points,), dtype=np.float32),
        "v": np.zeros((n_points,), dtype=np.float32),
        "w": np.zeros((n_points,), dtype=np.float32),
        "p": np.zeros((n_points,), dtype=np.float32),
    }

    with torch.no_grad():
        for start in range(0, n_points, batch_size):
            stop = min(start + batch_size, n_points)
            out = flow_net(
                {
                    "x": torch.from_numpy(xyz_all[start:stop, 0:1]).to(device),
                    "y": torch.from_numpy(xyz_all[start:stop, 1:2]).to(device),
                    "z": torch.from_numpy(xyz_all[start:stop, 2:3]).to(device),
                }
            )
            pred["u"][start:stop] = out["u"].detach().cpu().numpy().reshape(-1)
            pred["v"][start:stop] = out["v"].detach().cpu().numpy().reshape(-1)
            pred["w"][start:stop] = out["w"].detach().cpu().numpy().reshape(-1)
            pred["p"][start:stop] = out["p"].detach().cpu().numpy().reshape(-1)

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
        print(f"[OK] wrote 3D inference json to: {out_json}")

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
        print(f"[OK] wrote 3D inference npz to: {out_npz}")

    if bool(getattr(inf_cfg, "save_vtk", True)):
        out_vtk = output_stem + "_pred_flow_steady_3d"
        var_to_polyvtk(
            {
                "x": xyz_all[:, 0:1].astype(np.float32),
                "y": xyz_all[:, 1:2].astype(np.float32),
                "z": xyz_all[:, 2:3].astype(np.float32),
                "u": pred["u"][:, None].astype(np.float32),
                "v": pred["v"][:, None].astype(np.float32),
                "w": pred["w"][:, None].astype(np.float32),
                "p": pred["p"][:, None].astype(np.float32),
                "point_type": point_type[:, None].astype(np.int32),
            },
            out_vtk,
        )
        print(f"[OK] wrote 3D inference vtk to: {out_vtk}.vtp")


@physicsnemo.sym.main(config_path="conf", config_name="config_3d_pinn_flow_net")
def run(cfg: PhysicsNeMoConfig) -> None:
    split_info_path = to_absolute_path(cfg.custom.split_info_json)
    with open(split_info_path, "r", encoding="utf-8") as file:
        info = json.load(file)

    closed_stl = to_absolute_path(info["closed_stl"])
    inlet_stl = to_absolute_path(info["inlet_stl"])
    outlet_stl = to_absolute_path(info["outlet_stl"])
    wall_stl = to_absolute_path(info["wall_stl"])

    mesh = trimesh.load_mesh(closed_stl, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

    verts = np.asarray(mesh.vertices)
    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    center = tuple((0.5 * (bbox_min + bbox_max)).tolist())
    extents = bbox_max - bbox_min
    scale = float(1.0 / np.max(extents))

    inlet_center = normalize_point(info["inlet_center"], center, scale)
    outlet_center = normalize_point(info["outlet_center"], center, scale)

    inlet_normal = np.asarray(info["inlet_normal"], dtype=float)
    outlet_normal = np.asarray(info["outlet_normal"], dtype=float)
    inlet_normal = inlet_normal / (np.linalg.norm(inlet_normal) + 1.0e-12)
    outlet_normal = outlet_normal / (np.linalg.norm(outlet_normal) + 1.0e-12)

    if bool(cfg.custom.flip_inlet_normal):
        inlet_normal = -inlet_normal
    if bool(cfg.custom.flip_outlet_normal):
        outlet_normal = -outlet_normal

    inlet_normal = tuple(inlet_normal.tolist())
    outlet_normal = tuple(outlet_normal.tolist())

    inlet_radius = np.sqrt(float(info["inlet_area"]) / np.pi) * scale * cfg.custom.radius_scale
    outlet_radius = np.sqrt(float(info["outlet_area"]) / np.pi) * scale * cfg.custom.radius_scale
    inlet_area = float(info["inlet_area"]) * float(scale) ** 2

    inlet_mesh = Tessellation.from_stl(inlet_stl, airtight=False)
    outlet_mesh = Tessellation.from_stl(outlet_stl, airtight=False)
    wall_mesh = Tessellation.from_stl(wall_stl, airtight=False)
    interior_mesh = Tessellation.from_stl(closed_stl, airtight=True)

    inlet_mesh = normalize_mesh(inlet_mesh, center, scale)
    outlet_mesh = normalize_mesh(outlet_mesh, center, scale)
    wall_mesh = normalize_mesh(wall_mesh, center, scale)
    interior_mesh = normalize_mesh(interior_mesh, center, scale)

    ns = NavierStokes(nu=cfg.custom.nu * scale, rho=cfg.custom.rho, dim=3, time=False)
    normal_dot_vel = NormalDotVec(["u", "v", "w"])

    flow_net = instantiate_arch(
        input_keys=[Key("x"), Key("y"), Key("z")],
        output_keys=[Key("u"), Key("v"), Key("w"), Key("p")],
        cfg=cfg.arch.fully_connected,
    )
    nodes = ns.make_nodes() + normal_dot_vel.make_nodes() + [flow_net.make_node(name="flow_network")]

    x = Symbol("x")
    y = Symbol("y")
    z = Symbol("z")
    u_in, v_in, w_in = circular_parabola_on_patch(
        x=x,
        y=y,
        z=z,
        center=inlet_center,
        normal=inlet_normal,
        radius=inlet_radius,
        max_vel=cfg.custom.inlet_max_vel,
    )

    def add_common_constraints(domain: Domain) -> None:
        inlet = PointwiseBoundaryConstraint(
            nodes=nodes,
            geometry=inlet_mesh,
            outvar={"u": u_in, "v": v_in, "w": w_in},
            batch_size=cfg.batch_size.inlet,
            lambda_weighting={
                "u": cfg.custom.inlet_weight,
                "v": cfg.custom.inlet_weight,
                "w": cfg.custom.inlet_weight,
            },
        )
        domain.add_constraint(inlet, "inlet")

        if bool(getattr(cfg.custom, "use_inlet_flux_constraint", False)):
            target_inlet_flux = float(cfg.custom.inlet_max_vel) * float(inlet_area) * 0.5
            inlet_flux = IntegralBoundaryConstraint(
                nodes=nodes,
                geometry=inlet_mesh,
                outvar={"normal_dot_vel": target_inlet_flux},
                batch_size=int(getattr(cfg.batch_size, "integral_constraint", cfg.batch_size.inlet)),
                integral_batch_size=int(getattr(cfg.batch_size, "integral_points", 512)),
                lambda_weighting={"normal_dot_vel": float(cfg.custom.inlet_flux_weight)},
            )
            domain.add_constraint(inlet_flux, "inlet_flux")

        if bool(cfg.custom.use_outlet_pressure_constraint):
            outlet = PointwiseBoundaryConstraint(
                nodes=nodes,
                geometry=outlet_mesh,
                outvar={"p": cfg.custom.outlet_p},
                batch_size=cfg.batch_size.outlet,
                lambda_weighting={"p": cfg.custom.outlet_weight},
            )
            domain.add_constraint(outlet, "outlet")

        if bool(cfg.custom.use_pressure_anchor):
            pressure_anchor = PointwiseBoundaryConstraint(
                nodes=nodes,
                geometry=inlet_mesh,
                outvar={"p": cfg.custom.pressure_anchor_value},
                batch_size=cfg.batch_size.pressure_anchor,
                lambda_weighting={"p": cfg.custom.pressure_anchor_weight},
            )
            domain.add_constraint(pressure_anchor, "pressure_anchor")

    data_mode = str(getattr(cfg.custom, "data_mode", "full_data")).strip().lower()
    if data_mode not in {"full_data", "stage_wise"}:
        raise ValueError(f"Unsupported custom.data_mode='{data_mode}', expected full_data|stage_wise")

    print("Using split STL boundaries:")
    print("  inlet_stl   =", inlet_stl)
    print("  outlet_stl  =", outlet_stl)
    print("  wall_stl    =", wall_stl)
    print("  closed_stl  =", closed_stl)
    print("  inlet_radius_norm  =", inlet_radius)
    print("  outlet_radius_norm =", outlet_radius)

    prepare_train_network_dir(cfg)

    if data_mode == "full_data":
        domain = Domain()
        add_common_constraints(domain)

        wall = PointwiseBoundaryConstraint(
            nodes=nodes,
            geometry=wall_mesh,
            outvar={"u": 0.0, "v": 0.0, "w": 0.0},
            batch_size=cfg.batch_size.wall,
            lambda_weighting={
                "u": cfg.custom.wall_weight,
                "v": cfg.custom.wall_weight,
                "w": cfg.custom.wall_weight,
            },
        )
        domain.add_constraint(wall, "wall")

        interior = PointwiseInteriorConstraint(
            nodes=nodes,
            geometry=interior_mesh,
            outvar={
                "continuity": 0.0,
                "momentum_x": 0.0,
                "momentum_y": 0.0,
                "momentum_z": 0.0,
            },
            batch_size=cfg.batch_size.interior,
            lambda_weighting={
                "continuity": cfg.custom.continuity_weight,
                "momentum_x": cfg.custom.momentum_weight,
                "momentum_y": cfg.custom.momentum_weight,
                "momentum_z": cfg.custom.momentum_weight,
            },
        )
        domain.add_constraint(interior, "interior")

        solver = Solver(cfg, domain)
        solver.solve()
    else:
        manifest = _load_cluster_stage_manifest(to_absolute_path(cfg.custom.stage_wise_manifest_json))
        stage_steps = _split_stage_steps(
            total_steps=int(cfg.training.max_steps),
            num_stages=int(manifest["num_clusters"]),
            explicit_steps=getattr(cfg.custom, "stage_steps", None),
        )
        start_stage = int(max(0, int(getattr(cfg.custom, "stage_start", 0))))
        base_network_dir = str(cfg.network_dir)
        init_dir = str(getattr(cfg, "initialization_network_dir", "") or "")
        print(
            f"[INFO] stage-wise training enabled | num_stages={int(manifest['num_clusters'])} | "
            f"stage_steps={stage_steps} | start_stage={start_stage}"
        )

        for stage_idx in range(start_stage, int(manifest["num_clusters"])):
            steps_i = int(stage_steps[stage_idx])
            if steps_i <= 0:
                continue

            wall_invar, interior_invar = _load_stage_arrays(manifest, max_cluster=stage_idx)
            print(
                f"[INFO] stage {stage_idx}: wall_points={int(wall_invar['x'].shape[0])} | "
                f"interior_points={int(interior_invar['x'].shape[0])}"
            )

            domain = Domain()
            add_common_constraints(domain)

            zero_wall = np.zeros_like(wall_invar["x"], dtype=np.float32)
            wall = PointwiseConstraint.from_numpy(
                nodes=nodes,
                invar=wall_invar,
                outvar={"u": zero_wall.copy(), "v": zero_wall.copy(), "w": zero_wall.copy()},
                batch_size=min(int(cfg.batch_size.wall), int(wall_invar["x"].shape[0])),
                lambda_weighting={
                    "u": np.full_like(zero_wall, float(cfg.custom.wall_weight), dtype=np.float32),
                    "v": np.full_like(zero_wall, float(cfg.custom.wall_weight), dtype=np.float32),
                    "w": np.full_like(zero_wall, float(cfg.custom.wall_weight), dtype=np.float32),
                },
                shuffle=True,
            )
            domain.add_constraint(wall, "wall")

            zero_interior = np.zeros_like(interior_invar["x"], dtype=np.float32)
            interior = PointwiseConstraint.from_numpy(
                nodes=nodes,
                invar=interior_invar,
                outvar={
                    "continuity": zero_interior.copy(),
                    "momentum_x": zero_interior.copy(),
                    "momentum_y": zero_interior.copy(),
                    "momentum_z": zero_interior.copy(),
                },
                batch_size=min(int(cfg.batch_size.interior), int(interior_invar["x"].shape[0])),
                lambda_weighting={
                    "continuity": np.full_like(zero_interior, float(cfg.custom.continuity_weight), dtype=np.float32),
                    "momentum_x": np.full_like(zero_interior, float(cfg.custom.momentum_weight), dtype=np.float32),
                    "momentum_y": np.full_like(zero_interior, float(cfg.custom.momentum_weight), dtype=np.float32),
                    "momentum_z": np.full_like(zero_interior, float(cfg.custom.momentum_weight), dtype=np.float32),
                },
                shuffle=True,
            )
            domain.add_constraint(interior, "interior")

            stage_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
            stage_cfg.training.max_steps = steps_i
            stage_cfg.network_dir = str(Path(base_network_dir) / f"stage_cluster_{stage_idx:02d}")
            stage_cfg.initialization_network_dir = str(init_dir) if init_dir else ""

            solver = Solver(stage_cfg, domain)
            solver.solve()
            init_dir = str(getattr(solver, "network_dir", stage_cfg.network_dir))

    ensure_eval_checkpoint_loaded(flow_net=flow_net, cfg=cfg)

    inf_cfg = getattr(cfg.custom, "inference", None)
    if inf_cfg is None:
        inf_cfg = getattr(cfg, "inference", None)

    if bool(getattr(inf_cfg, "enabled", True)):
        output_stem = str(Path(closed_stl).with_suffix(""))
        run_full_geometry_inference_3d(
            cfg=cfg,
            flow_net=flow_net,
            interior_mesh=interior_mesh,
            wall_mesh=wall_mesh,
            inlet_mesh=inlet_mesh,
            outlet_mesh=outlet_mesh,
            center=center,
            scale=scale,
            output_stem=output_stem,
        )


if __name__ == "__main__":
    run()
