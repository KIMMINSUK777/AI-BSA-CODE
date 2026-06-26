import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

import physicsnemo.sym
from physicsnemo.sym.domain import Domain
from physicsnemo.sym.domain.constraint import PointwiseConstraint
from physicsnemo.sym.eq.pdes.navier_stokes import NavierStokes
from physicsnemo.sym.hydra import PhysicsNeMoConfig, instantiate_arch, to_absolute_path
from physicsnemo.sym.key import Key
from physicsnemo.sym.solver import Solver
from physicsnemo.sym.utils.io.vtk import var_to_polyvtk

try:
    import plotly.graph_objects as go

    _PLOTLY_OK = True
except Exception:
    go = None
    _PLOTLY_OK = False


POINT_TYPE_WALL = 1
POINT_TYPE_INSIDE = 2
POINT_TYPE_INLET = 3
POINT_TYPE_OUTLET = 4


def _stage(message: str, t0: float) -> None:
    print(f"[stage] +{time.time() - t0:.1f}s | {message}", flush=True)


def _input_keys(n_features: int) -> list[Key]:
    if n_features < 3:
        raise ValueError(f"Expected at least xyz features, got {n_features}")
    return [Key("x"), Key("y"), Key("z")] + [Key(f"phi_{i}") for i in range(n_features - 3)]


def _load_enriched_npz(npz_path: str, feature_key: str = "enriched_features") -> dict[str, np.ndarray | float]:
    path = Path(to_absolute_path(npz_path))
    if not path.exists():
        raise FileNotFoundError(f"Enriched NPZ not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        if feature_key not in data:
            raise KeyError(f"'{feature_key}' not found in {path}. Available keys: {data.files}")
        if "point_type" not in data:
            raise KeyError(f"'point_type' not found in {path}. Available keys: {data.files}")

        features = np.asarray(data[feature_key], dtype=np.float32)
        point_type = np.asarray(data["point_type"], dtype=np.int32).reshape(-1)
        xyz_norm = np.asarray(data["xyz_norm"], dtype=np.float32) if "xyz_norm" in data else features[:, :3]
        xyz_raw = np.asarray(data["xyz_raw"], dtype=np.float32) if "xyz_raw" in data else xyz_norm.copy()
        center_raw = np.asarray(data["center_raw"], dtype=np.float32) if "center_raw" in data else np.zeros(3, dtype=np.float32)
        scale = float(np.asarray(data["scale"], dtype=np.float32)) if "scale" in data else 1.0

    if features.ndim != 2:
        raise ValueError(f"Expected '{feature_key}' to be 2D, got shape {features.shape}")
    if features.shape[1] != 13:
        raise ValueError(
            f"Expected 13 enriched input features for this script, got {features.shape[1]} "
            f"from '{feature_key}'"
        )
    if point_type.shape[0] != features.shape[0]:
        raise ValueError("point_type length does not match enriched_features rows")
    if xyz_norm.shape != (features.shape[0], 3):
        raise ValueError(f"Expected xyz_norm shape {(features.shape[0], 3)}, got {xyz_norm.shape}")
    if xyz_raw.shape != (features.shape[0], 3):
        raise ValueError(f"Expected xyz_raw shape {(features.shape[0], 3)}, got {xyz_raw.shape}")

    return {
        "features": features,
        "xyz_norm": xyz_norm,
        "xyz_raw": xyz_raw,
        "point_type": point_type,
        "center_raw": center_raw,
        "scale": scale,
    }


def _make_invar(features: np.ndarray) -> dict[str, np.ndarray]:
    invar = {
        "x": features[:, 0:1].astype(np.float32),
        "y": features[:, 1:2].astype(np.float32),
        "z": features[:, 2:3].astype(np.float32),
    }
    for i in range(features.shape[1] - 3):
        invar[f"phi_{i}"] = features[:, 3 + i : 4 + i].astype(np.float32)
    return invar


def _phi_derivative_cache_path(npz_path: str, cfg: PhysicsNeMoConfig, k: int) -> Path:
    configured = OmegaConf.select(cfg, "custom.phi_derivative_cache", default=None)
    if configured:
        return Path(to_absolute_path(str(configured)))
    path = Path(to_absolute_path(npz_path))
    return path.with_name(f"{path.stem}_phi_spatial_derivatives_k{k}.npz")


def _estimate_phi_spatial_derivatives(
    npz_path: str,
    xyz_norm: np.ndarray,
    features: np.ndarray,
    cfg: PhysicsNeMoConfig,
) -> dict[str, np.ndarray]:
    n_phi = int(features.shape[1] - 3)
    if n_phi <= 0:
        return {}

    k = int(OmegaConf.select(cfg, "custom.phi_derivative_knn", default=32))
    if k < 8:
        raise ValueError("custom.phi_derivative_knn should be at least 8 for the quadratic local fit")

    cache_path = _phi_derivative_cache_path(npz_path, cfg, k)
    use_cache = bool(OmegaConf.select(cfg, "custom.use_phi_derivative_cache", default=True))
    expected_keys = [
        f"phi_{i}_d{axis}"
        for i in range(n_phi)
        for axis in ["x", "y", "z", "xx", "yy", "zz"]
    ]
    if use_cache and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if all(key in cached for key in expected_keys):
                print(f"[OK] loaded phi derivative cache: {cache_path}", flush=True)
                return {key: np.asarray(cached[key], dtype=np.float32).reshape(-1, 1) for key in expected_keys}
            print(f"[warn] ignoring incomplete phi derivative cache: {cache_path}", flush=True)

    try:
        from scipy.spatial import cKDTree
    except Exception as exc:
        raise ImportError("Estimating phi derivatives requires scipy.spatial.cKDTree") from exc

    xyz = np.asarray(xyz_norm, dtype=np.float64)
    phi = np.asarray(features[:, 3:], dtype=np.float64)
    n = int(xyz.shape[0])
    k_eff = min(k + 1, n)
    tree = cKDTree(xyz)
    _, nbrs = tree.query(xyz, k=k_eff)
    if nbrs.ndim == 1:
        nbrs = nbrs[:, None]

    grad = np.zeros((n, n_phi, 3), dtype=np.float32)
    hess_diag = np.zeros((n, n_phi, 3), dtype=np.float32)
    report_every = max(n // 10, 1)
    print(f"[stage] estimating phi spatial derivatives | points={n} | phi={n_phi} | knn={k}", flush=True)
    for row in range(n):
        local = nbrs[row]
        local = local[local != row]
        if local.shape[0] < 6:
            continue
        delta = xyz[local] - xyz[row]
        design = np.column_stack(
            [
                delta[:, 0],
                delta[:, 1],
                delta[:, 2],
                0.5 * delta[:, 0] ** 2,
                0.5 * delta[:, 1] ** 2,
                0.5 * delta[:, 2] ** 2,
            ]
        )
        target = phi[local] - phi[row : row + 1]
        coeff, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
        grad[row] = coeff[:3].T.astype(np.float32)
        hess_diag[row] = coeff[3:6].T.astype(np.float32)
        if (row + 1) % report_every == 0:
            print(f"[stage] phi derivative fit {row + 1}/{n}", flush=True)

    derivs: dict[str, np.ndarray] = {}
    for i in range(n_phi):
        derivs[f"phi_{i}_dx"] = grad[:, i, 0:1].astype(np.float32)
        derivs[f"phi_{i}_dy"] = grad[:, i, 1:2].astype(np.float32)
        derivs[f"phi_{i}_dz"] = grad[:, i, 2:3].astype(np.float32)
        derivs[f"phi_{i}_dxx"] = hess_diag[:, i, 0:1].astype(np.float32)
        derivs[f"phi_{i}_dyy"] = hess_diag[:, i, 1:2].astype(np.float32)
        derivs[f"phi_{i}_dzz"] = hess_diag[:, i, 2:3].astype(np.float32)

    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **derivs)
        print(f"[OK] wrote phi derivative cache: {cache_path}", flush=True)
    return derivs


def _slice_invar(invar: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[mask].astype(np.float32) for k, v in invar.items()}


def _infer_port_normal(xyz_norm: np.ndarray, point_type: np.ndarray) -> np.ndarray:
    inlet = xyz_norm[point_type == POINT_TYPE_INLET]
    domain = xyz_norm[np.isin(point_type, [POINT_TYPE_WALL, POINT_TYPE_INSIDE, POINT_TYPE_INLET, POINT_TYPE_OUTLET])]
    if inlet.shape[0] < 3:
        print("[warn] Not enough inlet points to infer normal; using +x", flush=True)
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    centered = inlet - inlet.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered.astype(np.float64), full_matrices=False)
    normal = vh[-1].astype(np.float64)
    normal /= max(float(np.linalg.norm(normal)), 1.0e-12)

    # Orient the inlet normal into the sampled fluid domain.
    to_domain = domain.mean(axis=0).astype(np.float64) - inlet.mean(axis=0).astype(np.float64)
    if float(np.dot(normal, to_domain)) < 0.0:
        normal = -normal
    return normal.astype(np.float32)


def _cfg_vector(cfg, key: str, default: np.ndarray) -> np.ndarray:
    raw = OmegaConf.select(cfg, key, default=None)
    if raw is None:
        return default.astype(np.float32)
    arr = np.asarray(list(raw), dtype=np.float32)
    if arr.shape != (3,):
        raise ValueError(f"{key} must contain three values, got {raw}")
    norm = float(np.linalg.norm(arr))
    if norm < 1.0e-12:
        raise ValueError(f"{key} cannot be a zero vector")
    return (arr / norm).astype(np.float32)


def _maybe_backup_checkpoints(cfg: PhysicsNeMoConfig) -> None:
    if str(getattr(cfg, "run_mode", "train")).lower() != "train":
        return
    if not bool(OmegaConf.select(cfg, "custom.fresh_start", default=False)):
        return

    net_dir = Path(to_absolute_path(str(cfg.network_dir)))
    net_dir.mkdir(parents=True, exist_ok=True)
    ckpts = list(net_dir.glob("*.pth"))
    if not ckpts:
        return

    backup = net_dir / f"_backup_before_fresh_start_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
    backup.mkdir(parents=True, exist_ok=True)
    for path in ckpts:
        shutil.move(str(path), str(backup / path.name))
    print(f"[stage] moved existing checkpoints to: {backup}", flush=True)


def _disable_constraint_batch_recording(domain: Domain) -> None:
    """Avoid PhysicsNeMo's VTK recorder on 13D input batches.

    The normal training losses still run; this only skips the optional
    step-0/periodic constraint batch export that expects mostly xyz-shaped
    point data.
    """
    for constraint in domain.constraints.values():
        constraint.save_batch = lambda filename: None


def _load_checkpoint_for_eval(flow_net: torch.nn.Module, cfg: PhysicsNeMoConfig) -> None:
    ckpt_name = getattr(flow_net, "checkpoint_filename", "flow_network.pth")
    net_dir = Path(to_absolute_path(str(cfg.network_dir)))
    ckpt_path = net_dir / ckpt_name
    if not ckpt_path.exists():
        candidates = sorted(net_dir.rglob(str(ckpt_name)))
        if candidates:
            ckpt_path = candidates[-1]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Eval checkpoint not found: {net_dir / ckpt_name}")
    state = torch.load(str(ckpt_path), map_location="cpu")
    flow_net.load_state_dict(state, strict=True)
    print(f"[OK] loaded checkpoint: {ckpt_path}", flush=True)


def _predict(flow_net, invar: dict[str, np.ndarray], batch_size: int) -> dict[str, np.ndarray]:
    n = int(next(iter(invar.values())).shape[0])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flow_net = flow_net.to(device).eval()
    pred = {k: np.zeros((n,), dtype=np.float32) for k in ["u", "v", "w", "p"]}
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = {k: torch.from_numpy(v[start:end]).to(device) for k, v in invar.items()}
            out = flow_net(batch)
            for key in pred:
                pred[key][start:end] = out[key].detach().cpu().numpy().reshape(-1)
    return pred


def _write_prediction_outputs(
    cfg: PhysicsNeMoConfig,
    data: dict[str, np.ndarray | float],
    invar: dict[str, np.ndarray],
    flow_net,
) -> None:
    inf_cfg = OmegaConf.select(cfg, "custom.inference", default={})
    if not bool(OmegaConf.select(cfg, "custom.inference.enabled", default=True)):
        return

    out_dir = Path(to_absolute_path(str(OmegaConf.select(cfg, "custom.inference.output_dir", default=cfg.network_dir))))
    out_dir.mkdir(parents=True, exist_ok=True)
    output_stem = str(out_dir / str(OmegaConf.select(cfg, "custom.inference.output_stem", default="enriched_flow")))
    batch_size = int(OmegaConf.select(cfg, "custom.inference.batch_size", default=65536))
    max_plot_points = int(OmegaConf.select(cfg, "custom.inference.max_plot_points", default=50000))
    color_by = str(OmegaConf.select(cfg, "custom.inference.color_by", default="speed")).lower()

    pred = _predict(flow_net, invar, batch_size=batch_size)
    point_type = np.asarray(data["point_type"], dtype=np.int32)
    if bool(OmegaConf.select(cfg, "custom.inference.enforce_wall_noslip", default=True)):
        wall = point_type == POINT_TYPE_WALL
        pred["u"][wall] = 0.0
        pred["v"][wall] = 0.0
        pred["w"][wall] = 0.0

    xyz_norm = np.asarray(data["xyz_norm"], dtype=np.float32)
    xyz_raw = np.asarray(data["xyz_raw"], dtype=np.float32)
    speed = np.sqrt(pred["u"] ** 2 + pred["v"] ** 2 + pred["w"] ** 2).astype(np.float32)

    if bool(OmegaConf.select(cfg, "custom.inference.save_npz", default=True)):
        out_npz = output_stem + "_pred_flow_steady_3d.npz"
        np.savez_compressed(
            out_npz,
            xyz_norm=xyz_norm,
            xyz_raw=xyz_raw,
            point_type=point_type.astype(np.int32),
            u=pred["u"].astype(np.float32),
            v=pred["v"].astype(np.float32),
            w=pred["w"].astype(np.float32),
            p=pred["p"].astype(np.float32),
            speed=speed,
            center_raw=np.asarray(data["center_raw"], dtype=np.float32),
            scale=np.float32(data["scale"]),
        )
        print(f"[OK] wrote prediction npz: {out_npz}", flush=True)

    if bool(OmegaConf.select(cfg, "custom.inference.save_json_meta", default=True)):
        out_json = output_stem + "_pred_flow_steady_3d_meta.json"
        Path(out_json).write_text(
            json.dumps(
                {
                    "n_points": int(xyz_raw.shape[0]),
                    "input_features": int(len(invar)),
                    "point_type_map": {"wall": 1, "inside": 2, "inlet": 3, "outlet": 4},
                    "center_raw": np.asarray(data["center_raw"], dtype=np.float32).tolist(),
                    "scale": float(data["scale"]),
                },
                indent=2,
            )
            + "\n"
        )
        print(f"[OK] wrote prediction metadata: {out_json}", flush=True)

    if bool(OmegaConf.select(cfg, "custom.inference.save_vtk", default=True)):
        out_vtk = output_stem + "_pred_flow_steady_3d"
        var_to_polyvtk(
            {
                "x": xyz_raw[:, 0:1],
                "y": xyz_raw[:, 1:2],
                "z": xyz_raw[:, 2:3],
                "u": pred["u"][:, None],
                "v": pred["v"][:, None],
                "w": pred["w"][:, None],
                "p": pred["p"][:, None],
                "speed": speed[:, None],
                "point_type": point_type[:, None].astype(np.int32),
            },
            out_vtk,
        )
        print(f"[OK] wrote prediction vtk: {out_vtk}.vtp", flush=True)

    plot_values = speed if color_by == "speed" else pred.get(color_by, speed)
    _write_3d_plots(
        xyz=xyz_raw,
        color=plot_values,
        point_type=point_type,
        output_stem=output_stem + f"_{color_by}",
        max_points=max_plot_points,
        title=f"Enriched 3D flow prediction ({color_by})",
    )


def _write_3d_plots(
    xyz: np.ndarray,
    color: np.ndarray,
    point_type: np.ndarray,
    output_stem: str,
    max_points: int,
    title: str,
) -> None:
    n = int(xyz.shape[0])
    if n > max_points:
        rng = np.random.default_rng(1234)
        idx = rng.choice(n, size=max_points, replace=False)
    else:
        idx = np.arange(n)

    xyz_p = xyz[idx]
    color_p = color[idx]
    type_p = point_type[idx]

    png_path = output_stem + "_scatter3d.png"
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(
        xyz_p[:, 0],
        xyz_p[:, 1],
        xyz_p[:, 2],
        c=color_p,
        cmap="turbo",
        s=np.where(type_p == POINT_TYPE_WALL, 1.5, 3.0),
        alpha=0.8,
        linewidths=0,
    )
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_box_aspect(np.maximum(np.ptp(xyz_p, axis=0), 1.0e-6))
    fig.colorbar(sc, ax=ax, pad=0.08, shrink=0.75)
    fig.tight_layout()
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    print(f"[OK] wrote 3D png: {png_path}", flush=True)

    if _PLOTLY_OK:
        html_path = output_stem + "_scatter3d.html"
        fig_html = go.Figure(
            data=[
                go.Scatter3d(
                    x=xyz_p[:, 0],
                    y=xyz_p[:, 1],
                    z=xyz_p[:, 2],
                    mode="markers",
                    marker=dict(size=2, color=color_p, colorscale="Turbo", opacity=0.85, colorbar=dict(title="value")),
                    text=[f"type={int(t)}" for t in type_p],
                )
            ]
        )
        fig_html.update_layout(title=title, scene=dict(aspectmode="data"))
        fig_html.write_html(html_path)
        print(f"[OK] wrote 3D html: {html_path}", flush=True)


@physicsnemo.sym.main(config_path="conf", config_name="config_3d_flow_enriched")
def run(cfg: PhysicsNeMoConfig) -> None:
    t0 = time.time()
    _stage("loading enriched dataset", t0)
    npz_path = str(OmegaConf.select(cfg, "custom.enriched_npz"))
    feature_key = str(OmegaConf.select(cfg, "custom.feature_key", default="enriched_features"))
    data = _load_enriched_npz(npz_path, feature_key=feature_key)
    features = np.asarray(data["features"], dtype=np.float32)
    point_type = np.asarray(data["point_type"], dtype=np.int32)
    xyz_norm = np.asarray(data["xyz_norm"], dtype=np.float32)
    invar_all = _make_invar(features)
    feature_derivative_names: list[str] = []
    if bool(OmegaConf.select(cfg, "custom.use_phi_chain_rule", default=True)):
        feature_derivative_names = [f"phi_{i}" for i in range(features.shape[1] - 3)]
        invar_all.update(_estimate_phi_spatial_derivatives(npz_path, xyz_norm, features, cfg))

    print(
        "[stage] dataset summary | "
        f"samples={features.shape[0]} | features={features.shape[1]} | "
        f"phi_chain_rule={bool(feature_derivative_names)} | "
        f"wall={int(np.sum(point_type == POINT_TYPE_WALL))} | "
        f"inside={int(np.sum(point_type == POINT_TYPE_INSIDE))} | "
        f"inlet={int(np.sum(point_type == POINT_TYPE_INLET))} | "
        f"outlet={int(np.sum(point_type == POINT_TYPE_OUTLET))}",
        flush=True,
    )

    inferred_inlet_normal = _infer_port_normal(xyz_norm, point_type)
    inlet_normal = _cfg_vector(cfg, "custom.inlet_normal", inferred_inlet_normal)
    inlet_vel = float(OmegaConf.select(cfg, "custom.inlet_max_vel", default=1.0))
    outlet_p = float(OmegaConf.select(cfg, "custom.outlet_p", default=0.0))
    nu = float(OmegaConf.select(cfg, "custom.nu", default=7.0e-7))
    rho = float(OmegaConf.select(cfg, "custom.rho", default=1.0))
    print(
        "[stage] physics params | "
        f"nu={nu} | rho={rho} | inlet_vel={inlet_vel} | inlet_normal={inlet_normal.tolist()}",
        flush=True,
    )

    flow_net = instantiate_arch(
        input_keys=_input_keys(features.shape[1]),
        output_keys=[Key("u"), Key("v"), Key("w"), Key("p")],
        cfg=cfg.arch.fully_connected,
    )
    ns = NavierStokes(
        nu=nu,
        rho=rho,
        dim=3,
        time=False,
        feature_derivative_names=feature_derivative_names,
    )
    nodes = ns.make_nodes() + [flow_net.make_node(name="flow_network")]

    if str(getattr(cfg, "run_mode", "train")).lower() == "eval":
        _load_checkpoint_for_eval(flow_net, cfg)
        _write_prediction_outputs(cfg, data, invar_all, flow_net)
        return

    _maybe_backup_checkpoints(cfg)
    domain = Domain()

    w_inlet = float(OmegaConf.select(cfg, "custom.inlet_weight", default=100.0))
    w_wall = float(OmegaConf.select(cfg, "custom.wall_weight", default=20.0))
    w_outlet = float(OmegaConf.select(cfg, "custom.outlet_weight", default=1.0))
    w_cont = float(OmegaConf.select(cfg, "custom.continuity_weight", default=1.0))
    w_mom = float(OmegaConf.select(cfg, "custom.momentum_weight", default=1.0))

    batch_inlet = int(OmegaConf.select(cfg, "batch_size.inlet", default=256))
    batch_outlet = int(OmegaConf.select(cfg, "batch_size.outlet", default=256))
    batch_wall = int(OmegaConf.select(cfg, "batch_size.wall", default=2048))
    batch_interior = int(OmegaConf.select(cfg, "batch_size.interior", default=2048))
    batch_anchor = int(OmegaConf.select(cfg, "batch_size.pressure_anchor", default=128))

    masks = {
        "wall": point_type == POINT_TYPE_WALL,
        "inside": point_type == POINT_TYPE_INSIDE,
        "inlet": point_type == POINT_TYPE_INLET,
        "outlet": point_type == POINT_TYPE_OUTLET,
    }
    for name, mask in masks.items():
        if int(np.sum(mask)) == 0:
            raise RuntimeError(f"No {name} points found in point_type labels")

    def zeros(mask):
        return np.zeros((int(np.sum(mask)), 1), dtype=np.float32)

    wall_invar = _slice_invar(invar_all, masks["wall"])
    wall_zero = zeros(masks["wall"])
    domain.add_constraint(
        PointwiseConstraint.from_numpy(
            nodes=nodes,
            invar=wall_invar,
            outvar={"u": wall_zero.copy(), "v": wall_zero.copy(), "w": wall_zero.copy()},
            lambda_weighting={
                "u": np.full_like(wall_zero, w_wall),
                "v": np.full_like(wall_zero, w_wall),
                "w": np.full_like(wall_zero, w_wall),
            },
            batch_size=min(batch_wall, wall_zero.shape[0]),
            shuffle=True,
        ),
        "wall_no_slip",
    )

    inlet_invar = _slice_invar(invar_all, masks["inlet"])
    inlet_n = int(np.sum(masks["inlet"]))
    inlet_target = {
        "u": np.full((inlet_n, 1), float(inlet_normal[0]) * inlet_vel, dtype=np.float32),
        "v": np.full((inlet_n, 1), float(inlet_normal[1]) * inlet_vel, dtype=np.float32),
        "w": np.full((inlet_n, 1), float(inlet_normal[2]) * inlet_vel, dtype=np.float32),
    }
    domain.add_constraint(
        PointwiseConstraint.from_numpy(
            nodes=nodes,
            invar=inlet_invar,
            outvar=inlet_target,
            lambda_weighting={k: np.full_like(v, w_inlet) for k, v in inlet_target.items()},
            batch_size=min(batch_inlet, inlet_n),
            shuffle=True,
        ),
        "inlet_velocity",
    )

    outlet_invar = _slice_invar(invar_all, masks["outlet"])
    outlet_target = np.full((int(np.sum(masks["outlet"])), 1), outlet_p, dtype=np.float32)
    domain.add_constraint(
        PointwiseConstraint.from_numpy(
            nodes=nodes,
            invar=outlet_invar,
            outvar={"p": outlet_target},
            lambda_weighting={"p": np.full_like(outlet_target, w_outlet)},
            batch_size=min(batch_outlet, outlet_target.shape[0]),
            shuffle=True,
        ),
        "outlet_pressure",
    )

    interior_invar = _slice_invar(invar_all, masks["inside"])
    interior_zero = zeros(masks["inside"])
    domain.add_constraint(
        PointwiseConstraint.from_numpy(
            nodes=nodes,
            invar=interior_invar,
            outvar={
                "continuity": interior_zero.copy(),
                "momentum_x": interior_zero.copy(),
                "momentum_y": interior_zero.copy(),
                "momentum_z": interior_zero.copy(),
            },
            lambda_weighting={
                "continuity": np.full_like(interior_zero, w_cont),
                "momentum_x": np.full_like(interior_zero, w_mom),
                "momentum_y": np.full_like(interior_zero, w_mom),
                "momentum_z": np.full_like(interior_zero, w_mom),
            },
            batch_size=min(batch_interior, interior_zero.shape[0]),
            shuffle=True,
        ),
        "interior_pde",
    )

    if bool(OmegaConf.select(cfg, "custom.use_pressure_anchor", default=True)):
        inside_idx = np.flatnonzero(masks["inside"])
        center = xyz_norm[masks["inside"]].mean(axis=0, keepdims=True)
        nearest_local = int(np.argmin(np.sum((xyz_norm[inside_idx] - center) ** 2, axis=1)))
        anchor_idx = inside_idx[[nearest_local]]
        anchor_invar = {k: v[anchor_idx].astype(np.float32) for k, v in invar_all.items()}
        anchor_p = np.full((1, 1), float(OmegaConf.select(cfg, "custom.pressure_anchor_value", default=0.0)), dtype=np.float32)
        anchor_w = float(OmegaConf.select(cfg, "custom.pressure_anchor_weight", default=0.001))
        domain.add_constraint(
            PointwiseConstraint.from_numpy(
                nodes=nodes,
                invar=anchor_invar,
                outvar={"p": anchor_p},
                lambda_weighting={"p": np.full_like(anchor_p, anchor_w)},
                batch_size=min(batch_anchor, 1),
                shuffle=True,
            ),
            "pressure_anchor",
        )

    if bool(OmegaConf.select(cfg, "custom.disable_constraint_recording", default=True)):
        _disable_constraint_batch_recording(domain)
        print("[stage] constraint batch VTK recording disabled for enriched 13D inputs", flush=True)

    _stage("creating solver", t0)
    slv = Solver(cfg, domain)
    _stage("starting training", t0)
    slv.solve()
    _stage("training finished; running prediction", t0)
    _write_prediction_outputs(cfg, data, invar_all, flow_net)


if __name__ == "__main__":
    run()
