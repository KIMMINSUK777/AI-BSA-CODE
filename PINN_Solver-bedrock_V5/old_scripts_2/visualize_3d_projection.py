import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt


def _prepare_fields(fields: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], list[str]]:
    prepared = dict(fields)
    names = [k for k in ["u", "v", "w", "p"] if k in prepared]
    if "u" in prepared and "v" in prepared and "w" in prepared:
        prepared["speed"] = np.sqrt(prepared["u"] ** 2 + prepared["v"] ** 2 + prepared["w"] ** 2)
        names.append("speed")
    return prepared, names


def _finite_color_limits(values: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None, None

    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    if vmin == vmax:
        pad = max(abs(vmin) * 0.05, 1.0e-6)
        vmin -= pad
        vmax += pad
    return vmin, vmax


def _load_from_json(path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    obj = json.loads(path.read_text())

    if "xyz_raw" in obj:
        xyz = np.asarray(obj["xyz_raw"], dtype=np.float32)
    elif "xyz_norm" in obj:
        xyz = np.asarray(obj["xyz_norm"], dtype=np.float32)
    else:
        raise ValueError("JSON must include 'xyz_raw' or 'xyz_norm'.")

    if "point_type" in obj:
        point_type = np.asarray(obj["point_type"], dtype=np.int32).reshape(-1)
    else:
        point_type = np.full((xyz.shape[0],), 2, dtype=np.int32)

    fields_obj = obj.get("fields", {})
    if not isinstance(fields_obj, dict):
        raise ValueError("JSON key 'fields' must be a dict.")

    fields = {}
    for k, v in fields_obj.items():
        arr = np.asarray(v, dtype=np.float32).reshape(-1)
        if arr.shape[0] != xyz.shape[0]:
            raise ValueError(f"Field '{k}' length {arr.shape[0]} != num points {xyz.shape[0]}")
        fields[k] = arr

    return xyz, point_type, fields


def _load_from_npz(path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    data = np.load(path, allow_pickle=True)

    if "xyz_raw" in data:
        xyz = np.asarray(data["xyz_raw"], dtype=np.float32)
    elif "xyz_norm" in data:
        xyz = np.asarray(data["xyz_norm"], dtype=np.float32)
    else:
        raise ValueError("NPZ must include 'xyz_raw' or 'xyz_norm'.")

    point_type = np.asarray(data["point_type"], dtype=np.int32).reshape(-1) if "point_type" in data else np.full((xyz.shape[0],), 2, dtype=np.int32)

    fields = {}
    for k in ["u", "v", "w", "p"]:
        if k in data:
            arr = np.asarray(data[k], dtype=np.float32).reshape(-1)
            if arr.shape[0] != xyz.shape[0]:
                raise ValueError(f"Field '{k}' length {arr.shape[0]} != num points {xyz.shape[0]}")
            fields[k] = arr

    if len(fields) == 0:
        raise ValueError("NPZ has no recognized fields among: u, v, w, p")

    return xyz, point_type, fields


def _load_from_vtp(path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    try:
        import pyvista as pv
    except Exception as e:
        raise ImportError("Reading .vtp requires pyvista. Install with: pip install pyvista") from e

    mesh = pv.read(str(path))
    xyz = np.asarray(mesh.points, dtype=np.float32)

    if "point_type" in mesh.array_names:
        point_type = np.asarray(mesh["point_type"], dtype=np.int32).reshape(-1)
    else:
        point_type = np.full((xyz.shape[0],), 2, dtype=np.int32)

    fields = {}
    for k in ["u", "v", "w", "p"]:
        if k in mesh.array_names:
            fields[k] = np.asarray(mesh[k], dtype=np.float32).reshape(-1)

    if len(fields) == 0:
        raise ValueError("VTP has no recognized fields among: u, v, w, p")

    return xyz, point_type, fields


def load_prediction(path: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix == ".json":
        return _load_from_json(p)
    if suffix == ".npz":
        return _load_from_npz(p)
    if suffix == ".vtp":
        return _load_from_vtp(p)

    raise ValueError(f"Unsupported input '{suffix}'. Use .json, .npz, or .vtp")


def aggregate_to_2d(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    nx: int,
    ny: int,
    mode: str,
    xlim=None,
    ylim=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_min = float(np.min(x) if xlim is None else xlim[0])
    x_max = float(np.max(x) if xlim is None else xlim[1])
    y_min = float(np.min(y) if ylim is None else ylim[0])
    y_max = float(np.max(y) if ylim is None else ylim[1])

    x_edges = np.linspace(x_min, x_max, nx + 1, dtype=np.float64)
    y_edges = np.linspace(y_min, y_max, ny + 1, dtype=np.float64)

    ix = np.searchsorted(x_edges, x, side="right") - 1
    iy = np.searchsorted(y_edges, y, side="right") - 1
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    ix = ix[valid]
    iy = iy[valid]
    vv = values[valid].astype(np.float64)

    lid = iy * nx + ix
    n_cells = nx * ny

    count = np.bincount(lid, minlength=n_cells).astype(np.int64)
    out = np.full((n_cells,), np.nan, dtype=np.float64)

    if mode == "mean":
        s = np.bincount(lid, weights=vv, minlength=n_cells)
        nz = count > 0
        out[nz] = s[nz] / np.maximum(count[nz], 1)
    elif mode == "min":
        out.fill(np.inf)
        np.minimum.at(out, lid, vv)
        out[count == 0] = np.nan
    elif mode == "max":
        out.fill(-np.inf)
        np.maximum.at(out, lid, vv)
        out[count == 0] = np.nan
    else:
        raise ValueError(f"Unknown mode '{mode}'. Expected min|max|mean")

    grid = out.reshape(ny, nx)
    return grid, x_edges, y_edges


def plot_mode(
    mode: str,
    x: np.ndarray,
    y: np.ndarray,
    fields: Dict[str, np.ndarray],
    nx: int,
    ny: int,
    output_png: Path,
    title_prefix: str,
) -> None:
    fields, names = _prepare_fields(fields)

    n = len(names)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
    axes_flat = axes.ravel()

    for i, name in enumerate(names):
        grid, x_edges, y_edges = aggregate_to_2d(
            x=x,
            y=y,
            values=fields[name],
            nx=nx,
            ny=ny,
            mode=mode,
        )
        vmin, vmax = _finite_color_limits(grid)
        ax = axes_flat[i]
        im = ax.imshow(
            grid,
            origin="lower",
            extent=(x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]),
            aspect="equal",
            cmap="turbo",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(f"{name} ({mode})")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        cbar = fig.colorbar(im, ax=ax, shrink=0.85)
        cbar.set_label(name)

    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(f"{title_prefix} | projection={mode}")
    fig.tight_layout()
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def plot_3d_fields(
    xyz: np.ndarray,
    fields: Dict[str, np.ndarray],
    output_html: Path,
    title_prefix: str,
    max_points: int,
    marker_size: float,
    opacity: float,
) -> None:
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except Exception as e:
        raise ImportError(
            "3D visualization requires plotly. Install with: pip install plotly"
        ) from e

    fields, names = _prepare_fields(fields)
    if max_points > 0 and xyz.shape[0] > max_points:
        idx = np.linspace(0, xyz.shape[0] - 1, num=max_points, dtype=np.int64)
        xyz_plot = xyz[idx]
        fields_plot = {k: v[idx] for k, v in fields.items()}
    else:
        xyz_plot = xyz
        fields_plot = fields

    n = len(names)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    specs = [[{"type": "scene"} for _ in range(ncols)] for _ in range(nrows)]
    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        specs=specs,
        subplot_titles=[f"{name} (3D)" for name in names],
    )

    x = xyz_plot[:, 0]
    y = xyz_plot[:, 1]
    z = xyz_plot[:, 2]
    for i, name in enumerate(names):
        row = i // ncols + 1
        col = i % ncols + 1
        scene_idx = i + 1
        scene_name = "scene" if scene_idx == 1 else f"scene{scene_idx}"
        domain = fig.layout[scene_name].domain
        colorbar_x = min(float(domain.x[1]) + 0.015, 1.0)
        colorbar_y = 0.5 * (float(domain.y[0]) + float(domain.y[1]))
        colorbar_len = 0.85 * (float(domain.y[1]) - float(domain.y[0]))
        cmin, cmax = _finite_color_limits(fields_plot[name])
        marker = dict(
            size=marker_size,
            color=fields_plot[name],
            colorscale="Turbo",
            opacity=opacity,
            colorbar=dict(
                title=name,
                x=colorbar_x,
                y=colorbar_y,
                len=colorbar_len,
            ),
        )
        if cmin is not None and cmax is not None:
            marker.update(cmin=cmin, cmax=cmax)
        fig.add_trace(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="markers",
                marker=marker,
                name=name,
                showlegend=False,
            ),
            row=row,
            col=col,
        )

    for i in range(1, nrows * ncols + 1):
        scene_name = "scene" if i == 1 else f"scene{i}"
        if i <= n:
            fig.layout[scene_name].update(
                xaxis_title="x",
                yaxis_title="y",
                zaxis_title="z",
                aspectmode="data",
            )
        else:
            fig.layout[scene_name].update(
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False),
                aspectmode="data",
            )

    fig.update_layout(
        title=f"{title_prefix} | 3D fields",
        margin=dict(l=0, r=90, b=0, t=60),
    )
    fig.write_html(str(output_html))


def main():
    parser = argparse.ArgumentParser(
        description="Visualize 3D flow predictions as 2D projected maps and optional 3D field plots."
    )
    parser.add_argument("--input", required=True, help="Path to .json, .npz, or .vtp prediction file")
    parser.add_argument("--outdir", default=None, help="Output directory (default: input parent)")
    parser.add_argument("--prefix", default=None, help="Output file prefix (default: input stem)")
    parser.add_argument(
        "--viz",
        choices=["2d", "3d", "both"],
        default="2d",
        help="Visualization mode: projected 2D, interactive 3D, or both",
    )
    parser.add_argument("--plane", choices=["xy", "xz", "yz"], default="xy", help="Projection plane")
    parser.add_argument("--nx", type=int, default=320, help="Number of bins in horizontal axis")
    parser.add_argument("--ny", type=int, default=320, help="Number of bins in vertical axis")
    parser.add_argument("--include-wall", action="store_true", help="Include wall points (point_type==1)")
    parser.add_argument(
        "--max-3d-points",
        type=int,
        default=50000,
        help="Maximum number of points used in 3D plots (0 keeps all points)",
    )
    parser.add_argument("--marker-size", type=float, default=2.0, help="Marker size for 3D plots")
    parser.add_argument("--marker-opacity", type=float, default=0.8, help="Marker opacity for 3D plots")
    args = parser.parse_args()

    xyz, point_type, fields = load_prediction(args.input)

    mask = np.ones((xyz.shape[0],), dtype=bool) if args.include_wall else (point_type == 2)
    if not np.any(mask):
        raise ValueError("No points selected after filtering. Try --include-wall.")

    xyz = xyz[mask]
    fields = {k: v[mask] for k, v in fields.items()}

    if args.plane == "xy":
        x = xyz[:, 0]
        y = xyz[:, 1]
    elif args.plane == "xz":
        x = xyz[:, 0]
        y = xyz[:, 2]
    else:
        x = xyz[:, 1]
        y = xyz[:, 2]

    in_path = Path(args.input)
    outdir = Path(args.outdir) if args.outdir is not None else in_path.parent
    outdir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix if args.prefix is not None else in_path.stem

    title = f"{in_path.name} [{args.plane}]"
    if args.viz in {"2d", "both"}:
        for mode in ["min", "max", "mean"]:
            out_png = outdir / f"{prefix}_proj_{args.plane}_{mode}.png"
            plot_mode(
                mode=mode,
                x=x,
                y=y,
                fields=fields,
                nx=int(args.nx),
                ny=int(args.ny),
                output_png=out_png,
                title_prefix=title,
            )
            print(f"[OK] wrote: {out_png}")

    if args.viz in {"3d", "both"}:
        out_html = outdir / f"{prefix}_fields_3d.html"
        plot_3d_fields(
            xyz=xyz,
            fields=fields,
            output_html=out_html,
            title_prefix=in_path.name,
            max_points=int(args.max_3d_points),
            marker_size=float(args.marker_size),
            opacity=float(args.marker_opacity),
        )
        print(f"[OK] wrote: {out_html}")


if __name__ == "__main__":
    main()
