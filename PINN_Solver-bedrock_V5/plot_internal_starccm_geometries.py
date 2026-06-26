#!/usr/bin/env python3
"""Plot internal STAR-CCM result point clouds as interactive 3D HTML.

The internal exports are large 13-column tables with this order:

    total_pressure, static_pressure, speed, pressure, wall_yplus,
    wall_distance, wall_proximity, u, v, w, x, y, z

This script samples each result file, writes one overlay HTML for all cases,
and writes one per-case HTML colored by pressure and speed.  It also estimates
candidate inlet/outlet port locations from points near the minimum x plane,
split by the sign of y, which matches the external CASE4 inlet/outlet layout.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

try:
    import plotly.graph_objects as go
except Exception as exc:  # pragma: no cover - runtime dependency guard
    raise RuntimeError("This script requires plotly. Install with: pip install plotly") from exc


COL_TOTAL_PRESSURE = 0
COL_STATIC_PRESSURE = 1
COL_SPEED = 2
COL_PRESSURE = 3
COL_WALL_DISTANCE = 5
COL_U = 7
COL_V = 8
COL_W = 9
COL_XYZ = (10, 11, 12)


@dataclass
class CaseSummary:
    name: str
    path: str
    total_rows: int
    sampled_rows: int
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    pressure_min: float
    pressure_max: float
    speed_min: float
    speed_max: float
    inlet_like_centroid: list[float] | None
    outlet_like_centroid: list[float] | None
    low_x_tolerance: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        default="/dev/shm/research/data/data/starccm-results/internal-results",
        help="Directory containing internal STAR-CCM .npz/.csv exports.",
    )
    parser.add_argument(
        "--output-dir",
        default="/home/parsa/projects/physicsnemo-sym/outputs/internal_starccm_geometry_plots",
        help="Directory where HTML plots and summaries are written.",
    )
    parser.add_argument("--overlay-points-per-case", type=int, default=30000)
    parser.add_argument("--case-points", type=int, default=80000)
    parser.add_argument("--port-points", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--low-x-fraction",
        type=float,
        default=0.003,
        help="Port candidate slab thickness as a fraction of x span.",
    )
    return parser.parse_args()


def finite_valid_rows(arr: np.ndarray) -> np.ndarray:
    xyz = arr[:, COL_XYZ]
    uvwp = arr[:, [COL_U, COL_V, COL_W, COL_PRESSURE]]
    mask = np.isfinite(xyz).all(axis=1) & np.isfinite(uvwp).all(axis=1)
    mask &= np.linalg.norm(uvwp[:, :3], axis=1) < 100.0
    mask &= np.abs(uvwp[:, 3]) < 1.0e6
    return mask


def sample_indices(n: int, max_points: int, rng: np.random.Generator) -> np.ndarray:
    if max_points <= 0 or n <= max_points:
        return np.arange(n)
    return np.sort(rng.choice(n, size=max_points, replace=False))


def load_npz_sample(path: Path, max_points: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    with np.load(path, allow_pickle=False) as data:
        arr = np.asarray(data["data"], dtype=np.float32)
    valid = finite_valid_rows(arr)
    arr = arr[valid]
    idx = sample_indices(arr.shape[0], max_points, rng)
    return arr[idx], int(arr.shape[0])


def load_csv_sample(path: Path, max_points: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Reservoir-sample a large numeric CSV without loading it all into memory."""
    reservoir: list[list[float]] = []
    total_valid = 0
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            values = [float(v) for v in row]
            arr = np.asarray(values, dtype=np.float32).reshape(1, -1)
            if not finite_valid_rows(arr)[0]:
                continue
            total_valid += 1
            if len(reservoir) < max_points:
                reservoir.append(values)
                continue
            j = int(rng.integers(0, total_valid))
            if j < max_points:
                reservoir[j] = values
    if not reservoir:
        return np.zeros((0, 13), dtype=np.float32), 0
    return np.asarray(reservoir, dtype=np.float32), int(total_valid)


def load_case_sample(path: Path, max_points: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    if path.suffix.lower() == ".npz":
        return load_npz_sample(path, max_points, rng)
    if path.suffix.lower() == ".csv":
        return load_csv_sample(path, max_points, rng)
    raise ValueError(f"Unsupported file type: {path}")


def estimate_port_points(
    sample: np.ndarray,
    low_x_fraction: float,
    max_points: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, float]:
    xyz = sample[:, COL_XYZ]
    x_min = float(xyz[:, 0].min())
    x_span = max(float(xyz[:, 0].max() - x_min), 1.0e-12)
    tol = max(float(low_x_fraction) * x_span, 1.0e-5)
    low_x = xyz[:, 0] <= x_min + tol

    inlet_like = xyz[low_x & (xyz[:, 1] < 0.0)]
    outlet_like = xyz[low_x & (xyz[:, 1] >= 0.0)]

    def downsample(points: np.ndarray) -> np.ndarray:
        if points.shape[0] <= max_points:
            return points
        idx = rng.choice(points.shape[0], size=max_points, replace=False)
        return points[idx]

    inlet_centroid = inlet_like.mean(axis=0) if inlet_like.shape[0] else None
    outlet_centroid = outlet_like.mean(axis=0) if outlet_like.shape[0] else None
    return downsample(inlet_like), downsample(outlet_like), inlet_centroid, outlet_centroid, tol


def add_point_trace(
    fig: go.Figure,
    xyz: np.ndarray,
    name: str,
    color_values: np.ndarray | None = None,
    color: str | None = None,
    size: float = 2.0,
    opacity: float = 0.55,
    colorscale: str = "Viridis",
    show_colorbar: bool = False,
) -> None:
    marker: dict[str, object] = {"size": size, "opacity": opacity}
    if color_values is not None:
        marker.update(
            {
                "color": color_values,
                "colorscale": colorscale,
                "showscale": show_colorbar,
                "colorbar": {"title": name} if show_colorbar else None,
            }
        )
    else:
        marker["color"] = color
    fig.add_trace(
        go.Scatter3d(
            x=xyz[:, 0],
            y=xyz[:, 1],
            z=xyz[:, 2],
            mode="markers",
            name=name,
            marker=marker,
        )
    )


def add_centroid_trace(fig: go.Figure, point: np.ndarray | None, name: str, color: str) -> None:
    if point is None:
        return
    fig.add_trace(
        go.Scatter3d(
            x=[float(point[0])],
            y=[float(point[1])],
            z=[float(point[2])],
            mode="markers+text",
            text=[name],
            textposition="top center",
            name=name,
            marker={"size": 8, "color": color, "symbol": "diamond"},
        )
    )


def case_summary(
    name: str,
    path: Path,
    sample: np.ndarray,
    total_rows: int,
    inlet_centroid: np.ndarray | None,
    outlet_centroid: np.ndarray | None,
    low_x_tolerance: float,
) -> CaseSummary:
    xyz = sample[:, COL_XYZ]
    pressure = sample[:, COL_PRESSURE]
    speed = sample[:, COL_SPEED]
    return CaseSummary(
        name=name,
        path=str(path),
        total_rows=int(total_rows),
        sampled_rows=int(sample.shape[0]),
        x_min=float(xyz[:, 0].min()),
        x_max=float(xyz[:, 0].max()),
        y_min=float(xyz[:, 1].min()),
        y_max=float(xyz[:, 1].max()),
        z_min=float(xyz[:, 2].min()),
        z_max=float(xyz[:, 2].max()),
        pressure_min=float(pressure.min()),
        pressure_max=float(pressure.max()),
        speed_min=float(speed.min()),
        speed_max=float(speed.max()),
        inlet_like_centroid=inlet_centroid.astype(float).tolist() if inlet_centroid is not None else None,
        outlet_like_centroid=outlet_centroid.astype(float).tolist() if outlet_centroid is not None else None,
        low_x_tolerance=float(low_x_tolerance),
    )


def write_case_html(
    out_path: Path,
    name: str,
    sample: np.ndarray,
    inlet_pts: np.ndarray,
    outlet_pts: np.ndarray,
    inlet_centroid: np.ndarray | None,
    outlet_centroid: np.ndarray | None,
) -> None:
    xyz = sample[:, COL_XYZ]
    fig = go.Figure()
    add_point_trace(fig, xyz, f"{name} pressure", sample[:, COL_PRESSURE], size=2.0, opacity=0.45, show_colorbar=True)
    if inlet_pts.shape[0]:
        add_point_trace(fig, inlet_pts, f"{name} y<0 low-x port", color="#1f77b4", size=4.0, opacity=0.9)
    if outlet_pts.shape[0]:
        add_point_trace(fig, outlet_pts, f"{name} y>=0 low-x port", color="#d62728", size=4.0, opacity=0.9)
    add_centroid_trace(fig, inlet_centroid, f"{name} y<0 centroid", "#003f88")
    add_centroid_trace(fig, outlet_centroid, f"{name} y>=0 centroid", "#9d0208")
    fig.update_layout(
        title=f"{name}: STAR-CCM internal point cloud colored by pressure",
        scene={"aspectmode": "data", "xaxis_title": "X (m)", "yaxis_title": "Y (m)", "zaxis_title": "Z (m)"},
        legend={"itemsizing": "constant"},
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path))


def write_overlay_html(out_path: Path, cases: list[tuple[str, np.ndarray, np.ndarray | None, np.ndarray | None]]) -> None:
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#17becf", "#8c564b"]
    fig = go.Figure()
    for i, (name, sample, inlet_centroid, outlet_centroid) in enumerate(cases):
        xyz = sample[:, COL_XYZ]
        add_point_trace(fig, xyz, name, color=palette[i % len(palette)], size=2.0, opacity=0.45)
        add_centroid_trace(fig, inlet_centroid, f"{name} y<0 low-x", "#003f88")
        add_centroid_trace(fig, outlet_centroid, f"{name} y>=0 low-x", "#9d0208")
    fig.update_layout(
        title="Internal STAR-CCM geometry overlay sampled from all result files",
        scene={"aspectmode": "data", "xaxis_title": "X (m)", "yaxis_title": "Y (m)", "zaxis_title": "Z (m)"},
        legend={"itemsizing": "constant"},
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path))


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted([*input_dir.glob("*.npz"), *input_dir.glob("*.csv")])
    if not paths:
        raise FileNotFoundError(f"No .npz or .csv files found in {input_dir}")

    summaries: list[CaseSummary] = []
    overlay_cases: list[tuple[str, np.ndarray, np.ndarray | None, np.ndarray | None]] = []

    for i, path in enumerate(paths):
        rng = np.random.default_rng(int(args.seed) + i)
        name = path.stem
        print(f"[plot] loading {path}", flush=True)
        case_sample, total_rows = load_case_sample(path, int(args.case_points), rng)
        overlay_sample, _ = load_case_sample(path, int(args.overlay_points_per_case), rng)
        inlet_pts, outlet_pts, inlet_centroid, outlet_centroid, low_x_tolerance = estimate_port_points(
            case_sample,
            low_x_fraction=float(args.low_x_fraction),
            max_points=int(args.port_points),
            rng=rng,
        )

        write_case_html(
            output_dir / f"{name}_geometry_pressure.html",
            name,
            case_sample,
            inlet_pts,
            outlet_pts,
            inlet_centroid,
            outlet_centroid,
        )
        print(f"[plot] wrote {output_dir / f'{name}_geometry_pressure.html'}", flush=True)

        summaries.append(
            case_summary(name, path, case_sample, total_rows, inlet_centroid, outlet_centroid, low_x_tolerance)
        )
        overlay_cases.append((name, overlay_sample, inlet_centroid, outlet_centroid))

    write_overlay_html(output_dir / "internal_starccm_geometry_overlay.html", overlay_cases)
    print(f"[plot] wrote {output_dir / 'internal_starccm_geometry_overlay.html'}", flush=True)

    summary_json = output_dir / "internal_starccm_geometry_summary.json"
    summary_json.write_text(json.dumps([asdict(item) for item in summaries], indent=2), encoding="utf-8")
    print(f"[plot] wrote {summary_json}", flush=True)

    summary_csv = output_dir / "internal_starccm_geometry_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(summaries[0]).keys()))
        writer.writeheader()
        for item in summaries:
            writer.writerow(asdict(item))
    print(f"[plot] wrote {summary_csv}", flush=True)


if __name__ == "__main__":
    main()
