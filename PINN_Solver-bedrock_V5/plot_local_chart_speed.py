#!/usr/bin/env python3
"""Plot 3D speed magnitude from local-chart enriched STAR-CCM NPZ files."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import plotly.graph_objects as go

    PLOTLY_OK = True
except Exception:
    go = None
    PLOTLY_OK = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default="/dev/shm/research/data/local_chart_starccm_enriched_data",
        help="Directory containing local-chart enriched NPZ files.",
    )
    parser.add_argument("--out-dir", default="", help="Output directory. Defaults to data-dir/speed_plots.")
    parser.add_argument("--max-points", type=int, default=200000, help="Max points plotted per NPZ. <=0 plots all.")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-html", action="store_true", help="Skip Plotly HTML output.")
    parser.add_argument("--no-png", action="store_true", help="Skip Matplotlib PNG output.")
    return parser.parse_args()


def safe_stem(path: Path) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in path.stem)


def sample_indices(n: int, max_points: int, seed: int) -> np.ndarray:
    if max_points <= 0 or n <= max_points:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=int(max_points), replace=False))


def load_xyz_speed(path: Path, max_points: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        if "raw_features" not in data or "raw_labels" not in data:
            raise KeyError(f"{path} must contain raw_features and raw_labels")
        xyz = np.asarray(data["raw_features"][:, :3], dtype=np.float32)
        uvw = np.asarray(data["raw_labels"][:, :3], dtype=np.float32)
    finite = np.isfinite(xyz).all(axis=1) & np.isfinite(uvw).all(axis=1)
    xyz = xyz[finite]
    uvw = uvw[finite]
    speed = np.linalg.norm(uvw, axis=1).astype(np.float32)
    idx = sample_indices(xyz.shape[0], max_points, seed)
    return xyz[idx], speed[idx]


def plot_png(xyz: np.ndarray, speed: np.ndarray, title: str, out_path: Path) -> None:
    aspect = np.maximum(np.ptp(xyz, axis=0), 1.0e-8)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=speed, s=1.0, cmap="turbo", linewidths=0)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_box_aspect(aspect)
    fig.colorbar(sc, ax=ax, pad=0.08, shrink=0.75, label="speed = sqrt(u^2 + v^2 + w^2)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_html(xyz: np.ndarray, speed: np.ndarray, title: str, out_path: Path) -> None:
    if not PLOTLY_OK:
        return
    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=xyz[:, 0],
                y=xyz[:, 1],
                z=xyz[:, 2],
                mode="markers",
                marker=dict(
                    size=2,
                    color=speed,
                    colorscale="Turbo",
                    opacity=0.85,
                    colorbar=dict(title="speed"),
                ),
            )
        ]
    )
    fig.update_layout(title=title, scene=dict(aspectmode="data"))
    fig.write_html(str(out_path))


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else data_dir / "speed_plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(path for path in data_dir.glob("*.npz") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No NPZ files found in {data_dir}")

    for i, path in enumerate(files):
        xyz, speed = load_xyz_speed(path, args.max_points, args.seed + i)
        title = f"{path.stem} speed"
        stem = safe_stem(path)
        print(
            f"[plot] {path.name}: plotted={xyz.shape[0]} "
            f"speed_p50={np.percentile(speed, 50):.6g} speed_p95={np.percentile(speed, 95):.6g}",
            flush=True,
        )
        if not args.no_png:
            png = out_dir / f"{stem}_speed_3d.png"
            plot_png(xyz, speed, title, png)
            print(f"[plot] wrote {png}", flush=True)
        if not args.no_html:
            html = out_dir / f"{stem}_speed_3d.html"
            plot_html(xyz, speed, title, html)
            if PLOTLY_OK:
                print(f"[plot] wrote {html}", flush=True)
            else:
                print("[plot] skipped html because plotly is unavailable", flush=True)


if __name__ == "__main__":
    main()
