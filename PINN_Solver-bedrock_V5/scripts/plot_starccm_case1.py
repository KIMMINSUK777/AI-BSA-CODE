#!/usr/bin/env python3
"""
Plot total pressure, velocity components (u,v,w), speed, and compute pressure
drop from inlet/outlet total pressure. Boundary CSVs are used when present; if
they contain mass-flow or flux information, the reported drop is mass averaged.
Saves PNGs and a TXT summary in the same folder as the data.

Usage:
    python3 plot_starccm_case1.py /path/to/CASE1

Default folder is: /dev/shm/research/data/data/starccm-results/from_jai/CASE1
"""
import os
import sys
import glob
import csv
import struct
import argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_INVALID_ABS = 1.0e100

try:
    import pyvista as pv
except Exception:
    print("pyvista is required. Install with: pip install pyvista")
    raise


def find_field(mesh, candidates):
    names = [n for n in mesh.point_data.keys()]
    for c in candidates:
        for n in names:
            if n.lower() == c.lower():
                return n
    return None


def find_header(headers, candidates):
    for c in candidates:
        for h in headers:
            if h.lower() == c.lower():
                return h
    return None


def first_existing(arrays, candidates):
    name = find_header(list(arrays.keys()), candidates)
    return (name, arrays[name]) if name is not None else (None, None)


def clean_invalid_values(values, invalid_abs=DEFAULT_INVALID_ABS):
    arr = np.asarray(values, dtype=float).copy()
    invalid = ~np.isfinite(arr) | (np.abs(arr) > float(invalid_abs))
    arr[invalid] = np.nan
    return arr


def nanmean_or_nan(values):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if not np.any(finite):
        return np.nan
    return float(np.mean(values[finite]))


def nanmedian_or_nan(values):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if not np.any(finite):
        return np.nan
    return float(np.median(values[finite]))


def read_csv_arrays(fname):
    with open(fname, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        header = [h.strip().strip('"') for h in header]
        data = []
        for row in reader:
            if not row or all(cell.strip() == "" for cell in row):
                continue
            data.append([float(cell) for cell in row])
    if not data:
        raise ValueError(f"No numeric data loaded from {fname}")
    arr = np.asarray(data, dtype=float)
    return header, {header[i]: arr[:, i] for i in range(arr.shape[1])}


def total_pressure_from_arrays(arrays, rho_default, invalid_abs=DEFAULT_INVALID_ABS):
    p_total_name, p_total = first_existing(
        arrays,
        [
            "Total Pressure (Pa)",
            "TotalPressure",
            "Total Pressure",
            "total_pressure",
            "total pressure",
        ],
    )
    if p_total_name is not None:
        return clean_invalid_values(p_total, invalid_abs), p_total_name, "exported_total_pressure"

    p_static_name, p_static = first_existing(
        arrays,
        ["Pressure (Pa)", "Static Pressure (Pa)", "Pressure", "Static Pressure", "p"],
    )
    if p_static_name is None:
        raise ValueError("No total/static pressure column found")

    u_name, u = first_existing(arrays, ["Velocity[i] (m/s)", "Velocity in Coordinate System 1[i] (m/s)", "u", "U_x", "Ux"])
    v_name, v = first_existing(arrays, ["Velocity[j] (m/s)", "Velocity in Coordinate System 1[j] (m/s)", "v", "U_y", "Uy"])
    w_name, w = first_existing(arrays, ["Velocity[k] (m/s)", "Velocity in Coordinate System 1[k] (m/s)", "w", "U_z", "Uz"])
    if u is not None and v is not None and w is not None:
        rho_name, rho = first_existing(arrays, ["Density (kg/m^3)", "Density", "rho"])
        rho_arr = clean_invalid_values(rho, invalid_abs) if rho is not None else float(rho_default)
        u_arr = clean_invalid_values(u, invalid_abs)
        v_arr = clean_invalid_values(v, invalid_abs)
        w_arr = clean_invalid_values(w, invalid_abs)
        with np.errstate(over="ignore", invalid="ignore"):
            speed2 = u_arr * u_arr + v_arr * v_arr + w_arr * w_arr
            p_total = clean_invalid_values(p_static, invalid_abs) + 0.5 * rho_arr * speed2
        return clean_invalid_values(p_total, invalid_abs), (
            f"{p_static_name} + 0.5*rho*|V|^2"
        ), "computed_total_pressure"

    return clean_invalid_values(p_static, invalid_abs), p_static_name, "static_pressure_fallback"


def boundary_weights_from_arrays(arrays, rho_default, invalid_abs=DEFAULT_INVALID_ABS):
    mass_name, mass = first_existing(
        arrays,
        [
            "Mass Flow (kg/s)",
            "MassFlow",
            "Mass Flow",
            "Mass Flux (kg/m^2-s)",
            "Mass Flux",
            "mass_flux",
            "massflow",
        ],
    )
    if mass is not None:
        return np.abs(clean_invalid_values(mass, invalid_abs)), mass_name, "mass_weighted"

    area_name, area = first_existing(arrays, ["Area (m^2)", "Area", "Face Area", "Surface Area (m^2)"])
    vn_name, vn = first_existing(arrays, ["Normal Velocity (m/s)", "Velocity Normal (m/s)", "NormalVelocity"])
    if area is not None and vn is not None:
        rho_name, rho = first_existing(arrays, ["Density (kg/m^3)", "Density", "rho"])
        rho_arr = clean_invalid_values(rho, invalid_abs) if rho is not None else float(rho_default)
        vn_arr = clean_invalid_values(vn, invalid_abs)
        area_arr = clean_invalid_values(area, invalid_abs)
        return np.abs(rho_arr * vn_arr * area_arr), (
            f"{rho_name or 'rho_default'}*{vn_name}*{area_name}"
        ), "mass_weighted"

    if area is not None:
        return clean_invalid_values(area, invalid_abs), area_name, "area_weighted"

    return None, "", "point_average"


def weighted_average(values, weights):
    values = np.asarray(values, dtype=float)
    if weights is None:
        return nanmean_or_nan(values)
    weights = np.asarray(weights, dtype=float)
    finite = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(finite):
        return nanmean_or_nan(values)
    return float(np.sum(values[finite] * weights[finite]) / np.sum(weights[finite]))


def read_stl_bounds(fname):
    """Extract inlet/outlet bounds from STL file.

    For this coolant geometry both ports are on the low-x/left side. The
    lower-y port is the inlet and the higher-y port is the outlet.
    """
    try:
        with open(fname, 'rb') as f:
            header = f.read(80)
            n_triangles = struct.unpack('I', f.read(4))[0]
            vertices = []
            for i in range(n_triangles):
                f.read(12)  # normal
                v1 = struct.unpack('fff', f.read(12))
                v2 = struct.unpack('fff', f.read(12))
                v3 = struct.unpack('fff', f.read(12))
                vertices.extend([v1, v2, v3])
                f.read(2)
            vertices = np.array(vertices)
        
        x_vals = vertices[:, 0]
        x_min = x_vals.min()

        # Find both port surfaces on the low-x side, then split by y.
        inlet_tol = 0.01
        port_verts = vertices[np.abs(x_vals - x_min) < inlet_tol]
        y_mid = 0.5 * (port_verts[:, 1].min() + port_verts[:, 1].max())
        inlet_verts = port_verts[port_verts[:, 1] < y_mid]
        outlet_verts = port_verts[port_verts[:, 1] >= y_mid]
        
        inlet_bounds = {
            'x_min': float(inlet_verts[:, 0].min()),
            'x_max': float(inlet_verts[:, 0].max()),
            'y_min': float(inlet_verts[:, 1].min()),
            'y_max': float(inlet_verts[:, 1].max()),
            'z_min': float(inlet_verts[:, 2].min()),
            'z_max': float(inlet_verts[:, 2].max()),
        }
        
        outlet_bounds = {
            'x_min': float(outlet_verts[:, 0].min()),
            'x_max': float(outlet_verts[:, 0].max()),
            'y_min': float(outlet_verts[:, 1].min()),
            'y_max': float(outlet_verts[:, 1].max()),
            'z_min': float(outlet_verts[:, 2].min()),
            'z_max': float(outlet_verts[:, 2].max()),
        }
        
        return inlet_bounds, outlet_bounds
    except Exception as e:
        print(f"Warning: Could not read STL file {fname}: {e}")
        return None, None


def read_csv_point_cloud(fname):
    with open(fname, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        header = [h.strip().strip('"') for h in header]
        data = []
        for row in reader:
            if not row or all(cell.strip() == "" for cell in row):
                continue
            data.append([float(cell) for cell in row])
    if not data:
        raise ValueError(f"No numeric data loaded from {fname}")
    arr = np.asarray(data, dtype=float)
    arrays = {header[i]: arr[:, i] for i in range(arr.shape[1])}
    x_name = find_header(header, ["X (m)", "X", "x", "x (m)"])
    y_name = find_header(header, ["Y (m)", "Y", "y", "y (m)"])
    z_name = find_header(header, ["Z (m)", "Z", "z", "z (m)"])
    if x_name is None or y_name is None or z_name is None:
        raise ValueError(f"CSV file {fname} does not contain X/Y/Z columns")
    points = np.vstack([arrays[x_name], arrays[y_name], arrays[z_name]]).T
    mesh = pv.PolyData(points)
    for name, col in arrays.items():
        if name not in [x_name, y_name, z_name]:
            mesh.point_data[name] = col
    return mesh


def ensure_point_data(mesh):
    # If pressure is only cell data, convert
    if not mesh.point_data and mesh.cell_data:
        try:
            mesh = mesh.cell_data_to_point_data()
        except Exception:
            pass
    return mesh


def pick_file(folder_or_file):
    if os.path.isfile(folder_or_file):
        return folder_or_file

    folder = folder_or_file
    # search for common mesh file extensions (recursively)
    exts = ["**/*.vtu", "**/*.vtk", "**/*.pvtu", "**/*.vtp", "**/*.mesh", "**/*.obj"]
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, e), recursive=True))
    files = sorted(files)
    if files:
        return files[0]
    csv_files = sorted(glob.glob(os.path.join(folder, "**/*.csv"), recursive=True))
    if not csv_files:
        raise FileNotFoundError(
            f"No mesh or CSV files found in {folder}."
        )
    for c in csv_files:
        if c.lower().endswith("_all.csv"):
            return c
    return csv_files[0]


def save_plot_scatter(points, values, outfn, cmap="viridis", show_colorbar=True):
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(points[:, 0], points[:, 1], c=values, cmap=cmap, s=2, linewidths=0)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(os.path.basename(outfn).replace("_", " "))
    cbar = fig.colorbar(scatter, ax=ax)
    if show_colorbar:
        cbar.set_label("Value")
    fig.tight_layout()
    fig.savefig(outfn, dpi=200)
    plt.close(fig)


def save_inlet_outlet_geometry_plot(points, inlet_mask, outlet_mask, outfn, max_points=250000):
    n = points.shape[0]
    idx = np.arange(n)
    if n > max_points:
        rng = np.random.default_rng(1234)
        keep = set(rng.choice(n, size=int(max_points), replace=False).tolist())
        boundary_idx = np.flatnonzero(inlet_mask | outlet_mask)
        keep.update(boundary_idx.tolist())
        idx = np.asarray(sorted(keep), dtype=np.int64)

    pts = points[idx]
    in_m = inlet_mask[idx]
    out_m = outlet_mask[idx]
    other_m = ~(in_m | out_m)

    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection="3d")
    if np.any(other_m):
        ax.scatter(pts[other_m, 0], pts[other_m, 1], pts[other_m, 2], s=1, c="#b8b8b8", alpha=0.18, label="geometry")
    if np.any(in_m):
        ax.scatter(pts[in_m, 0], pts[in_m, 1], pts[in_m, 2], s=9, c="#d62728", alpha=0.95, label="inlet")
    if np.any(out_m):
        ax.scatter(pts[out_m, 0], pts[out_m, 1], pts[out_m, 2], s=9, c="#1f77b4", alpha=0.95, label="outlet")

    mins = np.nanmin(points, axis=0)
    maxs = np.nanmax(points, axis=0)
    centers = 0.5 * (mins + maxs)
    radius = 0.5 * max(float(np.max(maxs - mins)), 1.0e-12)
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Geometry inlet/outlet regions")
    ax.legend(loc="upper right")
    ax.view_init(elev=22, azim=-55)
    fig.tight_layout()
    fig.savefig(outfn, dpi=220)
    plt.close(fig)


def save_plot_scatter_3d(points, values, outfn, title, colorbar_label, cmap="turbo", max_points=250000):
    finite = np.isfinite(points).all(axis=1) & np.isfinite(values)
    points = np.asarray(points[finite], dtype=np.float32)
    values = np.asarray(values[finite], dtype=np.float32)
    if points.shape[0] > int(max_points):
        rng = np.random.default_rng(1234)
        idx = rng.choice(points.shape[0], size=int(max_points), replace=False)
        points = points[idx]
        values = values[idx]
    vmin, vmax = np.percentile(values, [1, 99])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = None, None

    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=values,
        cmap=cmap,
        s=1.0,
        linewidths=0,
        alpha=0.8,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(title)
    ax.set_box_aspect(np.maximum(np.ptp(points, axis=0), 1.0e-8))
    ax.view_init(elev=22, azim=-55)
    cbar = fig.colorbar(scatter, ax=ax, pad=0.08, shrink=0.72)
    cbar.set_label(colorbar_label)
    fig.tight_layout()
    fig.savefig(outfn, dpi=220)
    plt.close(fig)


def low_x_y_split_masks(xs, ys):
    xmin = xs.min()
    x_span = max(float(xs.max() - xmin), 1.0e-12)
    best = None
    for frac in [0.02, 0.05, 0.10, 0.15, 0.25]:
        band = frac * x_span
        low_x_mask = xs <= (xmin + band)
        if not np.any(low_x_mask):
            continue
        y_mid = float(np.median(ys[low_x_mask]))
        inlet_mask = low_x_mask & (ys < y_mid)
        outlet_mask = low_x_mask & (ys >= y_mid)
        best = (inlet_mask, outlet_mask, band, y_mid, frac)
        if np.any(inlet_mask) and np.any(outlet_mask):
            return best
    return best


def plot_internal_starccm_npz(fname, folder, rho, max_plot_points):
    with np.load(fname, allow_pickle=False) as data:
        if "data" not in data.files:
            raise KeyError(f"{fname} does not contain the expected 'data' table. Keys: {data.files}")
        table = np.asarray(data["data"])
    if table.ndim != 2 or table.shape[1] < 13:
        raise ValueError(f"Expected an N x 13 internal STAR-CCM table, got {table.shape}")

    xyz = table[:, [10, 11, 12]].astype(np.float32, copy=False)
    static_pressure = table[:, 3].astype(np.float64, copy=False)
    exported_total_pressure = table[:, 0].astype(np.float64, copy=False)
    velocity = table[:, [7, 8, 9]].astype(np.float64, copy=False)
    speed = np.linalg.norm(velocity, axis=1)
    computed_total_pressure = static_pressure + 0.5 * float(rho) * speed * speed
    total_pressure = exported_total_pressure if np.isfinite(exported_total_pressure).all() else computed_total_pressure

    base = os.path.splitext(os.path.basename(fname))[0]
    outputs = {
        "static_pressure": os.path.join(folder, f"{base}_static_pressure_3d.png"),
        "total_pressure": os.path.join(folder, f"{base}_total_pressure_3d.png"),
        "speed": os.path.join(folder, f"{base}_speed_3d.png"),
    }
    save_plot_scatter_3d(
        xyz, static_pressure, outputs["static_pressure"], "STAR-CCM Static Pressure", "Static pressure (Pa)", max_points=max_plot_points
    )
    save_plot_scatter_3d(
        xyz, total_pressure, outputs["total_pressure"], "STAR-CCM Total Pressure", "Total pressure (Pa)", max_points=max_plot_points
    )
    save_plot_scatter_3d(xyz, speed, outputs["speed"], "STAR-CCM Speed", "Speed (m/s)", cmap="magma", max_points=max_plot_points)

    split = low_x_y_split_masks(xyz[:, 0], xyz[:, 1])
    if split is None:
        raise RuntimeError("Could not identify inlet/outlet regions from the low-x geometry ports.")
    inlet_mask, outlet_mask, inlet_band, y_mid, frac = split
    summary = {
        "source": fname,
        "selection": f"x <= x_min + {frac:.6g}*x_span, split at y={y_mid:.12g}",
        "inlet_points": int(np.count_nonzero(inlet_mask)),
        "outlet_points": int(np.count_nonzero(outlet_mask)),
        "static_pressure_inlet_pa": nanmean_or_nan(static_pressure[inlet_mask]),
        "static_pressure_outlet_pa": nanmean_or_nan(static_pressure[outlet_mask]),
        "total_pressure_inlet_pa": nanmean_or_nan(total_pressure[inlet_mask]),
        "total_pressure_outlet_pa": nanmean_or_nan(total_pressure[outlet_mask]),
    }
    summary["static_pressure_drop_pa"] = summary["static_pressure_inlet_pa"] - summary["static_pressure_outlet_pa"]
    summary["total_pressure_drop_pa"] = summary["total_pressure_inlet_pa"] - summary["total_pressure_outlet_pa"]
    summary["speed_inlet_mean_mps"] = nanmean_or_nan(speed[inlet_mask])
    summary["speed_outlet_mean_mps"] = nanmean_or_nan(speed[outlet_mask])

    csv_path = os.path.join(folder, f"{base}_pressure_drop_summary.csv")
    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    txt_path = os.path.join(folder, f"{base}_pressure_drop_summary.txt")
    with open(txt_path, "w") as file:
        for key, value in summary.items():
            file.write(f"{key}: {value}\n")
    print(f"Saved 3D plots: {outputs}")
    print(f"Saved pressure-drop reports: {csv_path}, {txt_path}")
    print(
        f"Static pressure drop: {summary['static_pressure_drop_pa']:.6g} Pa; "
        f"total pressure drop: {summary['total_pressure_drop_pa']:.6g} Pa"
    )


def find_inlet_outlet_csvs(folder):
    inlet_csv = None
    outlet_csv = None
    csv_files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    for c in csv_files:
        base = os.path.basename(c).lower()
        if base.endswith("_i.csv"):
            inlet_csv = c
        elif base.endswith("_o.csv"):
            outlet_csv = c
    return inlet_csv, outlet_csv


def read_csv_pressure(fname, invalid_abs=DEFAULT_INVALID_ABS):
    _, arrays = read_csv_arrays(fname)
    p_arr, p_name, _ = total_pressure_from_arrays(arrays, rho_default=1076.0, invalid_abs=invalid_abs)
    return p_arr, p_name


def boundary_total_pressure_summary(fname, rho_default, invalid_abs=DEFAULT_INVALID_ABS):
    _, arrays = read_csv_arrays(fname)
    p_total, p_field, pressure_method = total_pressure_from_arrays(arrays, rho_default, invalid_abs)
    weights, weight_field, averaging_method = boundary_weights_from_arrays(arrays, rho_default, invalid_abs)
    finite_pressure = np.isfinite(p_total)
    return {
        "file": fname,
        "pressure_field": p_field,
        "pressure_method": pressure_method,
        "averaging_method": averaging_method,
        "weight_field": weight_field,
        "count": int(p_total.size),
        "valid_pressure_count": int(np.sum(finite_pressure)),
        "mean": weighted_average(p_total, weights),
        "median": nanmedian_or_nan(p_total),
        "arithmetic_mean": nanmean_or_nan(p_total),
    }


def save_plot_slice(mesh, scalar_name, outfn, cmap="viridis", show_scalar_bar=True):
    try:
        if hasattr(mesh, "n_cells") and mesh.n_cells == 0:
            raise RuntimeError("No mesh cells available, use scatter fallback")
        s = mesh.slice(normal=(1, 0, 0), origin=mesh.center)
        if s.n_points > 0:
            p = pv.Plotter(off_screen=True)
            p.add_mesh(s, scalars=scalar_name, cmap=cmap, show_scalar_bar=show_scalar_bar)
            p.camera_position = 'xy'
            p.show(screenshot=outfn)
            p.close()
            return
    except Exception:
        pass
    # fallback for point-cloud data or failed slicing
    points = mesh.points
    values = mesh.point_data[scalar_name]
    save_plot_scatter(points, values, outfn, cmap=cmap, show_colorbar=show_scalar_bar)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?",
                        default="/dev/shm/research/data/data/starccm-results/from_jai/CASE1",
                        help="Folder with STAR-CCM result file(s), or a direct CSV/mesh file path")
    parser.add_argument("--use_stl", type=str, default=None,
                        help="Optional path to STL file to define inlet/outlet surfaces")
    parser.add_argument("--x_tol", type=float, default=0.015,
                        help="X tolerance for inlet region (default 0.015)")
    parser.add_argument("--rho", type=float, default=1076.0,
                        help="Density used when total pressure or mass flux must be computed from static pressure/velocity (kg/m^3)")
    parser.add_argument("--invalid_abs", type=float, default=DEFAULT_INVALID_ABS,
                        help="Treat values with absolute magnitude above this threshold as invalid STAR sentinel values.")
    parser.add_argument("--plot_type", choices=["all", "in-out"], default="all",
                        help="Use 'in-out' to save only inlet/outlet 3D plot and pressure-drop TXT summary.")
    parser.add_argument("--max_plot_points", type=int, default=250000,
                        help="Maximum points rendered in each 3D scatter PNG.")
    args = parser.parse_args()

    input_path = os.path.abspath(args.folder)
    if not os.path.isdir(input_path) and not os.path.isfile(input_path):
        print(f"Input path not found: {input_path}")
        sys.exit(1)

    fname = pick_file(input_path)
    folder = os.path.dirname(fname) if os.path.isfile(input_path) else input_path
    print(f"Using file: {fname}")
    if fname.lower().endswith(".npz"):
        plot_internal_starccm_npz(fname, folder, float(args.rho), int(args.max_plot_points))
        return
    if fname.lower().endswith(".csv"):
        mesh = read_csv_point_cloud(fname)
    else:
        mesh = pv.read(fname)
        mesh = ensure_point_data(mesh)

    # detect pressure field; prefer total pressure because pressure-drop reports
    # should compare total pressure at inlet/outlet.
    p_candidates = [
        "Total Pressure (Pa)", "TotalPressure", "total_pressure", "Total Pressure",
        "Pressure", "pressure", "p", "P", "Pressure (Pa)", "Static Pressure (Pa)", "Absolute Pressure (Pa)"
    ]
    pressure_name = find_field(mesh, p_candidates)
    if pressure_name is None and hasattr(mesh, "cell_data") and mesh.cell_data:
        mesh = mesh.cell_data_to_point_data()
        pressure_name = find_field(mesh, p_candidates)

    if pressure_name is None:
        print("No pressure field found (tried common names). Exiting.")
        sys.exit(1)

    # detect velocity field or components
    vel_vector_candidates = ["U", "Velocity", "velocity", "VEL", "vel",
                             "Velocity: Magnitude (m/s)"]
    vel_name = find_field(mesh, vel_vector_candidates)

    u_name = find_field(mesh, [
        "u", "U_x", "Ux", "Velocity[i] (m/s)", "Velocity in Coordinate System 1[i] (m/s)"
    ])
    v_name = find_field(mesh, [
        "v", "U_y", "Uy", "Velocity[j] (m/s)", "Velocity in Coordinate System 1[j] (m/s)"
    ])
    w_name = find_field(mesh, [
        "w", "U_z", "Uz", "Velocity[k] (m/s)", "Velocity in Coordinate System 1[k] (m/s)"
    ])

    if u_name and v_name and w_name:
        u = clean_invalid_values(mesh.point_data[u_name], args.invalid_abs)
        v = clean_invalid_values(mesh.point_data[v_name], args.invalid_abs)
        w = clean_invalid_values(mesh.point_data[w_name], args.invalid_abs)
    elif vel_name is not None:
        vel = clean_invalid_values(mesh.point_data[vel_name], args.invalid_abs)
        if vel.ndim == 2 and vel.shape[1] >= 3:
            u = vel[:, 0]
            v = vel[:, 1]
            w = vel[:, 2]
        else:
            u = vel
            v = np.zeros_like(u)
            w = np.zeros_like(u)
    else:
        # try to infer from single 'Velocity' scalar fields or exit
        print("No vector velocity found; looking for component arrays failed.")
        u = v = w = None

    # compute speed
    if u is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            speed = clean_invalid_values(np.sqrt(u * u + v * v + w * w), args.invalid_abs)
        mesh.point_data["speed"] = speed
        mesh.point_data["u"] = u
        mesh.point_data["v"] = v
        mesh.point_data["w"] = w
        if "total" not in pressure_name.lower():
            pressure_arr = clean_invalid_values(mesh.point_data[pressure_name], args.invalid_abs)
            with np.errstate(over="ignore", invalid="ignore"):
                total_pressure = pressure_arr + 0.5 * float(args.rho) * speed * speed
            mesh.point_data["computed_total_pressure"] = clean_invalid_values(total_pressure, args.invalid_abs)
    else:
        # if no velocity, skip speed
        pass

    # write plots
    base = os.path.splitext(os.path.basename(fname))[0]

    plot_pressure_name = pressure_name
    if "computed_total_pressure" in mesh.point_data:
        plot_pressure_name = "computed_total_pressure"
    else:
        mesh.point_data[plot_pressure_name] = clean_invalid_values(mesh.point_data[plot_pressure_name], args.invalid_abs)
    if args.plot_type == "all":
        out_pp = os.path.join(folder, f"{base}_total_pressure.png")
        print(f"Saving total pressure plot -> {out_pp}")
        save_plot_slice(mesh, plot_pressure_name, out_pp, cmap="viridis")

        if u is not None:
            for comp in ["u", "v", "w"]:
                outfn = os.path.join(folder, f"{base}_{comp}.png")
                print(f"Saving {comp} plot -> {outfn}")
                save_plot_slice(mesh, comp, outfn, cmap="coolwarm")

            out_speed = os.path.join(folder, f"{base}_speed.png")
            print(f"Saving speed plot -> {out_speed}")
            save_plot_slice(mesh, "speed", out_speed, cmap="magma")
    else:
        print("plot_type=in-out: skipping field/slice plots")

    # compute average pressure near inlet/outlet along x-direction
    pts = mesh.points
    if pts is None or len(pts) == 0:
        print("No points found in mesh. Exiting.")
        sys.exit(1)

    xs = pts[:, 0]
    ys = pts[:, 1]
    zs = pts[:, 2]
    
    p_arr = None
    if plot_pressure_name in mesh.point_data:
        p_arr = mesh.point_data[plot_pressure_name]
    else:
        print("Pressure not found in point arrays after conversion. Exiting.")
        sys.exit(1)

    boundary_inlet_csv, boundary_outlet_csv = find_inlet_outlet_csvs(folder)
    boundary_summary = None
    if boundary_inlet_csv and boundary_outlet_csv:
        try:
            inlet_summary = boundary_total_pressure_summary(boundary_inlet_csv, float(args.rho), args.invalid_abs)
            outlet_summary = boundary_total_pressure_summary(boundary_outlet_csv, float(args.rho), args.invalid_abs)
            boundary_summary = {
                "inlet_csv": boundary_inlet_csv,
                "outlet_csv": boundary_outlet_csv,
                "pressure_field": inlet_summary["pressure_field"],
                "outlet_pressure_field": outlet_summary["pressure_field"],
                "pressure_method": inlet_summary["pressure_method"],
                "outlet_pressure_method": outlet_summary["pressure_method"],
                "averaging_method": inlet_summary["averaging_method"],
                "outlet_averaging_method": outlet_summary["averaging_method"],
                "weight_field": inlet_summary["weight_field"],
                "outlet_weight_field": outlet_summary["weight_field"],
                "inlet_mean": inlet_summary["mean"],
                "outlet_mean": outlet_summary["mean"],
                "inlet_median": inlet_summary["median"],
                "outlet_median": outlet_summary["median"],
                "inlet_arithmetic_mean": inlet_summary["arithmetic_mean"],
                "outlet_arithmetic_mean": outlet_summary["arithmetic_mean"],
                "drop_mean": inlet_summary["mean"] - outlet_summary["mean"],
                "drop_median": inlet_summary["median"] - outlet_summary["median"],
                "inlet_count": inlet_summary["count"],
                "outlet_count": outlet_summary["count"],
                "inlet_valid_pressure_count": inlet_summary["valid_pressure_count"],
                "outlet_valid_pressure_count": outlet_summary["valid_pressure_count"],
            }
            print(f"Using separate inlet/outlet CSV boundaries: {boundary_inlet_csv}, {boundary_outlet_csv}")
        except ValueError as exc:
            print(f"Could not compute pressure from boundary CSVs: {exc}")
            boundary_summary = None
    else:
        print("No separate inlet/outlet boundary CSV files found; using mesh region selection.")

    # Try to use STL bounds if available
    inlet_bounds, outlet_bounds = None, None
    if args.use_stl:
        stl_path = args.use_stl if os.path.isabs(args.use_stl) else os.path.join(folder, args.use_stl)
        if os.path.exists(stl_path):
            inlet_bounds, outlet_bounds = read_stl_bounds(stl_path)
            if inlet_bounds and outlet_bounds:
                print(f"Using inlet/outlet bounds from {stl_path}")

    if inlet_bounds and outlet_bounds:
        inlet_mask = (xs >= inlet_bounds['x_min'] - args.x_tol) & (xs <= inlet_bounds['x_max'] + args.x_tol) & \
                     (ys >= inlet_bounds['y_min']) & (ys <= inlet_bounds['y_max']) & \
                     (zs >= inlet_bounds['z_min']) & (zs <= inlet_bounds['z_max'])

        outlet_mask = (xs >= outlet_bounds['x_min'] - 0.01) & (xs <= outlet_bounds['x_max'] + 0.01) & \
                      (ys >= outlet_bounds['y_min']) & (ys <= outlet_bounds['y_max']) & \
                      (zs >= outlet_bounds['z_min']) & (zs <= outlet_bounds['z_max'])

        inlet_label = f"x: [{inlet_bounds['x_min']:.4f}, {inlet_bounds['x_max']:.4f}], y: [{inlet_bounds['y_min']:.4f}, {inlet_bounds['y_max']:.4f}], z: [{inlet_bounds['z_min']:.4f}, {inlet_bounds['z_max']:.4f}]"
        outlet_label = f"x: [{outlet_bounds['x_min']:.4f}, {outlet_bounds['x_max']:.4f}], y: [{outlet_bounds['y_min']:.4f}, {outlet_bounds['y_max']:.4f}], z: [{outlet_bounds['z_min']:.4f}, {outlet_bounds['z_max']:.4f}]"
    else:
        split = low_x_y_split_masks(xs, ys)
        if split is None:
            inlet_mask = np.zeros_like(xs, dtype=bool)
            outlet_mask = np.zeros_like(xs, dtype=bool)
            inlet_band = np.nan
            y_mid = np.nan
            frac = np.nan
        else:
            inlet_mask, outlet_mask, inlet_band, y_mid, frac = split
        xmin = xs.min()

        inlet_label = f"x <= {xmin + inlet_band:.6g}, y < {y_mid:.6g} (low-y left port, x_fraction={frac:.3g})"
        outlet_label = f"x <= {xmin + inlet_band:.6g}, y >= {y_mid:.6g} (high-y left port, x_fraction={frac:.3g})"

        if not np.any(inlet_mask) or not np.any(outlet_mask):
            print("Low-x/y-split port selection found an empty region; falling back to old x-end slabs.")
            xmax = xs.max()
            dx = xmax - xmin
            inlet_band = 0.05 * dx
            outlet_band = 0.05 * dx
            inlet_mask = xs <= (xmin + inlet_band)
            outlet_mask = xs >= (xmax - outlet_band)
            inlet_label = f"x <= {xmin + inlet_band:.6g}"
            outlet_label = f"x >= {xmax - outlet_band:.6g}"
    
    inlet_count = np.sum(inlet_mask)
    outlet_count = np.sum(outlet_mask)
    inlet_valid_pressure_count = int(np.sum(np.isfinite(p_arr[inlet_mask]))) if inlet_count > 0 else 0
    outlet_valid_pressure_count = int(np.sum(np.isfinite(p_arr[outlet_mask]))) if outlet_count > 0 else 0
    
    p_in = nanmean_or_nan(p_arr[inlet_mask]) if inlet_count > 0 else np.nan
    p_out = nanmean_or_nan(p_arr[outlet_mask]) if outlet_count > 0 else np.nan
    drop = p_in - p_out

    geom_plot = os.path.join(folder, f"{base}_geometry_inlet_outlet_3d.png")
    print(f"Saving inlet/outlet geometry plot -> {geom_plot}")
    save_inlet_outlet_geometry_plot(pts, inlet_mask, outlet_mask, geom_plot)

    txtfn = os.path.join(folder, f"{base}_pressure_inlet_outlet.txt")
    with open(txtfn, "w") as f:
        f.write(f"file: {fname}\n")
        f.write(f"pressure_field: {plot_pressure_name}\n")
        f.write(f"source_pressure_field: {pressure_name}\n")
        f.write(f"invalid_abs_threshold: {args.invalid_abs:.12g}\n")
        f.write("region_pressure_method: point_average_total_pressure\n")
        f.write(f"\ninlet region:\n")
        f.write(f"  {inlet_label}\n")
        f.write(f"  points_in_region: {inlet_count}\n")
        f.write(f"  valid_pressure_points: {inlet_valid_pressure_count}\n")
        f.write(f"  average_total_pressure_inlet: {p_in:.12g}\n")
        f.write(f"  pressure_bar: {p_in/100000:.6f}\n")
        f.write(f"\noutlet region:\n")
        f.write(f"  {outlet_label}\n")
        f.write(f"  points_in_region: {outlet_count}\n")
        f.write(f"  valid_pressure_points: {outlet_valid_pressure_count}\n")
        f.write(f"  average_total_pressure_outlet: {p_out:.12g}\n")
        f.write(f"  pressure_bar: {p_out/100000:.6f}\n")
        f.write(f"\npressure_drop (inlet - outlet): {drop:.12g}\n")
        f.write(f"pressure_drop_bar: {drop/100000:.6f}\n")
        if inlet_valid_pressure_count == 0 or outlet_valid_pressure_count == 0:
            f.write("\nwarning: no valid pressure values were found in at least one port region after filtering invalid STAR sentinel values.\n")

        if boundary_summary:
            f.write("\nboundary CSV pressure summary:\n")
            f.write(f"  inlet_csv: {boundary_summary['inlet_csv']}\n")
            f.write(f"  outlet_csv: {boundary_summary['outlet_csv']}\n")
            f.write(f"  inlet_pressure_field: {boundary_summary['pressure_field']}\n")
            f.write(f"  outlet_pressure_field: {boundary_summary['outlet_pressure_field']}\n")
            f.write(f"  inlet_pressure_method: {boundary_summary['pressure_method']}\n")
            f.write(f"  outlet_pressure_method: {boundary_summary['outlet_pressure_method']}\n")
            f.write(f"  inlet_averaging_method: {boundary_summary['averaging_method']}\n")
            f.write(f"  outlet_averaging_method: {boundary_summary['outlet_averaging_method']}\n")
            f.write(f"  inlet_weight_field: {boundary_summary['weight_field']}\n")
            f.write(f"  outlet_weight_field: {boundary_summary['outlet_weight_field']}\n")
            f.write(f"  inlet_count: {boundary_summary['inlet_count']}\n")
            f.write(f"  outlet_count: {boundary_summary['outlet_count']}\n")
            f.write(f"  inlet_valid_pressure_count: {boundary_summary['inlet_valid_pressure_count']}\n")
            f.write(f"  outlet_valid_pressure_count: {boundary_summary['outlet_valid_pressure_count']}\n")
            f.write(f"  inlet_average_total_pressure: {boundary_summary['inlet_mean']:.12g}\n")
            f.write(f"  outlet_average_total_pressure: {boundary_summary['outlet_mean']:.12g}\n")
            f.write(f"  inlet_arithmetic_mean_total_pressure: {boundary_summary['inlet_arithmetic_mean']:.12g}\n")
            f.write(f"  outlet_arithmetic_mean_total_pressure: {boundary_summary['outlet_arithmetic_mean']:.12g}\n")
            f.write(f"  inlet_median_pressure: {boundary_summary['inlet_median']:.12g}\n")
            f.write(f"  outlet_median_pressure: {boundary_summary['outlet_median']:.12g}\n")
            f.write(f"  pressure_drop_average_total_pressure: {boundary_summary['drop_mean']:.12g}\n")
            f.write(f"  pressure_drop_average_total_pressure_bar: {boundary_summary['drop_mean']/100000:.6f}\n")
            f.write(f"  pressure_drop_median: {boundary_summary['drop_median']:.12g}\n")
            f.write(f"  pressure_drop_median_bar: {boundary_summary['drop_median']/100000:.6f}\n")

    print(f"Wrote summary -> {txtfn}")


if __name__ == "__main__":
    main()
