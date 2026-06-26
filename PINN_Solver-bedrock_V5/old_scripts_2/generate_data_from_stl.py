#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import trimesh


def load_mesh(path: str) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Could not load a trimesh from {path}")
    return mesh


def normalize_points_01(xyz: np.ndarray, mins: np.ndarray, ranges: np.ndarray) -> np.ndarray:
    return (xyz - mins[None, :]) / ranges[None, :]


def compute_normalization(mesh: trimesh.Trimesh, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    extents = bbox_max - bbox_min
    if mode == "axis":
        mins = bbox_min
        maxs = bbox_max
        ranges = extents
    elif mode == "isotropic":
        center = 0.5 * (bbox_min + bbox_max)
        scale = float(np.max(extents))
        mins = center - 0.5 * scale
        maxs = center + 0.5 * scale
        ranges = np.full(3, scale, dtype=np.float64)
    else:
        raise ValueError("--normalization must be either 'axis' or 'isotropic'")
    ranges = np.maximum(ranges, 1.0e-12)
    return mins.astype(np.float32), maxs.astype(np.float32), ranges.astype(np.float32)


def sample_surface_points(mesh: trimesh.Trimesh, n: int, seed: int = 0) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32)

    del seed

    # Triangle-local barycentric grids create several edge/corner points per
    # face, so use a coarser target spacing than the ideal area estimate.
    spacing = float((mesh.area / n) ** 0.5) * 3.35
    if not np.isfinite(spacing) or spacing <= 0.0:
        return np.zeros((0, 3), dtype=np.float32)

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    collected = []

    for tri in faces:
        v0, v1, v2 = vertices[tri]
        edges = np.array([
            np.linalg.norm(v1 - v0),
            np.linalg.norm(v2 - v1),
            np.linalg.norm(v0 - v2),
        ])
        max_edge = float(np.max(edges))
        if max_edge <= 0.0:
            continue

        divisions = max(1, int(np.ceil(max_edge / spacing)))
        for i in range(divisions + 1):
            for j in range(divisions + 1 - i):
                a = i / divisions
                b = j / divisions
                c = 1.0 - a - b
                collected.append(a * v0 + b * v1 + c * v2)

    if not collected:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(collected, dtype=np.float32)


def _sample_uniform_inside(
    mesh: trimesh.Trimesh,
    n: int,
    rng: np.random.Generator,
    chunk_size: int,
    max_attempts: int = 200,
) -> np.ndarray:
    bounds = mesh.bounds.astype(np.float32)
    mins = bounds[0]
    maxs = bounds[1]
    collected = []
    remaining = int(n)
    attempts = 0

    while remaining > 0 and attempts < max_attempts:
        # Increase candidate count when acceptance is low, but keep memory bounded.
        candidate_n = min(max(int(remaining * 8), 4096), int(chunk_size))
        candidates = rng.uniform(mins, maxs, size=(candidate_n, 3)).astype(np.float32)
        inside = mesh.contains(candidates)
        if inside.dtype != bool:
            inside = np.asarray(inside, dtype=bool)
        accepted = candidates[inside]
        if accepted.shape[0] > 0:
            take = min(remaining, accepted.shape[0])
            collected.append(accepted[:take])
            remaining -= take
        attempts += 1

    if not collected:
        return np.zeros((0, 3), dtype=np.float32)
    return np.vstack(collected).astype(np.float32)


def _sample_inside_z_band(
    mesh: trimesh.Trimesh,
    n: int,
    rng: np.random.Generator,
    chunk_size: int,
    z_min: float,
    z_max: float,
    max_attempts: int = 200,
) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32)

    bounds = mesh.bounds.astype(np.float32)
    mins = bounds[0].copy()
    maxs = bounds[1].copy()
    mins[2] = max(float(z_min), float(bounds[0, 2]))
    maxs[2] = min(float(z_max), float(bounds[1, 2]))
    if mins[2] >= maxs[2]:
        return np.zeros((0, 3), dtype=np.float32)

    collected = []
    remaining = int(n)
    attempts = 0
    while remaining > 0 and attempts < max_attempts:
        candidate_n = min(max(int(remaining * 16), 4096), int(chunk_size))
        candidates = rng.uniform(mins, maxs, size=(candidate_n, 3)).astype(np.float32)
        inside = mesh.contains(candidates)
        if inside.dtype != bool:
            inside = np.asarray(inside, dtype=bool)
        accepted = candidates[inside]
        if accepted.shape[0] > 0:
            take = min(remaining, accepted.shape[0])
            collected.append(accepted[:take])
            remaining -= take
        attempts += 1

    if not collected:
        return np.zeros((0, 3), dtype=np.float32)
    return np.vstack(collected).astype(np.float32)


def _sample_surface_on_faces(mesh: trimesh.Trimesh, face_ids: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0 or face_ids.size == 0:
        return np.zeros((0, 3), dtype=np.float32)

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)[face_ids]
    tri = vertices[faces]
    areas = np.asarray(mesh.area_faces, dtype=np.float64)[face_ids]
    area_sum = float(np.sum(areas))
    if not np.isfinite(area_sum) or area_sum <= 0.0:
        return np.zeros((0, 3), dtype=np.float32)

    chosen = rng.choice(face_ids.size, size=n, replace=True, p=areas / area_sum)
    selected = tri[chosen]
    r1 = rng.random(n)
    r2 = rng.random(n)
    sqrt_r1 = np.sqrt(r1)
    a = 1.0 - sqrt_r1
    b = sqrt_r1 * (1.0 - r2)
    c = sqrt_r1 * r2
    pts = (
        selected[:, 0, :] * a[:, None]
        + selected[:, 1, :] * b[:, None]
        + selected[:, 2, :] * c[:, None]
    )
    return pts.astype(np.float32)


def detect_z_step_faces(mesh: trimesh.Trimesh, normal_z_threshold: float) -> np.ndarray:
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    if normals.size == 0:
        return np.zeros((0,), dtype=np.int64)
    # Vertical or near-vertical faces mark z terraces/risers in this shallow pipe.
    mask = (np.abs(normals[:, 2]) <= float(normal_z_threshold)) & (areas > 0.0)
    return np.flatnonzero(mask).astype(np.int64)


def detect_z_step_edges(mesh: trimesh.Trimesh, min_dz: float) -> np.ndarray:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    edges = np.asarray(mesh.edges_unique, dtype=np.int64)
    if edges.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    dz = np.abs(vertices[edges[:, 0], 2] - vertices[edges[:, 1], 2])
    return edges[dz >= float(min_dz)].astype(np.int64)


def _sample_points_on_edges(edges: np.ndarray, vertices: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0 or edges.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    v0 = vertices[edges[:, 0]]
    v1 = vertices[edges[:, 1]]
    lengths = np.linalg.norm(v1 - v0, axis=1)
    length_sum = float(np.sum(lengths))
    if not np.isfinite(length_sum) or length_sum <= 0.0:
        return np.zeros((0, 3), dtype=np.float32)
    chosen = rng.choice(edges.shape[0], size=n, replace=True, p=lengths / length_sum)
    t = rng.random(n)[:, None]
    pts = v0[chosen] * (1.0 - t) + v1[chosen] * t
    return pts.astype(np.float32)


def sample_step_focus_interior(
    mesh: trimesh.Trimesh,
    n: int,
    rng: np.random.Generator,
    chunk_size: int,
    normal_z_threshold: float,
    band: float,
    max_attempts: int = 200,
) -> tuple[np.ndarray, int, int]:
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32), 0, 0

    step_faces = detect_z_step_faces(mesh, normal_z_threshold)
    z_extent = float(mesh.bounds[1, 2] - mesh.bounds[0, 2])
    step_edges = detect_z_step_edges(mesh, min_dz=max(0.05 * z_extent, 1.0e-7))
    if step_faces.size == 0 and step_edges.size == 0:
        return np.zeros((0, 3), dtype=np.float32), 0, 0

    collected = []
    remaining = int(n)
    attempts = 0
    band = max(float(band), 1.0e-9)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    while remaining > 0 and attempts < max_attempts:
        candidate_n = min(max(int(remaining * 20), 4096), int(chunk_size))
        face_n = candidate_n // 2 if step_edges.size > 0 and step_faces.size > 0 else candidate_n
        edge_n = candidate_n - face_n if step_edges.size > 0 else 0
        face_surface = _sample_surface_on_faces(mesh, step_faces, face_n, rng)
        edge_surface = _sample_points_on_edges(step_edges, vertices, edge_n, rng)
        surfaces = [pts for pts in (face_surface, edge_surface) if pts.shape[0] > 0]
        if not surfaces:
            break
        surface = np.vstack(surfaces).astype(np.float32)
        candidates = surface + rng.normal(loc=0.0, scale=0.5 * band, size=surface.shape).astype(np.float32)
        inside = mesh.contains(candidates)
        if inside.dtype != bool:
            inside = np.asarray(inside, dtype=bool)
        accepted = candidates[inside]
        if accepted.shape[0] > 0:
            take = min(remaining, accepted.shape[0])
            collected.append(accepted[:take])
            remaining -= take
        attempts += 1

    if not collected:
        return np.zeros((0, 3), dtype=np.float32), int(step_faces.size), int(step_edges.shape[0])
    return np.vstack(collected).astype(np.float32), int(step_faces.size), int(step_edges.shape[0])


def sample_interior_points(
    mesh: trimesh.Trimesh,
    n: int,
    seed: int = 0,
    chunk_size: int = 200000,
    step_focus_fraction: float = 0.25,
    step_normal_z_threshold: float = 0.25,
    step_band: float | None = None,
    elevated_focus_fraction: float = 0.15,
    elevated_z_min: float | None = None,
    elevated_z_quantile: float = 0.75,
) -> tuple[np.ndarray, dict]:
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32), {}

    if not mesh.is_watertight:
        raise RuntimeError(
            "Interior sampling requires a watertight mesh. "
            "Try merging duplicate vertices or repairing the STL before sampling."
        )

    bounds = mesh.bounds.astype(np.float32)
    extents = bounds[1] - bounds[0]
    rng = np.random.default_rng(seed)
    if step_band is None:
        step_band = max(float(extents[2]) * 2.0, float(np.max(extents)) * 0.003)

    step_fraction = float(np.clip(step_focus_fraction, 0.0, 0.9))
    elevated_fraction = float(np.clip(elevated_focus_fraction, 0.0, 0.9 - step_fraction))
    step_n = int(round(n * step_fraction))
    elevated_n = int(round(n * elevated_fraction))
    uniform_n = int(n - step_n - elevated_n)

    z_quantile = float(np.clip(elevated_z_quantile, 0.0, 1.0))
    z_threshold = (
        float(elevated_z_min)
        if elevated_z_min is not None
        else float(bounds[0, 2] + z_quantile * (bounds[1, 2] - bounds[0, 2]))
    )
    elevated_pts = _sample_inside_z_band(
        mesh,
        elevated_n,
        rng,
        chunk_size=chunk_size,
        z_min=z_threshold,
        z_max=float(bounds[1, 2]),
    )
    if elevated_pts.shape[0] < elevated_n:
        uniform_n += elevated_n - elevated_pts.shape[0]

    step_pts, step_face_count, step_edge_count = sample_step_focus_interior(
        mesh,
        step_n,
        rng,
        chunk_size=chunk_size,
        normal_z_threshold=step_normal_z_threshold,
        band=step_band,
    )
    if step_pts.shape[0] < step_n:
        uniform_n += step_n - step_pts.shape[0]

    uniform_pts = _sample_uniform_inside(mesh, uniform_n, rng, chunk_size=chunk_size)
    parts = [pts for pts in (uniform_pts, step_pts, elevated_pts) if pts.shape[0] > 0]
    pts = np.vstack(parts) if parts else np.zeros((0, 3), dtype=np.float32)
    metadata = {
        "interior_sampling": "random_rejection",
        "step_focus_fraction": step_fraction,
        "step_requested": step_n,
        "step_accepted": int(step_pts.shape[0]),
        "step_face_count": step_face_count,
        "step_edge_count": step_edge_count,
        "step_normal_z_threshold": float(step_normal_z_threshold),
        "step_band": float(step_band),
        "elevated_focus_fraction": elevated_fraction,
        "elevated_requested": elevated_n,
        "elevated_accepted": int(elevated_pts.shape[0]),
        "elevated_z_min": float(z_threshold),
        "elevated_z_max": float(bounds[1, 2]),
        "elevated_z_quantile": z_quantile,
    }
    return pts.astype(np.float32), metadata


def unique_points(xyz: np.ndarray, target_n: int, round_decimals: int = 8, max_attempts: int = 5, sampler=None) -> np.ndarray:
    if xyz.shape[0] == 0:
        return xyz
    rounded = np.round(xyz, decimals=round_decimals)
    unique = np.unique(rounded, axis=0)
    if unique.shape[0] >= target_n:
        return unique.astype(np.float32)
    if sampler is None:
        return unique.astype(np.float32)

    attempts = 1
    while unique.shape[0] < target_n and attempts < max_attempts:
        extra = sampler(target_n)
        rounded_extra = np.round(extra, decimals=round_decimals)
        unique = np.unique(np.vstack([rounded, rounded_extra]), axis=0)
        if unique.shape[0] >= target_n:
            return unique.astype(np.float32)
        rounded = unique
        attempts += 1
    return unique.astype(np.float32)


def find_inlet_outlet(mesh: trimesh.Trimesh, x_band_ratio: float = 0.10, normal_x_threshold: float = 0.65, min_patch_faces: int = 10) -> dict:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    unique_verts, remapped_faces = weld_vertices(verts, faces, decimals=6)
    bbox_min = unique_verts.min(axis=0)
    bbox_max = unique_verts.max(axis=0)
    extents = bbox_max - bbox_min

    centroids = np.zeros((remapped_faces.shape[0], 3), dtype=np.float64)
    normals = np.zeros((remapped_faces.shape[0], 3), dtype=np.float64)
    areas = np.zeros((remapped_faces.shape[0],), dtype=np.float64)
    for i, tri in enumerate(remapped_faces):
        v0, v1, v2 = unique_verts[tri[0]], unique_verts[tri[1]], unique_verts[tri[2]]
        centroids[i] = (v0 + v1 + v2) / 3.0
        area, normal = triangle_area_and_normal(v0, v1, v2)
        normals[i] = normal
        areas[i] = area

    x_min = bbox_min[0]
    x_band = x_min + x_band_ratio * (bbox_max[0] - x_min)
    candidates = [i for i in range(remapped_faces.shape[0]) if centroids[i, 0] <= x_band and abs(normals[i, 0]) >= normal_x_threshold]

    adjacency = build_face_adjacency(remapped_faces)
    components = connected_components(candidates, adjacency)

    patches = []
    for comp in components:
        if len(comp) < min_patch_faces:
            continue
        comp = np.asarray(comp, dtype=np.int64)
        comp_areas = areas[comp]
        comp_centers = centroids[comp]
        comp_normals = normals[comp]
        weighted_center = np.sum(comp_centers * comp_areas[:, None], axis=0) / (np.sum(comp_areas) + 1e-12)
        weighted_normal = unit(np.sum(comp_normals * comp_areas[:, None], axis=0))
        patches.append({
            "id": int(len(patches)),
            "num_faces": int(len(comp)),
            "area": float(np.sum(comp_areas)),
            "center": weighted_center.tolist(),
            "normal": weighted_normal.tolist(),
        })

    if len(patches) < 2:
        raise RuntimeError("Could not detect two inlet/outlet patches on the left side of the mesh.")

    patches = sorted(patches, key=lambda p: p["center"][0])[:2]
    patches = sorted(patches, key=lambda p: p["center"][1])
    inlet, outlet = patches[0], patches[1]

    return {
        "bounds_min": bbox_min.tolist(),
        "bounds_max": bbox_max.tolist(),
        "extents": extents.tolist(),
        "inlet": inlet,
        "outlet": outlet,
    }


def unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v / (norm + 1e-12)


def triangle_area_and_normal(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> tuple[float, np.ndarray]:
    e1 = v1 - v0
    e2 = v2 - v0
    cross = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(cross)
    normal = unit(cross)
    return float(area), normal


def weld_vertices(vertices: np.ndarray, faces: np.ndarray, decimals: int = 6) -> tuple[np.ndarray, np.ndarray]:
    rounded = np.round(vertices, decimals=decimals)
    unique_map = {}
    new_vertices = []
    old_to_new = np.empty(len(vertices), dtype=np.int64)
    for idx, v in enumerate(rounded):
        key = tuple(v.tolist())
        if key not in unique_map:
            unique_map[key] = len(new_vertices)
            new_vertices.append(vertices[idx])
        old_to_new[idx] = unique_map[key]
    new_vertices = np.asarray(new_vertices, dtype=np.float64)
    new_faces = old_to_new[faces]
    return new_vertices, new_faces


def build_face_adjacency(faces: np.ndarray) -> dict:
    edge_to_faces = {}
    for fi, tri in enumerate(faces):
        for edge in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            e = tuple(sorted((int(edge[0]), int(edge[1]))))
            edge_to_faces.setdefault(e, []).append(fi)
    adj = {i: [] for i in range(len(faces))}
    for flist in edge_to_faces.values():
        if len(flist) == 2:
            a, b = flist
            adj[a].append(b)
            adj[b].append(a)
    return adj


def connected_components(face_ids: list[int], adjacency: dict) -> list[list[int]]:
    face_ids_set = set(face_ids)
    seen = set()
    components = []
    for fid in face_ids_set:
        if fid in seen:
            continue
        stack = [fid]
        comp = []
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            comp.append(cur)
            for nb in adjacency.get(cur, []):
                if nb in face_ids_set and nb not in seen:
                    stack.append(nb)
        components.append(comp)
    return components


def make_sphere(center: np.ndarray, radius: float, color: str, name: str) -> go.Mesh3d:
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=radius)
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


def make_arrow(center: np.ndarray, direction: np.ndarray, length: float, color: str, name: str) -> go.Scatter3d:
    direction = unit(direction)
    end = center + direction * length
    return go.Scatter3d(
        x=[center[0], end[0]],
        y=[center[1], end[1]],
        z=[center[2], end[2]],
        mode="lines+markers",
        line=dict(color=color, width=6),
        marker=dict(size=3, color=color),
        name=name,
    )


def make_sample_scatter(name: str, pts: np.ndarray, color: str, size: int = 3, max_points: int | None = None, seed: int = 0) -> go.Scatter3d:
    if max_points is not None and pts.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(pts.shape[0], size=max_points, replace=False)
        pts = pts[idx]
    return go.Scatter3d(
        x=pts[:, 0],
        y=pts[:, 1],
        z=pts[:, 2],
        mode="markers",
        marker=dict(size=size, color=color, opacity=0.7),
        name=name,
    )


def plot_html(mesh: trimesh.Trimesh, inlet: dict, outlet: dict, surface_pts: np.ndarray, inside_pts: np.ndarray, out_html: Path, seed: int = 0) -> None:
    del seed

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    bbox = mesh.bounds
    max_extent = float(np.max(bbox[1] - bbox[0]))
    sphere_radius = max_extent * 0.02
    arrow_length = max_extent * 0.08

    traces = [
        go.Mesh3d(
            x=verts[:, 0],
            y=verts[:, 1],
            z=verts[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            color="lightblue",
            opacity=0.35,
            name="mesh",
            flatshading=True,
        )
    ]

    if surface_pts.shape[0] > 0:
        traces.append(make_sample_scatter("surface_samples", surface_pts, "red", size=2, max_points=None))
    if inside_pts.shape[0] > 0:
        traces.append(make_sample_scatter("inside_samples", inside_pts, "green", size=2, max_points=None))

    inlet_center = np.asarray(inlet["center"], dtype=np.float32)
    outlet_center = np.asarray(outlet["center"], dtype=np.float32)
    inlet_normal = np.asarray(inlet["normal"], dtype=np.float32)
    outlet_normal = np.asarray(outlet["normal"], dtype=np.float32)

    traces.extend([
        make_sphere(inlet_center, sphere_radius, "red", "inlet"),
        make_sphere(outlet_center, sphere_radius, "orange", "outlet"),
        make_arrow(inlet_center, inlet_normal, arrow_length, "red", "inlet_normal"),
        make_arrow(outlet_center, outlet_normal, arrow_length, "orange", "outlet_normal"),
        go.Scatter3d(
            x=[inlet_center[0], outlet_center[0]],
            y=[inlet_center[1], outlet_center[1]],
            z=[inlet_center[2], outlet_center[2]],
            mode="markers+text",
            marker=dict(size=5, color=["red", "orange"]),
            text=["inlet", "outlet"],
            textposition="top center",
            name="ports",
        ),
    ])

    fig = go.Figure(data=traces)
    fig.update_layout(
        title="STL sample visualization with inlet/outlet",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html))


def build_output_paths(stl_path: Path, out_dir: Path) -> tuple[Path, Path, Path]:
    stem = stl_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    return (
        out_dir / f"{stem}_samples.npz",
        out_dir / f"{stem}_samples.json",
        out_dir / f"{stem}_samples.html",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate surface and interior samples from an STL, save raw and normalized points, and plot inlet/outlet.")
    parser.add_argument("--stl", required=True, help="Path to the input STL file.")
    parser.add_argument("--n-surface", type=int, default=100000, help="Number of surface samples to generate.")
    parser.add_argument("--n-inside", type=int, default=100000, help="Number of inside samples to generate.")
    parser.add_argument("--output-dir", default="./data/generated", help="Directory for output npz/json/html files.")
    parser.add_argument("--formats", choices=["both", "npz", "json"], default="both", help="Which output formats to save.")
    parser.add_argument("--no-html", action="store_true", help="Skip HTML output if set.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for sampling and plotting.")
    parser.add_argument("--surface-only", action="store_true", help="Generate only surface points.")
    parser.add_argument("--inside-only", action="store_true", help="Generate only interior points.")
    parser.add_argument(
        "--normalization",
        choices=["isotropic", "axis"],
        default="isotropic",
        help="Use one shared physical scale for xyz, or the older per-axis [0,1] scaling.",
    )
    parser.add_argument(
        "--interior-chunk-size",
        type=int,
        default=200000,
        help="Maximum candidate points per mesh.contains call during interior rejection sampling.",
    )
    parser.add_argument(
        "--step-focus-fraction",
        type=float,
        default=0.25,
        help="Fraction of interior samples to concentrate near vertical z-step faces.",
    )
    parser.add_argument(
        "--step-normal-z-threshold",
        type=float,
        default=0.25,
        help="Faces with abs(normal_z) below this are treated as z-step/vertical faces.",
    )
    parser.add_argument(
        "--step-band",
        type=float,
        default=None,
        help="Physical perturbation band for step-focused interior samples. Defaults to a mesh-size heuristic.",
    )
    parser.add_argument(
        "--elevated-focus-fraction",
        type=float,
        default=0.15,
        help="Fraction of interior samples to reserve for the high/elevated z band.",
    )
    parser.add_argument(
        "--elevated-z-min",
        type=float,
        default=None,
        help="Physical z lower bound for elevated interior sampling. Defaults to a fraction of the mesh z bounds.",
    )
    parser.add_argument(
        "--elevated-z-quantile",
        type=float,
        default=0.75,
        help="Fraction of the mesh z range used as the elevated z lower bound when --elevated-z-min is not set.",
    )
    args = parser.parse_args()

    stl_path = Path(args.stl).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    npz_path, json_path, html_path = build_output_paths(stl_path, output_dir)

    mesh = load_mesh(str(stl_path))
    mesh = mesh.copy()
    mesh.merge_vertices()

    if not mesh.is_watertight and args.n_inside > 0 and not args.surface_only:
        raise RuntimeError(
            "Mesh is not watertight after merging vertices. "
            "Interior sampling requires a watertight mesh."
        )

    normalization_min, normalization_max, normalization_range = compute_normalization(mesh, args.normalization)
    inlet_outlet = find_inlet_outlet(mesh)

    do_surface = not args.inside_only and args.n_surface > 0
    do_inside = not args.surface_only and args.n_inside > 0

    sampling_metadata = {}
    surface_raw = np.zeros((0, 3), dtype=np.float32)
    inside_raw = np.zeros((0, 3), dtype=np.float32)
    if do_surface:
        surface_raw = sample_surface_points(mesh, args.n_surface, seed=args.seed + 1)
        surface_raw = unique_points(
            surface_raw,
            args.n_surface,
        )
    if do_inside:
        inside_raw, sampling_metadata = sample_interior_points(
            mesh,
            args.n_inside,
            seed=args.seed + 2,
            chunk_size=args.interior_chunk_size,
            step_focus_fraction=args.step_focus_fraction,
            step_normal_z_threshold=args.step_normal_z_threshold,
            step_band=args.step_band,
            elevated_focus_fraction=args.elevated_focus_fraction,
            elevated_z_min=args.elevated_z_min,
            elevated_z_quantile=args.elevated_z_quantile,
        )
        inside_raw = unique_points(
            inside_raw,
            args.n_inside,
        )

    surface_norm = normalize_points_01(surface_raw, normalization_min, normalization_range)
    inside_norm = normalize_points_01(inside_raw, normalization_min, normalization_range)

    inlet_raw = np.asarray(inlet_outlet["inlet"]["center"], dtype=np.float32).reshape(1, 3)
    outlet_raw = np.asarray(inlet_outlet["outlet"]["center"], dtype=np.float32).reshape(1, 3)
    inlet_norm = normalize_points_01(inlet_raw, normalization_min, normalization_range)
    outlet_norm = normalize_points_01(outlet_raw, normalization_min, normalization_range)

    metadata = {
        "stl_path": str(stl_path),
        "bounds_min": normalization_min.tolist(),
        "bounds_max": normalization_max.tolist(),
        "bounds_range": normalization_range.tolist(),
        "mesh_bounds_min": np.asarray(mesh.bounds[0], dtype=np.float32).tolist(),
        "mesh_bounds_max": np.asarray(mesh.bounds[1], dtype=np.float32).tolist(),
        "mesh_bounds_range": np.asarray(mesh.bounds[1] - mesh.bounds[0], dtype=np.float32).tolist(),
        "extents": (normalization_max - normalization_min).tolist(),
        "normalization": args.normalization,
        "requested_n_surface": args.n_surface,
        "requested_n_inside": args.n_inside,
        "n_surface": surface_raw.shape[0],
        "n_inside": inside_raw.shape[0],
        "inside_z_unique_rounded_6": int(np.unique(np.round(inside_raw[:, 2], decimals=6)).shape[0]) if inside_raw.shape[0] else 0,
        "surface_z_unique_rounded_6": int(np.unique(np.round(surface_raw[:, 2], decimals=6)).shape[0]) if surface_raw.shape[0] else 0,
        "inside_z_min": float(np.min(inside_raw[:, 2])) if inside_raw.shape[0] else None,
        "inside_z_max": float(np.max(inside_raw[:, 2])) if inside_raw.shape[0] else None,
        "surface_z_min": float(np.min(surface_raw[:, 2])) if surface_raw.shape[0] else None,
        "surface_z_max": float(np.max(surface_raw[:, 2])) if surface_raw.shape[0] else None,
        "sampling": sampling_metadata,
        "inlet": {
            "raw_center": inlet_raw[0].tolist(),
            "norm_center": inlet_norm[0].tolist(),
            "normal": inlet_outlet["inlet"]["normal"],
        },
        "outlet": {
            "raw_center": outlet_raw[0].tolist(),
            "norm_center": outlet_norm[0].tolist(),
            "normal": inlet_outlet["outlet"]["normal"],
        },
        "save_formats": args.formats,
    }

    if args.formats in ("both", "npz"):
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_path,
            surface_raw=surface_raw.astype(np.float32),
            inside_raw=inside_raw.astype(np.float32),
            surface_norm=surface_norm.astype(np.float32),
            inside_norm=inside_norm.astype(np.float32),
            inlet_raw=inlet_raw.astype(np.float32),
            outlet_raw=outlet_raw.astype(np.float32),
            inlet_norm=inlet_norm.astype(np.float32),
            outlet_norm=outlet_norm.astype(np.float32),
            normalization_min=normalization_min,
            normalization_max=normalization_max,
            normalization_range=normalization_range,
        )
        print(f"Saved NPZ: {npz_path}")

    if args.formats in ("both", "json"):
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        print(f"Saved JSON: {json_path}")

    if not args.no_html:
        plot_html(mesh, inlet_outlet["inlet"], inlet_outlet["outlet"], surface_raw, inside_raw, html_path, seed=args.seed)
        print(f"Saved HTML: {html_path}")


if __name__ == "__main__":
    main()
