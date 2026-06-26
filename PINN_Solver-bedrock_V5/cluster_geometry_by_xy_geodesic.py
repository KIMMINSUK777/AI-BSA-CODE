#!/usr/bin/env python3
"""Cluster a thin maze-like 3D geometry by XY geodesic distance from inlet.

The mesh is plotted in 3D, but face-to-face geodesic edge weights are computed
from the XY-projected triangle centroids. Inlet/outlet are inferred as the two
left-side openings, with lower-y treated as inlet and higher-y as outlet.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict, deque
from heapq import heappop, heappush
from pathlib import Path

import numpy as np
import trimesh

try:
    import plotly.graph_objects as go
except Exception:
    go = None


AXES = {"x": 0, "y": 1, "z": 2}


def unit_vector(vec: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1.0e-12:
        return arr / norm
    if fallback is not None:
        return unit_vector(fallback)
    out = np.zeros_like(arr)
    out[0] = 1.0
    return out


def load_step_as_mesh(path: Path, tolerance: float) -> trimesh.Trimesh:
    sibling_stl = path.with_suffix(".stl")
    if sibling_stl.exists():
        print(f"[mesh] cadquery unavailable path avoided by loading sibling STL: {sibling_stl}", flush=True)
        return load_mesh(sibling_stl, step_tolerance=tolerance)

    try:
        import cadquery as cq
    except Exception as exc:
        raise ImportError(
            "STEP input requires a STEP tessellator, but cadquery/OCP is not installed here. "
            f"Convert the STEP to STL at this sibling path and rerun: {sibling_stl}. "
            "For example, in an environment with cadquery: "
            "python -m pip install cadquery, or use FreeCAD/Gmsh to export STL."
        ) from exc

    shape = cq.importers.importStep(str(path))
    vertices, faces = shape.val().tessellate(float(tolerance))
    verts = np.asarray([[v.x, v.y, v.z] for v in vertices], dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=verts, faces=tris, process=False)
    mesh.merge_vertices()
    return mesh


def load_mesh(path: Path, step_tolerance: float) -> trimesh.Trimesh:
    suffix = path.suffix.lower()
    if suffix in {".step", ".stp"}:
        mesh = load_step_as_mesh(path, step_tolerance)
    else:
        mesh = trimesh.load_mesh(str(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh) or mesh.vertices.size == 0 or mesh.faces.size == 0:
        raise RuntimeError(f"Could not load a triangular mesh from {path}")
    mesh = mesh.copy()
    mesh.merge_vertices()
    if hasattr(mesh, "remove_degenerate_faces"):
        mesh.remove_degenerate_faces()
    else:
        mesh.update_faces(mesh.nondegenerate_faces())
    if hasattr(mesh, "remove_duplicate_faces"):
        mesh.remove_duplicate_faces()
    else:
        mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def connected_edge_components(edges: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    vertex_to_edges: dict[int, list[int]] = defaultdict(list)
    for edge_idx, (a, b) in enumerate(edges):
        vertex_to_edges[a].append(edge_idx)
        vertex_to_edges[b].append(edge_idx)

    visited: set[int] = set()
    components: list[list[tuple[int, int]]] = []
    for edge_idx in range(len(edges)):
        if edge_idx in visited:
            continue
        queue = deque([edge_idx])
        visited.add(edge_idx)
        ids: list[int] = []
        while queue:
            current = queue.popleft()
            ids.append(current)
            for vertex in edges[current]:
                for neighbor_edge in vertex_to_edges[vertex]:
                    if neighbor_edge not in visited:
                        visited.add(neighbor_edge)
                        queue.append(neighbor_edge)
        components.append([edges[i] for i in ids])
    return components


def mesh_boundary_edges(faces: np.ndarray) -> list[tuple[int, int]]:
    edge_count: dict[tuple[int, int], int] = defaultdict(int)
    for tri in np.asarray(faces, dtype=np.int64):
        for edge in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edge_count[tuple(sorted((int(edge[0]), int(edge[1]))))] += 1
    return [edge for edge, count in edge_count.items() if count == 1]


def opening_profiles(mesh: trimesh.Trimesh) -> list[dict[str, object]]:
    boundary_edges = mesh_boundary_edges(np.asarray(mesh.faces, dtype=np.int64))
    profiles: list[dict[str, object]] = []
    for comp_id, edges in enumerate(connected_edge_components(boundary_edges)):
        vertex_ids = np.asarray(sorted({v for edge in edges for v in edge}), dtype=np.int64)
        if vertex_ids.size < 3:
            continue
        points = np.asarray(mesh.vertices[vertex_ids], dtype=np.float64)
        center = np.mean(points, axis=0)
        centered = points - center.reshape(1, 3)
        _, svals, vh = np.linalg.svd(centered, full_matrices=False)
        normal = unit_vector(vh[-1], fallback=np.array([-1.0, 0.0, 0.0]))
        radius = float(np.percentile(np.linalg.norm(centered, axis=1), 90))
        area_proxy = math.pi * radius * radius
        planarity = float(svals[-1] / max(svals[0], 1.0e-12)) if svals.size >= 3 else 0.0
        profiles.append(
            {
                "id": int(comp_id),
                "vertex_count": int(vertex_ids.size),
                "edge_count": int(len(edges)),
                "center": center,
                "normal": normal,
                "radius": float(radius),
                "area_proxy": float(area_proxy),
                "planarity": float(planarity),
            }
        )
    return sorted(profiles, key=lambda item: float(item["area_proxy"]), reverse=True)


def infer_left_ports(mesh: trimesh.Trimesh, left_axis: str, left_fraction: float) -> tuple[dict[str, object], dict[str, object], list[dict[str, object]]]:
    axis_idx = AXES[str(left_axis).lower()]
    profiles = opening_profiles(mesh)
    if profiles:
        centers = np.asarray([item["center"] for item in profiles], dtype=np.float64)
        axis_min = float(np.min(centers[:, axis_idx]))
        axis_span = max(float(np.ptp(np.asarray(mesh.vertices, dtype=np.float64)[:, axis_idx])), 1.0e-12)
        tol = max(float(left_fraction) * axis_span, 1.0e-8)
        left_profiles = [item for item in profiles if float(np.asarray(item["center"])[axis_idx]) <= axis_min + tol]
        if len(left_profiles) >= 2:
            selected = sorted(left_profiles[: max(2, len(left_profiles))], key=lambda item: float(np.asarray(item["center"])[1]))[:2]
            inlet, outlet = selected[0], selected[1]
            return inlet, outlet, profiles

    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    axis_min = float(bounds[0, axis_idx])
    axis_span = max(float(bounds[1, axis_idx] - bounds[0, axis_idx]), 1.0e-12)
    tol = max(float(left_fraction) * axis_span, 1.0e-8)
    left_mask = centroids[:, axis_idx] <= axis_min + tol
    if int(np.sum(left_mask)) < 2:
        left_ids = np.argsort(centroids[:, axis_idx])[: max(2, min(100, centroids.shape[0]))]
        left_points = centroids[left_ids]
    else:
        left_points = centroids[left_mask]
    y_mid = 0.5 * (float(np.min(left_points[:, 1])) + float(np.max(left_points[:, 1])))
    low = left_points[left_points[:, 1] < y_mid]
    high = left_points[left_points[:, 1] >= y_mid]
    if low.size == 0 or high.size == 0:
        order = np.argsort(left_points[:, 1])
        split = max(1, left_points.shape[0] // 2)
        low = left_points[order[:split]]
        high = left_points[order[split:]]
    radius = max(0.02 * float(np.max(bounds[1] - bounds[0])), 1.0e-8)
    inlet = {
        "id": -1,
        "vertex_count": int(low.shape[0]),
        "edge_count": 0,
        "center": np.mean(low, axis=0),
        "normal": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
        "radius": radius,
        "area_proxy": math.pi * radius * radius,
        "planarity": None,
        "fallback": "left_surface_low_y_band",
    }
    outlet = {
        "id": -2,
        "vertex_count": int(high.shape[0]),
        "edge_count": 0,
        "center": np.mean(high, axis=0),
        "normal": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
        "radius": radius,
        "area_proxy": math.pi * radius * radius,
        "planarity": None,
        "fallback": "left_surface_high_y_band",
    }
    return inlet, outlet, profiles


def build_face_adjacency(faces: np.ndarray) -> list[list[int]]:
    edge_to_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for face_idx, tri in enumerate(np.asarray(faces, dtype=np.int64)):
        for edge in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edge_to_faces[tuple(sorted((int(edge[0]), int(edge[1]))))].append(face_idx)
    adjacency = [[] for _ in range(len(faces))]
    for face_ids in edge_to_faces.values():
        if len(face_ids) < 2:
            continue
        for i in range(len(face_ids)):
            for j in range(i + 1, len(face_ids)):
                a = int(face_ids[i])
                b = int(face_ids[j])
                adjacency[a].append(b)
                adjacency[b].append(a)
    return adjacency


def source_faces_from_port(mesh: trimesh.Trimesh, port: dict[str, object]) -> np.ndarray:
    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    center = np.asarray(port["center"], dtype=np.float64).reshape(1, 3)
    radius = float(max(port["radius"], 1.0e-8))
    dist_xy = np.linalg.norm(centroids[:, :2] - center[:, :2], axis=1)
    dist_3d = np.linalg.norm(centroids - center, axis=1)
    ids = np.flatnonzero(dist_xy <= 1.15 * radius)
    if ids.size > 0:
        near = ids[np.argsort(dist_3d[ids])[: max(4, min(ids.size, 64))]]
        return near.astype(np.int64)
    return np.argsort(dist_3d)[: min(16, centroids.shape[0])].astype(np.int64)


def xy_geodesic_distances(mesh: trimesh.Trimesh, source_face_ids: np.ndarray) -> np.ndarray:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    adjacency = build_face_adjacency(faces)
    centroids_xy = np.asarray(mesh.triangles_center, dtype=np.float64)[:, :2]
    distances = np.full((faces.shape[0],), np.inf, dtype=np.float64)
    heap: list[tuple[float, int]] = []
    for face_id in np.asarray(source_face_ids, dtype=np.int64).reshape(-1):
        distances[int(face_id)] = 0.0
        heappush(heap, (0.0, int(face_id)))
    while heap:
        current_distance, face_id = heappop(heap)
        if current_distance > distances[face_id]:
            continue
        for neighbor_id in adjacency[face_id]:
            weight = float(np.linalg.norm(centroids_xy[face_id] - centroids_xy[neighbor_id]))
            candidate = current_distance + weight
            if candidate < distances[neighbor_id]:
                distances[neighbor_id] = candidate
                heappush(heap, (candidate, int(neighbor_id)))
    return distances


def cluster_by_distance(distances: np.ndarray, num_clusters: int) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(distances)
    cluster_ids = np.full(distances.shape, -1, dtype=np.int32)
    if not np.any(finite):
        return cluster_ids, np.asarray([0.0, 0.0], dtype=np.float64)
    max_distance = float(np.max(distances[finite]))
    edges = np.linspace(0.0, max_distance, int(num_clusters) + 1, dtype=np.float64)
    if max_distance <= 1.0e-12:
        cluster_ids[finite] = 0
        return cluster_ids, edges
    cluster_ids[finite] = np.digitize(distances[finite], edges[1:-1], right=True).astype(np.int32)
    return cluster_ids, edges


def colors(num_clusters: int) -> list[str]:
    base = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
    if num_clusters <= len(base):
        return base[:num_clusters]
    return [f"hsl({int(360 * i / num_clusters)},70%,45%)" for i in range(num_clusters)]


def marker_sphere(center: np.ndarray, radius: float, color: str, name: str):
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=float(radius))
    sphere.apply_translation(np.asarray(center, dtype=np.float64))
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


def cluster_trace(mesh: trimesh.Trimesh, face_ids: np.ndarray, color: str, name: str):
    if face_ids.size == 0:
        return None
    submesh = mesh.submesh([face_ids.astype(np.int64).tolist()], append=True, repair=False)
    if submesh is None or submesh.faces.size == 0:
        return None
    return go.Mesh3d(
        x=submesh.vertices[:, 0],
        y=submesh.vertices[:, 1],
        z=submesh.vertices[:, 2],
        i=submesh.faces[:, 0],
        j=submesh.faces[:, 1],
        k=submesh.faces[:, 2],
        color=color,
        opacity=0.86,
        name=name,
        flatshading=True,
        showscale=False,
    )


def write_plot(mesh: trimesh.Trimesh, cluster_ids: np.ndarray, inlet: dict[str, object], outlet: dict[str, object], out_html: Path) -> None:
    if go is None:
        raise RuntimeError("plotly is unavailable")
    num_clusters = int(max(np.max(cluster_ids), -1) + 1)
    palette = colors(num_clusters)
    traces = []
    for cluster_idx in range(num_clusters):
        trace = cluster_trace(mesh, np.flatnonzero(cluster_ids == cluster_idx), palette[cluster_idx], f"cluster_{cluster_idx:02d}")
        if trace is not None:
            traces.append(trace)
    unreachable = cluster_trace(mesh, np.flatnonzero(cluster_ids < 0), "#808080", "unreachable")
    if unreachable is not None:
        traces.append(unreachable)
    extent = float(np.max(np.asarray(mesh.bounds[1] - mesh.bounds[0], dtype=np.float64)))
    traces.append(marker_sphere(np.asarray(inlet["center"], dtype=np.float64), 0.018 * extent, "red", "inlet_low_y_left"))
    traces.append(marker_sphere(np.asarray(outlet["center"], dtype=np.float64), 0.018 * extent, "orange", "outlet_high_y_left"))
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"XY Geodesic Clusters from Inlet (K={num_clusters})",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
        margin=dict(l=0, r=0, t=42, b=0),
        legend=dict(itemsizing="constant"),
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html))


def jsonable_profile(profile: dict[str, object]) -> dict[str, object]:
    out = {}
    for key, value in profile.items():
        if isinstance(value, np.ndarray):
            out[key] = value.astype(float).tolist()
        elif isinstance(value, (np.floating, np.integer)):
            out[key] = value.item()
        else:
            out[key] = value
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster geometry by XY-projected geodesic distance from the left/lower-y inlet.")
    parser.add_argument("geometry", help="Input STL/PLY/OBJ mesh, or STEP/STP if cadquery is installed.")
    parser.add_argument("--num-clusters", type=int, default=10)
    parser.add_argument("--left-axis", choices=["x", "y", "z"], default="x")
    parser.add_argument("--left-fraction", type=float, default=0.05)
    parser.add_argument("--step-tolerance", type=float, default=1.0e-3)
    parser.add_argument("--output-prefix", default="", help="Default is beside geometry: <stem>_xy_geodesic_k<num_clusters>.")
    args = parser.parse_args()

    geometry_path = Path(args.geometry).expanduser().resolve()
    if not geometry_path.exists():
        raise FileNotFoundError(f"Geometry not found: {geometry_path}")
    prefix = Path(args.output_prefix).expanduser().resolve() if args.output_prefix else geometry_path.with_name(f"{geometry_path.stem}_xy_geodesic_k{int(args.num_clusters)}")

    mesh = load_mesh(geometry_path, step_tolerance=float(args.step_tolerance))
    inlet, outlet, openings = infer_left_ports(mesh, left_axis=args.left_axis, left_fraction=float(args.left_fraction))
    source_face_ids = source_faces_from_port(mesh, inlet)
    distances = xy_geodesic_distances(mesh, source_face_ids)
    cluster_ids, cluster_edges = cluster_by_distance(distances, num_clusters=int(args.num_clusters))

    out_html = prefix.with_suffix(".html")
    out_json = prefix.with_suffix(".json")
    out_npz = prefix.with_suffix(".npz")
    write_plot(mesh, cluster_ids, inlet, outlet, out_html)
    np.savez_compressed(
        out_npz,
        vertices=np.asarray(mesh.vertices, dtype=np.float32),
        faces=np.asarray(mesh.faces, dtype=np.int32),
        face_centroids=np.asarray(mesh.triangles_center, dtype=np.float32),
        face_cluster_id=cluster_ids.astype(np.int32),
        face_xy_geodesic_distance=np.where(np.isfinite(distances), distances, np.nan).astype(np.float32),
        cluster_edges=cluster_edges.astype(np.float32),
        source_face_ids=source_face_ids.astype(np.int32),
        inlet_center=np.asarray(inlet["center"], dtype=np.float32),
        outlet_center=np.asarray(outlet["center"], dtype=np.float32),
    )

    summary = {
        "geometry": str(geometry_path),
        "output_html": str(out_html),
        "output_npz": str(out_npz),
        "num_vertices": int(mesh.vertices.shape[0]),
        "num_faces": int(mesh.faces.shape[0]),
        "watertight": bool(mesh.is_watertight),
        "bounds": np.asarray(mesh.bounds, dtype=float).tolist(),
        "num_clusters": int(args.num_clusters),
        "cluster_edges": cluster_edges.astype(float).tolist(),
        "cluster_face_counts": np.bincount(np.maximum(cluster_ids, 0), minlength=int(args.num_clusters)).astype(int).tolist(),
        "inlet": jsonable_profile(inlet),
        "outlet": jsonable_profile(outlet),
        "detected_openings": [jsonable_profile(item) for item in openings],
        "source_face_ids": source_face_ids.astype(int).tolist(),
        "geodesic": "face adjacency with XY-projected centroid edge weights",
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] wrote {out_html}")
    print(f"[OK] wrote {out_json}")
    print(f"[OK] wrote {out_npz}")
    print(f"[ports] inlet={summary['inlet']['center']} outlet={summary['outlet']['center']}")


if __name__ == "__main__":
    main()
