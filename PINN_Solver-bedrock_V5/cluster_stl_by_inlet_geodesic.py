import argparse
import json
import math
from dataclasses import dataclass
from heapq import heappop, heappush
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

try:
    import plotly.graph_objects as go
except Exception:
    go = None

try:
    from physicsnemo.sym.geometry.tessellation import Tessellation
except Exception:
    Tessellation = None


def _unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1.0e-12:
        raise RuntimeError("Cannot normalize near-zero vector.")
    return vec / norm


def _load_mesh(path: str) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh", process=True)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh) or mesh.vertices.shape[0] == 0 or mesh.faces.shape[0] == 0:
        raise RuntimeError(f"Invalid mesh: {path}")
    return mesh


def _infer_port_path(closed_stl_path: str, suffix: str) -> str:
    closed_path = Path(closed_stl_path).resolve()
    candidate = closed_path.with_name(f"{closed_path.stem}_{suffix}.stl")
    if not candidate.exists():
        raise FileNotFoundError(
            f"Could not infer {suffix} STL from closed STL '{closed_stl_path}'. "
            f"Expected sibling file: {candidate}"
        )
    return str(candidate)


def _compute_normalization_from_closed_stl(
    closed_stl_path: str,
    target_extent: float = 2.0,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    closed_mesh = _load_mesh(closed_stl_path)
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
    return center, scale, mesh_centroid, extents


def _normalize_xyz(xyz_raw: np.ndarray, center_raw: np.ndarray, scale: float) -> np.ndarray:
    return (np.asarray(xyz_raw, dtype=np.float64) - np.asarray(center_raw, dtype=np.float64).reshape(1, 3)) * float(scale)


@dataclass
class SurfaceProfile:
    center_raw: np.ndarray
    normal_raw: np.ndarray
    radius_raw: float
    area_raw: float


def _compute_surface_profile_from_stl(
    surface_stl_path: str,
    closed_stl_path: str,
    orient_into_domain: bool,
) -> SurfaceProfile:
    surface_mesh = _load_mesh(surface_stl_path)
    closed_mesh = _load_mesh(closed_stl_path)

    tri_areas = surface_mesh.area_faces
    tri_centers = surface_mesh.triangles_center
    center_raw = np.average(tri_centers, axis=0, weights=tri_areas)

    normal_raw = np.average(surface_mesh.face_normals, axis=0, weights=tri_areas)
    if float(np.linalg.norm(normal_raw)) < 1.0e-12:
        verts = np.asarray(surface_mesh.vertices, dtype=np.float64)
        verts_centered = verts - np.mean(verts, axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(verts_centered, full_matrices=False)
        normal_raw = vh[-1]
    normal_raw = _unit(np.asarray(normal_raw, dtype=np.float64))

    if orient_into_domain:
        closed_center_raw = np.mean(np.asarray(closed_mesh.vertices, dtype=np.float64), axis=0)
        to_domain = closed_center_raw - center_raw
        if float(np.dot(normal_raw, to_domain)) < 0.0:
            normal_raw = -normal_raw

    area_raw = float(surface_mesh.area)
    radius_raw = float(np.sqrt(max(area_raw, 1.0e-18) / np.pi))
    return SurfaceProfile(
        center_raw=np.asarray(center_raw, dtype=np.float64),
        normal_raw=normal_raw,
        radius_raw=radius_raw,
        area_raw=area_raw,
    )


def _build_face_adjacency(faces: np.ndarray) -> list[list[int]]:
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for face_idx, tri in enumerate(faces):
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        for edge in ((i0, i1), (i1, i2), (i2, i0)):
            key = tuple(sorted(edge))
            edge_to_faces.setdefault(key, []).append(face_idx)

    adjacency = [[] for _ in range(len(faces))]
    for face_ids in edge_to_faces.values():
        if len(face_ids) < 2:
            continue
        for i in range(len(face_ids)):
            for j in range(i + 1, len(face_ids)):
                a = face_ids[i]
                b = face_ids[j]
                adjacency[a].append(b)
                adjacency[b].append(a)
    return adjacency


def _find_inlet_source_faces(
    mesh: trimesh.Trimesh,
    inlet_profile: SurfaceProfile,
    plane_tol_ratio: float = 0.05,
    radial_tol_ratio: float = 1.10,
) -> np.ndarray:
    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    inlet_center = inlet_profile.center_raw.reshape(1, 3)
    rel = centroids - inlet_center

    plane_dist = np.abs(rel @ inlet_profile.normal_raw.reshape(3, 1)).reshape(-1)
    tangent = rel - np.outer(rel @ inlet_profile.normal_raw, inlet_profile.normal_raw)
    radial_dist = np.linalg.norm(tangent, axis=1)

    plane_tol = max(float(inlet_profile.radius_raw) * float(plane_tol_ratio), 1.0e-8)
    radial_tol = float(inlet_profile.radius_raw) * float(radial_tol_ratio)
    source_mask = np.logical_and(plane_dist <= plane_tol, radial_dist <= radial_tol)
    source_ids = np.flatnonzero(source_mask)

    if source_ids.size > 0:
        return source_ids.astype(np.int64)

    centroid_dist = np.linalg.norm(centroids - inlet_center, axis=1)
    fallback_count = min(8, centroids.shape[0])
    return np.argsort(centroid_dist)[:fallback_count].astype(np.int64)


def _compute_face_geodesic_distances(mesh: trimesh.Trimesh, source_face_ids: np.ndarray) -> np.ndarray:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    adjacency = _build_face_adjacency(faces)
    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)

    distances = np.full((faces.shape[0],), np.inf, dtype=np.float64)
    heap: list[tuple[float, int]] = []

    for face_id in np.asarray(source_face_ids, dtype=np.int64):
        distances[int(face_id)] = 0.0
        heappush(heap, (0.0, int(face_id)))

    while heap:
        dist_u, u = heappop(heap)
        if dist_u > distances[u]:
            continue
        cu = centroids[u]
        for v in adjacency[u]:
            weight = float(np.linalg.norm(cu - centroids[v]))
            cand = dist_u + weight
            if cand < distances[v]:
                distances[v] = cand
                heappush(heap, (cand, v))

    return distances


def _assign_clusters(distances: np.ndarray, num_clusters: int) -> tuple[np.ndarray, list[float]]:
    if int(num_clusters) < 1:
        raise ValueError("num_clusters must be >= 1")

    finite = np.isfinite(distances)
    cluster_ids = np.full(distances.shape, -1, dtype=np.int32)
    if not np.any(finite):
        return cluster_ids, [0.0, 0.0]

    max_dist = float(np.max(distances[finite]))
    if max_dist <= 1.0e-12:
        cluster_ids[finite] = 0
        return cluster_ids, [0.0, max_dist]

    edges = np.linspace(0.0, max_dist, int(num_clusters) + 1, dtype=np.float64)
    raw_bins = np.digitize(distances[finite], edges[1:-1], right=True)
    cluster_ids[finite] = raw_bins.astype(np.int32)
    return cluster_ids, edges.tolist()


def _cluster_colors(num_clusters: int) -> list[str]:
    palette = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ]
    if num_clusters <= len(palette):
        return palette[:num_clusters]

    colors = []
    for i in range(num_clusters):
        hue = float(i) / float(max(num_clusters, 1))
        angle = 2.0 * math.pi * hue
        r = int(127.5 * (1.0 + math.cos(angle)))
        g = int(127.5 * (1.0 + math.cos(angle - 2.0 * math.pi / 3.0)))
        b = int(127.5 * (1.0 + math.cos(angle - 4.0 * math.pi / 3.0)))
        colors.append(f"rgb({r},{g},{b})")
    return colors


def _make_marker_sphere(center: np.ndarray, radius: float, color: str, name: str):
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


def _make_marker_arrow(center: np.ndarray, direction: np.ndarray, length: float, color: str, name: str):
    direction = _unit(np.asarray(direction, dtype=np.float64))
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


def _make_cluster_trace(mesh: trimesh.Trimesh, face_ids: np.ndarray, color: str, name: str):
    if face_ids.size <= 0:
        return None
    submeshes = mesh.submesh([face_ids.tolist()], append=True, repair=False)
    if submeshes is None or submeshes.faces.shape[0] == 0:
        return None
    return go.Mesh3d(
        x=submeshes.vertices[:, 0],
        y=submeshes.vertices[:, 1],
        z=submeshes.vertices[:, 2],
        i=submeshes.faces[:, 0],
        j=submeshes.faces[:, 1],
        k=submeshes.faces[:, 2],
        color=color,
        opacity=0.85,
        name=name,
        flatshading=True,
        showscale=False,
    )


def _sample_points_on_faces(
    mesh: trimesh.Trimesh,
    face_ids: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    geodesic_distance: np.ndarray,
) -> dict[str, np.ndarray]:
    face_ids = np.asarray(face_ids, dtype=np.int64).reshape(-1)
    if face_ids.size <= 0:
        raise RuntimeError("Cannot sample from an empty face set.")

    n_samples = int(max(1, n_samples))
    all_triangles = np.asarray(mesh.triangles, dtype=np.float64)
    all_normals = np.asarray(mesh.face_normals, dtype=np.float64)
    all_areas = np.asarray(mesh.area_faces, dtype=np.float64)
    cluster_areas = all_areas[face_ids]
    total_area = float(np.sum(cluster_areas))
    if total_area <= 1.0e-18:
        raise RuntimeError("Cluster has near-zero total area.")

    probs = cluster_areas / total_area
    choice_local = rng.choice(face_ids.size, size=n_samples, replace=True, p=probs)
    chosen_faces = face_ids[choice_local]
    triangles = all_triangles[chosen_faces]
    normals = all_normals[chosen_faces]
    dists = geodesic_distance[chosen_faces].reshape(-1, 1)

    r1 = np.sqrt(rng.random((n_samples, 1)))
    r2 = rng.random((n_samples, 1))
    bary_a = 1.0 - r1
    bary_b = r1 * (1.0 - r2)
    bary_c = r1 * r2
    pts = (
        bary_a * triangles[:, 0, :]
        + bary_b * triangles[:, 1, :]
        + bary_c * triangles[:, 2, :]
    )

    return {
        "xyz_raw": pts.astype(np.float32),
        "normal_raw": normals.astype(np.float32),
        "area": np.full((n_samples, 1), total_area / float(n_samples), dtype=np.float32),
        "geodesic_distance": dists.astype(np.float32),
        "face_id": chosen_faces.reshape(-1, 1).astype(np.int32),
        "cluster_area_total": np.asarray([[total_area]], dtype=np.float32),
    }


def _select_diverse_indices_fast(
    points: np.ndarray,
    n_select: int,
    rng: np.random.Generator,
    oversample_ratio: float = 1.5,
    refinement_rounds: int = 4,
) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    n_points = int(points.shape[0])
    n_select = int(max(1, n_select))
    if n_points <= n_select:
        return np.arange(n_points, dtype=np.int64)

    mins = np.min(points, axis=0)
    maxs = np.max(points, axis=0)
    extents = np.maximum(maxs - mins, 1.0e-12)
    volume = float(np.prod(extents))
    if not np.isfinite(volume) or volume <= 1.0e-18:
        return rng.choice(n_points, size=n_select, replace=False).astype(np.int64)

    perm = rng.permutation(n_points).astype(np.int64)
    pts = points[perm]
    target_bins = max(float(n_select) * float(oversample_ratio), float(n_select))
    cell_size = max((volume / target_bins) ** (1.0 / 3.0), 1.0e-12)

    selected_perm_idx: np.ndarray | None = None
    for _ in range(max(1, int(refinement_rounds))):
        grid = np.floor((pts - mins.reshape(1, 3)) / cell_size).astype(np.int64)
        grid -= np.min(grid, axis=0, keepdims=True)
        grid_span = np.max(grid, axis=0) + 1
        linear = (
            grid[:, 0]
            + grid_span[0] * (grid[:, 1] + grid_span[1] * grid[:, 2])
        )
        _, first_occurrence = np.unique(linear, return_index=True)
        first_occurrence = np.sort(first_occurrence.astype(np.int64))
        if first_occurrence.size >= n_select:
            selected_perm_idx = first_occurrence[:n_select]
            break
        selected_perm_idx = first_occurrence
        cell_size *= 0.5

    if selected_perm_idx is None:
        selected_perm_idx = np.zeros((0,), dtype=np.int64)

    selected = perm[selected_perm_idx]
    if selected.size >= n_select:
        return selected[:n_select]

    chosen_mask = np.zeros((n_points,), dtype=bool)
    chosen_mask[selected] = True
    remaining = np.flatnonzero(~chosen_mask)
    fill_count = min(int(n_select - selected.size), int(remaining.size))
    if fill_count > 0:
        fill = rng.choice(remaining, size=fill_count, replace=False).astype(np.int64)
        selected = np.concatenate([selected, fill], axis=0)
    return selected[:n_select]


def _sample_points_on_faces_diverse(
    mesh: trimesh.Trimesh,
    face_ids: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    geodesic_distance: np.ndarray,
    candidate_multiplier: int = 3,
    min_candidate_count: int = 2048,
) -> dict[str, np.ndarray]:
    n_samples = int(max(1, n_samples))
    candidate_count = max(int(min_candidate_count), int(candidate_multiplier) * n_samples)
    candidate_payload = _sample_points_on_faces(
        mesh=mesh,
        face_ids=face_ids,
        n_samples=candidate_count,
        rng=rng,
        geodesic_distance=geodesic_distance,
    )
    selected_idx = _select_diverse_indices_fast(candidate_payload["xyz_raw"], n_samples, rng=rng)
    if selected_idx.size < n_samples:
        raise RuntimeError(
            f"Could only select {selected_idx.size} distinct wall samples from {candidate_count} candidates."
        )

    total_area = float(np.asarray(candidate_payload["cluster_area_total"], dtype=np.float64).reshape(-1)[0])
    return {
        "xyz_raw": np.asarray(candidate_payload["xyz_raw"][selected_idx], dtype=np.float32),
        "normal_raw": np.asarray(candidate_payload["normal_raw"][selected_idx], dtype=np.float32),
        "area": np.full((n_samples, 1), total_area / float(n_samples), dtype=np.float32),
        "geodesic_distance": np.asarray(candidate_payload["geodesic_distance"][selected_idx], dtype=np.float32),
        "face_id": np.asarray(candidate_payload["face_id"][selected_idx], dtype=np.int32),
        "cluster_area_total": np.asarray([[total_area]], dtype=np.float32),
    }


def _assign_points_to_surface_clusters(
    points_raw: np.ndarray,
    centroid_tree: cKDTree,
    face_cluster_ids: np.ndarray,
    face_geodesic_distance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, nearest_face = centroid_tree.query(points_raw, k=1, workers=-1)
    nearest_face = np.asarray(nearest_face, dtype=np.int64).reshape(-1)
    cluster_id = face_cluster_ids[nearest_face].astype(np.int32)
    geodesic_distance = face_geodesic_distance[nearest_face].astype(np.float32).reshape(-1, 1)
    return nearest_face, cluster_id, geodesic_distance


def _sample_interior_points_by_cluster(
    mesh: trimesh.Trimesh,
    closed_stl_path: str,
    face_cluster_ids: np.ndarray,
    face_geodesic_distance: np.ndarray,
    num_clusters: int,
    samples_per_cluster: int,
    rng: np.random.Generator,
    pilot_multiplier: int,
    min_pilot_count: int,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, dict[str, np.ndarray]], dict[str, object]]:
    samples_per_cluster = int(max(1, samples_per_cluster))
    pilot_multiplier = int(max(2, pilot_multiplier))
    min_pilot_count = int(max(1000, min_pilot_count))
    pilot_count = max(min_pilot_count, num_clusters * samples_per_cluster * pilot_multiplier)

    try:
        points_raw = trimesh.sample.volume_mesh(mesh, pilot_count).astype(np.float64)
        pilot_source = "trimesh.sample.volume_mesh"
    except Exception as exc:
        if Tessellation is None:
            raise RuntimeError(
                "Interior sampling failed with trimesh and PhysicsNeMo Tessellation is unavailable."
            ) from exc
        tess = Tessellation.from_stl(str(closed_stl_path), airtight=True)
        sampled = tess.sample_interior(pilot_count, quasirandom=False)
        points_raw = np.concatenate(
            [
                np.asarray(sampled["x"], dtype=np.float64),
                np.asarray(sampled["y"], dtype=np.float64),
                np.asarray(sampled["z"], dtype=np.float64),
            ],
            axis=1,
        )
        pilot_source = "physicsnemo.Tessellation.sample_interior"
    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    centroid_tree = cKDTree(centroids)
    nearest_face, pilot_cluster_ids, pilot_geodesic_distance = _assign_points_to_surface_clusters(
        points_raw,
        centroid_tree=centroid_tree,
        face_cluster_ids=face_cluster_ids,
        face_geodesic_distance=face_geodesic_distance,
    )

    valid = pilot_cluster_ids >= 0
    if not np.any(valid):
        raise RuntimeError("No interior pilot points could be assigned to a valid surface cluster.")

    total_volume = abs(float(mesh.volume))
    if total_volume <= 1.0e-18:
        bbox = np.asarray(mesh.bounds, dtype=np.float64)
        total_volume = float(np.prod(np.maximum(bbox[1] - bbox[0], 1.0e-9)))

    pilot_valid_count = int(np.sum(valid))
    pilot_cluster_counts = np.bincount(
        pilot_cluster_ids[valid].astype(np.int64),
        minlength=num_clusters,
    ).astype(np.int64)
    cluster_volume_estimates = (
        total_volume * pilot_cluster_counts.astype(np.float64) / float(max(pilot_valid_count, 1))
    )

    cluster_payloads_exact: dict[int, dict[str, np.ndarray]] = {}
    cluster_payloads_cumulative: dict[int, dict[str, np.ndarray]] = {}
    underfilled_clusters: list[int] = []
    for cluster_idx in range(num_clusters):
        exact_idx = np.flatnonzero(pilot_cluster_ids == cluster_idx)
        if exact_idx.size <= 0:
            raise RuntimeError(
                f"Interior pilot sampling found zero points for cluster {cluster_idx}. "
                f"Increase --interior-pilot-multiplier or --interior-pilot-min-count."
            )
        exact_volume_est = float(max(cluster_volume_estimates[cluster_idx], 1.0e-18))
        exact_select_idx = _select_diverse_indices_fast(points_raw[exact_idx], samples_per_cluster, rng=rng)
        if exact_select_idx.size < samples_per_cluster:
            underfilled_clusters.append(cluster_idx)
        chosen_exact = exact_idx[exact_select_idx]
        cluster_payloads_exact[cluster_idx] = {
            "xyz_raw": points_raw[chosen_exact].astype(np.float32),
            "nearest_face_id": nearest_face[chosen_exact].reshape(-1, 1).astype(np.int32),
            "geodesic_distance": pilot_geodesic_distance[chosen_exact].astype(np.float32),
            "area": np.full((chosen_exact.size, 1), exact_volume_est / float(max(chosen_exact.size, 1)), dtype=np.float32),
            "cluster_volume_estimate": np.asarray([[exact_volume_est]], dtype=np.float32),
        }

        cumulative_idx = np.flatnonzero(pilot_cluster_ids <= cluster_idx)
        cumulative_volume_est = float(max(np.sum(cluster_volume_estimates[: cluster_idx + 1]), 1.0e-18))
        cumulative_select_idx = _select_diverse_indices_fast(points_raw[cumulative_idx], samples_per_cluster, rng=rng)
        if cumulative_select_idx.size < samples_per_cluster and cluster_idx not in underfilled_clusters:
            underfilled_clusters.append(cluster_idx)
        chosen_cumulative = cumulative_idx[cumulative_select_idx]
        cluster_payloads_cumulative[cluster_idx] = {
            "xyz_raw": points_raw[chosen_cumulative].astype(np.float32),
            "nearest_face_id": nearest_face[chosen_cumulative].reshape(-1, 1).astype(np.int32),
            "geodesic_distance": pilot_geodesic_distance[chosen_cumulative].astype(np.float32),
            "area": np.full(
                (chosen_cumulative.size, 1),
                cumulative_volume_est / float(max(chosen_cumulative.size, 1)),
                dtype=np.float32,
            ),
            "cluster_volume_estimate": np.asarray([[cumulative_volume_est]], dtype=np.float32),
        }

    meta = {
        "pilot_count": int(pilot_count),
        "pilot_valid_count": int(pilot_valid_count),
        "pilot_cluster_counts": pilot_cluster_counts.astype(int).tolist(),
        "cluster_volume_estimates": cluster_volume_estimates.astype(float).tolist(),
        "underfilled_clusters": underfilled_clusters,
        "total_volume": float(total_volume),
        "pilot_source": pilot_source,
    }
    return cluster_payloads_exact, cluster_payloads_cumulative, meta


def _save_cluster_dataset_npz(
    *,
    out_path: Path,
    cluster_id: int,
    wall_payload: dict[str, np.ndarray],
    interior_payload: dict[str, np.ndarray],
    center_raw: np.ndarray,
    scale: float,
) -> dict[str, object]:
    wall_xyz_raw = np.asarray(wall_payload["xyz_raw"], dtype=np.float32)
    wall_xyz_norm = _normalize_xyz(wall_xyz_raw, center_raw=center_raw, scale=scale).astype(np.float32)
    wall_normals = np.asarray(wall_payload["normal_raw"], dtype=np.float32)
    wall_area = np.asarray(wall_payload["area"], dtype=np.float32)
    wall_geodesic = np.asarray(wall_payload["geodesic_distance"], dtype=np.float32)

    interior_xyz_raw = np.asarray(interior_payload["xyz_raw"], dtype=np.float32)
    interior_xyz_norm = _normalize_xyz(interior_xyz_raw, center_raw=center_raw, scale=scale).astype(np.float32)
    interior_area = np.asarray(interior_payload["area"], dtype=np.float32)
    interior_geodesic = np.asarray(interior_payload["geodesic_distance"], dtype=np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        cluster_id=np.asarray([[int(cluster_id)]], dtype=np.int32),
        wall_x=wall_xyz_norm[:, 0:1],
        wall_y=wall_xyz_norm[:, 1:2],
        wall_z=wall_xyz_norm[:, 2:3],
        wall_x_raw=wall_xyz_raw[:, 0:1],
        wall_y_raw=wall_xyz_raw[:, 1:2],
        wall_z_raw=wall_xyz_raw[:, 2:3],
        wall_area=wall_area,
        wall_nx=wall_normals[:, 0:1],
        wall_ny=wall_normals[:, 1:2],
        wall_nz=wall_normals[:, 2:3],
        wall_geodesic_distance=wall_geodesic,
        wall_face_id=np.asarray(wall_payload["face_id"], dtype=np.int32),
        wall_cluster_area_total=np.asarray(wall_payload["cluster_area_total"], dtype=np.float32),
        interior_x=interior_xyz_norm[:, 0:1],
        interior_y=interior_xyz_norm[:, 1:2],
        interior_z=interior_xyz_norm[:, 2:3],
        interior_x_raw=interior_xyz_raw[:, 0:1],
        interior_y_raw=interior_xyz_raw[:, 1:2],
        interior_z_raw=interior_xyz_raw[:, 2:3],
        interior_area=interior_area,
        interior_geodesic_distance=interior_geodesic,
        interior_nearest_face_id=np.asarray(interior_payload["nearest_face_id"], dtype=np.int32),
        interior_cluster_volume_estimate=np.asarray(interior_payload["cluster_volume_estimate"], dtype=np.float32),
    )
    return {
        "cluster_id": int(cluster_id),
        "npz_path": str(out_path.resolve()),
        "wall_samples": int(wall_xyz_raw.shape[0]),
        "interior_samples": int(interior_xyz_raw.shape[0]),
        "wall_area_total": float(np.asarray(wall_payload["cluster_area_total"], dtype=np.float64).reshape(-1)[0]),
        "interior_volume_estimate": float(np.asarray(interior_payload["cluster_volume_estimate"], dtype=np.float64).reshape(-1)[0]),
    }


def _write_cluster_plot(
    *,
    closed_mesh: trimesh.Trimesh,
    inlet_profile: SurfaceProfile,
    outlet_profile: SurfaceProfile,
    cluster_ids: np.ndarray,
    cluster_edges: list[float],
    output_html_path: str,
) -> None:
    if go is None:
        raise RuntimeError("plotly is not available")
    bbox_min = np.min(np.asarray(closed_mesh.vertices, dtype=np.float64), axis=0)
    bbox_max = np.max(np.asarray(closed_mesh.vertices, dtype=np.float64), axis=0)
    max_extent = float(np.max(bbox_max - bbox_min))
    sphere_radius = 0.02 * max_extent
    arrow_length = 0.08 * max_extent

    num_clusters = int(max(np.max(cluster_ids), -1) + 1)
    colors = _cluster_colors(num_clusters)
    traces: list[object] = []
    for cluster_idx in range(num_clusters):
        face_ids = np.flatnonzero(cluster_ids == cluster_idx)
        trace = _make_cluster_trace(
            closed_mesh,
            face_ids=face_ids.astype(np.int64),
            color=colors[cluster_idx],
            name=f"cluster_{cluster_idx}",
        )
        if trace is not None:
            traces.append(trace)

    unreachable_face_ids = np.flatnonzero(cluster_ids < 0)
    if unreachable_face_ids.size > 0:
        trace = _make_cluster_trace(
            closed_mesh,
            face_ids=unreachable_face_ids.astype(np.int64),
            color="rgb(140,140,140)",
            name="unreachable",
        )
        if trace is not None:
            traces.append(trace)

    traces.extend(
        [
            _make_marker_sphere(inlet_profile.center_raw, sphere_radius, "red", "inlet_center"),
            _make_marker_sphere(outlet_profile.center_raw, sphere_radius, "orange", "outlet_center"),
            _make_marker_arrow(inlet_profile.center_raw, inlet_profile.normal_raw, arrow_length, "red", "inlet_normal"),
            _make_marker_arrow(outlet_profile.center_raw, outlet_profile.normal_raw, arrow_length, "orange", "outlet_normal"),
        ]
    )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"Surface Geodesic Clusters from Inlet (K={num_clusters}, edges={len(cluster_edges)-1})",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    out_html = Path(output_html_path).resolve()
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html))


def build_cluster_dataset(
    *,
    closed_stl_path: str,
    inlet_stl_path: str | None,
    outlet_stl_path: str | None,
    num_clusters: int,
    wall_samples_per_cluster: int,
    interior_samples_per_cluster: int,
    output_dir: str,
    output_html_path: str,
    output_json_path: str,
    seed: int,
    interior_pilot_multiplier: int,
    interior_pilot_min_count: int,
) -> None:
    closed_stl_path = str(Path(closed_stl_path).resolve())
    inlet_stl_path = inlet_stl_path or _infer_port_path(closed_stl_path, "inlet")
    outlet_stl_path = outlet_stl_path or _infer_port_path(closed_stl_path, "outlet")
    inlet_stl_path = str(Path(inlet_stl_path).resolve())
    outlet_stl_path = str(Path(outlet_stl_path).resolve())
    output_dir_path = Path(output_dir).resolve()
    rng = np.random.default_rng(int(seed))

    center_raw, scale, fluid_centroid_raw, extents_raw = _compute_normalization_from_closed_stl(closed_stl_path)
    closed_mesh = _load_mesh(closed_stl_path)
    inlet_profile = _compute_surface_profile_from_stl(
        surface_stl_path=inlet_stl_path,
        closed_stl_path=closed_stl_path,
        orient_into_domain=True,
    )
    outlet_profile = _compute_surface_profile_from_stl(
        surface_stl_path=outlet_stl_path,
        closed_stl_path=closed_stl_path,
        orient_into_domain=False,
    )

    source_face_ids = _find_inlet_source_faces(closed_mesh, inlet_profile=inlet_profile)
    face_geodesic_distance = _compute_face_geodesic_distances(closed_mesh, source_face_ids=source_face_ids)
    face_cluster_ids, cluster_edges = _assign_clusters(face_geodesic_distance, num_clusters=num_clusters)

    cluster_files: list[dict[str, object]] = []
    cluster_summary: list[dict[str, object]] = []
    for cluster_idx in range(num_clusters):
        face_ids = np.flatnonzero(face_cluster_ids == cluster_idx).astype(np.int64)
        cumulative_face_ids = np.flatnonzero(face_cluster_ids <= cluster_idx).astype(np.int64)
        if face_ids.size <= 0:
            raise RuntimeError(f"Cluster {cluster_idx} has no surface triangles.")
        wall_payload_exact = _sample_points_on_faces_diverse(
            closed_mesh,
            face_ids=face_ids,
            n_samples=wall_samples_per_cluster,
            rng=rng,
            geodesic_distance=face_geodesic_distance,
        )
        wall_payload_cumulative = _sample_points_on_faces_diverse(
            closed_mesh,
            face_ids=cumulative_face_ids,
            n_samples=wall_samples_per_cluster,
            rng=rng,
            geodesic_distance=face_geodesic_distance,
        )
        cluster_summary.append(
            {
                "cluster_id": int(cluster_idx),
                "contains_cluster_ids": list(range(cluster_idx + 1)),
                "num_triangles": int(face_ids.size),
                "num_triangles_cumulative": int(cumulative_face_ids.size),
                "distance_range": [float(cluster_edges[cluster_idx]), float(cluster_edges[cluster_idx + 1])],
                "surface_area_raw": float(np.sum(np.asarray(closed_mesh.area_faces, dtype=np.float64)[face_ids])),
                "surface_area_raw_cumulative": float(
                    np.sum(np.asarray(closed_mesh.area_faces, dtype=np.float64)[cumulative_face_ids])
                ),
            }
        )
        cluster_files.append(
            {
                "cluster_id": int(cluster_idx),
                "face_ids": face_ids,
                "cumulative_face_ids": cumulative_face_ids,
                "wall_payload_exact": wall_payload_exact,
                "wall_payload_cumulative": wall_payload_cumulative,
            }
        )

    interior_payloads_exact, interior_payloads_cumulative, interior_meta = _sample_interior_points_by_cluster(
        mesh=closed_mesh,
        closed_stl_path=closed_stl_path,
        face_cluster_ids=face_cluster_ids,
        face_geodesic_distance=face_geodesic_distance,
        num_clusters=num_clusters,
        samples_per_cluster=interior_samples_per_cluster,
        rng=rng,
        pilot_multiplier=interior_pilot_multiplier,
        min_pilot_count=interior_pilot_min_count,
    )

    npz_entries: list[dict[str, object]] = []
    for item in cluster_files:
        cluster_idx = int(item["cluster_id"])
        exact_npz_path = output_dir_path / f"cluster_{cluster_idx:02d}.npz"
        cumulative_npz_path = output_dir_path / f"cluster_upto_{cluster_idx:02d}.npz"
        exact_entry = _save_cluster_dataset_npz(
            out_path=exact_npz_path,
            cluster_id=cluster_idx,
            wall_payload=item["wall_payload_exact"],
            interior_payload=interior_payloads_exact[cluster_idx],
            center_raw=center_raw,
            scale=scale,
        )
        cumulative_entry = _save_cluster_dataset_npz(
            out_path=cumulative_npz_path,
            cluster_id=cluster_idx,
            wall_payload=item["wall_payload_cumulative"],
            interior_payload=interior_payloads_cumulative[cluster_idx],
            center_raw=center_raw,
            scale=scale,
        )
        npz_entries.append(
            {
                **exact_entry,
                "contains_cluster_ids": list(range(cluster_idx + 1)),
                "cumulative_npz_path": str(cumulative_npz_path.resolve()),
                "cumulative_wall_samples": int(cumulative_entry["wall_samples"]),
                "cumulative_interior_samples": int(cumulative_entry["interior_samples"]),
                "cumulative_wall_area_total": float(cumulative_entry["wall_area_total"]),
                "cumulative_interior_volume_estimate": float(cumulative_entry["interior_volume_estimate"]),
            }
        )

    wrote_plot_html = False
    if output_html_path:
        if go is None:
            print("[WARN] plotly not available; skipping cluster HTML plot")
        else:
            _write_cluster_plot(
                closed_mesh=closed_mesh,
                inlet_profile=inlet_profile,
                outlet_profile=outlet_profile,
                cluster_ids=face_cluster_ids,
                cluster_edges=cluster_edges,
                output_html_path=output_html_path,
            )
            wrote_plot_html = True

    payload = {
        "version": 1,
        "closed_stl_path": closed_stl_path,
        "inlet_stl_path": inlet_stl_path,
        "outlet_stl_path": outlet_stl_path,
        "output_dir": str(output_dir_path),
        "seed": int(seed),
        "num_clusters": int(num_clusters),
        "cluster_edges": [float(x) for x in cluster_edges],
        "normalization": {
            "center_raw": center_raw.astype(float).tolist(),
            "scale": float(scale),
            "target_extent": 2.0,
            "closed_extents_raw": extents_raw.astype(float).tolist(),
            "fluid_centroid_raw": fluid_centroid_raw.astype(float).tolist(),
        },
        "inlet": {
            "center_raw": inlet_profile.center_raw.astype(float).tolist(),
            "normal_raw": inlet_profile.normal_raw.astype(float).tolist(),
            "radius_raw": float(inlet_profile.radius_raw),
            "area_raw": float(inlet_profile.area_raw),
        },
        "outlet": {
            "center_raw": outlet_profile.center_raw.astype(float).tolist(),
            "normal_raw": outlet_profile.normal_raw.astype(float).tolist(),
            "radius_raw": float(outlet_profile.radius_raw),
            "area_raw": float(outlet_profile.area_raw),
        },
        "source_face_ids": source_face_ids.astype(int).tolist(),
        "cluster_summary": cluster_summary,
        "cluster_files": npz_entries,
        "face_cluster_id": face_cluster_ids.astype(int).tolist(),
        "face_geodesic_distance": np.where(np.isfinite(face_geodesic_distance), face_geodesic_distance, np.nan).astype(float).tolist(),
        "interior_sampling": {
            "samples_per_cluster": int(interior_samples_per_cluster),
            "pilot_multiplier": int(interior_pilot_multiplier),
            "pilot_min_count": int(interior_pilot_min_count),
            **interior_meta,
        },
        "wall_sampling": {
            "samples_per_cluster": int(wall_samples_per_cluster),
            "strategy": "oversample_then_voxel_diverse_select",
        },
    }

    out_json = Path(output_json_path).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if wrote_plot_html:
        print(f"[OK] wrote cluster plot html to: {Path(output_html_path).resolve()}")
    print(f"[OK] wrote cluster metadata json to: {out_json}")
    for entry in npz_entries:
        print(
            "[OK] wrote cluster dataset | "
            f"cluster={entry['cluster_id']} | "
            f"wall_samples={entry['wall_samples']} | "
            f"interior_samples={entry['interior_samples']} | "
            f"path={entry['npz_path']} | "
            f"cumulative_path={entry['cumulative_npz_path']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cluster STL surface triangles by geodesic distance from inlet and save per-cluster wall/interior datasets."
    )
    parser.add_argument(
        "--closed-stl",
        required=True,
        help="Closed STL path. If inlet/outlet STL paths are omitted, sibling '*_inlet.stl' and '*_outlet.stl' are inferred.",
    )
    parser.add_argument("--inlet-stl", default="", help="Optional inlet STL path.")
    parser.add_argument("--outlet-stl", default="", help="Optional outlet STL path.")
    parser.add_argument("--num-clusters", type=int, default=8, help="Number of geodesic distance clusters.")
    parser.add_argument("--wall-samples-per-cluster", type=int, default=50000, help="Number of wall samples to save per cluster.")
    parser.add_argument("--interior-samples-per-cluster", type=int, default=100000, help="Number of interior samples to save per cluster.")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed.")
    parser.add_argument("--interior-pilot-multiplier", type=int, default=8, help="Pilot oversampling multiplier used to estimate interior cluster volumes.")
    parser.add_argument("--interior-pilot-min-count", type=int, default=800000, help="Minimum number of pilot interior points.")
    parser.add_argument("--output-dir", default="", help="Directory for cluster_XX.npz files.")
    parser.add_argument("--output-html", default="", help="Optional output HTML plot path.")
    parser.add_argument("--output-json", default="", help="Output JSON metadata path.")
    args = parser.parse_args()

    closed_path = Path(args.closed_stl).resolve()
    stem = closed_path.stem
    default_output_dir = closed_path.with_name(f"{stem}_geodesic_cluster_data")
    default_html = closed_path.with_name(f"{stem}_geodesic_clusters.html")
    default_json = closed_path.with_name(f"{stem}_geodesic_clusters.json")

    build_cluster_dataset(
        closed_stl_path=str(closed_path),
        inlet_stl_path=str(args.inlet_stl).strip() or None,
        outlet_stl_path=str(args.outlet_stl).strip() or None,
        num_clusters=int(args.num_clusters),
        wall_samples_per_cluster=int(args.wall_samples_per_cluster),
        interior_samples_per_cluster=int(args.interior_samples_per_cluster),
        output_dir=str(Path(args.output_dir).resolve()) if str(args.output_dir).strip() else str(default_output_dir),
        output_html_path=str(Path(args.output_html).resolve()) if str(args.output_html).strip() else str(default_html),
        output_json_path=str(Path(args.output_json).resolve()) if str(args.output_json).strip() else str(default_json),
        seed=int(args.seed),
        interior_pilot_multiplier=int(args.interior_pilot_multiplier),
        interior_pilot_min_count=int(args.interior_pilot_min_count),
    )


if __name__ == "__main__":
    main()
