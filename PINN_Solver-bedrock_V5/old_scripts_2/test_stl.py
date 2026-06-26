import os
import json
import math
import numpy as np
import trimesh
from collections import defaultdict, deque


def unit_vector(v):
    n = np.linalg.norm(v)
    if n < 1e-12:
        return v
    return v / n


def polygon_area_3d(points, normal):
    """
    Compute area of a 3D planar polygon by projecting onto dominant plane.
    points: (N, 3) ordered polygon vertices
    normal: plane normal
    """
    normal = unit_vector(normal)
    ax = np.argmax(np.abs(normal))  # dominant axis

    if ax == 0:  # project to yz
        pts = points[:, [1, 2]]
    elif ax == 1:  # project to xz
        pts = points[:, [0, 2]]
    else:  # project to xy
        pts = points[:, [0, 1]]

    x = pts[:, 0]
    y = pts[:, 1]
    area2 = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    area_proj = 0.5 * abs(area2)

    # correct projected area back to 3D area
    cos_term = abs(normal[ax])
    if cos_term < 1e-12:
        return area_proj
    return area_proj / cos_term


def order_loop_vertices(edges):
    """
    edges: list of (a, b) undirected edges belonging to one loop component
    return ordered list of vertex indices for the loop
    """
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)

    start = next(iter(adj))
    ordered = [start]
    prev = None
    curr = start

    while True:
        nbrs = adj[curr]
        nxt_candidates = [n for n in nbrs if n != prev]
        if not nxt_candidates:
            break
        nxt = nxt_candidates[0]
        if nxt == start:
            break
        ordered.append(nxt)
        prev, curr = curr, nxt

        if len(ordered) > len(adj) + 5:
            break

    return ordered


def connected_edge_components(edges):
    """
    edges: list of tuple(int, int)
    returns list of edge lists, grouped by connected component
    """
    vertex_to_edges = defaultdict(list)
    for i, (a, b) in enumerate(edges):
        vertex_to_edges[a].append(i)
        vertex_to_edges[b].append(i)

    visited = set()
    comps = []

    for i in range(len(edges)):
        if i in visited:
            continue
        q = deque([i])
        visited.add(i)
        comp_ids = []

        while q:
            eid = q.popleft()
            comp_ids.append(eid)
            a, b = edges[eid]
            for v in (a, b):
                for ne in vertex_to_edges[v]:
                    if ne not in visited:
                        visited.add(ne)
                        q.append(ne)

        comps.append([edges[j] for j in comp_ids])

    return comps


def fit_plane(points):
    """
    Fit plane with SVD. Returns centroid, normal.
    """
    centroid = points.mean(axis=0)
    X = points - centroid
    _, _, vh = np.linalg.svd(X, full_matrices=False)
    normal = vh[-1]
    normal = unit_vector(normal)
    return centroid, normal


def extract_openings_from_stl(stl_path):
    mesh = trimesh.load_mesh(stl_path, process=False)

    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

    verts = mesh.vertices
    faces = mesh.faces

    # basic mesh info
    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    bbox_center = 0.5 * (bbox_min + bbox_max)
    extents = bbox_max - bbox_min
    max_extent = float(np.max(extents))
    scale = 1.0 / max_extent if max_extent > 0 else 1.0

    info = {
        "stl_path": stl_path,
        "num_vertices": int(len(verts)),
        "num_faces": int(len(faces)),
        "watertight": bool(mesh.is_watertight),
        "euler_number": int(mesh.euler_number),
        "surface_area": float(mesh.area),
        "volume": float(mesh.volume) if mesh.is_watertight else None,
        "bounds_min": bbox_min.tolist(),
        "bounds_max": bbox_max.tolist(),
        "center": bbox_center.tolist(),
        "extents": extents.tolist(),
        "scale": scale,
        "openings": []
    }

    # count face edges
    edge_count = defaultdict(int)
    for tri in faces:
        tri_edges = [
            tuple(sorted((tri[0], tri[1]))),
            tuple(sorted((tri[1], tri[2]))),
            tuple(sorted((tri[2], tri[0]))),
        ]
        for e in tri_edges:
            edge_count[e] += 1

    # boundary edges appear only once
    boundary_edges = [e for e, c in edge_count.items() if c == 1]
    info["num_boundary_edges"] = int(len(boundary_edges))

    if len(boundary_edges) == 0:
        return info

    # group boundary edges into connected loops/components
    comps = connected_edge_components(boundary_edges)

    for cid, comp_edges in enumerate(comps):
        vidx = sorted(set([a for e in comp_edges for a in e] + [b for e in comp_edges for b in e]))
        pts = verts[vidx]

        if len(pts) < 3:
            continue

        center, normal = fit_plane(pts)

        # order boundary loop to estimate area
        ordered_vidx = order_loop_vertices(comp_edges)
        if len(ordered_vidx) >= 3:
            ordered_pts = verts[ordered_vidx]
            area = polygon_area_3d(ordered_pts, normal)
        else:
            area = 0.0

        eq_radius = math.sqrt(area / math.pi) if area > 0 else 0.0

        # singular values help assess "planarity"
        X = pts - pts.mean(axis=0)
        _, s, _ = np.linalg.svd(X, full_matrices=False)
        planarity = float(s[-1] / (s[0] + 1e-12)) if len(s) >= 3 else None

        info["openings"].append({
            "id": cid,
            "num_boundary_edges": int(len(comp_edges)),
            "num_vertices": int(len(vidx)),
            "center": center.tolist(),
            "normal": normal.tolist(),
            "area": float(area),
            "equivalent_radius": float(eq_radius),
            "planarity_score": planarity,   # smaller is more planar
        })

    # sort by area descending
    info["openings"] = sorted(info["openings"], key=lambda x: x["area"], reverse=True)
    return info


if __name__ == "__main__":
    stl_path = "/home/parsa/projects/physicsnemo-sym/data/stl/CASE2_embo_4p3T.stl"
    out_json = "/home/parsa/projects/physicsnemo-sym/data/stl/CASE2_embo_4p3T_info.json"

    info = extract_openings_from_stl(stl_path)

    print(json.dumps(info, indent=2))

    with open(out_json, "w") as f:
        json.dump(info, f, indent=2)

    print(f"\nSaved: {out_json}")