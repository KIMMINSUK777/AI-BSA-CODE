import os
import json
import numpy as np
import trimesh
from collections import defaultdict, deque


def unit(v):
    n = np.linalg.norm(v)
    return v / (n + 1e-12)


def weld_vertices(vertices, faces, decimals=6):
    rounded = np.round(vertices, decimals=decimals)
    unique_map = {}
    new_vertices = []
    old_to_new = np.empty(len(vertices), dtype=np.int64)

    for i, v in enumerate(rounded):
        key = tuple(v.tolist())
        if key not in unique_map:
            unique_map[key] = len(new_vertices)
            new_vertices.append(vertices[i])
        old_to_new[i] = unique_map[key]

    new_faces = old_to_new[faces]
    new_vertices = np.asarray(new_vertices, dtype=np.float64)
    return new_vertices, new_faces


def triangle_area_and_normal(v0, v1, v2):
    e1 = v1 - v0
    e2 = v2 - v0
    cross = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(cross)
    normal = unit(cross)
    return area, normal


def build_face_adjacency(faces):
    edge_to_faces = defaultdict(list)
    for fi, tri in enumerate(faces):
        edges = [
            tuple(sorted((int(tri[0]), int(tri[1])))),
            tuple(sorted((int(tri[1]), int(tri[2])))),
            tuple(sorted((int(tri[2]), int(tri[0])))),
        ]
        for e in edges:
            edge_to_faces[e].append(fi)

    adj = defaultdict(list)
    for edge, flist in edge_to_faces.items():
        if len(flist) == 2:
            a, b = flist
            adj[a].append(b)
            adj[b].append(a)
    return adj


def connected_components(face_ids, adjacency):
    face_ids = set(face_ids)
    seen = set()
    comps = []

    for f in face_ids:
        if f in seen:
            continue
        q = deque([f])
        seen.add(f)
        comp = []

        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in adjacency[cur]:
                if nb in face_ids and nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        comps.append(comp)

    return comps


def find_left_port_patches(
    stl_path,
    weld_decimals=6,
    x_band_ratio=0.08,
    normal_x_threshold=0.7,
    min_patch_faces=20,
):
    mesh = trimesh.load_mesh(stl_path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

    raw_vertices = np.asarray(mesh.vertices)
    raw_faces = np.asarray(mesh.faces)

    vertices, faces = weld_vertices(raw_vertices, raw_faces, decimals=weld_decimals)

    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)
    extents = bbox_max - bbox_min
    center = 0.5 * (bbox_min + bbox_max)
    scale = 1.0 / float(np.max(extents))

    tri_centers = []
    tri_normals = []
    tri_areas = []

    for tri in faces:
        v0, v1, v2 = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
        area, normal = triangle_area_and_normal(v0, v1, v2)
        tri_areas.append(area)
        tri_normals.append(normal)
        tri_centers.append((v0 + v1 + v2) / 3.0)

    tri_centers = np.asarray(tri_centers)
    tri_normals = np.asarray(tri_normals)
    tri_areas = np.asarray(tri_areas)

    x_min = bbox_min[0]
    x_max = bbox_max[0]
    x_band = x_min + x_band_ratio * (x_max - x_min)

    # candidate faces near far-left and roughly facing x direction
    candidate_face_ids = []
    for i in range(len(faces)):
        cx = tri_centers[i, 0]
        nx = abs(tri_normals[i, 0])
        if cx <= x_band and nx >= normal_x_threshold:
            candidate_face_ids.append(i)

    adjacency = build_face_adjacency(faces)
    comps = connected_components(candidate_face_ids, adjacency)

    patches = []
    for pid, comp in enumerate(comps):
        if len(comp) < min_patch_faces:
            continue

        comp = np.asarray(comp, dtype=np.int64)
        areas = tri_areas[comp]
        area_sum = float(np.sum(areas))

        centers = tri_centers[comp]
        normals = tri_normals[comp]

        weighted_center = np.sum(centers * areas[:, None], axis=0) / (np.sum(areas) + 1e-12)
        weighted_normal = unit(np.sum(normals * areas[:, None], axis=0))

        patches.append({
            "id": pid,
            "num_faces": int(len(comp)),
            "area": area_sum,
            "center": weighted_center.tolist(),
            "normal": weighted_normal.tolist(),
            "x_mean": float(weighted_center[0]),
        })

    patches = sorted(patches, key=lambda p: p["center"][0])

    result = {
        "stl_path": stl_path,
        "bounds_min": bbox_min.tolist(),
        "bounds_max": bbox_max.tolist(),
        "extents": extents.tolist(),
        "center": center.tolist(),
        "scale": float(scale),
        "candidate_left_patches": patches,
        "suggested_port_0": patches[0] if len(patches) > 0 else None,
        "suggested_port_1": patches[1] if len(patches) > 1 else None,
    }
    return result


if __name__ == "__main__":
    stl_path = "/home/parsa/projects/physicsnemo-sym/data/stl/CASE2_embo_4p3T.stl"
    out_json = "/home/parsa/projects/physicsnemo-sym/data/stl/CASE2_embo_4p3T_left_ports.json"

    result = find_left_port_patches(
        stl_path=stl_path,
        weld_decimals=6,
        x_band_ratio=0.10,         # try 0.08 / 0.10 / 0.12
        normal_x_threshold=0.65,   # try 0.6 / 0.7
        min_patch_faces=10,        # lower if needed
    )

    print(json.dumps(result, indent=2))

    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nSaved: {out_json}")