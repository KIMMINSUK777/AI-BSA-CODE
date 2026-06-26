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


def extract_left_patches(
    stl_path,
    weld_decimals=6,
    x_band_ratio=0.10,
    normal_x_threshold=0.65,
    min_patch_faces=10,
):
    mesh = trimesh.load_mesh(stl_path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

    raw_vertices = np.asarray(mesh.vertices)
    raw_faces = np.asarray(mesh.faces)

    vertices, faces = weld_vertices(raw_vertices, raw_faces, decimals=weld_decimals)

    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)

    tri_centers = []
    tri_normals = []
    tri_areas = []

    for tri in faces:
        v0, v1, v2 = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
        area, normal = triangle_area_and_normal(v0, v1, v2)
        tri_centers.append((v0 + v1 + v2) / 3.0)
        tri_normals.append(normal)
        tri_areas.append(area)

    tri_centers = np.asarray(tri_centers)
    tri_normals = np.asarray(tri_normals)
    tri_areas = np.asarray(tri_areas)

    x_min = bbox_min[0]
    x_max = bbox_max[0]
    x_band = x_min + x_band_ratio * (x_max - x_min)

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
        centers = tri_centers[comp]
        normals = tri_normals[comp]

        area_sum = float(np.sum(areas))
        weighted_center = np.sum(centers * areas[:, None], axis=0) / (np.sum(areas) + 1e-12)
        weighted_normal = unit(np.sum(normals * areas[:, None], axis=0))

        patches.append({
            "id": pid,
            "face_ids": comp.tolist(),
            "num_faces": int(len(comp)),
            "area": area_sum,
            "center": weighted_center.tolist(),
            "normal": weighted_normal.tolist(),
        })

    # leftmost first
    patches = sorted(patches, key=lambda p: p["center"][0])

    if len(patches) < 2:
        raise RuntimeError("Could not find at least two left-side patches.")

    left_two = patches[:2]

    # your rule: lower y = inlet, higher y = outlet
    left_two_by_y = sorted(left_two, key=lambda p: p["center"][1])
    inlet_patch = left_two_by_y[0]
    outlet_patch = left_two_by_y[1]

    return mesh, vertices, faces, inlet_patch, outlet_patch


def submesh_from_face_ids(vertices, faces, face_ids):
    sub_faces = faces[np.asarray(face_ids, dtype=np.int64)]
    submesh = trimesh.Trimesh(vertices=vertices.copy(), faces=sub_faces.copy(), process=True)
    submesh.remove_unreferenced_vertices()
    return submesh


def export_split_stls(
    stl_path,
    out_dir=None,
    weld_decimals=6,
    x_band_ratio=0.10,
    normal_x_threshold=0.65,
    min_patch_faces=10,
):
    mesh, vertices, faces, inlet_patch, outlet_patch = extract_left_patches(
        stl_path=stl_path,
        weld_decimals=weld_decimals,
        x_band_ratio=x_band_ratio,
        normal_x_threshold=normal_x_threshold,
        min_patch_faces=min_patch_faces,
    )

    if out_dir is None:
        out_dir = os.path.dirname(stl_path)

    base = os.path.splitext(os.path.basename(stl_path))[0]

    inlet_face_ids = set(inlet_patch["face_ids"])
    outlet_face_ids = set(outlet_patch["face_ids"])
    wall_face_ids = [i for i in range(len(faces)) if i not in inlet_face_ids and i not in outlet_face_ids]

    inlet_mesh = submesh_from_face_ids(vertices, faces, list(inlet_face_ids))
    outlet_mesh = submesh_from_face_ids(vertices, faces, list(outlet_face_ids))
    wall_mesh = submesh_from_face_ids(vertices, faces, wall_face_ids)

    inlet_path = os.path.join(out_dir, f"{base}_inlet.stl")
    outlet_path = os.path.join(out_dir, f"{base}_outlet.stl")
    wall_path = os.path.join(out_dir, f"{base}_wall.stl")

    inlet_mesh.export(inlet_path)
    outlet_mesh.export(outlet_path)
    wall_mesh.export(wall_path)

    info = {
        "closed_stl": stl_path,
        "inlet_stl": inlet_path,
        "outlet_stl": outlet_path,
        "wall_stl": wall_path,
        "inlet_center": inlet_patch["center"],
        "inlet_normal": inlet_patch["normal"],
        "inlet_area": inlet_patch["area"],
        "outlet_center": outlet_patch["center"],
        "outlet_normal": outlet_patch["normal"],
        "outlet_area": outlet_patch["area"],
    }

    info_path = os.path.join(out_dir, f"{base}_split_info.json")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)

    print(json.dumps(info, indent=2))
    print(f"Saved:\n  {inlet_path}\n  {outlet_path}\n  {wall_path}\n  {info_path}")


if __name__ == "__main__":
    export_split_stls(
        stl_path="/home/parsa/projects/physicsnemo-sym/data/stl/CASE2_embo_4p3T.stl",
        out_dir="/home/parsa/projects/physicsnemo-sym/data/stl",
        weld_decimals=6,
        x_band_ratio=0.10,
        normal_x_threshold=0.65,
        min_patch_faces=10,
    )