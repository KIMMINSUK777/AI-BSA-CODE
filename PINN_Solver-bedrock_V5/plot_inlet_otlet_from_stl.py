import os
import json
import numpy as np
import trimesh
import plotly.graph_objects as go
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


def find_left_ports(stl_path, weld_decimals=6, x_band_ratio=0.10, normal_x_threshold=0.65, min_patch_faces=10):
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
            "num_faces": int(len(comp)),
            "area": area_sum,
            "center": weighted_center.tolist(),
            "normal": weighted_normal.tolist(),
        })

    # take the leftmost two
    patches = sorted(patches, key=lambda p: p["center"][0])

    if len(patches) < 2:
        raise RuntimeError("Could not find at least two left-side patches.")

    left_two = patches[:2]

    # user rule:
    # lower y -> inlet
    # higher y -> outlet
    left_two_by_y = sorted(left_two, key=lambda p: p["center"][1])

    inlet = left_two_by_y[0]
    outlet = left_two_by_y[1]

    result = {
        "stl_path": stl_path,
        "bounds_min": bbox_min.tolist(),
        "bounds_max": bbox_max.tolist(),
        "extents": extents.tolist(),
        "center": center.tolist(),
        "scale": float(scale),
        "candidate_left_patches": patches,
        "inlet": inlet,
        "outlet": outlet,
    }
    return mesh, result


def make_sphere(center, radius, color, name):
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


def make_arrow(center, direction, length, color, name):
    direction = unit(direction)
    end = center + direction * length
    return go.Scatter3d(
        x=[center[0], end[0]],
        y=[center[1], end[1]],
        z=[center[2], end[2]],
        mode="lines+markers",
        line=dict(color=color, width=8),
        marker=dict(size=4, color=color),
        name=name,
    )


if __name__ == "__main__":
    STL_PATH = "/home/parsa/projects/physicsnemo-sym/data/stl/removed_inlet_outlet/case2_0_version2.stl"
    OUT_JSON = "/home/parsa/projects/physicsnemo-sym/data/stl/removed_inlet_outlet/case2_0_version2_inlet_outlet_auto.json"
    OUT_HTML = "/home/parsa/projects/physicsnemo-sym/data/stl/removed_inlet_outlet/case2_0_version2_inlet_outlet_auto.html"

    mesh, result = find_left_ports(STL_PATH)

    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)

    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)

    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    max_extent = float(np.max(bbox_max - bbox_min))

    sphere_radius = 0.02 * max_extent
    arrow_length = 0.08 * max_extent

    inlet_center = np.array(result["inlet"]["center"], dtype=float)
    inlet_normal = np.array(result["inlet"]["normal"], dtype=float)

    outlet_center = np.array(result["outlet"]["center"], dtype=float)
    outlet_normal = np.array(result["outlet"]["normal"], dtype=float)

    mesh_trace = go.Mesh3d(
        x=verts[:, 0],
        y=verts[:, 1],
        z=verts[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        color="lightblue",
        opacity=0.35,
        name="STL",
        flatshading=True,
    )

    fig = go.Figure(data=[
        mesh_trace,
        make_sphere(inlet_center, sphere_radius, "red", "inlet"),
        make_sphere(outlet_center, sphere_radius, "orange", "outlet"),
        make_arrow(inlet_center, inlet_normal, arrow_length, "red", "inlet_normal"),
        make_arrow(outlet_center, outlet_normal, arrow_length, "orange", "outlet_normal"),
        go.Scatter3d(
            x=[inlet_center[0], outlet_center[0]],
            y=[inlet_center[1], outlet_center[1]],
            z=[inlet_center[2], outlet_center[2]],
            mode="markers+text",
            marker=dict(size=7, color=["red", "orange"]),
            text=["inlet", "outlet"],
            textposition="top center",
            name="labels",
        ),
    ])

    fig.update_layout(
        title="Automatic inlet/outlet detection from left-most patches",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, b=0, t=40),
    )

    fig.write_html(OUT_HTML)
    # fig.show()

    print(json.dumps(result, indent=2))
    print(f"Saved JSON: {OUT_JSON}")
    print(f"Saved HTML: {OUT_HTML}")