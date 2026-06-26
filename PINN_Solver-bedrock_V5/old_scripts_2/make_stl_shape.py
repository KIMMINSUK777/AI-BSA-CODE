import argparse
from pathlib import Path

import numpy as np
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def set_axes_equal(ax, bounds):
    x_min, y_min, z_min = bounds[0]
    x_max, y_max, z_max = bounds[1]
    ranges = np.array([x_max - x_min, y_max - y_min, z_max - z_min], dtype=float)
    centers = np.array([(x_max + x_min) / 2, (y_max + y_min) / 2, (z_max + z_min) / 2], dtype=float)
    radius = max(ranges) / 2.0
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)


def render_mesh(mesh, out_png, elev=20, azim=35):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    vertices = mesh.vertices
    faces = mesh.faces
    tris = vertices[faces]

    collection = Poly3DCollection(tris, linewidths=0.03, alpha=1.0)
    collection.set_facecolor((0.55, 0.72, 0.88, 1.0))
    collection.set_edgecolor((0.25, 0.25, 0.25, 0.20))
    ax.add_collection3d(collection)

    bounds = mesh.bounds
    set_axes_equal(ax, bounds)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('STL Geometry Preview')
    plt.tight_layout()
    fig.savefig(out_png, dpi=600, bbox_inches='tight')
    plt.close(fig)


def normalize_mesh(mesh):
    mesh = mesh.copy()
    centroid = mesh.bounding_box.centroid
    extent = mesh.bounding_box.extents
    scale = 1.0 / np.max(extent)
    mesh.apply_translation(-centroid)
    mesh.apply_scale(scale)
    return mesh, centroid, scale


def main():
    parser = argparse.ArgumentParser(description='Load an STL, save a 3D preview, and optionally save a normalized STL.')
    parser.add_argument('input_stl', type=str, help='Path to input STL file')
    parser.add_argument('--out-dir', type=str, default='stl_output', help='Output directory')
    parser.add_argument('--save-normalized', action='store_true', help='Save normalized STL centered at origin and scaled to unit box')
    args = parser.parse_args()

    input_path = Path(args.input_stl)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh = trimesh.load_mesh(input_path)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

    preview_png = out_dir / f'{input_path.stem}_preview.png'
    render_mesh(mesh, preview_png)

    info_txt = out_dir / f'{input_path.stem}_info.txt'
    with open(info_txt, 'w') as f:
        f.write(f'Input: {input_path}\n')
        f.write(f'Watertight: {mesh.is_watertight}\n')
        f.write(f'Vertices: {len(mesh.vertices)}\n')
        f.write(f'Faces: {len(mesh.faces)}\n')
        f.write(f'Bounds min: {mesh.bounds[0].tolist()}\n')
        f.write(f'Bounds max: {mesh.bounds[1].tolist()}\n')
        f.write(f'Extents: {mesh.extents.tolist()}\n')
        f.write(f'Centroid: {mesh.centroid.tolist()}\n')

    if args.save_normalized:
        norm_mesh, centroid, scale = normalize_mesh(mesh)
        norm_stl = out_dir / f'{input_path.stem}_normalized.stl'
        norm_png = out_dir / f'{input_path.stem}_normalized_preview.png'
        norm_mesh.export(norm_stl)
        render_mesh(norm_mesh, norm_png)
        with open(info_txt, 'a') as f:
            f.write('\nNormalization:\n')
            f.write(f'Translation applied: {(-centroid).tolist()}\n')
            f.write(f'Scale applied: {scale}\n')
            f.write(f'Normalized STL: {norm_stl}\n')

    print(f'Saved preview to: {preview_png}')
    print(f'Saved mesh info to: {info_txt}')
    if args.save_normalized:
        print(f'Saved normalized STL to: {norm_stl}')
        print(f'Saved normalized preview to: {norm_png}')


if __name__ == '__main__':
    main()
