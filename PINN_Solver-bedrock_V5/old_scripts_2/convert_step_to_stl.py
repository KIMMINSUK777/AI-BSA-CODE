#!/usr/bin/env python3
"""Convert STEP/STP geometry to STL using cadquery."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a STEP/STP file to STL using cadquery tessellation.")
    parser.add_argument("step", help="Input STEP/STP file.")
    parser.add_argument("--output-stl", default="", help="Output STL path. Defaults to sibling .stl.")
    parser.add_argument("--tolerance", type=float, default=1.0e-3)
    args = parser.parse_args()

    try:
        import cadquery as cq
    except Exception as exc:
        raise ImportError("This converter requires cadquery: python -m pip install cadquery") from exc

    step_path = Path(args.step).expanduser().resolve()
    if not step_path.exists():
        raise FileNotFoundError(f"STEP file not found: {step_path}")
    out_path = Path(args.output_stl).expanduser().resolve() if args.output_stl else step_path.with_suffix(".stl")

    shape = cq.importers.importStep(str(step_path))
    vertices, faces = shape.val().tessellate(float(args.tolerance))
    verts = np.asarray([[v.x, v.y, v.z] for v in vertices], dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=verts, faces=tris, process=False)
    mesh.merge_vertices()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_path))
    print(f"[OK] wrote {out_path}")
    print(f"[mesh] vertices={mesh.vertices.shape[0]} faces={mesh.faces.shape[0]} watertight={mesh.is_watertight}")


if __name__ == "__main__":
    main()
