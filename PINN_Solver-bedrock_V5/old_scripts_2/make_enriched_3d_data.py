import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy import sparse
from scipy.sparse.linalg import eigsh


# ----------------------------
# geometry utilities
# ----------------------------
def normalize_points(xyz: np.ndarray, center: np.ndarray, scale: float) -> np.ndarray:
    return (xyz - center[None, :]) * scale


def load_mesh(path: str) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Could not load a trimesh from {path}")
    return mesh


def compute_normalization_from_closed_mesh(closed_mesh: trimesh.Trimesh):
    verts = np.asarray(closed_mesh.vertices, dtype=np.float64)
    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    center = 0.5 * (bbox_min + bbox_max)
    extents = bbox_max - bbox_min
    scale = 1.0 / float(np.max(extents))
    return center.astype(np.float32), float(scale)


# ----------------------------
# sampling
# ----------------------------
def sample_surface_points(mesh: trimesh.Trimesh, n: int, seed: int = 0) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(pts, dtype=np.float32)


def sample_interior_points(mesh: trimesh.Trimesh, n: int, seed: int = 0, chunk_size: int = 200000) -> np.ndarray:
    """
    Rejection sample points inside a closed watertight mesh.
    """
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32)

    rng = np.random.default_rng(seed)
    bounds = mesh.bounds.astype(np.float32)
    mins = bounds[0]
    maxs = bounds[1]

    collected = []
    total = 0

    while total < n:
        batch_n = max(chunk_size, int(1.5 * (n - total)))
        xyz = rng.uniform(low=mins, high=maxs, size=(batch_n, 3)).astype(np.float32)
        inside = mesh.contains(xyz)
        xyz_inside = xyz[inside]
        if xyz_inside.shape[0] > 0:
            need = n - total
            take = min(need, xyz_inside.shape[0])
            collected.append(xyz_inside[:take])
            total += take

    return np.concatenate(collected, axis=0).astype(np.float32)


# ----------------------------
# graph Laplacian enrichment
# ----------------------------
def build_knn_graph_laplacian(
    xyz: np.ndarray,
    k: int = 16,
    heat_scale: float | None = None,
    symmetrize: bool = True,
) -> sparse.csr_matrix:
    """
    Build a weighted kNN graph and return the symmetric normalized Laplacian:
        L = I - D^{-1/2} W D^{-1/2}
    """
    n = xyz.shape[0]
    tree = cKDTree(xyz)

    # query k+1 because the first neighbor is the point itself
    dists, nbrs = tree.query(xyz, k=k + 1)
    dists = dists[:, 1:]   # remove self
    nbrs = nbrs[:, 1:]     # remove self

    if heat_scale is None:
        # robust global scale from kth-neighbor distances
        sigma = np.median(dists[:, -1])
        sigma = max(float(sigma), 1.0e-8)
    else:
        sigma = float(heat_scale)

    weights = np.exp(-(dists ** 2) / (2.0 * sigma ** 2)).astype(np.float32)

    row_idx = np.repeat(np.arange(n), k)
    col_idx = nbrs.reshape(-1)
    val = weights.reshape(-1)

    W = sparse.coo_matrix((val, (row_idx, col_idx)), shape=(n, n)).tocsr()

    if symmetrize:
        W = 0.5 * (W + W.T)

    deg = np.asarray(W.sum(axis=1)).reshape(-1)
    deg = np.maximum(deg, 1.0e-12)

    d_inv_sqrt = 1.0 / np.sqrt(deg)
    D_inv_sqrt = sparse.diags(d_inv_sqrt)

    I = sparse.identity(n, format="csr", dtype=np.float32)
    L = I - D_inv_sqrt @ W @ D_inv_sqrt
    return L.tocsr()


def compute_spectral_features(
    xyz: np.ndarray,
    n_features: int = 10,
    knn_k: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the first n_features nontrivial eigenvectors of the normalized graph Laplacian.
    Returns:
        eigvals_nontrivial: (n_features,)
        phi: (N, n_features)
    """
    # +1 to include the trivial constant eigenvector, which we drop
    n_eigs_total = n_features + 1

    L = build_knn_graph_laplacian(xyz=xyz, k=knn_k)

    # smallest magnitude eigenvalues
    eigvals, eigvecs = eigsh(L, k=n_eigs_total, which="SM")

    # sort ascending
    order = np.argsort(eigvals)
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # drop trivial first eigenvector
    eigvals_nontrivial = eigvals[1 : n_features + 1].astype(np.float32)
    phi = eigvecs[:, 1 : n_features + 1].astype(np.float32)

    # standardize each feature column
    phi_mean = phi.mean(axis=0, keepdims=True)
    phi_std = phi.std(axis=0, keepdims=True)
    phi_std = np.maximum(phi_std, 1.0e-8)
    phi = (phi - phi_mean) / phi_std

    return eigvals_nontrivial, phi


# ----------------------------
# dataset builder
# ----------------------------
def build_enriched_dataset_from_split_stls(
    split_info_json: str,
    out_npz: str,
    n_inside: int = 70000,
    n_wall: int = 20000,
    n_inlet: int = 5000,
    n_outlet: int = 5000,
    n_spectral: int = 10,
    knn_k: int = 16,
    seed: int = 0,
):
    """
    Builds one NPZ with:
      xyz_raw            : (N, 3)
      xyz_norm           : (N, 3)
      spectral_features  : (N, n_spectral)
      enriched_features  : (N, 3 + n_spectral)  # xyz_norm + phi
      point_type         : (N,)
      eigvals            : (n_spectral,)
      center_raw         : (3,)
      scale              : scalar
    """
    with open(split_info_json, "r", encoding="utf-8") as f:
        info = json.load(f)

    closed_stl = str(info["closed_stl"])
    wall_stl = str(info["wall_stl"])
    inlet_stl = str(info["inlet_stl"])
    outlet_stl = str(info["outlet_stl"])

    closed_mesh = load_mesh(closed_stl)
    wall_mesh = load_mesh(wall_stl)
    inlet_mesh = load_mesh(inlet_stl)
    outlet_mesh = load_mesh(outlet_stl)

    center, scale = compute_normalization_from_closed_mesh(closed_mesh)

    # sample raw points
    xyz_inside_raw = sample_interior_points(closed_mesh, n_inside, seed=seed + 1)
    xyz_wall_raw = sample_surface_points(wall_mesh, n_wall, seed=seed + 2)
    xyz_inlet_raw = sample_surface_points(inlet_mesh, n_inlet, seed=seed + 3)
    xyz_outlet_raw = sample_surface_points(outlet_mesh, n_outlet, seed=seed + 4)

    xyz_raw = np.concatenate(
        [xyz_wall_raw, xyz_inside_raw, xyz_inlet_raw, xyz_outlet_raw],
        axis=0,
    ).astype(np.float32)

    point_type = np.concatenate(
        [
            np.full((xyz_wall_raw.shape[0],), 1, dtype=np.int32),
            np.full((xyz_inside_raw.shape[0],), 2, dtype=np.int32),
            np.full((xyz_inlet_raw.shape[0],), 3, dtype=np.int32),
            np.full((xyz_outlet_raw.shape[0],), 4, dtype=np.int32),
        ],
        axis=0,
    )

    # normalize xyz the same way as your current pipeline
    xyz_norm = normalize_points(xyz_raw, center=center, scale=scale).astype(np.float32)

    # compute enrichment features on normalized points
    eigvals, phi = compute_spectral_features(
        xyz=xyz_norm,
        n_features=n_spectral,
        knn_k=knn_k,
    )

    # final N x (3 + n_spectral) matrix
    enriched = np.concatenate([xyz_norm, phi], axis=1).astype(np.float32)

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_path,
        xyz_raw=xyz_raw.astype(np.float32),
        xyz_norm=xyz_norm.astype(np.float32),
        spectral_features=phi.astype(np.float32),
        enriched_features=enriched.astype(np.float32),
        point_type=point_type.astype(np.int32),
        eigvals=eigvals.astype(np.float32),
        center_raw=center.astype(np.float32),
        scale=np.float32(scale),
        n_inside=np.int32(n_inside),
        n_wall=np.int32(n_wall),
        n_inlet=np.int32(n_inlet),
        n_outlet=np.int32(n_outlet),
        n_spectral=np.int32(n_spectral),
        knn_k=np.int32(knn_k),
    )

    print(f"[OK] saved enriched dataset to: {out_path}")
    print(f"[OK] xyz_raw shape           = {xyz_raw.shape}")
    print(f"[OK] spectral_features shape= {phi.shape}")
    print(f"[OK] enriched_features shape= {enriched.shape}")


def plot_xyz_from_npz(
    npz_path: str,
    out_png: str | None = None,
    key: str = "xyz_raw",
    max_points: int = 30000,
    seed: int = 0,
):
    """
    Save a simple 3D scatter plot for xyz coordinates stored in the NPZ.
    """
    data = np.load(npz_path)
    if key not in data:
        raise KeyError(f"'{key}' not found in {npz_path}. Available keys: {list(data.files)}")

    xyz = np.asarray(data[key], dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"Expected '{key}' to have shape (N, 3), got {xyz.shape}")

    if xyz.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(xyz.shape[0], size=max_points, replace=False)
        xyz_plot = xyz[idx]
    else:
        xyz_plot = xyz

    npz_file = Path(npz_path)
    if out_png is None:
        out_png = str(npz_file.with_name(f"{npz_file.stem}_{key}.png"))

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(
        xyz_plot[:, 0],
        xyz_plot[:, 1],
        xyz_plot[:, 2],
        c=xyz_plot[:, 2],
        cmap="viridis",
        s=1.5,
        alpha=0.7,
        linewidths=0,
    )
    ax.set_title(f"{key} point cloud")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_box_aspect(np.ptp(xyz_plot, axis=0))
    fig.colorbar(scatter, ax=ax, pad=0.08, shrink=0.8, label="z")
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"[OK] saved xyz plot to: {out_png}")


if __name__ == "__main__":
    out_npz = "/home/parsa/projects/physicsnemo-sym/data/enriched/CASE2_embo_4p3T_enriched_100k_13d.npz"
    build_enriched_dataset_from_split_stls(
        split_info_json="/home/parsa/projects/physicsnemo-sym/data/stl/CASE2_embo_4p3T_split_info.json",
        out_npz=out_npz,
        n_inside=70000,
        n_wall=20000,
        n_inlet=5000,
        n_outlet=5000,
        n_spectral=10,   # xyz(3) + phi(10) = 13 dims total
        knn_k=16,
        seed=1234,
    )
    plot_xyz_from_npz(npz_path=out_npz, key="xyz_raw", max_points=30000, seed=1234)
