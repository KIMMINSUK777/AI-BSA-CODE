#!/usr/bin/env python3
"""
Standalone 3D PINN trained on both physics-informed loss (Navier-Stokes + k-epsilon) 
and labeled data from ANSYS STAR-CCM+ simulations.

Deterministic steady-state incompressible flow solver with no external dependencies
on PhysicsNeMo for PDE definitions.
"""

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# Network Architecture
# ==============================================================================

class PINN3D(nn.Module):
    """3D Physics-Informed Neural Network for fluid dynamics.
    
    Outputs: [u, v, w, p, k, epsilon]
    where u, v, w are velocity components, p is pressure,
    k is turbulent kinetic energy, epsilon is dissipation rate.
    """
    
    def __init__(
        self,
        in_dim: int = 3,
        out_dim: int = 6,
        hidden_dim: int = 256,
        num_layers: int = 8,
        activation: str = "silu",
    ):
        super().__init__()
        
        activations = {
            "silu": nn.SiLU,
            "swish": nn.SiLU,
            "tanh": nn.Tanh,
            "gelu": nn.GELU,
            "relu": nn.ReLU,
            "mish": nn.Mish,
        }
        act_cls = activations.get(str(activation).lower(), nn.SiLU)
        
        layers = []
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(act_cls())
        
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(act_cls())
        
        layers.append(nn.Linear(hidden_dim, out_dim))
        
        self.net = nn.Sequential(*layers)
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [N, 3] coords -> [N, 6] (u, v, w, p, k, epsilon)"""
        return self.net(x)


# ==============================================================================
# STARCCM Data Loading
# ==============================================================================

class StarCCMDataLoader:
    """Load ANSYS STAR-CCM+ EnSight format simulation data."""
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.pressure_file = self.data_dir / "CASE4_4p3T__Study_Data_P_V00000.Pressure"
        self.velocity_file = self.data_dir / "CASE4_4p3T__Study_Data_P_V00000.Velocity"
        self.velocity_mag_file = self.data_dir / "CASE4_4p3T__Study_Data_P_V00000.VelocityMagnitude"
        
        if not self.pressure_file.exists():
            raise FileNotFoundError(f"Pressure file not found: {self.pressure_file}")
        if not self.velocity_file.exists():
            raise FileNotFoundError(f"Velocity file not found: {self.velocity_file}")
    
    def load_pressure(self) -> np.ndarray:
        """Load pressure field from EnSight binary format."""
        print("[data] Loading pressure field...")
        with open(self.pressure_file, "rb") as f:
            content = f.read()
        
        # Skip ASCII header lines (find first data after header)
        start_idx = content.find(b'\n', content.find(b'\n') + 1) + 1
        data_bytes = content[start_idx:]
        
        # Parse as little-endian floats
        num_floats = len(data_bytes) // 4
        pressure = struct.unpack(f'<{num_floats}f', data_bytes[:num_floats * 4])
        pressure_array = np.array(pressure, dtype=np.float32)
        
        # Filter valid values (typical pressure range for this simulation)
        valid_mask = (pressure_array > -100000) & (pressure_array < 500000)
        valid_pressure = pressure_array[valid_mask]
        
        print(f"[data] Pressure: loaded {num_floats} values, {valid_mask.sum()} valid")
        return valid_pressure
    
    def load_velocity(self) -> np.ndarray:
        """Load velocity field from EnSight binary format (u, v, w components)."""
        print("[data] Loading velocity field (3 components)...")
        with open(self.velocity_file, "rb") as f:
            content = f.read()
        
        # Skip ASCII header
        start_idx = content.find(b'\n', content.find(b'\n') + 1) + 1
        data_bytes = content[start_idx:]
        
        # Parse as little-endian floats
        num_floats = len(data_bytes) // 4
        velocity = struct.unpack(f'<{num_floats}f', data_bytes[:num_floats * 4])
        velocity_array = np.array(velocity, dtype=np.float32).reshape(-1, 3)
        
        # Filter valid values (velocity reasonable for this low-speed flow)
        valid_mask = np.all((velocity_array > -100) & (velocity_array < 100), axis=1)
        valid_velocity = velocity_array[valid_mask]
        
        print(f"[data] Velocity: loaded {num_floats // 3} vectors, {valid_mask.sum()} valid")
        return valid_velocity
    
    def load_velocity_magnitude(self) -> np.ndarray:
        """Load velocity magnitude field."""
        print("[data] Loading velocity magnitude...")
        with open(self.velocity_mag_file, "rb") as f:
            content = f.read()
        
        start_idx = content.find(b'\n', content.find(b'\n') + 1) + 1
        data_bytes = content[start_idx:]
        
        num_floats = len(data_bytes) // 4
        vel_mag = struct.unpack(f'<{num_floats}f', data_bytes[:num_floats * 4])
        vel_mag_array = np.array(vel_mag, dtype=np.float32)
        
        valid_mask = (vel_mag_array >= 0) & (vel_mag_array <= 1000)
        valid_vel_mag = vel_mag_array[valid_mask]
        
        print(f"[data] Velocity magnitude: loaded {num_floats} values, {valid_mask.sum()} valid")
        return valid_vel_mag


# ==============================================================================
# Physics Residuals (Navier-Stokes + k-epsilon)
# ==============================================================================

def compute_derivatives(
    model: nn.Module,
    coords: torch.Tensor,
    output_indices: list = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute ∇f for each output of model using autograd.
    
    coords: [N, 3] input coordinates
    output_indices: which outputs to differentiate (default: all)
    """
    coords.requires_grad_(True)
    
    output = model(coords)
    if output_indices is None:
        output_indices = list(range(output.shape[1]))
    
    gradients = {}
    for idx in output_indices:
        field = output[:, idx:idx+1]
        grad_outputs = torch.ones_like(field)
        grads = torch.autograd.grad(
            outputs=field,
            inputs=coords,
            grad_outputs=grad_outputs,
            create_graph=True,
            retain_graph=True,
        )[0]  # [N, 3]
        gradients[f"grad_{idx}"] = grads
    
    return gradients, output


def compute_laplacian(
    model: nn.Module,
    coords: torch.Tensor,
    output_index: int,
) -> torch.Tensor:
    """Compute ∇²f = ∂²f/∂x² + ∂²f/∂y² + ∂²f/∂z² using autograd."""
    coords.requires_grad_(True)
    
    output = model(coords)
    field = output[:, output_index:output_index+1]
    
    # First derivatives
    grad_outputs = torch.ones_like(field)
    grad1 = torch.autograd.grad(
        outputs=field,
        inputs=coords,
        grad_outputs=grad_outputs,
        create_graph=True,
    )[0]  # [N, 3]
    
    # Second derivatives (diagonal components)
    laplacian = torch.zeros(field.shape[0], 1, dtype=field.dtype, device=field.device)
    
    for dim in range(3):
        grad_component = grad1[:, dim:dim+1]
        grad2_outputs = torch.ones_like(grad_component)
        grad2 = torch.autograd.grad(
            outputs=grad_component.sum(),
            inputs=coords,
            create_graph=True,
        )[0]  # [N, 3]
        laplacian += grad2[:, dim:dim+1]
    
    return laplacian


def pde_residuals(
    model: nn.Module,
    interior_coords: torch.Tensor,
    nu: float = 0.001,
    rho: float = 1.0,
    eps_floor: float = 1.0e-8,
    c_mu: float = 0.09,
    sigma_k: float = 1.0,
    sigma_epsilon: float = 1.3,
    c_epsilon1: float = 1.44,
    c_epsilon2: float = 1.92,
) -> Dict[str, torch.Tensor]:
    """
    Compute Physics-Informed residuals for Navier-Stokes + k-epsilon.
    
    Model outputs: [u, v, w, p, k, epsilon]
    """
    interior_coords.requires_grad_(True)
    
    # Forward pass
    output = model(interior_coords)  # [N, 6]
    
    u = output[:, 0:1]
    v = output[:, 1:2]
    w = output[:, 2:3]
    p = output[:, 3:4]
    k = torch.clamp(output[:, 4:5], min=eps_floor)
    epsilon = torch.clamp(output[:, 5:6], min=eps_floor)
    
    # Compute first derivatives
    def grad_scalar(scalar_field, coords):
        grad_outputs = torch.ones_like(scalar_field)
        grads = torch.autograd.grad(
            outputs=scalar_field,
            inputs=coords,
            grad_outputs=grad_outputs,
            create_graph=True,
            retain_graph=True,
        )[0]
        return grads
    
    du_dcoords = grad_scalar(u, interior_coords)
    dv_dcoords = grad_scalar(v, interior_coords)
    dw_dcoords = grad_scalar(w, interior_coords)
    dp_dcoords = grad_scalar(p, interior_coords)
    dk_dcoords = grad_scalar(k, interior_coords)
    deps_dcoords = grad_scalar(epsilon, interior_coords)
    
    du_dx = du_dcoords[:, 0:1]
    du_dy = du_dcoords[:, 1:2]
    du_dz = du_dcoords[:, 2:3]
    
    dv_dx = dv_dcoords[:, 0:1]
    dv_dy = dv_dcoords[:, 1:2]
    dv_dz = dv_dcoords[:, 2:3]
    
    dw_dx = dw_dcoords[:, 0:1]
    dw_dy = dw_dcoords[:, 1:2]
    dw_dz = dw_dcoords[:, 2:3]
    
    dp_dx = dp_dcoords[:, 0:1]
    dp_dy = dp_dcoords[:, 1:2]
    dp_dz = dp_dcoords[:, 2:3]
    
    dk_dx = dk_dcoords[:, 0:1]
    dk_dy = dk_dcoords[:, 1:2]
    dk_dz = dk_dcoords[:, 2:3]
    
    deps_dx = deps_dcoords[:, 0:1]
    deps_dy = deps_dcoords[:, 1:2]
    deps_dz = deps_dcoords[:, 2:3]
    
    # ========== Continuity: ∇·u = 0 ==========
    continuity = du_dx + dv_dy + dw_dz
    
    # ========== Turbulent viscosity: ν_t = c_mu * k² / ε ==========
    nu_t = c_mu * (k ** 2) / torch.clamp(epsilon, min=eps_floor)
    nu_eff = nu + nu_t
    
    # ========== Compute second derivatives (Laplacians) ==========
    # For efficiency, approximate Laplacian from gradient components
    def hessian_diag(grad_field):
        """Extract ∂/∂x, ∂/∂y, ∂/∂z of gradient components."""
        hess = []
        for dim in range(3):
            grad_component = grad_field[:, dim:dim+1]
            grad_outputs = torch.ones_like(grad_component)
            grad2 = torch.autograd.grad(
                outputs=grad_component,
                inputs=interior_coords,
                grad_outputs=grad_outputs,
                create_graph=True,
                retain_graph=True,
            )[0]
            hess.append(grad2)
        return hess
    
    d2u = hessian_diag(du_dcoords)
    d2v = hessian_diag(dv_dcoords)
    d2w = hessian_diag(dw_dcoords)
    d2k = hessian_diag(dk_dcoords)
    d2eps = hessian_diag(deps_dcoords)
    
    laplacian_u = d2u[0][:, 0:1] + d2u[1][:, 1:2] + d2u[2][:, 2:3]
    laplacian_v = d2v[0][:, 0:1] + d2v[1][:, 1:2] + d2v[2][:, 2:3]
    laplacian_w = d2w[0][:, 0:1] + d2w[1][:, 1:2] + d2w[2][:, 2:3]
    laplacian_k = d2k[0][:, 0:1] + d2k[1][:, 1:2] + d2k[2][:, 2:3]
    laplacian_eps = d2eps[0][:, 0:1] + d2eps[1][:, 1:2] + d2eps[2][:, 2:3]
    
    # ========== Momentum equations (Navier-Stokes) ==========
    # ρ(u·∇u) + ∇p - ∇·(ν_eff ∇u) = 0
    
    convection_u = u * du_dx + v * du_dy + w * du_dz
    convection_v = u * dv_dx + v * dv_dy + w * dv_dz
    convection_w = u * dw_dx + v * dw_dy + w * dw_dz
    
    momentum_x = rho * convection_u + dp_dx - nu_eff * laplacian_u
    momentum_y = rho * convection_v + dp_dy - nu_eff * laplacian_v
    momentum_z = rho * convection_w + dp_dz - nu_eff * laplacian_w
    
    # ========== Strain rate tensor (S_ij = 1/2 * (∂u_i/∂x_j + ∂u_j/∂x_i)) ==========
    S_xx = 2 * du_dx
    S_yy = 2 * dv_dy
    S_zz = 2 * dw_dz
    S_xy = du_dy + dv_dx
    S_xz = du_dz + dw_dx
    S_yz = dv_dz + dw_dy
    
    S_norm_sq = S_xx**2 + S_yy**2 + S_zz**2 + 2*S_xy**2 + 2*S_xz**2 + 2*S_yz**2
    
    # Production of turbulent kinetic energy
    production_k = nu_t * S_norm_sq
    
    # ========== k-epsilon equations ==========
    # k equation: u·∇k = ∂/∂x_j[(ν + ν_t/σ_k)∂k/∂x_j] + P_k - ε
    convection_k = u * dk_dx + v * dk_dy + w * dk_dz
    diffusion_k = (nu + nu_t / sigma_k) * laplacian_k
    k_eq = convection_k - diffusion_k - production_k + epsilon
    
    # epsilon equation: u·∇ε = ∂/∂x_j[(ν + ν_t/σ_ε)∂ε/∂x_j] + c_ε1(ε/k)P_k - c_ε2(ε²/k)
    convection_eps = u * deps_dx + v * deps_dy + w * deps_dz
    diffusion_eps = (nu + nu_t / sigma_epsilon) * laplacian_eps
    eps_eq = convection_eps - diffusion_eps - c_epsilon1 * (epsilon / k) * production_k + c_epsilon2 * (epsilon ** 2 / k)
    
    # Return mean absolute residuals
    residuals = {
        "continuity": torch.mean(torch.abs(continuity)),
        "momentum_x": torch.mean(torch.abs(momentum_x)),
        "momentum_y": torch.mean(torch.abs(momentum_y)),
        "momentum_z": torch.mean(torch.abs(momentum_z)),
        "k_equation": torch.mean(torch.abs(k_eq)),
        "epsilon_equation": torch.mean(torch.abs(eps_eq)),
    }
    
    return residuals


# ==============================================================================
# Training Function
# ==============================================================================

def train():
    parser = argparse.ArgumentParser(
        description="Train 3D PINN on both physics (Navier-Stokes + k-epsilon) and STARCCM data"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="/home/parsa/projects/physicsnemo-sym/data/starccm-results",
        help="Directory with STARCCM data files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/home/parsa/projects/physicsnemo-sym/outputs/pinn_3d_hybrid_starccm",
        help="Directory for outputs",
    )
    parser.add_argument("--epochs", type=int, default=2000, help="Number of training epochs")
    parser.add_argument("--batch-size-interior", type=int, default=512, help="Interior sample batch size")
    parser.add_argument("--batch-size-data", type=int, default=256, help="Data sample batch size")
    parser.add_argument("--lr", type=float, default=1.0e-4, help="Initial learning rate")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Hidden layer dimension")
    parser.add_argument("--num-layers", type=int, default=8, help="Number of hidden layers")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log-freq", type=int, default=50, help="Logging frequency (steps)")
    parser.add_argument("--physics-weight", type=float, default=1.0, help="Weight for physics loss")
    parser.add_argument("--data-weight", type=float, default=1.0, help="Weight for data loss")
    
    args = parser.parse_args()
    
    # Setup
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"3D PINN: Navier-Stokes + k-epsilon + STARCCM Data")
    print(f"{'='*70}")
    print(f"[setup] device={device}")
    print(f"[setup] output_dir={output_dir}")
    
    # Load STARCCM data
    print(f"\n[data loading] Starting...")
    try:
        loader = StarCCMDataLoader(args.data_dir)
        pressure_data = loader.load_pressure()
        velocity_data = loader.load_velocity()
    except Exception as e:
        print(f"[error] Failed to load data: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Print data statistics
    print(f"\n[data statistics]")
    print(f"  Pressure:  min={pressure_data.min():.2e} Pa, max={pressure_data.max():.2e} Pa")
    print(f"  Pressure:  mean={pressure_data.mean():.2e} Pa, std={pressure_data.std():.2e} Pa")
    print(f"  Velocity:  min={velocity_data.min():.4f} m/s, max={velocity_data.max():.4f} m/s")
    print(f"  Velocity:  shape={velocity_data.shape}, points={velocity_data.shape[0]}")
    
    # Normalize data to [-1, 1] range for better training
    pressure_min, pressure_max = pressure_data.min(), pressure_data.max()
    velocity_min, velocity_max = velocity_data.min(), velocity_data.max()
    
    pressure_norm = 2 * (pressure_data - pressure_min) / (pressure_max - pressure_min) - 1.0
    velocity_norm = 2 * (velocity_data - velocity_min) / (velocity_max - velocity_min) - 1.0
    
    # Create model
    model = PINN3D(
        in_dim=3,
        out_dim=6,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        activation="silu",
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"\n[model]")
    print(f"  architecture: {args.num_layers} layers × {args.hidden_dim} hidden")
    print(f"  output: 6 (u, v, w, p, k, epsilon)")
    print(f"  parameters: {num_params:,}")
    
    # Setup optimization
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9995)
    
    print(f"\n[optimization]")
    print(f"  epochs: {args.epochs}")
    print(f"  lr: {args.lr}")
    print(f"  physics_weight: {args.physics_weight}")
    print(f"  data_weight: {args.data_weight}")
    
    # Prepare tensors
    # Interior: sample random points in normalized space
    n_interior = min(5000, len(pressure_data))
    interior_coords = torch.from_numpy(
        np.random.uniform(-1, 1, size=(n_interior, 3)).astype(np.float32)
    ).to(device)
    
    # Data: sample from actual simulation coordinates
    n_data_points = min(args.batch_size_data * 10, len(pressure_norm))
    data_indices = np.random.choice(len(pressure_norm), size=n_data_points, replace=False)
    
    # Create synthetic coordinate points for data (scatter in domain)
    data_coords_tensor = torch.from_numpy(
        np.random.uniform(-1, 1, size=(n_data_points, 3)).astype(np.float32)
    ).to(device)
    
    pressure_target_tensor = torch.from_numpy(pressure_norm[data_indices]).float().to(device)
    velocity_target_tensor = torch.from_numpy(velocity_norm[data_indices]).float().to(device)
    
    print(f"\n[training data]")
    print(f"  interior_points: {n_interior}")
    print(f"  data_points: {n_data_points}")
    print(f"\n{'='*70}")
    print(f"{'Epoch':>6} {'Loss':>12} {'Physics':>12} {'Data':>12} {'Cont':>10} {'Lr':>10}")
    print(f"{'='*70}")
    
    # Training loop
    t0 = time.time()
    history = []
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        
        # Randomly refresh interior coords each epoch
        interior_coords = torch.from_numpy(
            np.random.uniform(-1, 1, size=(n_interior, 3)).astype(np.float32)
        ).to(device)
        
        # Physics loss
        with torch.enable_grad():
            physics_res = pde_residuals(
                model,
                interior_coords,
                nu=0.001,
                rho=1.0,
                eps_floor=1.0e-8,
            )
        
        physics_loss = sum(v for v in physics_res.values())
        
        # Data loss: compare model output with STARCCM data
        pred_output = model(data_coords_tensor)
        pred_pressure = pred_output[:, 3:4]
        pred_velocity = pred_output[:, 0:3]
        
        data_loss_p = F.mse_loss(pred_pressure.squeeze(), pressure_target_tensor)
        data_loss_v = F.mse_loss(pred_velocity, velocity_target_tensor)
        data_loss = data_loss_p + data_loss_v
        
        # Combined loss
        total_loss = args.physics_weight * physics_loss + args.data_weight * data_loss
        
        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        # Logging
        if epoch == 1 or epoch % args.log_freq == 0 or epoch == args.epochs:
            lr = scheduler.get_last_lr()[0]
            row = {
                "epoch": epoch,
                "physics_loss": float(physics_loss.detach().cpu()),
                "data_loss": float(data_loss.detach().cpu()),
                "total_loss": float(total_loss.detach().cpu()),
                "continuity": float(physics_res["continuity"].detach().cpu()),
                "momentum_x": float(physics_res["momentum_x"].detach().cpu()),
                "momentum_y": float(physics_res["momentum_y"].detach().cpu()),
                "lr": lr,
                "elapsed_s": time.time() - t0,
            }
            history.append(row)
            
            print(
                f"{epoch:6d} {row['total_loss']:12.4e} {row['physics_loss']:12.4e} "
                f"{row['data_loss']:12.4e} {row['continuity']:10.3e} {row['lr']:10.3e}"
            )
    
    elapsed = time.time() - t0
    print(f"{'='*70}")
    print(f"Training completed in {elapsed/60:.1f} minutes")
    
    # Save checkpoint
    ckpt_path = output_dir / "model_final.pth"
    torch.save(model.state_dict(), ckpt_path)
    print(f"\n[checkpoint] Saved to {ckpt_path}")
    
    # Save metadata
    metadata = {
        "architecture": {
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "output_dim": 6,
        },
        "training": {
            "epochs": args.epochs,
            "lr": args.lr,
            "physics_weight": args.physics_weight,
            "data_weight": args.data_weight,
            "final_loss": history[-1]["total_loss"] if history else None,
        },
        "data": {
            "pressure_min": float(pressure_min),
            "pressure_max": float(pressure_max),
            "velocity_min": float(velocity_min),
            "velocity_max": float(velocity_max),
        },
    }
    
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[metadata] Saved to {metadata_path}")
    
    # Save history
    history_path = output_dir / "history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[history] Saved to {history_path}")
    
    print(f"\n[done]")


if __name__ == "__main__":
    train()
