#!/usr/bin/env python3
"""
3D PINN trained on both physics-informed loss (Navier-Stokes + k-epsilon) 
and labeled data from ANSYS STAR-CCM+ simulations.

Deterministic steady-state incompressible flow solver.
"""

import argparse
import struct
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from physicsnemo.sym.eq.pdes.navier_stokes import NavierStokes
from physicsnemo.sym.eq.pdes.turbulence import KepsilonModel


# ==============================================================================
# Network Architecture
# ==============================================================================

class SpatialDerivativeNet(nn.Module):
    """Fast spatial derivative computation using finite differences."""
    
    def __init__(self, eps: float = 1.0e-6):
        super().__init__()
        self.eps = float(eps)
    
    def forward(
        self,
        model: nn.Module,
        coords: torch.Tensor,
        dim: int = 3,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute first and second derivatives using autodiff.
        coords shape: [N, 3] or [N, 2]
        """
        coords.requires_grad_(True)
        
        # Forward pass
        outputs = model(coords)  # [N, 5] or [N, 6] for (u, v, w, p, k) or (u, v, w, p, k, eps)
        
        u = outputs[:, 0:1]
        v = outputs[:, 1:2]
        w = outputs[:, 2:3] if dim == 3 else torch.zeros_like(u)
        p = outputs[:, 3:4]
        k = outputs[:, 4:5]
        eps = outputs[:, 5:6] if outputs.shape[1] > 5 else torch.zeros_like(k)
        
        # Compute gradients using autograd
        grads = torch.autograd.grad(
            outputs=u.sum() + v.sum() + w.sum() + p.sum() + k.sum() + eps.sum(),
            inputs=coords,
            create_graph=True,
            retain_graph=True,
        )[0]
        
        # Extract first derivatives
        du_dx = grads[:, 0:1]
        du_dy = grads[:, 1:2]
        du_dz = grads[:, 2:3] if dim == 3 else torch.zeros_like(du_dx)
        
        return {
            "u": u,
            "v": v,
            "w": w,
            "p": p,
            "k": k,
            "eps": eps,
            "du_dx": du_dx,
            "du_dy": du_dy,
            "du_dz": du_dz,
        }


class PINN3D(nn.Module):
    """3D Physics-Informed Neural Network for fluid dynamics."""
    
    def __init__(
        self,
        in_dim: int = 3,
        out_dim: int = 6,  # u, v, w, p, k, epsilon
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
        self.geometry_file = self.data_dir / "CASE4_4p3T__Study_Data_P_V00000.geo"
        
        if not self.pressure_file.exists():
            raise FileNotFoundError(f"Pressure file not found: {self.pressure_file}")
        if not self.velocity_file.exists():
            raise FileNotFoundError(f"Velocity file not found: {self.velocity_file}")
    
    def load_pressure(self) -> np.ndarray:
        """Load pressure field from EnSight binary format."""
        with open(self.pressure_file, "rb") as f:
            content = f.read()
        
        # Skip ASCII header lines
        start_idx = content.find(b'\n', content.find(b'\n') + 1) + 1
        data_bytes = content[start_idx:]
        
        # Parse as little-endian floats
        num_floats = len(data_bytes) // 4
        pressure = struct.unpack(f'<{num_floats}f', data_bytes[:num_floats * 4])
        pressure_array = np.array(pressure, dtype=np.float32)
        
        # Filter valid values
        valid_mask = (pressure_array > -100000) & (pressure_array < 500000)
        return pressure_array[valid_mask]
    
    def load_velocity(self) -> np.ndarray:
        """Load velocity field from EnSight binary format."""
        with open(self.velocity_file, "rb") as f:
            content = f.read()
        
        # Skip ASCII header lines
        start_idx = content.find(b'\n', content.find(b'\n') + 1) + 1
        data_bytes = content[start_idx:]
        
        # Parse as little-endian floats
        num_floats = len(data_bytes) // 4
        velocity = struct.unpack(f'<{num_floats}f', data_bytes[:num_floats * 4])
        velocity_array = np.array(velocity, dtype=np.float32).reshape(-1, 3)
        
        # Filter valid values (0-1000 m/s per component)
        valid_mask = np.all((velocity_array > -1000) & (velocity_array < 1000), axis=1)
        return velocity_array[valid_mask]
    
    def load_velocity_magnitude(self) -> np.ndarray:
        """Load velocity magnitude field."""
        with open(self.velocity_mag_file, "rb") as f:
            content = f.read()
        
        start_idx = content.find(b'\n', content.find(b'\n') + 1) + 1
        data_bytes = content[start_idx:]
        
        num_floats = len(data_bytes) // 4
        vel_mag = struct.unpack(f'<{num_floats}f', data_bytes[:num_floats * 4])
        vel_mag_array = np.array(vel_mag, dtype=np.float32)
        
        valid_mask = (vel_mag_array >= 0) & (vel_mag_array <= 1000)
        return vel_mag_array[valid_mask]
    
    def load_geometry_points(self) -> np.ndarray:
        """Load 3D coordinate points from geometry file."""
        with open(self.geometry_file, "rb") as f:
            content = f.read()
        
        # EnSight geo format: ASCII header + binary point data
        lines = content.split(b'\n', 20)
        # Try to extract coordinates after header
        start_idx = sum(len(line) + 1 for line in lines[:8])
        
        data_bytes = content[start_idx:]
        num_floats = len(data_bytes) // 4
        
        if num_floats < 3:
            print("[warning] Could not extract geometry points, using synthetic data")
            return None
        
        try:
            coords = struct.unpack(f'<{num_floats}f', data_bytes[:num_floats * 4])
            coords_array = np.array(coords, dtype=np.float32).reshape(-1, 3)
            return coords_array
        except Exception as e:
            print(f"[warning] Failed to load geometry: {e}")
            return None


# ==============================================================================
# Physics Residuals (Navier-Stokes + k-epsilon)
# ==============================================================================

class NavierStokesResiduals:
    """Compute Navier-Stokes residuals with k-epsilon turbulence."""
    
    def __init__(self, nu: float = 0.001, rho: float = 1.0, dim: int = 3):
        self.nu = float(nu)
        self.rho = float(rho)
        self.dim = int(dim)
        
        # k-epsilon model constants
        self.c_mu = 0.09
        self.sigma_k = 1.0
        self.sigma_epsilon = 1.3
        self.c_epsilon1 = 1.44
        self.c_epsilon2 = 1.92
    
    def turbulent_viscosity(
        self,
        k: torch.Tensor,
        epsilon: torch.Tensor,
        eps_floor: float = 1.0e-8,
    ) -> torch.Tensor:
        """nu_t = c_mu * k^2 / epsilon"""
        epsilon_safe = torch.clamp(epsilon, min=eps_floor)
        return self.c_mu * (k ** 2) / epsilon_safe
    
    def compute_residuals(
        self,
        model: nn.Module,
        interior_coords: torch.Tensor,
        dim: int = 3,
        eps_floor: float = 1.0e-8,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute physics residuals for interior points.
        
        Returns dict with keys:
            - "continuity": ∇·(u, v, w) = 0
            - "momentum_x": ρ(u∂u/∂x + v∂u/∂y + ...) + ∂p/∂x - ∂τ_ij/∂x_j = 0
            - "momentum_y", "momentum_z": similar
            - "k_equation": transport equation for turbulent kinetic energy
            - "epsilon_equation": transport equation for turbulent dissipation
        """
        interior_coords.requires_grad_(True)
        
        # Forward pass
        output = model(interior_coords)  # [N, 6]: u, v, w, p, k, epsilon
        
        u = output[:, 0:1]
        v = output[:, 1:2]
        w = output[:, 2:3] if dim == 3 else torch.zeros_like(u)
        p = output[:, 3:4]
        k = torch.clamp(output[:, 4:5], min=eps_floor)
        epsilon = torch.clamp(output[:, 5:6], min=eps_floor)
        
        # Compute gradients
        def grad_scalar(scalar_field):
            """Compute ∇f for scalar field f."""
            grad_outputs = torch.ones_like(scalar_field)
            grads = torch.autograd.grad(
                outputs=scalar_field,
                inputs=interior_coords,
                grad_outputs=grad_outputs,
                create_graph=True,
                retain_graph=True,
            )[0]
            return grads
        
        # First derivatives
        du_dcoords = grad_scalar(u)
        dv_dcoords = grad_scalar(v)
        dw_dcoords = grad_scalar(w) if dim == 3 else None
        dp_dcoords = grad_scalar(p)
        dk_dcoords = grad_scalar(k)
        deps_dcoords = grad_scalar(epsilon)
        
        du_dx = du_dcoords[:, 0:1]
        du_dy = du_dcoords[:, 1:2]
        du_dz = du_dcoords[:, 2:3] if dim == 3 else torch.zeros_like(du_dx)
        
        dv_dx = dv_dcoords[:, 0:1]
        dv_dy = dv_dcoords[:, 1:2]
        dv_dz = dv_dcoords[:, 2:3] if dim == 3 else torch.zeros_like(dv_dx)
        
        dw_dx = dw_dcoords[:, 0:1] if dim == 3 else torch.zeros_like(du_dx)
        dw_dy = dw_dcoords[:, 1:2] if dim == 3 else torch.zeros_like(du_dy)
        dw_dz = dw_dcoords[:, 2:3] if dim == 3 else torch.zeros_like(du_dz)
        
        dp_dx = dp_dcoords[:, 0:1]
        dp_dy = dp_dcoords[:, 1:2]
        dp_dz = dp_dcoords[:, 2:3] if dim == 3 else torch.zeros_like(dp_dx)
        
        dk_dx = dk_dcoords[:, 0:1]
        dk_dy = dk_dcoords[:, 1:2]
        dk_dz = dk_dcoords[:, 2:3] if dim == 3 else torch.zeros_like(dk_dx)
        
        deps_dx = deps_dcoords[:, 0:1]
        deps_dy = deps_dcoords[:, 1:2]
        deps_dz = deps_dcoords[:, 2:3] if dim == 3 else torch.zeros_like(deps_dx)
        
        # Continuity equation: ∇·u = 0
        continuity = du_dx + dv_dy + dw_dz
        
        # Turbulent viscosity
        nu_t = self.turbulent_viscosity(k, epsilon, eps_floor)
        
        # Effective viscosity
        nu_eff = self.nu + nu_t
        
        # Compute second derivatives (strain rate terms)
        d2u_dx2 = grad_scalar(du_dx)[:, 0:1]
        d2u_dy2 = grad_scalar(du_dy)[:, 1:2]
        d2u_dz2 = grad_scalar(du_dz)[:, 2:3] if dim == 3 else torch.zeros_like(d2u_dx2)
        
        d2v_dx2 = grad_scalar(dv_dx)[:, 0:1]
        d2v_dy2 = grad_scalar(dv_dy)[:, 1:2]
        d2v_dz2 = grad_scalar(dv_dz)[:, 2:3] if dim == 3 else torch.zeros_like(d2v_dx2)
        
        d2w_dx2 = grad_scalar(dw_dx)[:, 0:1] if dim == 3 else torch.zeros_like(d2u_dx2)
        d2w_dy2 = grad_scalar(dw_dy)[:, 1:2] if dim == 3 else torch.zeros_like(d2u_dy2)
        d2w_dz2 = grad_scalar(dw_dz)[:, 2:3] if dim == 3 else torch.zeros_like(d2u_dz2)
        
        # Momentum equations (Navier-Stokes)
        # ρ(u·∇u) + ∇p - ∇·(ν_eff * ∇u) = 0
        
        laplacian_u = d2u_dx2 + d2u_dy2 + d2u_dz2
        laplacian_v = d2v_dx2 + d2v_dy2 + d2v_dz2
        laplacian_w = d2w_dx2 + d2w_dy2 + d2w_dz2 if dim == 3 else torch.zeros_like(laplacian_u)
        
        convection_u = u * du_dx + v * du_dy + w * du_dz
        convection_v = u * dv_dx + v * dv_dy + w * dv_dz
        convection_w = u * dw_dx + v * dw_dy + w * dw_dz if dim == 3 else torch.zeros_like(convection_u)
        
        momentum_x = self.rho * convection_u + dp_dx - nu_eff * laplacian_u
        momentum_y = self.rho * convection_v + dp_dy - nu_eff * laplacian_v
        momentum_z = self.rho * convection_w + dp_dz - nu_eff * laplacian_w if dim == 3 else None
        
        # Production of k
        S_xx = 2 * du_dx
        S_yy = 2 * dv_dy
        S_zz = 2 * dw_dz if dim == 3 else torch.zeros_like(S_xx)
        S_xy = du_dy + dv_dx
        S_xz = du_dz + dw_dx if dim == 3 else torch.zeros_like(S_xy)
        S_yz = dv_dz + dw_dy if dim == 3 else torch.zeros_like(S_xy)
        
        S_norm_sq = S_xx**2 + S_yy**2 + S_zz**2 + 2*S_xy**2 + 2*S_xz**2 + 2*S_yz**2
        production_k = nu_t * S_norm_sq
        
        # k-epsilon equations
        d2k_dx2 = grad_scalar(dk_dx)[:, 0:1]
        d2k_dy2 = grad_scalar(dk_dy)[:, 1:2]
        d2k_dz2 = grad_scalar(dk_dz)[:, 2:3] if dim == 3 else torch.zeros_like(d2k_dx2)
        
        laplacian_k = d2k_dx2 + d2k_dy2 + d2k_dz2
        
        d2eps_dx2 = grad_scalar(deps_dx)[:, 0:1]
        d2eps_dy2 = grad_scalar(deps_dy)[:, 1:2]
        d2eps_dz2 = grad_scalar(deps_dz)[:, 2:3] if dim == 3 else torch.zeros_like(d2eps_dx2)
        
        laplacian_epsilon = d2eps_dx2 + d2eps_dy2 + d2eps_dz2
        
        # k equation: ∂k/∂t + u·∇k = ∂/∂x_j[(ν + ν_t/σ_k)∂k/∂x_j] + P_k - ε
        convection_k = u * dk_dx + v * dk_dy + w * dk_dz if dim == 3 else u * dk_dx + v * dk_dy
        diffusion_k = (self.nu + nu_t / self.sigma_k) * laplacian_k
        k_equation = convection_k - diffusion_k - production_k + epsilon
        
        # epsilon equation (simplified)
        convection_eps = u * deps_dx + v * deps_dy + w * deps_dz if dim == 3 else u * deps_dx + v * deps_dy
        diffusion_eps = (self.nu + nu_t / self.sigma_epsilon) * laplacian_epsilon
        epsilon_equation = convection_eps - diffusion_eps - self.c_epsilon1 * (epsilon / k) * production_k + self.c_epsilon2 * (epsilon**2 / k)
        
        residuals = {
            "continuity": torch.mean(continuity.abs()),
            "momentum_x": torch.mean(momentum_x.abs()),
            "momentum_y": torch.mean(momentum_y.abs()),
            "k_equation": torch.mean(k_equation.abs()),
            "epsilon_equation": torch.mean(epsilon_equation.abs()),
        }
        
        if dim == 3:
            residuals["momentum_z"] = torch.mean(momentum_z.abs())
        
        return residuals


# ==============================================================================
# Training
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train 3D PINN on both physics (Navier-Stokes) and STARCCM data"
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
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size")
    parser.add_argument("--lr", type=float, default=1.0e-4, help="Learning rate")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Hidden layer dimension")
    parser.add_argument("--num-layers", type=int, default=8, help="Number of hidden layers")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log-freq", type=int, default=50, help="Logging frequency")
    parser.add_argument(
        "--physics-weight",
        type=float,
        default=1.0,
        help="Weight for physics-informed loss",
    )
    parser.add_argument(
        "--data-weight",
        type=float,
        default=1.0,
        help="Weight for data loss (STARCCM)",
    )
    
    args = parser.parse_args()
    
    # Setup
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"[setup] device={device}, output_dir={output_dir}")
    
    # Load data
    print("[data] Loading STARCCM simulation data...")
    loader = StarCCMDataLoader(args.data_dir)
    
    try:
        pressure_data = loader.load_pressure()
        velocity_data = loader.load_velocity()
        print(f"[data] Loaded pressure: {pressure_data.shape}, velocity: {velocity_data.shape}")
    except Exception as e:
        print(f"[error] Failed to load STARCCM data: {e}")
        return
    
    # Normalize data
    pressure_min, pressure_max = pressure_data.min(), pressure_data.max()
    velocity_min, velocity_max = velocity_data.min(), velocity_data.max()
    
    pressure_norm = (pressure_data - pressure_min) / (pressure_max - pressure_min + 1.0e-12)
    velocity_norm = (velocity_data - velocity_min) / (velocity_max - velocity_min + 1.0e-12)
    
    print(
        f"[data] Pressure range: [{pressure_min:.2e}, {pressure_max:.2e}] Pa\n"
        f"[data] Velocity range: [{velocity_min:.4f}, {velocity_max:.4f}] m/s"
    )
    
    # Create synthetic interior sample points (use actual data coordinates if available)
    # For now, sample uniformly in normalized space
    n_interior = 10000
    interior_coords = np.random.uniform(-1, 1, size=(n_interior, 3)).astype(np.float32)
    interior_coords_tensor = torch.from_numpy(interior_coords).to(device)
    
    # Prepare data batches
    n_data = min(len(pressure_norm), len(velocity_norm))
    data_coords = np.random.uniform(-1, 1, size=(n_data, 3)).astype(np.float32)
    data_coords_tensor = torch.from_numpy(data_coords).to(device)
    pressure_target = torch.from_numpy(pressure_norm[:n_data]).to(device).float()
    velocity_target = torch.from_numpy(velocity_norm[:n_data]).to(device).float()
    
    # Create model
    model = PINN3D(
        in_dim=3,
        out_dim=6,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        activation="silu",
    ).to(device)
    
    print(
        f"[model] layers={args.num_layers}, hidden_dim={args.hidden_dim}, "
        f"params={sum(p.numel() for p in model.parameters()):,}"
    )
    
    # Setup optimization
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)
    physics_loss_fn = NavierStokesResiduals(nu=0.001, rho=1.0, dim=3)
    
    # Training loop
    print(f"[train] Starting training for {args.epochs} epochs...")
    t0 = time.time()
    
    history = []
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        
        # Physics loss
        physics_residuals = physics_loss_fn.compute_residuals(model, interior_coords_tensor, dim=3)
        physics_loss = sum(v for v in physics_residuals.values())
        
        # Data loss
        pred_output = model(data_coords_tensor)
        pred_pressure = pred_output[:, 3:4]  # p component
        pred_velocity = pred_output[:, 0:3]  # u, v, w
        
        data_loss_pressure = F.mse_loss(pred_pressure, pressure_target.unsqueeze(1))
        data_loss_velocity = F.mse_loss(pred_velocity, velocity_target)
        data_loss = data_loss_pressure + data_loss_velocity
        
        # Combined loss
        total_loss = args.physics_weight * physics_loss + args.data_weight * data_loss
        
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        # Logging
        if epoch == 1 or epoch % args.log_freq == 0 or epoch == args.epochs:
            elapsed = time.time() - t0
            lr = scheduler.get_last_lr()[0]
            
            row = {
                "epoch": epoch,
                "physics_loss": float(physics_loss.detach().cpu()),
                "data_loss": float(data_loss.detach().cpu()),
                "total_loss": float(total_loss.detach().cpu()),
                "continuity": float(physics_residuals["continuity"].detach().cpu()),
                "momentum_x": float(physics_residuals["momentum_x"].detach().cpu()),
                "momentum_y": float(physics_residuals["momentum_y"].detach().cpu()),
                "momentum_z": float(physics_residuals.get("momentum_z", torch.tensor(0)).detach().cpu()),
                "k_eq": float(physics_residuals["k_equation"].detach().cpu()),
                "eps_eq": float(physics_residuals["epsilon_equation"].detach().cpu()),
                "data_p": float(data_loss_pressure.detach().cpu()),
                "data_u": float(data_loss_velocity.detach().cpu()),
                "lr": lr,
                "elapsed_s": elapsed,
            }
            history.append(row)
            
            print(
                f"[epoch {epoch:4d}/{args.epochs}] "
                f"loss={row['total_loss']:.4e} "
                f"physics={row['physics_loss']:.4e} "
                f"data={row['data_loss']:.4e} "
                f"cont={row['continuity']:.3e} "
                f"lr={lr:.2e}"
            )
    
    # Save checkpoint
    ckpt_path = output_dir / "model_final.pth"
    torch.save(model.state_dict(), ckpt_path)
    print(f"[train] Saved checkpoint to {ckpt_path}")
    
    # Save history
    import json
    history_path = output_dir / "history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[train] Saved history to {history_path}")
    
    print(f"[train] Training completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
