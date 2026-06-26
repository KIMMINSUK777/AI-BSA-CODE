#!/usr/bin/env python3
"""Plot STAR-CCM PINN loss-history CSV into grouped 3x3 summary figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_CSV = (
    "/home/parsa/projects/physicsnemo-sym/outputs/"
    "train_3d_starccm_rke_all_yplus_supervised_physics_unified_enriched/"
    "starccm_pinn_loss_history.csv"
)


def available(df: pd.DataFrame, names: list[str]) -> list[str]:
    return [name for name in names if name in df.columns]


def plot_group(ax, df: pd.DataFrame, x: np.ndarray, names: list[str], title: str, description: str, logy: bool = True) -> None:
    cols = available(df, names)
    if not cols:
        ax.text(0.5, 0.5, "No matching columns", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        return
    for name in cols:
        y = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
        if logy:
            y = np.where(y > 0.0, y, np.nan)
            ax.semilogy(x, y, label=name, linewidth=1.5)
        else:
            ax.plot(x, y, label=name, linewidth=1.5)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("step")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7, loc="best")
    ax.text(
        0.01,
        0.01,
        description,
        transform=ax.transAxes,
        fontsize=7,
        va="bottom",
        ha="left",
        bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 2.5},
    )


def save_figure(path: Path, title: str, panels: list[tuple[list[str], str, str, bool]], df: pd.DataFrame) -> None:
    x = pd.to_numeric(df["step"], errors="coerce").to_numpy(dtype=float)
    fig, axes = plt.subplots(3, 3, figsize=(18, 13), constrained_layout=True)
    fig.suptitle(title, fontsize=16)
    for ax, (names, panel_title, desc, logy) in zip(axes.flat, panels):
        plot_group(ax, df, x, names, panel_title, desc, logy=logy)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[plot] wrote {path}")
    print(f"[plot] wrote {path.with_suffix('.pdf')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Path to starccm_pinn_loss_history.csv")
    parser.add_argument("--output-dir", default="", help="Defaults to the CSV directory.")
    parser.add_argument("--prefix", default="starccm_pinn_loss_history", help="Output filename prefix.")
    args = parser.parse_args()

    csv_path = Path(args.csv).expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"Loss history CSV not found: {csv_path}")
    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else csv_path.parent
    df = pd.read_csv(csv_path)
    if "step" not in df.columns:
        raise KeyError(f"{csv_path} has no 'step' column")

    overview_panels = [
        (["loss", "data", "physics", "boundary"], "Total Loss Split", "Overall objective and its major components.", True),
        (["velocity_data", "pressure_shape_data", "delta_p_data"], "Supervised Data Terms", "Label fit for velocity, pressure shape, and source pressure drop.", True),
        (["continuity", "momentum_x", "momentum_y", "momentum_z"], "Core PDE Residuals", "Continuity and RANS momentum residuals.", True),
        (["k_equation", "epsilon_equation", "energy"], "Transport Residuals", "Latent turbulence and temperature equation residuals.", True),
        (["wall_bc", "inlet_bc", "outlet_bc"], "Boundary Conditions", "No-slip wall, inlet velocity, and outlet pressure penalties.", True),
        (["temperature_reference", "turbulent_viscosity_ratio"], "Latent Regularizers", "Soft constraints for temperature and turbulent viscosity ratio.", True),
        (["physics_scale"], "Physics Warmup", "Ramp from supervised pretrain to full physics/BC loss.", False),
        (["lr"], "Learning Rate", "Scheduler trajectory.", True),
        (["elapsed_s"], "Elapsed Time", "Wall-clock progress in seconds.", False),
    ]

    residual_panels = [
        (["continuity_raw"], "Raw Continuity", "Unnormalized continuity residual.", True),
        (["momentum_x_raw", "momentum_y_raw", "momentum_z_raw"], "Raw Momentum", "Unnormalized x/y/z momentum residuals.", True),
        (["k_equation_raw", "epsilon_equation_raw", "energy_raw"], "Raw Transport", "Unnormalized turbulence and energy residuals.", True),
        (["rho_mean"], "Mean Density", "Batch mean density from temperature-dependent material law.", False),
        (["mu_mean"], "Mean Dynamic Viscosity", "Batch mean dynamic viscosity.", True),
        (["nu_t_mean", "nu_eff_mean"], "Turbulent and Effective Viscosity", "Batch mean kinematic turbulent/effective viscosity.", True),
        (["tvr_mean"], "Turbulent Viscosity Ratio", "Mean nu_t / nu.", True),
        (["temperature_mean"], "Mean Temperature", "Latent temperature decoded to Kelvin.", False),
        (["tke_mean", "tdr_mean"], "Mean k and Epsilon", "Latent turbulence level and dissipation.", True),
    ]

    save_figure(out_dir / f"{args.prefix}_overview_3x3.png", "STAR-CCM PINN Loss History - Overview", overview_panels, df)
    save_figure(out_dir / f"{args.prefix}_residuals_3x3.png", "STAR-CCM PINN Loss History - Residuals and Diagnostics", residual_panels, df)


if __name__ == "__main__":
    main()
