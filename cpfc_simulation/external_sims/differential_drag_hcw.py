"""
Differential drag HCW relative motion simulation.

Adapted from `differential_drag_hcw.py` from:
https://github.com/ChetanKachana/CheysResearch

Key adjustments for this project:
- Uses `Agg` backend and saves plots (no `plt.show()`).
- Exposes a programmatic API (`run_hcw_diff_drag`) for reuse/testing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class DiffDragHCWConfig:
    # Orbit model (circular)
    h_orbit: float = 500e3  # [m] altitude above Earth's surface
    n_orbits: int = 5

    # CubeSat properties
    m: float = 1.3  # [kg]
    Cd: float = 2.2  # [-]

    # Differential drag via different cross-sectional areas
    A_A: float = 0.01  # [m^2] Satellite A
    A_B: float = 0.04  # [m^2] Satellite B

    # Output grid
    num_points: int = 3000

    # Integration tolerances
    rtol: float = 1e-9
    atol: float = 1e-9


def atmospheric_density_exponential(h: float, *, rho0: float = 1e-12, h0: float = 500e3, H: float = 60e3) -> float:
    """Simple exponential density model around 500 km altitude."""

    return float(rho0 * np.exp(-(h - h0) / H))


def hcw_with_diff_drag(
    t: float,
    state: np.ndarray,
    *,
    n: float,
    a: float,
    m: float,
    Cd: float,
    A_A: float,
    A_B: float,
    R_earth: float,
) -> np.ndarray:
    """
    Hill-Clohessy-Wiltshire (HCW) equations with differential drag forcing.

    State: [x, y, z, xdot, ydot, zdot]
    Relative LVLH frame centered on A:
      x: radial (outward from Earth)
      y: along-track
      z: cross-track (normal to orbital plane)
    """

    x, y, z, xdot, ydot, zdot = state

    # Reference orbit radius, with small correction from radial relative position x.
    r = a + x
    h = r - R_earth

    # Circular-orbit speed at this radius
    v_circ = n * r

    rho = atmospheric_density_exponential(h)

    # Drag accelerations magnitudes for A and B.
    # Drag acts opposite the along-track direction; net relative along-track forcing
    # enters as an additive term in yddot.
    a_drag_A = 0.5 * rho * v_circ**2 * Cd * A_A / m
    a_drag_B = 0.5 * rho * v_circ**2 * Cd * A_B / m
    delta_a_y = -(a_drag_B - a_drag_A)

    # HCW base dynamics (no perturbations)
    xddot = 3.0 * n**2 * x + 2.0 * n * ydot
    yddot = -2.0 * n * xdot + delta_a_y
    zddot = -n**2 * z

    return np.array([xdot, ydot, zdot, xddot, yddot, zddot], dtype=float)


def run_hcw_diff_drag(
    config: DiffDragHCWConfig = DiffDragHCWConfig(),
    *,
    save_dir: Optional[str] = None,
    save_prefix: str = "diff_drag_hcw",
    plot_3d: bool = True,
) -> solve_ivp:
    """
    Run the differential drag HCW simulation.

    If `save_dir` is provided, saves:
    - `{save_prefix}_trajectory_3d.png` (optional)
    - `{save_prefix}_relative_distance.png`
    """

    mu_earth = 3.986004418e14  # [m^3/s^2]
    R_earth = 6371e3  # [m]
    a = R_earth + float(config.h_orbit)

    n = np.sqrt(mu_earth / a**3)
    T_orbit = 2.0 * np.pi / n
    t_final = float(config.n_orbits) * T_orbit

    # Initial conditions: co-located, co-moving.
    state0 = np.zeros(6, dtype=float)

    t_eval = np.linspace(0.0, t_final, int(config.num_points))

    def rhs(t: float, s: np.ndarray) -> np.ndarray:
        return hcw_with_diff_drag(
            t,
            s,
            n=n,
            a=a,
            m=config.m,
            Cd=config.Cd,
            A_A=config.A_A,
            A_B=config.A_B,
            R_earth=R_earth,
        )

    sol = solve_ivp(
        rhs,
        (0.0, t_final),
        state0,
        t_eval=t_eval,
        rtol=config.rtol,
        atol=config.atol,
    )

    if not sol.success:
        raise RuntimeError(f"HCW integration failed: {sol.message}")

    x, y, z = sol.y[0], sol.y[1], sol.y[2]
    rel_distance = np.sqrt(x**2 + y**2 + z**2)

    # Plot relative distance over time
    fig_d, ax_d = plt.subplots(figsize=(10, 4))
    ax_d.plot(sol.t / 3600.0, rel_distance, color="tab:blue", linewidth=1.5)
    ax_d.set_xlabel("Time [hours]")
    ax_d.set_ylabel("Relative separation |r_B - r_A| [m]")
    ax_d.set_title(f"Relative Distance over {config.n_orbits} Orbits (Differential Drag)")
    ax_d.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        fig_d.savefig(os.path.join(save_dir, f"{save_prefix}_relative_distance.png"), dpi=300)
    plt.close(fig_d)

    if plot_3d:
        # 3D trajectory plot
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(x, y, z, label="CubeSat B relative to A", color="tab:blue", linewidth=1.2)
        ax.scatter([0.0], [0.0], [0.0], color="red", s=50, label="CubeSat A (origin)")
        ax.set_xlabel("Radial x [m]")
        ax.set_ylabel("Along-track y [m]")
        ax.set_zlabel("Cross-track z [m]")
        ax.set_title(f"Relative Trajectory over {config.n_orbits} Orbits")
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            fig.savefig(os.path.join(save_dir, f"{save_prefix}_trajectory_3d.png"), dpi=300)
        plt.close(fig)

    return sol

