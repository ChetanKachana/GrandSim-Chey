"""
CubeSat detumbling simulation (B-dot control).

This is an adapted version of `chaosstabilization.py` from:
https://github.com/ChetanKachana/CheysResearch

Key adjustments for this project:
- Uses non-interactive `Agg` backend (no `plt.show()`).
- Saves plots to the project's `results/` directory via the runner.
- Exposes a programmatic API (`run_detumble_sim`) for reuse/testing.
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
class DetumbleConfig:
    # Inertia tensor (kg*m^2)
    Ixx: float = 0.015
    Iyy: float = 0.015
    Izz: float = 0.003

    # B-dot controller gain (tuned for the simplified B-field model)
    k_bdot: float = 5e4

    # Magnetorquer saturation limit (A*m^2)
    max_dipole: float = 0.2

    # Simulation settings
    orbits: float = 3.0
    dt: float = 10.0  # [s] solver output spacing

    # Initial tumbling rates [rad/s]
    initial_omega: tuple[float, float, float] = (0.2, -0.15, 0.3)


class CubeSatDetumbleSimulator:
    def __init__(self, J: np.ndarray, k_bdot: float, max_dipole: float = 0.1):
        self.J = np.asarray(J, dtype=float)
        self.invJ = np.linalg.inv(self.J)
        self.k_bdot = float(k_bdot)
        self.max_dipole = float(max_dipole)

    def get_inertial_b_field(self, t: float) -> np.ndarray:
        """
        Simplified time-varying Earth's magnetic field.

        Assumes a 90-minute LEO, mimicking changing field direction/strength.
        """

        orbital_period = 5400.0  # 90 minutes [s]
        omega_orbit = 2.0 * np.pi / orbital_period
        B0 = 3e-5  # ~30 microTesla average magnitude

        Bx = B0 * np.cos(omega_orbit * t)
        By = B0 * np.sin(omega_orbit * t)
        Bz = B0 * 0.5 * np.sin(2.0 * omega_orbit * t)
        return np.array([Bx, By, Bz], dtype=float)

    @staticmethod
    def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
        """Convert quaternion [q0,q1,q2,q3] to a direction cosine matrix."""

        q0, q1, q2, q3 = q
        return np.array(
            [
                [1 - 2 * (q2**2 + q3**2), 2 * (q1 * q2 + q0 * q3), 2 * (q1 * q3 - q0 * q2)],
                [2 * (q1 * q2 - q0 * q3), 1 - 2 * (q1**2 + q3**2), 2 * (q2 * q3 + q0 * q1)],
                [2 * (q1 * q3 + q0 * q2), 2 * (q2 * q3 - q0 * q1), 1 - 2 * (q1**2 + q2**2)],
            ],
            dtype=float,
        )

    def equations_of_motion(self, t: float, state: np.ndarray) -> np.ndarray:
        """
        State ordering: [q0,q1,q2,q3, wx,wy,wz]
        """

        q = state[0:4]
        omega = state[4:7]

        # Normalize quaternion to prevent integration drift.
        q = q / np.linalg.norm(q)
        q0, q1, q2, q3 = q
        wx, wy, wz = omega

        # Quaternion kinematics
        Omega_mat = np.array(
            [
                [0.0, -wx, -wy, -wz],
                [wx, 0.0, wz, -wy],
                [wy, -wz, 0.0, wx],
                [wz, wy, -wx, 0.0],
            ],
            dtype=float,
        )
        dq_dt = 0.5 * (Omega_mat @ q)

        # Magnetic field in body frame
        B_inertial = self.get_inertial_b_field(t)
        R_IB = self.quaternion_to_rotation_matrix(q)  # inertial -> body
        B_body = R_IB @ B_inertial

        # Approximate B_dot in body frame: B_dot = -omega x B
        B_dot_body = -np.cross(omega, B_body)

        # B-dot control law: commanded dipole m = -k * B_dot
        m = -self.k_bdot * B_dot_body
        m = np.clip(m, -self.max_dipole, self.max_dipole)

        # Control torque: tau = m x B
        tau_ctrl = np.cross(m, B_body)

        # Rigid body Euler dynamics: dw/dt = J^{-1}(tau - omega x (J*omega))
        gyroscopic_torque = np.cross(omega, self.J @ omega)
        dw_dt = self.invJ @ (tau_ctrl - gyroscopic_torque)

        return np.concatenate((dq_dt, dw_dt))


def run_detumble_sim(
    config: DetumbleConfig = DetumbleConfig(),
    *,
    save_dir: Optional[str] = None,
    save_prefix: str = "detumble",
) -> solve_ivp:
    """
    Run the B-dot detumbling simulation.

    If `save_dir` is provided, saves a plot:
    - `{save_prefix}_angular_rates.png`
    """

    Ixx, Iyy, Izz = config.Ixx, config.Iyy, config.Izz
    J = np.diag([Ixx, Iyy, Izz])
    sim = CubeSatDetumbleSimulator(J=J, k_bdot=config.k_bdot, max_dipole=config.max_dipole)

    orbital_period = 5400.0  # matches get_inertial_b_field
    t_final = float(config.orbits) * orbital_period

    # Initial state: identity quaternion + initial tumbling rates.
    state0 = [1.0, 0.0, 0.0, 0.0] + list(config.initial_omega)
    t_eval = np.arange(0.0, t_final, config.dt)

    sol = solve_ivp(
        sim.equations_of_motion,
        (0.0, t_final),
        state0,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-9,
        atol=1e-12,
    )

    if not sol.success:
        raise RuntimeError(f"Detumble integration failed: {sol.message}")

    # Plot angular rates
    times_mins = sol.t / 60.0
    omegas = sol.y[4:7, :]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(times_mins, np.degrees(omegas[0, :]), label=r"$\omega_x$ (Roll rate)", color="r", linewidth=1.5)
    ax.plot(times_mins, np.degrees(omegas[1, :]), label=r"$\omega_y$ (Pitch rate)", color="g", linewidth=1.5)
    ax.plot(times_mins, np.degrees(omegas[2, :]), label=r"$\omega_z$ (Yaw rate)", color="b", linewidth=1.5)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("CubeSat B-Dot Detumbling Stabilization")
    ax.set_xlabel("Time (Minutes)")
    ax.set_ylabel("Angular Velocity (Degrees/sec)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, f"{save_prefix}_angular_rates.png"), dpi=300)
    plt.close(fig)

    return sol

