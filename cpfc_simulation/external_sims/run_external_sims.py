"""
Runner for external/legacy simulation demos.

Usage:
  python -m cpfc_simulation.external_sims.run_external_sims --sim detumble
  python -m cpfc_simulation.external_sims.run_external_sims --sim diff-drag
  python -m cpfc_simulation.external_sims.run_external_sims --sim both
"""

from __future__ import annotations

import argparse
import os
from dataclasses import replace

from cpfc_simulation.external_sims.chaosstabilization import DetumbleConfig, run_detumble_sim
from cpfc_simulation.external_sims.differential_drag_hcw import DiffDragHCWConfig, run_hcw_diff_drag


def _default_results_dir() -> str:
    return os.path.join(os.path.dirname(__file__), "..", "..", "results")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run external simulation demos (legacy scripts adapted).")
    parser.add_argument("--sim", choices=["detumble", "diff-drag", "both"], default="both", help="Which sim to run.")
    parser.add_argument("--out", default=None, help="Output directory (default: ./results).")

    # Detumble overrides (only used for --sim detumble/both)
    parser.add_argument("--k-bdot", type=float, default=None, help="B-dot controller gain override.")
    parser.add_argument("--max-dipole", type=float, default=None, help="Magnetorquer saturation override [A*m^2].")
    parser.add_argument("--dt", type=float, default=None, help="Detumble output spacing [s].")
    parser.add_argument("--orbits", type=float, default=None, help="Detumble simulation duration in orbits.")

    # Differential drag overrides (only used for --sim diff-drag/both)
    parser.add_argument("--h-orbit", type=float, default=None, help="Orbit altitude for differential drag [m].")
    parser.add_argument("--n-orbits", type=int, default=None, help="Number of orbits to simulate for HCW.")
    parser.add_argument("--A-A", type=float, default=None, help="Drag area of Satellite A [m^2].")
    parser.add_argument("--A-B", type=float, default=None, help="Drag area of Satellite B [m^2].")
    parser.add_argument("--m", type=float, default=None, help="Mass for both satellites [kg].")
    parser.add_argument("--Cd", type=float, default=None, help="Drag coefficient [-].")

    args = parser.parse_args()

    save_dir = args.out if args.out is not None else _default_results_dir()
    os.makedirs(save_dir, exist_ok=True)

    if args.sim in ("detumble", "both"):
        cfg = DetumbleConfig()
        if args.k_bdot is not None:
            cfg = replace(cfg, k_bdot=args.k_bdot)
        if args.max_dipole is not None:
            cfg = replace(cfg, max_dipole=args.max_dipole)
        if args.dt is not None:
            cfg = replace(cfg, dt=args.dt)
        if args.orbits is not None:
            cfg = replace(cfg, orbits=args.orbits)

        run_detumble_sim(config=cfg, save_dir=save_dir, save_prefix="detumble")

    if args.sim in ("diff-drag", "both"):
        cfg = DiffDragHCWConfig()
        if args.h_orbit is not None:
            cfg = replace(cfg, h_orbit=args.h_orbit)
        if args.n_orbits is not None:
            cfg = replace(cfg, n_orbits=args.n_orbits)
        if args.A_A is not None:
            cfg = replace(cfg, A_A=args.A_A)
        if args.A_B is not None:
            cfg = replace(cfg, A_B=args.A_B)
        if args.m is not None:
            cfg = replace(cfg, m=args.m)
        if args.Cd is not None:
            cfg = replace(cfg, Cd=args.Cd)

        run_hcw_diff_drag(config=cfg, save_dir=save_dir, save_prefix="diff_drag_hcw", plot_3d=True)


if __name__ == "__main__":
    main()

