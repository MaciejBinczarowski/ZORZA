#!/usr/bin/env python3
"""
Demo: planowanie trajektorii unikania śmieci kosmicznych.

Scenariusz syntetyczny — satelita na orbicie referencyjnej,
jeden obiekt śmieciowy wykryty optycznie z niepewnością pomiaru.
"""

from __future__ import annotations

import numpy as np

from zorza.models.debris import DebrisObject, DebrisObservation
from zorza.models.state import RelativeState
from zorza.planning.corridor import OrbitalCorridor
from zorza.planning.trajectory_planner import PlannerConfig, TrajectoryPlanner


def build_demo_scenario() -> tuple[RelativeState, list[DebrisObject]]:
    """Satelita na orbicie ref. + śmieć zbliżający się w płaszczyźnie RTN."""
    initial = RelativeState(
        radial=0.0,
        along_track=0.0,
        cross_track=0.0,
        radial_vel=0.0,
        along_track_vel=0.0,
        cross_track_vel=0.0,
        time=0.0,
    )

    obs = DebrisObservation(
        timestamp=0.0,
        relative_position=np.array([50.0, 800.0, 30.0]),
        position_covariance=np.diag([100.0, 100.0, 100.0]) ** 2,
        debris_id="debris-001",
    )

    debris = DebrisObject.from_observation(
        obs=obs,
        horizon_s=300.0,
        mean_motion=0.0011,
        safe_radius=200.0,
    )

    return initial, [debris]


def print_plan_summary(plan) -> None:
    print(f"\n{'=' * 50}")
    print(f"Planowanie: {'SUKCES' if plan.success else 'NIEPOWODZENIE'}")
    print(f"Komunikat:  {plan.message}")
    print(f"Horyzont:   {plan.duration:.1f} s")
    print(f"Δv (szac.): {plan.total_delta_v:.6f} m/s")
    print(f"Liczba węzłów: {len(plan.nodes)}")
    print(f"{'=' * 50}")

    if plan.nodes:
        print("\nPróbka trajektorii (co 30 s):")
        print(f"{'t[s]':>8} {'R[m]':>10} {'T[m]':>10} {'N[m]':>10}")
        for node in plan.nodes[::3]:
            s = node.state
            print(
                f"{s.time:8.1f} {s.radial:10.1f} "
                f"{s.along_track:10.1f} {s.cross_track:10.1f}"
            )


def main() -> None:
    print("ZORZA — szkielet planera trajektorii")
    print("Architektura: korytarz RTN + keep-out + NLP (CasADi/IPOPT)\n")

    initial_state, debris_list = build_demo_scenario()

    config = PlannerConfig(
        horizon_s=300.0,
        dt=10.0,
        mean_motion=0.0011,
        corridor=OrbitalCorridor(
            radial_tol=500.0,
            along_track_tol=2000.0,
            cross_track_tol=500.0,
        ),
    )

    planner = TrajectoryPlanner(config)

    print("Wejście:")
    print("  Stan początkowy: R=0, T=0, N=0")
    print(f"  Śmieci: {len(debris_list)}")
    for d in debris_list:
        pos = d.position_at(0.0)
        print(f"    [{d.debris_id}] pozycja RTN={pos}, R_safe={d.safe_radius:.0f} m")

    plan = planner.plan(initial_state, debris_list)

    print_plan_summary(plan)

    # Drugi cykl — warm start
    if plan.success and len(plan.nodes) > 1:
        print("\n--- Replanning (warm start) ---")
        shifted_initial = RelativeState.from_vector(
            plan.nodes[1].state.as_vector(), time=10.0
        )
        plan2 = planner.plan(shifted_initial, debris_list, use_warm_start=True)
        print_plan_summary(plan2)


if __name__ == "__main__":
    main()
