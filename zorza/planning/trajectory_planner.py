"""
Planer trajektorii oparty na NLP (CasADi + IPOPT).

Architektura inspirowana Zhang et al. (2023):
  - dyskretyzacja stanów jako zmienne optymalizacji
  - więzy dynamiki między kolejnymi stanami
  - korytarz orbitalny + keep-out zones
  - warm start między cyklami
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from zorza.dynamics.propagator import OrbitalPropagator, PropagationConfig
from zorza.models.debris import DebrisObject
from zorza.models.state import RelativeState
from zorza.models.trajectory import TrajectoryNode, TrajectoryPlan
from zorza.planning.corridor import KeepOutZone, OrbitalCorridor
from zorza.planning.costs import CostWeights, TrajectoryCost

try:
    import casadi as ca
    HAS_CASADI = True
except ImportError:
    HAS_CASADI = False


@dataclass
class PlannerConfig:
    horizon_s: float = 300.0
    dt: float = 10.0
    mean_motion: float = 0.0011  # ~700 km LEO
    max_thrust: float = 0.01  # m/s^2
    corridor: OrbitalCorridor = field(default_factory=OrbitalCorridor)
    cost_weights: CostWeights = field(default_factory=CostWeights)
    ipopt_max_iter: int = 200
    ipopt_tol: float = 1e-4


class TrajectoryPlanner:
    """Główny planer: geometria unikania + optymalizacja sterowania."""

    def __init__(self, config: PlannerConfig | None = None) -> None:
        self.config = config or PlannerConfig()
        self._propagator = OrbitalPropagator(
            PropagationConfig(
                mean_motion=self.config.mean_motion,
                dt=self.config.dt,
            )
        )
        self._cost = TrajectoryCost(self.config.cost_weights)
        self._warm_start: TrajectoryPlan | None = None

    @property
    def num_steps(self) -> int:
        return int(self.config.horizon_s / self.config.dt)

    def plan(
        self,
        initial_state: RelativeState,
        debris_list: list[DebrisObject],
        use_warm_start: bool = True,
    ) -> TrajectoryPlan:
        keep_out = [KeepOutZone(d) for d in debris_list]

        if HAS_CASADI:
            plan = self._solve_nlp(initial_state, keep_out, use_warm_start)
        else:
            plan = self._solve_fallback(initial_state, keep_out)

        if plan.success:
            self._warm_start = plan
        return plan

    # ------------------------------------------------------------------
    # NLP (CasADi)
    # ------------------------------------------------------------------

    def _solve_nlp(
        self,
        initial_state: RelativeState,
        keep_out: list[KeepOutZone],
        use_warm_start: bool,
    ) -> TrajectoryPlan:
        cfg = self.config
        N = self.num_steps
        dt = cfg.dt
        n = cfg.mean_motion

        opti = ca.Opti()

        # Zmienne: stany (6) i sterowania (3) w każdym kroku
        X = opti.variable(6, N + 1)
        U = opti.variable(3, N)

        # Koszt
        cost = 0
        w = cfg.cost_weights
        for k in range(N):
            cost += w.fuel * ca.sumsqr(U[:, k])
            cost += w.orbit_maintenance * ca.sumsqr(X[:3, k])
            if k > 0:
                cost += w.control_smoothness * ca.sumsqr(U[:, k] - U[:, k - 1])

        opti.minimize(cost)

        # Stan początkowy
        x0 = initial_state.as_vector()
        opti.subject_to(X[:, 0] == x0)

        # Dynamika CW (symboliczna)
        for k in range(N):
            x_next = self._cw_step_symbolic(X[:, k], U[:, k], dt, n)
            opti.subject_to(X[:, k + 1] == x_next)

        # Korytarz orbitalny
        opti.subject_to(opti.bounded(-cfg.corridor.radial_tol, X[0, :], cfg.corridor.radial_tol))
        opti.subject_to(opti.bounded(-cfg.corridor.along_track_tol, X[1, :], cfg.corridor.along_track_tol))
        opti.subject_to(opti.bounded(-cfg.corridor.cross_track_tol, X[2, :], cfg.corridor.cross_track_tol))

        # Keep-out zones (soft constraint via slack — TODO: hard constraint)
        for zone in keep_out:
            for k in range(N + 1):
                t_k = initial_state.time + k * dt
                debris_pos = zone.debris.position_at(t_k)
                rel_pos = X[:3, k] - ca.DM(debris_pos)
                opti.subject_to(ca.sumsqr(rel_pos) >= zone.debris.safe_radius ** 2)

        # Limity sterowania
        opti.subject_to(opti.bounded(-cfg.max_thrust, U, cfg.max_thrust))

        # Inicjalizacja
        self._set_initial_guess(opti, X, U, initial_state, use_warm_start)

        opti.solver(
            "ipopt",
            {
                "ipopt.max_iter": cfg.ipopt_max_iter,
                "ipopt.tol": cfg.ipopt_tol,
                "ipopt.print_level": 0,
                "print_time": False,
            },
        )

        try:
            sol = opti.solve()
            return self._build_plan_from_solution(
                sol.value(X), sol.value(U), initial_state.time, success=True
            )
        except RuntimeError as exc:
            return TrajectoryPlan(success=False, message=f"IPOPT failed: {exc}")

    @staticmethod
    def _cw_step_symbolic(x, u, dt: float, n: float):
        """Jeden krok CW w CasADi."""
        t = dt
        c = ca.cos(n * t)
        s = ca.sin(n * t)

        phi = ca.MX.zeros(6, 6)
        phi[0, 0] = 4 - 3 * c
        phi[0, 3] = s / n
        phi[0, 4] = 2 * (1 - c) / n
        phi[1, 0] = 6 * (s - n * t)
        phi[1, 1] = 1
        phi[1, 3] = 2 * (c - 1) / n
        phi[1, 4] = (4 * s - 3 * n * t) / n
        phi[2, 2] = c
        phi[2, 5] = s / n
        phi[3, 0] = 3 * n * s
        phi[3, 3] = c
        phi[3, 4] = 2 * s
        phi[4, 0] = 6 * n * (c - 1)
        phi[4, 3] = -2 * s
        phi[4, 4] = 4 * c - 3
        phi[5, 2] = -n * s
        phi[5, 5] = c

        gamma = ca.MX.zeros(6, 3)
        gamma[0, 0] = 0.5 * t ** 2
        gamma[1, 1] = 0.5 * t ** 2
        gamma[2, 2] = 0.5 * t ** 2
        gamma[3, 0] = t
        gamma[4, 1] = t
        gamma[5, 2] = t

        return phi @ x + gamma @ u

    def _set_initial_guess(
        self,
        opti,
        X,
        U,
        initial_state: RelativeState,
        use_warm_start: bool,
    ) -> None:
        N = self.num_steps
        dt = self.config.dt

        if use_warm_start and self._warm_start and self._warm_start.success:
            states = self._warm_start.states_array().T
            controls = self._warm_start.controls_array().T
            if states.shape[1] == N + 1:
                opti.set_initial(X, states)
                opti.set_initial(U, controls[:, :N])
                return

        # Prosty guess: propagacja bez sterowania + lekki odsuw w N
        state = initial_state
        x_guess = np.zeros((6, N + 1))
        u_guess = np.zeros((3, N))
        x_guess[:, 0] = state.as_vector()

        for k in range(N):
            u_guess[2, k] = 1e-4  # minimalny poprzeczny thrust
            state = self._propagator.step_relative(state, u_guess[:, k], dt)
            x_guess[:, k + 1] = state.as_vector()

        opti.set_initial(X, x_guess)
        opti.set_initial(U, u_guess)

    def _build_plan_from_solution(
        self,
        X: np.ndarray,
        U: np.ndarray,
        t0: float,
        success: bool,
    ) -> TrajectoryPlan:
        cfg = self.config
        nodes: list[TrajectoryNode] = []

        for k in range(X.shape[1]):
            t = t0 + k * cfg.dt
            state = RelativeState.from_vector(X[:, k], time=t)
            control = U[:, k] if k < U.shape[1] else np.zeros(3)
            nodes.append(TrajectoryNode(time=t, state=state, control=control))

        total_dv = float(np.sum(np.linalg.norm(U, axis=0) * cfg.dt))
        return TrajectoryPlan(
            nodes=nodes,
            success=success,
            total_delta_v=total_dv,
            message="NLP solved" if success else "NLP failed",
        )

    # ------------------------------------------------------------------
    # Fallback bez CasADi (propagacja + heurystyka)
    # ------------------------------------------------------------------

    def _solve_fallback(
        self,
        initial_state: RelativeState,
        keep_out: list[KeepOutZone],
    ) -> TrajectoryPlan:
        """Prosty planer heurystyczny gdy brak CasADi."""
        cfg = self.config
        state = initial_state
        nodes = [TrajectoryNode(time=state.time, state=state, control=np.zeros(3))]

        for k in range(self.num_steps):
            control = self._heuristic_control(state, keep_out)
            state = self._propagator.step_relative(state, control, cfg.dt)
            nodes.append(
                TrajectoryNode(
                    time=state.time,
                    state=state,
                    control=control,
                )
            )

        states = np.array([n.state.as_vector() for n in nodes])
        controls = np.array([n.control for n in nodes[:-1]])
        cost = self._cost.total(states, controls)
        safe = all(z.is_safe(n.state) for z in keep_out for n in nodes)
        in_corridor = all(cfg.corridor.contains(n.state) for n in nodes)

        return TrajectoryPlan(
            nodes=nodes,
            success=safe and in_corridor,
            total_delta_v=float(np.sum(np.linalg.norm(controls, axis=1) * cfg.dt)),
            message=f"Fallback heuristic (cost={cost:.4f})",
        )

    @staticmethod
    def _heuristic_control(
        state: RelativeState,
        keep_out: list[KeepOutZone],
    ) -> np.ndarray:
        """Odsuń satelitę od najbliższego śmiecia w poprzek (oś N)."""
        control = np.zeros(3)
        pos = state.as_vector()[:3]

        for zone in keep_out:
            debris_pos = zone.debris.position_at(state.time)
            diff = pos - debris_pos
            dist = np.linalg.norm(diff)
            if dist < zone.debris.safe_radius * 2:
                direction = diff / max(dist, 1e-6)
                control += 0.005 * direction

        return np.clip(control, -0.01, 0.01)
