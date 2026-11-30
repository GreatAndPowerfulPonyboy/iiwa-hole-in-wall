"""The single success criterion: a dense re-check of the trajectory on a 1 ms
grid with the wall at its true position, using scene.min_distance (the
shared distance function).  A trajectory passes if the minimum signed
distance is >= 0 and every window is honoured.

The re-check also records diagnostics that do not affect the verdict: the
peak finite-difference joint acceleration, whether the worst collision falls
inside a crossing window or in transit, and the pair of geometries at the
minimum distance.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .scene import Scene, min_distance, set_state
from .sequences import Sequence

RECHECK_DT = 1e-3
RECHECK_CAP = 0.1      # m; min_signed_distance is reported capped at this
# Planners that box the window (kto, gcs-box, iris-gcs) can put the path on the box corner,
# exactly tol from q*, so the 2-norm exceeds tol by rounding alone (1e-16 rad seen).
WINDOW_SLACK = 1e-9    # rad, window_excess at or below this honours the window


@dataclass
class Recheck:
    """Result of the dense re-check.

    Attributes
    ----------
    passed : bool
        Collision free and every window honoured.
    collision_free : bool
        Minimum signed distance >= 0 on the grid.
    windows_ok : bool
        Within tol of q*_i throughout every window, up to WINDOW_SLACK.
    min_signed_distance : float
        Meters, capped at the re-check cap.
    t_min : float
        Time of the minimum, seconds.
    window_excess : float
        Max over windows of ||q - q*||_2 - tol in radians (<= WINDOW_SLACK is ok).
    path_length : float
        Sum of 2-norm steps over the free joints, radians.
    peak_joint_vel : float
        Largest per-joint finite-difference speed on the grid, rad/s.
    peak_joint_accel : float
        Largest per-joint second difference on the grid divided by dt^2,
        rad/s^2 (0 with fewer than three samples).  At a velocity kink of a
        C0 path this is the jump in velocity over dt, so it grows as dt
        shrinks; it is finite and grid-independent only for C1 paths.
    collision_phase : {"window", "transit"} or None
        Where the minimum falls when it is negative: inside some crossing
        window [t_i - delta_i, t_i + delta_i] or outside all of them; None
        when collision free.
    min_distance_pair : list of str or None
        The two geometries at the minimum: an arm body name
        (``iiwa_link_k``) and a wall box (``wall<i>_box<j>``) or a second
        arm body; None when nothing is closer than the cap.
    n_samples : int
        Grid points.
    elapsed : float
        Seconds the re-check took.
    """

    passed: bool
    collision_free: bool
    windows_ok: bool
    min_signed_distance: float
    t_min: float
    window_excess: float          # max over windows of ||q - q*||_2 - tol (<= WINDOW_SLACK is ok)
    path_length: float            # sum of 2-norm steps over the free joints, rad
    peak_joint_vel: float         # rad/s, finite difference on the grid
    n_samples: int
    elapsed: float
    peak_joint_accel: float = 0.0
    collision_phase: str | None = None
    min_distance_pair: list[str] | None = None
    extras: dict = field(default_factory=dict)


def closest_pair(scene: Scene, q: np.ndarray, wall_y: float, cap: float = RECHECK_CAP) -> list[str] | None:
    """Return the names of the two geometries at the minimum of `scene.min_distance`, or None beyond `cap`.

    Arm geometries are named by their body (``iiwa_link_k``), wall boxes by
    their geometry name (``wall<i>_box<j>``).
    """
    set_state(scene, q, wall_y)
    qo = scene.scene_graph.get_query_output_port().Eval(scene.sg_context)
    insp = scene.scene_graph.model_inspector()
    best, pair = cap, None
    for p in qo.ComputeSignedDistancePairwiseClosestPoints(cap):
        if (p.id_A in scene.robot_ids or p.id_B in scene.robot_ids) and p.distance < best:
            best, pair = p.distance, (p.id_A, p.id_B)
    if pair is None:
        return None

    def name(gid):
        if gid in scene.robot_ids:
            return scene.plant.GetBodyFromFrameId(insp.GetFrameId(gid)).name()
        return insp.GetName(gid).split("::")[-1]          # drop the model-instance scope
    return [name(g) for g in pair]


def recheck(q_of_t: Callable[[float], np.ndarray], seq: Sequence, scene: Scene,
            dt: float = RECHECK_DT, cap: float = RECHECK_CAP) -> Recheck:
    """Re-check a trajectory densely with the wall at its true position.

    Parameters
    ----------
    q_of_t : callable
        ``q_of_t(t) -> ndarray, shape (7,)``, the full joint vector in
        radians for t in [0, seq.T] seconds.
    seq : Sequence
        The problem.
    scene : Scene
        The prismatic-wall scene of `seq`.
    dt : float
        Grid step in seconds.
    cap : float
        Distance cap in meters for `scene.min_distance`.

    Returns
    -------
    Recheck
    """
    t0 = time.perf_counter()
    wall_y = seq.wall_y_of_t()
    ts = np.arange(0.0, seq.T + dt / 2, dt)
    qs = np.array([q_of_t(t) for t in ts])
    d = np.array([min_distance(scene, q, wall_y(t), cap=cap) for q, t in zip(qs, ts)])
    k = int(np.argmin(d))
    free_q = qs[:, list(scene.free_joints)]
    excess = -np.inf
    for c in seq.crossings:
        mask = (ts >= c.t - c.delta) & (ts <= c.t + c.delta)
        dev = np.linalg.norm(free_q[mask] - scene.q_free(c.q_star), axis=1) if mask.any() else np.array([np.inf])
        excess = max(excess, float(dev.max() - c.tol))
    steps = np.linalg.norm(np.diff(free_q, axis=0), axis=1)
    peak_v = float((np.abs(np.diff(free_q, axis=0)) / dt).max()) if len(ts) > 1 else 0.0
    peak_a = float((np.abs(np.diff(free_q, n=2, axis=0)) / dt ** 2).max()) if len(ts) > 2 else 0.0
    collision_free = bool(d[k] >= 0.0)
    windows_ok = bool(excess <= WINDOW_SLACK)
    phase = None
    if not collision_free:
        inside = any(c.t - c.delta <= ts[k] <= c.t + c.delta for c in seq.crossings)
        phase = "window" if inside else "transit"
    return Recheck(
        passed=collision_free and windows_ok, collision_free=collision_free, windows_ok=windows_ok,
        min_signed_distance=float(d[k]), t_min=float(ts[k]), window_excess=float(excess),
        path_length=float(steps.sum()), peak_joint_vel=peak_v, n_samples=len(ts),
        elapsed=time.perf_counter() - t0, peak_joint_accel=peak_a, collision_phase=phase,
        min_distance_pair=closest_pair(scene, qs[k], wall_y(ts[k]), cap), extras={"cap": cap, "dt": dt},
    )


def classify(solver_status: str, rc: Recheck | None) -> tuple[str, str | None]:
    """Classify a trial from the planner's reported status and the re-check.

    Parameters
    ----------
    solver_status : str
        What the planner reported, one of `STATUSES`.
    rc : Recheck or None
        The re-check, or None when there is no trajectory.

    Returns
    -------
    status : str
        One of `STATUSES`; "success" only if the planner reported success
        and the re-check passed.
    failure_label : str or None
        One of `FAILURE_LABELS`; a reported success that fails the re-check
        is ``reported_feasible_but_collides`` or
        ``collision_free_but_misses_window``.
    """
    if solver_status != "success":
        label = {"timeout": "timeout", "iteration_limit": "timeout"}.get(solver_status, "infeasible_reported")
        return solver_status, label
    if rc is None:
        return "infeasible", "infeasible_reported"
    if not rc.collision_free:
        return "infeasible", "reported_feasible_but_collides"
    if not rc.windows_ok:
        return "infeasible", "collision_free_but_misses_window"
    return "success", None


# "unsupported": the planner does not handle this beta; such trials are
# recorded but not counted in success rates.
STATUSES = ("success", "timeout", "iteration_limit", "infeasible", "unsupported")
FAILURE_LABELS = (None, "infeasible_reported", "reported_feasible_but_collides",
                  "collision_free_but_misses_window", "timeout")
