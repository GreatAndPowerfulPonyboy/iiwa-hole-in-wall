"""rrt-connect: bidirectional RRT-Connect with shortcutting, one segment per transit
between windows, time-aware.

The wall moves, so a configuration-space planner alone cannot say whether an
edge is free: each edge is a straight line in (q, t), checked with the wall
at wall_y(t) at every sample, finer than eps / rho in joint space and
0.5 eps / v in time (the wall moves at most eps / 2 between samples, so an
edge that barely moves in q while the wall sweeps past is still checked),
and must respect the per-joint velocity limits.  Samples are configurations
only; the forward tree assigns each node its earliest arrival time (max-speed
travel from the parent) and the backward tree its latest departure time, so
the trees join wherever the max-speed travel time between two nodes fits
between their times.  Sampling (q, t) uniformly instead would leave most
samples velocity-unreachable from their nearest node, so the trees would
rarely join.  Each window is an intermediate goal:
the segment ends at (q*_i, t_i - delta_i), the arm holds q*_i through the
window, and the next segment starts at (q*_i, t_i + delta_i).

Acceleration limits are not enforced: the path is piecewise linear in time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from hitw.api import Budget, PlanOutcome, Services, planner
from hitw.scene import Scene
from hitw.sequences import Sequence

MAX_SAMPLES = 5000          # per segment
STEP = 0.5                  # rad, max extension length in q
GOAL_BIAS = 0.1
SHORTCUT_ITERS = 200
MAX_EDGE_STEP = 0.01        # rad, upper bound on the edge-check resolution
CONNECT_MIN_PROGRESS = 1e-6 # metric progress per connect step below which the loop stops


@dataclass(frozen=True)
class RrtConnectConfig:
    """Options of the RRT-Connect planner.

    Parameters
    ----------
    max_samples : int
        Samples per segment (transit between windows) before giving up.
    step : float
        Maximum extension length in radians (2-norm over the free joints).
    goal_bias : float
        Probability of steering toward the other tree's root instead of a
        uniform sample.
    shortcut_iters : int
        Random shortcut attempts per segment after a path is found.
    """

    max_samples: int = MAX_SAMPLES
    step: float = STEP
    goal_bias: float = GOAL_BIAS
    shortcut_iters: int = SHORTCUT_ITERS


@dataclass
class RrtResult:
    status: str
    knots: list | None                  # [(q_full, t), ...] in time order, or None
    solve_time: float
    iterations: int                     # samples drawn over all segments
    extras: dict = field(default_factory=dict)


class _Tree:
    """Nodes carry (q, t).  The forward tree stores the earliest arrival time at
    each node (max-speed travel from its parent), the backward tree the latest
    departure time; a node of one tree can be joined to a node of the other
    when the max-speed travel time fits between the two times."""

    def __init__(self, q: np.ndarray, t: float, forward: bool, vmax: np.ndarray):
        self.qs = [np.asarray(q, dtype=float)]
        self.ts = [float(t)]
        self.parents = [-1]
        self.forward = forward
        self.vmax = np.asarray(vmax, dtype=float)

    def add(self, q, t, parent) -> int:
        self.qs.append(np.asarray(q, dtype=float))
        self.ts.append(float(t))
        self.parents.append(parent)
        return len(self.qs) - 1

    def needed(self, q_from, q_to) -> float:
        """Max-speed travel time between two configurations."""
        return float((np.abs(np.asarray(q_to) - np.asarray(q_from)) / self.vmax).max())

    def nearest(self, q, t: float | None = None) -> int | None:
        """Nearest node in q.  With a target time t, only nodes that can reach
        (q, t) within the speed limits qualify (None if there is none)."""
        qs = np.array(self.qs)
        d = ((qs - q) ** 2).sum(1)
        if t is not None:
            ts = np.array(self.ts)
            slack = (t - ts) if self.forward else (ts - t)
            needed = (np.abs(qs - q) / self.vmax).max(axis=1)
            ok = slack >= needed
            if not ok.any():
                return None
            d[~ok] = np.inf
        return int(np.argmin(d))

    def path(self, idx) -> list[tuple[np.ndarray, float]]:
        out = []
        while idx != -1:
            out.append((self.qs[idx], self.ts[idx]))
            idx = self.parents[idx]
        return out[::-1]

    def is_root(self, q, t) -> bool:
        return bool(np.allclose(q, self.qs[0], atol=1e-9) and abs(t - self.ts[0]) < 1e-9)


class _Segment:
    """RRT-Connect between two (q, t) states.  `collides(q_full, t)` checks a
    configuration with the wall at its position at time t; edges are sampled
    every `res` rad in q and every `t_res` s in time, whichever is finer."""

    def __init__(self, scene: Scene, collides: Callable[[np.ndarray, float], bool], vmax: np.ndarray, res: float,
                 rng: np.random.Generator, step: float = STEP, goal_bias: float = GOAL_BIAS, t_res: float = 0.0):
        self.scene, self.collides, self.vmax, self.res, self.rng = scene, collides, vmax, res, rng
        self.step, self.goal_bias, self.t_res = step, goal_bias, t_res
        self.lo, self.hi = scene.free_limits()
        self.checks = 0
        self.t_lo, self.t_hi = 0.0, np.inf

    def velocity_ok(self, qa, ta, qb, tb) -> bool:
        dt = abs(tb - ta)
        return dt > 0 and bool(np.all(np.abs(qb - qa) <= self.vmax * dt + 1e-12))

    def edge_free(self, qa, ta, qb, tb) -> bool:
        n_q = int(np.ceil(np.linalg.norm(qb - qa) / self.res))
        n_t = int(np.ceil(abs(tb - ta) / self.t_res)) if self.t_res > 0 else 1
        n = max(1, n_q, n_t)
        for k in range(1, n + 1):
            a = k / n
            q = qa + (qb - qa) * a
            t = ta + (tb - ta) * a
            self.checks += 1
            if self.collides(self.scene.q_full(q), t):
                return False
        return True

    def extend(self, tree: _Tree, qs, ts: float | None = None):
        """One step of at most `step` rad from the nearest node toward qs.  With
        ts = None the new node's time is the max-speed arrival (forward) or
        departure (backward) time; with a target time the step keeps the
        straight line in (q, t) toward (qs, ts), which the nearest() filter
        has made velocity-feasible."""
        near = tree.nearest(qs, ts)
        if near is None:
            return "Trapped", None
        qa, ta = tree.qs[near], tree.ts[near]
        dq = qs - qa
        dist = float(np.linalg.norm(dq))
        if dist < 1e-12:
            return "Trapped", None
        frac = min(1.0, self.step / dist)
        qn = qa + dq * frac
        if ts is None:
            dt = tree.needed(qa, qn)
            tn = ta + dt if tree.forward else ta - dt
            if not (self.t_lo <= tn <= self.t_hi):
                return "Trapped", None
        else:
            tn = ta + (ts - ta) * frac
        if not self.edge_free(qa, ta, qn, tn):
            return "Trapped", None
        idx = tree.add(qn, tn, near)
        reached = frac >= 1.0 and (ts is None or abs(tn - ts) < 1e-9)
        return ("Reached" if reached else "Advanced"), idx

    def connect(self, tree: _Tree, qs, ts):
        """Extend repeatedly toward the state (qs, ts) while each step makes
        progress in q."""
        best = np.inf
        while True:
            status, idx = self.extend(tree, qs, ts)
            if status != "Advanced":
                return status, idx
            d = float(np.linalg.norm(tree.qs[idx] - qs))
            if d >= best - CONNECT_MIN_PROGRESS:
                return "Trapped", idx
            best = d

    def sample(self):
        return self.rng.uniform(self.lo, self.hi)

    def plan(self, q_start, t_start, q_goal, t_goal, max_samples: int, deadline: float | None = None):
        """Bidirectional RRT-Connect between two (q, t) states, stopping at
        `deadline` (perf_counter) if given.  Returns (knots or None, samples,
        status)."""
        if not self.velocity_ok(q_start, t_start, q_goal, t_goal):
            return None, 0, "infeasible"
        if self.edge_free(q_start, t_start, q_goal, t_goal):
            return [(q_start, t_start), (q_goal, t_goal)], 0, "success"
        self.t_lo, self.t_hi = t_start, t_goal
        a, b = _Tree(q_start, t_start, True, self.vmax), _Tree(q_goal, t_goal, False, self.vmax)
        for n in range(1, max_samples + 1):
            if deadline is not None and time.perf_counter() >= deadline:
                return None, n - 1, "timeout"
            if self.rng.uniform() < self.goal_bias:
                qs, ts = (b.qs[0], b.ts[0])            # the other tree's root, with its time
            else:
                qs, ts = self.sample(), None
            status, idx = self.extend(a, qs, ts)
            if status != "Trapped":
                qn, tn = a.qs[idx], a.ts[idx]
                if b.is_root(qn, tn):                   # a reached the other endpoint directly
                    pa = a.path(idx)
                    return (pa if a.forward else pa[::-1]), n, "success"
                status_b, idx_b = self.connect(b, qn, tn)
                if status_b == "Reached":
                    pa, pb = a.path(idx), b.path(idx_b)
                    knots = (pa + pb[::-1][1:]) if a.forward else (pb + pa[::-1][1:])
                    return knots, n, "success"
            a, b = b, a
        return None, max_samples, "iteration_limit"

    def shortcut(self, knots, iters: int, deadline: float | None = None):
        """Up to `iters` random shortcuts, stopping early at `deadline` (perf_counter)."""
        knots = list(knots)
        for _ in range(iters):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            if len(knots) < 3:
                break
            i, j = sorted(self.rng.integers(0, len(knots), size=2))
            if j - i < 2:
                continue
            (qa, ta), (qb, tb) = knots[i], knots[j]
            if self.velocity_ok(qa, ta, qb, tb) and self.edge_free(qa, ta, qb, tb):
                knots = knots[:i + 1] + knots[j:]
        return knots


def plan_rrt(seq: Sequence, svc: Services, rng: np.random.Generator,
             cfg: RrtConnectConfig | None = None, deadline: float | None = None) -> RrtResult:
    """Plan a timed piecewise-linear trajectory through the crossings with RRT-Connect.

    Parameters
    ----------
    seq : Sequence
        The crossings, walls and timing.
    svc : Services
        Trial services; every edge sample is a ``svc.in_collision`` query on
        ``svc.scene``.
    rng : numpy.random.Generator
        The planner's random stream (samples, goal bias, shortcuts).
    cfg : RrtConnectConfig, optional
        Planner options; None means the defaults.
    deadline : float, optional
        ``time.perf_counter()`` value checked before every sample and every
        shortcut attempt; once it has passed the segment stops with status
        "timeout" (a shortcut stops early with what it has).  None means no
        limit.

    Returns
    -------
    RrtResult
        Status, the (q_full, t) knots in time order (or None) and the sample count.
    """
    scene = svc.scene
    assert scene.wall_joint is not None
    cfg = cfg or RrtConnectConfig()
    max_samples, shortcut_iters = cfg.max_samples, cfg.shortcut_iters
    res = min(MAX_EDGE_STEP, 0.5 * seq.eps / seq.rho)
    t_res = 0.5 * seq.eps / seq.speed if seq.speed > 0 else 0.0
    seg = _Segment(scene, svc.in_collision, scene.velocity_limits(), res, rng,
                   step=cfg.step, goal_bias=cfg.goal_bias, t_res=t_res)
    t0 = time.perf_counter()
    knots_all: list[tuple[np.ndarray, float]] = []
    q_prev, t_prev = scene.q_free(seq.q0), 0.0
    total, per_segment = 0, []
    status = "success"
    for c in seq.crossings:
        q_goal = scene.q_free(c.q_star)
        knots, n, st = seg.plan(q_prev, t_prev, q_goal, c.t - c.delta, max_samples, deadline)
        total += n
        per_segment.append({"samples": n, "status": st, "knots": len(knots) if knots else 0})
        if knots is None:
            status = st
            break
        knots = seg.shortcut(knots, shortcut_iters, deadline)
        per_segment[-1]["knots_after_shortcut"] = len(knots)
        knots_all += knots if not knots_all else knots[1:]
        knots_all.append((q_goal, c.t + c.delta))         # hold through the window
        q_prev, t_prev = q_goal, c.t + c.delta
    dt = time.perf_counter() - t0
    if status != "success":
        return RrtResult(status=status, knots=None, solve_time=dt, iterations=total,
                         extras={"segments": per_segment, "edge_resolution": res, "time_resolution": t_res,
                                 "checks": seg.checks})
    knots_full = [(scene.q_full(q), t) for q, t in knots_all]
    return RrtResult(status="success", knots=knots_full, solve_time=dt, iterations=total,
                     extras={"segments": per_segment, "edge_resolution": res, "time_resolution": t_res,
                                 "checks": seg.checks})


def rrt_q_of_t(knots: list, T: float):
    """Return ``q_of_t(t) -> ndarray, shape (7,)``: linear interpolation of (q_full, t) knots, held at the ends."""
    ts = np.array([t for _, t in knots])
    qs = np.array([q for q, _ in knots])

    def q_of_t(t: float) -> np.ndarray:
        t = float(np.clip(t, ts[0], ts[-1]))
        return np.array([np.interp(t, ts, qs[:, j]) for j in range(qs.shape[1])])
    return q_of_t


@planner("rrt-connect", task="connect", config=RrtConnectConfig, display_name="RRT-Connect")
def plan_rrt_connect(seq: Sequence, svc: Services, budget: Budget, rng: np.random.Generator,
                     cfg: RrtConnectConfig) -> PlanOutcome:
    """Plan a timed trajectory through the crossings with time-aware RRT-Connect.

    Parameters
    ----------
    seq : Sequence
        The crossings, walls and timing.
    svc : Services
        Trial services; edges are checked on ``svc.scene``.
    budget : Budget
        Wall-clock budget, checked before every sample and shortcut attempt.
    rng : numpy.random.Generator
        The planner's random stream (samples, goal bias, shortcuts).
    cfg : RrtConnectConfig
        Planner options.

    Returns
    -------
    PlanOutcome
        Status, the piecewise-linear q(t), solve time and the sample count
        (as ``iterations``).
    """
    res = plan_rrt(seq, svc, rng, cfg, deadline=budget.deadline)
    return PlanOutcome(status=res.status, q_of_t=rrt_q_of_t(res.knots, seq.T) if res.knots else None,
                       solve_time=res.solve_time, iterations=res.iterations, extras=res.extras)
