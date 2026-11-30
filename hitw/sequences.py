"""Crossing sequences: given crossing configurations q*_i with times t_i, the
walls built from them, the time windows and the joint-space tolerance inside
each window.

Window: the wall overlaps the arm's y-extent for |t - t_i| <= delta_i with
delta_i = (t + d_i) / (2 v), d_i the arm depth at q*_i.  Inside the window
the configuration must stay within tol_i = eps / (2 rho) of q*_i in the
2-norm over the free joints, which keeps the wall clearance >= eps / 2
(kinematics.motion_bound).

Poses.  The base (pitch) poses come either from LETTER_POSES ("letter") or
are drawn uniformly within the pitch joint limits ("random").  Each pose
also gets a roll offset vector u in [-1, 1]^4 from a separate random
stream, and its roll joints are set to beta * u: zero at beta = 0, and at
beta > 0 the same direction scaled by beta.  A draw is accepted only if it
is valid at every beta of params.BETAS and at the largest eps of
params.EPS_GRID, so for a given seed, wall count and pose mode the base
poses and u are the same at every beta and eps of the report grid; only
the band beta scales the out-of-plane rolls.  The walls are cut from the
rolled poses, so a find wall at beta > 0 is the paired beta = 0 wall's pose
with its rolls turned by beta * u.

Velocity certificate.  Joint j must cover |dq_j| at no more than its speed
limit v_j, so a transit whose available time is shorter than
max_j |dq_j| / v_j is infeasible for every planner (certified_infeasible).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from pydrake.all import CalcGridPointsOptions, PathParameterizedTrajectory, PiecewisePolynomial, Toppra

from . import params
from .kinematics import arm_depth, bare_arm, joint_radii, motion_bound
from .scene import Scene, in_collision, make_scene, min_distance, place_walls
from .walls import WallSpec, make_wall

# Planar letter-like crossing poses (rolls = 0), produced by
# scripts/gen_letter_poses.py (IK on the beta = 0 arm with a self-clearance
# bound) and pasted here so every trial uses the same numbers.
LETTER_POSES: dict[str, np.ndarray] = {
    # upright
    "I": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    # upper arm vertical, forearm horizontal; self clearance 54.5 mm
    "L": np.array([0.0, 0.0503, 0.0, -1.5190, 0.0, 0.0013, 0.0]),
    # arm leaning forward, forearm hanging down; self clearance 37.7 mm
    "SEVEN": np.array([0.0, 0.9499, 0.0, -2.0045, 0.0, 0.1772, 0.0]),
    # forearm folded back over the shoulder; self clearance 47.8 mm
    "Z": np.array([0.0, 0.4506, 0.0, 1.3656, 0.0, 0.1195, 0.0]),
    # arm leaning forward, forearm turned back up; self clearance 54.4 mm
    "U": np.array([0.0, 1.4966, 0.0, 1.4925, 0.0, -0.0036, 0.0]),
    # gentle diagonal reach; self clearance 48.1 mm
    "SLASH": np.array([0.0, 0.4596, 0.0, -0.4503, 0.0, -0.1145, 0.0]),
}

Q_HOME = np.zeros(params.NUM_JOINTS)

POSE_MODES = ("letter", "random")
SELF_CLEARANCE = 0.025      # m, smallest arm self distance of a random pose (the letter poses have >= 37.7 mm)
FLOOR_CLEARANCE = 0.05      # m, lowest point of links 2-7 above the floor (z = 0) for a random pose
MIN_POSE_SEPARATION = 0.3   # rad, 2-norm over the pitch joints between consecutive random poses
POSE_TRIES = 200            # random draws per pose before giving up


@dataclass
class Crossing:
    """One crossing: the configuration to match while the wall passes.

    Attributes
    ----------
    q_star : ndarray, shape (7,)
        Crossing configuration in radians.
    t : float
        Crossing time in seconds (the slab is centred on the arm plane).
    delta : float
        Window half-width in seconds: the wall overlaps the arm for
        ``|t' - t| <= delta``.
    tol : float
        Joint-space 2-norm tolerance in radians around q_star inside the window.
    roll_draw : ndarray, shape (4,)
        The roll joint values of q_star (beta * u; zeros at beta = 0).
    name : str
        Name of the pose.
    """

    q_star: np.ndarray          # full 7-vector
    t: float                    # crossing time, s
    delta: float                # window half-width, s
    tol: float                  # joint-space 2-norm tolerance inside the window, rad
    roll_draw: np.ndarray       # the four roll joint values (zeros when beta = 0)
    name: str = ""

    @property
    def window(self) -> tuple[float, float]:
        """(start, end) of the window in seconds."""
        return (self.t - self.delta, self.t + self.delta)


@dataclass
class Sequence:
    """A connect problem: start configuration, crossings, walls and timing.

    Attributes
    ----------
    beta : float
        Roll band in radians.
    eps : float
        Clearance in meters.
    q0 : ndarray, shape (7,)
        Start configuration in radians (zero velocity at both ends).
    crossings : list of Crossing
        In time order.
    walls : list of WallSpec
        One per crossing, placed on the carrier.
    T : float
        Trajectory duration in seconds; q_of_t must cover [0, T].
    speed : float
        Wall speed in m/s.
    rho : float
        Motion bound of the free joints in m/rad.
    """

    beta: float
    eps: float
    q0: np.ndarray
    crossings: list[Crossing]
    walls: list[WallSpec]
    T: float                    # total trajectory duration, s
    speed: float = params.WALL_SPEED
    rho: float = 0.0
    extras: dict = field(default_factory=dict)

    @property
    def n_walls(self) -> int:
        """Number of walls."""
        return len(self.crossings)

    def wall_y_of_t(self):
        """Return the carrier translation ``wall_y(t)`` in meters as a function of time in seconds."""
        t1 = self.crossings[0].t
        return lambda t: self.speed * (t - t1)

    def q_stars(self) -> np.ndarray:
        """Return the crossing configurations, shape (n_walls, 7)."""
        return np.array([c.q_star for c in self.crossings])


def draw_rolls(q_pitch: np.ndarray, beta: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return (q, rolls): `q_pitch` with the four roll joints drawn uniformly in [-beta, beta]."""
    q = np.asarray(q_pitch, dtype=float).ravel().copy()
    rolls = rng.uniform(-beta, beta, size=len(params.ROLL_JOINTS)) if beta > 0 else np.zeros(4)
    q[list(params.ROLL_JOINTS)] = rolls
    return q, rolls


def with_rolls(q_pitch: np.ndarray, beta: float, u: np.ndarray) -> np.ndarray:
    """Return `q_pitch` with its roll joints set to beta * u."""
    q = np.asarray(q_pitch, dtype=float).ravel().copy()
    q[list(params.ROLL_JOINTS)] = beta * np.asarray(u, dtype=float)
    return q


def make_sequence(
    q_stars: list[np.ndarray],
    beta: float,
    eps: float,
    rng: np.random.Generator | None = None,
    *,
    roll_offsets: list[np.ndarray] | None = None,
    q0: np.ndarray = Q_HOME,
    t_first: float = params.T_FIRST,
    spacing: float = params.WINDOW_SPACING,
    tail: float = params.T_TAIL,
    names: list[str] | None = None,
    strip: float = params.STRIP_HEIGHT,
) -> Sequence:
    """Build a connect problem from crossing poses.

    Parameters
    ----------
    q_stars : list of ndarray, shape (7,)
        Pitch poses in radians; their roll joints are replaced.
    beta : float
        Roll band in radians.
    eps : float
        Clearance in meters.
    rng : numpy.random.Generator, optional
        Source of roll draws uniform in [-beta, beta]; required when beta > 0
        and `roll_offsets` is None.
    roll_offsets : list of ndarray, shape (4,), optional
        One offset vector u in [-1, 1]^4 per pose; the roll joints are set to
        beta * u.
    q0 : ndarray, shape (7,)
        Start configuration.
    t_first, spacing, tail : float
        First crossing time, time between crossings and time after the
        last one, in seconds.
    names : list of str, optional
        Pose names.
    strip : float
        Strip height in meters for cutting the walls.

    Returns
    -------
    Sequence

    Raises
    ------
    ValueError
        If beta > 0 and `rng` is None.
    """
    if beta > 0 and rng is None and roll_offsets is None:
        raise ValueError("beta > 0 needs an rng or roll_offsets for the roll joints")
    free = params.PITCH_JOINTS if beta <= 0 else tuple(range(params.NUM_JOINTS))
    rho = motion_bound(joint_radii(), free)
    crossings, walls = [], []
    for i, q_pitch in enumerate(q_stars):
        if roll_offsets is not None:
            q, rolls = with_rolls(q_pitch, beta, roll_offsets[i]), beta * np.asarray(roll_offsets[i], dtype=float)
        else:
            q, rolls = draw_rolls(q_pitch, beta, rng)
        wall = make_wall(q, eps, strip=strip)
        t = t_first + i * spacing
        crossings.append(Crossing(
            q_star=q, t=t, delta=params.window_half_width(wall.arm_depth),
            tol=params.window_tolerance(eps, rho), roll_draw=rolls,
            name=names[i] if names else f"q{i}"))
        walls.append(wall)
    place_walls(walls, [c.t for c in crossings])
    T = crossings[-1].t + tail
    return Sequence(beta=beta, eps=eps, q0=np.asarray(q0, dtype=float).ravel().copy(),
                    crossings=crossings, walls=walls, T=T, rho=rho)


def reference_path(seq: Sequence):
    """Return the piecewise-linear reference path used as a warm start.

    Parameters
    ----------
    seq : Sequence

    Returns
    -------
    pydrake.trajectories.PiecewisePolynomial
        q(t) through q0 and the crossings, held at q*_i over each window
        and at the last q* until T; ``.value(t)`` is shape (7, 1).

    Raises
    ------
    ValueError
        If the windows overlap or leave no transit time.
    """
    times = [0.0]
    knots = [seq.q0]
    for c in seq.crossings:
        times += [c.t - c.delta, c.t + c.delta]
        knots += [c.q_star, c.q_star]
    times.append(seq.T)
    knots.append(seq.crossings[-1].q_star)
    times = np.array(times)
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"windows overlap or leave no transit time: {times}")
    return PiecewisePolynomial.FirstOrderHold(times, np.column_stack(knots))


def in_window(seq: Sequence, t: float) -> Crossing | None:
    """Return the crossing whose window contains time `t` in seconds, or None."""
    for c in seq.crossings:
        if c.t - c.delta <= t <= c.t + c.delta:
            return c
    return None


# --- straight-line transit feasibility (sequence acceptance test) ----------

def toppra_time(q_a: np.ndarray, q_b: np.ndarray, scale: float = params.LIMIT_SCALE) -> float | None:
    """Return the minimum time in seconds to travel the straight line from q_a to q_b.

    Under the imposed velocity and acceleration limits (Toppra on the bare
    7-DOF arm); None if Toppra fails.
    """
    arm = bare_arm()
    path = PiecewisePolynomial.FirstOrderHold([0.0, 1.0], np.column_stack([q_a, q_b]))
    grid = Toppra.CalcGridPoints(path, CalcGridPointsOptions())
    tp = Toppra(path, arm.plant, grid)
    v = scale * arm.plant.GetVelocityUpperLimits()
    a = scale * arm.plant.GetAccelerationUpperLimits()
    tp.AddJointVelocityLimit(-v, v)
    tp.AddJointAccelerationLimit(-a, a)
    s_of_t = tp.SolvePathParameterization()
    if s_of_t is None:
        return None
    return float(PathParameterizedTrajectory(path, s_of_t).end_time())


def edge_is_free(scene: Scene, q_a: np.ndarray, q_b: np.ndarray, wall_y: float, step: float) -> bool:
    """Return True if the straight edge q_a -> q_b is collision free at wall_y, checked every `step` rad (2-norm)."""
    n = max(1, int(np.ceil(np.linalg.norm(scene.q_free(q_b) - scene.q_free(q_a)) / step)))
    for k in range(n + 1):
        if in_collision(scene, q_a + (q_b - q_a) * k / n, wall_y):
            return False
    return True


def transit_feasible(seq: Sequence, scene: Scene, edge_step: float = 0.01) -> tuple[bool, dict]:
    """Test whether straight-line transits solve the sequence (sufficient, not necessary).

    Every straight-line edge q0 -> q*_1 -> ... must be self-collision free
    with the wall far away, and its Toppra travel time plus the two adjacent
    window half-widths must fit the time available.

    Parameters
    ----------
    seq : Sequence
    scene : Scene
        A scene of the same beta.
    edge_step : float
        Edge-check resolution in radians.

    Returns
    -------
    ok : bool
    info : dict
        Per leg: edge free, Toppra time and time available.

    Notes
    -----
    Curved paths may solve sequences this rejects, so a generator using it
    is biased toward easy sequences.
    """
    legs = [(seq.q0, 0.0, 0.0)] + [(c.q_star, c.t, c.delta) for c in seq.crossings]
    info = {"legs": []}
    ok = True
    far = -5.0
    for (qa, ta, da), (qb, tb, db) in zip(legs[:-1], legs[1:]):
        free = edge_is_free(scene, qa, qb, far, edge_step)
        tt = toppra_time(qa, qb)
        avail = (tb - db) - (ta + da)
        fits = tt is not None and tt <= avail
        info["legs"].append({"edge_free": free, "toppra_time": tt, "available": avail})
        ok &= free and fits
    return ok, info


def velocity_limits() -> np.ndarray:
    """Return the imposed speed limits of all seven joints in rad/s."""
    return params.LIMIT_SCALE * bare_arm().plant.GetVelocityUpperLimits()


def certified_infeasible(seq: Sequence) -> tuple[bool, dict]:
    """Test whether some transit is too short for any planner.

    Joint j moves at most v_j, so leaving q_a at t_a + delta_a and reaching
    q_b by t_b - delta_b takes at least max_j |q_b,j - q_a,j| / v_j on any
    path.  A sequence where that exceeds the time available has no solution
    within the speed limits.

    Parameters
    ----------
    seq : Sequence

    Returns
    -------
    infeasible : bool
    info : dict
        Per leg the lower bound ``needed`` and ``available`` (s), and
        ``ratio``, the largest needed / available over the legs.
    """
    v = velocity_limits()
    legs = [(seq.q0, 0.0, 0.0)] + [(c.q_star, c.t, c.delta) for c in seq.crossings]
    out = []
    for (qa, ta, da), (qb, tb, db) in zip(legs[:-1], legs[1:]):
        out.append({"needed": float((np.abs(qb - qa) / v).max()), "available": (tb - db) - (ta + da)})
    ratio = max(l["needed"] / l["available"] if l["available"] > 0 else np.inf for l in out)
    return bool(ratio > 1.0), {"legs": out, "ratio": float(ratio)}


@lru_cache(maxsize=2)
def _arm_scene(rolls_free: bool) -> Scene:
    return make_scene([], beta=max(params.BETAS) if rolls_free else 0.0)


def _reference_eps(eps: float) -> float:
    """The eps at which acceptance checks that a wall can be cut: openings grow with eps."""
    return max(max(params.EPS_GRID), eps)


def _acceptance_betas(beta: float) -> tuple[float, ...]:
    return tuple(params.BETAS) + (() if beta in params.BETAS else (beta,))


def random_sequence(
    n: int,
    rng: np.random.Generator,
    beta: float,
    eps: float,
    *,
    roll_rng: np.random.Generator,
    pose_pool: dict[str, np.ndarray] | None = None,
    max_tries: int = 100,
    **kwargs,
) -> Sequence | None:
    """Draw a connect problem from named poses.

    Parameters
    ----------
    n : int
        Number of crossings.
    rng : numpy.random.Generator
        Source of the pose choices.
    beta : float
        Roll band in radians.
    eps : float
        Clearance in meters.
    roll_rng : numpy.random.Generator
        Source of the roll offset vectors, one per crossing per draw.
    pose_pool : dict, optional
        Name to pose; defaults to LETTER_POSES.  No pose repeats
        immediately.
    max_tries : int
        Draws before giving up.
    **kwargs
        Passed to `make_sequence`.

    Returns
    -------
    Sequence or None
        The first draw that passes `transit_feasible` and can be cut at
        every beta of params.BETAS (and `beta`), or None.

    Notes
    -----
    The acceptance test does not depend on `beta` within params.BETAS or on
    eps up to the largest of params.EPS_GRID, so those problems share their
    poses.  Curved paths may solve sequences the transit test rejects, so
    this generator is biased toward easy sequences.
    """
    pool = pose_pool or LETTER_POSES
    names = list(pool)
    eps_ref = _reference_eps(eps)
    for _ in range(max_tries):
        chosen = []
        while len(chosen) < n:
            cand = names[rng.integers(len(names))]
            if not chosen or cand != chosen[-1]:
                chosen.append(cand)
        u = [roll_rng.uniform(-1.0, 1.0, size=len(params.ROLL_JOINTS)) for _ in range(n)]
        qs = [pool[c] for c in chosen]
        infos = {}
        for b in _acceptance_betas(beta):
            try:
                probe = make_sequence(qs, b, eps_ref, roll_offsets=u, names=chosen, **kwargs)
            except ValueError:
                break
            ok, infos[b] = transit_feasible(probe, _arm_scene(b > 0))
            if not ok:
                break
        else:
            seq = make_sequence(qs, beta, eps, roll_offsets=u, names=chosen, **kwargs)
            seq.extras["transit"] = infos[beta]
            return seq
    return None


def _pose_ok(q: np.ndarray, eps_ref: float) -> bool:
    """Floor clearance, self clearance and a wall that can be cut, cheapest test first."""
    corners = bare_arm().corners(q)
    if min(p[:, 2].min() for k, p in corners.items() if k not in ("iiwa_link_0", "iiwa_link_1")) < FLOOR_CLEARANCE:
        return False
    if min_distance(_arm_scene(bool(np.any(q[list(params.ROLL_JOINTS)]))), q, -5.0, cap=0.1) < SELF_CLEARANCE:
        return False
    try:
        make_wall(q, eps_ref)
    except ValueError:
        return False
    return True


def random_pose_sequence(
    n: int,
    rng: np.random.Generator,
    beta: float,
    eps: float,
    *,
    roll_rng: np.random.Generator,
    max_tries: int = POSE_TRIES,
    q0: np.ndarray = Q_HOME,
    t_first: float = params.T_FIRST,
    spacing: float = params.WINDOW_SPACING,
    **kwargs,
) -> Sequence | None:
    """Draw a connect problem whose crossing poses are sampled within the joint limits.

    Poses are drawn one at a time: pitch joints uniform within their limits
    from `rng`, a roll offset vector u uniform in [-1, 1]^4 from `roll_rng`.
    A draw is kept if, at every beta of params.BETAS (and `beta`), the
    rolled pose clears the floor by FLOOR_CLEARANCE and itself by
    SELF_CLEARANCE, its wall can be cut at the largest eps of the grid, it
    lies at least MIN_POSE_SEPARATION from the previous pose (q0 for the
    first), and the transit to it passes the velocity certificate.  Transits
    are not required to be straight-line feasible, so hard sequences stay in.

    Parameters
    ----------
    n : int
        Number of crossings.
    rng : numpy.random.Generator
        Source of the pitch joints.
    beta : float
        Roll band in radians.
    eps : float
        Clearance in meters.
    roll_rng : numpy.random.Generator
        Source of the roll offset vectors, one per draw.
    max_tries : int
        Draws per pose before giving up.
    q0, t_first, spacing
        As in `make_sequence`.
    **kwargs
        Passed to `make_sequence`.

    Returns
    -------
    Sequence or None
    """
    pitch = list(params.PITCH_JOINTS)
    lo, hi = _arm_scene(False).free_limits()
    v = velocity_limits()
    betas, eps_ref = _acceptance_betas(beta), _reference_eps(eps)
    q0 = np.asarray(q0, dtype=float).ravel()
    bases, offsets = [], []
    prev = {b: (q0, 0.0, 0.0) for b in betas}
    for i in range(n):
        t = t_first + i * spacing
        for _ in range(max_tries):
            base = q0.copy()
            base[pitch] = rng.uniform(lo, hi)
            u = roll_rng.uniform(-1.0, 1.0, size=len(params.ROLL_JOINTS))
            if np.linalg.norm(base[pitch] - prev[0.0][0][pitch]) < MIN_POSE_SEPARATION:
                continue
            here = {}
            for b in betas:
                q = with_rolls(base, b, u)
                delta = params.window_half_width(arm_depth(q))
                qa, ta, da = prev[b]
                if (np.abs(q - qa) / v).max() > (t - delta) - (ta + da) or not _pose_ok(q, eps_ref):
                    break
                here[b] = (q, t, delta)
            else:
                prev = here
                bases.append(base)
                offsets.append(u)
                break
        else:
            return None
    return make_sequence(bases, beta, eps, roll_offsets=offsets, q0=q0, t_first=t_first, spacing=spacing,
                         names=[f"rand{i}" for i in range(n)], **kwargs)
