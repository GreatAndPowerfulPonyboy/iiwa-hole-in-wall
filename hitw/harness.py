"""Trial harness: the problem for a seed, the planner call, grading, the
problem's difficulty measures, and the append-only results file."""

from __future__ import annotations

import importlib.metadata as _md
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .api import Budget, PlanOutcome, PlannerSpec, Services, get_planner, is_path_ref, parse_ref
from .evaluate import FAILURE_LABELS, RECHECK_CAP, RECHECK_DT, STATUSES, classify, recheck
from .scene import Scene, make_scene
from . import params
from .kinematics import bare_arm
from .sequences import (POSE_MODES, Sequence, certified_infeasible, random_pose_sequence, random_sequence,
                        toppra_time)

DRAKE_VERSION = _md.version("drake")

# Every planner draws from planner_rng (scheme "v2"); records converted from
# the earlier format carry "v1".
RNG_SCHEMES = {"connect": "v2", "find": "v2"}
# A planner can stop only at its own check points, so it may finish the step
# in progress after its budget expires; an excess below this is not an overrun.
OVERRUN_SLACK = 0.05        # s


def _budget_fields(budget: float | None, clock: float | None) -> dict:
    """budget_excess (clock - budget, s) and budget_overrun (excess > OVERRUN_SLACK)."""
    excess = None if budget is None or clock is None else clock - budget
    return {"budget_excess": excess, "budget_overrun": excess is not None and excess > OVERRUN_SLACK}


def resolve(ref: str, config=None) -> tuple[PlannerSpec, object]:
    """Resolve a planner reference and its config.

    Parameters
    ----------
    ref : str
        A registered id, ``"path/to/file.py:function"``, either followed by
        ``[key=value,...]`` (a config label is a valid reference).
    config : dict or config instance, optional
        Further options; an option given both here and in `ref` must agree.

    Returns
    -------
    spec : PlannerSpec
    cfg : config instance

    Raises
    ------
    KeyError
        If the id is not registered (the message lists the valid ids).
    ValueError
        If an option is unknown, cannot be converted, or is given twice with
        different values.
    """
    head, overrides = parse_ref(ref)
    spec = get_planner(head)
    if config is not None and isinstance(config, spec.config):
        if overrides:
            cfg_ref = spec.make_config(overrides)
            if any(getattr(cfg_ref, k) != getattr(config, k) for k in overrides):
                raise ValueError(f"{ref!r} disagrees with the config passed with it")
        return spec, config
    extra = dict(config or {})
    if overrides:
        both = {k for k in set(overrides) & set(extra)
                if spec.make_config({k: overrides[k]}) != spec.make_config({k: extra[k]})}
        if both:
            raise ValueError(f"option(s) {sorted(both)} given with different values in {ref!r} and the config")
    return spec, spec.make_config({**overrides, **extra})


def resolve_planner(ref: str) -> PlannerSpec:
    """Return the planner of a reference (see `resolve`)."""
    return resolve(ref)[0]


def trial_rng(seed: int) -> np.random.Generator:
    """Return the problem's random stream (the base poses)."""
    return np.random.default_rng(seed)


def roll_rng(seed: int) -> np.random.Generator:
    """Return the problem's roll-offset stream: ``SeedSequence(seed)``'s second spawned child.

    Kept apart from `trial_rng` so the base poses do not depend on how many
    roll offsets were drawn, and from `planner_rng` (the first child).
    """
    return np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])


def planner_rng(seed: int) -> np.random.Generator:
    """Return the planner's random stream, independent of the problem's.

    Parameters
    ----------
    seed : int
        Trial seed.

    Returns
    -------
    numpy.random.Generator

    Notes
    -----
    The problem stream is seeded with ``SeedSequence(seed)``; this is its
    first spawned child, ``SeedSequence(seed, spawn_key=(0,))``, whose state
    is derived from a different input and is independent of it.  It is the
    same for every planner, so paired comparisons share their random inputs
    too.
    """
    return np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])


def trial_sequence(seed: int, beta: float, eps: float, n_walls: int, pose_mode: str = "letter") -> Sequence | None:
    """Return the problem of a trial.

    Parameters
    ----------
    seed : int
        Trial seed.
    beta : float
        Roll band in radians.
    eps : float
        Clearance in meters.
    n_walls : int
        Number of walls.
    pose_mode : {"letter", "random"}
        Crossing poses from LETTER_POSES or sampled within the joint limits
        (see `hitw.sequences`).

    Returns
    -------
    Sequence or None
        The same for every planner.  The base poses and roll offsets depend
        only on (seed, n_walls, pose_mode) for every beta of params.BETAS and
        eps up to the largest of params.EPS_GRID.  None if no acceptable
        sequence was found.

    Raises
    ------
    ValueError
        If `pose_mode` is unknown.
    """
    if pose_mode == "letter":
        return random_sequence(n_walls, trial_rng(seed), beta, eps, roll_rng=roll_rng(seed))
    if pose_mode == "random":
        return random_pose_sequence(n_walls, trial_rng(seed), beta, eps, roll_rng=roll_rng(seed))
    raise ValueError(f"pose_mode must be one of {POSE_MODES}, got {pose_mode!r}")


def plan_with(method: str, seq: Sequence, scene: Scene, seed: int, config=None) -> PlanOutcome:
    """Plan `seq` with a connect planner, its resolved config and the planner stream of `seed`."""
    spec, cfg = resolve(method, config)
    return spec.func(seq, Services(seq, scene, drake_seed=seed), Budget(None), planner_rng(seed), cfg)


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5, cwd=Path(__file__).resolve().parents[1]).stdout.strip() or None
    except Exception:
        return None


def trial_key(r: dict) -> tuple:
    """Return the key that identifies a trial in a results file.

    Parameters
    ----------
    r : dict
        A record.

    Returns
    -------
    tuple
        (method, config_label, seed, beta, eps, n_walls, pose_mode); a
        record without pose_mode is a "letter" one.
    """
    return (r["method"], r["config_label"], int(r["seed"]), float(r["beta"]), float(r["eps"]), int(r["n_walls"]),
            r.get("pose_mode", "letter"))


def base_record(method: str, seed: int, beta: float, eps: float, n_walls: int, config=None,
                pose_mode: str = "letter") -> dict:
    """Return the fields every record of a trial carries, before it runs."""
    spec, cfg = resolve(method, config)
    return {"task": spec.task, "method": spec.id, "config_label": spec.config_label(cfg),
            "seed": int(seed), "beta": float(beta), "eps": float(eps), "n_walls": int(n_walls),
            "pose_mode": pose_mode,
            "planner_config": spec.config_dict(cfg), "planner_source": spec.source(),
            "drake_version": DRAKE_VERSION, "hitw_commit": _commit(), "rng_scheme": RNG_SCHEMES[spec.task],
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def timeout_record(method: str, seed: int, beta: float, eps: float, n_walls: int, cap: float | None, config=None, *,
                   planner_time: float | None = None, startup_time: float | None = None,
                   kill_timer: float | None = None, pose_mode: str = "letter") -> dict:
    """Return the record the sweep driver writes when a trial's process is killed.

    Parameters
    ----------
    method, seed, beta, eps, n_walls, config, pose_mode
        The trial.
    cap : float or None
        The planner's budget in seconds.
    planner_time : float, optional
        Seconds on the budget clock when the process was killed; None if
        the planner had not started.  Recorded as solve_time and
        planner_wall_clock.
    startup_time : float, optional
        Seconds from process start to the planner call, if it was reached.
    kill_timer : float, optional
        Seconds after process start at which the process was killed.

    Returns
    -------
    dict
        Its difficulty fields are absent: the process died before they were
        computed.
    """
    r = base_record(method, seed, beta, eps, n_walls, config, pose_mode)
    r.update({"status": "timeout", "failure_label": "timeout", "solver_status": None, "solver_info": None,
              "solve_time": planner_time,
              "planner_wall_clock": planner_time, "startup_time": startup_time, "budget": cap,
              **_budget_fields(cap, planner_time), "kill_timer": kill_timer,
              "time_to_success": None, "wall_clock_cap": cap, "killed": True,
              "region_build_time": None, "region_volume": None, "iterations": None, "n_evals": None,
              "min_signed_distance": None, "path_length": None, "peak_joint_vel": None,
              "n_collision_checks": None, "n_distance_evals": None,
              "peak_joint_accel": None, "collision_phase": None, "min_distance_pair": None,
              "planner_extras": {"solution_result": None}, "roll_draw": None, "sequence": None})
    return r


def limit_margin(q: np.ndarray, beta: float) -> float:
    """Return the smallest distance in radians from a free joint of `q` to its model joint limit."""
    plant = bare_arm().plant
    lo, hi = plant.GetPositionLowerLimits(), plant.GetPositionUpperLimits()
    free = list(params.PITCH_JOINTS) if beta <= 0 else list(range(params.NUM_JOINTS))
    q = np.asarray(q, dtype=float).ravel()
    return float(np.minimum(q[free] - lo[free], hi[free] - q[free]).min())


def wall_difficulty(seq: Sequence) -> dict:
    """Geometric difficulty of each wall of `seq`, one list entry per wall.

    Returns
    -------
    dict
        wall_boxes (box count), opening_area (m^2, the opening cut in the
        slab), open_fraction (of the slab's width x height), arm_depth (m,
        arm extent along y at q*), q_star_limit_margin (rad, see
        `limit_margin`), and eps_over_rho (rad, the nominal configuration-
        space clearance radius, one value for the sequence).
    """
    return {"wall_boxes": [w.n_boxes for w in seq.walls],
            "opening_area": [float(w.opening.area) for w in seq.walls],
            "open_fraction": [float(w.opening.area / (w.width * w.height)) for w in seq.walls],
            "arm_depth": [float(w.arm_depth) for w in seq.walls],
            "q_star_limit_margin": [limit_margin(c.q_star, seq.beta) for c in seq.crossings],
            "eps_over_rho": float(seq.eps / seq.rho)}


def sequence_difficulty(seq: Sequence) -> dict:
    """Timing difficulty of a connect problem.

    Returns
    -------
    dict
        velocity_utilization: largest over the transits of the Toppra time of
        the straight line (velocity and acceleration limits) over the time
        available (inf if Toppra fails); total_joint_travel: sum over the
        transits of the 2-norm joint distance, rad; certified_infeasible:
        see `hitw.sequences.certified_infeasible`.
    """
    legs = [(seq.q0, 0.0, 0.0)] + [(c.q_star, c.t, c.delta) for c in seq.crossings]
    known = seq.extras.get("transit", {}).get("legs")
    util, travel = 0.0, 0.0
    for k, ((qa, ta, da), (qb, tb, db)) in enumerate(zip(legs[:-1], legs[1:])):
        tt = known[k]["toppra_time"] if known else toppra_time(qa, qb)
        avail = (tb - db) - (ta + da)
        util = max(util, np.inf if tt is None or avail <= 0 else tt / avail)
        travel += float(np.linalg.norm(qb - qa))
    return {"velocity_utilization": float(util), "total_joint_travel": travel,
            "certified_infeasible": certified_infeasible(seq)[0]}


def linear_difficulty(seq: Sequence, scene: Scene, recheck_dt: float, cache: Path | None = None,
                      key: str | None = None, rc=None) -> dict:
    """Whether the straight-line planner solves the problem, by the dense re-check.

    Parameters
    ----------
    seq, scene
        The problem and its prismatic scene.
    recheck_dt : float
        Re-check grid step, seconds.
    cache : Path, optional
        Directory of per-problem results; a 1 ms re-check takes seconds, so a
        sweep computes it once per problem rather than once per trial.
    key : str, optional
        The problem's file name in `cache`.
    rc : Recheck, optional
        The `linear` planner's own re-check, when this trial is that planner.

    Returns
    -------
    dict
        linear_feasible (passes the re-check) and linear_min_distance (m;
        negative is the penetration depth).
    """
    path = cache / f"{key}.json" if cache is not None and key else None
    if rc is None and path is not None and path.exists():
        return json.loads(path.read_text())
    if rc is None:
        linear = get_planner("linear")
        out = linear.func(seq, None, Budget(None), None, linear.make_config())
        rc = recheck(out.q_of_t, seq, scene, dt=recheck_dt) if out.q_of_t is not None else None
    d = {"linear_feasible": bool(rc is not None and rc.passed),
         "linear_min_distance": rc.min_signed_distance if rc is not None else None}
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(d))
        os.replace(tmp, path)
    return d


def problem_key(seed: int, beta: float, eps: float, n_walls: int, pose_mode: str) -> str:
    """Return a file name for the problem of (seed, beta, eps, n_walls, pose_mode)."""
    return f"{int(seed)}_{float(beta)!r}_{float(eps)!r}_{int(n_walls)}_{pose_mode}"


def run_trial(method: str, seed: int, beta: float, eps: float, n_walls: int, *,
              seq: Sequence | None = None, scene: Scene | None = None,
              recheck_dt: float = RECHECK_DT, cap: float | None = None, config=None,
              t_process_start: float | None = None, on_planner_start=None, pose_mode: str = "letter",
              difficulty_cache: Path | None = None) -> dict:
    """Run one connect trial and return its JSON-ready record.

    Build (or take) the problem, call the planner with its resolved config,
    the trial's services, a budget of `cap` seconds (its clock starts
    immediately before the call) and the planner random stream, then
    re-check densely and classify.

    Parameters
    ----------
    method : str
        Planner reference: a registered id or ``"path/to/file.py:function"``,
        optionally with ``[key=value,...]``.
    seed : int
        Trial seed: the problem is a function of (seed, beta, n_walls).
    beta : float
        Roll band in radians.
    eps : float
        Clearance in meters.
    n_walls : int
        Number of walls.
    seq : Sequence, optional
        A prebuilt problem; None builds it from the seed.
    scene : Scene, optional
        The prismatic-wall scene of `seq`; None builds it.
    recheck_dt : float
        Re-check grid step in seconds.
    cap : float or None
        The planner's wall-clock budget in seconds; None means unlimited.
        Planners check it where they can; the sweep driver enforces it by
        killing the process at cap plus a startup grace.
    config : dict or config instance, optional
        The planner's options; None means its defaults.
    t_process_start : float, optional
        ``time.time()`` when the trial's process started, so startup_time
        covers spawn and imports; None measures from the call.
    on_planner_start : callable, optional
        Called with ``time.time()`` immediately before the planner.
    pose_mode : {"letter", "random"}
        How the crossing poses are drawn (see `trial_sequence`).
    difficulty_cache : Path, optional
        Directory shared by a sweep's trials for the straight-line re-check
        of each problem (see `linear_difficulty`).

    Returns
    -------
    dict
        The trial record, with the problem's difficulty measures
        (`wall_difficulty`, `sequence_difficulty`, `linear_difficulty`),
        computed after the planner and off its clock.  ``status`` is "unsupported" (and nothing runs)
        for a planner registered with ``supports_beta_positive=False`` at
        beta > 0.

    Raises
    ------
    KeyError
        If the planner id is not registered.
    ValueError
        If the planner is not a connect planner or an option is invalid;
        raised before the problem is built.
    TypeError
        If the planner does not return a `PlanOutcome`, or its q_of_t does
        not return a finite 7-vector at t = 0, T / 2 and T.

    Examples
    --------
    >>> r = run_trial("gcs-box", seed=0, beta=0.0, eps=0.02, n_walls=1)
    >>> r["status"], r["config_label"], r["task"]
    ('success', 'gcs-box', 'connect')
    """
    t_entry = time.time()
    spec, cfg = resolve(method, config)
    if spec.task != "connect":
        raise ValueError(f"{spec.id} is a {spec.task} planner; run_trial runs connect planners")
    r = base_record(method, seed, beta, eps, n_walls, cfg, pose_mode)
    r["wall_clock_cap"] = cap
    r["budget"] = cap
    if beta > 0 and not spec.supports_beta_positive:
        r.update({"status": "unsupported", "failure_label": None, "solver_status": None, "killed": False,
                  "note": f"{spec.id} is registered for beta = 0 only"})
        return _jsonable(r)
    t_start = time.perf_counter()
    if seq is None:
        seq = trial_sequence(seed, beta, eps, n_walls, pose_mode)
    if seq is None:
        r.update({"status": "infeasible", "failure_label": "infeasible_reported",
                  "sequence": None, "note": "no acceptable sequence for this seed"})
        return r
    if scene is None:
        scene = make_scene(seq.walls, beta=beta)
    r["sequence"] = [c.name for c in seq.crossings]
    r["roll_draw"] = [c.roll_draw for c in seq.crossings]
    r["q_stars"] = [c.q_star for c in seq.crossings]
    r["T"] = seq.T
    r["tol"] = [c.tol for c in seq.crossings]
    r["delta"] = [c.delta for c in seq.crossings]
    svc = Services(seq, scene, drake_seed=seed)
    rng = planner_rng(seed)
    t_planner = time.time()
    r["startup_time"] = t_planner - (t_process_start if t_process_start is not None else t_entry)
    if on_planner_start is not None:
        on_planner_start(t_planner)
    budget = Budget(cap)
    out = spec.func(seq, svc, budget, rng, cfg)
    r["planner_wall_clock"] = budget.elapsed()
    r.update(_budget_fields(cap, r["planner_wall_clock"]))
    if not isinstance(out, PlanOutcome):
        raise TypeError(f"{spec.id} returned {type(out).__name__}, not PlanOutcome")
    region_volume = out.post_metrics() if out.post_metrics is not None else out.region_volume
    if out.q_of_t is not None:
        for t in (0.0, 0.5 * seq.T, seq.T):
            q = np.asarray(out.q_of_t(t))
            if q.shape != (7,) or not np.all(np.isfinite(q)):
                raise TypeError(f"{spec.id}: q_of_t({t:g}) is {q.shape if q.shape != (7,) else 'not finite'}; "
                                f"it must return a finite ndarray of shape (7,) on [0, T]")
    rc = recheck(out.q_of_t, seq, scene, dt=recheck_dt) if out.q_of_t is not None else None
    status, label = classify(out.status, rc)
    r.update({
        "status": status, "failure_label": label, "solver_status": out.status,
        "solve_time": out.solve_time,
        "time_to_success": out.solve_time + (out.region_build_time or 0.0) if status == "success" else None,
        "region_build_time": out.region_build_time, "region_volume": region_volume,
        "iterations": out.iterations, "n_evals": out.n_evals, "solver_info": out.solver_info,
        "n_collision_checks": svc.n_collision_checks, "n_distance_evals": svc.n_distance_evals,
        "min_signed_distance": rc.min_signed_distance if rc else None,
        "t_min": rc.t_min if rc else None,
        "window_excess": rc.window_excess if rc else None,
        "path_length": rc.path_length if rc else None,
        "peak_joint_vel": rc.peak_joint_vel if rc else None,
        "peak_joint_accel": rc.peak_joint_accel if rc else None,
        "collision_phase": rc.collision_phase if rc else None,
        "min_distance_pair": rc.min_distance_pair if rc else None,
        "recheck_time": rc.elapsed if rc else None, "recheck_dt": recheck_dt,
        "recheck_cap": RECHECK_CAP, "killed": False,
        "planner_extras": {"solution_result": None, **out.extras},
    })
    own = rc if spec.id == "linear" and cfg == spec.make_config() else None
    r.update(wall_difficulty(seq))
    r.update(sequence_difficulty(seq))
    r.update(linear_difficulty(seq, scene, recheck_dt, difficulty_cache,
                               problem_key(seed, beta, eps, n_walls, pose_mode), rc=own))
    r["total_time"] = time.perf_counter() - t_start
    assert r["status"] in STATUSES and r["failure_label"] in FAILURE_LABELS
    return _jsonable(r)


FIND_STATUSES = ("found", "budget_exhausted", "sample_cap", "crashed")


def find_crash_record(method: str, seed: int, beta: float, eps: float, cap: float | None, config=None, *,
                      pose_mode: str = "letter", killed: bool = False, error: str | None = None) -> dict:
    """Record of a find trial whose process raised or was killed: unsolved, counts unknown."""
    r = base_record(method, seed, beta, eps, 1, config, pose_mode)
    r.update({"status": "crashed", "solved": False, "time": cap, "budget": cap, "killed": killed,
              "candidates": None, "collision_checks": None, "distance_evals": None, "n_valid": None,
              "finder_collision_checks": None, "finder_distance_evals": None,
              "progress": [], "error": error})
    return r


def find_trial(method: str, seed: int, beta: float, eps, *, config=None, cap: float | None = None,
               t_process_start: float | None = None, on_planner_start=None, pose_mode: str = "letter"):
    """Run one find trial; return its record, or a list of records when `eps` is a list.

    The harness validates every candidate the finder yields and logs each
    valid hit in ``progress`` as [time, candidate, collision_checks,
    distance_evals, min_distance, finder_collision_checks,
    finder_distance_evals]: cumulative counts of the harness's own
    validation queries, then of the queries the finder made through `svc`
    before proposing that candidate.  The record's ``collision_checks`` and
    ``distance_evals`` are the harness's totals and ``finder_*`` the
    finder's.  ``time`` is the first hit, or the cap when there is none
    within it.  In a nested run every eps is charged the finder's full
    count, as a standalone run would be.

    With a list of eps (wall_blind finders only) one run is graded against
    the wall of each eps.  The walls are nested (same q*, opening = U
    buffered by eps), so a candidate that collides at a larger eps collides
    at every smaller one; it is checked largest eps first and counted as
    one boolean check at the smaller eps without running it, which gives
    every eps the counts of a standalone run.
    """
    from .api import WallView
    from .find import validate

    t_entry = time.time()
    spec, cfg = resolve(method, config)
    if spec.task != "find":
        raise ValueError(f"{spec.id} is a {spec.task} planner; find_trial runs find planners")
    single = np.isscalar(eps)
    eps_list = [float(eps)] if single else sorted({float(e) for e in eps}, reverse=True)
    if len(eps_list) > 1 and not spec.wall_blind:
        raise ValueError(f"{spec.id} looks at the wall, so it must run once per eps")
    recs = [base_record(method, seed, beta, e, 1, cfg, pose_mode) for e in eps_list]
    for r in recs:
        r["budget"] = cap

    def done(status, **fields):
        for r in recs:
            r.update(status=status, **fields)
        return _jsonable(recs[0] if single else recs)

    if beta > 0 and not spec.supports_beta_positive:
        return done("unsupported")
    seqs = [trial_sequence(seed, beta, e, 1, pose_mode) for e in eps_list]
    if any(s is None for s in seqs):
        return done("no_problem")
    q_star = seqs[0].crossings[0].q_star
    assert all(np.array_equal(s.crossings[0].q_star, q_star) for s in seqs), "walls of one seed must share q*"

    cells = []
    for r, seq in zip(recs, seqs):
        scene = make_scene(seq.walls, beta=beta)
        r.update({"q_star": q_star, "q_star_valid": validate(scene, q_star, beta)[0],
                  "sequence": [seq.crossings[0].name]})
        r.update({k: v[0] if isinstance(v, list) else v for k, v in wall_difficulty(seq).items()})
        cells.append({"scene": scene, "counts": {"collision_checks": 0, "distance_evals": 0}, "progress": [],
                      "attempts": []})

    seq = seqs[0]
    view = WallView.of(seq.walls[0], beta, eps_list[0], seq.speed)
    svc = Services.for_wall(view, drake_seed=seed)
    in_band = lambda q: all(abs(q[j]) <= beta + 1e-6 for j in params.ROLL_JOINTS)  # noqa: E731
    t_planner = time.time()
    startup = t_planner - (t_process_start if t_process_start is not None else t_entry)
    if on_planner_start is not None:
        on_planner_start(t_planner)
    clock = Budget(cap)
    candidates = spec.func(view, svc, clock, planner_rng(seed), cfg)
    n, stopped = 0, "sample_cap"
    try:
        while True:
            if clock.expired():
                stopped = "budget_exhausted"
                break
            item = next(candidates, None)
            if item is None:
                break
            q, info = item if isinstance(item, tuple) else (item, None)
            q = np.asarray(q, dtype=float).ravel()
            if q.shape != (7,):
                raise TypeError(f"{spec.id} proposed a candidate of shape {q.shape}, not (7,)")
            n += 1
            collided = False
            for cell in cells:                     # largest eps first
                c = cell["counts"]
                if collided:
                    c["collision_checks"] += 1
                    valid, d = False, None
                else:
                    valid, d = validate(cell["scene"], q, beta, c)
                    collided = d is None and in_band(q)
                if valid:
                    cell["progress"].append([clock.elapsed(), n, c["collision_checks"], c["distance_evals"], d,
                                             svc.n_collision_checks, svc.n_distance_evals])
                if info is not None:
                    cell["attempts"].append({**info, "valid": valid, "min_distance": d, "q": q.tolist()})
    finally:
        candidates.close()
    search = clock.elapsed()
    if stopped == "sample_cap" and clock.expired():
        stopped = "budget_exhausted"        # the finder returned because it saw the budget expire

    for r, cell in zip(recs, cells):
        prog = cell["progress"]
        solved = bool(prog) and (cap is None or prog[0][0] <= cap)
        r.update({"status": "found" if solved else stopped, "solved": solved,
                  "time": prog[0][0] if solved else (cap if cap is not None else search),
                  "candidates": n, "n_valid": len(prog), **cell["counts"],
                  "finder_collision_checks": svc.n_collision_checks, "finder_distance_evals": svc.n_distance_evals,
                  "progress": prog,
                  "search_time": search, "startup_time": startup, **_budget_fields(cap, search)})
        if cell["attempts"]:
            r["attempts"] = cell["attempts"]
            reported = [a for a in cell["attempts"] if a.get("reported_success")]
            if any("reported_success" in a for a in cell["attempts"]):
                r["n_reported_success"] = len(reported)
                r["n_false_positive"] = sum(not a["valid"] for a in reported)
    return _jsonable(recs[0] if single else recs)


def append_result(path: str | Path, record: dict) -> None:
    """Append one record to a results file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(_jsonable(record)) + "\n")


REQUIRED_FIELDS = ("task", "method", "config_label", "planner_config", "rng_scheme")


def load_results(path: str | Path) -> list[dict]:
    """Return the records of a results file.

    Parameters
    ----------
    path : str or Path
        A results file; a missing file has no records.

    Returns
    -------
    list of dict

    Raises
    ------
    ValueError
        If a record lacks any of `REQUIRED_FIELDS` (a record in an earlier
        format).
    """
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            missing = [k for k in REQUIRED_FIELDS if k not in r]
            if missing:
                raise ValueError(f"{path}:{n}: record of method {r.get('method')!r} lacks {missing}: it is not "
                                 f"in the current record format")
            out.append(r)
    return out


def done_keys(path: str | Path) -> set[tuple]:
    """Return the trial keys already present in a results file."""
    return {trial_key(r) for r in load_results(path)}


def planner_ref(ref: str) -> str:
    """Return the planner part of `ref` in the form a subprocess can load: an id, or an absolute path reference."""
    head, _ = parse_ref(ref)
    if is_path_ref(head):
        file, _, fname = head.rpartition(":")
        return f"{Path(file).resolve()}:{fname}"
    return get_planner(head).id
