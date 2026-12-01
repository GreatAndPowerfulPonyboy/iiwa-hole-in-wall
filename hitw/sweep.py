"""Sweep driver: every trial runs in a fresh subprocess with a kill timer, so
a native solve that ignores its iteration cap still counts as a timeout.
Workers write their own records to the results file; the parent writes a
timeout record for a killed trial.  Trials already present in the file are
skipped, so a sweep can be resumed.
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
import time
from dataclasses import dataclass, field
from pathlib import Path

from .harness import (append_result, done_keys, find_crash_record, find_trial, planner_ref, resolve, run_trial,
                      timeout_record)
from .sequences import POSE_MODES

STARTUP_GRACE = 30.0


@dataclass(frozen=True)
class Trial:
    """One cell of the grid.

    Attributes
    ----------
    method : str
        Planner id.
    config_label : str
        Id plus the options that differ from their defaults.
    seed, beta, eps, n_walls
        The problem (beta in radians, eps in meters).
    planner : str
        Reference a subprocess loads the planner by: an id or an absolute
        ``path.py:function``.
    config : tuple of (str, value)
        The resolved config, field by field.
    task : str
        "connect" or "find".
    pose_mode : {"letter", "random"}
        How the problem's crossing poses are drawn.
    eps_group : tuple of float
        Nested trial of a wall_blind finder: the eps values one run is
        graded against (one record each); `eps` is the largest.  Empty for
        an ordinary trial.
    """

    method: str
    config_label: str
    seed: int
    beta: float
    eps: float
    n_walls: int
    planner: str
    config: tuple
    task: str
    pose_mode: str = "letter"
    eps_group: tuple = ()

    @property
    def keys(self) -> list[tuple]:
        """The results-file keys (`harness.trial_key`) of the record(s) this trial writes."""
        return [(self.method, self.config_label, self.seed, self.beta, e, self.n_walls, self.pose_mode)
                for e in (self.eps_group or (self.eps,))]


def grid(entries, seeds, betas, eps_values, n_walls_values, *, pose_mode: str = "letter") -> list[Trial]:
    """Return the trials of a full grid.

    Parameters
    ----------
    entries : list of str or (str, dict)
        Planner references, each optionally with options: ``"kto"``,
        ``"iris-gcs[iris=np2]"``, ``("rrt-connect", {"max_samples": 100})``
        or ``"path/to/file.py:function"``.  Each entry is a separate run, so
        one planner can appear with several configs.
    seeds : list of int
    betas : list of float
        Roll bands in radians.
    eps_values : list of float
        Clearances in meters.
    n_walls_values : list of int
        Wall counts for connect planners; find planners always use 1 wall.
    pose_mode : {"letter", "random"}
        How every trial's crossing poses are drawn.

    Returns
    -------
    list of Trial
        A wall_blind find planner gets one nested trial per (seed, beta),
        graded against every eps (`harness.find_trial`); every other run
        one trial per grid point.

    Raises
    ------
    KeyError, ValueError
        If a reference or an option is invalid, two entries resolve to the
        same config label, or `pose_mode` is unknown.
    """
    if pose_mode not in POSE_MODES:
        raise ValueError(f"pose_mode must be one of {POSE_MODES}, got {pose_mode!r}")
    resolved, labels = [], set()
    for entry in entries:
        ref, options = (entry, None) if isinstance(entry, str) else entry
        spec, cfg = resolve(ref, options)
        label = spec.config_label(cfg)
        if label in labels:
            raise ValueError(f"two grid entries resolve to {label!r}")
        labels.add(label)
        resolved.append((spec, label, planner_ref(ref), tuple(spec.config_dict(cfg).items())))
    eps_values = [float(e) for e in eps_values]
    group = tuple(sorted(set(eps_values), reverse=True))
    trials = []
    for spec, label, ref, cfg in resolved:
        nested = spec.task == "find" and spec.wall_blind and len(group) > 1
        for b, n, e, s in itertools.product(betas, n_walls_values, group[:1] if nested else eps_values, seeds):
            if spec.task == "find" and n != n_walls_values[0]:
                continue
            trials.append(Trial(spec.id, label, int(s), float(b), float(e), 1 if spec.task == "find" else int(n),
                                ref, cfg, spec.task, pose_mode, group if nested else ()))
    return trials


def _crash_records(t: Trial, cap: float | None, elapsed: float | None, *, error: str | None = None,
                   kill_timer: float | None = None, startup: float | None = None) -> list[dict]:
    """The record(s) of a trial whose process raised (`error`) or was killed."""
    if t.task == "find":
        return [find_crash_record(t.planner, t.seed, t.beta, e, cap, dict(t.config), pose_mode=t.pose_mode,
                                  killed=kill_timer is not None, error=error)
                for e in (t.eps_group or (t.eps,))]
    r = timeout_record(t.planner, t.seed, t.beta, t.eps, t.n_walls, cap, dict(t.config), planner_time=elapsed,
                       startup_time=startup, kill_timer=kill_timer, pose_mode=t.pose_mode)
    if kill_timer is None:
        r.update({"status": "infeasible", "failure_label": "infeasible_reported", "killed": False,
                  "solve_time": elapsed, "total_time": elapsed, "error": error})
    return [r]


def _worker(t: Trial, out_path: str, cap: float | None, t_spawn: float, started) -> None:
    t0 = time.perf_counter()
    resolve(t.planner, dict(t.config))            # a bad option is an error, never a trial outcome

    def mark(when: float) -> None:
        started.value = when

    try:
        if t.task == "find":
            r = find_trial(t.planner, t.seed, t.beta, list(t.eps_group) if t.eps_group else t.eps,
                           config=dict(t.config), cap=cap, t_process_start=t_spawn, on_planner_start=mark,
                           pose_mode=t.pose_mode)
        else:
            r = run_trial(t.planner, t.seed, t.beta, t.eps, t.n_walls, cap=cap, config=dict(t.config),
                          t_process_start=t_spawn, on_planner_start=mark, pose_mode=t.pose_mode,
                          difficulty_cache=difficulty_cache(out_path))
        records = r if isinstance(r, list) else [r]
    except Exception as e:  # a crash is recorded, not lost; its timing is the real elapsed time
        records = _crash_records(t, cap, time.perf_counter() - t0, error=f"{type(e).__name__}: {e}")
    for rec in records:
        append_result(out_path, rec)


def difficulty_cache(out_path: str | Path) -> Path:
    """Return the directory beside a results file where its trials share per-problem difficulty results."""
    out_path = Path(out_path)
    return out_path.with_name(out_path.stem + "_difficulty")


@dataclass
class SweepStats:
    run: int = 0
    skipped: int = 0
    killed: int = 0
    statuses: dict = field(default_factory=dict)


def run_sweep(trials: list[Trial], out_path: str | Path, *, cap: float | dict | None = None,
              startup_grace: float = STARTUP_GRACE, workers: int = 4, verbose: bool = True,
              poll: float = 0.1) -> SweepStats:
    """Run every trial not already in `out_path`, each in its own subprocess.

    Parameters
    ----------
    trials : list of Trial
        The grid (see `grid`).
    out_path : str or Path
        Results file; records are appended, trials already in it are skipped.
    cap : float, dict or None
        The planner's wall-clock budget in seconds, handed to it as its
        `Budget`; a dict maps a config label or, failing that, a method id
        to its budget (missing entries run unlimited); None for unlimited.
    startup_grace : float
        Seconds added to the budget for everything else in the process
        (spawn, imports, problem and scene build, the dense re-check); the
        process is killed at budget + startup_grace after it starts.
    workers : int
        Concurrent processes.
    verbose : bool
        Print one line per finished trial.
    poll : float
        Seconds between process checks.

    Returns
    -------
    SweepStats
        Trials run, skipped (already in the file) and killed.

    Raises
    ------
    ValueError
        Before anything runs, if `cap` names a label or method not in
        `trials`.
    """
    out_path = str(out_path)
    caps = cap if isinstance(cap, dict) else {}
    known = {t.config_label for t in trials} | {t.method for t in trials}
    stray = sorted(set(caps) - known)
    if stray:
        raise ValueError(f"caps name {stray}, which are neither a config label nor a method of the trials")

    def cap_of(t):
        return caps.get(t.config_label, caps.get(t.method)) if isinstance(cap, dict) else cap

    ctx = mp.get_context("spawn")
    done = done_keys(out_path)
    todo = [t for t in trials if not all(k in done for k in t.keys)]
    stats = SweepStats(skipped=len(trials) - len(todo))
    if verbose:
        print(f"sweep: {len(todo)} trials to run, {stats.skipped} already done, {workers} workers, cap {cap}")
    t_sweep = time.perf_counter()
    _run_queue(todo, out_path, cap_of, startup_grace, workers, verbose, poll, ctx, stats, len(todo))
    if verbose:
        print(f"sweep finished in {time.perf_counter() - t_sweep:.0f}s: {stats.run} run, {stats.killed} killed")
    return stats


def _run_queue(queue, out_path, cap_of, startup_grace, workers, verbose, poll, ctx, stats, n_todo):
    """Run trials in subprocesses under their kill timers."""
    active = []

    def name(t):
        eps = "/".join(f"{1e3 * e:.1f}" for e in (t.eps_group or (t.eps,)))
        return f"{t.config_label} seed={t.seed} beta={t.beta} eps={eps}mm walls={t.n_walls}"

    while queue or active:
        while queue and len(active) < workers:
            t = queue.pop(0)
            wall_clock = cap_of(t)
            kill = None if wall_clock is None else wall_clock + startup_grace
            started = ctx.Value("d", 0.0)
            t_spawn = time.time()
            p = ctx.Process(target=_worker, args=(t, out_path, wall_clock, t_spawn, started),
                            daemon=True)
            p.start()
            active.append((t, p, time.perf_counter(), t_spawn, started, wall_clock, kill))
        time.sleep(poll)
        still = []
        for t, p, t0, t_spawn, started, wall_clock, kill in active:
            if not p.is_alive():
                p.join()
                stats.run += 1
                if verbose:
                    print(f"  done {name(t)} ({time.perf_counter() - t0:.1f}s)  [{stats.run}/{n_todo}]", flush=True)
            elif kill is not None and time.perf_counter() - t0 > kill:
                p.terminate()
                p.join(2.0)
                if p.is_alive():
                    p.kill()
                    p.join()
                now, t_planner = time.time(), started.value or None
                for rec in _crash_records(t, wall_clock, (now - t_planner) if t_planner else None, kill_timer=kill,
                                          startup=(t_planner - t_spawn) if t_planner else None):
                    append_result(out_path, rec)
                stats.run += 1
                stats.killed += 1
                if verbose:
                    print(f"  KILLED {name(t)} after {kill}s  [{stats.run}/{n_todo}]", flush=True)
            else:
                still.append((t, p, t0, t_spawn, started, wall_clock, kill))
        active = still
