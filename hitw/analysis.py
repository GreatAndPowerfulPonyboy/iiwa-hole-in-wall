"""Statistics over results files.

Runs are grouped by (method, config_label): one planner with two configs is
two runs.  Success rates carry Wilson 95% intervals; paired comparisons
across shared seeds use the exact McNemar test on the four paired outcome
counts, and Wilcoxon signed-rank on planner time over jointly solved seeds.
Figures are made outside the package (scripts/figures.py).

A problem is (seed, beta, eps, n_walls, pose_mode); every run of a sweep
faces the same problems.  Two facts about a problem bound what its failures
mean: a problem flagged certified_infeasible has no solution within the
speed limits and is left out of success rates, and a problem some run
solved is known_solvable.  Success is reported over all counted problems
and over the known-solvable ones; the rest are of unknown solvability.
Fields added to the records over time are read with defaults, so older
results files load.  The find task's tables are at the end (`find_runs`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from scipy import stats

from . import params
from .harness import load_results


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    """Return the Wilson score interval for k successes in n trials.

    Parameters
    ----------
    k : int
        Successes.
    n : int
        Trials.
    z : float
        Normal quantile (1.96 for 95%).

    Returns
    -------
    p_hat, lower, upper : float
        NaN when n = 0.
    """
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (p, min(p, max(0.0, centre - half)), max(p, min(1.0, centre + half)))


def display_label(method: str, config_label: str) -> str:
    """Return the label of a run for tables and figures: the planner's display name and its non-default options.

    Parameters
    ----------
    method : str
        Planner id.
    config_label : str
        The run's config label.

    Returns
    -------
    str
        E.g. ``"IRIS + GCS [iris=np2]"``; the id stands in for the display
        name of a planner that is not registered in this process.
    """
    from .api import get_planner
    try:
        name = get_planner(method).display_name
    except KeyError:
        name = method
    suffix = config_label[len(method):]
    return name + (f" {suffix}" if suffix else "")


def check_rng_schemes(df: pd.DataFrame) -> None:
    """Raise ValueError if one (method, config_label) mixes random-stream schemes.

    Records written with different planner random streams are not the same
    experiment, so they are not pooled.
    """
    if not len(df):
        return
    n = df.groupby(["method", "config_label"])["rng_scheme"].nunique()
    mixed = n[n > 1]
    if len(mixed):
        raise ValueError(f"records with different rng_scheme in {list(mixed.index)}; analyse them separately")


PROBLEM = ["seed", "beta", "eps", "n_walls", "pose_mode"]
# Properties of the problem, not the run: identical on every record of a problem, so a
# record that lacks them (a killed trial) takes them from another record of the problem.
PROBLEM_FIELDS = ("wall_boxes", "opening_area", "open_fraction", "arm_depth", "eps_over_rho", "q_star_limit_margin",
                  "linear_feasible", "linear_min_distance", "velocity_utilization", "total_joint_travel",
                  "certified_infeasible")
DEFAULTS = {"pose_mode": "letter", "collision_phase": None, "min_distance_pair": None, "planner_extras": None,
            "region_build_time": np.nan, "budget_overrun": False, "peak_joint_accel": np.nan,
            "n_collision_checks": np.nan, "solver_status": None, "t_min": np.nan, "delta": None,
            "time_to_success": np.nan, "path_length": np.nan, "peak_joint_vel": np.nan, "n_evals": np.nan,
            "min_signed_distance": np.nan, "failure_label": None, "solve_time": np.nan, "region_volume": None,
            **{k: None for k in PROBLEM_FIELDS}}
BUCKETS = ("success", "collides_transit", "collides_window", "misses_window", "iris_seed_or_endpoint_failed",
           "infeasible_local_min", "iteration_limit", "timeout")
REFERENCE_LABELS = ("rrt-connect[max_samples=200000]", "kto[max_restarts=40]")
CAVEATS = """\
- GCS solves use Clarabel (MOSEK was unlicensed); its timings are not comparable to published MOSEK numbers.
- The window tolerance is a 2-norm ball of radius tol; kto, gcs-box and iris-gcs enforce the inscribed box
  q* +/- tol / sqrt(n), which keeps 36.8% of the ball's volume with n = 3 free joints (beta = 0) and 3.0% with
  n = 7 (beta > 0), so the window constraint tightens with beta beyond the ball itself.
- iris-gcs transit regions are grown with the wall absent; transit collisions are left to the dense re-check.
- kto enforces minimum distance only at samples 0.1 s apart; between samples the dense re-check is the arbiter.
- rrt-connect times each edge at maximum joint speed from its parent (a greedy timing heuristic).
- GCS (order 3) paths are C0: velocity is bounded but not continuous, so peak_joint_accel is set by the kinks.
- The re-check grades collisions and windows only; joint velocity and acceleration limits are not graded.
"""


def _field(r, name):
    v = r.get(name) if isinstance(r, Mapping) else getattr(r, name, None)
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def _solution_result(r) -> str | None:
    extras = _field(r, "planner_extras")
    return extras.get("solution_result") if isinstance(extras, dict) else None


def failure_bucket(r) -> str | None:
    """Return the one failure bucket of a connect record (see BUCKETS); None for "unsupported".

    Collisions are split by `collision_phase`; a record without it is placed
    by its t_min against its windows, and as a transit collision when it has
    neither.
    """
    status, label = _field(r, "status"), _field(r, "failure_label")
    if status == "unsupported":
        return None
    if status == "success":
        return "success"
    if _field(r, "solver_status") == "iteration_limit" or status == "iteration_limit":
        return "iteration_limit"
    if status == "timeout" or label == "timeout" or _solution_result(r) == "budget_expired":
        return "timeout"
    if _solution_result(r) in ("iris_seed_failed", "endpoint_not_in_region"):
        return "iris_seed_or_endpoint_failed"
    if label == "collision_free_but_misses_window":
        return "misses_window"
    if label == "reported_feasible_but_collides":
        phase = _field(r, "collision_phase")
        if phase is None:
            t, deltas = _field(r, "t_min"), _field(r, "delta")
            if t is not None and deltas:
                phase = "window" if any(abs(t - (params.T_FIRST + i * params.WINDOW_SPACING)) <= d
                                        for i, d in enumerate(deltas)) else "transit"
        return "collides_window" if phase == "window" else "collides_transit"
    return "infeasible_local_min"


def failure_buckets(df: pd.DataFrame) -> pd.Series:
    """Return `failure_bucket` of every row of a connect frame."""
    return pd.Series([failure_bucket(r) for r in df.to_dict("records")], index=df.index, dtype=object)


def _share_problem_fields(df: pd.DataFrame) -> pd.DataFrame:
    for col in PROBLEM_FIELDS:
        known = {}
        for key, v in zip(df[PROBLEM].itertuples(index=False, name=None), df[col]):
            if key not in known and v is not None and not (isinstance(v, float) and np.isnan(v)):
                known[key] = v
        df[col] = [known.get(key) for key in df[PROBLEM].itertuples(index=False, name=None)]
    return df


def _add_known_solvable(df: pd.DataFrame) -> pd.DataFrame:
    solved = set(df.loc[df["status"] == "success", PROBLEM].itertuples(index=False, name=None))
    df["known_solvable"] = [k in solved for k in df[PROBLEM].itertuples(index=False, name=None)]
    return df


def results_frame(path: str | Path) -> pd.DataFrame:
    """Load the connect-task records of a results file.

    Parameters
    ----------
    path : str or Path
        Results file.

    Returns
    -------
    pandas.DataFrame
        One row per record, with every field of `DEFAULTS` (filled for
        records written before it existed), the problem fields shared across
        each problem's records, and boolean ``success`` and
        ``known_solvable`` columns.

    Raises
    ------
    ValueError
        If a (method, config_label) mixes rng schemes, or a record is not in
        the current format.
    """
    return connect_frame([r for r in load_results(path) if r["task"] == "connect"])


def connect_frame(records: list[dict]) -> pd.DataFrame:
    """Build the frame of `results_frame` from connect records."""
    df = pd.DataFrame([{**DEFAULTS, **r} for r in records])
    if len(df):
        df["success"] = df["status"] == "success"
        check_rng_schemes(df)
        df = _add_known_solvable(_share_problem_fields(df))
    return df


def supported(df: pd.DataFrame) -> pd.DataFrame:
    """Return the trials whose planner handles their beta (status not "unsupported")."""
    return df[df["status"] != "unsupported"] if len(df) else df


def counted(df: pd.DataFrame) -> pd.DataFrame:
    """Return the trials that count in success rates: supported, on problems not certified infeasible."""
    df = supported(df)
    return df[df["certified_infeasible"] != True] if len(df) else df  # noqa: E712 (None and NaN count)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize connect trials per (method, config_label, beta, n_walls, eps).

    Parameters
    ----------
    df : pandas.DataFrame
        From `results_frame`.

    Returns
    -------
    pandas.DataFrame
        n, successes k, Wilson interval (p, lo, hi), the same over the
        known-solvable problems (n_solvable, p_solvable, lo_solvable,
        hi_solvable), solve time median and p95 over successes, evaluations
        median, smallest re-check distance, and one ``fail_<label>`` count
        column per failure label.  "unsupported" trials and trials on
        certified-infeasible problems are not in n; they are counted in
        n_unsupported and n_certified_infeasible.  Empty when `df` is.
    """
    out = []
    if not len(df):
        return pd.DataFrame(columns=["method", "config_label", "display", "pose_mode", "beta", "n_walls", "eps",
                                     "n", "k", "p", "lo", "hi"])
    for (m, c, pm, b, w, e), g_all in df.groupby(["method", "config_label", "pose_mode", "beta", "n_walls", "eps"]):
        g = counted(g_all)
        k, n = int(g["success"].sum()), len(g)
        p, lo, hi = wilson(k, n)
        solv = g[g["known_solvable"]]
        ps, los, his = wilson(int(solv["success"].sum()), len(solv))
        ok = g[g["success"]]["solve_time"]
        labels = g["failure_label"].value_counts(dropna=True).to_dict()
        out.append({"method": m, "config_label": c, "display": display_label(m, c), "pose_mode": pm, "beta": b,
                    "n_walls": w, "eps": e, "n": n, "k": k, "p": p, "lo": lo, "hi": hi,
                    "n_solvable": len(solv), "p_solvable": ps, "lo_solvable": los, "hi_solvable": his,
                    "n_unsupported": len(g_all) - len(supported(g_all)),
                    "n_certified_infeasible": len(supported(g_all)) - n,
                    "solve_median": float(ok.median()) if len(ok) else np.nan,
                    "solve_p95": float(ok.quantile(0.95)) if len(ok) else np.nan,
                    "evals_median": float(g[g["success"]]["n_evals"].median()) if len(ok) else np.nan,
                    "min_d_min": float(g["min_signed_distance"].dropna().min()) if g["min_signed_distance"].notna().any() else np.nan,
                    **{f"fail_{lab}": cnt for lab, cnt in labels.items()}})
    return pd.DataFrame(out).sort_values(["config_label", "pose_mode", "beta", "n_walls", "eps"],
                                         ascending=[True, True, True, True, False])


def mcnemar_exact(both: int, only_a: int, only_b: int, neither: int) -> float:
    """Return the two-sided exact McNemar p-value from the four paired outcome counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return float(min(1.0, 2 * stats.binom.cdf(k, n, 0.5)))


def planner_time(df: pd.DataFrame) -> pd.Series:
    """Return solve_time plus region_build_time (0 when absent): the time a run needs before it has an answer."""
    solve = pd.to_numeric(df["solve_time"], errors="coerce").fillna(0.0)
    build = pd.to_numeric(df.get("region_build_time", pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0)
    return solve + build


def paired_table(df: pd.DataFrame, labels: list[str] | None = None) -> pd.DataFrame:
    """Compare every pair of runs at every (beta, n_walls, eps).

    Parameters
    ----------
    df : pandas.DataFrame
        From `results_frame`.
    labels : list of str, optional
        Config labels to compare; None means every run in `df`.

    Returns
    -------
    pandas.DataFrame
        The four paired outcome counts on shared seeds, exact McNemar p, and
        Wilcoxon signed-rank p on planner time over jointly solved seeds
        (NaN with fewer than 5).
    """
    df = counted(df).copy()
    df["planner_time"] = planner_time(df)
    labels = labels or sorted(df["config_label"].unique())
    rows = []
    for (pm, b, w, e), sel in df.groupby(["pose_mode", "beta", "n_walls", "eps"]):
        for i, a in enumerate(labels):
            for c in labels[i + 1:]:
                sa = sel[sel["config_label"] == a].set_index("seed")
                sc = sel[sel["config_label"] == c].set_index("seed")
                seeds = sa.index.intersection(sc.index)
                if len(seeds) == 0:
                    continue
                xa, xc = sa.loc[seeds, "success"], sc.loc[seeds, "success"]
                both, only_a, only_c = int((xa & xc).sum()), int((xa & ~xc).sum()), int((~xa & xc).sum())
                neither = int((~xa & ~xc).sum())
                joint = seeds[(xa & xc).values]
                ta, tc = sa.loc[joint, "planner_time"].values, sc.loc[joint, "planner_time"].values
                if len(joint) >= 5 and np.any(ta != tc):
                    w_p = float(stats.wilcoxon(ta, tc).pvalue)
                else:
                    w_p = np.nan
                rows.append({"pose_mode": pm, "beta": b, "n_walls": w, "eps": e, "A": a, "B": c, "n": len(seeds),
                             "both": both, "only_A": only_a, "only_B": only_c, "neither": neither,
                             "p_mcnemar": mcnemar_exact(both, only_a, only_c, neither),
                             "n_joint": len(joint),
                             "time_A_median": float(np.median(ta)) if len(ta) else np.nan,
                             "time_B_median": float(np.median(tc)) if len(tc) else np.nan,
                             "p_wilcoxon_time": w_p})
    return pd.DataFrame(rows)


def nontrivial_fraction(df: pd.DataFrame) -> pd.DataFrame:
    """Count the problems the straight-line planner does not solve, per (pose_mode, beta, eps, n_walls).

    Parameters
    ----------
    df : pandas.DataFrame
        From `results_frame`.

    Returns
    -------
    pandas.DataFrame
        problems; nontrivial (linear_feasible False); fraction of the
        problems with a known linear_feasible that are nontrivial (NaN when
        none is known); unknown, the nontrivial problems no run solved.
    """
    if not len(df):
        return pd.DataFrame(columns=["pose_mode", "beta", "eps", "n_walls", "problems", "nontrivial", "fraction",
                                     "unknown"])
    probs = counted(df).drop_duplicates(PROBLEM)
    out = []
    for (pm, b, e, w), g in probs.groupby(["pose_mode", "beta", "eps", "n_walls"]):
        known = g[g["linear_feasible"].notna()]
        hard = known[known["linear_feasible"] == False]  # noqa: E712
        out.append({"pose_mode": pm, "beta": b, "eps": e, "n_walls": w, "problems": len(g), "nontrivial": len(hard),
                    "fraction": len(hard) / len(known) if len(known) else np.nan,
                    "unknown": int((~hard["known_solvable"]).sum())})
    return pd.DataFrame(out)


def common_solved(df: pd.DataFrame, labels: list[str]) -> tuple[pd.DataFrame, int, int]:
    """Restrict to the problems every run in `labels` solved, for comparisons free of survivorship bias.

    Parameters
    ----------
    df : pandas.DataFrame
        From `results_frame`.
    labels : list of str
        Config labels to compare.

    Returns
    -------
    common : pandas.DataFrame
        The rows of `labels` on the problems all of them solved.
    n_common : int
        Problems all of them solved.
    n_shared : int
        Problems all of them were run on (and counted).
    """
    df = counted(df)
    df = df[df["config_label"].isin(labels)]
    def keys(g):
        return set(g[PROBLEM].itertuples(index=False, name=None))
    shared = set.intersection(*(keys(df[df["config_label"] == lab]) for lab in labels)) if labels else set()
    solved = set.intersection(*(keys(df[(df["config_label"] == lab) & df["success"]]) for lab in labels)) & shared \
        if labels else set()
    rows = [k in solved for k in df[PROBLEM].itertuples(index=False, name=None)]
    return df[rows], len(solved), len(shared)


def complementarity(df: pd.DataFrame, labels: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Count, for every ordered pair of runs, the shared problems the first solved and the second did not.

    Parameters
    ----------
    df : pandas.DataFrame
        From `results_frame`.
    labels : list of str, optional
        Config labels; None means every run.

    Returns
    -------
    counts : pandas.DataFrame
        ``counts.loc[A, B]``: problems both ran on that A solved and B did not.
    percent : pandas.DataFrame
        The same as a percentage of the problems both ran on (NaN on the
        diagonal and for pairs with none in common).
    """
    df = counted(df)
    labels = labels or sorted(df["config_label"].unique())
    outcome = {lab: dict(zip(g[PROBLEM].itertuples(index=False, name=None), g["success"]))
               for lab, g in df.groupby("config_label") if lab in labels}
    counts = pd.DataFrame(0, index=labels, columns=labels, dtype=int)
    percent = pd.DataFrame(np.nan, index=labels, columns=labels)
    for a in labels:
        for b in labels:
            if a == b:
                continue
            shared = set(outcome.get(a, {})) & set(outcome.get(b, {}))
            n = sum(outcome[a][k] and not outcome[b][k] for k in shared)
            counts.loc[a, b] = n
            percent.loc[a, b] = 100.0 * n / len(shared) if shared else np.nan
    return counts, percent


def audit(df: pd.DataFrame) -> dict:
    """Checks to read before trusting a results file.

    Parameters
    ----------
    df : pandas.DataFrame
        From `results_frame`.

    Returns
    -------
    dict
        ``link0``: per run with any, the trials whose closest pair at the
        re-check minimum involves iiwa_link_0 (n_link0) and how many of those
        failed (n_link0_failed): link_0 is anchored to the world, so it is
        checked against the wall on the grading scene but not in the welded
        and swept scenes planners may use.  ``overruns``: budget_overrun count
        per run.  ``caveats``: known limits of the comparison (`CAVEATS`).
    """
    rows = []
    for lab, g in df.groupby("config_label") if len(df) else []:
        hit = g["min_distance_pair"].map(lambda p: isinstance(p, list) and "iiwa_link_0" in p)
        if hit.any():
            rows.append({"config_label": lab, "n_link0": int(hit.sum()), "n_link0_failed": int((hit & ~g["success"]).sum())})
    overruns = (df.groupby("config_label")["budget_overrun"].apply(lambda s: int(s.fillna(False).astype(bool).sum()))
                .reset_index() if len(df) else pd.DataFrame(columns=["config_label", "budget_overrun"]))
    return {"link0": pd.DataFrame(rows, columns=["config_label", "n_link0", "n_link0_failed"]),
            "overruns": overruns, "caveats": CAVEATS}


# --- find task ----------------------------------------------------------------

FIND_CELL = ["method", "config_label", "beta", "eps"]


def _find_row(r: dict) -> dict | None:
    """One tidy row per find record; older records (before progress logging) are mapped onto the same fields."""
    if r["task"] != "find" or r.get("status") in ("unsupported", "no_problem"):
        return None
    if "progress" in r:
        prog = r["progress"]
        first = prog[0] if r["solved"] else None
        row = {"status": r["status"], "solved": r["solved"], "time": r["time"],
               "candidates": r["candidates"], "collision_checks": r["collision_checks"],
               "distance_evals": r["distance_evals"], "n_valid": r["n_valid"],
               "finder_collision_checks": r.get("finder_collision_checks", 0),
               "finder_distance_evals": r.get("finder_distance_evals", 0),
               "first_checks": first[2] + (first[5] if len(first) > 5 else 0) if first else np.nan,
               "first_distance_evals": first[3] + (first[6] if len(first) > 6 else 0) if first else np.nan,
               "first_min_distance": first[4] if first else np.nan}
        if row["status"] == "sample_cap" and r.get("budget") is not None and r["search_time"] >= r["budget"]:
            row["status"] = "budget_exhausted"      # a finder that stopped itself on budget.expired()
    else:                                       # pre-progress format: first hit only, no harness counts
        if "n_attempts" not in r:
            return None
        budget, t1 = r.get("budget"), r.get("time_to_first_valid")
        solved = t1 is not None and (budget is None or t1 <= budget)
        status = ("found" if solved else "crashed" if r.get("killed") or r.get("status") == "timeout"
                  else "budget_exhausted" if r.get("stopped") == "budget" else "sample_cap")
        row = {"status": status, "solved": solved, "time": t1 if solved else (budget or r["search_time"]),
               "candidates": r["n_attempts"], "collision_checks": np.nan, "distance_evals": np.nan,
               "finder_collision_checks": np.nan, "finder_distance_evals": np.nan,
               "n_valid": r["n_valid"], "first_checks": np.nan, "first_distance_evals": np.nan,
               "first_min_distance": r.get("first_valid_min_distance") if solved else np.nan}
    return {"method": r["method"], "config_label": r["config_label"],
            "finder": display_label(r["method"], r["config_label"]), "rng_scheme": r["rng_scheme"],
            "seed": int(r["seed"]), "beta": float(r["beta"]), "eps": float(r["eps"]),
            "pose_mode": r.get("pose_mode", "letter"), "budget": r.get("budget"),
            "search_time": r.get("search_time"), "opening_area": r.get("opening_area"),
            "reported": r.get("n_reported_success"), "false_pos": r.get("n_false_positive"),
            "planner_config": json.dumps(r["planner_config"], sort_keys=True), **row}


def find_runs(source) -> pd.DataFrame:
    """Tidy frame of find runs, one row per record, from a results path or a list of records.

    ``first_queries`` is the geometry queries to the first hit, collision
    checks plus signed-distance queries, the finder's and the harness's.
    ``filters`` marks a run whose finder queried the wall before proposing
    (cma-es, gaussian, bridge-test): it proposes only configurations it
    already found clear, so its per-candidate hit probability is about 1 by
    construction and is left out of the rate tables.
    """
    records = load_results(source) if isinstance(source, (str, Path)) else source
    df = pd.DataFrame([row for row in map(_find_row, records) if row is not None])
    check_rng_schemes(df)
    if len(df):
        df["first_queries"] = df["first_checks"] + df["first_distance_evals"]
        own = df["finder_collision_checks"].fillna(0) + df["finder_distance_evals"].fillna(0)
        df["filters"] = (own > 0).groupby(df["config_label"]).transform("any")
        mixed = df.groupby("config_label")["planner_config"].nunique()
        if (mixed > 1).any():
            raise ValueError(f"{list(mixed[mixed > 1].index)} label runs with different configs "
                             "(e.g. an older default); analyse those files separately")
    return df


def success_table(df: pd.DataFrame, budget: float | None = None) -> pd.DataFrame:
    """Success within `budget` seconds (default: each run's own budget) per cell, with Wilson 95% CI."""
    rows = []
    for key, g in df.groupby(FIND_CELL):
        ok = g["solved"] if budget is None else g["solved"] & (g["time"] <= budget)
        p, lo, hi = wilson(int(ok.sum()), len(g))
        rows.append({**dict(zip(FIND_CELL, key)), "finder": g["finder"].iloc[0], "n": len(g),
                     "k": int(ok.sum()), "success": p, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def solved_by(values: np.ndarray, solved: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Empirical CDF of the first-hit cost, counting unsolved runs in n but never as solved.

    With every run censored at the same cap this is the Kaplan-Meier estimate,
    and below the cap it is the success rate within that budget.
    """
    x = np.sort(np.asarray(values, float)[np.asarray(solved, bool)])
    return x, np.arange(1, len(x) + 1) / len(values)


def cost_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Median and IQR of time and collision checks to the first valid hit, and its clearance, over solved runs."""
    def q(s, f):
        return float(s.quantile(f)) if s.notna().any() else np.nan

    rows = []
    for key, g in df.groupby(FIND_CELL):
        s = g[g["solved"]]
        rows.append({**dict(zip(FIND_CELL, key)), "finder": g["finder"].iloc[0], "n": len(g), "n_solved": len(s),
                     "time_median": q(s["time"], .5), "time_q1": q(s["time"], .25), "time_q3": q(s["time"], .75),
                     "checks_median": q(s["first_checks"], .5), "checks_q1": q(s["first_checks"], .25),
                     "checks_q3": q(s["first_checks"], .75),
                     "distance_median": q(s["first_distance_evals"], .5),
                     "queries_median": q(s["first_queries"], .5), "queries_q1": q(s["first_queries"], .25),
                     "queries_q3": q(s["first_queries"], .75),
                     "clearance_median": q(s["first_min_distance"], .5)})
    return pd.DataFrame(rows)


def rate_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-candidate hit probability p (pooled over walls) and the expected time to a first hit.

    p = valid / candidates with a Wilson 95% CI (after zero hits `hi` is the
    bound).  expected_time = (search time per candidate) / p, undefined
    without a hit; expected_time_lo = (search time per candidate) / hi is a
    lower bound that always exists.  Runs that filter their candidates
    (``filters``) are left out: their p is about 1 by construction.
    """
    rows = []
    for key, g in _unfiltered(df).groupby(FIND_CELL):
        k, n = int(g["n_valid"].sum()), int(g["candidates"].sum())
        p, lo, hi = wilson(k, n)
        per_cand = g["search_time"].sum() / n if n else np.nan
        rows.append({**dict(zip(FIND_CELL, key)), "finder": g["finder"].iloc[0], "walls": len(g), "valid": k,
                     "candidates": n, "p": p, "lo": lo, "hi": hi, "s_per_candidate": per_cand,
                     "expected_time": per_cand / p if k else np.nan, "expected_time_lo": per_cand / hi})
    return pd.DataFrame(rows)


def _unfiltered(df: pd.DataFrame) -> pd.DataFrame:
    """The runs whose candidates are proposals, not pre-checked survivors (see `find_runs`)."""
    return df[~df["filters"]] if "filters" in df else df


def wall_difficulty_table(df: pd.DataFrame) -> pd.DataFrame:
    """Static difficulty: the spread over walls of each wall's own hit probability p_wall, per cell (unfiltered runs)."""
    rows = []
    for key, g in _unfiltered(df).groupby(FIND_CELL):
        pw = g["n_valid"] / g["candidates"].where(g["candidates"] > 0)
        rows.append({**dict(zip(FIND_CELL, key)), "finder": g["finder"].iloc[0], "walls": len(g),
                     "p_wall_median": float(pw.median()), "p_wall_q1": float(pw.quantile(.25)),
                     "p_wall_q3": float(pw.quantile(.75)), "walls_no_hit": int((g["n_valid"] == 0).sum())})
    return pd.DataFrame(rows)


def false_positive_table(df: pd.DataFrame) -> pd.DataFrame:
    """For finders that report their own success (IK): reported successes that fail validation, Wilson 95% CI."""
    rows = []
    for key, g in df[df["reported"].notna()].groupby(FIND_CELL):
        k, n = int(g["false_pos"].sum()), int(g["reported"].sum())
        p, lo, hi = wilson(k, n)
        rows.append({**dict(zip(FIND_CELL, key)), "finder": g["finder"].iloc[0], "reported": n,
                     "false_pos": k, "fp_rate": p, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def _slope(eps, valid, cands) -> float:
    p = valid / cands
    return float(np.polyfit(np.log(eps), np.log(p), 1)[0])


def scaling_slopes(df: pd.DataFrame, n_boot: int = 2000, boot_seed: int = 0) -> pd.DataFrame:
    """Slope of log p vs log eps per (finder, beta), with a 95% bootstrap CI that resamples walls.

    Only eps with at least one hit enter the fit (``eps_used``); a bootstrap
    resample in which one of those loses all its hits is dropped
    (``boot_kept`` counts the rest).
    """
    rng = np.random.default_rng(boot_seed)
    rows = []
    for (m, c, b), g in _unfiltered(df).groupby(["method", "config_label", "beta"]):
        tab = g.pivot_table(index="seed", columns="eps", values=["n_valid", "candidates"], aggfunc="sum")
        valid, cands = tab["n_valid"].fillna(0).to_numpy(), tab["candidates"].fillna(0).to_numpy()
        eps = tab["n_valid"].columns.to_numpy(float)
        use = valid.sum(0) > 0
        row = {"method": m, "config_label": c, "beta": b, "finder": g["finder"].iloc[0],
               "eps_used": int(use.sum()), "slope": np.nan, "lo": np.nan, "hi": np.nan, "boot_kept": 0}
        if use.sum() >= 2:
            row["slope"] = _slope(eps[use], valid.sum(0)[use], cands.sum(0)[use])
            boots = []
            for _ in range(n_boot):
                i = rng.integers(0, len(valid), len(valid))
                v, n = valid[i].sum(0)[use], cands[i].sum(0)[use]
                if (v > 0).all():
                    boots.append(_slope(eps[use], v, n))
            if boots:
                row.update(lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)),
                           boot_kept=len(boots))
        rows.append(row)
    return pd.DataFrame(rows)


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty_like(adj)
    out[order] = adj
    return out


PRE_REGISTERED = ("ik-restarts", "uniform-sampling")


def paired_finders(df: pd.DataFrame, labels: list[str] | None = None) -> pd.DataFrame:
    """Exact McNemar on success per wall for every pair of runs, per (beta, eps).

    The ik-restarts vs uniform-sampling comparison was fixed before the
    sweep (``pre_registered``) and is Holm-adjusted over its own cells; the
    other pairs are exploratory and Holm-adjusted together, so adding
    finders never weakens the pre-registered test.
    """
    labels = labels or sorted(df["config_label"].unique())
    rows = []
    for (beta, eps), g in df[df["config_label"].isin(labels)].groupby(["beta", "eps"]):
        s = g.pivot_table(index="seed", columns="config_label", values="solved", aggfunc="first")
        for i, a in enumerate(labels):
            for b in labels[i + 1:]:
                if a not in s or b not in s:
                    continue
                pair = s[[a, b]].dropna()
                sa, sb = pair[a].astype(bool), pair[b].astype(bool)
                counts = [int((sa & sb).sum()), int((sa & ~sb).sum()), int((~sa & sb).sum()),
                          int((~sa & ~sb).sum())]
                rows.append({"beta": beta, "eps": eps, "a": a, "b": b, "walls": len(pair), "both": counts[0],
                             "only_a": counts[1], "only_b": counts[2], "neither": counts[3],
                             "p": mcnemar_exact(*counts), "pre_registered": {a, b} == set(PRE_REGISTERED)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = np.nan
        for pre in (True, False):
            m = out["pre_registered"] == pre
            if m.any():
                out.loc[m, "p_holm"] = holm(out.loc[m, "p"])
    return out


def find_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Every find table, by name."""
    return {"success": success_table(df), "cost": cost_stats(df), "rate": rate_table(df),
            "wall_difficulty": wall_difficulty_table(df), "false_positives": false_positive_table(df),
            "slopes": scaling_slopes(df), "paired": paired_finders(df)}
