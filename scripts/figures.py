"""Figures for the paper from results files.

Connect task:
  success_vs_eps.png     dense re-check success rate vs eps, Wilson 95%, one panel per (beta, walls)
  planner_time.png       median planner time (solve + region build) on successes vs eps, IQR band
  easy_vs_hard.png       success, median planner time and failure modes on easy problems
                         (linear_feasible) vs hard ones, at the (beta, eps) with the most problems
  difficulty_curves.png  success vs binned velocity_utilization and linear_min_distance
  beta_scaling.png       success, median planner time (IRIS region build drawn separately) and
                         collision checks vs beta, one row per eps
  failure_modes.png      100% stacked failure buckets vs eps, one panel per (beta, run)
  ecdf_connect.png       fraction solved vs planner time (log), one panel per (beta, eps); IRIS + GCS
                         drawn twice, total and online (GCS solve only)
  pareto_common.png      median and IQR of path length and of min distance vs time to success, on
                         the problems every compared run solved; second row without the weakest runs
  smoothness.png         peak joint speed and acceleration on the same common problems
  iris_margin.png        IRIS window region effective radius V^(1/d) and region build time vs eps / rho,
                         scaled vs default margin
  complementarity.png    percent of shared problems run A solved and run B did not
Find task:
  find_vs_eps.png        probability of a valid configuration per attempt vs eps, Wilson 95%
  find_scaling.png       hit rate of the uniform-sampling run with the most attempts vs eps (log-log)
                         with eps^3 and eps^7 guides, and
                         the IK restarts' false-positive rate vs eps
  ecdf_find.png          Kaplan-Meier fraction of walls solved vs search time, one panel per (beta, eps)
  find_difficulty.png    walls solved vs binned opening area and eps / rho
  beta_scaling_find.png  walls solved and attempts vs beta

Every figure is skipped when its inputs are absent, so a small file draws what it can.
Long-budget reference runs (analysis.REFERENCE_LABELS) count toward known solvability
but are left out of the comparisons.

Run:  python3 scripts/figures.py results/main.jsonl results/find.jsonl --out figures/
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hitw.analysis import (BUCKETS, REFERENCE_LABELS, check_rng_schemes, common_solved,  # noqa: E402
                           complementarity, connect_frame, counted, display_label, failure_buckets, find_frame,
                           km_ecdf, planner_time, summarize, summarize_find, supported, wilson)
from hitw.cli import load_planner_sources  # noqa: E402
from hitw.harness import load_results  # noqa: E402

# Categorical slots in fixed order (validated light-mode palette).  A planner family keeps
# one hue; its config variants differ by line style and marker.
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
FAMILY = {"kto": 0, "gcs-box": 1, "iris-gcs": 2, "rrt-connect": 3, "linear": 4, "ik-restarts": 0,
          "uniform-sampling": 1}
LINESTYLES = ("-", "--", ":", "-.")
MARKERS = ("o", "s", "^", "D")
TEXT, TEXT2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
SEQUENTIAL = "Blues"
EPS_TICKS = [2, 5, 10, 20]


class Runs:
    """Fixed colour, line style and marker per run, so a run looks the same in every figure."""

    def __init__(self, df: pd.DataFrame):
        pairs = sorted(set(zip(df["method"], df["config_label"])))
        others = sorted({m for m, _ in pairs if m not in FAMILY})
        self.method = {c: m for m, c in pairs}

        def family(m):
            return FAMILY[m] if m in FAMILY else 10 + others.index(m)
        self.order = sorted((c for _, c in pairs), key=lambda c: (family(self.method[c]), c != self.method[c], c))
        self.slot, self.variant = {}, {}
        for c in self.order:
            m = self.method[c]
            self.slot[c] = FAMILY[m] if m in FAMILY else min(5 + others.index(m), len(SLOTS) - 1)
            siblings = [x for x in self.order if self.method[x] == m]
            self.variant[c] = siblings.index(c) % len(LINESTYLES)

    def color(self, c):
        return SLOTS[self.slot[c]]

    def ls(self, c):
        return LINESTYLES[self.variant[c]]

    def marker(self, c):
        return MARKERS[self.variant[c]]

    def name(self, c):
        return display_label(self.method[c], c)

    def line_kw(self, c):
        return {"color": self.color(c), "ls": self.ls(c), "marker": self.marker(c), "lw": 2, "ms": 6,
                "label": self.name(c)}


def _log_ticks(axis) -> None:
    """Plain-number log ticks: 1, 2 and 5 x 10^k over a short span, one per decade over a long one."""
    lo, hi = sorted(abs(v) for v in axis.get_view_interval())
    decades = np.log10(hi / lo) if lo > 0 else np.inf
    if decades < 1.0:
        # a sub-decade span holds too few 1-2-5 ticks, so matplotlib would fall back to every integer multiple
        ticks = sorted({float(f"{v:.2g}") for v in np.geomspace(lo, hi, 6)[1:-1]})
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    else:
        axis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0) if decades <= 1.5 else (1.0,)))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def style(ax, xlabel: str = "", ylabel: str = "", title: str = "", *, logx=False, logy=False, eps_axis=False):
    if logx or eps_axis:
        ax.set_xscale("log")
        _log_ticks(ax.xaxis)
    if logy:
        ax.set_yscale("log")
        _log_ticks(ax.yaxis)
    if eps_axis:
        ax.set_xticks(EPS_TICKS)
        ax.set_xticklabels([str(t) for t in EPS_TICKS])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def grid_axes(nrows: int, ncols: int, w: float = 4.0, h: float = 3.4, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False, **kw)
    return fig, axes


def legend_below(fig, axes, ncol: int = 3):
    handles, labels = {}, []
    for ax in np.ravel(axes):
        for hd, lb in zip(*ax.get_legend_handles_labels()):
            if lb not in handles:
                handles[lb] = hd
                labels.append(lb)
    if handles:
        fig.legend([handles[lb] for lb in labels], labels, loc="lower center", ncol=ncol, frameon=False, fontsize=8,
                   bbox_to_anchor=(0.5, -0.01))
        fig.subplots_adjust(bottom=0.12 + 0.03 * ((len(labels) - 1) // ncol))


def save(fig, path: Path, title: str) -> Path:
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def comparable(df: pd.DataFrame) -> pd.DataFrame:
    """The counted trials of every run except the long-budget reference runs."""
    df = counted(df)
    return df[~df["config_label"].isin(REFERENCE_LABELS)] if len(df) else df


def panel_title(beta: float, walls: int | None = None, eps: float | None = None) -> str:
    parts = [f"beta = {beta:g}"]
    if eps is not None:
        parts.append(f"eps = {1e3 * eps:g} mm")
    if walls is not None:
        parts.append(f"{walls} wall{'s' if walls != 1 else ''}")
    return ", ".join(parts)


def offsets(n: int, spread: float = 0.025) -> np.ndarray:
    """Small multiplicative x offsets that keep saturated series apart."""
    return 1.0 + spread * (np.arange(n) - (n - 1) / 2)


# --- connect: success and time vs eps -------------------------------------------------

def success_vs_eps(df: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    summ = summarize(comparable(df))
    summ = summ[summ["n"] > 0]
    if not len(summ):
        return None
    panels = sorted(set(zip(summ["beta"], summ["n_walls"])))
    fig, axes = grid_axes(1, len(panels), 4.2, 4.0, sharey=True)
    for ax, (b, w) in zip(axes[0], panels):
        sub = summ[(summ["beta"] == b) & (summ["n_walls"] == w)]
        labs = [c for c in runs.order if c in set(sub["config_label"])]
        for off, lab in zip(offsets(len(labs)), labs):
            g = sub[sub["config_label"] == lab].sort_values("eps")
            yerr = [np.maximum(0.0, g["p"] - g["lo"]), np.maximum(0.0, g["hi"] - g["p"])]
            ax.errorbar(1e3 * g["eps"] * off, g["p"], yerr=yerr, capsize=3, **runs.line_kw(lab))
        ax.set_ylim(-0.03, 1.03)
        style(ax, "clearance eps (mm)", "success rate" if ax is axes[0][0] else "", panel_title(b, w), eps_axis=True)
    legend_below(fig, axes)
    return save(fig, path, "Dense re-check success vs clearance (Wilson 95%)")


def planner_time_vs_eps(df: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    df = comparable(df)
    df = df[df["success"]].copy() if len(df) else df
    if not len(df):
        return None
    df["planner_time"] = planner_time(df)
    panels = sorted(set(zip(df["beta"], df["n_walls"])))
    fig, axes = grid_axes(1, len(panels), 4.2, 4.0, sharey=True)
    for ax, (b, w) in zip(axes[0], panels):
        sel = df[(df["beta"] == b) & (df["n_walls"] == w)]
        labs = [c for c in runs.order if c in set(sel["config_label"])]
        for off, lab in zip(offsets(len(labs), 0.02), labs):
            q = sel[sel["config_label"] == lab].groupby("eps")["planner_time"].quantile([0.25, 0.5, 0.75]).unstack()
            x = 1e3 * q.index.values * off
            ax.fill_between(x, q[0.25], q[0.75], color=runs.color(lab), alpha=0.15, linewidth=0)
            ax.plot(x, q[0.5], **runs.line_kw(lab))
        style(ax, "clearance eps (mm)", "planner time, s (median, IQR)" if ax is axes[0][0] else "",
              panel_title(b, w), logy=True, eps_axis=True)
    legend_below(fig, axes)
    return save(fig, path, "Planner time on successful trials (solve + region build)")


# --- connect: easy vs hard --------------------------------------------------------------

def _hard_cell(df: pd.DataFrame):
    """The (pose_mode, beta, eps) with the most problems of known difficulty, both classes present."""
    probs = df[df["linear_feasible"].notna()].drop_duplicates(["seed", "beta", "eps", "n_walls", "pose_mode"])
    best, n_best = None, 0
    for key, g in probs.groupby(["pose_mode", "beta", "eps"]):
        classes = set(g["linear_feasible"].astype(bool))
        if classes == {True, False} and len(g) > n_best:
            best, n_best = key, len(g)
    return best


def easy_vs_hard(df: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    df = comparable(df)
    df = df[df["method"] != "linear"] if len(df) else df
    cell = _hard_cell(df) if len(df) else None
    if cell is None:
        return None
    pm, b, e = cell
    sel = df[(df["pose_mode"] == pm) & (df["beta"] == b) & (df["eps"] == e) & df["linear_feasible"].notna()].copy()
    sel["hard"] = ~sel["linear_feasible"].astype(bool)
    sel["bucket"] = failure_buckets(sel)
    sel["planner_time"] = planner_time(sel)
    labs = [c for c in runs.order if c in set(sel["config_label"])]
    y = np.arange(len(labs))
    fig, axes = grid_axes(1, 3, 4.6, 0.5 * len(labs) + 2.2)
    for hard, mk, dy in ((False, "o", -0.15), (True, "s", 0.15)):
        for i, lab in enumerate(labs):
            g = sel[(sel["config_label"] == lab) & (sel["hard"] == hard)]
            if not len(g):
                continue
            p, lo, hi = wilson(int(g["success"].sum()), len(g))
            face = runs.color(lab) if not hard else "white"
            axes[0][0].errorbar([p], [i + dy], xerr=[[p - lo], [hi - p]], color=runs.color(lab), marker=mk, mfc=face,
                                ms=7, capsize=3, lw=1.5, ls="none")
            ok = g[g["success"]]["planner_time"]
            if len(ok):
                axes[0][1].plot([ok.median()], [i + dy], color=runs.color(lab), marker=mk, mfc=face, ms=7, ls="none")
    for ax in axes[0][:2]:
        ax.set_yticks(y)
        ax.set_yticklabels([runs.name(c) for c in labs], fontsize=8)
        ax.invert_yaxis()
    axes[0][0].set_xlim(-0.03, 1.03)
    n_easy = sel[~sel["hard"]].drop_duplicates(["seed", "n_walls"]).shape[0]
    n_hard = sel[sel["hard"]].drop_duplicates(["seed", "n_walls"]).shape[0]
    style(axes[0][0], "success rate (Wilson 95%)", "", f"filled: easy (n = {n_easy}), open: hard (n = {n_hard})")
    style(axes[0][1], "median planner time on successes, s", "", "same encoding", logx=True)
    ax = axes[0][2]
    rows = [(lab, hard) for lab in labs for hard in (False, True)]
    left = np.zeros(len(rows))
    for k, bucket in enumerate(BUCKETS):
        frac = np.array([((g := sel[(sel["config_label"] == lab) & (sel["hard"] == hard)])["bucket"] == bucket).mean()
                         if len(g) else 0.0 for lab, hard in rows])
        ax.barh(np.arange(len(rows)), frac, left=left, color=SLOTS[k], edgecolor="white", linewidth=1, label=bucket)
        left += frac
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([f"{runs.name(lab)} ({'hard' if hard else 'easy'})" for lab, hard in rows], fontsize=7)
    ax.invert_yaxis()
    style(ax, "fraction of trials", "", "outcome")
    legend_below(fig, axes[:, 2:], ncol=4)
    return save(fig, path, f"Easy vs hard problems ({pm} poses, {panel_title(b, eps=e)}); "
                           "hard = the straight line fails the re-check")


def _binned_success(ax, sel, runs, col, bins, xlabel, title):
    x = pd.to_numeric(sel[col], errors="coerce")
    ok = x.notna()
    if ok.sum() < 2:
        return False
    sel = sel[ok].assign(_bin=pd.qcut(x[ok], q=bins, duplicates="drop"))
    for lab in [c for c in runs.order if c in set(sel["config_label"])]:
        g = sel[sel["config_label"] == lab].groupby("_bin", observed=True)
        mid = [iv.mid for iv in g.groups]
        ax.plot(mid, g["success"].mean().values, **runs.line_kw(lab))
    ax.set_ylim(-0.03, 1.03)
    style(ax, xlabel, "success rate", title)
    return True


def difficulty_curves(df: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    df = comparable(df)
    if not len(df):
        return None
    fig, axes = grid_axes(1, 2, 4.6, 3.8)
    a = _binned_success(axes[0][0], df, runs, "velocity_utilization", 4, "velocity utilization (quartile bins)",
                        "straight-line time / time available")
    b = _binned_success(axes[0][1], df, runs, "linear_min_distance", 4,
                        "straight-line minimum distance, m (quartile bins)", "negative = collision depth")
    if not (a or b):
        plt.close(fig)
        return None
    legend_below(fig, axes)
    return save(fig, path, "Success vs problem difficulty (all counted trials)")


# --- connect: beta scaling and failure modes ---------------------------------------------

def beta_scaling(df: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    df = comparable(df)
    if not len(df) or df["beta"].nunique() < 2:
        return None
    df = df.copy()
    df["planner_time"] = planner_time(df)
    eps_rows = sorted(df["eps"].unique(), reverse=True)[:4]
    betas = sorted(df["beta"].unique())
    spread = 0.015 * (betas[-1] - betas[0])
    fig, axes = grid_axes(len(eps_rows), 3, 4.2, 3.2)
    for r, e in enumerate(eps_rows):
        sel = df[df["eps"] == e]
        labs = [c for c in runs.order if c in set(sel["config_label"])]
        for i, lab in enumerate(labs):
            g = sel[sel["config_label"] == lab].groupby("beta")
            dx = spread * (i - (len(labs) - 1) / 2)          # keeps saturated series apart
            axes[r][0].plot(g["success"].mean().index + dx, g["success"].mean().values, **runs.line_kw(lab))
            ok = sel[(sel["config_label"] == lab) & sel["success"]].groupby("beta")
            if len(ok):
                axes[r][1].plot(ok["solve_time"].median().index, ok["solve_time"].median().values, **runs.line_kw(lab))
                build = ok["region_build_time"].median()
                if build.notna().any():
                    axes[r][1].plot(build.index, build.values, color=runs.color(lab), ls=":", marker="x", lw=1.5,
                                    label=f"{runs.name(lab)}: region build")
            checks = g["n_collision_checks"].median()
            if checks.notna().any() and (checks > 0).any():
                axes[r][2].plot(checks.index, checks.values, **runs.line_kw(lab))
        axes[r][0].set_ylim(-0.03, 1.03)
        style(axes[r][0], "beta (rad)", "success rate", f"eps = {1e3 * e:g} mm")
        style(axes[r][1], "beta (rad)", "median solve time on successes, s", "", logy=True)
        style(axes[r][2], "beta (rad)", "median collision checks", "", logy=True)
    legend_below(fig, axes)
    return save(fig, path, "Scaling from planar (beta = 0) to 7-DOF motion on shared base poses")


def failure_modes(df: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    df = comparable(df)
    if not len(df):
        return None
    df = df.assign(bucket=failure_buckets(df))
    betas = sorted(df["beta"].unique())
    labs = [c for c in runs.order if c in set(df["config_label"])]
    fig, axes = grid_axes(len(betas), len(labs), 2.8, 2.8, sharey=True)
    for r, b in enumerate(betas):
        for c, lab in enumerate(labs):
            ax = axes[r][c]
            g = df[(df["beta"] == b) & (df["config_label"] == lab)]
            eps = sorted(g["eps"].unique())
            bottom = np.zeros(len(eps))
            for k, bucket in enumerate(BUCKETS):
                frac = np.array([(g[g["eps"] == e]["bucket"] == bucket).mean() for e in eps])
                ax.bar(np.arange(len(eps)), frac, bottom=bottom, color=SLOTS[k], edgecolor="white", linewidth=1,
                       width=0.8, label=bucket)
                bottom += frac
            ax.set_xticks(np.arange(len(eps)))
            ax.set_xticklabels([f"{1e3 * e:.3g}" for e in eps], fontsize=7)
            style(ax, "eps (mm)" if r == len(betas) - 1 else "", "fraction" if c == 0 else "",
                  f"{runs.name(lab)}, beta = {b:g}" if r == 0 else f"beta = {b:g}")
    legend_below(fig, axes, ncol=4)
    return save(fig, path, "Outcome of every trial by clearance")


# --- connect: time-to-solve curves ------------------------------------------------------

def _ecdf_steps(times: np.ndarray, n: int):
    t = np.sort(times)
    return np.concatenate([[t[0]], t]), np.concatenate([[0.0], np.arange(1, len(t) + 1) / n])


def ecdf_connect(df: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    df = comparable(df)
    if not len(df) or not df["success"].any():
        return None
    cells = sorted(set(zip(df["beta"], df["eps"])), key=lambda x: (x[0], -x[1]))
    betas = sorted({b for b, _ in cells})
    epss = sorted({e for _, e in cells}, reverse=True)
    fig, axes = grid_axes(len(betas), len(epss), 3.0, 2.8, sharey=True)
    for r, b in enumerate(betas):
        for c, e in enumerate(epss):
            ax, sel = axes[r][c], df[(df["beta"] == b) & (df["eps"] == e)]
            for lab in [x for x in runs.order if x in set(sel["config_label"])]:
                g = sel[sel["config_label"] == lab]
                ok = g[g["success"]]
                if not len(ok):
                    continue
                total = planner_time(ok).values
                kw = runs.line_kw(lab) | {"marker": None, "lw": 1.6}
                if runs.method[lab] == "iris-gcs":
                    kw["label"] = f"{runs.name(lab)} (total)"
                    ax.step(*_ecdf_steps(pd.to_numeric(ok["solve_time"]).values, len(g)), where="post",
                            color=runs.color(lab), lw=1.2, ls=(0, (1, 1)), label=f"{runs.name(lab)} (online only)")
                ax.step(*_ecdf_steps(total, len(g)), where="post", **kw)
            ax.set_ylim(0, 1.02)
            style(ax, "planner time, s" if r == len(betas) - 1 else "", "fraction solved" if c == 0 else "",
                  panel_title(b, eps=e), logx=True)
    legend_below(fig, axes)
    return save(fig, path, "Fraction of problems solved within a given planner time")


# --- connect: common-solved comparisons ----------------------------------------------------

WEAK = ("linear", "gcs-box")


def _common_panels(df, runs):
    labs = [c for c in runs.order if c in set(df["config_label"])]
    sets = [("all compared runs", labs)]
    strong = [c for c in labs if runs.method[c] not in WEAK]
    if len(strong) >= 2 and strong != labs:
        sets.append(("without linear and gcs-box", strong))
    out = []
    for title, ls in sets:
        sub, n_common, n_shared = common_solved(df, ls)
        if n_common:
            out.append((title, ls, sub, n_common, n_shared))
    return out


def pareto_common(df: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    df = comparable(df)
    panels = _common_panels(df, runs) if len(df) else []
    if not panels:
        return None
    fig, axes = grid_axes(len(panels), 2, 4.8, 3.8)
    for r, (title, labs, sub, n_common, n_shared) in enumerate(panels):
        sub = sub.assign(time=planner_time(sub))
        for c, (col, ylabel) in enumerate((("path_length", "path length, rad"),
                                           ("min_signed_distance", "min signed distance, m"))):
            ax = axes[r][c]
            for lab in labs:
                g = sub[sub["config_label"] == lab]
                tx, ty = g["time"].quantile([0.25, 0.5, 0.75]), pd.to_numeric(g[col]).quantile([0.25, 0.5, 0.75])
                ax.errorbar([tx[0.5]], [ty[0.5]], xerr=[[tx[0.5] - tx[0.25]], [tx[0.75] - tx[0.5]]],
                            yerr=[[ty[0.5] - ty[0.25]], [ty[0.75] - ty[0.5]]], color=runs.color(lab),
                            marker=runs.marker(lab), ms=8, capsize=3, lw=1.5, label=runs.name(lab))
            style(ax, "time to success, s (median, IQR)", ylabel,
                  f"{title}: N_common = {n_common} of {n_shared} shared ({100 * n_common / n_shared:.0f}%)",
                  logx=True)
    legend_below(fig, axes)
    return save(fig, path, "Quality vs time on problems every compared run solved")


def smoothness(df: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    df = comparable(df)
    panels = _common_panels(df, runs) if len(df) else []
    if not panels:
        return None
    title, labs, sub, n_common, n_shared = panels[-1]
    fig, axes = grid_axes(1, 2, 0.6 * len(labs) + 3.0, 3.8)
    rng = np.random.default_rng(0)
    for c, (col, ylabel) in enumerate((("peak_joint_vel", "peak joint speed, rad/s"),
                                       ("peak_joint_accel", "peak joint acceleration, rad/s^2"))):
        ax = axes[0][c]
        data = [pd.to_numeric(sub[sub["config_label"] == lab][col]).dropna().values for lab in labs]
        if not any(len(d) for d in data):
            continue
        ax.boxplot([d if len(d) else [np.nan] for d in data], positions=np.arange(len(labs)), widths=0.5,
                   showfliers=False, medianprops={"color": TEXT})
        for i, (lab, d) in enumerate(zip(labs, data)):
            ax.plot(i + rng.uniform(-0.15, 0.15, len(d)), d, ls="none", marker=runs.marker(lab), ms=3,
                    color=runs.color(lab), alpha=0.6)
        ax.set_xticks(np.arange(len(labs)))
        ax.set_xticklabels([runs.name(lab) for lab in labs], rotation=30, ha="right", fontsize=8)
        style(ax, "", ylabel, f"{title}, N_common = {n_common}", logy=col == "peak_joint_accel")
    return save(fig, path, "Smoothness on common solved problems (accelerations of C0 paths are set by the 1 ms grid)")


# --- connect: IRIS margin and complementarity -------------------------------------------------

def iris_margin(df: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    df = supported(df)
    rows = []
    for r in df[df["method"] == "iris-gcs"].to_dict("records") if len(df) else []:
        vol = r.get("region_volume")
        if not isinstance(vol, dict) or r.get("eps_over_rho") is None:
            continue
        wins = [w for w in vol.get("windows", []) if w.get("ellipsoid")]
        radius = np.median([w["ellipsoid"] ** (1.0 / w["dim"]) for w in wins]) if wins else np.nan
        rows.append({"config_label": r["config_label"], "x": r["eps_over_rho"], "radius": radius,
                     "build": r.get("region_build_time")})
    if not rows:
        return None
    d = pd.DataFrame(rows)
    fig, axes = grid_axes(1, 2, 4.6, 3.8)
    for lab in [c for c in runs.order if c in set(d["config_label"])]:
        g = d[d["config_label"] == lab].groupby("x")
        for c, col in enumerate(("radius", "build")):
            m = g[col].median()
            if m.notna().any():
                axes[0][c].plot(m.index, m.values, **runs.line_kw(lab))
    style(axes[0][0], "eps / rho (rad)", "window region V^(1/d) (median)", "region size", logx=True, logy=True)
    style(axes[0][1], "eps / rho (rad)", "region build time, s (median)", "build cost", logx=True, logy=True)
    legend_below(fig, axes)
    return save(fig, path, "IRIS window regions vs configuration-space clearance")


def complementarity_map(df: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    df = comparable(df)
    labs = [c for c in runs.order if c in set(df["config_label"])] if len(df) else []
    if len(labs) < 2:
        return None
    _, pct = complementarity(df, labs)
    fig, axes = grid_axes(1, 1, 0.7 * len(labs) + 2.5, 0.6 * len(labs) + 2.0)
    ax = axes[0][0]
    im = ax.imshow(pct.values, cmap=SEQUENTIAL, vmin=0, vmax=max(1.0, np.nanmax(pct.values)))
    for i in range(len(labs)):
        for j in range(len(labs)):
            v = pct.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 * np.nanmax(pct.values) else TEXT)
    names = [runs.name(c) for c in labs]
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("... and this run failed", color=TEXT2)
    ax.set_ylabel("this run solved ...", color=TEXT2)
    fig.colorbar(im, ax=ax, label="% of shared problems")
    return save(fig, path, "Complementarity: problems one run solves that another does not")


# --- find -------------------------------------------------------------------------------------

def find_vs_eps(fd: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    summ = summarize_find(fd)
    summ = summ[summ["attempts"] > 0]
    if not len(summ):
        return None
    betas = sorted(summ["beta"].unique())
    unit = {"ik-restarts": "per restart", "uniform-sampling": "per sample"}
    fig, axes = grid_axes(1, len(betas), 4.4, 4.0, sharey=True)
    for ax, b in zip(axes[0], betas):
        for lab in [c for c in runs.order if c in set(summ["config_label"])]:
            g = summ[(summ["beta"] == b) & (summ["config_label"] == lab)].sort_values("eps")
            if not len(g):
                continue
            name = runs.name(lab) + (f" ({unit[runs.method[lab]]})" if runs.method[lab] in unit else "")
            x, p, lo, hi = 1e3 * g["eps"].values, g["p"].values, g["lo"].values, g["hi"].values
            hit = p > 0
            if hit.any():
                ax.errorbar(x[hit], p[hit], yerr=[np.maximum(0, p[hit] - lo[hit]), np.maximum(0, hi[hit] - p[hit])],
                            capsize=3, **(runs.line_kw(lab) | {"label": name}))
            if (~hit).any():
                ax.plot(x[~hit], (3.0 / g["attempts"].values)[~hit], ls="none", marker="v", ms=8, mfc="none",
                        mec=runs.color(lab), mew=2, label=f"{name}: 0 hits, 95% upper bound")
        style(ax, "clearance eps (mm)", "probability of a valid crossing" if ax is axes[0][0] else "",
              f"beta = {b:g} ({3 if b == 0 else 7} free joints)", logy=True, eps_axis=True)
    legend_below(fig, axes, ncol=2)
    return save(fig, path, "Find task: probability per attempt (Wilson 95%)")


def find_scaling(fd: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    summ = summarize_find(fd)
    sampling = summ[summ["method"] == "uniform-sampling"]
    # the uniform-sampling run with the most attempts estimates the hit rate best
    best = sampling.groupby("config_label")["attempts"].sum().idxmax() if len(sampling) else None
    us = sampling[(sampling["config_label"] == best) & (sampling["valid"] > 0)]
    ik = fd[(fd["method"] == "ik-restarts") & fd["reported"].notna()]
    if not len(us) and not len(ik):
        return None
    fig, axes = grid_axes(1, 2, 4.6, 3.8)
    ax = axes[0][0]
    betas = sorted(summ["beta"].unique())
    for k, b in enumerate(betas):
        g = us[us["beta"] == b].sort_values("eps")
        if len(g):
            ax.errorbar(1e3 * g["eps"], g["p"], yerr=[g["p"] - g["lo"], g["hi"] - g["p"]], color=SLOTS[k],
                        marker=MARKERS[k % 4], lw=2, capsize=3, label=f"beta = {b:g}")
    if len(us):
        e0, p0 = 1e3 * us["eps"].max(), us.loc[us["eps"].idxmax(), "p"]
        xs = np.geomspace(2, 20, 20)
        for power, lsty in ((3, "--"), (7, ":")):
            ax.plot(xs, p0 * (xs / e0) ** power, color=TEXT2, ls=lsty, lw=1, label=f"eps^{power}")
    style(ax, "clearance eps (mm)", "uniform-sampling hit rate",
          f"{runs.name(best)}: hit rate (Wilson 95%)" if best else "hit rate", logy=True, eps_axis=True)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.text(0.5, 0.5, "no valid samples", transform=ax.transAxes, ha="center", color=TEXT2)
    ax = axes[0][1]
    if len(ik):
        for k, b in enumerate(betas):
            g = ik[ik["beta"] == b].groupby("eps")[["false_pos", "reported"]].sum()
            g = g[g["reported"] > 0]
            if len(g):
                ax.plot(1e3 * g.index, g["false_pos"] / g["reported"], color=SLOTS[k], marker=MARKERS[k % 4], lw=2,
                        label=f"beta = {b:g}")
        ax.set_ylim(-0.03, 1.03)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
    style(ax, "clearance eps (mm)", "false positives / reported successes", "IK restarts: SNOPT false positives",
          eps_axis=True)
    return save(fig, path, "Find task scaling with clearance (guides: eps^3 for 3 free joints, eps^7 for 7)")


def ecdf_find(fd: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    if not len(fd):
        return None
    betas, epss = sorted(fd["beta"].unique()), sorted(fd["eps"].unique(), reverse=True)
    fig, axes = grid_axes(len(betas), len(epss), 3.0, 2.8, sharex=True, sharey=True)
    drawn = False
    for r, b in enumerate(betas):
        for c, e in enumerate(epss):
            ax, sel = axes[r][c], fd[(fd["beta"] == b) & (fd["eps"] == e)]
            for lab in [x for x in runs.order if x in set(sel["config_label"])]:
                g = sel[sel["config_label"] == lab]
                observed = g["time_to_first_valid"].notna().values
                times = np.where(observed, g["time_to_first_valid"].fillna(0), g["search_time"]).astype(float)
                t, f = km_ecdf(times, observed)
                if len(t):
                    drawn = True
                    ax.step(np.concatenate([[t[0]], t]), np.concatenate([[0.0], f]), where="post",
                            **(runs.line_kw(lab) | {"marker": None}))
            ax.set_ylim(0, 1.02)
            style(ax, "search time, s" if r == len(betas) - 1 else "", "fraction of walls solved" if c == 0 else "",
                  panel_title(b, eps=e), logx=True)
    if not drawn:
        plt.close(fig)
        return None
    legend_below(fig, axes)
    return save(fig, path, "Find task: fraction of walls with a valid crossing by search time (Kaplan-Meier)")


def find_difficulty(fd: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    fd = fd.assign(success=fd["n_valid"] > 0) if len(fd) else fd
    if not len(fd):
        return None
    fig, axes = grid_axes(1, 2, 4.6, 3.8)
    a = _binned_success(axes[0][0], fd, runs, "opening_area", 4, "opening area, m^2 (quartile bins)", "opening size")
    b = _binned_success(axes[0][1], fd, runs, "eps_over_rho", 4, "eps / rho, rad (quartile bins)",
                        "configuration-space clearance")
    if not (a or b):
        plt.close(fig)
        return None
    for ax in axes[0]:
        ax.set_ylabel("fraction of walls solved", color=TEXT2)
    legend_below(fig, axes)
    return save(fig, path, "Find task: walls solved vs wall difficulty")


def beta_scaling_find(fd: pd.DataFrame, runs: Runs, path: Path) -> Path | None:
    if not len(fd) or fd["beta"].nunique() < 2:
        return None
    fig, axes = grid_axes(1, 2, 4.6, 3.8)
    for lab in [c for c in runs.order if c in set(fd["config_label"])]:
        g = fd[fd["config_label"] == lab].groupby("beta")
        solved, attempts = g["n_valid"].apply(lambda s: (s > 0).mean()), g["n_attempts"].median()
        axes[0][0].plot(solved.index, solved.values, **runs.line_kw(lab))
        axes[0][1].plot(attempts.index, attempts.values, **runs.line_kw(lab))
    axes[0][0].set_ylim(-0.03, 1.03)
    style(axes[0][0], "beta (rad)", "fraction of walls solved", "success")
    style(axes[0][1], "beta (rad)", "median attempts per wall", "effort", logy=True)
    legend_below(fig, axes)
    return save(fig, path, "Find task: scaling from planar to 7-DOF on shared base poses")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", nargs="+", help="results files (connect and/or find records)")
    ap.add_argument("--out", default="figures", help="directory for the PNGs")
    args = ap.parse_args(argv)
    out = Path(args.out)
    records = []
    for p in args.results:
        load_planner_sources(Path(p))
        records += load_results(p)
    connect = connect_frame([r for r in records if r["task"] == "connect"])
    find = pd.concat([d for d in (find_frame(p) for p in args.results) if len(d)], ignore_index=True) \
        if any(r["task"] == "find" for r in records) else pd.DataFrame()
    for frame in (connect, find):
        check_rng_schemes(frame)
    written = []
    if len(connect):
        runs = Runs(connect)
        for fn, name in ((success_vs_eps, "success_vs_eps"), (planner_time_vs_eps, "planner_time"),
                         (easy_vs_hard, "easy_vs_hard"), (difficulty_curves, "difficulty_curves"),
                         (beta_scaling, "beta_scaling"), (failure_modes, "failure_modes"),
                         (ecdf_connect, "ecdf_connect"), (pareto_common, "pareto_common"),
                         (smoothness, "smoothness"), (iris_margin, "iris_margin"),
                         (complementarity_map, "complementarity")):
            written.append(fn(connect, runs, out / f"{name}.png"))
    if len(find):
        runs = Runs(find)
        for fn, name in ((find_vs_eps, "find_vs_eps"), (find_scaling, "find_scaling"), (ecdf_find, "ecdf_find"),
                         (find_difficulty, "find_difficulty"), (beta_scaling_find, "beta_scaling_find")):
            written.append(fn(find, runs, out / f"{name}.png"))
    written = [p for p in written if p is not None]
    print("\n".join(str(p) for p in written) or "no records")
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
