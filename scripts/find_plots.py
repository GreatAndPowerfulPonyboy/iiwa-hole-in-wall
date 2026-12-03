"""Find-task figures (PDF), drawn by scripts/figures.py.

Grids, one row per beta and one column per eps (largest first), shared axes:
  find_ecdf_time      fraction of walls solved vs seconds (= success within that budget)
  find_ecdf_checks    fraction solved vs geometry queries to the first hit (log x)
  find_cost_time      seconds to the first hit, one dot per solved wall, median tick (log y)
  find_cost_checks    the same for geometry queries (collision checks + distance queries)
  find_status         outcome counts per finder
Across betas:
  find_success_vs_eps  success within the budget vs eps, Wilson 95%, one panel per beta
  find_rate_vs_eps     per-candidate hit probability p vs eps (log-log); open markers are
                       95% upper bounds after zero hits; finders that pre-check candidates are
                       left out (analysis.rate_table)
  find_heatmap         success over eps x beta, one panel per finder

Each finder keeps one colour and one marker in every figure (`figures.Runs`); five
hues cannot all be told apart under colour-vision deficiency, so the marker
carries identity too, and every figure with more than one finder has a legend.
"""

from pathlib import Path

import matplotlib.colors
import matplotlib.ticker
import numpy as np
import pandas as pd

from figures import TEXT, TEXT2, Runs, grid_axes, legend_below, offsets, save, style
from hitw.analysis import rate_table, solved_by, success_table

# Status palette, kept apart from the series hues: good green and critical red, with the two
# "ran out" outcomes in neutral grays between them so the red-green pair never touches.
STATUS_COLORS = {"found": "#0aac23", "budget_exhausted": "#c2c2c2", "sample_cap": "#7a7974", "crashed": "#dc3c3d"}
# One-hue sequential ramp (blue 100 -> 700) for the success heatmap.
BLUES = matplotlib.colors.LinearSegmentedColormap.from_list(
    "hitw_blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
SURFACE = "white"


def _eps_ticks(ax, eps) -> None:
    """Ticks at the grid's eps values (mm) on a log axis."""
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(sorted(1e3 * np.asarray(eps))))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def _mm(e: float) -> str:
    return f"eps = {1e3 * e:g} mm"


def _grid(df: pd.DataFrame, w: float = 3.2, h: float = 2.5, **kw):
    """Axes for one panel per (beta, eps): rows beta ascending, columns eps descending."""
    betas, eps = sorted(df["beta"].unique()), sorted(df["eps"].unique(), reverse=True)
    fig, axes = grid_axes(len(betas), len(eps), w=w, h=h, **kw)
    return fig, axes, betas, eps


def _label_grid(axes, betas, eps, xlabel: str, ylabel: str) -> None:
    """Column titles on the top row, beta in each row's y label, x labels on the bottom row only."""
    for i, b in enumerate(betas):
        for j, e in enumerate(eps):
            ax = axes[i][j]
            ax.set_title(_mm(e) if i == 0 else "", loc="left", fontsize=10, color=TEXT)
            ax.set_xlabel(xlabel if i == len(betas) - 1 else "", color=TEXT2)
            ax.set_ylabel(f"beta = {b:g}\n{ylabel}" if j == 0 else "", color=TEXT2)


def _marker_kw(runs: Runs, c, ms: float = 6.5) -> dict:
    """A filled finder marker with a surface ring, so it stays legible where marks overlap."""
    return {"marker": runs.marker(c), "ms": ms, "mfc": runs.color(c), "mec": SURFACE, "mew": 1.2, "ls": "none"}


def ecdf(df: pd.DataFrame, runs: Runs, path: Path, col: str) -> Path:
    log = col == "first_queries"
    fig, axes, betas, eps = _grid(df, sharex=True, sharey=True)
    for i, b in enumerate(betas):
        for j, e in enumerate(eps):
            ax, d = axes[i][j], df[(df["beta"] == b) & (df["eps"] == e)]
            for c in runs.order:
                g = d[d["config_label"] == c]
                if not len(g):
                    continue
                x, y = solved_by(g["time"] if col == "time" else g[col], g["solved"])
                if log and not len(x):
                    continue                       # nothing to draw on a log axis
                end = g["budget"].max() if col == "time" else x.max()
                start = x.min() if log else 0
                ax.step(np.r_[start, x, end], np.r_[0, y, y[-1] if len(y) else 0], where="post",
                        color=runs.color(c), lw=1.8, solid_joinstyle="round", label=runs.name(c))
                if len(x):                         # end marker at the last hit: identity without colour
                    ax.plot([x[-1]], [y[-1]], **_marker_kw(runs, c))
            style(ax, logx=log)
            ax.set_ylim(0, 1.04)
    _label_grid(axes, betas, eps, "geometry queries to first hit" if log else "seconds", "fraction solved")
    n = df.groupby(["beta", "eps", "config_label"]).size()
    _legend(fig, axes, runs)
    what = "geometry queries (collision + distance)" if log else "time"
    sizes = f"n = {n.iloc[0]} walls per curve" if n.nunique() == 1 else "n walls per curve varies"
    return save(fig, path, f"Fraction of walls solved vs {what} ({sizes}; unsolved walls count, never as solved)")


def _legend(fig, axes, runs: Runs, ncol: int = 5) -> None:
    """One legend entry per finder: its line with its end marker (the curves carry the marker at their end only)."""
    legend_below(fig, axes, ncol=ncol)
    by_name = {runs.name(c): c for c in runs.order}
    for leg in fig.legends:
        for hd, txt in zip(leg.legend_handles, leg.get_texts()):
            if (c := by_name.get(txt.get_text())) is not None:
                hd.set(marker=runs.marker(c), markerfacecolor=runs.color(c), markeredgecolor=SURFACE,
                       markersize=6.5)


def cost(df: pd.DataFrame, runs: Runs, path: Path, col: str) -> Path:
    """One dot per solved wall (n <= a few dozen), median as a tick: no box drawn over 3 points."""
    fig, axes, betas, eps = _grid(df, sharex=True, sharey=True)
    rng = np.random.default_rng(0)
    xs = np.arange(len(runs.order))
    for i, b in enumerate(betas):
        for j, e in enumerate(eps):
            ax, d = axes[i][j], df[(df["beta"] == b) & (df["eps"] == e)]
            for k, c in enumerate(runs.order):
                g = d[d["config_label"] == c]
                v = g[g["solved"]][col].dropna().to_numpy()
                if len(v):
                    ax.plot(k + rng.uniform(-0.18, 0.18, len(v)), v, alpha=0.85, **_marker_kw(runs, c, ms=5))
                    ax.plot([k - 0.3, k + 0.3], [np.median(v)] * 2, color=TEXT, lw=1.6, solid_capstyle="round")
                ax.annotate(f"{len(v)}/{len(g)}", (k, 1), xycoords=("data", "axes fraction"), xytext=(0, -1),
                            textcoords="offset points", ha="center", va="top", fontsize=6.5, color=TEXT2)
            style(ax, logy=bool((df[col] > 0).any()))
            ax.set_xticks(xs, [runs.name(c) for c in runs.order] if i == len(betas) - 1 else [],
                          rotation=35, ha="right", fontsize=7)
            ax.set_xlim(-0.6, len(xs) - 0.4)
    ax0 = axes[0][0]                               # shared y: headroom for solved/n, set once
    lo, hi = ax0.get_ylim()
    ax0.set_ylim(lo, hi * 4 if ax0.get_yscale() == "log" else hi * 1.15)
    label = "seconds to first hit" if col == "time" else "queries to first hit"
    _label_grid(axes, betas, eps, "", label)
    what = "Time" if col == "time" else "Geometry queries (collision checks + distance queries)"
    return save(fig, path, f"{what} to the first valid configuration over solved walls (solved/n at the top)\n"
                           "one dot per wall, bar = median; solved walls only, so read with the ECDF")


def status(df: pd.DataFrame, runs: Runs, path: Path) -> Path:
    fig, axes, betas, eps = _grid(df, sharex=True, sharey=True)
    x = np.arange(len(runs.order))
    for i, b in enumerate(betas):
        for j, e in enumerate(eps):
            ax, d = axes[i][j], df[(df["beta"] == b) & (df["eps"] == e)]
            bottom = np.zeros(len(x))
            for s, color in STATUS_COLORS.items():
                h = np.array([((d["config_label"] == c) & (d["status"] == s)).sum() for c in runs.order])
                ax.bar(x, h, bottom=bottom, width=0.55, color=color, edgecolor=SURFACE, linewidth=1.5,
                       label=s.replace("_", " ") if (df["status"] == s).any() else "_")
                bottom += h
            style(ax)
            ax.set_xticks(x, [runs.name(c) for c in runs.order] if i == len(betas) - 1 else [],
                          rotation=35, ha="right", fontsize=7)
    _label_grid(axes, betas, eps, "", "walls")
    legend_below(fig, axes, ncol=4)
    return save(fig, path, "Outcome of every trial")


def _dodge(runs: Runs, labels) -> dict:
    """Small multiplicative x offsets per finder so error bars at the same eps do not overprint."""
    return dict(zip(labels, offsets(len(labels), 0.04)))


def success_vs_eps(df: pd.DataFrame, runs: Runs, path: Path) -> Path:
    t = success_table(df)
    betas = sorted(t["beta"].unique())
    fig, axes = grid_axes(1, len(betas), w=3.4, h=3.0, sharey=True)
    labels = [c for c in runs.order if c in set(t["config_label"])]
    dx = _dodge(runs, labels)
    for ax, b in zip(axes[0], betas):
        for c in labels:
            g = t[(t["beta"] == b) & (t["config_label"] == c)].sort_values("eps")
            if len(g):
                ax.errorbar(1e3 * g["eps"] * dx[c], 100 * g["success"],
                            yerr=[100 * (g["success"] - g["lo"]), 100 * (g["hi"] - g["success"])], capsize=2.5,
                            elinewidth=1, **runs.line_kw(c) | {"mec": SURFACE, "mew": 1.2, "ms": 6.5})
        style(ax, "eps (mm, decreasing)", "walls solved within budget (%)" if ax is axes[0][0] else "",
              f"beta = {b:g}", logx=True)
        _eps_ticks(ax, t["eps"].unique())
        ax.invert_xaxis()
        ax.set_ylim(-3, 103)
    legend_below(fig, axes, ncol=5)
    n = t["n"].unique()
    return save(fig, path, "Success within the budget vs clearance, Wilson 95%"
                + (f" (n = {n[0]} walls per point)" if len(n) == 1 else ""))


def rate_vs_eps(df: pd.DataFrame, runs: Runs, path: Path) -> Path:
    t = rate_table(df)
    betas = sorted(t["beta"].unique())
    fig, axes = grid_axes(1, len(betas), w=3.4, h=3.0, sharey=True)
    labels = [c for c in runs.order if c in set(t["config_label"])]
    dx = _dodge(runs, labels)
    for ax, b in zip(axes[0], betas):
        for c in labels:
            g = t[(t["beta"] == b) & (t["config_label"] == c)].sort_values("eps")
            if not len(g):
                continue
            hit, miss = g[g["valid"] > 0], g[g["valid"] == 0]
            ax.errorbar(1e3 * hit["eps"] * dx[c], hit["p"], yerr=[hit["p"] - hit["lo"], hit["hi"] - hit["p"]],
                        capsize=2.5, elinewidth=1, **runs.line_kw(c) | {"mec": SURFACE, "mew": 1.2, "ms": 6.5})
            ax.plot(1e3 * miss["eps"] * dx[c], miss["hi"], ls="none", marker=runs.marker(c), ms=7, mfc=SURFACE,
                    mec=runs.color(c), mew=1.8)
        style(ax, "eps (mm)", "hit probability per candidate" if ax is axes[0][0] else "", f"beta = {b:g}",
              logx=True, logy=True)
        _eps_ticks(ax, t["eps"].unique())
    axes[0][0].plot([], [], ls="none", marker="o", ms=7, mfc=SURFACE, mec=TEXT2, mew=1.8,
                    label="open: 95% upper bound, no hit")
    legend_below(fig, axes, ncol=6)
    return save(fig, path, "Per-candidate hit probability vs clearance (pooled over walls, Wilson 95%)")


def heatmap(df: pd.DataFrame, runs: Runs, path: Path) -> Path:
    t = success_table(df)
    labels = [c for c in runs.order if c in set(t["config_label"])][:6]
    fig, axes = grid_axes(1, len(labels), w=2.6, h=2.6, sharey=True)
    for ax, c in zip(axes[0], labels):
        m = t[t["config_label"] == c].pivot_table(index="beta", columns="eps", values="success")
        m = m[sorted(m.columns, reverse=True)]
        ax.imshow(100 * m.to_numpy(), cmap=BLUES, vmin=0, vmax=100, aspect="auto")
        for (i, j), v in np.ndenumerate(100 * m.to_numpy()):
            ax.text(j, i, "-" if np.isnan(v) else f"{v:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 55 else TEXT)
        ax.set_xticks(range(m.shape[1]), [f"{1e3 * e:g}" for e in m.columns])
        ax.set_yticks(range(m.shape[0]), [f"{b:g}" for b in m.index])
        ax.tick_params(length=0, colors=TEXT2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("eps (mm)", color=TEXT2)
        ax.set_ylabel("beta (rad)" if ax is axes[0][0] else "", color=TEXT2)
        ax.set_title(runs.name(c), loc="left", fontsize=10, color=TEXT)
    n = t["n"].unique()
    return save(fig, path, "Walls solved within the budget (%)"
                + (f", n = {n[0]} per cell (Wilson 95% half-width up to ~{_half_width(n[0]):.0f} points)"
                   if len(n) == 1 else ""))


def _half_width(n: int) -> float:
    from hitw.analysis import wilson
    _, lo, hi = wilson(n // 2, n)
    return 100 * (hi - lo) / 2


def find_figures(df: pd.DataFrame, out: Path) -> list[Path]:
    """Every find figure for a frame from `analysis.find_runs`."""
    runs = Runs(df)
    return [ecdf(df, runs, out / "find_ecdf_time.pdf", "time"),
            ecdf(df, runs, out / "find_ecdf_checks.pdf", "first_queries"),
            cost(df, runs, out / "find_cost_time.pdf", "time"),
            cost(df, runs, out / "find_cost_checks.pdf", "first_queries"),
            status(df, runs, out / "find_status.pdf"),
            success_vs_eps(df, runs, out / "find_success_vs_eps.pdf"),
            rate_vs_eps(df, runs, out / "find_rate_vs_eps.pdf"),
            heatmap(df, runs, out / "find_heatmap.pdf")]
