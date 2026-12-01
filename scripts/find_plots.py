"""Find-task figures (PDF), drawn by scripts/figures.py.

Per beta (find_<name>_beta<b>.pdf, one panel per eps, shared y):
  F1 ecdf_time     fraction of walls solved vs seconds (= success within that budget)
  F2 ecdf_checks   fraction solved vs collision checks to the first hit (log x)
  F3 box           time and collision checks to the first hit over solved walls (log y)
  F4 status        outcome counts per finder
Across betas:
  F5 success_vs_eps  success within the budget vs eps, Wilson 95%, one panel per beta
  rate_vs_eps        per-candidate hit probability p vs eps (log-log); open markers are
                     95% upper bounds after zero hits
  heatmap            success over eps x beta, one panel per finder
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import matplotlib.ticker
from figures import SEQUENTIAL, TEXT, TEXT2, Runs, grid_axes, legend_below, save, style
from hitw.analysis import rate_table, solved_by, success_table

STATUS_COLORS = {"found": "#008a17", "budget_exhausted": "#b9b8b2", "sample_cap": "#7a7974", "crashed": "#ec4647"}


def _eps_ticks(ax, eps) -> None:
    """Ticks at the grid's eps values (mm) on a log axis."""
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(sorted(1e3 * np.asarray(eps))))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def _eps_panels(df: pd.DataFrame, beta: float, rows: int = 1, sharey: bool = True):
    eps = sorted(df["eps"].unique(), reverse=True)
    fig, axes = grid_axes(rows, len(eps), w=3.6, h=3.0, sharey="row" if sharey else False)
    return fig, axes, eps, df[df["beta"] == beta]


def _mm(e: float) -> str:
    return f"eps = {1e3 * e:g} mm"


def ecdf(df: pd.DataFrame, runs: Runs, beta: float, path: Path, col: str) -> Path:
    fig, axes, eps, d = _eps_panels(df, beta)
    log = col == "first_checks"
    for ax, e in zip(axes[0], eps):
        for c in runs.order:
            g = d[(d["eps"] == e) & (d["config_label"] == c)]
            if not len(g):
                continue
            x, y = solved_by(g["time"] if col == "time" else g[col], g["solved"])
            end = g["budget"].max() if col == "time" else (x.max() if len(x) else 1)
            ax.step(np.r_[x.min() if log and len(x) else 0, x, end], np.r_[0, y, y[-1] if len(y) else 0],
                    where="post", color=runs.color(c), lw=2, label=f"{runs.name(c)} (n = {len(g)})")
        style(ax, "collision checks to first hit" if log else "seconds", "fraction of walls solved", _mm(e),
              logx=log)
        ax.set_ylim(0, 1.02)
    legend_below(fig, axes)
    what = "collision checks" if log else "time"
    return save(fig, path, f"Fraction solved vs {what}, beta = {beta:g}")


def box(df: pd.DataFrame, runs: Runs, beta: float, path: Path) -> Path:
    fig, axes, eps, d = _eps_panels(df, beta, rows=2)
    for j, e in enumerate(eps):
        for i, (col, label) in enumerate((("time", "seconds to first hit"),
                                          ("first_checks", "collision checks to first hit"))):
            ax = axes[i][j]
            data, colors, names = [], [], []
            for c in runs.order:
                g = d[(d["eps"] == e) & (d["config_label"] == c) & d["solved"]][col].dropna()
                data.append(g.to_numpy())
                colors.append(runs.color(c))
                names.append(f"{runs.name(c)}\n({len(g)} solved)")
            bp = ax.boxplot([x if len(x) else [np.nan] for x in data], tick_labels=names, patch_artist=True,
                            widths=0.5, medianprops={"color": TEXT})
            for patch, col_ in zip(bp["boxes"], colors):
                patch.set_facecolor(col_)
                patch.set_alpha(0.6)
            style(ax, "", label if j == 0 else "", _mm(e) if i == 0 else "")
            if any(len(x) for x in data):
                ax.set_yscale("log")
            ax.tick_params(axis="x", labelsize=7)
    return save(fig, path, f"Cost to the first valid configuration (solved walls), beta = {beta:g}")


def status(df: pd.DataFrame, runs: Runs, beta: float, path: Path) -> Path:
    fig, axes, eps, d = _eps_panels(df, beta)
    for ax, e in zip(axes[0], eps):
        x = np.arange(len(runs.order))
        bottom = np.zeros(len(x))
        for s, color in STATUS_COLORS.items():
            h = np.array([((d["eps"] == e) & (d["config_label"] == c) & (d["status"] == s)).sum()
                          for c in runs.order])
            ax.bar(x, h, bottom=bottom, color=color, edgecolor="white", linewidth=2, label=s.replace("_", " "))
            bottom += h
        ax.set_xticks(x, [runs.name(c) for c in runs.order], fontsize=8)
        style(ax, "", "walls", _mm(e))
    legend_below(fig, axes, ncol=4)
    return save(fig, path, f"Outcome per run, beta = {beta:g}")


def success_vs_eps(df: pd.DataFrame, runs: Runs, path: Path) -> Path:
    t = success_table(df)
    betas = sorted(t["beta"].unique())
    fig, axes = grid_axes(1, len(betas), w=3.6, h=3.0, sharey=True)
    for ax, b in zip(axes[0], betas):
        for c in runs.order:
            g = t[(t["beta"] == b) & (t["config_label"] == c)].sort_values("eps")
            if len(g):
                ax.errorbar(1e3 * g["eps"], 100 * g["success"], yerr=[100 * (g["success"] - g["lo"]),
                            100 * (g["hi"] - g["success"])], capsize=3, **runs.line_kw(c))
        style(ax, "eps (mm, decreasing)", "walls solved within budget (%)", f"beta = {b:g}", logx=True)
        _eps_ticks(ax, t["eps"].unique())
        ax.invert_xaxis()
        ax.set_ylim(-3, 103)
    legend_below(fig, axes)
    return save(fig, path, "Success within the budget vs clearance, Wilson 95%")


def rate_vs_eps(df: pd.DataFrame, runs: Runs, path: Path) -> Path:
    t = rate_table(df)
    betas = sorted(t["beta"].unique())
    fig, axes = grid_axes(1, len(betas), w=3.6, h=3.0, sharey=True)
    for ax, b in zip(axes[0], betas):
        for c in runs.order:
            g = t[(t["beta"] == b) & (t["config_label"] == c)].sort_values("eps")
            if not len(g):
                continue
            hit, miss = g[g["valid"] > 0], g[g["valid"] == 0]
            ax.errorbar(1e3 * hit["eps"], hit["p"], yerr=[hit["p"] - hit["lo"], hit["hi"] - hit["p"]], capsize=3,
                        **runs.line_kw(c))
            ax.plot(1e3 * miss["eps"], miss["hi"], ls="none", marker="v", ms=8, mfc="white",
                    mec=runs.color(c), mew=2)
        style(ax, "eps (mm)", "hit probability per candidate", f"beta = {b:g}", logx=True, logy=True)
        _eps_ticks(ax, t["eps"].unique())
    axes[0][0].plot([], [], ls="none", marker="v", ms=8, mfc="white", mec=TEXT2, mew=2,
                    label="95% upper bound, no hit")
    legend_below(fig, axes)
    return save(fig, path, "Per-candidate hit probability vs clearance")


def heatmap(df: pd.DataFrame, runs: Runs, path: Path) -> Path:
    t = success_table(df)
    labels = [c for c in runs.order if c in set(t["config_label"])][:6]
    fig, axes = grid_axes(1, len(labels), w=3.4, h=2.8)
    for ax, c in zip(axes[0], labels):
        m = t[t["config_label"] == c].pivot_table(index="beta", columns="eps", values="success")
        m = m[sorted(m.columns, reverse=True)]
        ax.imshow(100 * m.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=100, aspect="auto")
        for (i, j), v in np.ndenumerate(100 * m.to_numpy()):
            ax.text(j, i, "-" if np.isnan(v) else f"{v:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 60 else TEXT)
        ax.set_xticks(range(m.shape[1]), [f"{1e3 * e:g}" for e in m.columns])
        ax.set_yticks(range(m.shape[0]), [f"{b:g}" for b in m.index])
        ax.set_xlabel("eps (mm)", color=TEXT2)
        ax.set_ylabel("beta (rad)", color=TEXT2)
        ax.set_title(runs.name(c), loc="left", fontsize=10, color=TEXT)
    return save(fig, path, "Walls solved within the budget (%)")


def find_figures(df: pd.DataFrame, out: Path) -> list[Path]:
    """Every find figure for a frame from `analysis.find_runs`."""
    runs = Runs(df)
    written = []
    for b in sorted(df["beta"].unique()):
        tag = f"beta{b:g}"
        written += [ecdf(df, runs, b, out / f"find_ecdf_time_{tag}.pdf", "time"),
                    ecdf(df, runs, b, out / f"find_ecdf_checks_{tag}.pdf", "first_checks"),
                    box(df, runs, b, out / f"find_box_{tag}.pdf"),
                    status(df, runs, b, out / f"find_status_{tag}.pdf")]
    written += [success_vs_eps(df, runs, out / "find_success_vs_eps.pdf"),
                rate_vs_eps(df, runs, out / "find_rate_vs_eps.pdf"),
                heatmap(df, runs, out / "find_heatmap.pdf")]
    return written
