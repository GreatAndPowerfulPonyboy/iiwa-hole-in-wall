"""Find-task tables from results files: rows beta x finder, columns eps in mm.

Writes each table as Markdown, booktabs LaTeX and the tidy CSV it came from.

Run:  python3 scripts/tables.py results/find_main.jsonl --out tables/
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hitw.analysis import find_runs, find_tables  # noqa: E402
from hitw.cli import load_planner_sources  # noqa: E402


def g(v, digits: int = 2) -> str:
    """A number to `digits` significant figures (3 when it starts with 1), '-' for NaN."""
    if v is None or not np.isfinite(v):
        return "-"
    if v != 0 and f"{abs(v):e}".startswith("1"):
        digits += 1
    s = f"{v:.{digits}g}"
    return f"{float(s):.0f}" if "e+" in s and abs(v) < 1e5 else s      # 300, not 3e+02


def med_iqr(m, lo, hi) -> str:
    """'m [lo, hi]', or '-' when m is missing."""
    return "-" if not np.isfinite(m) else f"{g(m)} [{g(lo)}, {g(hi)}]"


def pct(v) -> str:
    return "-" if not np.isfinite(v) else f"{100 * v:.0f}"


def by_eps(t: pd.DataFrame, cell) -> pd.DataFrame:
    """Pivot a per-cell table to rows (beta, finder) and columns eps in mm, largest first."""
    t = t.assign(text=t.apply(cell, axis=1), eps_mm=(1e3 * t["eps"]).round(1))
    wide = t.pivot_table(index=["beta", "finder"], columns="eps_mm", values="text", aggfunc="first")
    wide = wide[sorted(wide.columns, reverse=True)]
    wide.columns = [f"{c:g} mm" for c in wide.columns]
    return wide.reset_index().fillna("")


def tables(df: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, str]]:
    """(wide table, caption) per name."""
    t = find_tables(df)
    walls, budget = df["seed"].nunique(), df["budget"].dropna().unique()
    within = f"within {budget[0]:g} s" if len(budget) == 1 else "within each run's budget"
    sizes = t["success"]["n"].unique()
    n_cell = f"n = {sizes[0]} walls per cell" if len(sizes) == 1 else "n per cell in success.csv"
    out = {
        "success": (by_eps(t["success"], lambda r: f"{pct(r.success)} [{pct(r.lo)}, {pct(r.hi)}]"),
                    f"Walls solved {within}, % [Wilson 95% CI]; {n_cell}."),
        "time": (by_eps(t["cost"], lambda r: med_iqr(r.time_median, r.time_q1, r.time_q3)),
                 "Seconds to the first valid configuration, median [IQR] over solved walls (n solved in the "
                 "success table)."),
        "checks": (by_eps(t["cost"], lambda r: med_iqr(r.queries_median, r.queries_q1, r.queries_q3)),
                   "Geometry queries to the first valid configuration (collision checks + signed-distance "
                   "queries, the finder's and the harness's), median [IQR] over solved walls.  A distance "
                   "query costs about 20 collision checks; queries inside SNOPT (IK restarts) are not seen."),
        "clearance": (by_eps(t["cost"], lambda r: g(1e3 * r.clearance_median)),
                      "Clearance of the first valid configuration (min signed distance, mm), median over "
                      "solved walls."),
        "rate": (by_eps(t["rate"], lambda r: f"< {g(r.hi)}" if r.valid == 0
                        else f"{g(r.p)} [{g(r.lo)}, {g(r.hi)}]"),
                 f"Per-candidate hit probability p [Wilson 95% CI], pooled over {walls} walls; '< x' is the "
                 "upper bound after zero hits.  Finders that pre-check their candidates are left out (p ~ 1 "
                 "by construction)."),
        "expected_time": (by_eps(t["rate"], lambda r: f"> {g(r.expected_time_lo)}" if r.valid == 0
                                 else g(r.expected_time)),
                          "Expected seconds to a first valid configuration, (s per candidate) / p; '> x' uses the "
                          "upper bound of p after zero hits."),
        "wall_difficulty": (by_eps(t["wall_difficulty"], lambda r: med_iqr(r.p_wall_median, r.p_wall_q1,
                                                                             r.p_wall_q3) + f" ({r.walls_no_hit})"),
                            f"Static difficulty: per-wall hit probability, median [IQR] over {walls} walls "
                            "(walls with no hit)."),
    }
    if len(t["false_positives"]):
        out["false_positives"] = (by_eps(t["false_positives"], lambda r: f"{int(r.false_pos)}/{int(r.reported)}"),
                                  "Reported successes that fail validation, false / reported, summed over "
                                  f"{walls} walls.")
    s = t["slopes"]
    if len(s):
        s = s.assign(slope_ci=[med_iqr(a, b, c) if np.isfinite(a) else f"can't fit ({k} eps with hits)"
                               for a, b, c, k in zip(s.slope, s.lo, s.hi, s.eps_used)])
        out["slopes"] = (s.pivot_table(index="finder", columns="beta", values="slope_ci", aggfunc="first")
                         .rename(columns=lambda b: f"beta = {b:g}").reset_index(),
                         f"Slope of log p vs log eps, [95% bootstrap CI over {walls} walls]; eps with no hit "
                         "are left out of the fit.")
    pr = t["paired"]
    if len(pr):
        names = dict(zip(df["config_label"], df["finder"]))
        pr = pr.assign(eps=[f"{1e3 * e:g} mm" for e in pr.eps], a=pr.a.map(names), b=pr.b.map(names),
                       p=pr.p.map(g), p_holm=pr.p_holm.map(g))
        cols = ["beta", "eps", "a", "b", "walls", "both", "only_a", "only_b", "neither", "p", "p_holm"]
        pre = pr[pr["pre_registered"]][cols]
        if len(pre):
            out["paired"] = (pre, "Pre-registered comparison, success per wall: exact McNemar, Holm-adjusted "
                                  "over its cells.")
        rest = pr[~pr["pre_registered"]]
        sig = rest[rest["p_holm"].astype(float) < 0.05][cols]
        out["paired_all"] = (sig, f"Exploratory pairs, success per wall: exact McNemar, Holm-adjusted over all "
                                  f"{len(rest)} exploratory tests; the {len(sig)} with adjusted p < 0.05 "
                                  "(every pair in paired.csv).")
    return out


def to_markdown(t: pd.DataFrame, caption: str) -> str:
    cols = [str(c) for c in t.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return "\n".join(lines) + f"\n\n{caption}\n"


def to_latex(t: pd.DataFrame, caption: str, label: str) -> str:
    def esc(v):
        return str(v).replace("%", r"\%").replace("_", r"\_").replace("<", r"$<$")
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{esc(caption)}}}", rf"\label{{tab:{label}}}",
             r"\begin{tabular}{" + "l" * len(t.columns) + "}", r"\toprule",
             " & ".join(esc(c) for c in t.columns) + r" \\", r"\midrule"]
    lines += [" & ".join(esc(v) for v in row) + r" \\" for row in t.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default="tables")
    args = ap.parse_args(argv)
    for p in args.results:
        load_planner_sources(Path(p))
    df = pd.concat([find_runs(p) for p in args.results], ignore_index=True)
    if not len(df):
        print("no find records")
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, tidy in find_tables(df).items():
        tidy.to_csv(out / f"{name}.csv", index=False)
    for name, (t, caption) in tables(df).items():
        (out / f"{name}.md").write_text(to_markdown(t, caption))
        (out / f"{name}.tex").write_text(to_latex(t, caption, name))
        print(f"## {name}\n\n{to_markdown(t, caption)}")
    print(f"wrote {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
