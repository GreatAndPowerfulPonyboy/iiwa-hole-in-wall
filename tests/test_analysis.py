"""Wilson intervals, McNemar, and the summaries on synthetic results files."""

import tempfile
from pathlib import Path

import numpy as np

from hitw.analysis import (display_label, find_frame, mcnemar_exact, paired_table, results_frame, summarize,
                           summarize_find, wilson)
from hitw.harness import append_result


def test_wilson_known_values():
    p, lo, hi = wilson(5, 10)
    assert abs(p - 0.5) < 1e-12 and abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    p, lo, hi = wilson(0, 10)
    assert p == 0 and lo == 0 and abs(hi - 0.2775) < 1e-3
    p, lo, hi = wilson(100, 100)
    assert abs(hi - 1.0) < 1e-9 and abs(lo - 0.9630) < 1e-3
    p, lo, hi = wilson(50, 100)
    assert abs(hi - lo - 0.192) < 1e-3        # ~10-point half-width at p = 0.5, N = 100


def test_mcnemar():
    assert mcnemar_exact(10, 0, 0, 5) == 1.0
    assert abs(mcnemar_exact(10, 8, 0, 2) - 2 * 0.5 ** 8) < 1e-12
    assert mcnemar_exact(0, 3, 3, 0) == 1.0


def _fake(method, seed, eps, ok, beta=0.0, n_walls=1, label=None, scheme="v2"):
    return {"task": "connect", "method": method, "config_label": label or method, "planner_config": {},
            "rng_scheme": scheme, "seed": seed, "beta": beta, "eps": eps, "n_walls": n_walls,
            "status": "success" if ok else "infeasible",
            "failure_label": None if ok else "reported_feasible_but_collides",
            "solve_time": 1.0 + seed * 0.1, "n_evals": 10, "min_signed_distance": 0.001 if ok else -0.002}


def test_summary_and_paired_table():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "r.jsonl"
        for eps in (0.02, 0.002):
            for seed in range(10):
                append_result(p, _fake("kto", seed, eps, ok=(eps > 0.01 or seed < 3)))
                append_result(p, _fake("gcs-box", seed, eps, ok=(seed < 6)))
                append_result(p, _fake("iris-gcs", seed, eps, ok=True, label="iris-gcs[iris=np2]"))
        df = results_frame(p)
        s = summarize(df)
        row = s[(s["config_label"] == "kto") & (s["eps"] == 0.002)].iloc[0]
        assert row["n"] == 10 and row["k"] == 3 and abs(row["p"] - 0.3) < 1e-12
        assert row["fail_reported_feasible_but_collides"] == 7
        assert s[s["config_label"] == "iris-gcs[iris=np2]"].iloc[0]["display"] == "IRIS + GCS [iris=np2]"
        pt = paired_table(df)
        po = pt[(pt["A"] == "gcs-box") & (pt["B"] == "kto") & (pt["eps"] == 0.002)].iloc[0]
        assert (po["both"], po["only_A"], po["only_B"], po["neither"]) == (3, 3, 0, 4)


def test_display_labels():
    assert display_label("kto", "kto") == "KTO"
    assert display_label("iris-gcs", "iris-gcs[margin=default]") == "IRIS + GCS [margin=default]"
    assert display_label("my-planner", "my-planner[x=1]") == "my-planner [x=1]"      # not registered here


def test_mixed_rng_schemes_are_refused():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "r.jsonl"
        append_result(p, _fake("kto", 0, 0.02, ok=True, scheme="v1"))
        append_result(p, _fake("kto", 1, 0.02, ok=True, scheme="v2"))
        append_result(p, _fake("gcs-box", 0, 0.02, ok=True, scheme="v1"))
        try:
            results_frame(p)
            raise AssertionError("mixed schemes must be refused")
        except ValueError as e:
            assert "kto" in str(e) and "gcs-box" not in str(e)


def _fake_find(method, seed, eps, n, k, beta=0.0, K=None):
    detail = {"n_reported_success": k, "n_false_positive": 0} if method == "ik-restarts" else {"samples_per_s": 1000.0}
    return {"task": "find", "method": method, "config_label": method, "rng_scheme": "v1",
            "planner_config": {"K": K} if K else {}, "seed": seed, "beta": beta, "eps": eps, "n_walls": 1,
            "sequence": ["L"], "q_star_valid": True, "n_attempts": n, "n_valid": k, "search_time": 1.0,
            "time_to_first_valid": None, "budget": None if K else 1.0, "detail": detail}


def test_find_summary():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "r.jsonl"
        for eps in (0.02, 0.002):
            for seed in range(4):
                append_result(p, _fake_find("ik-restarts", seed, eps, 10, 1 if seed < 2 else 0, K=10))
                append_result(p, _fake_find("uniform-sampling", seed, eps, 1000, 0))
        s = summarize_find(find_frame(p))
        ik = s[(s["method"] == "ik-restarts") & (s["eps"] == 0.02)].iloc[0]
        assert (ik["valid"], ik["attempts"], ik["trials_solved"]) == (2, 40, 2)
        assert abs(ik["p_within_K"] - (1 - (1 - 0.05) ** 10)) < 1e-12
        us = s[(s["method"] == "uniform-sampling") & (s["eps"] == 0.02)].iloc[0]
        assert us["valid"] == 0 and abs(us["upper95"] - 3 / 4000) < 1e-15 and us["budget_median"] == 1.0


def _rec(label, seed, status="success", *, eps=0.01, beta=0.0, n_walls=1, **kw):
    method = label.split("[")[0]
    r = {"task": "connect", "method": method, "config_label": label, "planner_config": {}, "rng_scheme": "v2",
         "seed": seed, "beta": beta, "eps": eps, "n_walls": n_walls, "pose_mode": "random", "status": status,
         "failure_label": None, "solver_status": status, "solve_time": 1.0 + seed, "planner_extras": {}}
    r.update(kw)
    return r


def _frame(records):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "r.jsonl"
        for r in records:
            append_result(p, r)
        return results_frame(p)


def test_old_records_go_through_every_analysis():
    from hitw.analysis import audit, common_solved, complementarity, failure_buckets, nontrivial_fraction
    df = _frame([_fake("kto", s, 0.02, ok=s < 2) for s in range(4)] + [_fake("gcs-box", s, 0.02, ok=s < 3)
                                                                         for s in range(4)])
    assert set(df["pose_mode"]) == {"letter"} and not df["known_solvable"].isna().any()
    assert set(failure_buckets(df)) <= {"success", "collides_transit", "collides_window"}
    assert len(summarize(df)) == 2
    assert len(summarize(df[df["linear_feasible"] == False])) == 0                    # empty subset, no crash
    assert len(nontrivial_fraction(df)) == 1
    sub, n_common, n_shared = common_solved(df, ["kto", "gcs-box"])
    assert (n_common, n_shared) == (2, 4) and set(sub["seed"]) == {0, 1}
    counts, _ = complementarity(df)
    assert counts.loc["gcs-box", "kto"] == 1 and counts.loc["kto", "gcs-box"] == 0
    a = audit(df)
    assert a["link0"].empty and "Clarabel" in a["caveats"]


def test_failure_buckets():
    from hitw.analysis import failure_buckets
    rows = [
        (_rec("kto", 0), "success"),
        (_rec("kto", 1, "infeasible", failure_label="reported_feasible_but_collides", collision_phase="transit"),
         "collides_transit"),
        (_rec("kto", 2, "infeasible", failure_label="reported_feasible_but_collides", collision_phase="window"),
         "collides_window"),
        (_rec("kto", 3, "infeasible", failure_label="collision_free_but_misses_window"), "misses_window"),
        (_rec("iris-gcs", 4, "infeasible", failure_label="infeasible_reported",
              planner_extras={"solution_result": "iris_seed_failed"}), "iris_seed_or_endpoint_failed"),
        (_rec("iris-gcs", 5, "infeasible", failure_label="infeasible_reported",
              planner_extras={"solution_result": "endpoint_not_in_region"}), "iris_seed_or_endpoint_failed"),
        (_rec("kto", 6, "infeasible", failure_label="infeasible_reported"), "infeasible_local_min"),
        (_rec("kto", 7, "iteration_limit", failure_label="timeout"), "iteration_limit"),
        (_rec("kto", 8, "timeout", failure_label="timeout"), "timeout"),
        (_rec("iris-gcs", 9, "timeout", failure_label="timeout", planner_extras={"solution_result": "budget_expired"}),
         "timeout"),
        # an old record without collision_phase: placed by t_min against its windows
        (_rec("kto", 10, "infeasible", failure_label="reported_feasible_but_collides", t_min=3.0, delta=[0.2]),
         "collides_window"),
        (_rec("kto", 11, "infeasible", failure_label="reported_feasible_but_collides", t_min=1.0, delta=[0.2]),
         "collides_transit"),
    ]
    df = _frame([r for r, _ in rows])
    assert list(failure_buckets(df)) == [b for _, b in rows]


def test_certified_infeasible_is_not_counted_and_solvability_is_known():
    df = _frame([_rec("kto", 0), _rec("rrt-connect", 0, "infeasible", failure_label="infeasible_reported"),
                 _rec("kto", 1, "infeasible", failure_label="infeasible_reported"),
                 _rec("rrt-connect", 1, "infeasible", failure_label="infeasible_reported"),
                 _rec("kto", 2, "infeasible", failure_label="infeasible_reported", certified_infeasible=True)])
    assert list(df.sort_values(["seed", "config_label"])["known_solvable"]) == [True, True, False, False, False]
    row = summarize(df).set_index("config_label").loc["kto"]
    assert (row["n"], row["k"], row["n_certified_infeasible"], row["n_solvable"]) == (2, 1, 1, 1)
    assert row["p_solvable"] == 1.0


def test_difficulty_is_shared_across_a_problem():
    killed = _rec("kto", 0, "timeout", failure_label="timeout")
    df = _frame([killed, _rec("linear", 0, linear_feasible=False, velocity_utilization=0.8, opening_area=[0.2])])
    row = df.set_index("config_label").loc["kto"]
    assert row["linear_feasible"] == False and row["velocity_utilization"] == 0.8


def test_nontrivial_fraction_and_complementarity():
    from hitw.analysis import complementarity, nontrivial_fraction
    recs = []
    for s in range(4):
        recs += [_rec("linear", s, "success" if s == 0 else "infeasible", linear_feasible=s == 0,
                      failure_label=None if s == 0 else "reported_feasible_but_collides"),
                 _rec("kto", s, "success" if s < 3 else "infeasible", linear_feasible=s == 0),
                 _rec("rrt-connect", s, "success" if s in (0, 3) else "infeasible", linear_feasible=s == 0)]
    df = _frame(recs)
    nf = nontrivial_fraction(df).iloc[0]
    assert (nf["problems"], nf["nontrivial"], nf["unknown"]) == (4, 3, 0) and nf["fraction"] == 0.75
    counts, pct = complementarity(df)
    assert counts.loc["kto", "rrt-connect"] == 2 and counts.loc["rrt-connect", "kto"] == 1
    assert abs(pct.loc["kto", "rrt-connect"] - 50.0) < 1e-9


def test_audit_counts_link0_pairs_and_overruns():
    from hitw.analysis import audit
    df = _frame([_rec("kto", 0, min_distance_pair=["iiwa_link_0", "wall0_box3"], budget_overrun=True),
                 _rec("kto", 1, min_distance_pair=["iiwa_link_4", "wall0_box1"], budget_overrun=False),
                 _rec("gcs-box", 0, min_distance_pair=["iiwa_link_0", "wall0_box2"])])
    a = audit(df)
    assert dict(zip(a["link0"]["config_label"], a["link0"]["n_link0"])) == {"gcs-box": 1, "kto": 1}
    assert dict(zip(a["overruns"]["config_label"], a["overruns"]["budget_overrun"])) == {"gcs-box": 0, "kto": 1}


def test_kaplan_meier_ecdf():
    from hitw.analysis import km_ecdf
    t, f = km_ecdf(np.array([1.0, 2.0, 3.0, 4.0]), np.array([True, False, True, False]))
    assert list(t) == [1.0, 3.0]
    assert abs(f[0] - 0.25) < 1e-12 and abs(f[1] - (1 - 0.75 * 0.5)) < 1e-12


def test_figures_survive_a_tiny_file():
    import importlib.util
    spec = importlib.util.spec_from_file_location("figures", Path(__file__).resolve().parents[1] / "scripts/figures.py")
    figures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figures)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "r.jsonl"
        for r in (_rec("kto", 0, linear_feasible=False), _rec("linear", 0, "infeasible", linear_feasible=False,
                                                              failure_label="reported_feasible_but_collides"),
                  _fake_find("uniform-sampling", 0, 0.01, 100, 0)):
            append_result(p, r)
        assert figures.main([str(p), "--out", str(Path(d) / "figs")]) == 0
        assert any((Path(d) / "figs").glob("*.png"))
