"""gcs-box and iris-gcs on a 1-wall sequence at beta = 0."""

import numpy as np

from hitw.evaluate import classify, recheck
from hitw.api import Services
from planners.gcs import (IrisGcsConfig, gcs_q_of_t, gcs_wall_error, grow_region, region_volume, solve_gcs_box,
                           solve_iris_gcs, y_schedule)
from hitw.scene import make_scene
from hitw.sequences import LETTER_POSES, make_sequence


def _seq(eps=0.02, poses=("L",), beta=0.0, rng=None):
    return make_sequence([LETTER_POSES[p] for p in poses], beta=beta, eps=eps, rng=rng, names=list(poses))


def test_y_schedule_is_contiguous():
    seq = _seq(poses=("L", "SLASH"))
    s = y_schedule(seq)
    assert s["transits"][0][0] == s["y0"] and s["transits"][0][1] == s["windows"][0][0]
    assert s["transits"][1] == (s["windows"][0][1], s["windows"][1][0])
    assert all(a < b for a, b in s["windows"] + s["transits"])


def test_gcs_box_chain_one_wall():
    seq = _seq()
    scene = make_scene(seq.walls, beta=0.0)
    res = solve_gcs_box(seq, scene, seed=0)
    print(f"  gcs-box: {res.status} {res.solver_name} {res.solution_result} solve={res.solve_time:.2f}s")
    assert res.status == "success", res
    assert gcs_wall_error(res.traj, seq, scene) < 1e-4
    rc = recheck(gcs_q_of_t(res.traj, scene, seq), seq, scene, dt=2e-3)
    print(f"  recheck min d={1e3*rc.min_signed_distance:.2f} mm, window excess {rc.window_excess:+.1e}, peak v {rc.peak_joint_vel:.2f}")
    assert rc.collision_free and rc.window_excess < 1e-6
    assert rc.peak_joint_vel <= scene.velocity_limits().max() * 1.05


def test_iris_regions_and_volumes():
    seq = _seq()
    scene = make_scene(seq.walls, beta=0.0)
    svc = Services(seq, scene, drake_seed=0)
    w_scene = svc.swept_window_scene(0)
    assert svc.swept_window_scene(0) is w_scene
    assert w_scene.plant.num_positions() == 3
    assert abs(w_scene.walls[0].thickness - (seq.walls[0].thickness + 2 * seq.speed * seq.crossings[0].delta)) < 1e-12
    q_star = scene.q_free(seq.crossings[0].q_star)
    region, dt = grow_region(svc.checker(w_scene), w_scene, q_star, variant="zo", seed=0, threads=2)
    vol = region_volume(region)
    print(f"  IrisZo window region: {dt:.2f}s, ellipsoid vol {vol['ellipsoid']:.3e}, sampled {vol['sampled']:.3e} "
          f"(acc {vol['sampled_rel_accuracy']:.3f}, n {vol['sampled_n']})")
    assert region.PointInSet(q_star) and vol["ellipsoid"] > 0
    t_scene = svc.wall_absent_scene()
    q0 = scene.q_free(seq.q0)
    region_t, dt_t = grow_region(svc.checker(t_scene), t_scene, (q0 + q_star) / 2, variant="zo", seed=0,
                                 threads=2, containment=np.array([q0, q_star]))
    assert region_t.PointInSet(q0) and region_t.PointInSet(q_star)
    assert region_volume(region_t)["ellipsoid"] > vol["ellipsoid"]


def test_iris_gcs_one_wall():
    seq = _seq()
    scene = make_scene(seq.walls, beta=0.0)
    res = solve_iris_gcs(seq, Services(seq, scene, drake_seed=0), cfg=IrisGcsConfig(iris="zo", threads=2))
    print(f"  iris-gcs: {res.status} build={res.region_build_time:.2f}s solve={res.solve_time:.2f}s "
          f"window vol {res.post_metrics()['windows'][0]['ellipsoid']:.2e}")
    assert res.status == "success", res
    rc = recheck(gcs_q_of_t(res.traj, scene, seq), seq, scene, dt=2e-3)
    assert rc.collision_free and rc.window_excess < 1e-6
    assert classify(res.status, rc)[0] in ("success", "infeasible")


def test_window_margin_scales_with_eps():
    from planners.gcs import DEFAULT_MARGIN, window_margin
    for eps in (0.02, 0.005, 0.002):
        seq = _seq(eps=eps)
        m = window_margin(seq, 0, "scaled")
        assert m == min(DEFAULT_MARGIN, 0.5 * seq.crossings[0].tol)
        assert window_margin(seq, 0, "default") == DEFAULT_MARGIN
        assert window_margin(seq, 0, 1e-3) == 1e-3
    assert window_margin(_seq(eps=0.02), 0, "scaled") < DEFAULT_MARGIN     # 20 mm: tol/2 = 4.4e-3 at beta = 0


def test_iris_gcs_at_2mm_scaled_margin_succeeds_and_default_margin_is_reported():
    """At eps = 2 mm the free radius around q* is eps / rho = 1.8e-3 rad, below
    Drake's default 1e-2 margin: IRIS rejects the seed.  With margin = tol / 2
    all three variants grow a region containing the tolerance box."""
    seq = _seq(eps=0.002)
    scene = make_scene(seq.walls, beta=0.0)
    res = solve_iris_gcs(seq, Services(seq, scene, drake_seed=0), cfg=IrisGcsConfig(iris="zo", threads=2, margin="default"))
    assert res.status == "infeasible" and res.solution_result == "iris_seed_failed", res
    assert res.traj is None and res.region_build_time > 0 and "window_1" in res.extras["error"]
    assert res.region_volume["window_margin"] == [0.01] and len(res.region_volume["windows"]) == 0
    print(f"  default margin: {res.solution_result} after {res.region_build_time:.1f}s build")
    for variant in ("zo", "np2"):
        res = solve_iris_gcs(seq, Services(seq, scene, drake_seed=0), cfg=IrisGcsConfig(iris=variant, threads=2, margin="scaled"))
        w = res.post_metrics()["windows"][0]
        print(f"  {variant} scaled margin {res.region_volume['window_margin'][0]:.2e}: {res.status} build={res.region_build_time:.1f}s "
              f"ellipsoid vol {w['ellipsoid']:.2e} box_in={w['contains_tolerance_box']}")
        assert res.status == "success", res
        assert w["contains_q_star"] and w["contains_tolerance_box"]
        rc = recheck(gcs_q_of_t(res.traj, scene, seq), seq, scene, dt=2e-3)
        assert rc.collision_free and rc.window_excess < 1e-6, rc


def test_region_volume_is_off_the_planner_clock():
    """region_volume is diagnostics: it never runs while the planner does,
    and post_metrics supplies it afterwards, on success, IRIS seed failure
    and budget expiry alike."""
    import planners.gcs as gcs
    from hitw.api import Budget
    from hitw.harness import planner_rng, run_trial
    real, calls = gcs.region_volume, []

    def counting(region, seed=0):
        calls.append(1)
        return real(region, seed)

    gcs.region_volume = counting
    try:
        for eps, n_walls, cfg, budget, result in ((0.02, 1, IrisGcsConfig(), None, None),
                                                  (0.002, 1, IrisGcsConfig(margin="default"), None, "iris_seed_failed"),
                                                  (0.02, 2, IrisGcsConfig(), 0.0, "budget_expired")):
            seq = _seq(eps=eps, poses=("L", "SLASH")[:n_walls])
            calls.clear()
            out = gcs.plan_iris_gcs(seq, Services(seq, drake_seed=0), Budget(budget), planner_rng(0), cfg)
            assert out.extras["solution_result"] == result or (result is None and out.status == "success"), out
            assert calls == [], f"region_volume ran {len(calls)} times on the planner's clock"
            vol = out.post_metrics()
            n = len(vol["windows"]) + len(vol["transits"])
            assert n >= 1 and len(calls) == n
            assert all(v["ellipsoid"] > 0 for v in vol["windows"] + vol["transits"])
        r = run_trial("iris-gcs", 0, 0.0, 0.02, 1, recheck_dt=5e-3)
    finally:
        gcs.region_volume = real
    w = r["region_volume"]["windows"][0]
    assert w["ellipsoid"] > 0 and w["contains_q_star"] and "contains_tolerance_box" in w
    assert r["region_volume"]["transits"][0]["ellipsoid"] > 0
