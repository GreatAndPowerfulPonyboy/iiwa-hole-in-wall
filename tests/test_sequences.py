"""Windows, tolerances, roll draws, the reference path and the transit test."""

import numpy as np

from hitw import params
from hitw.scene import make_scene
from hitw.sequences import LETTER_POSES, make_sequence, random_sequence, reference_path, toppra_time, transit_feasible

Q_L = LETTER_POSES["L"]


def test_make_sequence_windows_and_rolls():
    seq = make_sequence([Q_L, LETTER_POSES["I"]], beta=0.0, eps=0.01)
    assert seq.n_walls == 2 and seq.T == params.T_FIRST + params.WINDOW_SPACING + params.T_TAIL
    c0, c1 = seq.crossings
    assert c0.t == params.T_FIRST and c1.t == params.T_FIRST + params.WINDOW_SPACING
    assert abs(c0.delta - (params.WALL_THICKNESS + seq.walls[0].arm_depth) / (2 * params.WALL_SPEED)) < 1e-12
    assert abs(c0.tol - 0.01 / (2 * seq.rho)) < 1e-12
    assert np.all(c0.roll_draw == 0)
    y = seq.wall_y_of_t()
    assert abs(y(c0.t)) < 1e-12 and abs(y(c1.t) + seq.walls[1].y_offset) < 1e-12   # slab 1 centred at t_1
    rng = np.random.default_rng(5)
    seq_b = make_sequence([Q_L], beta=0.1, eps=0.01, rng=rng)
    rolls = seq_b.crossings[0].roll_draw
    assert rolls.shape == (4,) and np.all(np.abs(rolls) <= 0.1) and np.any(rolls != 0)
    assert np.allclose(seq_b.crossings[0].q_star[list(params.ROLL_JOINTS)], rolls)
    assert seq_b.rho > seq.rho
    try:
        make_sequence([Q_L], beta=0.1, eps=0.01)
        assert False
    except ValueError:
        pass


def test_reference_path_holds_windows():
    seq = make_sequence([Q_L, LETTER_POSES["Z"]], beta=0.0, eps=0.005)
    ref = reference_path(seq)
    assert np.allclose(ref.value(0.0).ravel(), seq.q0)
    for c in seq.crossings:
        for t in np.linspace(c.t - c.delta, c.t + c.delta, 7):
            assert np.allclose(ref.value(t).ravel(), c.q_star, atol=1e-12)
    assert np.allclose(ref.value(seq.T).ravel(), seq.crossings[-1].q_star)


def test_toppra_time_and_transit():
    t = toppra_time(np.zeros(7), Q_L)
    assert t is not None and 1.0 < t < 3.0, t
    assert toppra_time(Q_L, Q_L) is not None
    seq = make_sequence([Q_L, LETTER_POSES["SEVEN"]], beta=0.0, eps=0.01)
    scene = make_scene(seq.walls, beta=0.0)
    ok, info = transit_feasible(seq, scene)
    assert ok, info
    assert len(info["legs"]) == 2 and all(l["toppra_time"] < l["available"] for l in info["legs"])
    tight = make_sequence([Q_L, LETTER_POSES["SEVEN"]], beta=0.0, eps=0.01, spacing=0.8)
    ok2, info2 = transit_feasible(tight, scene)
    assert not ok2, info2


def test_random_sequence_reproducible():
    a = random_sequence(2, np.random.default_rng(3), 0.1, 0.01, roll_rng=np.random.default_rng(4))
    b = random_sequence(2, np.random.default_rng(3), 0.1, 0.01, roll_rng=np.random.default_rng(4))
    assert a is not None and b is not None
    assert [c.name for c in a.crossings] == [c.name for c in b.crossings]
    assert np.allclose(a.q_stars(), b.q_stars())
    assert a.crossings[0].name != a.crossings[1].name


PAIRED = (0.0, 0.05, 0.1, 0.15)


def test_base_poses_are_shared_across_beta_and_eps():
    """For a seed, wall count and pose mode, the pitch joints of every q* are the
    same at every beta and eps; the rolls are beta times one offset vector u."""
    from hitw.harness import trial_sequence
    for mode in ("letter", "random"):
        for n in (1, 2):
            for seed in range(3):
                seqs = {(b, e): trial_sequence(seed, b, e, n, pose_mode=mode) for b in PAIRED for e in (0.02, 0.005)}
                assert all(s is not None for s in seqs.values()), (mode, n, seed)
                base = seqs[(0.0, 0.02)]
                pitch = base.q_stars()[:, list(params.PITCH_JOINTS)]
                u = seqs[(0.15, 0.02)].q_stars()[:, list(params.ROLL_JOINTS)] / 0.15
                assert np.all(np.abs(u) <= 1.0)
                for (b, e), s in seqs.items():
                    assert np.allclose(s.q_stars()[:, list(params.PITCH_JOINTS)], pitch), (mode, n, seed, b, e)
                    assert np.allclose(s.q_stars()[:, list(params.ROLL_JOINTS)], b * u), (mode, n, seed, b, e)
                    assert [c.name for c in s.crossings] == [c.name for c in base.crossings]


def test_random_poses_are_valid_and_diverse():
    from hitw.harness import trial_sequence
    from hitw.kinematics import bare_arm
    from hitw.scene import min_distance
    from hitw.sequences import MIN_POSE_SEPARATION, SELF_CLEARANCE, certified_infeasible
    arm = make_scene([], beta=0.15)
    names = set()
    for seed in range(6):
        seq = trial_sequence(seed, 0.15, 0.01, 2, pose_mode="random")
        assert seq is not None, seed
        assert not certified_infeasible(seq)[0]
        prev = seq.q0
        for c in seq.crossings:
            assert min_distance(arm, c.q_star, -5.0, cap=0.1) >= SELF_CLEARANCE
            corners = bare_arm().corners(c.q_star)
            assert min(p[:, 2].min() for k, p in corners.items() if k not in ("iiwa_link_0", "iiwa_link_1")) > 0
            assert np.linalg.norm((c.q_star - prev)[list(params.PITCH_JOINTS)]) >= MIN_POSE_SEPARATION
            prev = c.q_star
            names.add(tuple(np.round(c.q_star, 3)))
    assert len(names) == 12                                                   # no pose drawn twice


def test_velocity_certificate():
    from hitw.sequences import certified_infeasible
    bad, info = certified_infeasible(make_sequence([Q_L, LETTER_POSES["Z"]], beta=0.0, eps=0.02, spacing=0.8))
    assert bad and info["legs"][1]["needed"] > info["legs"][1]["available"], info
    ok, info = certified_infeasible(make_sequence([Q_L], beta=0.0, eps=0.02))
    assert not ok and 0 < info["ratio"] < 1, info
