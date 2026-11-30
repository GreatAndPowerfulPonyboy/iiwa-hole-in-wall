"""The dense re-check's smoothness, collision-phase and closest-pair diagnostics."""

import numpy as np

from hitw.evaluate import recheck
from hitw.scene import make_scene
from hitw.sequences import LETTER_POSES, make_sequence

FOLDED = np.array([0.0, 0.0, 0.0, 2.09, 0.0, 2.09, 0.0])        # forearm folded into the upper arm


def _problem():
    seq = make_sequence([LETTER_POSES["L"]], beta=0.0, eps=0.02)
    return seq, make_scene(seq.walls, beta=0.0)


def test_peak_joint_accel():
    seq, scene = _problem()
    c, a = seq.crossings[0], 0.5
    rc = recheck(lambda t: c.q_star + np.array([0, a * t * t / 2, 0, 0, 0, 0, 0]), seq, scene, dt=5e-3)
    assert np.isfinite(rc.peak_joint_accel) and abs(rc.peak_joint_accel - a) < 1e-6, rc.peak_joint_accel
    short = recheck(lambda t: c.q_star, seq, scene, dt=seq.T)
    assert short.n_samples == 2 and short.peak_joint_accel == 0.0


def test_collision_phase():
    seq, scene = _problem()
    c = seq.crossings[0]
    held = recheck(lambda t: seq.q0, seq, scene, dt=5e-3)                  # upright: does not fit the L opening
    assert held.collision_phase == "window" and c.t - c.delta <= held.t_min <= c.t + c.delta
    early = recheck(lambda t: FOLDED if t < 1.0 else c.q_star, seq, scene, dt=5e-3)
    assert early.collision_phase == "transit" and early.t_min < 1.0
    clean = recheck(lambda t: c.q_star, seq, scene, dt=5e-3)
    assert clean.collision_free and clean.collision_phase is None


def test_min_distance_pair():
    seq, scene = _problem()
    held = recheck(lambda t: seq.q0, seq, scene, dt=5e-3)
    pair = held.min_distance_pair
    assert len(pair) == 2 and all(isinstance(n, str) for n in pair), pair
    assert any(n.startswith("iiwa_link_") for n in pair) and any(n.startswith("wall0_box") for n in pair), pair
    folded = recheck(lambda t: FOLDED if t < 1.0 else seq.crossings[0].q_star, seq, scene, dt=5e-3)
    assert all(n.startswith("iiwa_link_") for n in folded.min_distance_pair), folded.min_distance_pair


def test_window_boundary_is_not_failed_by_rounding():
    """A path on the window ball's boundary passes; a real excursion beyond it does not."""
    seq, scene = _problem()
    c = seq.crossings[0]
    free = list(scene.free_joints)
    direction = np.zeros(7)
    direction[free] = 1.0 / np.sqrt(len(free))            # the corner of the inscribed box q* +/- tol / sqrt(n)
    on_boundary = recheck(lambda t: c.q_star + c.tol * (1 + 1e-12) * direction, seq, scene, dt=5e-2)
    assert on_boundary.window_excess > 0 and on_boundary.windows_ok, on_boundary.window_excess
    outside = recheck(lambda t: c.q_star + c.tol * (1 + 1e-6) * direction, seq, scene, dt=5e-2)
    assert not outside.windows_ok, outside.window_excess
