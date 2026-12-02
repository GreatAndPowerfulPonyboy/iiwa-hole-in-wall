"""gaussian: a finder for the find task by Gaussian sampling.

Boor, Overmars and van der Stappen, "The Gaussian sampling strategy for
probabilistic roadmap planners", ICRA 1999.  Draw a uniform configuration a
and a partner b = a + N(0, sigma^2 I) (clipped to the joint limits and the
roll band); when exactly one of the two collides, the free one lies near
the boundary of the free set and is proposed.

The finder learns only pass/fail from each query (``svc.in_collision``), so
it sits on the same rung as uniform-sampling.  The default is the textbook
rule, which discards a pair whose two ends are both free.  In the find task
every collision-free configuration is already a valid hit, so that rule
throws hits away; ``yield_any_free`` proposes every free endpoint instead.  Every
collision check is counted in the record's ``finder_collision_checks``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hitw.api import Budget, Services, WallView, planner

SIGMA = 0.1                # rad


@dataclass(frozen=True)
class GaussianConfig:
    """Options of the Gaussian sampler.

    Parameters
    ----------
    sigma : float
        Standard deviation in radians of the partner's offset, per joint.
    yield_any_free : bool
        Propose every free endpoint; False (the textbook rule) proposes only
        the free end of a pair whose other end collides.
    """

    sigma: float = SIGMA
    yield_any_free: bool = False


@planner("gaussian", task="find", config=GaussianConfig, display_name="Gaussian sampling")
def find_gaussian(wall: WallView, svc: Services, budget: Budget, rng: np.random.Generator, cfg: GaussianConfig):
    """Propose the free ends of Gaussian pairs.

    Parameters
    ----------
    wall : WallView
        The wall; checks are made with it centred on the arm (``wall.t_cross``).
    svc : Services
        Collision checks (``svc.in_collision``), counted in the record.
    budget : Budget
        Checked before every pair, since many pairs are tried per candidate.
    rng : numpy.random.Generator
        Source of every random number.
    cfg : GaussianConfig
        Finder options.

    Yields
    ------
    q : ndarray, shape (7,)
        A collision-free endpoint, in radians.
    info : dict
        end: "a" (the uniform sample) or "b" (its partner); boundary: True
        when the other end collides.
    """
    scene, t = svc.scene, wall.t_cross
    lo, hi = scene.free_limits()
    while not budget.expired():
        a = rng.uniform(lo, hi)
        b = np.clip(a + rng.normal(scale=cfg.sigma, size=a.shape), lo, hi)
        qa, qb = scene.q_full(a), scene.q_full(b)
        free_a, free_b = not svc.in_collision(qa, t), not svc.in_collision(qb, t)
        if free_a != free_b or cfg.yield_any_free:
            for end, q, free in (("a", qa, free_a), ("b", qb, free_b)):
                if free:
                    yield q, {"end": end, "boundary": free_a != free_b}
