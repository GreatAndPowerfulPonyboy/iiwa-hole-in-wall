"""bridge-test: a finder for the find task by the bridge test.

Hsu, Jiang, Reif and Sun, "The bridge test for sampling narrow passages with
probabilistic roadmap planners", ICRA 2003.  A narrow passage is free space
squeezed between obstacles, so a short segment (a "bridge") whose two ends
collide and whose midpoint is free is likely to lie across one.  Draw a
uniform configuration a and b = a + N(0, sigma^2 I) (clipped to the joint
limits and the roll band); when both collide, check the midpoint and propose
it if it is free.

The finder learns only pass/fail from each query (``svc.in_collision``), so
it sits on the same rung as uniform-sampling.  The default is the textbook
rule, which discards a bridge with a free end and proposes only midpoints.
In the find task every collision-free configuration is already a valid hit,
so that rule throws hits away; ``yield_any_free`` proposes a free end too,
which makes the finder close to the hybrid of bridge and uniform samples in
the same paper.
Every collision check is counted in the record's ``finder_collision_checks``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hitw.api import Budget, Services, WallView, planner

SIGMA = 0.1                # rad


@dataclass(frozen=True)
class BridgeConfig:
    """Options of the bridge test.

    Parameters
    ----------
    sigma : float
        Standard deviation in radians of the offset from a bridge's first
        end to its second, per joint.
    yield_any_free : bool
        Propose a free end as well; False (the textbook rule) proposes only
        free midpoints of bridges whose two ends collide.
    """

    sigma: float = SIGMA
    yield_any_free: bool = False


@planner("bridge-test", task="find", config=BridgeConfig, display_name="Bridge test")
def find_bridge(wall: WallView, svc: Services, budget: Budget, rng: np.random.Generator, cfg: BridgeConfig):
    """Propose the free midpoints of bridges whose two ends collide.

    Parameters
    ----------
    wall : WallView
        The wall; checks are made with it centred on the arm (``wall.t_cross``).
    svc : Services
        Collision checks (``svc.in_collision``), counted in the record.
    budget : Budget
        Checked before every bridge, since many bridges are tried per candidate.
    rng : numpy.random.Generator
        Source of every random number.
    cfg : BridgeConfig
        Finder options.

    Yields
    ------
    q : ndarray, shape (7,)
        A collision-free configuration, in radians.
    info : dict
        point: "mid" (a bridge midpoint), or "a" / "b" (a free end, only
        with ``yield_any_free``).
    """
    scene, t = svc.scene, wall.t_cross
    lo, hi = scene.free_limits()
    while not budget.expired():
        a = rng.uniform(lo, hi)
        qa = scene.q_full(a)
        if not svc.in_collision(qa, t):
            if cfg.yield_any_free:
                yield qa, {"point": "a"}
            continue
        b = np.clip(a + rng.normal(scale=cfg.sigma, size=a.shape), lo, hi)
        qb = scene.q_full(b)
        if not svc.in_collision(qb, t):
            if cfg.yield_any_free:
                yield qb, {"point": "b"}
            continue
        mid = scene.q_full((a + b) / 2)
        if not svc.in_collision(mid, t):
            yield mid, {"point": "mid"}
