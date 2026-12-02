"""cma-es: a finder for the find task by CMA-ES on the clearance.

Hansen and Ostermeier, "Completely derandomized self-adaptation in evolution
strategies", Evolutionary Computation 2001; restarts with a growing
population as in Auger and Hansen, "A restart CMA evolution strategy with
increasing population size", CEC 2005 (IPOP).

The finder maximises the clearance d(q) = svc.min_distance(q), the smallest
signed distance between the arm and the wall or itself: negative inside the
wall (the penetration depth), largest (about eps) at the configuration the
opening was cut for, and >= 0 exactly on the valid set.  It uses the value of
d only, never its gradient: it sits between the pass/fail samplers
(uniform-sampling, gaussian, bridge-test) and ik-restarts, which follows the
gradient.  CMA-ES ranks samples and never uses the values themselves, so the
kinks where the closest pair switches do not matter.

The parameters in terms of the problem:

- search space: the free joints, 3 at beta = 0 (rolls welded) and 7 at
  beta > 0, within the joint limits and the roll band (``bounds``).
- mean: the current guess of a configuration that fits; each restart starts
  at a uniform random one, as an ik-restarts restart does.
- step size sigma and per-joint scaling: each joint's initial spread is
  ``sigma_frac`` times its range, so the roll joints (range 2 beta) are not
  searched at the scale of the pitch joints (about 4 rad).  CMA-ES shrinks it
  towards the size of the valid set, about eps / rho.
- covariance: learns which joint combinations change the clearance together;
  near the solution it takes the shape of the valid set.
- population lambda: distance queries per generation; Hansen's default
  4 + floor(3 ln n) (7 at beta = 0, 9 at beta > 0), doubled at every restart
  (IPOP) to escape local maxima where one link stays stuck in the wall.
- stopping: a restart ends when the clearance improves by less than
  ``tolfun_factor`` x eps over recent generations, or the steps shrink below
  ``tolx`` rad.

Every sample with d >= 0 is proposed; the harness validates it again.  Every
distance query goes through ``svc`` and is counted in the record's
``finder_distance_evals``.  CMA-ES draws its normals from ``rng``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cma
import numpy as np

from hitw.api import Budget, Services, WallView, planner

SIGMA_FRAC = 0.25
TOLFUN_FACTOR = 0.1
TOLX = 1e-4                # rad
DISTANCE_CAP = 0.5         # m; d is capped here (only ranks matter)


@dataclass(frozen=True)
class CmaEsConfig:
    """Options of the CMA-ES finder.

    Parameters
    ----------
    sigma_frac : float
        Initial spread of each joint as a fraction of its range.
    popsize : int
        Population of the first restart; 0 for Hansen's default 4 + floor(3 ln n).
    ipop : bool
        Double the population at every restart (IPOP); False keeps it fixed.
    tolfun_factor : float
        A restart stalls when the clearance improves by less than this times eps.
    tolx : float
        A restart stalls when its steps are below this many radians.
    """

    sigma_frac: float = SIGMA_FRAC
    popsize: int = 0
    ipop: bool = True
    tolfun_factor: float = TOLFUN_FACTOR
    tolx: float = TOLX


@planner("cma-es", task="find", config=CmaEsConfig, display_name="CMA-ES")
def find_cma_es(wall: WallView, svc: Services, budget: Budget, rng: np.random.Generator, cfg: CmaEsConfig):
    """Propose the configurations with non-negative clearance that CMA-ES visits.

    Parameters
    ----------
    wall : WallView
        The wall; clearance is measured with it centred on the arm (``wall.t_cross``).
    svc : Services
        Clearance queries (``svc.min_distance``), counted in the record.
    budget : Budget
        Checked before every distance query.
    rng : numpy.random.Generator
        Source of the start points and of CMA-ES's normals.
    cfg : CmaEsConfig
        Finder options.

    Yields
    ------
    q : ndarray, shape (7,)
        A visited configuration with clearance >= 0, in radians.
    info : dict
        restart, generation, popsize, sigma (CMA-ES's step size) and d (the
        finder's clearance in meters).
    """
    scene, t = svc.scene, wall.t_cross
    lo, hi = scene.free_limits()
    n = len(lo)
    popsize = cfg.popsize or 4 + int(3 * np.log(n))
    restart = 0
    while not budget.expired():
        opts = {"bounds": [lo.tolist(), hi.tolist()], "CMA_stds": (hi - lo).tolist(), "popsize": popsize,
                "tolfun": cfg.tolfun_factor * wall.eps, "tolx": cfg.tolx,
                "seed": np.nan, "randn": lambda *shape: rng.standard_normal(shape),
                "verbose": -9, "verb_disp": 0, "verb_log": 0}
        es = cma.CMAEvolutionStrategy(rng.uniform(lo, hi), cfg.sigma_frac, opts)
        while not es.stop():
            xs, fs = es.ask(), []
            for x in xs:
                if budget.expired():
                    return
                q = scene.q_full(np.clip(x, lo, hi))
                d = svc.min_distance(q, t, cap=DISTANCE_CAP)
                fs.append(-d)
                if d >= 0.0:
                    yield q, {"restart": restart, "generation": es.countiter, "popsize": popsize,
                              "sigma": float(es.sigma), "d": d}
            es.tell(xs, fs)
        restart += 1
        if cfg.ipop:
            popsize *= 2
