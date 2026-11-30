# Comparison of Methods of Narrow Passage Motion Planning via Hole-In-The-Wall
Contributors: Victor Ogunsanya, Jason Huynh, Soma Ueno
Final project for MIT 6.4210, fall 2026.

A motion-planning benchmark in [Drake](https://drake.mit.edu).  A KUKA iiwa7
is welded at the origin while wall slabs slide along y and pass over it.
Each slab has an opening cut in the shape of the arm's silhouette at a
*crossing configuration* q\*, enlarged by a clearance eps.  The roll joints
are held within ±beta, with beta = 0 restricting to planar motion.  There are two tasks:

- **connect**: the crossing configurations q\*_i and times t_i are given;
  plan a timed trajectory from the start configuration through every wall.
- **find**: only the wall is given; find a configuration that fits through it.

Results are graded against a signed-distance collision recheck.

## Install
Keep the repository under a path without spaces: Drake's model downloader
fails on one when it parses the iiwa (`/home/user/Projects/hitw`, not
`/home/user/My Projects/hitw`).

### Dependencies
Python 3.13 with `drake` 1.58.0, `numpy` 2.5.4, `scipy` 1.18.1, `shapely`
2.2.0, `pandas` 3.1.1 and `matplotlib` 3.11.2, installed with
[uv](https://docs.astral.sh/uv/):

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate          # fish: source .venv/bin/activate.fish

```
## Quick start

From the repository root, with the venv active:

```sh
python3 hitw list                     # the planners, their options and defaults
python3 hitw <command> --help         # every command's options
```

The planners in `planners/` are the connectors `kto`
(KinematicTrajectoryOptimization), `gcs-box` (GCS over tolerance boxes),
`iris-gcs` (GCS over IRIS regions), `rrt-connect` and `linear` (the minimal
example), and the finders `ik-restarts` and `uniform-sampling` (the
tutorial's).

## Two kinds of planner

Every planner solves one of the two tasks, and its signature says which:

| kind | task | called as | gives back |
|---|---|---|---|
| **connector** | connect | `plan(seq, svc, budget, rng, cfg)` | one timed trajectory through all the walls, as a `PlanOutcome` |
| **finder** | find | `find(wall, svc, budget, rng, cfg)` | a stream of candidate configurations (`yield`), one at a time |

A connector sees the whole problem, the crossing configurations included,
and is graded on its trajectory.  A finder sees only the wall and never the
configuration the opening was cut for; the harness grades each candidate it
proposes.  Every planner declares its task: `@planner(..., task="find")`
registers a finder, `@planner(..., task="connect")` a connector.  The
tutorial below walks through a finder;
[Writing a connector](#writing-a-connector) covers the other kind.

## Tutorial: a finder from start to results

The simplest finder is `uniform-sampling` in `planners/uniform_sampling.py`:
it draws configurations uniformly within the joint limits and proposes each
one.  The whole planner is

```python
@dataclass(frozen=True)
class UniformSamplingConfig:
    max_samples: int = 1_000_000


@planner("uniform-sampling", task="find", config=UniformSamplingConfig, display_name="Uniform sampling")
def find_uniform_sampling(wall, svc, budget, rng, cfg):
    scene = svc.scene
    lo, hi = scene.free_limits()
    for _ in range(cfg.max_samples):
        yield scene.q_full(rng.uniform(lo, hi))
```

- `@planner` registers the function under the id `uniform-sampling`;
  `task="find"` makes it a finder, and `config` is the dataclass of its
  options.
- `wall` is what the finder may know about the wall (its boxes, size,
  `t_cross` when it is centred on the arm, `beta`, `eps`), never the
  configuration the opening was cut for.  `svc.in_collision(q, t)` checks a
  configuration against the wall at time t; `scene.free_limits()` gives the
  joint limits with the roll joints held to ±beta; `scene.q_full` turns the
  free joints into the full 7-vector.
- A finder only proposes: each `yield` is a candidate, and the harness checks
  it, counts it, times it and stops asking once the budget is spent.
- Draw every random number from `rng`, and check `budget.expired()` in any
  loop that may run long between candidates.

A new finder is one more file in `planners/` written the same way; it is
picked up by itself.

### List and check it

```sh
$ python3 hitw list
...
find:
  ik-restarts          IK restarts    [planners.ik_restarts]
      K = 30
      bound_factor = 0.5
      major_iterations = 200
  uniform-sampling     Uniform sampling    [planners.uniform_sampling]
      max_samples = 1000000
```

A file in `planners/` that fails to import is named at the top of this
listing.

```sh
$ python3 hitw check uniform-sampling --budget 10
check uniform-sampling (Uniform sampling, task find): seed 0, eps 10 mm, 1 wall, budget 10 s; nothing is written
  beta = 0: 1 valid of 24234 candidates (stopped: budget); first valid at attempt 16449; hidden pose valid True; search 10.00 s of 10 s
  beta = 0.1: 0 valid of 23995 candidates (stopped: budget); first valid at attempt None; hidden pose valid True; search 10.00 s of 10 s
check passed
```

`check` runs one problem at beta = 0 and one at 0.1 and writes nothing.  It
fails if the planner raises, proposes something that is not a 7-vector, or
uses more than twice its budget.

### Compare it with IK restarts

An experiment is a TOML file: a grid of problems and the runs to put on it.
Save this as, say, `experiments/sampling.toml`:

```toml
out = "out/sampling.jsonl"
workers = 6

[grid]
seeds = "0-4"
betas = [0.0, 0.1]
eps = [0.02, 0.01]           # clearance, m
n_walls = [1]

[[run]]
planner = "ik-restarts"
config = { K = 5 }
cap = 60.0                   # s of search per wall

[[run]]
planner = "uniform-sampling"
budget_from = "ik-restarts[K=5]"   # the IK run's search time on the same wall
```

```sh
$ python3 hitw sweep experiments/sampling.toml --dry-run
experiments/sampling.toml: 40 trials -> out/sampling.jsonl
  ik-restarts[K=5]                     20 trials, budget 60 s
  uniform-sampling                     20 trials, budget equal to ik-restarts[K=5]'s search time
$ python3 hitw sweep experiments/sampling.toml
```

About 45 s on 6 workers.  Each trial runs in its own process and is killed
if it overruns its budget by more than 30 s.  Both runs face the same walls,
because the problems depend only on the seed, and uniform sampling gets
exactly the compute IK used on each wall.  Rerunning skips the trials
already in `out/sampling.jsonl`.

### Read the results

```sh
$ python3 hitw analyze out/sampling.jsonl
          display  beta  eps  trials  valid  attempts        p        lo       hi  upper95
IK restarts [K=5]     0 0.02       5      1        25     0.04    0.0071    0.195      NaN
IK restarts [K=5]     0 0.01       5      1        25     0.04    0.0071    0.195      NaN
IK restarts [K=5]   0.1 0.02       5      5        25      0.2    0.0886    0.391      NaN
IK restarts [K=5]   0.1 0.01       5      4        25     0.16     0.064    0.347      NaN
 Uniform sampling     0 0.02       5      0      9167        0         0 0.000419 0.000327
 Uniform sampling     0 0.01       5      0      5793        0 -5.42e-20 0.000663 0.000518
 Uniform sampling   0.1 0.02       5      2     36753 5.44e-05  1.49e-05 0.000198      NaN
 Uniform sampling   0.1 0.01       5      0     36406        0         0 0.000106 8.24e-05
```

(columns trimmed; the full table is written to
`out/sampling_find_summary.csv`.)  `p` is the probability that one attempt
is valid, with its Wilson 95% interval; after zero hits `upper95` bounds it.
At equal compute uniform sampling makes thousands of attempts to IK's 25,
but its hit rate falls with the size of the valid set, which shrinks as eps
shrinks.  Compare finders by `valid` at equal budget, not by `p` per
attempt.

Each setting of a planner is its own run: `hitw run --planner
"ik-restarts[K=10]" ...` or `config = { K = 10 }` in an experiment file
adds rows labelled `IK restarts [K=10]` next to the others in the same file.

## Writing a connector

A connector gets the crossings and returns a timed trajectory:
`plan(seq, svc, budget, rng, cfg) -> PlanOutcome`.  The simplest one,
`linear` in `planners/example_linear.py`, moves in straight lines between the crossing
configurations and holds each while its wall passes:

```sh
python3 hitw check linear
python3 hitw demo --planner linear --seed 3 --beta 0.1 --html out/linear.html
```

| argument | contents |
|---|---|
| `seq` | `q0` (start, 7-vector, rad); `crossings`, each with `q_star`, `t` (s), `delta` (half-width of the window in which the wall overlaps the arm, s) and `tol` (allowed 2-norm deviation from `q_star` in the window, rad); `T` (duration, s); `beta`; `eps` (m); `wall_y_of_t()` |
| `svc` | `scene` (the scene the grading uses), `in_collision(q, t)`, `min_distance(q, t)`, `welded_scene(y)`, `swept_window_scene(i)`, `wall_absent_scene()`, `checker(scene)` (a Drake `SceneGraphCollisionChecker`, e.g. for IRIS), `drake_seed` (for Drake's own random generators) |
| `budget` | `remaining()`, `expired()`, `deadline` (the `time.perf_counter()` value at which it expires, or None) |
| `rng`, `cfg` | as for finders |

Return a `PlanOutcome(status, q_of_t, solve_time, ...)`.  `q_of_t(t)` must
give the full joint vector, shape (7,), for every t in [0, T].  The harness
then checks the trajectory every 1 ms with the wall at its true position: a
trial succeeds only if the arm never touches the wall or itself and stays
within `tol` of each `q_star` during its window.  The planner's own `status`
is recorded but not trusted: a reported success that fails the check is
counted as `reported_feasible_but_collides` or
`collision_free_but_misses_window`.  A planner that only handles beta = 0
is registered with `supports_beta_positive=False`, and its beta > 0 trials
are left out of success rates.

## Experiments and results

| file | what it runs |
|---|---|
| `experiments/pilot.toml` | the main connect planners on the full grid, 10 seeds: read it before sizing `main.toml` |
| `experiments/main.toml` | the connect sweep: 8 runs, 100 seeds, 4 betas, 6 eps, {1, 2} walls, random poses, one 120 s budget; narrow its eps list to where the pilot's curves move |
| `experiments/find.toml` | the find task: 30 seeds x 6 eps x 4 betas; uniform sampling gets the IK restarts' time on the same wall |
| `experiments/beta_sweep.toml` | beta {0, 0.05, 0.1, 0.15} on shared base poses, connect and find |
| `experiments/difficulty_study.toml` | 150 seeds at one (eps, beta), for the easy vs hard comparison, with two long-budget reference runs |
| `experiments/regression.toml` | every run on a small grid, a few minutes |

`python3 hitw sweep <file>` runs one (`--dry-run` prints the trial counts).
Results are JSON lines, one per trial, appended as trials finish.  Rerunning
a sweep skips trials already in its file.  Each record holds the problem, the
outcome and its timing, the resolved config, and the planner file's path and
SHA-256, along with the Drake version and the git commit.

**Problems.**  `pose_mode` picks the crossing poses: `"letter"` (the six
letter poses) or `"random"` (sampled within the joint limits, clear of the
floor and of the arm itself, each wall cuttable).  The letter poses give
only 6 distinct 1-wall problems at beta = 0, so many seeds repeat a problem;
the report sweeps use random poses.  A seed has the same base poses at every
beta in {0, 0.05, 0.1, 0.15} and every eps up to 20 mm: the roll joints are
beta times one offset vector, so sweeping beta only widens the out-of-plane
freedom.  A find wall at beta > 0 is cut from that rolled pose.

**Difficulty.**  Every record carries measures of its problem: wall box
count, opening area, arm depth, eps / rho, the margin of q\* to the joint
limits, and for connect the straight line's verdict (`linear_feasible`,
`linear_min_distance`), `velocity_utilization` and `total_joint_travel`.
`linear_feasible == False` is the non-trivial subset.  A problem where some
transit needs more time than it has, even at full joint speed on the
straight line, is `certified_infeasible`: no planner can solve it, the
problem generator rejects it, and analysis leaves it out of success rates.
A problem any run solved is `known_solvable`; success is reported over all
problems and over the known-solvable ones.

`python3 hitw analyze <file>` prints and writes the tables: Wilson 95%
intervals, success over the non-trivial subset and the non-trivial fraction
per (beta, eps, walls), exact McNemar tests between runs on shared seeds, a
complementarity matrix (shared problems run A solved and run B did not), and
an audit: trials whose closest pair at the re-check minimum involves
`iiwa_link_0`, budget overruns per run, and the caveats below.
`python3 scripts/figures.py <results files> --out figures/` draws the
figures; its docstring lists them.

`python3 hitw demo --planner linear rrt-connect kto --poses random --seed 0
--beta 0 0.1 --eps 0.01 --n-walls 2 --out out/demo/` plans each combination,
re-checks it and writes one self-contained Meshcat recording each, plus
`out/demo/gallery.html`, which switches between them and shows each run's
outcome.

### Caveats

- GCS uses Clarabel (MOSEK was unlicensed), so its timings are not
  comparable to published MOSEK numbers.
- The window tolerance is a 2-norm ball; kto, gcs-box and iris-gcs enforce
  the inscribed box q\* ± tol / sqrt(n), which keeps 36.8% of the ball's
  volume with 3 free joints (beta = 0) and 3.0% with 7.
- iris-gcs grows its transit regions with the wall absent; transit
  collisions are left to the re-check.
- kto enforces the minimum distance at samples 0.1 s apart only.
- rrt-connect times each edge at the maximum joint speed from its parent, a
  greedy heuristic.
- GCS paths (order 3) are C0: bounded velocity, not continuous velocity, so
  their `peak_joint_accel` is set by the kinks and the 1 ms grid.
- The re-check grades collisions and windows only, not joint velocity or
  acceleration limits.

## Repository Layout

```
hitw/           the benchmark: api (planner contract, registry), harness (trials, results files),
                evaluate (the connect re-check), find (the find validity check), sweep, cli, the
                scene, walls and problems, analysis (statistics), viz (Meshcat)
planners/       every planner, one file each: kto.py, gcs.py (gcs-box, iris-gcs), rrt_connect.py,
                ik_restarts.py, uniform_sampling.py, example_linear.py
experiments/    experiment files for `hitw sweep`
results/        results files
scripts/        figures.py, calibrate_caps.py (planner budgets from a pilot),
                gen_letter_poses.py (the crossing poses), wall_clearance_demo.py, env_check.py
tests/          python3 tests/run_tests.py
```
