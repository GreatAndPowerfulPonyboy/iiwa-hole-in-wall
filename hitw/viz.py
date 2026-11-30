"""Meshcat playback with recording.

HEADLESS=1 disables Meshcat (get_meshcat() returns None, play() does nothing).
Otherwise one Meshcat server starts on first use; the browser wait is skipped
unless HITW_WAIT_BROWSER=1.  Recordings can be saved as self-contained HTML
(Meshcat.StaticHtml), and several recordings gathered into one gallery page
that switches between them.  Arm and wall are both driven by time.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np
from pydrake.all import Meshcat, StartMeshcat

from .scene import Scene, set_state

HEADLESS = os.environ.get("HEADLESS", "0") not in ("", "0")
MESHCAT_BROWSER_WAIT = 15.0
_meshcat: Meshcat | None = None


def get_meshcat() -> Meshcat | None:
    """Return the shared Meshcat server, starting it on first use; None when HEADLESS is set."""
    global _meshcat
    if HEADLESS:
        return None
    if _meshcat is None:
        _meshcat = StartMeshcat()
        print(f"Meshcat: {_meshcat.web_url()}")
        if os.environ.get("HITW_WAIT_BROWSER", "0") == "1":
            deadline = time.time() + MESHCAT_BROWSER_WAIT
            while time.time() < deadline and _meshcat.GetNumActiveConnections() == 0:
                time.sleep(0.1)
    return _meshcat


def reset_meshcat() -> None:
    """Clear the scene tree and any recording before building a new scene."""
    if _meshcat is not None:
        _meshcat.Delete()
        _meshcat.DeleteRecording()


def play(
    scene: Scene,
    q_of_t: Callable[[float], np.ndarray],
    wall_y_of_t: Callable[[float], float],
    T: float,
    fps: float = 30.0,
    html_path: str | Path | None = None,
    realtime: bool = False,
) -> Path | None:
    """Animate arm and wall from t = 0 to T and record it.

    Parameters
    ----------
    scene : Scene
        A scene built with a Meshcat; nothing happens without one.
    q_of_t : callable
        ``q_of_t(t) -> ndarray, shape (7,)`` in radians.
    wall_y_of_t : callable
        Carrier translation in meters as a function of time.
    T : float
        Duration in seconds.
    fps : float
        Recording frame rate.
    html_path : str or Path, optional
        Write the recording as self-contained HTML here.
    realtime : bool
        Pace the playback to wall-clock time.

    Returns
    -------
    Path or None
        The HTML file, if written.
    """
    if scene.meshcat is None:
        return None
    meshcat = scene.meshcat
    meshcat.StartRecording(frames_per_second=fps, set_visualizations_while_recording=False)
    n = int(np.ceil(T * fps)) + 1
    t_wall = time.time()
    for k in range(n):
        t = min(k / fps, T)
        set_state(scene, q_of_t(t), wall_y_of_t(t))
        scene.context.SetTime(t)
        scene.diagram.ForcedPublish(scene.context)
        if realtime:
            time.sleep(max(0.0, t_wall + t - time.time()))
    meshcat.StopRecording()
    meshcat.PublishRecording()
    if html_path is not None:
        html_path = Path(html_path)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(meshcat.StaticHtml())
        return html_path
    return None


def keep_open() -> None:
    """Wait for Enter so the Meshcat server stays up."""
    if _meshcat is not None:
        input("Press Enter to quit.")


GALLERY_FIELDS = ("status", "failure_label", "collision_phase", "solve_time", "linear_feasible",
                  "velocity_utilization", "min_signed_distance", "peak_joint_accel", "beta", "eps", "pose_mode")

_GALLERY = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>hitw demo gallery</title>
<style>
  body { margin: 0; font: 14px/1.4 system-ui, sans-serif; color: #0b0b0b; background: #fff; }
  header { padding: 10px 14px; border-bottom: 1px solid #e6e5e1; }
  .row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 4px 0; }
  .row b { width: 64px; color: #52514e; font-weight: 600; }
  button { font: inherit; padding: 3px 10px; border: 1px solid #c9c8c3; border-radius: 4px; background: #fff;
           cursor: pointer; }
  button[aria-pressed="true"] { background: #0b0b0b; color: #fff; border-color: #0b0b0b; }
  button:disabled { opacity: 0.35; cursor: default; }
  #banner { display: flex; flex-wrap: wrap; gap: 4px 16px; margin-top: 8px; font-size: 13px; }
  #banner span { color: #52514e; } #banner span b { color: #0b0b0b; font-weight: 600; }
  iframe, #empty { width: 100%; height: calc(100vh - 150px); border: 0; display: block; }
  #empty { display: none; padding: 40px; color: #52514e; }
</style></head>
<body>
<header>
  <div class="row"><b>planner</b><span id="planner"></span></div>
  <div class="row"><b>beta</b><span id="beta"></span></div>
  <div class="row"><b>eps</b><span id="eps"></span></div>
  <div id="banner"></div>
</header>
<iframe id="view" title="Meshcat recording"></iframe><div id="empty"></div>
<script>
const RUNS = __RUNS__;
const FIELDS = __FIELDS__;
const keys = ["planner", "beta", "eps"];
const pick = {planner: RUNS[0].planner, beta: RUNS[0].beta, eps: RUNS[0].eps};
const fmt = v => v === null || v === undefined ? "n/a" : typeof v === "number" ? (Math.abs(v) < 1e-3 && v !== 0 ?
  v.toExponential(2) : +v.toPrecision(4)) : String(v);
function find(p) { return RUNS.find(r => keys.every(k => r[k] === p[k])); }
function render() {
  for (const k of keys) {
    const box = document.getElementById(k); box.textContent = "";
    for (const v of [...new Set(RUNS.map(r => r[k]))]) {
      const b = document.createElement("button");
      b.textContent = k === "eps" ? `${+(v * 1e3).toPrecision(3)} mm` : String(v);
      b.setAttribute("aria-pressed", String(pick[k] === v));
      b.disabled = !find({...pick, [k]: v});
      b.onclick = () => { pick[k] = v; render(); };
      box.appendChild(b);
    }
  }
  const run = find(pick), view = document.getElementById("view"), empty = document.getElementById("empty");
  document.getElementById("banner").innerHTML = run ? FIELDS.map(f =>
    `<span>${f}: <b>${fmt(run.meta[f])}</b></span>`).join("") : "";
  if (run && run.file) { if (!view.src.endsWith(run.file)) view.src = run.file; view.style.display = "block";
                         empty.style.display = "none"; }
  else { view.style.display = "none"; empty.style.display = "block";
         empty.textContent = run ? "This planner returned no trajectory." : "No run for this combination."; }
}
render();
</script>
</body></html>
"""


def write_gallery(out_dir: str | Path, runs: list[dict]) -> Path:
    """Write gallery.html beside the recordings: buttons per planner, beta and eps, a metadata banner and the recording.

    Parameters
    ----------
    out_dir : str or Path
        Directory holding the recordings.
    runs : list of dict
        One per recording: ``planner`` (label), ``beta``, ``eps``, ``file``
        (the recording's file name in `out_dir`, or None when there is no
        trajectory) and ``meta`` (values of GALLERY_FIELDS).

    Returns
    -------
    Path
        The gallery page.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.dumps(runs, default=float).replace("</", "<\\/")
    page = _GALLERY.replace("__RUNS__", data).replace("__FIELDS__", json.dumps(list(GALLERY_FIELDS)))
    path = out_dir / "gallery.html"
    path.write_text(page)
    return path
