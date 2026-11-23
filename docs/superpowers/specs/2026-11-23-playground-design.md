# Playground: poke at the controllers in a browser — design note

Date: 2026-11-23

## What it is

A small interactive app for getting a feel for the controllers on the simulated SO-101:

```
uv run python apps/playground.py                         # starts with "tuned"
uv run python apps/playground.py --controller v7a.npz    # or any policy in --policies-dir
```

It prints `http://localhost:8080`; open that in a Windows browser (WSL2 forwards localhost).
The simulation runs in real time at `CONTROL_HZ` from launch. In the side panel you:

- **Controller**: pick `naive`, `tuned` or any `*.npz` in `policies/` ("Rescan policies folder"
  re-reads the folder). Switching is instant and keeps the arm and `q_cmd` where they are.
- **Simulation**: Pause / Resume, and "Reset to rest" (teleport to rest, `q_cmd` = rest,
  controller reset; the goal stays, so the arm sets off for it again).
- **Goal**: mode (Target / Trajectory), pitch and roll weights (0 / 0.1 / 1, the training
  `WEIGHT_CHOICES`) and speed (fraction of max joint speed).
- **Target mode**: drag the small gizmo (it starts at the gripper). A coloured axes marker
  shows the orientation the arm will actually aim for (only when a weight is non-zero).
- **Trajectory mode**: circle or square, size (circle diameter / square side), period, and the
  pitch and roll to hold along the path. "Keep level" = pitch 0, weight 1. Drag the large gizmo:
  its position is the shape's centre, its rotation the plane (its y axis = sideways, z = up).
  "Face the arm" turns the plane to face the base. The green line is the desired path.
- **Readout** (5 Hz): controller, tick rate, position error (mm), pitch / roll error (deg), the
  fastest joint's speed, and joint direction flips per second (chatter).

The scene shows the arm (meshes from the MuJoCo model), a floor grid, a red dot at the current
target, and a blue 1.5 s trail of the gripper.

## Layout

New package `so101play/` (sim-side: imports MuJoCo and viser; `tests/test_imports.py` now also
checks the runtime never imports `viser` or `so101play`):

| module | what | needs a browser? |
|---|---|---|
| `poses.py` | gizmo pose ⇄ `Target` (pitch/roll), orientation marker | no (numpy) |
| `shapes.py` | trajectory settings + plane gizmo → target function, path points | no (numpy) |
| `meshes.py` | triangle meshes and current poses of the visual geoms | no (MuJoCo) |
| `session.py` | `Session`: arm, `q_cmd`, controller, target stream, `tick()`; `run_realtime` | no |
| `gui.py` | viser widgets and scene, wired to the session | yes (headless OK) |

`apps/playground.py` is a thin launcher: parse args, build `Session` and `PlaygroundGui`, run
`run_realtime` in a thread, wait for Ctrl-C.

`so101ik/trajectories.py` gained one optional argument, `plane=(u, v)`, on `circle` and `square`.
Without it nothing changes (a test pins that the explicit default plane gives identical
points). It stays numpy-only.

## Choices and why

- **viser** (pinned `==1.1.1`, released 2026-09-15): a browser GUI with draggable 3D gizmos,
  meshes and widgets from plain Python, no JS. Works headless (WSL2 serves, Windows browses),
  and starts in well under a second, so the GUI layer can be smoke-tested. Adding it moved
  `websockets` from 17.4 to 16.1.1 in `uv.lock` (viser requires `<17`); nothing else uses it.
- **Rest pose = `HOME_Q`.** The project has no separate "rest" or folded "sleep" pose, and
  `HOME_Q` is where every test, trace and benchmark starts, so behaviour in the playground is
  comparable with the benchmark's "home" start. `session.REST_Q` names it in one place.
- **One control tick = the same three lines as `loop.py`.** `dq` goes onto `q_cmd`, never onto
  measured `q`. Switching controller only swaps the object (after `reset()`, so a policy never
  sees a stale `prev_action`); `q_cmd` and the arm carry on, so there is no jump.
- **A continuous session clock.** Target streams are functions of the session time `t`, which
  only "Reset to rest" zeroes. Editing a trajectory while it runs (dragging the plane, changing
  the size) just swaps the function: the target moves smoothly with your drag instead of
  jumping back to the shape's start each time.
- **Gizmo → pitch/roll.** The gizmo's x axis plays the approach axis and its y axis the
  lateral axis (the `gripperframe` site's columns 0 and 1, as in `kinematics`), and pitch/roll
  use the kinematics formulas. The heading frame is taken from the target position, measured
  from the **pan axis** (about 3.9 cm in front of the base origin), not from (0, 0). That makes
  the conversion a pure function of the gizmo (the target doesn't change because the arm
  moved). It differs from the arm's true heading by a degree or two because the gripper sits up
  to ~1 cm sideways of the pan axis's plane: over 2000 random forward-reaching poses, pitch
  agrees with `Kinematics.task` to < 0.05° and roll to 3.8° worst case (0.6° median). Any yaw
  in the gizmo is dropped, which is what the marker shows. Poses where the arm leans back over
  itself are not representable this way (the gizmo assumes the arm faces the target).
- **Plane gizmo convention**: unrotated = sideways along world y, up along z, so an unrotated
  gizmo at `DEFAULT_CENTER` reproduces `apps/trace.py`'s default shapes exactly.
- **Rendering**: each visual geom (groups 0–2, as MuJoCo's viewer shows; the SO-101's
  collision copies are group 3) is sent once as a mesh (`mesh_vert` / `mesh_face`, or a
  `trimesh` primitive), then only its pose is updated after every tick, all inside one
  `server.atomic()` batch. Measured: ~30 messages/s to a connected client. Line objects keep a
  fixed segment count (the trail is padded with its oldest point) so updates are cheap.
- **Threads**: viser runs callbacks in its own threads; the sim loop runs in another. Every
  public `Session` method takes one lock.
- **Unusable policies are refused at load.** `build_controller` runs one trial step and turns a
  failure into a `ValueError`, which the GUI shows under the dropdown (keeping the old
  controller). Without it, a mismatched export (e.g. one using an action mode this code doesn't
  know yet) would kill the sim thread on its next tick.
- **Chatter readout**: a joint "flips" when its step reverses sign and both steps exceed
  0.05°/tick (`FLIP_MIN_STEP`), so tiny jitter at rest doesn't count.

## Left out (on purpose)

- Real-arm support: sim only. Gamepad: no. Recording/plots: use `apps/trace.py` and
  `apps/eval_reach.py`.
- Choosing a different rest pose, editing joint angles directly, or collision display.
- A marker for the trajectory mode's orientation (only the target mode shows one).

## Tests

`tests/test_playground_{poses,shapes,meshes,session,gui}.py`, plus three plane tests in
`tests/test_trajectories.py`. Policies in tests are tiny random-weight stand-ins written in the
exact `export_policy` format (`tests/conftest.py`, `tiny_policy_dir`; one oldest-format, one
`multi` / `absolute` / squashed), so no torch or real files are needed. The GUI smoke tests
start a real viser server on a free port, fetch the page, and drive widgets from Python.

## Addendum (2026-11-23): several arms chasing the same goal

**Why:** to compare controllers side by side on exactly the same goal (e.g. tuned DLS vs. a
policy on the same circle), live.

**What:** the Controller box keeps its dropdown. An **Add arm** button below it adds another
arm, starting at rest, with its own controller dropdown (defaulting to the first arm's
choice) in its own box. Each added box has a small red ✕ button that removes that arm. (A ✕
in the box's corner isn't possible: viser folder headers can't hold buttons.) Up to 4 arms.
The first arm can't be removed.

**How it's built:**
- `session.py`: the per-arm state (SimArm, `q_cmd`, controller, trail, flip and speed history)
  moves into a small `Rig` class. `Session` keeps the shared goal, clock, pause and lock, and
  a list of rigs. Each tick computes the target once and steps every rig against it. Reset
  and pause act on all rigs. `add_rig(choice)` / `remove_rig(index)` / `set_controller(index,
  choice)`; `status()` returns one row per rig; `frame()` returns each rig's geom poses and
  trail.
- `gui.py`: all arms are drawn overlaid at the same base (they chase one goal in one place).
  Arm 1 keeps its MuJoCo colours and the blue trail; added arms are drawn in one solid tint
  each (orange, purple, teal) at ~45% opacity, with a trail in the same tint. Removing an arm
  removes its meshes, trail and box. The readout becomes a table with one row per arm:
  controller, position error, pitch and roll error, flips/s.
- **Flips/s is now per joint** (total reversals / 5 joints / s), matching the training log's
  eval `flips_per_s`. Before, it summed all 5 joints, so it read ~5x the eval number.

**Approaches considered:** overlay (chosen) vs. arms side by side with the goal copied into
each arm's offset frame. Overlay keeps one goal in one place and compares on the very same
target; side by side would be less cluttered but every goal and path would be drawn N times.

**Tests:** every rig gets the same target each tick; add/remove leaves the other rigs'
`q_cmd` and arm untouched; reset and pause cover all rigs; the 4-arm limit; arm 1 can't be
removed; per-rig controller switching; per-joint flips; a GUI smoke test that adds and
removes an arm.
