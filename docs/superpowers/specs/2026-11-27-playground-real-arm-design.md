# Playground on the real arm, with a gamepad: design

Date: 2026-11-27. Status: approved by the user 2026-11-27 (modify the existing playground; native Windows).

## Intent

The user wants to **see what the arm is doing while they teleoperate it**, and to control it
from one place. Today there are two separate tools:

- `apps/teleop.py`: gamepad driving, sim or real arm. On native Windows (where the pad and the
  arm both work) it has no visualisation, because the only viewer is MuJoCo's.
- `apps/playground.py`: a browser GUI (viser) with draggable target, trajectories, controller
  dropdown, readout. Sim only, needs MuJoCo, so it runs only in WSL, where the pad can't be seen.

The playground becomes the one app: it gains a **real-arm mode** and **gamepad input**, and runs
on **native Windows ARM** without MuJoCo. Used for demos, poking at the controllers on hardware,
and the report's real-arm section (2026-12-06 deadline, so keep it small).

## Goals

1. `uv run python apps/playground.py --arm real --port COM5` on native Windows ARM: the browser
   shows the real arm's measured pose live, the target, path and trail, the readout.
2. Everything the GUI can do today works on the real arm: drag the target gizmo (Target mode),
   trace circle/square (Trajectory mode, drag the plane gizmo), controller dropdown, pitch/roll
   weights, speed, pause.
3. A gamepad, if connected, works in both sim and real mode, and stays in sync with the GUI:
   - sticks/triggers move the target (or, in Trajectory mode, the path centre);
   - A cycles controllers, X cycles orientation presets, LB/RB change speed;
   - every pad change shows up in the GUI widgets, and GUI changes are what the pad then
     continues from. The gizmo is the single source of truth for the setpoint.
4. Safe on hardware: torque comes on holding the current pose, nothing jumps, targets stay inside
   the teleop `WORKSPACE`, start slow (speed 0.3), park and torque off on exit (also Ctrl-C).
5. **No regressions (user requirement, 2026-11-27).** With no gamepad and no arm attached,
   `apps/playground.py` in WSL behaves exactly as before: same GUI, same multi-arm comparison,
   same startup command, no new required flags, no errors or tracebacks about the missing pad.
   The existing playground tests pass unchanged (only edits forced by the new `meshes`/`Rig`
   signatures are allowed, and each one is justified in the plan).

## Non-goals

- Reading the pad through the browser (viser has no gamepad support; checked 2026-11-27).
- Sim "ghost" arms next to the real arm (would need MuJoCo on Windows).
- More than one real arm; the gripper (held fixed as everywhere else).
- Any change to controllers, policies, training or the latency study.
- Removing `apps/teleop.py`: it stays as the headless fallback.

## Anti-goals (failure even if it "works")

- The arm moving at startup, or on a GUI action, without the user steering it there.
- "Reset to rest" or any other teleport reaching the real arm.
- Any runtime module (`kinematics`, `controllers`, `obs`, `arm`, `gamepad`, `trajectories`,
  `loop`) gaining a viser/trimesh/mujoco import. `so101play` may import viser, never MuJoCo
  except inside the sim-only path.
- The pad and the GUI disagreeing about where the target is.

## Constraints

- Native Windows ARM: numpy, viser 1.1.1 (and its deps: trimesh, msgspec, websockets...),
  pygame-ce, feetech-servo-sdk. A Windows ARM resolve of viser 1.1.1 with binary wheels only
  succeeded on 2026-11-27. No MuJoCo, no torch.
- CLAUDE.md code style (docstrings with shapes and units, why-comments, UPPER_CASE tunables,
  two blank lines between functions/methods, tests with one-line docstrings, functions under
  ~40 lines).
- Controllers output Δq added to `q_cmd`, never to measured `q` (unchanged).
- Real arm control rate: `CONTROL_HZ` (30 Hz). The playground already ticks at that rate.

## Approaches considered

1. **Native Windows playground, numpy-only shapes (chosen by the user).** One program; pad and
   arm both native. Costs: arm shapes and their poses must come from the MJCF + STL files instead
   of MuJoCo; real mode shows only the real arm.
2. **Playground in WSL, pad forwarded from a small Windows program.** MuJoCo available (sim arm
   beside the real one), arm already works over usbipd. Costs: two programs and a
   Windows-to-WSL link that can drop. Rejected for that.
3. **Browser-side gamepad (Gamepad API).** Would be the simplest if viser supported it; it
   doesn't (prebuilt client, HTML widget doesn't run scripts). Rejected.

## Design

### 1. Arm shapes without MuJoCo (`so101play/meshes.py`, rewritten numpy + trimesh)

- Parse the MJCF (`ROBOT_XML`, plus `meshdir` and `<asset>` mesh/material entries) once: every
  visual geom (group 0–2 after applying `default` classes; the SO-101's visual class is group 2,
  collision is 3), its body, local `pos`/`quat`, mesh file (and `scale` if present), and its
  material's `rgba`. Load each STL with trimesh, vertices in the mesh file's own frame.
- Body world poses from joint angles: walk the body tree from `worldbody`, applying each body's
  `pos`/`quat` and, for hinge joints, the rotation by that joint's angle. Arm joints take `q`
  (shape (5,), radians); the gripper joint takes a fixed angle (`GRIPPER_DRAW_ANGLE`, radians;
  the real arm passes its measured gripper angle if easily available, otherwise the constant);
  the sim's backlash joints are drawn at 0 (≤0.5° error, fine for a picture).
- Two functions replace the MuJoCo ones: `visual_geom_meshes() -> list[GeomMesh]` (same
  `GeomMesh` fields, `geom_id` becomes an index into this list) and
  `geom_poses(q) -> (positions (N,3) m, wxyzs (N,4))`. The same code is used in sim mode too, so
  there is one drawing path.
- Primitive (non-mesh) visual geoms: keep `primitive_mesh` working from the parsed `type`/`size`;
  skip planes. (The SO-101 visual geoms are all meshes; this keeps the code honest.)
- Validated in WSL against MuJoCo: for random `q`, every geom's world position and rotation
  from `geom_poses(q)` matches MuJoCo's world placement of the same mesh (compare transformed
  vertex sets or bounding boxes, since MuJoCo re-centres meshes internally and compensates in the
  geom pose).

### 2. Session with a real arm (`so101play/session.py`)

- `Rig` takes the arm it drives instead of always building a `SimArm`. Sim mode builds `SimArm`
  (imported lazily inside the sim path). Real mode passes an enabled `RealArm`.
- `Session(..., real_arm=None)`. With a real arm:
  - exactly one rig; `add_rig` raises (the GUI hides "Add arm");
  - `reset_to_rest` is refused (the GUI hides "Reset to rest"); pause still works (the
    controller stops stepping, so `q_cmd` and the arm hold);
  - the starting `q_cmd` is the measured pose, the starting goal is the current gripper pose,
    so the first ticks command no motion;
  - every target is clamped with `gamepad.clamp_to_workspace` before it reaches the controller
    (gizmo goals and each trajectory point), and the red dot shows the clamped target.
- `Rig.frame()` uses the new `geom_poses(q)` with the measured `q` the rig read in its last
  `step()` (one serial read per tick, not two).
- The readout shows the real arm's read-failure count.

### 3. Gamepad in the playground

- New numpy-only helper in `so101ik/gamepad.py` (or `so101play/pad.py` if it needs viser types;
  builder's call) that turns one pad poll into changes on the GUI state, reusing `integrate`,
  `apply_deadzone`, `next_preset`, `change_speed`.
- Polled once per tick in the session thread (`run_realtime` gets a `before_tick` hook). The pad
  is opened in that same thread, since SDL reads events in the thread that initialised it.
- Controls (playground):

  | input | Target mode | Trajectory mode |
  |---|---|---|
  | left stick, triggers | move the target gizmo (x/y, z) | move the plane gizmo (path centre) |
  | right stick | pitch / roll of the target gizmo | pitch / roll sliders of the path |
  | A | next controller in the pad list (dropdown follows) | same |
  | X | next preset: position (weights 0/0), level (pitch weight 1, pitch 0), full (1/1); the weight dropdowns follow | same |
  | LB / RB | speed slider −/+ 0.1 | same |
  | Y | switch mode Target ⇄ Trajectory | same |
  | B | pause / resume (arm holds) | same |

  Exit stays Ctrl-C in the terminal (parks, torque off).
- The pad list for A: `naive`, `tuned`, then the policies named by `--pad-policies` (default
  `v24.npz,v22_const.npz,v22_ent-380M.npz`, skipping missing files). Cycling through every
  `*.npz` in `policies/` (~35) would be useless on a pad.
- Pad changes are written to the viser widgets/gizmo, then the existing `push_goal()` path builds
  the target, so the GUI and pad can't disagree. GUI drags are simply where the next pad move
  starts from.
- No pad connected: print one line and run without it (sim and real).

### 4. Launcher and install

- `apps/playground.py` gains `--arm sim|real`, `--port-serial` (or `--serial`; the existing
  `--port` is the web port: builder's call, keep it unambiguous), `--pad-policies`, `--no-pad`.
  Real mode: default speed 0.3, `RealArm.enable()` before the GUI starts, `arm.close()` (park +
  torque off) in `finally`.
- `pyproject.toml`: new extra `viewer = ["viser==1.1.1"]`; the `sim` extra keeps viser too.
  Windows install: `uv sync --extra viewer`.
- README "Real arm" section: the Windows playground command, the pad controls.

### 5. Tests

- `meshes`: numpy geom poses match MuJoCo for random poses (WSL, needs the sim extra).
- Import: in a subprocess with `sys.modules["mujoco"] = None`, `import so101play.gui,
  so101play.session` and building a real-mode `Session` on a `FakeBus` `RealArm` work.
- Session real mode: one rig, `add_rig` and `reset_to_rest` refused, first command equals the
  measured pose, targets outside `WORKSPACE` get clamped.
- Pad mapping: scripted polls move the gizmo by the expected amount, A/X/LB/RB/Y/B change the
  dropdown, weights, speed, mode and pause as in the table.
- Existing playground tests keep passing (sim mode).

## Left to the builder

- Exact module split for the pad-to-GUI mapping, as long as `so101ik.gamepad` stays numpy-only.
- Where `WEIGHT_CHOICES` lives so `gui.py` doesn't import `so101ik.sampling` (which imports the
  sim): move it to a numpy-only module and re-export from `sampling`.
- Whether the server-side gizmo update fires `on_update` in viser 1.1.1; if not, call
  `push_goal()` explicitly after pad moves.
- Mesh simplification if 16 MB of STL is slow to send to the browser (only if it's a problem).
