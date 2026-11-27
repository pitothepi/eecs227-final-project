# Playground on the Real Arm, with a Gamepad: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `apps/playground.py --arm real --serial COM5` runs on native Windows ARM (no MuJoCo), drives the real SO-101 from the browser GUI and an optional gamepad, and sim mode in WSL behaves exactly as before.

**Architecture:** The arm's shapes and their poses come from the MJCF + STL files with numpy and trimesh (one drawing path for sim and real). `Rig` drives whatever arm it is given; `Session` gets a real-arm mode (one arm, no teleport, targets clamped to the teleop workspace). The pad is polled in the session thread and turned into the same widget/gizmo changes a mouse makes, so GUI and pad can't disagree.

**Tech Stack:** Python 3.12, numpy, viser 1.1.1 (+ its trimesh), pygame-ce SDL controller API, feetech-servo-sdk; pytest. MuJoCo only in WSL tests and the sim path.

**Spec:** `docs/superpowers/specs/2026-11-27-playground-real-arm-design.md`

## Global Constraints

- Native Windows ARM must import and run real mode with numpy, viser 1.1.1 (+ trimesh, msgspec, websockets), pygame-ce, feetech-servo-sdk. No MuJoCo, no torch.
- Runtime modules (`kinematics`, `controllers`, `obs`, `arm`, `gamepad`, `trajectories`, `loop`) never import mujoco/torch/gymnasium/stable_baselines3/viser (`tests/test_imports.py`).
- `so101play` may import viser and trimesh; MuJoCo only inside the sim-only path (building a `SimArm`).
- No regressions: with no gamepad and no arm, `uv run python apps/playground.py` in WSL behaves exactly as before (same GUI, multi-arm, same command, no new required flags, no tracebacks or noise about the missing pad). Existing playground tests pass unchanged, except edits forced by the new `meshes` signatures (Task 1 lists them).
- Real arm safety: torque on holding the current pose; first commands = measured pose; every target clamped with `so101ik.gamepad.clamp_to_workspace`; "Reset to rest" and "Add arm" unavailable; start speed 0.3; park and torque off on exit, only after the session thread has stopped.
- Controllers' Δq goes onto `q_cmd`, never onto measured `q`.
- One serial read per tick on the real arm.
- CLAUDE.md style: module docstrings, Google docstrings with shapes and units, why-comments, UPPER_CASE tunables with up/down comments, two blank lines between functions and methods, functions under ~40 lines, one-line test docstrings.
- Commit straight to `main`; never push.

## Review Focus

1. **Ctrl-C on the real arm while a tick is running**: the arm must park only after the session thread has stopped (two threads on one serial bus garble packets). Pinned by Task 5's `test_shutdown_stops_the_session_thread_before_closing_the_arm`.
2. **A on the pad reaches a policy that won't load** (file deleted or incompatible): the session thread must not die; the arm keeps its controller and the box says why. Pinned by Task 4's `test_a_on_an_unloadable_policy_keeps_the_controller_and_says_why`.
3. **Pad unplugged mid-run** (`poll()` raises): the sim keeps ticking, the pad is dropped with one message. Pinned by Task 4's `test_a_pad_that_fails_is_dropped_and_the_sim_keeps_running`.
4. **Trajectory centred outside the workspace on the real arm**: the arm and the drawn path both stay inside `WORKSPACE`. Pinned by Task 3's `test_real_mode_draws_the_clamped_path`.
5. **A button held down for many ticks** acts once, not 30 times a second. Pinned by Task 4's `test_a_held_button_acts_once`.

---

### Task 1: Arm shapes from the MJCF and STL files (no MuJoCo)

**Files:**
- Modify (rewrite): `so101play/meshes.py`
- Modify (rewrite, forced by the new signatures): `tests/test_playground_meshes.py`
- Modify: `so101play/gui.py:30,233` (call `visual_geom_meshes()` with no model)
- Modify: `so101play/session.py:41,349` (call `geom_poses(q, geom_ids)`)

**Interfaces:**
- Produces:
  - `GRIPPER_DRAW_ANGLE: float = 0.0` (radians; the sim holds the gripper at 0, the real gripper is drawn there too).
  - `@dataclass GeomMesh(geom_id: int, name: str, vertices: np.ndarray (V,3) float32 m in the geom frame, faces: np.ndarray (F,3) int32, color: np.ndarray (3,) 0..255)`. `geom_id` is now the index into the list `visual_geom_meshes()` returns; `name` is the geom's `name` attribute or `""`.
  - `visual_geom_meshes(xml_path: Path = ROBOT_XML) -> list[GeomMesh]`
  - `geom_poses(q: np.ndarray, geom_ids: list[int], xml_path: Path = ROBOT_XML, gripper: float = GRIPPER_DRAW_ANGLE) -> tuple[np.ndarray, np.ndarray]`: positions (N,3) m and wxyzs (N,4), world frame.
  - Unchanged names kept: `VISIBLE_GROUPS = (0, 1, 2)`, `SPHERE_SUBDIVISIONS`, `primitive_mesh(geom_type: str, size: np.ndarray) -> trimesh.Trimesh | None` (type is now the MJCF string: "box", "sphere", "capsule", "cylinder"; anything else, e.g. "plane", returns None).

- [ ] **Step 1: Rewrite the tests in `tests/test_playground_meshes.py`**

Keep `PRIMITIVES_XML` (written to `tmp_path / "prims.xml"` by the tests that need it). Tests:

```python
def test_arm_meshes_are_the_visual_geoms():
    """One mesh per visible, non-plane geom: the SO-101's 17 visual meshes, the same ones MuJoCo shows."""
    meshes = visual_geom_meshes()
    model = shared_model()
    visible = [g for g in range(model.ngeom) if model.geom_group[g] in VISIBLE_GROUPS
               and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    assert len(meshes) == 17 == len(visible)
    assert [m.geom_id for m in meshes] == list(range(17))


def test_arm_mesh_arrays_are_valid():
    """Each mesh has (V, 3) float32 vertices and (F, 3) int32 faces with indices in range."""
    for mesh in visual_geom_meshes():
        assert mesh.vertices.ndim == 2 and mesh.vertices.shape[1] == 3 and mesh.vertices.dtype == np.float32
        assert mesh.faces.ndim == 2 and mesh.faces.shape[1] == 3 and mesh.faces.dtype == np.int32
        assert 0 <= mesh.faces.min() and mesh.faces.max() < len(mesh.vertices)


def test_arm_mesh_colors_come_from_materials():
    """A mesh's colour is its material's RGB scaled to 0..255 (first geom: rgba 1 0.82 0.12)."""
    np.testing.assert_array_equal(visual_geom_meshes()[0].color, [255, 209, 31])


def test_primitives_become_meshes_of_the_right_size(tmp_path):
    """Box, sphere, capsule and cylinder get meshes with MuJoCo's sizes; planes and group 3 are skipped."""
    # same expected_half_extents and assertions as today, keyed by mesh.name,
    # from visual_geom_meshes(path) where path holds PRIMITIVES_XML


def test_drawn_arm_matches_mujoco_at_random_poses():
    """At 5 random poses, every visual geom's world-frame bounding box matches MuJoCo's to 0.1 mm."""
    # rng = np.random.default_rng(0); arm = SimArm(); for each q ~ U(kin.q_lo, kin.q_hi): arm.reset(q)
    # ours:   v_world = mesh.vertices @ R.T + p, from geom_poses(arm.read_q(), ids)
    # MuJoCo: the i-th visible mesh geom (same order as visual_geom_meshes, both follow the XML),
    #         model.mesh_vert[start:start+num] @ data.geom_xmat[g].reshape(3,3).T + data.geom_xpos[g]
    # assert_allclose(min(axis=0)) and (max(axis=0)), atol=1e-4
```

Bounding boxes, not vertex-by-vertex: MuJoCo re-centres each mesh on its centre of mass and compensates in the geom pose, and may de-duplicate vertices differently from trimesh.

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_playground_meshes.py -q`
Expected: FAIL (`visual_geom_meshes()` missing its `model` argument / `geom_poses` signature mismatch).

- [ ] **Step 3: Rewrite `so101play/meshes.py` with numpy + trimesh only**

- Parse the MJCF once per path (`functools.cache` on a loader returning a small internal model: bodies in tree order with parent index, `pos`/`quat`, hinge joint name + axis; visual geoms with body index, local `pos`/`quat`, `GeomMesh`).
- Default classes: collect geom attributes per `<default>` class, nested classes inheriting from their parent; unnamed top-level `<default>` blocks are class `"main"`. A geom's class is its `class` attribute, else the nearest ancestor body's `childclass`, else `"main"`; its own attributes override the class's. Keep geoms whose `group` (default 0) is in `VISIBLE_GROUPS`.
- Meshes: `<compiler meshdir>` relative to the XML's folder; `<asset><mesh file=... name=... scale=...>` (name defaults to the file stem); load with `trimesh.load(path, force="mesh")`, multiply by `scale` if given. Colour: the geom's `rgba`, else its material's `rgba`, else MuJoCo's default 0.5 0.5 0.5.
- Joints: arm joints by name take `q[i]` (`kinematics.JOINT_NAMES` order), `"gripper"` takes `gripper`, any other hinge 0. A joint with non-zero `pos` raises `ValueError` (same rule as `Kinematics`). Use `kinematics.quat_to_matrix` / `axis_angle_matrix` and `poses.matrix_to_wxyz`.
- Body world pose: `p = p_parent + R_parent @ pos`, `R = R_parent @ R_offset @ Rot(axis, angle)`; geom world pose: `p_body + R_body @ pos_geom`, `R_body @ R_geom`.
- No `import mujoco` anywhere in the module.

- [ ] **Step 4: Update the two callers**

`gui.py`: `self._meshes = visual_geom_meshes()`. `session.py` `Rig.frame`: `positions, wxyzs = geom_poses(self.arm.read_q(), geom_ids)` (Task 2 replaces `read_q()` with the cached `self.q`).

- [ ] **Step 5: Run the mesh tests and the whole playground suite**

Run: `uv run pytest tests/test_playground_meshes.py tests/test_playground_gui.py tests/test_playground_session.py -q`
Expected: all PASS, with no edits to the gui or session tests.

- [ ] **Step 6: Commit**

```bash
git add so101play/meshes.py so101play/gui.py so101play/session.py tests/test_playground_meshes.py
git commit -m "feat: playground draws the arm from the MJCF and STL files, no MuJoCo"
```

---

### Task 2: Session and Rig with a real arm

**Files:**
- Modify: `so101ik/kinematics.py` (gains `WEIGHT_CHOICES`), `so101ik/sampling.py:55` (imports it from kinematics), `so101play/gui.py:28` (imports it from kinematics)
- Modify: `so101play/session.py`
- Test: `tests/test_playground_session.py` (new tests only), `tests/test_imports.py` (one new test)

**Interfaces:**
- Consumes: `geom_poses(q, geom_ids)` (Task 1); `RealArm` (`read_q`, `write_q_cmd`, `read_failures`); `clamp_to_workspace(pos)`.
- Produces:
  - `Rig(slot: int, choice: str, policies_dir: Path, arm: Arm | None = None)`. `arm=None` builds a `SimArm(q0=REST_Q)` (imported inside the method). New attributes: `real: bool`, `q: np.ndarray (5,)` = the last measured joints. `reset_to_rest()` raises `RuntimeError` when `real`.
  - `Session(policies_dir: Path, controller: str = "tuned", real_arm: Arm | None = None)`. New attribute `real: bool`. New method `clamp_target(target: Target) -> Target` (identity in sim; `pos` clamped with `clamp_to_workspace` in real mode). In real mode: `add_rig` raises `ValueError`, `reset_to_rest` raises `RuntimeError`, every target in `set_target_fn` and `tick` passes through `clamp_target`, and `self.target_fn` is stored already wrapped, so `session.target_fn(t)` is the clamped target.
  - `Status` gains `read_failures: int | None = None` (None in sim).
  - `so101ik.kinematics.WEIGHT_CHOICES = (0.0, 0.1, 1.0)`; `so101ik.sampling.WEIGHT_CHOICES` is still importable.

- [ ] **Step 1: Write the failing tests**

In `tests/test_playground_session.py`, a fixture `real_arm(tmp_path)` that builds an enabled `RealArm` on a counting `InstantServoBus`. Import `InstantServoBus`, `make_arm` and `mid_positions` from `test_real_arm`: pytest's default import mode puts `tests/` on `sys.path`. Also a `CountingBus(InstantServoBus)` that counts `read_positions` calls.

```python
def test_real_session_runs_one_arm_and_refuses_more(tiny_policy_dir, real_arm):
    """A real-arm session has exactly one arm; add_rig is refused."""
    session = Session(tiny_policy_dir, real_arm=real_arm)
    assert session.real and len(session.rigs) == 1
    with pytest.raises(ValueError):
        session.add_rig("tuned")


def test_real_session_refuses_reset_to_rest(tiny_policy_dir, real_arm):
    """A real arm can't be teleported: reset_to_rest raises and nothing is written."""
    session = Session(tiny_policy_dir, real_arm=real_arm)
    writes = len(real_arm._bus.position_writes)
    with pytest.raises(RuntimeError):
        session.reset_to_rest()
    assert len(real_arm._bus.position_writes) == writes


def test_real_session_starts_by_holding_the_measured_pose(tiny_policy_dir, real_arm):
    """The first ticks command exactly the pose enable() found (the target is the gripper itself)."""
    session = Session(tiny_policy_dir, real_arm=real_arm)
    for _ in range(3):
        session.tick()
    bus = real_arm._bus
    assert bus.position_writes[-1] == bus.position_writes[0]


def test_real_session_clamps_targets_to_the_workspace(tiny_policy_dir, real_arm):
    """A target 0.6 m out at table height becomes the nearest workspace point, in target and target_fn."""
    session = Session(tiny_policy_dir, real_arm=real_arm)
    session.set_target(Target(pos=np.array([0.6, 0.0, 0.0])))
    session.tick()
    expected = clamp_to_workspace(np.array([0.6, 0.0, 0.0]))
    np.testing.assert_allclose(session.target.pos, expected)
    np.testing.assert_allclose(session.target_fn(0.0).pos, expected)


def test_real_session_reads_the_bus_once_per_tick(tiny_policy_dir, real_arm):
    """One tick = one serial read; drawing a frame and the readout add none."""
    session = Session(tiny_policy_dir, real_arm=real_arm)
    bus = real_arm._bus
    before = bus.reads
    session.tick()
    session.frame([0, 1])
    session.status()
    assert bus.reads - before == 1


def test_real_session_reports_read_failures(tiny_policy_dir, real_arm):
    """The status carries the real arm's read-failure count; a sim session reports None."""
    assert Session(tiny_policy_dir, real_arm=real_arm).status().read_failures == 0
    assert Session(tiny_policy_dir).status().read_failures is None
```

(`RealArm` keeps its bus as `_bus`; the tests read it there.)

In `tests/test_imports.py`:

```python
def test_playground_real_session_needs_no_mujoco():
    """With mujoco blocked, so101play.session imports and a Session drives a stub real arm."""
    # subprocess: sys.modules["mujoco"] = None; define StubArm (read_q -> HOME_Q copy,
    # write_q_cmd no-op, read_failures = 0, realtime = True); Session(Path("policies"),
    # real_arm=StubArm()).tick(); print("ok"); assert stdout == "ok"
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_playground_session.py tests/test_imports.py -q`
Expected: the new tests FAIL (`unexpected keyword argument 'real_arm'`; mujoco import error in the subprocess); the old ones still PASS.

- [ ] **Step 3: Implement**

- Move `WEIGHT_CHOICES` (with its comment) to `kinematics.py` next to `Target`; `sampling.py` imports it from there; `gui.py` imports it from `so101ik.kinematics`.
- `session.py`: drop the top-level `from so101ik.sim import SimArm`. In `Rig.__init__`, build the sim arm lazily when `arm is None`. `Rig.kin = Kinematics()` for a real arm and `arm.kin` for the sim. Set `q_cmd = q = arm.read_q()` for a real arm (no `reset_to_rest`).
- `Rig.step`: read `q` once and step; then `self.q = self.arm.read_q()` in sim (free, post-physics, so the trail and readout stay exactly as today) or `self.q = q` on the real arm. Trail: `self.kin.fk(self.q)[0]`, which matches `SimArm.site_pos()` to 2e-16 m (checked 2026-11-27). `status` and `frame` use `self.q`.
- `Session`: the real-mode rules listed in Interfaces. In `__init__` the start target is `Target(pos=kin.fk(rigs[0].q_cmd)[0])` in both modes (sim: unchanged, since `q_cmd` = REST_Q). Skip `reset_to_rest()` in real mode. `status()` fills `read_failures` from `rigs[0].arm.read_failures` in real mode.

- [ ] **Step 4: Run the playground and import tests**

Run: `uv run pytest tests/test_playground_session.py tests/test_playground_gui.py tests/test_playground_meshes.py tests/test_imports.py tests/test_pose_pool.py tests/test_benchmark.py -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add so101ik/kinematics.py so101ik/sampling.py so101play/session.py so101play/gui.py tests/test_playground_session.py tests/test_imports.py
git commit -m "feat: playground session drives a real arm: one arm, no teleport, targets kept in the workspace"
```

---

### Task 3: GUI real-arm mode and the pad-facing GUI actions

**Files:**
- Modify: `so101play/gui.py`
- Modify: `so101ik/gamepad.py` (one helper)
- Test: `tests/test_playground_gui.py` (new tests only), `tests/test_teleop.py` (one new test), `tests/test_imports.py` (one new test)

**Interfaces:**
- Consumes: `Session.real`, `Session.clamp_target`, `Session.target_fn`, `Status.read_failures` (Task 2); `gamepad.integrate`, `Setpoint`, `next_preset`, `change_speed`, `PRESETS`; `poses.pitch_roll_from_rotation`, `rotation_from_pitch_roll`, `matrix_to_wxyz`; `kinematics.quat_to_matrix`.
- Produces (all on `PlaygroundGui`, safe to call from the session thread):
  - `REAL_START_SPEED = 0.3` (module constant). The speed slider starts there when `session.real`, else 0.5 as today.
  - `preset: str` (starts `"position"`).
  - `cycle_controller(cycle: list[str]) -> None`: arm 1 switches to the entry after its current controller in `cycle` (the first entry if the current one isn't in it). It goes through the same path as the dropdown (`_on_controller_change(0)` after setting `controller.value`), so a refusal snaps back with a message.
  - `next_preset() -> None`: advances `preset`. "position" sets the weight dropdowns to "0"/"0"; "level" sets "1"/"0" and pitch 0 (Target mode: re-orient the target gizmo to pitch 0 keeping its roll; Trajectory: pitch slider 0); "full" sets "1"/"1". Then `push_goal()`.
  - `step_speed(direction: int) -> None`: `speed.value = change_speed(speed.value, direction)`, then `push_goal()`.
  - `toggle_mode() -> None`: Target ⇄ Trajectory via `mode.value` and `set_mode`.
  - `nudge_goal(axes: dict, dt: float) -> None`: one tick of stick input. Target mode moves the target gizmo (position and pitch/roll). Trajectory mode moves the plane gizmo's position and the pitch/roll sliders (degrees, rounded to the slider's 1° step). Both go through `gamepad.integrate`, then `push_goal()`.
  - In `gamepad.py`: `is_moving(axes: dict) -> bool`: True if any stick axis survives `apply_deadzone` or `right_trigger - left_trigger != 0`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_playground_gui.py`, add a `real_gui` fixture: `PlaygroundGui(Session(tiny_policy_dir, real_arm=<enabled RealArm on InstantServoBus>), host="127.0.0.1", port=0)`, stopped afterwards. Then:

```python
def test_real_mode_hides_add_arm_and_reset_and_starts_slow(real_gui):
    """On the real arm "Add arm" and "Reset to rest" are hidden and the speed starts at 0.3."""
    assert not real_gui.add_arm_button.visible and not real_gui.reset.visible
    assert real_gui.speed.value == pytest.approx(REAL_START_SPEED)


def test_sim_mode_keeps_add_arm_reset_and_speed(gui):
    """In the sim nothing changes: both buttons visible, speed starts at 0.5."""
    assert gui.add_arm_button.visible and gui.reset.visible and gui.speed.value == pytest.approx(0.5)


def test_real_mode_readout_shows_read_failures(real_gui):
    """The real-arm readout names the serial read-failure count."""
    assert "read failures: 0" in real_gui.readout_markdown(real_gui.session.target)


def test_real_mode_draws_the_clamped_path(real_gui):
    """A trajectory centred 0.6 m out: every drawn path point lies inside WORKSPACE."""
    real_gui.plane_gizmo.position = (0.6, 0.0, 0.2)
    real_gui.set_mode("Trajectory")
    points = real_gui._path_line.points.reshape(-1, 3)
    radius = np.hypot(points[:, 0], points[:, 1])
    assert radius.max() <= WORKSPACE["r_max"] + 1e-9


def test_cycle_controller_goes_round_the_list(gui):
    """cycle_controller steps arm 1 through the list and wraps; the dropdown follows."""
    cycle = ["naive", "tuned", "a.npz"]
    gui.cycle_controller(cycle)            # starts on tuned
    assert gui.session.rig(0).controller_name == "a.npz" == gui.controller.value
    gui.cycle_controller(cycle)
    assert gui.session.rig(0).controller_name == "naive"


def test_presets_set_the_weights(gui):
    """next_preset: position -> level (1, 0, pitch 0) -> full (1, 1) -> position (0, 0), reaching the session."""
    seen = []
    for _ in range(3):
        gui.next_preset()
        seen.append((gui.preset, gui.w_pitch.value, gui.w_roll.value, gui.session.target.w_pitch))
    assert seen == [("level", "1", "0", 1.0), ("full", "1", "1", 1.0), ("position", "0", "0", 0.0)]
    # and after "level" in Target mode the session target's pitch was 0 (check inside the loop)


def test_step_speed_moves_the_slider_and_the_target(gui):
    """step_speed(+1) from 0.5 gives 0.6; two steps down give 0.4; the target's speed follows."""


def test_nudge_moves_the_target_gizmo_forward(gui):
    """Left stick fully up for 1 s (30 nudges) moves the target gizmo +0.10 m in x, and the target with it."""
    # first: gui.target_gizmo.position = (0.25, 0.0, 0.20); gui.push_goal()


def test_nudge_starts_from_where_the_gizmo_was_dragged(gui):
    """A drag (setting the gizmo) followed by one nudge continues from the dragged position."""


def test_nudge_in_trajectory_mode_moves_the_path_centre(gui):
    """In Trajectory mode the left stick moves the plane gizmo, not the target gizmo."""
```

In `tests/test_teleop.py`:

```python
def test_is_moving_ignores_the_dead_zone():
    """Sticks inside the dead zone and released triggers are "not moving"; a trigger press is."""
    assert not is_moving({**REST, "left_x": 0.1})
    assert is_moving({**REST, "left_y": 0.5}) and is_moving({**REST, "right_trigger": 0.3})
```

In `tests/test_imports.py`:

```python
def test_playground_gui_real_mode_needs_no_mujoco():
    """With mujoco blocked, a PlaygroundGui on a stub real arm starts on a free port, draws, and stops."""
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_playground_gui.py tests/test_teleop.py tests/test_imports.py -q`
Expected: the new tests FAIL (missing attributes/methods); the old ones PASS.

- [ ] **Step 3: Implement in `gui.py` and `gamepad.py`**

- In real mode, hide `add_arm_button` and `reset` (`.visible = False`) and start the slider at `REAL_START_SPEED`.
- In `readout_markdown`, add `, read failures: N` to the state line when `status.read_failures is not None`.
- `_push_trajectory` draws `path_points(self.session.target_fn, ...)` after `set_target_fn`, so the drawn path is the clamped one on the real arm (unchanged in sim, where `target_fn` is the one it set).
- Target mode `nudge_goal`: build a `Setpoint` from the gizmo:
  - `pos` = the gizmo's position;
  - pitch and roll = `pitch_roll_from_rotation(quat_to_matrix(wxyz), pos)`;
  - `preset` and `speed` from the GUI.

  Run it through `integrate`, then write back the position and `matrix_to_wxyz(rotation_from_pitch_roll(pos, pitch, roll))`.
- `integrate` also clamps to `WORKSPACE`. So in the sim, the first nudge pulls a gizmo that was dragged outside the workspace back inside it. Say so in `nudge_goal`'s docstring.
- Write widgets from code, then call the handler (`push_goal`, `_on_controller_change(0)`, `set_mode`) explicitly. Don't count on viser firing `on_update` for changes made on the server. If it does fire, the handlers are idempotent.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_playground_gui.py tests/test_playground_session.py tests/test_teleop.py tests/test_imports.py -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add so101play/gui.py so101ik/gamepad.py tests/test_playground_gui.py tests/test_teleop.py tests/test_imports.py
git commit -m "feat: playground GUI real-arm mode, and controller/preset/speed/mode/nudge actions for the pad"
```

---

### Task 4: Gamepad driver for the playground

**Files:**
- Create: `so101play/pad.py`
- Modify: `so101play/session.py` (`run_realtime` gains `before_tick`)
- Modify: `so101ik/gamepad.py` (`Gamepad.__init__` stays quiet)
- Test: `tests/test_playground_pad.py`

**Interfaces:**
- Consumes: the `PlaygroundGui` actions (Task 3); `Gamepad.poll() -> (axes, buttons)`; `gamepad.is_moving`.
- Produces:
  - `DEFAULT_PAD_POLICIES = ("v24.npz", "v22_const.npz", "v22_ent-380M.npz")`
  - `pad_cycle(choices: list[str], pad_policies: list[str]) -> list[str]`: `["naive", "tuned"]` plus each name in `pad_policies` that is in `choices`, in order.
  - `open_pad() -> Gamepad | None`: on `RuntimeError` or `ImportError`, prints exactly `no gamepad found: steer with the mouse` and returns None.
  - `class PadDriver(gui: PlaygroundGui, pad, cycle: list[str])` with `tick(dt: float) -> None` and attribute `active: bool`. Each tick it polls the pad and works out which buttons went down since the last poll. Then it dispatches: A→`cycle_controller(cycle)`, X→`next_preset()`, LB→`step_speed(-1)`, RB→`step_speed(+1)`, Y→`toggle_mode()`, B→`toggle_pause()`. Finally, if `is_moving(axes)`, it calls `nudge_goal(axes, dt)`. Any exception from the pad or a GUI action prints one line (`gamepad stopped: <error>`), sets `active = False`, and later ticks do nothing.
  - `run_realtime(session, stop, on_tick=None, before_tick=None)`: `before_tick()` runs every loop iteration before `session.tick()`, paused or not, so B can resume.

- [ ] **Step 1: Write the failing tests** (`tests/test_playground_pad.py`, reusing a `ScriptedPad` that returns a list of `(axes, buttons)` per poll, and a `gui` fixture as in `test_playground_gui.py`)

```python
def test_pad_cycle_keeps_only_policies_that_exist():
    """The A list is naive, tuned, then the named policies that are in the dropdown, in order."""
    assert pad_cycle(["naive", "tuned", "a.npz", "b.npz"], ["b.npz", "zz.npz", "a.npz"]) == \
        ["naive", "tuned", "b.npz", "a.npz"]


def test_buttons_reach_the_gui(gui):
    """A, X, RB, Y, B, one press each: controller, preset, speed, mode and pause all change once."""


def test_a_held_button_acts_once(gui):
    """RB held down for 10 polls raises the speed by one step only."""


def test_left_stick_drives_the_target(gui):
    """30 polls of left stick up at dt 1/30 move the target 0.10 m forward."""


def test_a_on_an_unloadable_policy_keeps_the_controller_and_says_why(gui, tiny_policy_dir):
    """A onto a corrupt .npz: no exception, arm 1 keeps its controller, its box shows a message."""
    # write b"not a policy" to tiny_policy_dir / "bad.npz"; cycle = ["tuned", "bad.npz"]


def test_a_pad_that_fails_is_dropped_and_the_sim_keeps_running(gui, capsys):
    """A poll() that raises: tick() doesn't raise, the driver goes inactive with one message."""


def test_open_pad_without_a_pad_says_so_once(monkeypatch, capsys):
    """With no controller connected, open_pad returns None and prints exactly one line."""
    # monkeypatch so101play.pad.Gamepad to raise RuntimeError


def test_open_pad_is_quiet_on_this_machine():
    """In a fresh interpreter with no pad (WSL), open_pad prints only its one line: no pygame banner, no audio errors."""
    # subprocess; skip if it returns a pad; assert (stdout + stderr).strip() == "no gamepad found: steer with the mouse"


def test_before_tick_runs_even_while_paused(tiny_policy_dir):
    """run_realtime calls before_tick on every iteration, paused or not."""
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_playground_pad.py -q`
Expected: FAIL (`No module named 'so101play.pad'`).

- [ ] **Step 3: Implement `so101play/pad.py`, `before_tick`, and a quiet `Gamepad`**

In `Gamepad.__init__`, before importing pygame: `os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")` and `os.environ.setdefault("SDL_AUDIODRIVER", "dummy")`. We never play sound, and in WSL audio init can print ALSA errors. If `test_open_pad_is_quiet_on_this_machine` still sees output, initialise only the subsystems the controller needs. `tests/test_teleop.py` must still pass.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_playground_pad.py tests/test_playground_gui.py tests/test_playground_session.py tests/test_teleop.py -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add so101play/pad.py so101play/session.py so101ik/gamepad.py tests/test_playground_pad.py
git commit -m "feat: gamepad driver for the playground (A/X/LB/RB/Y/B, sticks move the goal)"
```

---

### Task 5: Launcher, install extra, README, and the end-to-end check

**Files:**
- Modify: `apps/playground.py`, `pyproject.toml`, `uv.lock`, `README.md`
- Test: `tests/test_playground_app.py` (new)

**Interfaces:**
- Consumes: `Session(real_arm=...)`, `PlaygroundGui`, `open_pad`, `PadDriver`, `pad_cycle`, `DEFAULT_PAD_POLICIES`, `run_realtime(before_tick=...)`, `RealArm(port)`, `.enable()`, `.close()`.
- Produces:
  - CLI: `--arm sim|real` (default sim), `--serial PORT` (required with `--arm real`; `--port` stays the web port), `--pad-policies` (comma-separated, default `",".join(DEFAULT_PAD_POLICIES)`), `--no-pad`.
  - `session_thread_main(session, gui, stop, use_pad: bool, cycle: list[str]) -> None`: opens the pad in this thread (SDL reads events in the thread that opened it), then runs `run_realtime(session, stop, gui.draw, before_tick=driver.tick if a pad was found else None)`.
  - `shutdown(stop: threading.Event, thread, gui, arm) -> None`: sets `stop`, `thread.join()` with no timeout when `arm` is a real arm (2.0 s otherwise, as today), then `gui.stop()`, then `arm.close()` if `arm` is not None (park, torque off).
  - Extra `viewer = ["viser==1.1.1"]` in `pyproject.toml`; `sim` keeps `viser==1.1.1`.

- [ ] **Step 1: Write the failing tests** (`tests/test_playground_app.py`, loading `apps/playground.py` with importlib like `tests/test_teleop.py` does)

```python
def test_shutdown_stops_the_session_thread_before_closing_the_arm():
    """shutdown: stop set, thread joined (no timeout for a real arm), GUI stopped, then the arm closed, in that order."""
    # fakes append to a shared list: ["join(None)", "gui.stop", "arm.close"]; stop.is_set() before join


def test_playground_starts_and_stops_with_no_pad_and_no_arm():
    """`apps/playground.py --port 0` in WSL serves the page, prints no traceback, and exits 0 on Ctrl-C."""
    # Popen([sys.executable, "apps/playground.py", "--port", "0"], stdout/stderr PIPE, text);
    # read stdout lines until "playground running: open http://localhost:<port>"; GET -> 200;
    # send SIGINT; wait(timeout=10) == 0; "Traceback" not in stderr;
    # the only stdout lines are the URL line, optionally "no gamepad found: steer with the mouse", and "stopping"


def test_real_arm_needs_a_serial_port():
    """--arm real without --serial is a usage error (exit code 2), before anything is opened."""
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_playground_app.py -q`
Expected: FAIL (`shutdown` missing; `--arm` unknown).

- [ ] **Step 3: Implement the launcher**

- Real mode: `RealArm(args.serial)`; on an `enable()` failure, `close()` and re-raise (as `teleop.make_arm` does). Then `Session(args.policies_dir, controller=..., real_arm=arm)`.
- The main thread waits as today. `finally: shutdown(...)`.
- Update the module docstring: real mode, the pad controls table from the spec, Ctrl-C parks.

- [ ] **Step 4: Add the `viewer` extra and lock**

Run: `uv lock && uv sync --extra sim`
Expected: the lock gains the `viewer` extra; sync succeeds.

- [ ] **Step 5: README "Real arm" section**

- Windows install: `uv sync --extra viewer`.
- Run: `uv run python apps/playground.py --arm real --serial COM5`, then open http://localhost:8080.
- The pad table.
- The Windows test command gains `tests/test_playground_pad.py -k "open_pad"` and keeps `tests/test_imports.py`.
- `teleop.py` stays listed as the fallback with no browser.

- [ ] **Step 6: Full suite**

Run: `uv run pytest -q`
Expected: all PASS (263 before this plan, plus the new tests).

- [ ] **Step 7: Commit**

```bash
git add apps/playground.py pyproject.toml uv.lock README.md tests/test_playground_app.py
git commit -m "feat: playground --arm real --serial, optional gamepad, viewer extra for Windows"
```

- [ ] **Step 8 (human, native Windows, at the arm)**

1. Pull the changes, then run `uv sync --extra viewer`.
2. Run `uv run pytest tests/test_imports.py tests/test_real_arm.py tests/test_teleop.py -k "not teleop_loop and not run_loop"`.
3. Start `uv run python apps/playground.py --arm real --serial COM<n>`.

Check:
- Nothing moves at start.
- The browser arm matches the real one.
- Dragging the gizmo moves the arm.
- A, X, LB/RB, Y and B behave as in the table.
- A trajectory runs.
- Ctrl-C parks the arm and turns torque off.
- With the pad unplugged, it starts with the one message and the mouse still works.
