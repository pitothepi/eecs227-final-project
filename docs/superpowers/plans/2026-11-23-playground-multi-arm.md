# Playground multi-arm comparison Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the playground run up to 4 arms, each with its own controller, all chasing the same goal, drawn overlaid.

**Architecture:** Per-arm state moves from `Session` into a `Rig` (SimArm, `q_cmd`, controller, trail, flip/speed history). `Session` keeps the shared goal, clock, pause and lock, and a list of rigs. Each rig is identified by its **slot** (0–3), which is also its colour; slot 0 is the first arm and can't be removed. The GUI keeps one view per slot (meshes, trail, panel box) and draws whatever slots the frame contains.

**Tech Stack:** Python 3.12, MuJoCo, viser 1.1.1, pytest.

**Spec:** `docs/superpowers/specs/2026-11-23-playground-design.md` (Addendum section).

## Global Constraints

- CLAUDE.md code style: module docstrings, Google-style docstrings with shapes/units, why-comments, UPPER_CASE tunables with comments, two blank lines between functions and methods, functions under ~40 lines, one-line docstring per test.
- `so101ik` runtime modules unchanged (only `so101play/` and its tests change).
- Up to 4 arms (`MAX_ARMS = 4`). Arm 1 (slot 0) can't be removed.
- Added arms: tint orange (255, 140, 0), purple (160, 80, 220), teal (0, 170, 170) for slots 1–3, opacity 0.45; arm 1 keeps MuJoCo colours and the existing blue trail.
- Flips/s is per joint: total reversals / 5 / s.

## Review Focus

1. Removing an arm while the sim thread is drawing: no crash; `draw()` skips slots it has no view for, and views whose slot is missing from the frame.
2. Adding an arm with a policy that can't load: no arm is added, the message says why, the other arms are untouched.
3. Adding an arm while paused: it appears at rest and doesn't move until resumed.
4. Switching an added arm to a broken policy: only that arm's dropdown snaps back.
5. "Rescan policies folder" refreshes every arm's dropdown, keeping each one's current choice.

---

### Task 1: Rig and multi-rig Session

**Files:**
- Modify: `so101play/session.py`
- Test: `tests/test_playground_session.py` (update existing tests to the new API; add new ones)

**Interfaces:**
- Produces:
  - `MAX_ARMS = 4`
  - `class Rig` with attributes `slot: int`, `controller_name: str`, `controller`, `arm: SimArm`, `kin`, `q_cmd: np.ndarray (5,)`, `trail: deque`; methods `reset_to_rest()`, `step(target: Target) -> None`, `status(target: Target) -> RigStatus`.
  - `@dataclass RigStatus`: `slot, controller, pos_err_mm, pitch_err_deg, roll_err_deg, joint_speed_deg_s, flips_per_s` (per joint).
  - `@dataclass Status`: `paused: bool, tick_hz: float, rigs: list[RigStatus]`.
  - `@dataclass ArmFrame`: `slot, geom_positions (N,3), geom_wxyzs (N,4), trail (M,3)`; `@dataclass Frame`: `target: Target, arms: list[ArmFrame]`.
  - `Session(policies_dir, controller="tuned")` with `rigs: list[Rig]` (slot order), `add_rig(choice: str) -> int` (lowest free slot; raises `ValueError` when full, and `ValueError`/`FileNotFoundError` from `build_controller` without adding), `remove_rig(slot: int) -> None` (`ValueError` for slot 0 or unknown slot), `rig(slot) -> Rig`, `set_controller(slot: int, choice: str)`, plus the existing `set_target_fn`, `set_target`, `set_paused`, `reset_to_rest` (all rigs), `tick` (target computed once, every rig stepped), `status() -> Status`, `frame(geom_ids) -> Frame`.

- [ ] **Step 1: Update existing tests to the new API and write the new failing tests**

Existing tests swap `session.arm/q_cmd/controller/controller_name/trail` for `session.rigs[0].…`, `set_controller(choice)` for `set_controller(0, choice)`, `status().pos_err_mm` for `status().rigs[0].pos_err_mm`. New tests:

```python
def test_every_rig_gets_the_same_target():
    """All arms are stepped against one target per tick."""
    # session with "tuned" + add_rig("naive"); hold a reachable target; tick 60x;
    # both rigs' pos_err_mm < 5 and frame().target is the target.

def test_adding_and_removing_leaves_other_arms_alone():
    """add_rig / remove_rig don't touch other rigs' q_cmd or joints."""
    # tick toward a target; snapshot rigs[0].q_cmd and read_q(); add_rig("tuned"),
    # remove_rig(1); rigs[0] q_cmd and q unchanged (np.array_equal).

def test_new_arm_starts_at_rest():
    """A newly added arm starts at REST_Q even if the others have moved."""

def test_reset_and_pause_cover_all_arms():
    """reset_to_rest returns every rig to REST_Q; while paused no rig moves."""

def test_arm_limit_and_first_arm_is_permanent():
    """A 5th arm raises ValueError; remove_rig(0) raises ValueError."""

def test_slots_are_reused_lowest_first():
    """After removing slot 1 of slots {0,1,2}, the next add gets slot 1."""

def test_bad_policy_adds_no_arm(tiny_policy_dir):
    """add_rig with a missing policy raises and leaves len(rigs) unchanged."""

def test_switching_one_arm_leaves_the_other():
    """set_controller(1, ...) changes only rig 1's controller_name."""

def test_flips_are_per_joint():
    """One joint reversing every tick reads ~30 flips/s, not 30 x joints."""
    # drive Rig bookkeeping directly with dq = +-1e-2 on joint 0 only (alternating),
    # and +1e-2 constant on the other 4 → flips_per_s ≈ CONTROL_HZ / 5 * 1 ... see note
```

Note for the last test: with one joint flipping every tick, total reversals = 30/s, so per-joint flips = 30 / 5 = 6/s. Assert `abs(flips_per_s - 6) < 1`. (Expose the bookkeeping as `Rig.record_step(dq: np.ndarray) -> None`, called by `Rig.step`, so the test can feed dq directly.)

- [ ] **Step 2: Run to verify the new tests fail**

Run: `uv run pytest tests/test_playground_session.py -q`
Expected: FAIL (AttributeError: no `rigs` / `add_rig`).

- [ ] **Step 3: Implement `Rig`, the new dataclasses and the multi-rig `Session` in `so101play/session.py`**

`Rig.__init__(slot, choice, policies_dir)` builds its own `SimArm(q0=REST_Q)` and controller (via `build_controller`, so a bad policy raises before anything is added). `Session.add_rig` builds the Rig outside the lock (loading is slow), then inserts it under the lock, keeping `rigs` sorted by slot. Tick-rate tracking stays on `Session`. Update the module docstring (now several arms) and `apps/playground.py` only if it touches changed names.

- [ ] **Step 4: Run the session tests**

Run: `uv run pytest tests/test_playground_session.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add so101play/session.py tests/test_playground_session.py
git commit -m "feat(playground): Session runs several arms (Rig per arm, shared goal); per-joint flips"
```

### Task 2: GUI for several arms

**Files:**
- Modify: `so101play/gui.py`
- Test: `tests/test_playground_gui.py` (update existing; add new)

**Interfaces:**
- Consumes: Task 1's `Session.rigs/add_rig/remove_rig/set_controller(slot, …)/status()/frame()`, `MAX_ARMS`, `Frame.arms`, `ArmFrame.slot`.
- Produces: `ARM_TINTS: tuple` (slot 0 = None, then the 3 tints), `ADDED_ARM_OPACITY = 0.45`; `PlaygroundGui.add_arm() -> None` (adds with arm 1's current choice), `PlaygroundGui.remove_arm(slot: int) -> None`; `PlaygroundGui.arm_dropdowns: dict[int, dropdown handle]`.

- [ ] **Step 1: Write the failing GUI tests**

```python
def test_add_and_remove_an_arm(gui):
    """Add arm creates a second rig, its meshes and dropdown; ✕ removes all of them."""
    # gui.add_arm(); assert len(gui.session.rigs) == 2 and 1 in gui.arm_dropdowns;
    # gui.draw() runs; gui.remove_arm(1); len(rigs) == 1, 1 not in arm_dropdowns; gui.draw() runs.

def test_add_arm_button_disabled_at_limit(gui):
    """After MAX_ARMS arms the Add arm button is disabled; removing one re-enables it."""

def test_readout_has_a_row_per_arm(gui):
    """readout_markdown lists every arm's controller name."""

def test_draw_survives_arm_removed_mid_frame(gui):
    """draw() with a frame that still includes a just-removed slot doesn't raise."""
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/test_playground_gui.py -q`
Expected: FAIL (no `add_arm`).

- [ ] **Step 3: Implement in `so101play/gui.py`**

Group each arm's scene handles (meshes under `/arm{slot}/…`, trail `/trail{slot}`) and panel handles (folder "Arm {slot+1}", dropdown, message, red ✕ button with `icon=viser.Icon.X`, `color="red"`) in a small `ArmView` dataclass, kept in `self._views: dict[int, ArmView]`. Arm 1's box is the existing "Controller" folder (dropdown, rescan button, message, then the **Add arm** button); added arms' folders follow it, using `order` so they stay under arm 1 and above Simulation. Tinted meshes: `add_mesh_simple(..., color=tint, opacity=ADDED_ARM_OPACITY)`. `remove_arm` removes the session rig first, then the view's handles (`handle.remove()`). `draw()` iterates the frame's arms and skips any slot not in `self._views` (and copies `self._views` before iterating). Readout: one markdown table, columns arm / controller / pos mm / pitch deg / roll deg / flips/s, plus the shared "running, N / 30 Hz" line. Rescan updates every dropdown.

- [ ] **Step 4: Run the GUI tests, then the full suite**

Run: `uv run pytest tests/test_playground_gui.py -q` → all pass.
Check `MemAvailable` > 3 GB, then `uv run pytest -q` → all pass.

- [ ] **Step 5: Launch check and commit**

Run `uv run python apps/playground.py --port 8091` in the background, `curl -s -o /dev/null -w "%{http_code}" localhost:8091` → `200`, stop it.

```bash
git add so101play/gui.py tests/test_playground_gui.py
git commit -m "feat(playground): add/remove arms, tinted overlays, per-arm readout"
```
