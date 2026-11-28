# What limits a goal and a command

What stops the arm from being asked to do something it can't, or shouldn't, in the playground
(`apps/playground.py`) and in headless teleop (`apps/teleop.py`).

**In short: the playground does not limit where the goal goes, in the sim or on the real arm.**
This is deliberate, so that controllers can be tested on invalid goals. A goal below the table
or inside the base is chased until the joint limits or the hardware stop the arm.

## Limits on the goal

| limit | playground | teleop.py | where |
|---|---|---|---|
| position workspace: radius 0.10 to 0.38 m, height 0.05 to 0.40 m | **none** | clamped | `WORKSPACE`, `clamp_to_workspace` in `so101ik/gamepad.py` |
| stick pitch within ±90° | with orientation assist on | yes | `integrate` in `so101ik/gamepad.py` |
| stick roll within the wrist-roll joint's range | with orientation assist on | yes | `integrate` |
| pitch / roll set by dragging the gizmo | not limited | (no gizmo) | `so101play/gui.py` |

The workspace is a hand-picked cylindrical shell, not the arm's true reachable set: some points
inside it can't be reached (especially with an orientation weight), and some outside it can.

## Limits on the command (both apps)

| limit | what it does | where |
|---|---|---|
| joint speed | each tick's step is at most `speed` × the maximum joint speed | `step_limit` in `so101ik/controllers.py` |
| joint limits | `q_cmd` is clipped to the ranges in the robot XML | `apply_dq` in `so101ik/controllers.py` |
| calibrated range (real arm) | servo goals are clipped to the LeRobot calibration | `rad_to_ticks` in `so101ik/arm.py` |

## What nothing checks

- Collisions with the table, the base or the arm itself.
- Whether a goal is reachable. An unreachable one leaves the controller pushing toward it.
- Gripper force: closing on an object leaves the servo squeezing, so don't leave it clamped.

On the real arm, start at low speed, move the goal gradually, and keep a way to stop at hand:
Start on the pad or Pause in the panel; Ctrl-C parks the arm and turns torque off. Parking is
itself a straight joint-space move, also without collision checks.

## What the 5-joint arm can't be asked for

The arm has no independent yaw: the base pan has to face the target. A goal is therefore
position plus pitch and roll, both measured relative to the direction from the base to the
target (`so101play/poses.py`). The playground's **Orientation assist** checkbox (Goal panel,
Target mode only) chooses how the target gizmo is treated.

With assist **on** (the default):

- Moving the target gizmo keeps pitch and roll; the gizmo turns to the new heading on release.
- Any yaw you turn into the gizmo is discarded, and snaps out on release.
- The gizmo's rings are attached to the gripper, so the green ring is pure pitch only at zero
  roll (at 90° roll it only yaws, which does nothing).

With assist **off** (raw):

- The gizmo is never rewritten: it keeps its world rotation as it moves, and any yaw stays.
- The target's pitch and roll are read from that rotation at the current position, so they change
  as the target moves around the base, and can jump (e.g. at 90° to the side). Yaw still can't
  reach the arm; the small marker shows what the controller really gets.
- The right stick turns the gizmo about its own pitch and roll axes, with no limits.
- The "level" preset (X on the pad) still rewrites the gizmo to pitch 0, which drops its yaw.
