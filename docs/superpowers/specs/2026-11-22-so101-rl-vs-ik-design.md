# SO-101: Jacobian IK vs. learned RL policy — design

Date: 2026-11-22 · Deadline: ~2026-12-06 (2 weeks) · Course: EECS 221 final project

## Intent

Compare a classical Jacobian (damped least squares) differential-IK controller against a
PPO policy trained in simulation, both solving the same problem: given the arm's current
joint state and a desired gripper pose, output a joint-space step Δq. Deploy both to a real
LeRobot SO-101.

This is a learning exercise and a starter for later research. The deliverable is a **small
report** plus a working demo. IK is expected to win on precision and that is an acceptable
result. Keep the repo small, clean and simple.

## Goals

1. One task definition and one controller interface shared by both controllers.
2. 5D pose targets: **x, y, z, pitch, roll** (yaw is not independently controllable on this
   arm — it is set by the base pan / target position).
3. Per-axis orientation **weights** as part of the goal, so a single controller handles
   position-only, "keep it roughly level" and full 5D targets, and we can watch position vs.
   orientation "fight it out" when a target is infeasible. Orientation is in from day 1.
4. Evaluation in sim (reach benchmark + traced shapes) and on the real arm (traced shapes).
5. Gamepad teleop on the real arm, able to switch between controllers live.
6. A runtime that needs no MuJoCo or torch, so it runs natively on Windows 11 ARM.

## Non-goals

- Latency/jitter study (future work). Serial jitter is not modelled beyond mild noise.
- Gripper open/close control (gripper joint held fixed).
- Training on hardware, vision, ROS, MoveIt.
- Visualization beyond MuJoCo's built-in passive viewer.

## Anti-goals

- A framework. No IPC, no plugin systems, no config-file sprawl. Small classes, small apps.
- Reward-engineering rabbit holes chasing millimetre precision (PolicyIK spent ~1.3B
  transitions on that). Target is ~5 mm / ~5°.

## Constraints

- Hardware: Windows 11 on ARM, NVIDIA RTX Spark N1X, 18 cores / ~9 GB RAM visible in WSL2.
- Training + sim run in **WSL2 (Linux aarch64)**. MuJoCo has no `win_arm64` wheel
  (checked: `mujoco-core` 4.0.1), so sim cannot run natively on Windows.
- Runtime (real arm + gamepad) must work in both WSL2 and native Windows ARM. Its deps:
  `numpy`, `pyserial`, `feetech-servo-sdk`, `pygame-ce` — all have win_arm64 wheels or are
  pure Python (checked).
- Training on CPU (small MLP; SB3 PPO is sim-bound, not GPU-bound).
- Python 3.12 via `uv`.

## Approaches considered

| Approach | Trade-off | Verdict |
|---|---|---|
| **Pure Python** (MuJoCo + Gymnasium + SB3, bespoke runtime) | Little plumbing; training talks to sim directly; same code runs sim and real | **Chosen** |
| ROS 2 + MoveIt (already working) | Easier "deploy", but adds launch/build overhead, a second robot description, and doesn't help training or a hand-written Jacobian controller | Rejected |
| Isaac Lab / MuJoCo Playground (GPU-parallel) | Massive throughput we don't need; shaky support on ARM + WSL2; steep learning curve | Rejected |

## Design

### Robot model
Vendor `Simulation/SO101/so101_new_calib.xml` + meshes from TheRobotStudio/SO-ARM100 into
`assets/so101/`. Joints: `shoulder_pan` (vertical axis), `shoulder_lift`, `elbow_flex`,
`wrist_flex` (parallel pitch axes), `wrist_roll` (about the tool axis), `gripper` (fixed).
End-effector = site `gripperframe`.

### Task space and pose error
Target = (p ∈ R³, pitch, roll) plus weights (w_pitch, w_roll) ∈ [0, 1]².

Orientation is measured in a **heading frame**: world frame rotated about z by the pan
angle. Pitch = elevation of the tool approach axis; roll = rotation about the tool axis
relative to the heading frame's side axis. With parallel pitch axes this equals
(lift + elbow + wrist_flex + const, wrist_roll + const) and has no singularity at
"pointing straight down". Builder must verify this numerically against MuJoCo.

Error e = [p* − p; wrap(pitch* − pitch); wrap(roll* − roll)] ∈ R⁵, weighted by
W = diag(1, 1, 1, w_pitch, w_roll).

### Kinematics (`kinematics.py`, numpy only)
Forward kinematics from the MJCF chain (fixed transforms + joint rotations), the 5×5 task
Jacobian (analytic or finite-difference — builder's call), and the pose error above.
Tested against MuJoCo (`mj_kinematics`, `mj_jacSite`) over random configurations. This is
the single source of truth for both controllers, the env, and the runtime.

### Controller interface (`controllers.py`)
```python
class Controller(Protocol):
    def step(self, q, q_cmd, target: Target) -> np.ndarray: ...  # returns Δq (5,)
```
Each tick (30 Hz): `q_cmd ← clip(q_cmd + Δq, joint limits)`, send `q_cmd` to servos.
Both controllers share the same max step |Δq_i| ≤ Δq_max (≈0.03 rad/tick; tune).

- **DLSController**: Δq = argmin ‖W(J Δq − k e)‖² + λ²‖Δq‖², i.e.
  Δq = (JᵀW²J + λ²I)⁻¹ JᵀW² k e, then clipped. Gain k and damping λ tuned by a small sweep
  in sim. (Optional variant if time: strict null-space priority, position first.)
- **PolicyController**: numpy forward pass of the exported MLP (weights + observation
  normalization stats in an `.npz`). No torch at runtime.

### RL environment (`env.py`, Gymnasium, sim only)
- Physics in MuJoCo with the model's STS3215 position actuators; control at 30 Hz with
  physics substeps.
- **Observation**: q, q_cmd − q (command/state gap, per PolicyIK), e (5D error in heading
  frame), weights (w_pitch, w_roll), previous action. Normalized by SB3 `VecNormalize`.
- **Action**: a ∈ [−1, 1]⁵, Δq = Δq_max · a, applied to q_cmd (not to measured q — PolicyIK
  ablation: anchoring on measured joints cut success 93% → 31%).
- **Reward**: −‖e_p‖/σ_p − w_pitch·|e_pitch|/σ_θ − w_roll·|e_roll|/σ_θ − λ_a‖a‖² + bonus
  when within tolerance. The action penalty keeps the arm still in unconstrained
  (null-space) directions when weights are zero.
- **Goals**: sampled as FK of random joint configs (guaranteed reachable). With some
  probability, take position from one config and orientation from another to create
  infeasible targets for the trade-off behaviour. Weights sampled per goal from a mix of
  {0, small, 1}. Goals re-sampled every ~3 s within a ~10 s episode, no arm reset (per
  PolicyIK).
- Small uniform noise on observed joint positions for robustness.

### Training (`apps/train.py`)
SB3 PPO, `SubprocVecEnv` with ~16 envs, MLP 2×256, CPU. Expected budget a few to ~20M
steps (tens of minutes). TensorBoard logging. `apps/export_policy.py` writes the `.npz`;
a test asserts numpy and torch outputs match.

### Arms (`arm.py`, `sim.py`)
```python
class Arm(Protocol):
    def read_q(self) -> np.ndarray: ...
    def write_q_cmd(self, q_cmd: np.ndarray) -> None: ...
```
- **SimArm** (`sim.py`, imports mujoco): wraps the same model, optional passive viewer
  showing the target as a marker.
- **RealArm** (`arm.py`, no mujoco): Feetech sync read/write via `feetech-servo-sdk` +
  `pyserial`. Converts raw ticks ↔ sim radians using the existing LeRobot calibration JSON
  (LeRobot is not a runtime dependency). Conversion verified by putting the real arm in a
  few known poses and comparing with the sim model.

### Apps
- `apps/eval_reach.py` — sim benchmark on a fixed, held-out set of start/target pairs
  (feasible and infeasible, varying weights), both controllers.
- `apps/trace.py` — follow a shape (circle, square; fixed or varying orientation) with
  either controller, sim or real; logs CSV.
- `apps/teleop.py` — gamepad (pygame-ce) → integrates a 5D setpoint (sticks: xyz,
  triggers/bumpers: pitch/roll); buttons toggle controller (IK ↔ RL) and weight presets
  (position-only / level / full). Runs on real arm or sim.

### Evaluation / report metrics
- Reach: success rate at 5 mm / 5°, median final position and orientation error,
  time-to-reach, joint path length, "reached vs. held" (stays within tolerance for the final
  second).
- Infeasible targets: final weighted error; how each controller trades position vs.
  orientation as weights vary.
- Traces: RMS tracking error vs. time, sim and real; smoothness (Δq jerk).
- Per-step compute time.

### Repo layout
```
pyproject.toml        # base deps = runtime; extra [sim] = mujoco, gymnasium, sb3, torch
assets/so101/         # vendored MJCF + meshes
so101ik/  kinematics.py controllers.py arm.py sim.py env.py gamepad.py trajectories.py
apps/     train.py export_policy.py eval_reach.py trace.py teleop.py
tests/    test_kinematics.py test_controllers.py test_export.py
policies/ # exported .npz checkpoints
report/
```

### Schedule (rough)
| Days | Work |
|---|---|
| 1–2 | Vendor model, numpy kinematics + tests, DLS reaching in sim, RealArm reading joints + calibration check |
| 3–6 | Env + PPO training iterations (5D + weights from the start) |
| 7–9 | trace + teleop apps, real-arm runs, Windows runtime check |
| 10–12 | Evaluation runs, plots, report |
| 13–14 | Buffer |

Cut order if behind: null-space-priority DLS variant → Windows-native run (use WSL) →
infeasible-target study → teleop.

## Left to the builder
Exact reward scales (σ_p, σ_θ, λ_a), Δq_max, DLS k/λ, PPO hyperparameters beyond the
above, gamepad button mapping, analytic vs. finite-difference Jacobian, plot styling.
