# so101ik: Jacobian IK vs. a learned RL policy on the SO-101

Two interchangeable controllers solve the same problem: given the arm's joint state and a
5D target (x, y, z, pitch, roll, plus how much pitch and roll matter), output a small joint step Δq.

- **DLS**: classical damped-least-squares differential IK.
- **Policy**: a small neural network trained with PPO in MuJoCo.

Both run in simulation and on a real LeRobot SO-101.

## Install

```bash
# WSL2 / Linux: everything (simulation + training)
uv sync --extra sim
uv run pytest -q
```

Native Windows (runtime only: real arm + gamepad) is covered later in this README.

## Layout

```
so101ik/   the package (start with kinematics.py, then controllers.py)
apps/      small runnable scripts (train, evaluate, trace shapes, teleop)
assets/    vendored SO-101 MuJoCo model (see assets/so101/SOURCE.md)
tests/     pytest suite
docs/      design spec and implementation plan
```
