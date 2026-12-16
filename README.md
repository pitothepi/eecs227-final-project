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

## Real arm

The real-arm code (`so101ik/arm.py`, `so101ik/gamepad.py`, the controllers) needs numpy,
pyserial, feetech-servo-sdk and pygame-ce only, so it runs in WSL2 and on native Windows ARM.
The arm's LeRobot calibration is read from
`~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json`
(override with `--calib`).

### From WSL2 (with the sim mirror)

Pass the USB adapter through with [usbipd-win](https://github.com/dorssel/usbipd-win), from an
admin PowerShell:

```powershell
usbipd list
usbipd bind --busid <X-Y>
usbipd attach --wsl --busid <X-Y>
```

Then in WSL (`ls /dev/ttyACM*` should show the port; `sudo chmod 666 /dev/ttyACM0` if access is
denied):

```bash
uv run python apps/check_calibration.py --port /dev/ttyACM0       # first: torque off, mirror
uv run python apps/trace.py --arm real --port /dev/ttyACM0 --controller tuned --period 16 --viewer
uv run python apps/teleop.py --arm real --port /dev/ttyACM0 --viewer
```

### Native Windows: the browser playground on the real arm

The playground draws the arm without MuJoCo, so it runs natively on Windows ARM, with a
gamepad if one is connected. Release the adapter from WSL first (`usbipd detach --busid <X-Y>`)
so it shows up as a COM port (Device Manager → Ports).

```powershell
uv sync                     # the runtime, viser and matplotlib; no MuJoCo or torch
uv run pytest tests/test_imports.py tests/test_real_arm.py tests/test_teleop.py -k "not teleop_loop and not run_loop"
uv run pytest tests/test_playground_pad.py -k open_pad
uv run python apps/playground.py --arm real --serial COM5
```

Open http://localhost:8080. The arm starts **paused**, holding still: press Resume (or Start on
the pad) to let it move. One arm only, no "Reset to rest", speed starts at 0.3. Targets are **not**
limited to a workspace (only joint limits apply), so a goal below the table or inside the base
will drive the arm into it. Ctrl-C in the terminal parks the arm where it started and
turns torque off.

| pad | Target mode | Trajectory mode |
|---|---|---|
| left stick, triggers | move the target: with orientation assist on, stick up/down = out/in from the base and left/right = swing around it; off, along x/y | move the path centre |
| right stick (up = tip up) | pitch / roll of the target | pitch / roll of the path |
| A | next controller: naive → tuned → fitted → `--pad-policies` | same |
| X | next preset: position → level → full | same |
| LB / RB | speed −/+ 0.1 | same |
| Y | switch to Trajectory | switch to Target |
| B | open / close the gripper (also a panel button; ignored while paused) | same |
| Start | pause / resume | same |

The headless fallback (no browser) is still there: `uv run python apps/teleop.py --arm real
--port COM5` (B parks and exits). `--viewer` on `trace.py` / `teleop.py` needs MuJoCo, so it is
WSL-only. (The skipped tests run the simulator.)

### The real-arm evaluation (random pose to random pose)

Every controller moves between the same 20 pairs of random poses (position, pitch and roll all
count in full), in both directions, taking turns; a script puts the arm at each start pose (`so101ik/pairs.py` explains the design). On
native Windows:

```powershell
uv run python apps/eval_pairs.py --port COM7 --speed 0.3 --pairs 1 --out results/pairs_trial2 # ~2 min
uv run python apps/eval_pairs.py --port COM7 --speed 1.0                                      # ~40 min
uv run python apps/eval_pairs.py --port COM7 --speed 0.3                                      # ~40 min
uv run python apps/summarize_pairs.py results/pairs_real_s1 results/pairs_sim_s1              # tables
uv run python apps/eval_square.py --port COM7 --speed 1.0                                     # ~4 min
uv run python apps/eval_square.py --plot results/square_real_s1 results/square_sim_s1         # figure
```

`apps/eval_square.py` traces a square with every controller and draws them side by side.
Both save the whole motion of every run (joints, commands, gripper pose and target, motor current
or torque, 30 times a second): `so101ik/ticks.py` says how to load it. `results/pairs_coverage.png` shows the pairs,
and [docs/sim-results.md](docs/sim-results.md) has all the final sim numbers.

SPACE stops the arm at any moment; then SPACE or R redoes the leg, S skips it, F counts it as a
failure, Q saves and stops. The same command carries on where it stopped. Add `--arm sim` (no
port) in WSL for the same legs in the simulator.

### Order of the first real-arm session

1. `check_calibration.py`: with torque off, move each joint by hand and fix `sign` / `offset`
   in `so101ik/real_mapping.json` until the sim mirror matches.
2. `trace.py --arm real` with `--controller tuned` at the default (slow) speed, then the
   policy.
3. `teleop.py`, or the playground on native Windows (above) to see the arm in the browser.
