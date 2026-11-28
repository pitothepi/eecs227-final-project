# Real-arm characterization

Measurements of the real SO-101's servos, compared with the MuJoCo model the policies were trained
in. Written 2026-11-27, for the report's sim-to-real section. Sim results elsewhere in the repo
assume the sim's servo; this page says how far the real one is from it.

## Why

The policies were trained on a simulated servo that covers about half of a command step within
one control tick (33 ms). In simulation, the policies lose most of their accuracy when the arm
answers even one tick later than that, while tuned DLS doesn't (see
`runs/analysis/review-2026-11-26/REVIEW.md`, section 1: at speed 0.3, 66 ms of extra delay took
v24 from 74% to 4.5% held, and DLS from 83% to 82.5%). The calibration app only timed serial
*reads*, so the real command-to-motion delay was unknown.

## Method

`apps/step_response.py --arm real --port COM5 --hz 100` (Windows, native):

- Servo settings as in `so101ik/arm.py` (LeRobot's): P 16, I 0, D 32, acceleration 254.
- Move slowly (3 s) to `HOME_Q`, then for each joint: command +0.1 rad, hold 1.5 s, command back,
  hold 1.5 s, three times.
- Read all joints every 10 ms; the command changes only at the jumps. The "after n ticks" columns
  are read off at n × 33.3 ms after the write, so they compare directly with the 30 Hz sim.
- The same app with `--arm sim` gives the reference (the sim only steps at 30 Hz).
- Positions are the servos' own encoders (1 tick = 1.53 mrad), not an external measurement.

## Results

Medians over the three repeats. "Rests short" = how far short of the command the joint sits at
the end of the hold (negative = past it). Every repeat gave nearly the same numbers.

| joint | dir | first moves (ms) | after 1 / 2 / 3 ticks | half way (ms) | 90% (ms) | overshoot | rests short (mrad) |
|---|---|---|---|---|---|---|---|
| shoulder_pan | + | 59 | 0.00 / 0.07 / 0.37 | 114 | 428 | 0% | 10.2 |
| shoulder_pan | − | 70 | 0.00 / 0.04 / 0.34 | 113 | 266 | 0% | 6.9 |
| shoulder_lift | + | 76 | 0.00 / 0.01 / 0.29 | 124 | 298 | 0% | 2.8 |
| shoulder_lift | − | 59 | 0.00 / 0.07 / 0.36 | 114 | 300 | 0% | 9.7 |
| elbow_flex | + | 69 | 0.00 / 0.11 / 0.55 | 96 | 151 | 5% | −4.5 |
| elbow_flex | − | 69 | 0.00 / 0.05 / 0.26 | 159 | never | 0% | **40.1** |
| wrist_flex | + | 68 | 0.00 / 0.06 / 0.38 | 111 | 188 | 0% | 4.6 |
| wrist_flex | − | 69 | 0.00 / 0.04 / 0.29 | 133 | never | 0% | **23–34** |
| wrist_roll | + | 59 | 0.00 / 0.10 / 0.41 | 111 | 284 | 0% | 4–7 |
| wrist_roll | − | 49 | 0.01 / 0.13 / 0.47 | 104 | 281 | 0% | 5.4 |
| **sim, all joints** | ± | **< 33** | **~0.50 / ~1.27 / ~0.95** | **33** | **~50** | **~27%** | **0** |

Serial timing over the same run: reads took 1.2 ms on average (p95 2.0 ms, max 8.9 ms), with no
failed reads. The 10 ms loop held: p99 13 ms between readings, worst 20 ms. An earlier 30 Hz run
of all joints and a 100 Hz elbow-only run gave the same picture.

## Findings

1. **Dead time of about 65 ms (50–76 ms) on every joint, in both directions.** It doesn't depend
   on load or direction, and the serial link takes ~1 ms, so it's inside the servo. The sim has
   none.
2. **A slower rise with no overshoot.** Half way takes 96–159 ms against 33 ms in the sim. The
   last stretch is a slow crawl: 90% often takes 250–430 ms. The sim's servo overshoots ~27% and
   settles in about 3 ticks.
3. **Joints stop short of the command, by the same amount every time.** Most stop 3–10 mrad
   short (2–7 encoder ticks), including shoulder pan, which carries no gravity load, so a deadband
   or friction is part of it. Against gravity it is much worse: the elbow stops 40 mrad (2.3°)
   short and the wrist flex 23–34 mrad, which is roughly 8 mm and 3 mm at the gripper, beyond the
   5 mm tolerance. The other direction gets within a few mrad.

Altogether the real arm answers about **2–3 ticks later than the sim**, then stops a little short.
That matches the review's 66 ms column, where the policies collapsed and DLS didn't.

## Effect on tracking: DLS square, real vs sim

`apps/trace.py --controller tuned --shape square --period 16` (default scenario: 25 cm square
30 cm in front, pitch free, speed 0.3, 2 laps):

| | RMS position error | median |
|---|---|---|
| sim | 3.0 mm | 2.9 mm |
| real (`results/trace_real_tuned_square.csv`) | 5.7 mm | 5.3 mm |

The real arm doubles DLS's tracking error, but DLS stays stable and smooth. It copes with the
short stops because it keeps adding steps to `q_cmd` until the measured pose matches: on the real
run the elbow's command led its measured angle by 27 mrad on average (78 mrad at most).

## What it means for the comparison

- The policies never saw a delay like this in training, and they correct strongly near the
  target, so on the real arm they are expected to overshoot and hunt around it. DLS should hold.
  That is the sim-to-real finding to test on the arm.
- The fix would be training with the actuator modelled: a random command delay of 0–3 ticks and
  a slower servo (Tan et al. 2018, "Sim-to-Real: Learning Agile Locomotion For Quadruped Robots",
  found latency and actuator modelling necessary). Not done: future work.

## Open questions (not needed for the report)

- Where the deadband comes from: reading the servos' dead-zone registers (addresses 26 and 27 on
  the STS3215, to be checked against Feetech's table) would show whether it's a setting or
  friction.
- Whether the 65 ms is a fixed delay or an acceleration ramp: repeat with `--step 0.05` and
  `--step 0.2`. A fixed delay stays the same; a ramp grows with the step.

## Data

- `results/step_real_100hz.csv`: the run in the table (all joints, 100 Hz).
- `results/step_real_elbow_100hz.csv`: an earlier 100 Hz elbow-only run.
- `results/step_sim_30hz.csv`: the sim reference.
- `results/trace_real_tuned_square.csv` / `.png`: the real DLS square.

Each step CSV has one row per reading: `t_read`, `t_write`, `read_ms`, `q0..q4`, `q_cmd0..q_cmd4`.
`so101ik.step_response.step_metrics` recomputes the numbers.
