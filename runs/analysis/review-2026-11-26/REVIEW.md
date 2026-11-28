# Review of the training experiments, 2026-11-26

A fresh pass over the training log, the code, the TensorBoard data, the saved policies and the
PolicyIK paper, plus new simulator measurements. No tracked file was changed; the scripts and
CSVs are in this folder (see "Reproduce").

- **Held** = within 5 mm / 5° for the whole last second.
- **Committed set** = the 500 problems in `benchmarks/reach_v1.npz`.
- **Held-out set** = 500 new problems (`heldout_v2.npz`, seed 20261126) that no decision has used.

## Bottom line

1. **The real arm is the biggest risk.** The policies lose much of their accuracy with one
   control tick (33 ms) of command delay; tuned DLS does not.
2. **A simple hand-off beats everything so far:** policy for 2 s, then DLS. No training needed.
3. **There is a bug in the roll error** that handicaps the DLS baseline from random starts.
4. **Several conclusions rest on noise.** Averaging the last few checkpoints gains points for free.

Held-out set, home start, full speed:

| controller | held % | held %, 33 ms command delay | behind base held (of 65) |
|---|---|---|---|
| tuned DLS | 83.0 | 83.4 | 32 |
| v24 final (the teleop default) | 72.0 | 52.2 | 24 |
| v22_const final | 68.8 | 27.4 | 46 |
| v24, last 20 checkpoints averaged | 75.2 | 55.4 | 32 |
| v22_const, last 10 averaged ("v22 avg10") | 76.2 | 42.4 | 49 |
| v22 avg10 + smaller steps near the target | 76.0 | 67.0 | 51 |
| **v22 avg10 for 2 s, then DLS** | **90.0** | **87.4** | **56** |

## 1. Delay and sensor noise

At speed 0.3 (the default on the real arm), held-out set, 200 problems, held %:

| controller | no disturbance | 17 ms delay | 33 ms delay | 66 ms delay | joint noise ±0.005 rad |
|---|---|---|---|---|---|
| tuned DLS | 83.0 | 83.0 | 83.0 | 82.5 | 83.0 |
| v24 | 74.0 | 71.5 | **34.0** | **4.5** | **31.5** |
| v24 + smaller near-target steps | 69.0 | 68.0 | 65.5 | 61.5 | 70.5 |
| v22 avg10, 2 s, then DLS | 88.5 | 88.5 | 89.5 | 88.5 | 88.0 |

At full speed, v22 avg10 already slips at 8 ms: 77.5 (none), 71.5 (8 ms), 70.0 (17), 62.0 (25),
40.0 (33), 9.0 (66).

**Why.** Loop gain = the fraction of the position error a controller corrects in one tick. Close
to the target (5 mm offsets) tuned DLS has 0.47. The policies' largest gain has a median of
0.55–1.06 and a 90th percentile of 1.0–1.8. A loop that adds up its own steps, with a delay of
d ticks, is only stable below a gain of about 1.0, 0.62, 0.45 for d = 1, 2, 3. That predicts DLS
survives 2 ticks and fails at 3, which is what happened (89% held at 2 ticks, 0% at 3). Training
had no delay, so nothing pushed the policies' gain down.

Things that matter much less (at most 6 points): servo stiffness ÷10, joint friction ×10, a
100 g payload, 200 ms stale reads, 200 ms loop stalls, a 20 Hz loop.

The real arm's delay is unknown: the calibration app times serial reads, not command-to-motion.

**What to do**
- Measure command-to-motion delay with a step response before running a policy on the arm, and
  compare with the sim (a 0.1 rad step gets ~50% of the way in one tick).
- On the arm, run DLS or the hand-off.
- If running a pure policy, shrink its steps near the target: multiply `dq` by a factor that goes
  from 0.2 (under 3 mm and 2°) to 1 (over 30 mm or 15°). This is PolicyIK's error-dependent gain
  applied only at deployment (`ErrorGain` in `robust.py`). I picked the constants, untuned.
- Add a command-lead limit, e.g. keep `q_cmd` within 0.25 rad of `q`. Today nothing stops `q_cmd`
  winding to a joint limit if the arm is blocked. In nominal sim runs the policies never exceed
  0.21 rad (DLS once reached 0.34). PolicyIK uses 0.25 rad on hardware.
- Keep `CONTROL_HZ = 30`. The plan suggests 50 if serial allows, but that changes the trained
  policies' step size and dynamics.
- If there is time for one more run: random command delay (0–2 ticks) and sensor noise per
  episode, fine-tuned from an existing policy.
  [Tan et al. 2018](https://arxiv.org/abs/1804.10332) found latency and actuator modelling
  necessary for transfer.

## 2. Hand-off: policy to get there, DLS to finish

They fail on different targets. From home, DLS holds 98% of reachable targets in front of the
base but about half behind it, where it gets pinned at joint limits. The policies get behind, but
are less precise in front. Running one then the other keeps both strengths (held-out: 98.3% in
front, 56 of 65 behind).

| held % | tuned DLS | hand-off at 2 s |
|---|---|---|
| committed, home (rule chosen here; v22_const final) | 86.2 | 91.4 |
| held-out, home (v22 avg10) | 83.0 | 90.0 |
| held-out, home, speed 0.3 (v22_const final) | 82.8 | 90.0 |
| held-out, random start (v22 avg10) | 68.2 | 82.2 |
| held-out, random start, both with the roll fix | 73.8 | 88.6 |

Caveats: 2 s was the best of 8 rules on the committed set, then confirmed on held-out. Switching
on distance (under 5 cm) does about as well (91.2 committed, 89.8 held-out at speed 0.3). Only
fixed targets were tested; teleop or tracing needs a rule that can switch back. In the report,
say the policy "beats local differential IK" behind the base: a global IK solver with restarts
would probably escape those traps too (not tested).

## 3. Roll error wraps the wrong way

`Kinematics.pose_error` wraps the roll error to (−180°, 180°]. Roll is exactly
`2.79° − wrist_roll`, and the wrist travels from −157° to +163°. When the target needs more than
180° of wrist travel, the error points the other way and the wrist drives into its limit.

It affects 36 / 500 committed and 37 / 500 held-out random-start problems, an estimated 13% of
training reaches, and no home-start problem.

| random start, held % | DLS | DLS with roll fix |
|---|---|---|
| committed | 69.6 | 75.0 |
| held-out | 68.2 | 73.8 |

On the affected held-out targets DLS goes from **0 / 37 to 28 / 37**; other targets don't change.
The policies partly learned around it (v24 avg20 holds 15 / 37). With the fix, DLS beats v24
avg20 from random starts (73.8 vs 71.6); without it the order flips.

The fix (tested as `RollFixedKinematics` in `robust.py`):

```python
# roll = ROLL_CONST - wrist_roll, so measure the error the way the wrist can actually turn.
goal = ROLL_CONST - target.roll                    # wrist angle that gives the target roll
options = goal + 2 * np.pi * np.arange(-2, 3)      # the same angle, whole turns apart
outside = np.maximum(q_lo[4] - options, 0) + np.maximum(options - q_hi[4], 0)
e[4] = q[4] - options[np.argmin(outside)]          # the one inside the joint range
```

Apply it to DLS first. The policies were trained on the wrapped error, so re-score them before
changing the shared function.

Pitch has a related ambiguity (its range spans ±292°): 17 / 500 committed home problems, of which
DLS holds 24% against 88% of the others. I found no one-line fix.

## 4. Evaluation noise

- **Checkpoints 2M steps apart differ a lot.** `v22_const`, held-out, 410M → 420M: 72.0, 74.0,
  72.6, 74.0, 73.6, 66.8. The policy chosen for the arm (the final one, one update later, 68.8)
  is near the bottom. The decision rules used 5-point bars.
- **Averaging the last checkpoints' weights helps**, as PolicyIK does. v24: 72.0 → 75.2
  (+3.2 ± 2.2). v22_const: 68.8 → 76.2 (+7.4 ± 3.4). Paired, 95%. The averaged files are in
  `ckpts/`; `avg_ckpts.py` rebuilds them.
- **The voxel verdict changes.** v22_const's weakness in front (75.6 vs v24's 87.4) mostly goes
  away once averaged (85.3 vs 89.1). Averaged voxel policies tie v24 on held-out (76.2 and 75.0
  vs 75.2), trail by about 3 on the committed set, and are far better behind the base.
- **Every choice was made on the same 500 problems.** The new set is somewhat harder (DLS goes
  86.2 → 83.0), but several chosen policies drop further: v24 78.6 → 72.0, v21 76.2 → 71.4,
  v22_ent @ 380M 76.6 → 72.8. v24's lead over v21 disappears.
- **The behind-base sweep is much noisier than it looks:** 510 trials but only 51 targets.
  Resampling targets gives a standard deviation of 21–29, against a bar of 16. Example: v24 vs
  its own 100M checkpoint is +11, 95% interval −26 to +51.

For the report: use held-out numbers, averaged checkpoints and paired differences. I chose among
about a dozen candidates on the held-out set, so treat gaps under ~4 points between averaged
policies as ties.

## 5. Only if you train again

- **Exploration noise is redrawn only once per rollout** (SB3 default `sde_sample_freq = -1`), so
  each environment explores in one fixed direction for 4.3 s. The
  [SB3 zoo PPO configs](https://raw.githubusercontent.com/DLR-RM/rl-baselines3-zoo/master/hyperparams/ppo.yml)
  that set it use 4, and the [gSDE paper](https://arxiv.org/abs/2005.05719) calls the setting
  crucial for PPO. Try 8–16.
- **The KL stop now allows about one pass per update** (v22_const: 1.03 epochs; 2.7–3.1 of 40
  gradient steps). Roughly a quarter of each rollout is never used and the critic gets about 3
  steps. The log's "no data is wasted" no longer holds. [PolicyIK](https://arxiv.org/abs/2611.05372)
  adapts the learning rate and always runs every pass.
- **Collapse (hypothesis):** in both `_xl` runs the gain PPO measures on its own batch grew about
  3× as the rate fell (`policy_gradient_loss` −0.009 → −0.030). That is what fitting one batch
  harder looks like, so I would not rule out "too many passes".
- **`train/std` is not the action noise.** The real raw-action std is 0.08–0.12, about 11× larger.
  Don't quote `train/std` as the noise level.
- **`--resume` ignores `--seed`:** SB3 reseeds the environments from the saved model's seed.
- Resumed runs used 16 workers × 16 envs (`train.py` defaults), not 8 × 32. Same rollout size.

## Checked and fine

- My harness reproduces the logged benchmark numbers exactly.
- The model's base has no collision geometry, so the sim would let the arm pass through it. It
  doesn't matter in practice: apart from the pan joint's own parts, none of 40,000 sampled poses
  or 500 committed goals overlaps it, and only one DLS problem touched it during a rollout.
- Floor and self contacts are rare (about 5% of episodes at most), and on the home-start
  benchmark no episode was held while in contact.
- Observation building, normalization, zero-error subtraction, the action curve and time-limit
  bootstrapping agree between training and deployment.
- Shape tracing: DLS is best on all three shapes (4–13 mm RMS). The policies' square and circle
  errors roughly double with 33 ms of delay at full speed.

## Limits of this review

Simulation only. Delay is modelled as a pure transport delay. Almost every training comparison is
still one seed. Nothing was retrained.

## Reproduce

From the repo root:

```bash
R=$PWD; D=$R/runs/analysis/review-2026-11-26
OPENBLAS_NUM_THREADS=1 .venv/bin/python $D/robust.py $R $D out.csv --bench $D/heldout_v2.npz \
  --controllers dls,v24,h2s:file:v22_const_avg10 --conditions nominal,cmd1 --workers 8
```

| script | what it measures |
|---|---|
| `robust.py` | benchmark with contacts, delay, noise, servo changes, hand-off and gain wrappers |
| `hybrid.py` | hand-off rules |
| `wrap_trap.py` | targets where the wrapped angle error misleads |
| `loop_gain.py` | near-target loop gain |
| `poses_in_base.py`, `basecol.py` | base overlap |
| `sde_std.py` | real action noise under gSDE |
| `trace_check.py` | shape tracking with and without delay |
| `avg_ckpts.py` | checkpoint averaging |
| `dump_tb.py`, `tb_table.py` | TensorBoard tables |

Raw results are in `res/`. `robust.py` writes throwaway `model_basecol_*` folders into `$D`.
