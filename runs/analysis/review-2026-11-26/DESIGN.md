# Review of the policy design, 2026-11-26

Observation, action, reward, environment and training choices, with measurements on the saved
policies. Nothing was retrained and no tracked file was changed. Scripts are in this folder.

## Verdict

The core choices are sound and should stay: joint steps added to the *commanded* angles, the
command offset `q_cmd − q` as an input, magnified error inputs, the zero-error subtraction,
near-target practice. Three things are holding the policy back:

1. **Mid-episode target switches drown the learning signal for holding still** (most important,
   cheapest to fix).
2. **The observation makes the policy learn the same skill separately for every heading.**
3. **Nothing limits how hard the policy corrects near the target**, which is why delay breaks it.

## 1. Target switches

Each episode jumps to a new random target about three times. PPO judges an action by its
*advantage*: how much better things turned out than the critic expected. Just before a jump, how
things turn out depends mostly on where the next random target lands, which the action cannot
affect and the critic cannot see.

Measured on the saved policies, in the training environment (`critic_probe.py`):

| | v24 | v22_const |
|---|---|---|
| critic's explained variance as TensorBoard shows it | 0.85 | 0.84 |
| **against the returns that actually happened** | **0.47** | **0.47** |
| within 0.5 s before a switch | −0.11 | −0.09 |
| more than 3 s before a switch | 0.84 | 0.86 |
| share of all advantage variance from ticks within 0.5 s of a switch (about 9% of ticks) | 74% | 76% |
| advantage variance removed if a switch counted as a time limit | 86% | 89% |

TensorBoard's number is high because SB3 compares the critic with a target built partly from the
critic's own predictions. `docs/tensorboard-guide.md` should say so under `explained_variance`.

**Does it reach the update?** (`grad_snr.py`) I took 24 independent batches, each the size of one
PPO minibatch, and looked at the gradient from holding moments only (within 1 cm). Similarity is
the cosine between batches (0 = pure noise). Agreement is how many batches point the same way on
"correct more or less strongly".

| holding moments, similarity / agreement | v24 | v22_const | v21 |
|---|---|---|---|
| as trained | +0.03 / 54% | +0.01 / 58% | 0.00 / 46% |
| switch counted as a time limit | +0.18 / 100% | +0.10 / 100% | +0.25 / 100% |
| control: as trained, only moments more than 1.5 s before any switch | +0.27 / 100% | +0.15 / 100% | +0.37 / 100% |
| direction match with the control: as trained → time limit | 0.11 → 0.93 | −0.11 → 0.88 | 0.18 → 0.95 |

So there is a clear signal for how to hold better. In training it is buried, and counting switches
as time limits recovers it. In all three runs that signal says **correct less strongly near the
target**, which matches the delay results (item 3).

The wrapper below passed a smoke test with both vector environments and one PPO update.

Limits: this was measured at the end of training. The gradient over *all* moments stays noisy
either way (travel dominates it). Whether training improves has to be shown by a run.

**Is "less strongly" really better?** (`gain_reward.py`, added 2026-11-27.) I multiplied v24's
joint steps near the target by k and measured the raw training reward, with exploration on, on
matched targets over 5 seeds (all ticks, change from k = 1; standard errors about 0.01):

| k | 1.3 | 0.7 | 0.4 | 0.2 |
|---|---|---|---|---|
| with the usual sensor noise | −0.17 | +0.13 | +0.15 | +0.13 |
| sensor noise off | −0.12 | +0.03 | +0.02 | −0.03 |

The noise (±0.005 rad) makes the gripper appear to move by a median 1.3 mm, and strong
corrections chase it: with noise, k = 0.7 or 0.4 also brought the median error 2 s or more after
a switch from 5.2 to 4.2 mm. So the reward already prefers gentler corrections near the target.

**Fix** (about 20 lines). The arm is not reset. PPO is only told that the value estimate ends at
the old target, as it already is at the 15 s limit.

```python
# env.step, where the segment ends (before starting the next one):
if self.segment_tick >= self.segment.ticks:
    info["segment_end_obs"] = self._observe()   # what the policy would see if this target stayed
    self._start_segment(self.segment.end)


# a wrapper placed between VecMonitor and VecNormalize:
class NewTargetEndsValue(VecEnvWrapper):
    """Report a target switch to PPO as a time limit (the environment itself carries on)."""

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()

        for i, info in enumerate(infos):
            end_obs = info.pop("segment_end_obs", None)

            if end_obs is not None and not dones[i]:
                dones[i] = True
                info["terminal_observation"] = end_obs
                info["TimeLimit.truncated"] = True

        return obs, rewards, dones, infos
```

An alternative is to give only the critic extra inputs (time left on the target, the next
target). A simple fit explains 13% of the critic's error from time left, 40% with the next target
too. It is more work than the wrapper.

## 2. Observation

**It isn't rotation-aware** (`pan_symmetry.py`). Turning the start pose and target together around
the pan axis gives the same physical problem. DLS behaves identically on it. The policies don't:

| | DLS | v24 final | v24 avg20 | v22_const avg10 |
|---|---|---|---|---|
| joint step changes after a 10° turn, away from the limits (median) | 0% | 14% | 14% | 10% |
| after a 22–45° turn (median) | 0% | 40% | 38% | 31% |
| success differs between turned copies | 4.8% | 12.5% | 12.5% | 13.3% |

(DLS's 4.8% comes from the pan joint limit.) The position error is in the base frame, so which
joints fix "+1 cm in x" depends on heading, and the network has to learn that rotation from data.
Fix: rotate the error by the pan angle into (outward, sideways, up). Rotated problems then look
identical apart from the pan angle itself.

**The policy never sees where the target is.** It gets the joints and the error, and must work out
the target position itself to choose a route (swing the base or lean over the top). PolicyIK
includes the goal pose. Add the target's position in the same pan-aligned frame.

**No velocity and one step of action history.** This matters mostly with delay. If delay is
trained, the policy needs the last few actions to know what is still on its way.

**Geometry note:** the pan axis is at x = +3.9 cm, not the origin. So the "overhead circle 3 cm in
front of the axis" is 0.9 cm *behind* it. `sampling.is_leaning_back` also measures from the
origin, which misclassifies 2% of valid poses (minor).

## 3. Action

`tanh`, then the expo curve, then the speed cap. Expo shrinks small *actions*, but the network can
still respond to a small *error* with a large action. Near the target (5 mm offsets) the
policies' loop gain is 0.55–1.06 (median) and 1.0–1.8 (90th percentile); DLS is 0.47.

- PolicyIK multiplies the step by a gain that falls near the goal. That bounds the loop gain
  whatever the network does. Applied only at deployment it already recovers much of the delay loss
  (v24 at speed 0.3 with 33 ms delay: 34% → 66% held). It belongs in `action_to_dq` for training.
- The zero-error subtraction forces exactly zero output whenever the error is zero, even while the
  arm is moving through the target, so the policy can never brake there. If you keep it, also zero
  `prev_action` in the reference input. It stays exactly still at rest on target, and can brake.
  This has to be trained in: applied to saved policies without retraining, held-out held falls
  from 72–76% to 0% (`robust.py`, `pz:` controllers, `res/prevref_heldout.csv`; 2026-11-27).
  The subtraction is not what causes the delay fragility: DLS also outputs zero at zero error
  and holds as well with 66 ms delay as with none, because its gain is low.

## 4. Reward

- **Near the target, almost nothing discourages hard corrections.** Per tick within 1 cm the
  closeness terms give about +3.7, the effort and action-rate costs about −0.02. Without delay in
  the simulator, correcting everything at once is close to optimal.
- **The linear distance and angle penalties are unbounded.** Far away they total about −5.6 per
  tick, so a switch moves the per-tick reward by about 9, mostly because of them. That feeds item
  1. PolicyIK's distance terms are mostly bounded.
- **No joint-limit cost.** More than half the policies' failures are near misses (5 mm to 3 cm).
  38–51% of those rest against a joint limit, most often the elbow (DLS: 54% of its 13). A few
  held episodes park an unused wrist roll on its stop, which matters on real servos.
- **Position is the binding error.** No failure had the position right and only an angle wrong.
- **The angle trade-off differs from DLS near the target.** 1 rad of pitch costs as much as
  0.18–0.20 m of position there and 0.10 m far away; DLS weights it as 0.10 m everywhere. The
  reward's docstring says the two match. On infeasible targets DLS ends at a higher *training reward* than the policy on 51–56%
  (the policy higher on 21–29%), so the policies haven't learned their own compromise well.

## What to do, in order

1. **Switch-as-time-limit, tested as an A/B fine-tune** from `runs/v24`: same seed, same steps
   (40–80M each, side by side), with and without the wrapper. Judge on the held-out set with the
   last 10 checkpoints averaged, and repeat the delay table. Prediction to check: near-target gain
   falls, holding rises, checkpoints swing less.
2. For the report's future work, or one later run from scratch: pan-aligned observation with the
   target position; error-dependent gain plus random delay and action history; a joint-limit cost.

## Reproduce

```bash
R=$PWD; D=$R/runs/analysis/review-2026-11-26; export OPENBLAS_NUM_THREADS=1
.venv/bin/python $D/critic_probe.py $R v24 4
.venv/bin/python $D/grad_snr.py $R v24 24
.venv/bin/python $D/segment_timing.py $R v24 4
.venv/bin/python $D/gain_reward.py $R v24 5                # about 7 minutes on 14 cores
.venv/bin/python $D/pan_symmetry.py $R $D --workers 8
.venv/bin/python $D/small_turns.py $R $D
.venv/bin/python $D/design_rollouts.py $R $D --workers 8   # res/design_*.csv
```

[PolicyIK, arXiv 2611.05372](https://arxiv.org/abs/2611.05372)
