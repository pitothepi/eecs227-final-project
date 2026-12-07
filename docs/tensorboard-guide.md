# Reading the TensorBoard graphs

`uv run tensorboard --logdir runs`, then open http://localhost:6006. Set **Smoothing** to
~0.8–0.9 (PPO curves are noisy) and the x-axis to **Step**. Tick several runs on the left to
overlay them. Run history and conclusions live in [training-log.md](training-log.md).

## How much to trust each group

1. **`eval/`**: the deterministic policy, tested the way it will be deployed (every 2M steps).
   *Trust this most.*
2. **`rollout/`, `env/`**: averages over the training environment, *with* exploration noise and
   *including* impossible / moving targets. Good for "is it still improving?" and for
   comparing runs; poor as an absolute measure.
3. **`train/`**: health of the learning process itself. Says nothing directly about how good
   the policy is.

## `eval/`: deployment-style evaluation (`training.EvalLogger`)

| Graph | Meaning | Good |
|---|---|---|
| `reached_pct` / `held_pct` | Of 50 fixed benchmark problems (home start, full speed): got within 5 mm / 5° at all / for the whole last second | Up; held ≈ reached. Tuned DLS: ~90% |
| `median_final_mm` | Typical error over the last second of those episodes | Down; DLS ≈ 0 |
| `flips_per_s` | Commanded joints reversing direction, per joint per second (last second). Counts any reversal over 1e-5 rad (~1/150 of an encoder tick), so it also counts dither too small to move the hand. The graph is the **median** over the eval's episodes, so a dither in under half of them doesn't show (v31 @ 640M: 0.4 here, a mean of 7.6 on the held-out set; see the training log) | ≈ 0 when settled; DLS < 1 |
| `hand_swing_mm` (runs from 2026-12-05 on) | How far the hand wanders in the last second: the widest gap between any two of its positions, median over the episodes that *reached* the target. **The jitter metric that matters at the hand.** `held_pct` allows up to 10 mm of swing (anywhere in its 5 mm ball) | Down; DLS: ~0 on the ideal servo, ~0.35 mm on the fitted one (steady creep, not shaking) |
| `median_t_reach_s` / `median_t_settle_s` (2026-12-05 on) | Seconds to first get within tolerance (median over reached episodes) / to enter it for the last time, i.e. no more overshoot (median over held episodes). Medians over different episode sets as held % changes, so compare runs at similar held % | Down; DLS ≈ 2.0 / 2.1 s (fitted servo, gain 0.3); good policies ≈ 1.2 / 1.3 s |
| `reached_` and `held_front_pct` / `_behind_pct` (2026-12-05 on) | `reached_pct` and `held_pct` split by target in front of / behind the base (x ≥ 0 / x < 0). Only 5 of these 50 targets are behind, so the behind graphs move in steps of 20 points, and one of the 5 (problem 29, a mixed target) has never been held by anything: the ceiling is 80%. On the fitted servo nothing holds problem 0 either, and v31/v32 also miss problem 1 (DLS and v28 hold it), which is why their `eval/held_behind_pct` never passes 40%. Read the behind-the-base trend from `eval_voxel/` | Up |
| `square_level_rms_mm`, `overhead_circle_rms_mm` | Tracking error on one lap of each shape | Down; tuned DLS ≈ 11 / 10 mm |
| Images tab: `square_level`, `overhead_circle` | Desired vs. actual path + error over time; drag the step slider | |

## `eval_voxel/`: the same, on targets spread evenly over reachable space (2026-12-05 on)

The `eval/` problems are sampled uniformly in *joint* space, which crowds them in front of the
base. `eval_voxel/` runs the same episodes (home start, full speed, same servo) on the first 50
problems of `benchmarks/reach_voxel_v1.npz`, whose targets are spread evenly over the reachable
space (19 of the 50 behind the base). Same graph names as `eval/` (no shape traces). This is the
score for "good everywhere in reach", the project's goal.

| Graph | DLS reference (ideal servo, gain 0.5 / fitted servo, gain 0.3) |
|---|---|
| `held_pct` | 68 / 70 (on `eval/`: 88 / 88) |
| `held_front_pct` | 100 / 100 |
| `held_behind_pct` | 16 / 21: DLS's weak spot, where a policy can win |
| `hand_swing_mm` | ~0 / 0.4 |

With 19 targets behind the base, `held_behind_pct` moves in steps of ~5 points; read its
trend, not single points.

**Runs from before 2026-12-05** didn't log these, or the 2026-12-05 additions to `eval/`. They
were added afterwards from the saved checkpoints by `apps/backfill_eval.py` and appear as a
separate TensorBoard run, `<run>/backfill` (e.g. `v28/backfill`), holding only the new graphs.
Same problems, servo and settings as the live evaluation (checked: recomputed `held_pct`
matches the logged value exactly). Runs without checkpoints (v1–v13) have none.

## `rollout/` and `env/`: training-time averages

| Graph | Meaning | Notes |
|---|---|---|
| `rollout/ep_rew_mean` | Total reward per 15 s episode (raw) | **The quantity PPO maximizes.** Flat for a long stretch = real plateau. Only comparable between runs with the same reward version. |
| `rollout/ep_len_mean` | Episode length | Always 450; sanity check only |
| `env/pos_err_mm` | Mean distance to target over all ticks | Dominated by travel / impossible targets, so it has a high floor (~80+ mm) |
| `env/success_rate` | Fraction of ticks within 5 mm / 5° | A tiny tail (≈0.1–1%); steep-looking curves are often tiny absolute changes |
| `env/action_change` | Mean \|a − a_prev\| per joint, on *sampled* actions in [−1, 1] (after squash, before the expo curve), over every tick | Includes noise. Without gSDE (v1–v4), noise alone gives ≈ 1.13 × σ, so well above that = the policy itself is flipping (thrashing). With gSDE (`--sde`, the recent runs) that rule doesn't hold: the noise matrix is drawn once per rollout, so the noise changes smoothly with the state and adds far less than 1.13σ (and `std` is then the spread of the noise matrix, not of the action). Compare it between runs and over time instead (a steady climb is the warning). With `expo`, a swing in `a` near zero moves the joints much less than it looks; `eval/flips_per_s` and held vs reached have the final say on jitter. |

## `train/`: learning health

| Graph | Meaning | Healthy | Warning |
|---|---|---|---|
| `std` | Exploration noise σ (learned; starts at 1.0) | Shrinks gradually | Collapses within the first few million steps; or rises a lot |
| `entropy_loss` | −(policy randomness); mirrors `std` | — | — |
| `explained_variance` | How well the critic predicts returns (1 = perfect) | 0.7–0.95 | ≤ 0: advantages are noise |
| `value_loss` | Critic's squared error, in units that keep rescaling | Noisy, bounded | Runaway growth. Read `explained_variance` instead. |
| `approx_kl` | How much one update changed the policy. SB3 logs the mean over the minibatches of the update's *last epoch* only, so it reads higher when the update ran more epochs | ~0.005–0.03 | > 0.05 regularly: updates too big |
| `clip_fraction` | Share of samples whose probability ratio is outside 1 ± 0.2 (either side, gradient switched off or not), averaged over every minibatch the update ran | ~0.05–0.3 | > 0.4: most of each update is thrown away |
| `grad_steps` | Gradient steps the update actually took, of at most 40 (10 epochs × 4 minibatches); the KL early stop ends it sooner. Ours (`GradStepLogger`), from v22_const on | A few to 40 | Always 1–2: the KL cap stops every update at once (steps too big for the current σ) |
| `policy_gradient_loss` | −(PPO's clipped objective), advantages normalized per batch | Small, negative, noisy | Not a progress measure. Drifting *toward 0* while KL/clip rise = clipping is eating the updates |
| `loss` | Actor + 0.5 × critic loss (last minibatch) | — | Ignore; targets change every update, unlike supervised learning |
| `learning_rate`, `clip_range` | Settings (3e-4, 0.2) | Flat | — |
| `learning_rate`, `learning_rate_mean` (with `--adaptive-lr`, v31 on) | The KL-adapted rate at the *end* of each update, and its mean over the update's 20 steps | `_mean` falling slowly as σ shrinks; the end value often at the 1e-5 floor | `_mean` at the floor too: every step of the update is at the floor, so the KL can't be held near 0.01 any more |

`time/fps` is training speed (env steps per second).

## Patterns seen so far

- **Thrashing** (v1, v2a): `action_change` stays far above 1.13 × σ while `std` shrinks, and
  eval `flips_per_s` is high. The policy *intends* to flip; it's not noise.
  It can also *grow* during training (v18, v19: a 2 mm error input that mostly reads the joint
  noise): `action_change` climbs steadily from ~30M (0.21 → 0.39; a healthy run stays flat at
  ~0.22), `eval/flips_per_s` climbs with it (3 → 12), and `eval/held_pct` stays near zero
  while `reached_pct` rises normally. If `action_change` is rising by ~30M, stop the run.
- **Small-σ stall** (v2a, ~25M+ steps): as σ → 0.1, `approx_kl` and `clip_fraction` climb (KL
  grows like (Δμ / σ)²), `policy_gradient_loss` drifts back toward 0, and progress stops.
  Remedy: `target_kl` (stop an update's epochs early once KL exceeds it).
- **KL-limited regime** (v3a onward, with `target_kl` 0.02): once σ is small, `approx_kl` sits
  pinned near 0.03 (SB3 stops an update's passes once KL > 1.5 × target_kl) and `clip_fraction`
  stays ~0.2–0.25. `policy_gradient_loss` then *rises* toward 0. That's bookkeeping, not
  regression: the logged value averages only the passes that ran, and early passes have
  less-negative loss than later ones. Healthy. If progress still stalls here, the limit is
  what the policy can see or what the reward asks for, not the optimizer. *Correction
  (2026-11-23):* "healthy" overstated it. In v7a–v13 the stop fires in nearly every update,
  after ~2 of the 10 passes (~5–7 gradient steps instead of 40; read `_n_updates` from the
  saved `model.zip`, since SB3 doesn't send it to TensorBoard). The learning rate is too big
  for the KL budget once σ is small; see the v14 entry in the training log.
- **Saturated bang-bang** (v1–v4): `std` stops falling around 0.2 while `env/action_change`
  stays 2.5–4 × the 1.13σ noise floor, and eval `flips_per_s` doesn't drop no matter how the
  reward changes. The action means sit past ±1, where clipping makes every sample act the
  same, so neither σ nor the mean gets a learning signal. Confirm by probing raw (unclipped)
  outputs near the target; see the "Diagnosis after v4" entry in the training log.
- **Log-prob blow-up with squashed actions** (v5a/v5b, gSDE + `squash_output`): healthy for
  ~5M steps, then `approx_kl` climbs by orders of magnitude (0.2 → 7 → 1e3–1e9), `clip_fraction`
  rises to 0.4+, and `ep_rew_mean` / `pos_err_mm` slide back toward random, while
  `explained_variance` stays fine (the critic is OK; the actor's update maths broke). Cause:
  pre-tanh means far past ~8, where atanh of a float32-saturated action is wrong. A KL in the
  thousands is never real learning: stop the run.
- **Reaches and leaves** (v11, v12; zero-bias actor, linear `absolute` units): eval
  `reached_pct` well above `held_pct` (e.g. 60% vs 0–6%), `flips_per_s` stuck at 10–15, and
  `std` shrinking ~2× faster than a plain MLP's. The target is the resting point but an
  unstable one: the gain near zero error is too high, so small errors grow. Fixed in v13 by
  the expo action curve (10× lower gain near zero).
- **Stable holding** (v13): `flips_per_s` at exactly 0.0 and `held_pct` tracking just under
  `reached_pct` (58% vs 66%). Progress then shows as both climbing together; a gap opening
  between them would mean the target has become unstable again.
- **Training reward rises, eval flat** (v14, 100–160M): `ep_rew_mean` keeps climbing (40 →
  ~100) and `std` keeps shrinking, while eval `reached_pct` / `held_pct` sit on a plateau (and
  held slips a few points). The policy is getting better at parts of the reward the eval
  doesn't measure (smoothness, moving targets, travel time). It's a sign that more of the
  same training won't move the benchmark: stop, or change what's asked. Save checkpoints and
  benchmark the plateau's start, not just the final policy.
- **A harder training mix: slow start, mid-run jitter, late climb** (v22, voxel sampling):
  `rollout/ep_rew_mean` sits far below the other runs throughout (−586 vs −90 at 160M; more of
  the targets are far and awkward), `std` stays higher (0.020 vs 0.015 at 100M), and
  `eval/flips_per_s` rises to ~5 around 80–100M, then falls back to ~1. `eval/held_pct` lags
  badly at 100M (15% vs 67%) but is still climbing steeply at the end. Don't judge such a run
  at the step count that suits an easier mix; its benchmark at 160M was the best of all
  behind the base.
- **Overhead circle flipping between two levels** (all runs; v22_long and v21 late in
  training): `eval/overhead_circle_rms_mm` jumps between ~10–30 mm and ~50–80 mm from one eval to
  the next, and its average drifts up late in a run. This is two strategies, not noise: stay on
  one side of the base and reach over the top (good, like DLS), or swing the base ~200° to the
  other side (loses the target for over a second). One update can flip it. Read it as "which
  strategy is it on", and check with `runs/analysis/circle_laps.py` (base angle range per lap),
  not with the smoothed curve.
- **Late collapse while the learning rate decays** (v22_xl, 370–420M; v24_xl, 260–320M, the
  same at the same rate, ~1e-4 at the onset): `train/approx_kl` sits at the early-stop cap (~0.03) even as
  `train/learning_rate` falls 8×, `std` keeps shrinking at its usual pace, then
  `train/clip_fraction` rises (0.14 → 0.19), `env/success_rate` and `rollout/ep_rew_mean`
  fall off a cliff, and `eval/flips_per_s` jumps to ~3. KL stuck at the cap means the rate
  is not what limits each update, so lowering it doesn't calm training. The onset shows
  in `env/success_rate` ~10–20M before the 50-problem `eval/held_pct` reacts. Benchmark the
  checkpoints before the onset. A small `std` alone doesn't predict it: v26_long went from
  0.0063 to 0.0041 at a constant rate (160 → 480M) with `env/success_rate` and
  `eval/held_pct` flat throughout.
- **Two seeds: held % looks alike, jitter doesn't** (v15 @ 100M vs v17, same config):
  `eval/held_pct` (~55–57 at 100M for both), `std` (within 10%) and `env/success_rate`
  overlap, but `env/action_change` doesn't. v15's levels off at ~0.22, while v17's keeps rising
  to 0.28 by 100M, and v17's `eval/flips_per_s` is about twice v15's until 60M. So a run's jitter
  is partly luck of the seed, and `action_change` shows it from ~20–30M. The single-checkpoint
  benchmark first said 48% vs 62%; re-scored on averaged checkpoints (2026-12-05) the seed gap is
  4.2 points [+0.2, +8.2], and v17 still flips more (4.0 vs 2.9/s). The in-training eval has
  only 50 problems and moves ±7 points by chance. Rank runs on the held-out benchmark with the
  last 10 checkpoints averaged, and treat gaps under ~4 points as ties.
- **The critic's numbers jump when target switches count as time limits** (v22_sw vs v22_ctl,
  from the first update): `value_loss` falls ~8× (0.08 → 0.01) and `explained_variance` rises
  from 0.86 to 0.99, and both stay there. That's not the critic getting smarter: the returns it
  is scored on now stop at each switch, so the random next target is no longer part of what it
  has to predict. Don't compare these two graphs between runs with and without the option.
  Even without it, `explained_variance` overstates the critic (0.84 shown, 0.47 against real
  returns on v22_const), because SB3 scores it against targets built from its own predictions.
  Over a whole run from scratch the trend flips too (v25/v26 vs v22/v24): without the option
  `value_loss` *climbs* as the policy improves (0.05 → 0.08–0.09 over 160M), probably because holding
  longer makes the drop at each unseen switch bigger; with it, it *falls* (0.02 → 0.013).
- **The adaptive rate ends most updates at its floor** (v31 smoke run, 2026-12-04): with
  `--adaptive-lr`, `train/learning_rate` sits at 1e-5 from the first updates while
  `approx_kl` reads 0.02–0.035. Not a stuck rate: the KL is measured against the rollout
  policy, so it grows through each update; the rate climbs ×1.5 per minibatch until the KL
  passes 0.02, then falls ÷1.5 for the rest of the update. Read `train/learning_rate_mean`.
- **Flat, high flips from early on while holding improves** (v29, v30; randomized servo):
  `eval/flips_per_s` jumps to 13–18 by ~20M and then stays flat for the rest of the run,
  `env/action_change` sits at ~0.5–0.6 (a calm run on the same servo: ~0.28), and yet
  `eval/held_pct` and `env/success_rate` keep climbing (v30's success_rate ended the
  *highest* of its family). Unlike thrashing that grows (v18/v19), this doesn't get worse; it
  just never goes away. The cause was the policy alternating its own action every tick
  through its `prev_action` input, which the soft servo mostly smooths out. Training
  success stays fine, but the 500-problem benchmark holds 15–20 points less and 0% on the
  stiff ideal servo. If flips/s goes flat above ~5 this early, check the policy on a stiffer
  servo before trusting its held %.
- **Holding learned, then lost, while the reward keeps rising** (v32, voxel sampling): hand
  swing (`v32/backfill`) falls to ~0.5 mm and `eval/held_pct` to ~70% by 200M, then from
  ~330M the swing climbs steadily (to ~10 mm by 560M) and held % falls (72 → 18), while
  `ep_rew_mean` keeps improving and `eval_voxel/held_behind_pct` rises (9 → 36%). KL,
  clip fraction and explained variance stay flat, so it isn't an optimisation blow-up.
  `eval/flips_per_s` sat at 15–18 throughout and gave no warning: the joints dithered all
  along, below what moves the hand, until they didn't. Watch hand swing and held % for the
  turn, and keep the checkpoints from before it. From ~480M the behind-the-base gains
  reversed too while `ep_rew_mean` went flat (not down) and `env/action_change` crept up: the
  reward barely tells holding from hovering, so a flat reward curve doesn't mean the policy
  is stable.
- **Stuck without learning, then fast once one setting changes** (v36 → v36_sw, voxel,
  switch option off then on): for 250M steps `eval/held_pct` sat at 0, `eval/hand_swing_mm`
  *grew* (30 → 100–200 mm), `ep_rew_mean` went flat from ~50M, and
  `train/explained_variance` stayed around 0.85 instead of the usual 0.99, while `std` kept
  shrinking as if training were converging. Explained variance around 0.85 is *not* by
  itself the sign: v22 and v24 (also without the option) sat at 0.82–0.90 the whole time
  and learned fine, with KL and clip fraction like v36's. Without the option the value
  network can't foresee target switches, so ~0.85 is normal there. The sign is the
  combination: flat `ep_rew_mean`, 0% held and *growing* hand swing, for tens of millions of
  steps. Turning the switch option on (target switches become time limits the value network
  can bootstrap through) took explained variance to 0.99 within ~40M and held % from 0 to
  70% in 50M, at σ ≈ 0.015, so a small σ doesn't stop a policy learning once the signal is
  clean.
- **Early learning** looks like: `ep_rew` up fast, `explained_variance` past 0.5 within ~1M
  steps, `std` barely moving.
