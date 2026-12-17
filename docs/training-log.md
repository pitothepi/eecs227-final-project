# Training log

A running record of every policy training run: why it was run, what changed, what happened,
and what we learned. Newest runs at the bottom. Update an entry **before** launching a run
(goal, changes, config) and **after** it finishes (results, observations, problems, next).

Notes in brackets starting **Later, date:** were added afterwards, when a later run or
analysis confirmed, overturned or settled what an entry says. The text around them is left as
it was written, so the reasoning at the time stays readable; where they disagree, the
bracketed note is the current understanding (reviewed for consistency 2026-12-05).

How to read the numbers (full graph-by-graph guide: [tensorboard-guide.md](tensorboard-guide.md)):

- `pos_err` / `success` / `action_change` are training-time averages over the random-path
  environment (moving targets, impossible holds and travel time included). They are noisier
  and worse than true performance; compare runs with them, judge runs with the benchmark.
- `action_change` (mean |a - a_prev| per joint) is measured on the *sampled* actions, so it
  includes exploration noise (σ). It only reflects real jitter once σ is small.
- `ep_rew` is only comparable between runs with the same reward version.
- Benchmark = `apps/eval_reach.py`: 500 fixed problems, 8 s each; "reached" = within
  5 mm / 5° at any tick, "held" = for the whole last second. Reference (tuned DLS, home start,
  full speed): 87% reached / 86% held. [**Later, 2026-11-26/28:** that is the committed
  benchmark, which every decision up to v24 used. From v22_sw on, runs are judged on the
  held-out set (`runs/analysis/review-2026-11-26/heldout_v2.npz`), with the last 10
  checkpoints averaged: there tuned DLS holds 83.0% (ideal servo), and DLS retuned to gain 0.3
  holds 83.0% on the fitted servo and 82.8% with 33 ms more delay.]

---

## Reference: observations, rewards and actions per run

Kept current: add a row to the run table **before** each launch, and update the definitions
below whenever a new layout, reward version or action mode is added. Source of truth:
`so101ik/obs.py`, `so101ik/env.py` (`reward`, `REWARDS`), `so101ik/controllers.py`
(`action_to_dq`), and each run's `runs/<name>/config.json`.

### Observation layouts (`obs.py`)

Every entry is then normalized by SB3's `VecNormalize` (running mean/std per entry, clipped).
The joint angles the policy sees carry ±0.005 rad uniform noise (`env.OBS_NOISE`). Before
v29 the pose error was computed from those noisy angles; with `--clean-error` (v29 on) it is
computed from the true ones, so the noise reaches only the joint channels.

| Layout | Size | Contents |
|---|---|---|
| `base` | 23 | `q` (5, rad) · `q_cmd − q` (5, rad) · pose error `[dx, dy, dz, dpitch, droll]` (5; m, rad) · `[w_pitch, w_roll, speed]` (3) · `prev_action` (5, the executed action in [−1, 1], i.e. after tanh when squashing) |
| `fine` | 28 | `base` + `tanh(pos error / 1 cm)` (3) + `tanh(angle error / 0.05 rad)` (2) |
| `fine_vel` | 33 | `fine` + joint velocity `(q − q_prev) × 30` (5, rad/s) |
| `multi` | 33 | `fine` + `tanh(pos error / 8 cm)` (3) + `tanh(angle error / 0.25 rad)` (2) |
| `multi_w` | 33 | `multi`, but the pitch/roll errors (raw and both tanh views) are multiplied by w_pitch / w_roll, so an angle the target doesn't care about reads 0 (v12 on) |
| `multi_w_fine` | 38 | `multi_w` + `tanh(pos error / 2 mm)` (3) + `tanh(weighted angle error / 0.0175 rad ≈ 1°)` (2) (v18 on) |

### Reward versions (`env.py`)

Per tick, with d = position error (m), θ = |pitch error|, |roll error| (rad), w = their
weights, a = executed action, a_raw = pre-tanh action (= a when not squashing):

```
r = − ( d / 0.05  +  (0.1 / 0.05) · Σ w·θ )                        coarse: linear, steers from far away
    + fine_w · ( (1 − tanh(d / 0.01)) + Σ w·(1 − tanh(θ / 0.05)) )   fine: steep in the last cm / few deg
    + mid_w  · ( (1 − tanh(d / 0.08)) + Σ w·(1 − tanh(θ / 0.25)) )   mid: slope in the few-cm band
    − 0.05 · ||a_raw||²                                              effort
    − rate · g(d) · ||a − a_prev||²                                  action rate (thrashing)
    + bonus · [within 5 mm / 5°]                                     success bonus
    + streak · min(k, 30) / 30                                       streak bonus
g(d) = 1 − tanh(d / 0.08) if gated (full strength at the target, ~0 beyond 15–20 cm), else 1.
k = consecutive ticks within 5 mm / 5°, this one included; 0 on leaving or on a target switch.
```

| Version | fine_w | mid_w | rate | gated | bonus | streak |
|---|---|---|---|---|---|---|
| `v1` | 0 | 0 | 0 | – | 1 | 0 |
| `v2` | 1 | 0 | 0.02 | no | 0 | 0 |
| `v3` | 1 | 1 | 0 | – | 0 | 0 |
| `v3_smooth` | 1 | 1 | 0.1 | yes | 0 | 0 |
| `v3_hold` | 1 | 1 | 0.1 | yes | 0.5 | 0 |
| `v3_hold_calm` | 1 | 1 | 0.5 | yes | 0.5 | 0 |
| `v3_hold_streak` | 1 | 1 | 0.1 | yes | 0.5 | 2 (critic sees k) |
| `v3_hold_streak_calm` | 1 | 1 | 0.5 | yes | 0.5 | 2 (critic sees k) |

### Actor networks

| Actor | Action mean |
|---|---|
| MLP | out(L(x)): 2×256 tanh MLP L on the normalized observation x, linear output layer `out` |
| zero-bias (v11 on, `--zero-bias`) | out(L(x)) − out(L(x₀)), x₀ = x with the pose-error entries (`obs.error_indices`) at their normalized zero. Exactly 0 at zero error, at every pose (`so101ik/zero_bias.py`). gSDE noise still uses L(x). |

### Action modes (`controllers.action_to_dq`)

MAX_STEP = 3 rad/s ÷ 30 Hz = 0.1 rad; every mode is finally capped at the target's speed limit
(speed × 0.1 rad per tick).

| Mode | dq per tick |
|---|---|
| `relative` | a × speed × 0.1 rad |
| `absolute` | a × 0.1 rad, capped |
| `cubic` | a³ × 0.1 rad, capped |
| `expo` | (0.1·a + 0.9·a³) × 0.1 rad, capped |

Action a: clipped to [−1, 1], or with `squash` a = tanh(a_raw), a_raw ∈ [−raw_bound, raw_bound].

### Runs

Common to all: PPO, MLP 2×256 (separate actor and critic), n_steps 128, 10 epochs,
lr 3e-4, γ 0.99, λ 0.95, clip 0.2, ent 0 (exceptions: the `_xl` runs decay the rate, v22_ent
has ent 0.005, and v31/v32 use the adaptive rate with 5 epochs and no KL stop). Exploration "Gauss" = SB3's default independent
per-tick noise; "gSDE" = state-dependent noise redrawn once per rollout (log_std_init −2).
"Minibatch" = transitions averaged per gradient step (SB3's `batch_size`). "Joint margin" =
fraction of each joint's range that training start poses and targets come from (the benchmark
always uses 0.9). "Behind practice" = fraction of episodes that start with the arm leaning back
past the base axis, holding a near target there (`--behind-practice`, from v16). Seed 0 unless
noted. Rollout size per update = environments × 128; v11–v13 used 8 workers × 16
environments (16,384 per update), v14–v15 use 8 × 32 (32,768).

| Run | Actor | Reward | Obs | Action mode | Exploration | Squash | Near practice | Raw bound | target_kl | Steps | Minibatch | Joint margin | Behind practice |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 | MLP | v1 | base | relative | Gauss | clip | no | – | – | 10M | 4096 | 0.9 | 0 |
| v2a | MLP | v1 | base | relative | Gauss | clip | no | – | – | v1 + 40M | 4096 | 0.9 | 0 |
| v2b | MLP | v2 | base | relative | Gauss | clip | no | – | – | 40M | 4096 | 0.9 | 0 |
| v3a | MLP | v2 | fine | relative | Gauss | clip | no | – | 0.02 | 40M | 4096 | 0.9 | 0 |
| v3b | MLP | v2 | fine_vel | relative | Gauss | clip | no | – | 0.02 | 40M | 4096 | 0.9 | 0 |
| v4a | MLP | v3 | multi | relative | Gauss | clip | no | – | 0.02 | 40M | 4096 | 0.9 | 0 |
| v4b | MLP | v3_smooth | multi | relative | Gauss | clip | no | – | 0.02 | 40M | 4096 | 0.9 | 0 |
| v5a | MLP | v3_smooth | multi | absolute | gSDE | SB3 `squash_output` | no | – | 0.02 | diverged ~5M | 4096 | 0.9 | 0 |
| v5b | MLP | v3_smooth | multi | relative | gSDE | SB3 `squash_output` | no | – | 0.02 | diverged ~8M | 4096 | 0.9 | 0 |
| v6a | MLP | v3_smooth | multi | absolute | gSDE | env tanh | no | 3 | 0.02 | 40M | 4096 | 0.9 | 0 |
| v6b | MLP | v3_smooth | multi | absolute | gSDE | clip | no | – | 0.02 | 40M | 4096 | 0.9 | 0 |
| v7a | MLP | v3_smooth | multi | absolute | gSDE | env tanh | yes | 3 | 0.02 | 53M (OOM) | 4096 | 0.9 | 0 |
| v7b | MLP | v3_smooth | multi | absolute | gSDE | env tanh | no | 3 | 0.02 | v6a + 26M | 4096 | 0.9 | 0 |
| v8 | MLP | v3_smooth | multi | absolute | gSDE | env tanh | yes | 10 | 0.02 | 50M (stopped) | 4096 | 0.9 | 0 |
| v9 | MLP | v3_smooth | multi | cubic | gSDE | env tanh | yes | 10 | 0.02 | 44M (stopped) | 4096 | 0.9 | 0 |
| v10 | MLP | v3_smooth | multi | expo | gSDE | env tanh | yes | 10 | 0.02 | 80M | 4096 | 0.9 | 0 |
| v7a_rerun | MLP | v3_smooth | multi | absolute | gSDE | env tanh | yes | 3 | 0.02 | 80M | 4096 | 0.9 | 0 |
| v11 | zero-bias | v3_smooth | multi | absolute | gSDE | env tanh | yes | 3 | 0.02 | 80M | 4096 | 0.9 | 0 |
| v12 | zero-bias | v3_smooth | multi_w | absolute | gSDE | env tanh | yes | 3 | 0.02 | 80M | 4096 | 0.9 | 0 |
| v13 | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | 80M | 4096 | 0.9 | 0 |
| v14 | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | 160M | 8192 | 0.9 | 0 |
| v15 | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | 160M | 8192 | 1.0 | 0 |
| v16 | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | 100M | 8192 | 1.0 | 0.25 |
| v17 | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | 100M, seed 1 | 8192 | 1.0 | 0 |
| v18 | zero-bias | v3_smooth | multi_w_fine | expo | gSDE | env tanh | yes | 3 | 0.02 | 100M | 8192 | 1.0 | 0 |
| v18_long | zero-bias | v3_smooth | multi_w_fine | expo | gSDE | env tanh | yes | 3 | 0.02 | 100M → 138M (stopped) | 8192 | 1.0 | 0 |
| v19 | zero-bias | v3_hold | multi_w_fine | expo | gSDE | env tanh | yes | 3 | 0.02 | 100M | 8192 | 1.0 | 0 |
| v19_long | zero-bias | v3_hold | multi_w_fine | expo | gSDE | env tanh | yes | 3 | 0.02 | 100M → 138M (stopped) | 8192 | 1.0 | 0 |
| v20 | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | 160M, reachable | 8192 | 1.0 | 0 |
| v21 | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | 160M, reachable, no glides | 8192 | 1.0 | 0 |
| v22 | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | 160M, reachable, no glides, voxel | 8192 | 1.0 | 0 |
| v23 | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | 160M, reachable | 8192 | 1.0 | 0.25 |
| v24 | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | 160M, reachable, no glides | 8192 | 1.0 | 0.25 |
| v22_long | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | v22 + 100M (→ 260M), reachable, no glides, voxel | 8192 | 1.0 | 0 |
| v22_xl | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | v22_long + 160M (→ 420M), lr 3e-4 → 0 linearly, reachable, no glides, voxel | 8192 | 1.0 | 0 |
| v24_xl | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | v24 + 160M (→ 320M), lr 3e-4 → 0 linearly, reachable, no glides | 8192 | 1.0 | 0.25 |
| v22_const | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | v22_long + 160M (→ 420M), constant lr 3e-4, reachable, no glides, voxel; logs `train/grad_steps` | 8192 | 1.0 | 0 |
| v22_ent | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | as v22_const + entropy bonus 0.005 | 8192 | 1.0 | 0 |
| v22_sw | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | v22_const + 80M (→ 500M), constant lr 3e-4, reachable, no glides, voxel, **target switch = time limit** | 8192 | 1.0 | 0 |
| v22_ctl | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | v22_const + 80M (→ 500M), as v22_sw without the switch option (control) | 8192 | 1.0 | 0 |
| v25 | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | 160M, reachable, no glides, voxel, **target switch = time limit** | 8192 | 1.0 | 0 |
| v26 | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | 160M, reachable, no glides, **target switch = time limit** | 8192 | 1.0 | 0.25 |
| v25_long | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | v25 + 320M (→ 480M), constant lr 3e-4 | 8192 | 1.0 | 0 |
| v26_long | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | v26 + 320M (→ 480M), constant lr 3e-4 | 8192 | 1.0 | 0.25 |
| v27 | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | 320M, reachable, no glides, voxel, target switch = time limit, **randomized servo** | 8192 | 1.0 | 0 |
| v28 | zero-bias | v3_smooth | multi_w | expo | gSDE | env tanh | yes | 3 | 0.02 | 320M, reachable, no glides, target switch = time limit, **randomized servo** | 8192 | 1.0 | 0.25 |
| v29 | zero-bias | v3_hold | multi_w_fine | expo | gSDE | env tanh | yes | 3 | 0.02 | 320M, reachable, no glides, switch = time limit, randomized servo, **clean error inputs** | 8192 | 1.0 | 0.25 |
| v30 | MLP | v3_hold | multi_w_fine | expo | gSDE | env tanh | yes | 3 | 0.02 | as v29 **without zero-bias** | 8192 | 1.0 | 0.25 |
| v31 | MLP | v3_hold | multi_w_fine | expo | gSDE | env tanh | yes | 3 | **adaptive lr** (KL 0.01, 5 passes, no stop) | 640M, reachable, no glides, switch = time limit, randomized servo, clean error | 8192 | 1.0 | 0.25 |
| v32 | MLP | v3_hold | multi_w_fine | expo | gSDE | env tanh | yes | 3 | adaptive lr | as v31 with **voxel** sampling; stopped at 580M | 8192 | 1.0 | 0 |
| v30_long | MLP | v3_hold | multi_w_fine | expo | gSDE | env tanh | yes | 3 | 0.02 | v30 + 320M (→ 640M), constant lr 3e-4 | 8192 | 1.0 | 0.25 |
| v33 | MLP | **v3_hold_calm** | multi_w_fine | expo | gSDE | env tanh | yes | 3 | 0.02 | v30 + 320M (→ 640M), action-rate penalty 0.5 (was 0.1) | 8192 | 1.0 | 0.25 |
| v34 | MLP (+ critic-only streak input) | **v3_hold_streak** | multi_w_fine | expo | gSDE | env tanh | yes | 3 | adaptive lr | v32 @ 580M + 160M (→ ~742M), voxel, streak bonus 2 over 1 s | 8192 | 1.0 | 0 |
| v35 | MLP (+ critic-only streak input) | **v3_hold_streak_calm** | multi_w_fine | expo | gSDE | env tanh | yes | 3 | adaptive lr | as v32 (640M, voxel, switch = time limit, randomized servo, clean error) with v34's streak bonus and v33's action-rate penalty, from scratch | 8192 | 1.0 | 0 |
| v36 | MLP | v3_hold | multi_w_fine | expo | gSDE | env tanh | yes | 3 | adaptive lr | as v32 but **switch = time limit off** for the first 250M | 8192 | 1.0 | 0 |
| v36_sw | MLP | v3_hold | multi_w_fine | expo | gSDE | env tanh | yes | 3 | adaptive lr | v36 @ 250M + 390M (→ 640M), **switch = time limit on** | 8192 | 1.0 | 0 |

---

## v1: baseline

- **Date:** 2026-11-22. **Status:** done.
- **Goal:** first end-to-end PPO run; does the setup learn at all?
- **Changes:** n/a (first run).
- **Config:** reward `v1` (linear position/orientation costs, action cost 0.05, +1 bonus per tick
  within 5 mm / 5°); 16 workers × 8 envs = 128 envs, n_steps 128 (16,384 per update), batch
  4,096, 10 epochs, lr 3e-4, γ 0.99, λ 0.95, clip 0.2, ent 0; MLP 2×256 tanh; CPU updates;
  10M steps; ~5,300 steps/s, ~30 min.
- **Training curves (at 10M):** ep_rew −4,208 → −1,238; pos_err 289 → 85 mm; success ~0.1%;
  σ 1.00 → 0.57; explained variance 0.83; KL 0.015; clip fraction 0.15. Still improving at the
  end (no plateau).
- **Benchmark:** reached 7% (random start, 30% speed) / 14% (random, 100%) / 7% (home, 30%) /
  19% (home, 100%); **held 0%** everywhere; median final error 30–36 mm. Traces: level square
  35 mm RMS (pitch 12°); overhead circle 44 mm RMS (tuned DLS: 10 mm).
- **Observations:**
  - Gets within a few cm in ~0.5 s, then **thrashes**: joint steps average 0.09 of the
    0.10 rad/tick cap, with 20–50 direction flips per 2 s (bang-bang control). It passes
    through the 5 mm window but never stays.
  - Random vs. home start barely matters (unlike DLS), but at this precision that says little.
- **Problems / hypotheses:**
  - Exploration noise (σ ≈ 0.6 of the step) hides the benefit of small, gentle actions.
  - The linear distance penalty pulls equally hard at 1 mm and 10 cm, so it favours full-force
    corrections; with servo lag those overshoot, causing chatter.
  - The 5 mm bonus was almost never reached, so it taught nothing.
  - Velocity is only indirectly observable (via `q_cmd − q`); in bang-bang mode the previous
    action is always ±1 and carries no speed information.
- **Next:** v2a (same reward, much longer) vs. v2b (new reward) on the GPU.

## v2a: v1, continued for longer

- **Date:** 2026-11-22. **Status:** stopped (stalled).
- **Goal:** does thrashing fade with more training alone (no reward change)? Tests the
  hypothesis "noise hides gentleness; as σ shrinks, the policy learns to settle".
- **Changes vs v1:** none to the task or reward; resumed from v1's weights, optimizer state and
  normalization (`--resume runs/v1 --reward v1`).
- **Config:** as v1, but 8 workers × 16 envs = 128 envs, GPU updates, +40M steps
  (50M total); runs side by side with v2b, ~7,400 steps/s each, ~90 min.
- **Results (at ~31M total steps):** pos_err flat at ~85–105 mm since ~15M; success ~0.1–0.2%;
  ep_rew flat (~−1,250 to −1,320).
- **Observations:**
  - **Hypothesis refuted:** σ shrank 0.57 → 0.07, but `action_change` stayed ~0.53 against a
    noise-only ~0.08. The thrashing is intended by the policy, not exploration noise.
  - Checked on v1: raw outputs near the target are 37% beyond ±1 (saturated bang-bang), and
    the normalized pose-error input for a 3 mm error is only ~0.03–0.04 (spread 67–105 mm), so
    the network barely "sees" near-target errors.
  - **Small-σ stall:** from ~25M, `approx_kl` 0.015 → 0.137 and `clip_fraction` 0.14 → 0.55;
    `policy_gradient_loss` drifted back toward 0. Updates are mostly clipped away.
- **Next:** stop v2a; v3 adds a fine-scale error input (PolicyIK) and `target_kl`.

## v2b: new reward

- **Date:** 2026-11-22. **Status:** stopped (stalled).
- **Goal:** does a reward that values the last millimetres and charges for direction changes
  make the policy settle instead of thrash?
- **Changes vs v1:** reward `v2`. The 5 mm bonus is removed; fine-grained terms
  1 − tanh(error / scale) are added (position scale 1 cm, weighted angles 0.05 rad, weight 1);
  action-rate penalty 0.02·|a − a_prev|² is added. Fresh network (not resumed).
- **Config:** 8 workers × 16 envs = 128 envs, GPU updates, 40M steps; otherwise as v1.
- **Caveat:** changes three reward terms at once; if it works, ablate (especially the
  action-rate penalty, which the user is lukewarm on).
- **Results (stopped at ~31M):** pos_err ~85–92 mm, success ~0.2%; σ 1.0 → 0.08; still
  thrashing: `action_change` 0.49 against ~0.09 from noise alone. Same small-σ stall as v2a
  (KL 0.11, clip fraction 0.52). Stopped early: stalled, and its question was answered.
- **Observations:** the reward change alone (fine terms + action-rate penalty) does **not**
  stop the thrashing. Consistent with the hypothesis that the policy can't *perceive* small
  errors (normalized 3 mm ≈ 0.03), so incentives alone can't help. [**Later, 2026-11-22:**
  perception wasn't the bottleneck either. v3a/v3b gave it a magnified view and v4a/v4b a
  second scale, and all still thrashed; the cause was saturated outputs and the clip's flat
  gradient (see "Diagnosis after v4").]

## v3a: fine-scale error input

- **Date:** 2026-11-22. **Status:** stopped at 37.4M (question answered).
- **Goal:** does giving the network a magnified view of the near-target error (as in
  PolicyIK) stop the thrashing?
- **Changes vs v2b:** observation layout `fine` (+5 inputs: tanh(position error / 1 cm),
  tanh(angle error / 0.05 rad)); `target_kl` 0.02 (avoid the small-σ stall). Reward `v2`.
  Fresh network.
- **Config:** 8 workers × 16 envs, GPU, 40M steps, side by side with v3b. First run with
  `EvalLogger` (eval/* graphs and trace pictures every 2M steps).
- **Results (37.4M):** eval reached 40%, **held 0%**, median final 31 mm, flips 18.7/s; square
  39 mm, overhead 48 mm RMS. Training success 0.7% (~20× v2b's at matched steps); KL 0.030,
  clip 0.24: **target_kl prevented the small-σ stall.** [**Later, 2026-11-23 (v14):** it
  did, at a price found later: once σ was small the KL stop ended nearly every update after
  ~2 of its 10 passes (~5–7 gradient steps per rollout). v31/v32 (2026-12-04) replace it with
  a KL-adaptive learning rate.]
- **Observations:** aims much better (7–10× more visits to the 5 mm window than v1) but each
  visit lasts 1–2 ticks; flips/s *rose* during training (10 → ~19). Measured on v3b near the
  end of episodes: median 32 mm from target, moving ~13 mm/tick, where the 1 cm tanh reward is
  ≈0.004 and the 1 cm input ≈0.996, so both are blind to the oscillation band.

## v3b: fine-scale error + joint velocity

- **Date:** 2026-11-22. **Status:** stopped at 37.5M (question answered).
- **Goal:** as v3a, plus: does seeing joint velocity (so it can brake) help further?
- **Changes vs v3a:** observation layout `fine_vel` (+5 more: joint velocity from the last two
  measured readings).
- **Config:** as v3a.
- **Results (37.5M):** eval reached 56%, **held 0%**, median final 29 mm, flips 18.1/s; square
  27 mm, overhead 34 mm RMS. A bit better than v3a on reaching/tracing; same thrash.
- **Sim-to-real risk (noted for later, no action yet):** velocity = (q − q_prev) × 30 assumes
  readings exactly 1/30 s apart. True in sim, but the real arm has ~200 ms serial hiccups: a
  late reading looks like a sudden speed-up, and a repeated or failed reading looks like a
  freeze. The policy never saw such glitches in training and could react badly (e.g. jerk).
  Before trusting v3b on the real arm, measure the real read timing during calibration
  (Task 7). If v3a performs about as well in sim, prefer it for the real arm. (Possible
  mitigations if needed: divide by the actual elapsed time, or train with timing noise.) [**Later:** moot. No run after v3b has a velocity input (v4a on use `multi` and its
  descendants).]

## v4a: second (8 cm) scale in reward and observation

- **Date:** 2026-11-22.
- **Goal:** v3's policies oscillate 2–6 cm from the target (moving ~13 mm/tick), exactly where
  the 1 cm tanh terms are flat (reward 1 − tanh(3.2) ≈ 0.004) and the 1 cm input is saturated
  (≈ 0.996). Give both reward and input a useful slope in that band.
- **Changes vs v3a:** reward `v3` (adds 1 − tanh(d / 8 cm) and angle terms at 0.25 rad,
  weight 1; **no action-rate penalty at all**, per user); observation layout `multi` (adds tanh(error / 8 cm), tanh(angle / 0.25 rad)). No
  velocity input (v3a ≈ v3b, and it avoids the real-arm timing risk).
- **Config:** 8 workers × 16 envs, GPU, 40M steps, target_kl 0.02, side by side with v4b.
- **Note:** the tanh terms reward getting *closer on average*; they do not penalize oscillation
  as such. Being convex, they even favour swinging through the target over parking beside it
  at the same mean distance (Jensen). v4b adds an explicit anti-oscillation term.
- **Status:** finished, 40M.
- **Results (40M):** eval reached 30%, **held 0%**, median final 25 mm, **flips 28/s (worse
  than v3)**; square 29 mm, overhead 88 mm RMS. σ stuck at ~0.22; action_change 0.80 (≈3.6 ×
  the 1.13σ noise floor). Explained variance 0.85, KL ~0.03 (KL-limited, healthy).
- **Observations:** the wider band did not help. Without any rate penalty, flipping got worse.
  Negative result: what the policy can see or what the reward asks for was not the bottleneck
  (see "Diagnosis after v4" below).

## v4b: as v4a + louder, distance-gated action-rate penalty

- **Date:** 2026-11-22.
- **Goal:** does an anti-oscillation penalty that only applies near the target stop the
  thrashing, without slowing far-away reaching?
- **Changes vs v4a:** reward `v3_smooth`: action-rate cost 0 → 0.1 (a typical thrash then
  costs ~0.3/tick, comparable to the distance terms instead of ~10× quieter), multiplied by
  1 − tanh(distance / 8 cm) (full at the target, ~0.02 at 20 cm).
- **Config:** as v4a.
- **Status:** finished, 40M.
- **Results (40M):** eval reached 40%, **held 0%**, median final 38 mm, flips 16.7/s; square
  39 mm, overhead 46 mm RMS. σ 0.20; action_change 0.54 (lower than v4a, but ≈2.7 × noise).
  Reach benchmark subset (60 problems, home start, eval policy at 32M): speed 0.3 → median
  18 mm, 11 flips/s; speed 1.0 → 37 mm, 16 flips/s.
- **Observations:** the rate penalty reduced flipping a little (17 vs 28/s) but did not stop it,
  and nothing holds. **The oscillation size scales with the speed limit**, i.e. with the
  largest step, not with anything learned: classic saturated bang-bang. Negative result; see
  "Diagnosis after v4".

## Diagnosis after v4 (2026-11-22): why reward and input changes didn't help

Four reward/observation variants (v2–v4) all thrash the same way. Probes on v4a/v4b, run with
the arm placed still at the target (a state training rarely produces, so partly
out-of-distribution):

- **Saturated outputs at the target.** At 3 mm error, ~50% of the raw (unclipped) action means
  are past ±1, median |μ| ≈ 1.7 (elbow 77–90%, wrist roll 67–75% when roll isn't weighted).
  A 1 mm error makes the hand jump ~2 cm sideways. Tuned DLS moves ~0.35× the error per tick,
  never saturated.
- **The clip makes the gradient flat.** With μ ≈ 1.7 and σ ≈ 0.2, ~0.1% of samples land inside
  ±1; all others act identically (clipped to 1), so PPO has no comparison saying "smaller is
  better". Penalties on the clipped action are equally flat. During travel, "bigger is
  better" pushes μ out past the edge, and nothing pulls it back: a one-way ratchet. That also
  explains σ stalling at ~0.2 (clipped noise doesn't matter).
- **Not the cause:** the noisy sampled action in the rate penalty (squared, so the noise adds a
  constant 2σ², no bias on the mean); `prev_action` input (explains ≤ 20% of output variance,
  no "do the opposite" pattern).
- **Design flaw: action units depend on speed.** dq = a × speed × 0.1 rad, so the same 5 mm
  correction needs a ≈ 0.15 at speed 1 but ≈ 1.0 at speed 0.1: the network must learn to divide
  by speed. DLS instead computes dq in radians and caps it (`limit_step`).
- **Exploration noise > tolerance.** σ 0.2 × 0.1 rad ≈ 6 mm of hand motion per tick, more than
  the 5 mm window, and it accumulates in q_cmd (random walk). Training almost never sees the
  arm settled at the target.
- **Sim servo rings.** A 0.1 rad command step reaches ~50% after 1 tick, overshoots to ~130%
  on tick 2, settles by tick 4 (all joints). Full-gain per-tick control oscillates on this
  plant. Unknown whether the real STS3215 does this: check in the Task 7 step-response test
  and retune the MJCF servo if not. [**Later, 2026-11-27:** it doesn't. The real servo
  answers 2–3 ticks later, rises slowly with no overshoot and stops short
  (`docs/real-arm-characterization.md`). The fitted servo (`--actuator fitted|randomized`,
  v27 on) models that.]
- **Checked and fine:** time-limit truncation is bootstrapped (SB3 + our vec env); training
  and eval use the same sampler and observation code; jump-and-hold segments are 47% of
  training ticks, and a good controller (tuned DLS) spends ~10% of ticks holding within 5 mm,
  so holding practice exists.
- **Parked:** every reward term is cone-shaped at the target (non-zero slope at zero distance),
  which in theory favours bang-bang; a quadratic shape near zero would favour smooth
  convergence. Also, `flips_per_s` counts "don't care" joints (e.g. wrist roll when roll isn't
  weighted), which DLS leaves still.
- **Proposed v5:** tanh-squashed actions with gSDE (smooth, state-dependent exploration;
  SB3 `use_sde=True, squash_output=True`) and fixed action units (dq = a × 0.1 rad, then capped
  by the speed limit as in DLS). Run as a pair, so the action-units change is ablated from the
  start (user's call): v5a has both, v5b only gSDE + squashing.

## v5a: gSDE + tanh-squashed actions + fixed action units

- **Date:** 2026-11-22.
- **Goal:** stop the saturated bang-bang (see "Diagnosis after v4"): does a slope past ±1
  (tanh instead of clip), smooth state-dependent exploration (the arm can settle while
  exploring), and speed-independent action units let the policy learn to hold still?
- **Changes vs v4b:** `--sde` (SB3 `use_sde=True`, `squash_output=True`, `log_std_init=-2`,
  noise matrix redrawn once per 128-tick rollout); `--action-mode absolute` (dq = a × 0.1 rad,
  then capped at the speed limit by `limit_step`). Reward `v3_smooth`, observation `multi`, as
  v4b. Fresh network.
- **Config:** 8 workers × 16 envs, GPU, 40M steps, target_kl 0.02, side by side with v5b.
- **Reading the graphs:** with gSDE, `train/std` is the mean std of the noise *matrix* entries,
  not the action noise, so it isn't comparable with v1–v4. Use `env/action_change` (no longer
  ≈ 1.13σ when noise is smooth) and eval `flips_per_s` for jitter.
- **Status:** **diverged**, stopped at ~11M.
- **Results:** learned normally to ~5M (ep_rew −4500 → −1700, explained variance 0.75, KL
  ~0.03), then from ~6M `approx_kl` exploded (0.2 → 7 → 5,000), clip fraction rose to 0.4 and
  reward fell back to near-random (pos_err 140 → 310 mm). Eval never reached anything (0–2%).
- **Diagnosis (shared with v5b):** the pre-tanh means ran away (median |μ| 2.3, 16% of steps
  > 8, max 69): tanh is flat past ~3, so the ratchet from "Diagnosis after v4" came back.
  Past ~8 it breaks SB3's maths: PPO stores only the squashed action and recovers the Gaussian
  sample with atanh, but in float32 tanh(30) is exactly 1.0, clamped and inverted to ~8.3: a
  point 20+ σ into the tail of N(30, σ). There a 0.1 nudge of the mean changes the
  probability by ~e^8, so the PPO ratio and KL explode and those samples give garbage
  gradients. A known weak spot of `squash_output` with PPO (the SB3 zoo uses gSDE with PPO
  but without squashing).
- **Next:** keep gSDE, but apply tanh in the environment (SB3 sees a plain Gaussian on a ±3
  box and stores raw samples: exact log-probs), with the effort penalty on the pre-tanh value
  so the mean is pulled back toward 0 (like SAC's original pre-tanh mean regularization).

## v5b: gSDE + tanh-squashed actions (speed-relative action units)

- **Date:** 2026-11-22.
- **Goal:** ablation of v5a: how much of any improvement comes from gSDE + squashing alone?
- **Changes vs v5a:** `--action-mode relative` (dq = a × speed × 0.1 rad, as v1–v4).
- **Config:** as v5a.
- **Status:** **diverged**, stopped at ~11M.
- **Results:** same story as v5a, slightly later: best ~7.8M (ep_rew −1514, pos_err 140 mm),
  then KL 0.08 → 0.8 → 33,000 → 1.4e9, reward collapsed. Pre-tanh means: median 2.0, 22% of
  steps > 8, max 58. Same diagnosis as v5a. Neither run says anything about action units.

## v6a: gSDE + env-side tanh (effort on the raw action) + fixed action units

- **Date:** 2026-11-23.
- **Goal:** v5's intent without its divergence: does a squashed action with a restoring
  force against saturation stop the bang-bang?
- **Changes vs v5a:** no SB3 `squash_output`. Instead `--squash`: SB3 samples a plain Gaussian
  on a ±3 box (exact log-probs), the env executes tanh(raw), and the effort cost
  (0.05 × Σ raw²) is charged on the *raw* action, so a saturated output costs more the further
  out it sits (pulls the mean back unless being big pays). Rate penalty and `prev_action` use
  the executed tanh action. `--sde` (gSDE, `log_std_init` −2), `--action-mode absolute`, reward
  `v3_smooth`, observation `multi`.
- **Config:** 8 workers × 16 envs, GPU, 40M steps, target_kl 0.02, side by side with v6b.
- **Watch:** `approx_kl` must stay ~0.03 (v5 blew up from ~6M); eval `flips_per_s`, `held_pct`.
- **Status:** finished, 40M.
- **Results (40M):** eval reached 8%, **held 0%**, median final 38 mm, **flips 12.9/s (lowest
  yet; v3–v4: 17–28)**; square 36 mm, overhead 45 mm RMS. KL ~0.027 throughout: **the
  env-side tanh fixed v5's divergence.** gSDE std 0.135 → 0.034; action_change 0.80 → 0.20.
- **Observations:**
  - **Saturation is gone.** At 3 mm error, 0–29% of pre-tanh means are past ±1 (v6b: 46–96%);
    end-of-episode steps are 17–34 mrad (v6b, v3b: ~100, i.e. pinned at the limit).
  - **Fast but stalls ~4 cm out.** Median distance on feasible problems, home start:
    61 mm at 0.5 s (DLS 83), 41 at 1 s, then ~35–44 mm for the remaining 7 s; closest
    approach 12 mm (DLS reaches 1 mm by 2 s). It isn't short of large outputs.
  - **Cause: an output bias that doesn't vanish at the target.** With the arm still at the
    target, the commanded hand motion is ~13–15 mm/tick at 1, 3 and 10 mm error alike (mostly
    sideways), while the pull toward the target is only ~0.25 × error per tick. The arm
    settles where pull ≈ bias: ~0.25 e ≈ 10–15 mm → e ≈ 4–6 cm, and wanders there (9 mm/tick,
    ~50% sign flips). DLS has zero bias by construction (dq = J⁺e = 0 at e = 0). Chicken and
    egg: the policy rarely gets within a centimetre, so it never gets the data to learn
    "output exactly 0 here". [**Later:** confirmed by v11–v13: the zero-bias actor
    removed the parking. And on 2026-12-04, v30 (a plain MLP again, but with clean advantages
    from the switch option and clean error inputs) no longer parks, so the chicken-and-egg
    could also be broken by a cleaner training signal.]

## v6b: gSDE with the old clip (no squashing), fixed action units

- **Date:** 2026-11-23.
- **Goal:** ablation of v6a (user's question: gSDE without squashing?): is smooth exploration
  alone enough, or is the tanh + raw-effort restoring force what matters? This is the SB3 zoo
  setup (gSDE with PPO, actions clipped to ±1).
- **Changes vs v6a:** no `--squash` (actions clipped to [−1, 1], effort on the clipped action).
- **Config:** as v6a.
- **Status:** finished, 40M.
- **Results (40M):** eval reached 6–8%, **held 0%**, median final 37–45 mm, **flips 29/s**
  (worst yet); square 40 mm, overhead 90 mm RMS. KL fine (~0.025).
- **Observations:** saturated bang-bang is back: 46–96% of means past ±1 near the target,
  every joint pinned at ±100 mrad at episode end, 83–99% sign flips per tick. **gSDE alone
  does not fix it; the squash + raw-effort restoring force is what removes saturation**
  (answers the v6a/v6b ablation).

## v7a: v6a + close-in practice, 80M

- **Date:** 2026-11-23 (overnight).
- **Goal:** break the chicken-and-egg behind v6a's ~4 cm stall: give the policy lots of
  ticks near the target, where its ~1 cm/tick output bias costs reward, so it can learn to
  output ~0 there.
- **Changes vs v6a:** `--near`: 30% of segments (`sampling.P_NEAR`) are holds at a target a
  few cm from the arm's current pose (current joints + random nudge up to 0.1 rad per joint,
  re-drawn until valid; never mixed). With DLS driving, this raises ticks within 2 cm from 45%
  to 67% and within tolerance from 20% to 48%; no change in env speed. 80M steps (user: run
  longer, from scratch, to be clean).
- **Config:** 8 workers × 16 envs, GPU, 80M steps, target_kl 0.02, `--sde --squash
  --action-mode absolute`, reward `v3_smooth`, obs `multi`. Side by side with v7b.
- **Relaunched** 2026-11-23 ~03:00 after the first launch hung for 55 min at 0 steps (see
  Infrastructure notes: near-target sampler loop).
- **Status:** **killed by the kernel OOM killer at ~53M** (04:50; my test run on top of two
  training runs, see Infrastructure notes). No model.zip; the deployable policy is the last
  periodic eval export (~52M), saved as `policies/v7a.npz`.
- **Results (52M):** best so far at reaching. Eval reached 30–58% (noisy, rising), **held 0%**,
  median final 24–33 mm, flips 18–20/s; square 24–29 mm, overhead 27–46 mm RMS. Training
  success 0.9–1.5% (v6a ~0.05%), ep_rew −4100 → −270.
- **Observations:**
  - **Close-in practice helps:** at matched steps it is clearly ahead of v6a (26M: median
    25–38 mm vs ~50; reached up to 32% vs 0–14%), and it was still improving at 52M.
  - **But pan and wrist roll saturate at the raw bound.** Mid-run probe (26M), 1 cm hold: raw
    pan output flips sign every tick at magnitude 3–11, wrist roll ±5. Episode ends: pan and roll
    pinned at ±99.5 mrad with ~100% sign flips; bias at the target ~25 mm/tick. SB3 clips the
    raw action to ±3 before the env charges the raw-effort penalty, so past 3 the penalty is
    flat (see v8). At 52M pan/roll steps were 57 mrad median, 75–86% flips: still there.

## v7b: v6a's exact setup, 80M (control)

- **Date:** 2026-11-23 (overnight).
- **Goal:** control for v7a, and for the user's question "is 40M just too short?": v6a's
  setup, 80M steps in total.
- **Changes vs v6a:** none; trained further. First launched from scratch, but with the same
  seed the simulation is deterministic and it reproduced v6a's numbers digit for digit, so
  the first 40M were a pure replay. Relaunched as **v6a resumed for 40M more**
  (`--resume runs/v6a --steps 40000000`, curves start at 40M): same result, ~50 min sooner.
- **Config:** as v7a without `--near`.
- **Status:** stopped at 66M (question answered).
- **Results (40M → 66M):** no improvement. Eval reached 4–22% (noisy, no trend), held 0%,
  median final 34–49 mm, flips 10–15/s; approach curve at 64M: 59 mm at 0.5 s, 37 at 1 s,
  then 38–44 mm to the end. gSDE std 0.034 → 0.021, action_change ~0.21 flat.
- **Observations:** v6a's setup has plateaued; **training longer is not the fix.** The output
  bias at the target is still ~14 mm/tick (sideways 13.9 × 1 mm).

## v8: v7a + wider raw bound (10) — branch `experiments`

- **Date:** 2026-11-23 (overnight, run autonomously).
- **Goal:** restore the restoring force. Mid-run probe of v7a (26M) on a simple 1 cm hold:
  the raw pan output flips sign every tick at magnitude 3–11, wrist roll at ±5, from the very
  first tick; at episode ends pan and roll are pinned at ±99.5 mrad (tanh(3) × 0.1) with ~100%
  sign flips, and the bias at the target is ~25 mm/tick. Cause: SB3 clips the raw action to
  the ±3 action-space bound *before* the env charges the raw-effort penalty, so any mean past
  3 costs the same as 3: the flat zone is back, just moved out to ±3.
- **Changes vs v7a:** `--raw-bound 10`: the action space is ±10, so the effort penalty
  0.05 × raw² keeps rising up to 5/tick per joint (raw 8 costs 2.75 more than raw 3; with
  bound 3 they cost the same). Exported policies now save their bound (older ones default
  to 3).
- **Config:** as v7a (`--sde --squash --near --action-mode absolute`, reward `v3_smooth`,
  obs `multi`), 8 × 16 envs, up to 80M, side by side with v7a (clean A/B: only the bound
  differs).
- **Status:** stopped at ~49M (question answered; slot needed for v10).
- **Results (48M):** eval reached 4–32% (no trend after ~16M), **held 0%**, median final
  22–38 mm, flips 18–26/s; square 22–49 mm, overhead 35–62 mm RMS. Training: ep_rew −180,
  pos_err 65 mm (best training numbers so far), KL creeping up to 0.043.
- **Observations:** **the wider bound fixes the raw saturation** (1 cm hold at 24M: raw outputs
  0.1–0.4 instead of v7a's 3–11) **but not the stall or the jitter.** The hand still walks from
  5 to 30 mm in 6 ticks: with linear units a "small" output of 0.2 is 20 mrad (~6 mm/tick),
  and the network can't hold outputs within ~0.02 of zero. Not better than v7a at eval.

## v9: v8 + cubic action curve — branch `experiments`

- **Date:** 2026-11-23 (overnight, run autonomously).
- **Goal:** make holding still easy to represent. Probe of v8 at 24M, 1 cm hold: raw outputs
  are now small (0.1–0.4: the wider bound fixed the saturation), yet the hand walks from 5 to
  30 mm in 6 ticks. With linear units an output of 0.2 is 20 mrad, ~6 mm of hand motion per
  tick; holding still needs outputs within ~0.02 of zero for every pose, and the network's
  error there is ~0.2.
- **Changes vs v8:** `--action-mode cubic`: dq = a³ × 0.1 rad (then capped by the speed limit),
  an "expo" curve like an RC transmitter's. a = 1 is still full speed; a = 0.5 → 12.5 mrad,
  a = 0.2 → 0.8 mrad (~0.25 mm at the hand). Exploration noise gets the same fine scale
  near zero.
- **Config:** as v8 (`--sde --squash --near --raw-bound 10`, reward `v3_smooth`, obs `multi`),
  8 × 16 envs, up to 80M, side by side with v8.
- **Results so far (22M):** **flips 0.0/s from 10M on: the first policy with no jitter at
  all.** But eval reached 0–2%, median final 43–59 mm: it parks ~4–5 cm short and sits still
  (0.03 mm/tick, steps ~0.1 mrad). Gain toward the target is 0–5% of the error per tick at
  every distance up to 6 cm. Bias at the target ~2.6 mm/tick (v7a/v8: 14–25).
- **Diagnosis:** the cubic's slope is zero at a = 0. With exploration noise the effective
  slope is ~3σ², which vanishes as gSDE shrinks σ: once the policy outputs ~0 near targets,
  neither noise nor gradient can teach it to output more. A flat zone in the middle instead
  of at the edges. Left running as the comparison for v10.
- **Status:** stopped at ~44M (06:25). No change from 22M: reached 0–6%, held 0%, median final
  34–60 mm, flips 0.0/s throughout.

## v10: v9 with the "expo" blend (10% linear + 90% cubic) — branch `experiments`

- **Date:** 2026-11-23 (overnight, run autonomously).
- **Goal:** keep v9's smoothness (no jitter, tiny bias) without its dead zone.
- **Changes vs v9:** `--action-mode expo`: dq = (0.1 a + 0.9 a³) × 0.1 rad, capped by the speed
  limit (RC-transmitter expo). Slope at a = 0 is 0.1 (10× finer than linear, but never zero);
  a = 0.2 → 2.7 mrad (~0.8 mm at the hand; linear 20, cubic 0.8); a = 1 → full speed.
- **Config:** as v9, up to 80M, side by side with v9.
- **Results so far (20M):** parks like v9: eval reached 0–16%, held 0%, median final 32–50 mm,
  flips 0–2.6/s; approach 66 mm at 0.5 s, 46 at 1 s, then flat at ~47 mm.
- **Diagnosis (revises v9's): it is the bias/gain ratio, not the curve's slope.** At the
  target, v10's raw outputs are *not* ~0 (median 0.3–0.5), and mostly not aimed at the target:
  the sideways part of the motion is 0.15–0.18 × the error, the part toward it 0.04–0.09. A
  monotonic action curve squeezes the useful (error-driven) output and the useless
  (pose-driven) bias by the same factor, so their ratio, which sets where the arm parks, barely
  changes (v8 linear: ~5 cm, v10 expo: ~4.5 cm). The curve slowed the drift (hence no jitter),
  it didn't make the policy more accurate.
- **Next (not started; architecture decision for the user):** make zero error give exactly
  zero output by construction, e.g. (a) the network outputs a gain matrix that multiplies the
  weighted error vector (a learned, pose-dependent "J⁺"), or (b) a = f(obs) − f(obs with the
  error channels zeroed). Both need a custom SB3 policy. Kept running meanwhile.
- **Final results (80M):** no further progress after ~25M. Eval reached 4–22% (noisy, no
  trend), **held 0%**, median final 27–42 mm (final eval 36 mm), flips 0–5/s (mostly 1–2),
  square RMS 23–41 mm, circle RMS 46–70 mm. Exported as `policies/v10.npz` (model.zip saved).
  Confirms the diagnosis above: a smooth action curve buys low jitter but not accuracy; more
  training doesn't move the parking distance.

## v7a_rerun: v7a's exact config, seed 0, 80M

- **Date:** 2026-11-23 (launched 06:25, autonomously).
- **Goal:** a complete best-so-far run. v7a was the best reacher (52M: reached up to 58%,
  median 24 mm) but was OOM-killed at 53M with no checkpoint. Same seed and config replay it
  exactly (deterministic), then continue to 80M, giving a resumable model.zip and a final
  policy for the report and the real-arm tests.
- **Config:** identical to v7a (`--sde --squash --near --action-mode absolute`, default raw
  bound 3, reward `v3_smooth`, obs `multi`, 8 × 16 envs). Run from branch `experiments`,
  whose defaults reproduce `impl`'s behaviour exactly.
- **Results (80M, finished 09:10):** replay was exact up to v7a's death (52M eval identical:
  58%, 24.4 mm). After that it **plateaued; the 58% at 52M was a lucky spike, not a trend.**
  52–80M: eval reached 6–38% (typically 20–34%), **held 0%**, median final 25–37 mm
  (typically ~28), flips 16–20/s (pan/roll thrash never went away), square RMS 22–48 mm,
  circle RMS 27–46 mm. Final export `policies/v7a_rerun.npz` (reached 26%, 32 mm) plus a
  resumable `model.zip`. The 52M eval export (`policies/v7a.npz`) remains the best single
  snapshot, but it is a lucky draw, so quote the plateau (~30% reached, ~27 mm) in the report.
- **Takeaway:** close-in practice is the best setup so far, but it too parks 2–3 cm out and
  never holds, consistent with the bias/gain diagnosis under v10. Longer training doesn't fix
  it (third run to show this, after v7b and v10).

## v11: v7a's config + zero-bias actor — branch `experiments`

- **Date:** 2026-11-23.
- **Goal:** test the bias/gain diagnosis directly. If the parking (2–5 cm, held 0%) and the
  near-target jitter come from the network's non-zero output at zero error, an actor that is
  exactly 0 there should hold targets and stop flipping. The user is sceptical; it's an
  experiment. Design: `docs/superpowers/specs/2026-11-23-zero-bias-policy-design.md`.
- **Changes vs v7a_rerun:** `--zero-bias` only. Action mean = out(L(x)) − out(L(x₀)), x₀ = the
  observation with its 15 pose-error entries at their normalized zero (refreshed from
  VecNormalize each rollout by `ZeroErrorSync`). gSDE noise still uses L(x). Everything else is
  identical, so v7a_rerun (same seed) is the control.
- **Config:** `--obs multi --reward v3_smooth --sde --squash --near --action-mode absolute
  --zero-bias`, raw bound 3, 8 workers × 16 envs, GPU, 80M steps, target_kl 0.02, seed 0.
- **Success looks like:** eval held % above 0; median final error well under v7a_rerun's
  ~28 mm; flips/s well under its ~17. Possible failure modes to watch: slow learning (the
  difference of two forward passes may start out tiny, so early actions are small), tracking
  lag on the moving shapes (no error, no motion, as with DLS), or instability if the learned
  gain gets too high for the servo lag (oscillation around the target rather than parking).
- **Interim (22M):** ahead of v7a_rerun (same seed) almost throughout: 18M reached 44% vs 10%,
  20M 42% vs 24%, **22M 60% reached** (best eval of any run), median 26 mm, flips ~15/s vs
  ~22. Held still 0%. Probe of the 22M export: it **reaches and then leaves**. Over 50
  problems from home it got within tolerance on 30 (usually in 1–4 s), then spent only 1–5%
  of the remaining time within tolerance, wandering out to 30–80 mm. Started *exactly on* a
  reachable target, the 0.2–0.4 mm leftover error grows ~2× every tick or two (e.g. 0.2 →
  0.3 → 0.4 → 0.6 → 1.5 → 12 mm by tick 10). So the false parking point is gone, but the
  true one (the target) is **unstable**: near it, mean ≈ gain × error, and the learned gain
  pushes away. Likely untrained there: near practice spans 0–5 cm, and the ±0.005 rad joint
  noise in training (~1–2 mm at the hand) means it never saw clean sub-mm errors. Left
  running: still improving fast. [**Later:** the instability was cured by the expo
  action curve in v13 (10× less gain near zero), not by cleaner inputs. v29's clean error
  inputs (2026-12-04) didn't improve holding.]
- **Interim (24–56M):** plateau, reached 18–54%, median 21–35 mm, flips 13–15/s, square RMS
  down to 17–20 mm (best of any run). `std` shrinking ~2× faster than v7a_rerun's (0.020 vs
  0.049 at 36M). First holds: 2% at 32M and 48M, then **10% at 56M** (5 of 50). Two of those
  are DLS-like: 0.0–0.1 mm with 0–3 flips/s (first policy ever to *settle* on a target); the
  others sit on target but dither (21–29 flips/s). **4 of the 5 held targets have full tilt
  weight** (~22% of the benchmark): fits the v12 hypothesis that the guarantee only bites
  where every error entry can actually reach zero.
- **Results (80M, finished 13:56):** plateau from ~25M with slow gains. Last 10M: eval
  reached 24–38%, **held 0–6% (non-zero in 9 of the last 13 evals from 56M on; no plain-MLP
  run ever held in eval)**, median final 27–35 mm, flips 13–17/s, square RMS 19–25 mm (best
  13 mm at 60M; tuned DLS ~11), circle 31–45 mm. vs the control v7a_rerun (52–80M):
  reached typically 20–34%, held 0%, median ~28 mm, flips 16–20/s, square 22–48 mm. So:
  real holds (some DLS-like: 0.1 mm, 0–3 flips/s), less jitter, better tracking; the median
  error is *not* better. Saved: `policies/v11.npz`, `runs/v11/model.zip`.
- **Observations:** the zero-bias actor removed the false parking point (v1–v10's failure)
  but the target itself is only weakly stable: it often reaches and leaves, or dithers on
  target. Holds concentrate on full-weight targets (4 of 5 at 56M). `std` collapsed ~2×
  faster than the control's (0.020 vs 0.049 at 36M), plausibly because at the target the
  mean is 0 but gSDE noise isn't, so noise there is pure cost; less exploration then means
  slow learning of the near-target gain.
- **Next:** v12 (weighted angle errors, `multi_w`) tests the full-weight concentration. If
  it also plateaus with σ collapsing, try an entropy bonus or a σ floor. Training never shows
  clean sub-mm errors (±0.005 rad joint noise ≈ 1–2 mm), a candidate cause of the unstable
  near-target gain. [**Later:** v13's expo curve fixed the unstable gain. The entropy
  bonus was tried much later (v22_ent, 2026-11-26): it held σ up but gave no clear gain.]

## v12: v11 + weighted angle errors in the observation (`multi_w`) — branch `experiments`

- **Date:** 2026-11-23, launched ~14:20 after v11 ended (WSL memory raised 9.1 → 13.9 GB),
  side by side with v13.
- **Goal:** make v11's guarantee cover the targets it currently misses. v11 is exactly still
  only when *all five* error entries are zero, but the tilt errors are fed unweighted. On a
  target with tilt weight 0 or 0.1 the arm can be on the position at another tilt; those
  entries then aren't zero and the network has to *learn* to ignore them, the same kind of
  learned cancellation that failed before. That's ~3 in 4 benchmark targets (only 52 of 240
  have both weights 1). Spotted by a side agent's review.
- **Check before launching (v11 @ 10M, 240 problems from home):** no gap yet between
  full-weight (40 mm) and position-only (39 mm) targets; v11 doesn't get close enough
  anywhere for the guarantee to bind. So the test is whether `held` > 0 appears only on
  full-weight targets in v11 but on all kinds in v12.
- **Changes vs v11:** `--obs multi_w`: pitch/roll errors (raw, 5 cm and 8 cm tanh views)
  multiplied by their weights. Weight 0 → tilt invisible, exactly still once the position
  matches; weight 0.1 → still only at the exact tilt, so it keeps easing toward it (as DLS
  does). Mixed targets still can't reach zero error (also true of DLS).
- **Config:** as v11 (`--reward v3_smooth --sde --squash --near --action-mode absolute
  --zero-bias`, raw bound 3, 8 × 16 envs, GPU, 80M, seed 0) with `--obs multi_w`.
- **Results (80M, finished ~17:00):** much like v11. Eval peaked at 44–46M (reached 64–66%,
  held 12–18%), then slid: last 10M reached 26–48%, held 4–12%, median 18–29 mm, flips
  10–13/s, square RMS 24–34 mm, circle 50–79 mm. `std` 0.012 at the end (v11: 0.010).
  Saved: `policies/v12.npz`, `runs/v12/model.zip`.
- **Reach benchmark** (all 500 problems, from home, speed 1.0; same settings for every row):

  | | reached | held | median final | flips/s | held: position-only / partial / full |
  |---|---|---|---|---|---|
  | tuned DLS | 86.6% | 86.2% | 0.0 mm | 0.0 | 97 / 92 / 90% |
  | v7a_rerun (control) | 23.6% | 0.2% | 31 mm | 16.3 | 0 / 0.4 / 0% |
  | v11 | 20.4% | 1.2% | 30 mm | 14.8 | 0 / 0.8 / 1.8% |
  | v12 | 20.6% | 4.8% | 29 mm | 10.1 | **17.9** / 5.2 / 0.9% |

- **Observations:** the `multi_w` hypothesis holds in the narrow sense: v11's few holds were on
  full-weight targets, v12's are mostly on position-only ones (17.9% held there, 2.2 flips/s,
  0.1 mm when held), which only the weighted errors can make exactly still. But it didn't fix
  the overall problem: held stays low and jitter stays ~10/s, so the unstable near-target gain
  (v11's diagnosis) is still there. v13 (same + expo) is the comparison that answers it.
- **Next:** see v13.

## v13: v12 + expo action curve — branch `experiments`

- **Date:** 2026-11-23, launched ~14:20 side by side with v12.
- **Goal:** test the output dynamic range (user's idea). With linear `absolute` units,
  holding within 1 mm needs outputs of ≲0.004 out of ±1, while big moves need ~1: a ~250:1
  range from one linear output. The observation already has magnified error views (1 cm,
  8 cm); the action side had nothing. v9/v10 tried curves on the plain MLP and only slowed
  the drift, because the curve squashed the bias and the gain alike. With zero-bias there is
  no bias to squash, so a curve now purely gives finer control near zero. It may also damp
  v11's unstable near-target gain: expo's slope at 0 is 10× shallower, so the same network
  has 10× less gain close in, with full speed unchanged far away.
- **Changes vs v12:** `--action-mode expo`: dq = (0.1·a + 0.9·a³) × 0.1 rad, capped by the
  speed limit (as v10).
- **Config:** as v12 (`--obs multi_w --reward v3_smooth --sde --squash --near --zero-bias`,
  raw bound 3, 8 × 16 envs, GPU, 80M, seed 0) with `--action-mode expo`.
- **Watch for:** a slow last few millimetres (the network must learn to output larger
  values close in); compare v12 vs v13 held %, flips/s and time to reach.
- **Results (80M, finished ~17:10): best policy so far, by a wide margin.** Slow start
  (reached 0–24% to 38M, held ≤8%) with near-zero jitter from the start (flips 0–4.5/s,
  0.0 from 50M on). Then held climbed with reached: 22% at 50M, 52% at 62M, 56–60% at
  78–80M. Final eval: reached 66%, held 58%, median 1.8 mm, flips 0.0, square RMS 15.8 mm,
  circle 57 mm. Still rising at the end (reached 42% → 68% over 50–80M). `std` 0.010.
  Saved: `policies/v13.npz`, `runs/v13/model.zip`.
- **Reach benchmark** (as in v12's table):

  | | reached | held | median final | t_reach | flips/s | held: position-only / partial / full / mixed |
  |---|---|---|---|---|---|---|
  | tuned DLS | 86.6% | 86.2% | 0.0 mm | 1.13 s | 0.0 | 97 / 92 / 90 / 61% |
  | v12 | 20.6% | 4.8% | 29 mm | 1.57 s | 10.1 | 18 / 5 / 1 / 2% |
  | **v13** | **63.0%** | **57.2%** | **1.8 mm** | 1.27 s | **0.0** | 72 / 63 / 59 / 34% |
  | v13, random start | 58.8% | 52.8% | 3.4 mm | 1.35 s | 0.0 | 64 / 59 / 52 / 30% |

- **Where v13 misses** (406 non-mixed problems, 149 not held at the end; probe script in the
  session scratchpad, `misses.py`): only 23 reached-then-lost (v12: 69), so the leak from
  the target is mostly closed. Final position error of the misses: 35 under 10 mm, 32 at
  10–20 mm, 82 beyond 20 mm. The far misses cluster where DLS also struggles: 57% are
  behind the base (x < 0; only 1% of held targets are), and they sit close to the base and
  high (median radius 16 cm, z 40 cm, vs 27 cm and 28 cm for held targets). The near misses
  mostly still carry a tilt error over 5° (35 of the 64 at 5–20 mm), so they're orientation
  misses as much as position misses.
- **Observations:**
  - **Zero-bias and expo work as a pair.** v11 → v12 barely moved; v12 → v13 (only the
    action curve changed) took held from 5% to 57% and jitter from 10/s to 0. The fit to
    the diagnosis: zero-bias puts the resting point exactly on the target, but with linear
    units the near-target gain was too high for the servo lag, so that point was unstable
    (v11's "reaches and leaves"). Expo's slope at 0 is 10× shallower, which turns the same
    network's gain near zero down by 10× and makes the resting point stable. Without
    zero-bias (v10), expo only slowed the drift toward the false resting point.
    [**Later, 2026-12-04:** v30 (expo without zero-bias, clean error inputs, switch option)
    doesn't park, so zero-bias is no longer what makes it accurate. It still makes it still:
    v30 shakes while holding far more than its zero-bias twin v29.]
  - Reaching, not holding, is now the gap to DLS (63% vs 87%), plus the moving targets:
    the overhead circle got *worse* (55–82 mm late in training, vs v11's 31–45 mm), while
    the square improved (15–16 mm; tuned DLS ~11). The overhead circle runs through the
    near-singular region where the far misses also are.
  - The "slow last centimetre" worry is only partly borne out: median time to reach (1.27 s)
    is faster than v11/v12's, but ~35 misses end 5–20 mm out. Not yet checked whether they
    are still creeping in when the episode ends.
- **Next:** pick one simplest next step from the candidate list (being discussed). Options
  that fit the miss breakdown: continue v13 (still rising at 80M), more envs per update,
  near-limit / behind-the-base training targets for the far misses.

## v14: v13 with bigger rollouts and minibatches (8 × 32 envs, minibatch 8,192), 160M — branch `experiments`

- **Date:** 2026-11-23, launched ~18:05 side by side with v15.
- **Goal:** do less noisy gradient steps help? The near-target signal is faint and v13 was still
  rising at 80M. PolicyIK used 6× more data per update than us (98k vs 16k), which may be part
  of how it got sub-mm precision. (Written before launch: "for a similar number of gradient
  steps, ~260k vs ~195k". Wrong, see the correction below: we take ~25–35k.)
- **Changes vs v13:** 8 workers × 32 envs (was 8 × 16), so each update collects 32,768
  transitions instead of 16,384; minibatch 8,192 (was 4,096), so each update still has
  4 minibatches per pass and the same number of gradient steps, each averaging twice the data
  (originally written as "40 steps per update"; it's ~5–7, see the correction). 160M steps =
  ~4,900 updates, the same count as v13's 80M. Learning rate unchanged (3e-4), even though
  less noisy steps could take a bigger one, to keep the comparison clean. Also new for every
  run from here: a policy saved at each eval (`runs/<name>/checkpoints/<steps>.npz`).
- **Throughput test (two runs at once, v13 config, 1M steps each):** 8 × 16 → 7,840 steps/s
  per run, 8 × 32 → 9,240 (+18%), 8 × 64 → ran out of memory (stopped at 138 MB free).
  So an update takes 3.5 s instead of 2.1 s (1.7×): about 60% as many updates per hour. Peak
  memory with two 8 × 32 runs (and the playground open): 11.3 of 13.9 GB.
- **Config:** `--obs multi_w --reward v3_smooth --sde --squash --near --action-mode expo
  --zero-bias --workers 8 --envs-per-worker 32 --batch-size 8192 --steps 160000000`, raw bound 3,
  GPU, target_kl 0.02, seed 0. Expected ~4.8 h.
- **Compare with v13 at equal updates** (v14 at 2× v13's step count) for "does cleaner data
  per step help?", and at equal wall-clock time for "is it worth it?". If v14 is still rising
  at 160M, continue it with `--resume`.
- **Interim (52M, 19:30): ahead of v13 per environment step, with half the updates.**
  Predicted wrong: I expected equal or slower learning per step (half the updates for the
  same data). Evals (reached / held / median): 16M 58/16%/23 mm vs v13 22/6%/25 mm; 32M
  58/32%/10 mm vs 24/4%/21 mm; 44M 62/48%/5 mm vs 46/12%/13 mm; 52M 56/42%/11 mm vs
  48/36%/10 mm. Updates by 52M: 1,585 vs 3,172. `std` identical at 52M (0.0168 vs 0.0167),
  `approx_kl` ~0.03 in both (the KL stop), clip fraction 0.16 vs 0.14. Reading: both are
  KL-limited, so each update moves the policy by about the same amount; with less noisy
  minibatches more of that movement points somewhere useful. Caveats: one seed each, v13
  started unusually slowly, 50-problem evals are noisy, and it may be "faster", not "higher".
- **Correction: the KL stop cuts almost every update short.** The saved models count passes
  started (SB3's `_n_updates`; not sent to TensorBoard): v13 2.02 of 10 per update (v11 and v12
  2.02, v10 1.99, v7a_rerun 2.26). So a typical update does one full pass (4 minibatches),
  then stops early in the second: ~5–7 gradient steps, not 40. v13 took ~25–35k gradient steps
  in total, not ~195k (PolicyIK: ~260k). No data is wasted (every transition is used once);
  passes 3–10 never happen. Likely cause: KL grows like (Δmean / σ)², and σ is down to
  0.01–0.02, so at lr 3e-4 a few steps use up the 1.5 × 0.02 budget. A lower or adaptive
  learning rate would spread that budget over more, smaller, averaged steps.
- **Results (160M, finished 22:29, 4 h 27 min): bigger minibatches win; more training doesn't.**
  Evals plateaued at ~80–100M (held 62–64%) and drifted slightly down after (56–62%), while
  `ep_rew_mean` kept rising (40 → ~100 from 80M to 140M) and `std` kept falling (0.013 →
  0.0087). Passes per update 2.06 of 10 (v13 2.02): still KL-limited throughout. Final eval:
  reached 74%, held 60%, median 1.4 mm, flips 0, overhead circle 25 mm (it swings between 24
  and 55 mm from one eval to the next). Saved: `policies/v14.npz`, `runs/v14/model.zip`, a
  checkpoint every 2M steps in `runs/v14/checkpoints/`.
- **Reach benchmark** (home start, speed 1.0 unless noted; v14 checkpoints benchmarked to
  line up with v13; "behind base" = the reachable targets with x < 0, n = 51):

  | | env steps | updates | wall time | reached | held | median final | behind base: reached / held |
  |---|---|---|---|---|---|---|---|
  | tuned DLS | | | | 86.6% | 86.2% | 0.0 mm | – / 51.0% |
  | v13 | 80M | 4,883 | 2 h 50 min | 63.0% | 57.2% | 1.8 mm | – / 3.9% |
  | v14 @ 80M (same env steps) | 80M | 2,441 | ~2 h 15 min | 71.4% | 60.6% | 0.7 mm | 9.8 / 7.8% |
  | v14 @ 102M (same wall time) | 102M | 3,113 | 2 h 50 min | 71.0% | **65.8%** | 0.5 mm | 9.8 / 7.8% |
  | v14 (same updates) | 160M | 4,883 | 4 h 27 min | 69.8% | 60.2% | 1.1 mm | 7.8 / 2.0% |
  | v14, random start | 160M | | | 63.6% | 55.6% | 1.6 mm | 7.8 / 5.9% |

  With 500 problems one standard error is ~2 points, so the three v14 rows are about equal
  (102M's 65.8% held is the best single number, but only ~2 SE above the others). Overhead
  circle (`apps/trace.py --scenario overhead`, 3 laps): 33 mm (v13 66, naive DLS 49, tuned
  DLS 8.8). Circles moved back to x = 0 and x = −4 cm: 57 and 75 mm (v13 56 and 67; tuned DLS
  ~18 and ~30).
- **Where v14 misses** (`misses.py`, 367 non-mixed targets): 141 not held (v13 149), far misses
  beyond 2 cm 66 (v13 82), 68% of them behind the base. But reached-then-lost doubled: 45
  (v13 23). The reached-minus-held gap is 9.6 points (v13 5.8).
- **Observations:**
  - **Less noisy minibatches help, and the "is it worth it" answer is yes.** At v13's wall
    time v14 is ahead on every row (held 66% vs 57%), and at v13's env-step count it's
    ahead with half the updates. Both runs are KL-limited (~2 passes per update), so each
    update moves the policy about the same distance; averaging twice the data per step
    points that distance somewhere more useful. (One seed each, so this is suggestive.)
  - **Doubling training didn't raise the plateau.** Between 100M and 160M, reaching is flat,
    holding slips a little, and the leak from the target grows (reached-then-lost 23 → 45).
    The training reward kept rising over the same stretch, so the policy is improving at
    something the benchmark doesn't count (smoothness, moving targets, faster arrival) or
    trading a little holding for it. "More of the same training" is used up near 100M.
    [**Later:** these rows are single checkpoints on the committed set. Neighbouring
    checkpoints were later found to swing 5–7 points (review 2026-11-26), so a plateau this
    flat can't be read from them. Longer runs differed: v22_long gained 18 points from 160M
    to 260M, v26_long only 1.8 from 160M to 480M (within noise).]
  - Behind the base is unchanged (1–4 of 51 held) and jittery (11–14 flips/s there vs 0
    elsewhere). Hypothesis, not checked: close to the base axis and high, small joint moves
    swing the gripper a lot (big Jacobian), so the near-target gain is high again and the
    resting point becomes unstable, like v11's "reaches and leaves". *Checked after v15: wrong.* The
    gain there is lower, not higher, and often points the wrong way; see "Gain probe" in v15's
    entry.
- **Next:** make 8 × 32 envs / minibatch 8,192 the default and train ~100M rather than 160M.
  The remaining gap to DLS is holding and the behind-the-base region. For holding, the
  parked "finer precision window + holding reward" candidate fits the doubled
  reached-then-lost count. Also an adaptive learning rate (the KL stop is still cutting every
  update to ~2 passes). [**Later:** the holding window and bonus became v18/v19; the
  adaptive rate became v31/v32 (2026-12-04).]

## v15: v14 + training targets from the full joint range — branch `experiments`

- **Date:** 2026-11-23, launched ~18:05 side by side with v14.
- **Goal:** reaching behind the base. v13 holds 4% of benchmark targets behind the base
  (x < 0), and 0% of those more than 10 cm behind (tuned DLS: 51% and 33%), and its far
  misses cluster there and high near the base axis. In the playground (user, 2026-11-23) v13
  *tries* the base swing on an overhead circle near x ≈ 0 but does it badly, and "wigs out"
  further back. The 90% margin removes about a third of behind-the-base training targets (15%
  of all targets vs 22% at the full range) and over half of the low ones (0.75% vs 1.66% for
  x < −10 cm, z < 20 cm); the shoulder pan is the most common joint cut off (24% of
  behind-the-base poses need it past 90%). See "Targets near the joint limits" below.
- **Doubt going in:** the benchmark's behind-the-base targets are all drawn at margin 0.9, the
  same as v13's training, and v13 still fails them, so the margin is probably not the main
  cause. With random starts, v13 holds 2 of 8 behind-the-base targets when it starts behind
  the base, and 2 of 43 when it starts in front: the hard part looks like the detour (error
  first grows, then shrinks), against a ~3 s reward horizon (γ 0.99) and σ ≈ 0.01. If v15's
  behind-the-base held % barely moves, that supports the detour/exploration explanation.
- **Changes vs v14:** `--limit-margin 1.0`: training start poses, targets and near targets
  come from the full joint range. The benchmark and evals keep 0.9, so numbers stay comparable.
- **Config:** as v14 plus `--limit-margin 1.0`.
- **Watch:** the new "behind base, reachable" row of `apps/eval_reach.py` (v13 4%, DLS 51%),
  far misses, the overhead circle; and that the rest doesn't get worse (more training time
  spent on hard targets).
- **Results (160M, finished ~22:30): the harder training mix costs nothing, and helps a little
  behind the base.** Training reward is lower throughout (−30 at the end vs v14's ~90): the
  full-range targets are harder, so the two aren't comparable. Evals (which use margin 0.9)
  rose more slowly than v14's to ~70M, then kept climbing to 120–130M (held 68–70%) where
  v14 had already flattened, and ended at reached 74%, held 62%, median 0.1 mm. Passes per
  update 2.09. `std` 0.0093. Saved: `policies/v15.npz`, `runs/v15/model.zip`, checkpoints.
- **Reach benchmark** (speed 1.0; n = 51 behind-the-base targets):

  | | reached | held | median final | t_reach | flips/s | behind base: reached / held / median final |
  |---|---|---|---|---|---|---|
  | tuned DLS | 86.6% | 86.2% | 0.0 mm | 1.13 s | 0.0 | – / 51.0% / – |
  | v14, home | 69.8% | 60.2% | 1.1 mm | 1.23 s | 0.0 | 7.8 / 2.0% / 89 mm |
  | **v15, home** | **72.6%** | **63.8%** | **0.3 mm** | 1.07 s | 0.0 | 17.6 / 7.8% / 43 mm |
  | v14, random start | 63.6% | 55.6% | 1.6 mm | 1.27 s | 0.0 | 7.8 / 5.9% / 78 mm |
  | v15, random start | 66.8% | 59.2% | 0.6 mm | 1.20 s | 0.0 | 27.5 / 9.8% / 38 mm |

  Pooling both start types, behind-the-base reached goes from 8 to 23 of 102 and held from 4
  to 9 of 102. Overall rows are ~3 points better, within noise. Overhead circle: 50 mm
  (v14 33, v13 66); circles moved back to x = 0 and −4 cm: 71 and 72 mm. No improvement.
- **Where v15 misses:** 121 not held (v14 141), far misses 54 (v14 66; still 67% behind the
  base), reached-then-lost 37 (v14 45).
- **Observations:**
  - **The margin was part of it, but only a small part.** v15 now gets *near* behind-the-base
    targets twice as often (median final error there halves, 89 → 43 mm, and reached
    goes up 2–3.5×), but it holds only ~8–10% of them (DLS 51%). The doubt going in
    mostly stands: holding there fails for another reason. The jitter there is unchanged
    (11 flips/s vs 0 elsewhere), which fits the "high gain near the base axis" hypothesis in
    v14's entry better than the "never saw these targets" one. [**Later, same day:** the
    gain probe below found the opposite: the gain behind the base is lower, and often points
    the wrong way. And v23 (2026-11-25) showed it was a practice problem after all.]
  - Spending training time on harder targets didn't cost anything on the ordinary targets
    (if anything, a little better), and v15 was still improving later than v14. Full range
    can be the default from here.
  - The overhead circle is not improving with any of these changes. It isn't in the
    training distribution as a task (only its individual points are), and the eval number
    is unstable between checkpoints (24–61 mm).
- **Gain probe (after the run): behind the base, v15 corrects in the wrong direction.** Script
  `gain_probe.py` / `gain_frame.py` (session scratchpad). For each non-mixed benchmark target
  tuned DLS holds, take DLS's final pose q* (on target), then:
  - *Dynamic:* start v15 at q* and run 8 s. Front targets: still held 51 of 59. Behind the
    base: 9 of 26, and the failures leave within ~0–100 ticks and jitter (10–29 flips/s).
    So behind the base isn't only a reaching (detour) problem: v15 can't stay on a target
    even when placed on it.
  - *Static loop gain:* nudge the target ±1 mm along x, y, z, and map v15's joint step
    through the Jacobian: G (3 × 3) = gripper motion this tick per unit of error, 1 = all of
    it corrected. Healthy is small and positive in every direction. Expressed along radial
    (away from the base axis), tangential (the direction the pan moves the gripper) and
    vertical:

    | | n | radial | tangential | vertical | share with a negative (wrong-way) radial / tangential term |
    |---|---|---|---|---|---|
    | front, held | 51 | 0.10 | 0.15 | 0.38 | 20% / 0% |
    | front, not held | 8 | 0.05 | 0.14 | 0.13 | 25% / 0% |
    | behind, held | 9 | 0.08 | 0.03 | 0.08 | 33% / 33% |
    | behind, not held | 17 | −0.02 | 0.02 | 0.09 | 53% / 47% |

    (Medians. The other 3 front failures have the opposite problem: a largest gain of
    1.3–1.6 per tick and 13–15 flips/s, i.e. too much gain, as I'd guessed for behind.)
  - **Reading:** vertical correction is fine everywhere; the horizontal correction collapses
    behind the base, and about half the time points the wrong way. That fits the geometry:
    a pan step moves the gripper sideways by (signed distance from the base axis) × step,
    and that distance changes sign when the arm leans back past the axis. So the base-frame
    error → pan mapping must flip there, as a function of the other joints, and v15 mostly
    learned the front-side sign. The gripper (or heading) frame does not remove this flip:
    the pan moves the gripper along the flex-joint axis with a sign set by which side of the
    axis it is on, in any frame that turns with the arm. My earlier "too much gain" guess was
    wrong for behind the base.
  - Caveats: q* is DLS's configuration, and v15 might prefer another; G is measured with the
    servos settled (`q_cmd = q`) and no previous action; position only; small n.
- **Next:** keep `--limit-margin 1.0`. For behind the base, the policy needs near-target
  practice on the far side of the axis, which it rarely gets (it seldom arrives there, so
  near practice rarely happens there). Check first how often training episodes have the
  gripper behind the base within ~2 cm of the target; if rare, start some episodes on or
  near a behind-the-base target.

## v16: v15 + behind-the-base practice, 100M — branch `experiments`

- **Date:** 2026-11-23, launched ~late evening side by side with v17.
- **Goal:** fix holding behind the base. v15's gain probe: started exactly on a behind-the-base
  target, v15 stays only 9 of 26 times (front 51 of 59), because its sideways correction
  collapses there and about half the time points the wrong way. When the arm leans back
  past the base axis, a pan step moves the gripper sideways the opposite way, so the right
  correction flips sign. A practice count (v15 in its own training env, 960 episodes,
  `practice_count.py` in the session scratchpad) shows it rarely practises there: per litre
  of reachable space it gets 5.6× fewer on-target ticks behind the base than in front (2.4×
  from joint-space sampling, the rest because it arrives less often), and with the arm
  leaning back only 3.6% of on-target ticks, though 25% of valid poses lean back.
- **Changes vs v15:** `--behind-practice 0.25`: a quarter of episodes start from a random
  leaning-back pose (`sampling.is_leaning_back`: the gripper is on the far side of the base
  axis from where the arm faces in HOME_Q at the same pan; turning the pan past 90° doesn't
  count), and their first segment holds a near target (a few cm away) for 1–5 s. Measured
  with v15's policy: leaning-back ticks within 5 mm 2.0× (4,375 → 8,905 per 960 episodes),
  within 2 cm 2.4×, at a cost of ~8% of all on-target ticks. Steps 100M (v14 plateaued at
  80–100M).
- **Config:** v15's (`--obs multi_w --reward v3_smooth --sde --squash --near --action-mode expo
  --zero-bias --workers 8 --envs-per-worker 32 --batch-size 8192 --limit-margin 1.0`) plus
  `--behind-practice 0.25 --steps 100000000`, seed 0.
- **Compare with:** v15's 100M checkpoint (`runs/v15/checkpoints/100000000.npz`; same config and
  seed, constant learning rate, so it equals a 100M run) and v17 (seed 1). Watch the
  "behind base, reachable" row (v15 final: reached 17.6%, held 7.8%), the start-on-target
  probe (`gain_probe.py`: 9 of 26), and that the front doesn't get worse.
- **Results (100M, finished 2026-11-24 ~03:00): v16 gets behind the base more often, but still
  doesn't hold there.** Evals rose a little faster than v15's and ended at held 68–70%
  (v15 @ 100M: 57%). Training reward isn't comparable (a quarter of v16's episodes start
  near the target). Passes per update 2.31 (v15 2.09). `std` 0.0118. Saved: `policies/v16.npz`,
  `runs/v16/`.
- **Reach benchmark** (speed 1.0; n = 51 behind-the-base targets). v15 @ 100M is the same
  config and seed without behind practice; v17 is v15's config with seed 1:

  | | reached | held | median final | t_reach | flips/s | behind base: reached / held / median final |
  |---|---|---|---|---|---|---|
  | v15 @ 100M, home | 67.4% | 61.6% | 1.1 mm | 1.23 s | 0.0 | 11.8 / 9.8% / 106 mm |
  | **v16, home** | **74.6%** | **67.2%** | **0.3 mm** | 1.17 s | 0.0 | 23.5 / 9.8% / 61 mm |
  | v17, home | 63.2% | 48.0% | 4.9 mm | 1.23 s | 0.0 | 13.7 / 7.8% / 87 mm |
  | v15 @ 100M, random start | 64.4% | 58.8% | 1.4 mm | 1.30 s | 0.0 | 13.7 / 7.8% / 82 mm |
  | **v16, random start** | **69.2%** | **61.6%** | **0.5 mm** | 1.27 s | 0.0 | 19.6 / 7.8% / 36 mm |
  | v17, random start | 59.0% | 45.6% | 6.2 mm | 1.37 s | 0.0 | 9.8 / 5.9% / 92 mm |

  Behind the base, pooled over both start types (out of 102): reached v16 22, v15 @ 100M 13,
  v17 12; held 9, 9, 7. At speed 0.3 the held counts are 15, 8, 3 (reached 26, 12, 10).
- **Start-on-target probe** (`gain_probe.py`; started exactly on a target DLS holds):

  | | behind: stays held (of 26) | behind: wrong-way gain (of 26) | front: stays held (of 59) |
  |---|---|---|---|
  | v15 @ 100M | 12 | 14 | 53 |
  | v16 | 10 | 16 | 52 |
  | v17 | 6 | 20 | 44 |

  ("Wrong-way gain": the loop gain matrix G has an eigenvalue with negative real part.)
- **Observations:**
  - **The hypothesis "it holds badly behind the base because it rarely practises there" is not
    supported, at least at 2× the practice.** Placed on a behind-the-base target, v16 stays
    no more often than v15 @ 100M (10 vs 12 of 26), and its correction points the wrong way
    just as often (16 vs 14). The practice changed getting there, not staying there.
  - **It does help getting there.** Behind-the-base reached is ~1.7× (22 vs 13 and 12) and the
    median final error there falls from 82–106 mm to 36–61 mm. At speed 0.3 even held goes up
    (15 vs 8 and 3), but at speed 1.0 the extra arrivals don't stay.
  - **Seed noise is large.** [**Later, 2026-12-05:** ~4 points with averaged checkpoints;
    most of the 13 was checkpoint noise. See the re-score in v17's entry.] v17 (same
    config as v15 @ 100M, other seed) holds 13 points less
    overall (48.0% vs 61.6%) and jitters at speed 0.3 (2.4 flips/s). Their TensorBoard
    curves look alike (see "Two seeds look alike" in `docs/tensorboard-guide.md`). So v16's
    5.6-point gain on the overall rows is inside the seed spread and shouldn't be read as an
    effect. Single-seed comparisons need gaps well over ~10 points.
  - By the pre-registered rule, applied at speed 1.0, v16's config was **not** adopted for
    v18/v19. At speed 0.3 it would have passed (15 vs 8 and 3). The rule as written did not
    name a speed. I picked 1.0 when applying it, after the results were in, because every
    earlier comparison table uses speed 1.0. That was a judgment call made with the results
    in view, so it's weaker than a true pre-registration. The start-on-target probe (10 vs 12
    of 26) points the same way as the speed-1.0 call. Future rules should name the speed.
- **Speed sweep (after v18/v19, user's request): the speed-1.0 call was the one speed where v16
  doesn't win.** The 51 behind-the-base, non-mixed problems, home + random starts pooled (of
  102), at six speeds:

  | held | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 1.0 |
  |---|---|---|---|---|---|---|
  | tuned DLS | 18 | 41 | 48 | 49 | 49 | 49 |
  | v15 @ 100M | 2 | 7 | 8 | 7 | 9 | 9 |
  | **v16** | 3 | **12** | **15** | **19** | **14** | 9 |
  | v17 | 0 | 4 | 3 | 6 | 4 | 7 |

  Reached follows the same shape (v16 22–27 at 0.2–1.0, v15 and v17 9–15). Median final error
  behind the base: v16 32–53 mm at 0.2–1.0, v15 71–94 mm, v17 90–140 mm. At speed 0.1 nobody
  arrives in the 8 s episode, DLS included. At 0.2–0.7, v16 holds about twice as many as
  v15 @ 100M, a gap well outside the v15/v17 spread at those speeds (1–5). At 1.0 the gap
  closes. The start-on-target probe also runs at speed 1.0 (`gain_probe.py` sets it), so both
  pieces of evidence against v16 came from that single speed. Training speeds are uniform
  in 0.1–1.0, so 1.0 is the edge of the training range.
- **Revised reading:** behind-the-base practice *does* help holding behind the base, at most
  speeds, and it costs nothing in front (overall held is higher at both benchmark speeds). The
  decision for v18/v19 should have gone the other way. No harm done, since v18/v19 failed
  for an unrelated reason (the 2 mm channel). Going forward, v16's config
  (`--behind-practice 0.25`) is the better base. Still one seed of v16. Open question: why
  1.0 is different. Perhaps the speed cap clips the policy's wrong-way jumps at lower
  speeds and not at full speed. Not checked. [**Later, 2026-11-26 (review):** the sweep
  has only 51 targets; resampling them gives it a standard deviation of 21–29, so v16's ~2×
  at 0.2–0.7 is suggestive rather than established. Behind practice was adopted anyway
  through v23/v24, where the gains (+105 to +144) are well outside that.]
- **Next:** the wrong-way correction behind the base remains. The policy has the joint angles,
  so it could in principle compute which side of the axis it is on; more practice didn't
  make it learn that. A later candidate is an explicit input for it (the signed horizontal
  distance of the gripper along the facing direction), but that's parked: v18/v19 are next,
  and any comparison needs more than one seed.

## v17: v15's config, seed 1, 100M (new baseline, second seed) — branch `experiments`

- **Date:** 2026-11-23, launched side by side with v16.
- **Goal:** two things. (1) A second seed of the new default config (8 × 32 envs, minibatch
  8,192, full joint range, 100M), so it's not one lucky run. (2) A noise floor for v16: so
  far every comparison has been one seed against one seed, and the behind-the-base row has
  only 51 targets, so a few targets either way is the whole effect. v15 @ 100M and v17 are
  two draws of the same config.
- **Changes vs v15:** `--seed 1`, 100M steps.
- **Config:** v15's plus `--seed 1 --steps 100000000`.
- **Results (100M, finished 2026-11-24 ~03:00): a noticeably worse draw of the same config.**
  Evals ended at held 52–56% (v15 @ 100M: 57%), passes per update 2.32, `std` 0.0131.
  On the benchmark (speed 1.0): home held 48.0% (v15 @ 100M 61.6%), random start 45.6%
  (58.8%), median final 4.9 and 6.2 mm (1.1 and 1.4), behind-the-base held 7 of 102 (9).
  Start-on-target: front 44/59 (53), behind 6/26 (12). Full table in v16's entry. Saved:
  `policies/v17.npz`, `runs/v17/`.
- **Observations:** the in-training curves of v15 and v17 overlap [**Later:** not all of them;
  see the re-score below], yet the benchmark gap is
  13 points. Seed-to-seed spread is at least that large for this config, which is bigger
  than most of the effects measured since v11. Any one-seed result below ~10 points on the
  overall rows should be treated as possibly luck.
- **Next:** for decisions that matter, run two seeds of each arm (e.g. v18/v19 with seed 1).
  (Never done: every later comparison is one seed against one seed.)
- **Re-scored 2026-12-05 (held-out set, ideal servo, paired 95% CIs;
  `runs/analysis/review-2026-11-26/ab_v15v17/`): the seed gap is ~4 points, not 13.**

  | held-out, ideal servo | v15 (seed 0) | v17 (seed 1) | v15 − v17 |
  |---|---|---|---|
  | last 10 checkpoints averaged (82–100M) | 59.0% | 54.8% | +4.2 [+0.2, +8.2] |
  | single 100M checkpoint (as above) | 59.4% | 47.6% | +11.8 [+7.4, +16.2] |

  - Most of the 13 points was v17's 100M checkpoint being a bad one: averaging adds 7.2
    [+3.6, +11.2] to v17 and nothing to v15 (−0.4 [−3.2, +2.4]). Checkpoint noise wasn't
    known when this entry was written (found by the 2026-11-26 review).
  - So with averaged checkpoints, seed noise for this config is about 4 points. That fits the
    4-point tie bars used from v25 on, and makes "~10 points" too strict for averaged
    comparisons. It was the right caution for single checkpoints, which all comparisons up
    to v24 used.
  - **The difference in jitter is real, though.** "The in-training curves overlap" above was
    true of `eval/held_pct`, `std` and `env/success_rate`, but not of `env/action_change`:
    v15's levelled off at ~0.22 while v17's kept rising to 0.28 by 100M (a milder version of
    v18/v19's thrashing). `eval/flips_per_s` was about twice v15's until 60M. On the held-out
    set v17 still flips more, averaged (4.0 vs 2.9 flips/s). The seed changes the network's
    starting weights, the exploration noise, every target and the minibatch order at once, so
    which of them sent v17 toward a twitchier policy can't be told apart.

## v18 and v19: finer precision window, and a holding bonus — branch `experiments`

- **Planned:** 2026-11-23, to launch as soon as v16 and v17 finish (user's request: "the
  precision window from PolicyIK, on top of the current windows, same tanh, and also the
  holding reward").
- **Goal:** does a finer view of the error (v18), and a reward for staying inside the
  tolerance (v19), improve reaching and holding? Expectation written before launch: little
  from v18, more from v19. When v15 holds, its final error is already ~0.01 mm (median;
  95th percentile 2.1 mm), far inside every window. Its misses are at 5–20 mm, where the
  1 cm channel already has slope, or are "reached, then lost" (23 → 45 from v13 to v14),
  which is what the bonus targets.
- **Changes:**
  - v18: `--obs multi_w_fine`: multi_w + `tanh(error / 2 mm)` and `tanh(weighted angle error /
    1°)` (38 inputs; the 5 new ones are error entries for zero-bias). PolicyIK's fine channel is
    0.5 mm / 0.25° (clipped-linear), but here the joint-reading noise in training puts ~1.2 mm
    (median, 90th percentile 2.2 mm) of noise on the error input every tick, so a 0.5 mm channel
    would mostly read noise; 2 mm is just above it.
  - v19: v18 + `--reward v3_hold`: v3_smooth + a flat 0.5 per tick inside the 5 mm / 5°
    success tolerance (the existing `success_bonus` knob; about half what the fine position
    term pays at the target).
- **Base config, decided by v16 vs v15 @ 100M and v17 (rule written before their results):**
  v16's (`--behind-practice 0.25`) if its behind-the-base held count (home + random starts
  pooled, out of 102) beats both v15 @ 100M and v17 by more than those two differ from each
  other, without the front falling more than ~3 points; otherwise v15's. Either way: 8 × 32
  envs, minibatch 8,192, full joint range, 100M, seed 0.
- **Decision (2026-11-24, applying the rule at speed 1.0, the benchmark's headline speed):
  v15's config.** Behind-the-base held, pooled: v16 9, v15 @ 100M 9, v17 7 of 102. v16 doesn't
  beat v15 @ 100M at all. (At speed 0.3 it would have passed: 15 vs 8 and 3. See v16's entry.)
- **Config:**
  - v18: `--obs multi_w_fine --reward v3_smooth --sde --squash --near --action-mode expo
    --zero-bias --workers 8 --envs-per-worker 32 --batch-size 8192 --limit-margin 1.0
    --steps 100000000`, seed 0.
  - v19: the same with `--reward v3_hold`.
- **Compare with:** v15 @ 100M (the same config and seed with the old observation), and v17 for
  the seed noise.
- **Results (100M, both finished 2026-11-24 ~05:15): the 2 mm channel breaks holding. Both runs
  thrash on target.** Reaching is unchanged, but held falls from ~60% to 10–14%, and the arm
  jitters at ~12 flips/s where v15 sits still. The thrashing is in v18 as well, so it comes
  from the new input, not from the bonus. Passes per update 2.30 / 2.32, `std` 0.0179 /
  0.0169 (v15 @ 100M 0.0126).
- **Reach benchmark** (speed 1.0):

  | | reached | held | median final | flips/s | position-only held | full-orientation held | behind base held (pooled, of 102) |
  |---|---|---|---|---|---|---|---|
  | v15 @ 100M, home | 67.4% | 61.6% | 1.1 mm | 0.0 | 76.9% | 65.1% | 9 |
  | v18, home | 70.8% | 10.0% | 12.2 mm | 11.8 | 43.6% | 1.8% | 3 |
  | v19, home | 71.6% | 12.8% | 10.0 mm | 11.8 | 28.2% | 6.4% | 5 |
  | v15 @ 100M, random start | 64.4% | 58.8% | 1.4 mm | 0.0 | 76.9% | 58.7% | (above) |
  | v18, random start | 64.4% | 9.8% | 13.0 mm | 11.6 | 35.9% | 0.0% | (above) |
  | v19, random start | 64.2% | 14.0% | 10.3 mm | 11.6 | 35.9% | 2.8% | (above) |

  At speed 0.3, v19 holds about twice as often as v18 (23–25% vs 11–12%), still far below v15.
  Start-on-target probe: front stays held v18 16/59, v19 9/59 (v15 @ 100M 53/59). The loop
  gain now goes wrong in front of the base too. Front targets with a wrong-way eigenvalue:
  v18 41/60, v19 49/60 (v15 @ 100M 11/60). With a largest gain over 1 (overshoot every
  tick): v18 12, v19 24 (v15 1).
- **In TensorBoard, visible from ~30M:** `env/action_change` climbs steadily (0.21 → 0.39 for
  v18), while v15's stays flat at ~0.22. `eval/flips_per_s` climbs with it (3 → 12) and
  `eval/held_pct` stays near 0–10% while `reached_pct` rises normally. Training
  `success_rate` at 100M is 6% (v18) and 10% (v19), against v15's 17%. Added to "Thrashing"
  in `docs/tensorboard-guide.md`.
- **Observations:**
  - **My expectation ("little from v18") was wrong in the other direction: v18 does real
    harm.** I moved the channel from PolicyIK's 0.5 mm to 2 mm to keep it above the joint
    reading noise (~1.2 mm median on the error input). That wasn't enough margin: the
    channel is still mostly noise in training. Its slope at zero is 1/2 mm, so a 1 mm wobble
    swings it by ~0.5, and the policy has learned a steep and partly wrong-signed response
    to it near the target. The result is a limit cycle around the target instead of a
    settle. Hypothesis, not verified: the channel itself is the cause, not something else
    in the change; the only difference from v15 @ 100M is the 5 extra inputs.
    [**Later, 2026-12-04:** the channel is the common factor, but the noise explanation is
    refuted, or at least incomplete. v29 has clean error inputs and shakes the same way, and
    a frozen-arm test shows v18/v19 oscillating by themselves through `prev_action` (action
    reverses on 87% / 71% of ticks; no run without the 2 mm channel does it). See v29/v30.]
  - Full-orientation targets suffer most (held 0–6%): the 1° angle channel sits even closer
    to its noise than the 2 mm position channel.
  - **Why PolicyIK's 0.5 mm channel works (from its Appendix A, read after these runs):**
    (1) its training noise (uniform ±0.01 rad) "perturbs the joint-position and
    joint-velocity channels" of the observation. As written, the error channels seem to come
    from the clean pose. Ours adds the noise to q *before* computing the error
    (`ReachEnv._observe`), so every error channel carries it. (2) Its error-dependent
    action gain cuts the step to 10% of full once the error is under 0.5 mm and 0.4°, which
    caps the loop gain near the target, so a steep channel can't drive overshoot. Ours has
    nothing like it: expo shrinks small *actions*, not actions near the target.
    (3) Clipped-linear instead of tanh (minor). (4) A sparse 1 mm success reward, so the fine
    channel is what earns reward.
  - The bonus may help a little (v19 holds more than v18 at speed 0.3, and a bit more at speed
    1.0), but one seed of each, on top of a broken observation, can't separate that from luck
    (see v17).
- **Next:** drop `multi_w_fine`. The finer view only makes sense if the reading noise in
  training is smaller than the window, so a 2 mm channel would need less noise, or a wider
  window (≥5 mm, which the 1 cm channel already nearly covers). If the holding bonus is still
  of interest, the clean test is v15's config with only `--reward v3_hold` (multi_w obs).
  [**Later:** the channel came back in v29/v30 with clean error inputs, and broke holding
  again (see there). The bonus-only test was never run.]

## v18_long and v19_long: v18 and v19 continued open-ended — branch `experiments`

- **Date:** 2026-11-24, launched side by side; to run until the user stops them.
- **Goal:** (user's request) see whether a couple of trends at 100M continue. Both runs
  thrash on target, but `eval/held_pct` was still creeping up (v18 0 → 5%, v19 0 → 12%) and
  `env/action_change` was still climbing (0.21 → 0.39). Does held keep rising (the policy
  slowly learns to use or ignore the noisy 2 mm channel) or does the thrashing win? Does the
  holding bonus (v19) pull further ahead of v18?
- **Changes vs v18 / v19:** none. Resumed from `runs/v18` and `runs/v19` at 100M (same model,
  optimizer, normalization statistics; new environments with seed 0), saved under new names so
  the 100M runs stay as they are.
- **Config:** `apps/train.py --resume runs/v18 --name v18_long --steps 1000000000` (and the same
  for v19). The step count is just "until stopped". Stop with SIGINT so the run saves.
- **Results:** stopped by the user 2026-11-24 ~14:53 at ~138M (SIGINT; both saved
  `runs/v*_long/model.zip`, `policies/v*_long.npz`, checkpoints every 2M). Last in-training
  eval at 138M: v18 held 8%, 12.2 flips/s; v19 held 20%, 10.6 flips/s. The trend analysis and
  benchmark were never done: the v20–v23 ladder started the same day and the 2 mm channel was
  dropped.

## v20–v23: reachable segments, glides, voxel sampling, behind practice — a one-change ladder — branch `experiments`

- **Planned:** 2026-11-24, overnight: v20 + v22 side by side, then v21 + v23 (chained), 160M
  each (~5 h per pair). Hourly check-ins until all four finish (user's request).
- **Why:** three findings from today. (1) Uniform joint sampling gives about half as many
  targets per litre behind the base as in front (voxel pool: behind-the-base share 21.5% →
  34.2%). (2) 18–27% of training reaches *can't* arrive before their hold segment ends, even
  moving at the joint speed limit the whole way (92–97% at speed 0.1, 30–45% at 0.3). Those
  segments give travel practice but no holding. (3) v16's behind practice helps holding behind
  the base at speeds 0.2–0.7 but ties at 1.0 (speed sweep). Maybe it lacked time to get there.
- **New options (all off by default, old runs unchanged):**
  - `--reachable`: a jump-and-hold segment lasts 1.5 × the fastest travel time from the arm's
    current pose to the target's source pose (wrist roll counted only if roll is weighted), plus
    the usual 1–5 s hold. Far holds average 3.0 → 4.8 s; targets per 15 s episode 4.8 → 3.5.
  - `--no-glides`: no gliding segments (with `--reachable`, ~2.8 targets per episode).
  - `--sampling voxel`: start poses and far targets from the 30M-draw pose pool, each 4 cm
    voxel equally likely (see "Voxel-balanced sampling" under Candidate ideas).
- **Runs** (all on v15's config: `--obs multi_w --reward v3_smooth --sde --squash --near
  --action-mode expo --zero-bias --workers 8 --envs-per-worker 32 --batch-size 8192
  --limit-margin 1.0 --steps 160000000`, seed 0):

  | run | adds | compared with | question |
  |---|---|---|---|
  | v20 | `--reachable` | v15 (@100M and @160M) | do reachable segments help (and break nothing)? |
  | v21 | v20 + `--no-glides` | v20 | do glides add anything? |
  | v22 | v21 + `--sampling voxel` | v21 | does even sampling help behind the base? |
  | v23 | v20 + `--behind-practice 0.25` (= v16 + reachable) | v20, and v16 | did behind practice just need time? |

- **Measurements, at the 100M checkpoint and at 160M:** `eval_reach` (home + random, speeds 0.3
  and 1.0); the behind-the-base speed sweep (speeds 0.2, 0.3, 0.5, 0.7, 1.0, home + random
  pooled: 510 trials); the start-on-target probe at speeds 0.5 and 1.0; in-training tracking
  evals (`square_level_rms_mm`, `overhead_circle_rms_mm`), averaged over the last 10
  checkpoints because single evals jump around.
- **Decision rules (written before any results):**
  - *Seed noise:* overall held (speed 1.0) differences under 10 points are inconclusive (v15
    vs v17: 13.6). [**Later, 2026-12-05:** with averaged checkpoints the seed gap is ~4
    points; ~10 was the right caution for the single checkpoints used here.] On the
    behind-the-base sweep, a difference counts only if it is over 16 of 510 (the v15 @ 100M
    vs v17 gap: 40 vs 24).
  - *v20 vs v15:* reachable segments become the default if overall held doesn't fall by more
    than 5 points and the behind-the-base sweep doesn't fall by more than 16.
  - *v21 vs v20:* glides "add nothing" if the reach rows are within noise and the tracking
    evals are no more than 30% worse. If tracking is worse by more, glides stay (they are the
    only tracking practice).
  - *v22 vs v21:* voxel sampling helps if the behind-the-base sweep rises by more than 16 and
    overall held (speed 1.0) falls by no more than 5. (The benchmark is drawn from joint
    sampling, so it is front-heavy; a small overall dip is expected and acceptable.)
  - *v23 vs v20:* behind practice helps with reachable segments if its sweep beats v20's by
    more than 16. v23 vs v16 (sweep 0.2–1.0: 69) says whether reachable segments helped it.
- **Expectations (to be wrong about):** v20 slightly better behind the base and at low
  speeds, about the same overall. v21 the same on reaching, worse on tracking. v22 +10–30 on
  the behind-the-base sweep, overall held 0–3 points lower. v23 at least as good as v16
  behind the base. If nothing moves the behind-the-base row at speed 1.0, that points at
  the wrong-way pan correction, not at practice or time.
- **Results (all four finished 2026-11-25 by ~12:15; ~26M steps/h per run, two at a time):**
  - **Reach benchmark, speed 1.0, home start** (500 problems; random starts give the same
    ranking, 2–9 points lower):

    | | held @100M | held @160M | reached @160M | median final @160M | full-orientation held @160M | behind base held @160M (of 51) |
    |---|---|---|---|---|---|---|
    | v15 (baseline) | 61.6% | 63.8% | 72.6% | 0.3 mm | 65.1% (@100M) | 4 |
    | v20 reachable | 57.6% | 64.4% | 73.0% | 0.9 mm | 61.5% | 5 |
    | **v21** + no glides | **72.4%** | **76.2%** | **82.6%** | **0.0 mm** | **70.8%** | 10 |
    | v22 + voxel | 26.0% | 52.6% | 79.0% | 2.6 mm | 34.6% | **21** |
    | **v23** v20 + behind practice | 64.8% | 73.6% | 77.0% | 0.2 mm | 66.2% | 19 |

  - **Behind-the-base speed sweep** (51 problems × home + random, speeds 0.2/0.3/0.5/0.7/1.0;
    held, of 510; v15/v17 seed gap = 16):

    | | @100M | @160M | per speed @160M (0.2 … 1.0, of 102) |
    |---|---|---|---|
    | v15 | 40 | 54 | 5, 10, 12, 18, 9 |
    | v16 (100M) | 69 | – | 12, 15, 19, 14, 9 |
    | v20 | 40 | 47 | 8, 9, 9, 9, 12 |
    | v21 | 84 | 121 | 26, 24, 29, 24, 18 |
    | **v22** | 37 | **255** | 48, 52, 57, 57, 41 |
    | **v23** | **145** | 191 | 32, 41, 43, 41, 34 |

  - **Start-on-target probe** (behind the base, of 26; rebuilt `gain_probe.py`, see
    Infrastructure notes; it reproduces v15 @ 100M's 12/26 and 53/59 exactly):

    | | stays held, speed 1.0 | speed 0.5 | wrong-way gain, speed 1.0 | front stays held, speed 1.0 (of 59) |
    |---|---|---|---|---|
    | v15 @ 100M | 12 | 15 | 13 | 53 |
    | v16 | 10 | 14 | 19 | 52 |
    | v20 | 10 | 7 | 19 | 52 |
    | v21 | 11 | 16 | 15 | **59** |
    | v22 | 17 | 20 | 7 | 44 |
    | **v23** | **22** | **24** | **7** | 55 |

  - **Training curves** (TensorBoard, 140–160M means): in-training held v15 66, v20 67, v21 78,
    v22 52, v23 71. Square tracking RMS v15 17, v20 27, **v21 13**, v22 22, v23 17 mm; overhead
    circle 44–54 mm for all. v22 jittered mid-run (eval flips 5.1/s at 80–100M, 1.2 at
    140–160M; `std` 0.020 vs ~0.015 for the others) and was still improving fast at the end.
    Passes per update 1.9–2.0.
- **Rules applied:**
  - *v20 vs v15: pass.* Overall within 5 points (−4.0 @100M, +0.6 @160M), sweep not down by more
    than 16 (40 vs 40, 47 vs 54). Reachable segments become the default, but **on their own
    they change nothing**. My expectation (slightly better behind the base) was wrong.
  - *v21 vs v20: glides add nothing; removing them helps.* Overall held +14.8 / +11.8 points
    (beyond the 10-point seed noise), behind-the-base sweep +44 / +74, and tracking is *better*,
    not worse (square 13 vs 27 mm; circle the same). My expectation (worse tracking) was wrong.
    The likely reason: without glides, every far segment ends in a hold, so far more of training
    is reaching and holding. And the square eval is a slow, smooth target that a good reacher
    follows anyway.
  - *v22 vs v21: fails the rule.* Sweep +134 at 160M (passes), but overall held at speed 1.0
    falls 23.6 points (limit 5), and full-orientation held halves (71 → 35%). At 100M it was
    worse everywhere. At speed 0.3 the overall gap is only 4 points (77 vs 73), and v22 was
    still climbing steeply (26 → 53% from 100M to 160M). So **voxel sampling helps behind the
    base enormously but needs more training, and isn't adopted yet**. The harder training mix
    (more far, awkward targets, lower training reward: −586 vs −90) slows learning.
    [**Later, 2026-11-26 (review):** judged on single checkpoints of the committed set.
    Averaged and on the held-out set, voxel policies tie v24 (v22_const 76.2, v22_ent 75.0
    vs 75.2) and stay far better behind the base. With the switch option, though, voxel
    sampling did badly (v25, v27).]
  - *v23 vs v20: pass, by a lot.* Sweep +105 / +144. v23 vs v16 (same behind practice, without
    reachable segments): 145 @100M vs 69, and on-target holding behind 22/26 vs 10/26.
- **Observations:**
  - **The wrong-way pan correction behind the base can be learned.** v23's wrong-way share
    behind falls from 19/26 (v16, v20) to 7/26, and placed on a target it stays 22 of 26 times
    (DLS 26 by construction). v22 also gets there (7/26 wrong-way, 17/26 stays). So it was a
    practice problem after all. v16's practice wasn't enough because, without reachable segments,
    the episodes after the leaning-back start rarely gave it time to arrive and hold back there.
    This revises v16's conclusion ("practice changed getting there, not staying there").
  - **Reachable segments matter only together with something that sends the arm behind the
    base**: alone (v20) nothing moves; with behind practice (v23) or no glides (v21) the gains
    are large. The interactions are bigger than the main effects.
  - v21's front start-on-target is 59/59, but 10 of 59 front targets have a largest gain over 1
    (overshoot per tick). It still holds them; watch for jitter on the real arm.
  - All of these are single seeds, but every adopted effect is several times the seed gap.
  - Watching the new policies in the visualizer (user, 2026-11-25): they reach places faster
    than the tuned DLS controller, along more direct routes. Not measured yet; time-to-reach
    and path length against DLS would make it a number for the report.
- **Next:** combine the two winners: **v24 = v21 + `--behind-practice 0.25`** (reachable, no
  glides, behind practice), 160M. Then either a second seed of v24, or v22 continued to
  ~260M to see if voxel sampling catches up on the front (it was still climbing).

## v24 and v22_long: the two winners combined; voxel sampling given more time — branch `experiments`

- **Date:** 2026-11-25 ~21:40, launched side by side (user's request), at normal priority.
  Two earlier launches were thrown away: the first died in a WSL restart two minutes in; the
  second ran under `nice -n 19` and was restarted when the user wanted the runs faster (an
  unprivileged user can't raise priority back). That restart also showed the resume eval bug
  (Infrastructure notes), fixed before this launch.
- **Goal:**
  - **v24:** v21 (no glides) was best overall and v23 (behind practice) best at staying on
    target behind the base. Do they add up?
  - **v22_long:** v22 (voxel sampling) was by far the best behind the base but 24 points
    behind v21 overall, and still climbing steeply at 160M (26 → 53% held from 100M). Does it
    catch up in front of the base with more training, without losing its lead behind?
- **Changes:**
  - v24 vs v21: `--behind-practice 0.25`. (Equivalently v23 + `--no-glides`.)
  - v22_long vs v22: none. Resumed from `runs/v22` at 160M (same model, optimizer and
    normalization statistics; new environments, seed 0), saved under a new name so the 160M
    run stays as it is.
- **Config:**
  - v24: `apps/train.py --obs multi_w --reward v3_smooth --sde --squash --near --action-mode
    expo --zero-bias --workers 8 --envs-per-worker 32 --batch-size 8192 --limit-margin 1.0
    --reachable --no-glides --behind-practice 0.25 --steps 160000000 --name v24`, seed 0.
  - v22_long: `apps/train.py --resume runs/v22 --name v22_long --steps 100000000` (→ 260M;
    with `--resume`, `--steps` are extra steps).
- **Measurements:** as for v20–v23 (`eval_reach` home + random at speeds 0.3 and 1.0; the
  behind-the-base speed sweep, 510 trials; the start-on-target probe at 0.5 and 1.0; tracking
  evals averaged over the last 10 checkpoints). v24 at 100M and 160M; v22_long at 200M and 260M.
- **Decision rules (written before any results):**
  - *v24 becomes the new baseline* if overall held (speed 1.0, home) is within 5 points of
    v21's 76.2% **and** the behind-the-base sweep beats v21's 121 by more than 16. It "adds up"
    fully if the sweep also reaches v23's 191 (within 16) and start-on-target behind is within
    3 of v23's 22/26.
  - *Voxel sampling is adopted* if v22_long at 260M holds within 5 points of the best
    joint-sampled run overall (v21, or v24 if it wins) while keeping its sweep lead (more than
    16 above that run). It gets 100M more training than they did, so a win here says "voxel
    sampling needs ~1.6× the training", not "voxel sampling is free". If v22_long is still
    climbing at 260M and short of the bar, record the trend and decide then.
- **Expectations (to be wrong about):** v24 ~75% overall and ~180–200 on the sweep, i.e. the
  gains mostly add. v22_long climbs to 65–70% overall by 260M and keeps a sweep of 250+, short
  of the overall bar but close.
- **Results, v22_long** (finished 2026-11-26; benchmarks at low priority, 6 workers, scripts
  now in `runs/analysis/` so a WSL restart can't wipe them):
  - **Reach benchmark, home start** (500 problems):

    | | held, speed 1.0 | reached, 1.0 | full-orientation held, 1.0 (of 130, mixed included) | behind base held, 1.0 (of 51) | held, speed 0.3 |
    |---|---|---|---|---|---|
    | v22 @ 160M | 52.6% | 79.0% | 34.6% | 21 | 73% |
    | v22_long @ 200M | 68.2% | 84.4% | 56.9% | 32 | 75.0% |
    | v22_long @ 260M | **71.0%** | **82.4%** | 66.2% | **29** | **77.0%** |
    | v21 @ 160M (best joint-sampled) | 76.2% | 82.6% | 70.8% | 10 | 77% |

    Random starts, speed 1.0: 61.8% (200M), 66.0% (260M); v21 73.8%. In front of the base
    only (429 problems, home, 1.0): v21 86.0%, v22_long 75.1%. (The full-orientation column
    is the one the v20–v23 table used: every problem with both angles fully weighted,
    impossible "mixed" ones included. The benchmark printout's "full, reachable" row leaves
    those out: v21 81.7%, v22_long 76.1%. I first copied the wrong one here; v21 re-run
    2026-11-26 reproduces its logged 76.2% / 10 of 51 exactly.)
  - **Behind-the-base speed sweep** (held, of 510; per speed 0.2 … 1.0, of 102): 160M 255;
    200M 281 (49, 53, 61, 63, 55); **260M 303** (54, 61, 70, 66, 52). v21: 121, v23: 191.
  - **Start-on-target probe** (260M; 200M in brackets): behind stays held 19/26 [18] at speed
    1.0 and 19/26 [20] at 0.5; front 54/59 [49] and 57/59 [53]. Wrong-way gain behind 16/26
    [8] at 1.0, 10/26 [7] at 0.5.
  - **Training curves** (means over 20M windows): in-training held 52 (140–160M) → 67
    (180–200M) → 74 (240–260M); square tracking 22 → 17 → 12 mm (v21: 13); overhead circle
    42 → 29 → 65 mm (single evals range 26–77; v21: 47). `std` 0.0145 → 0.0103, flips/s ≈ 0.
- **Rule applied (v22_long, provisional until v24 finishes):** against v21, overall held is
  5.2 points lower (the bar was 5) and the sweep is 182 higher (the bar was 16). **By the
  letter it misses, by 0.2 points**, well inside the 10-point seed noise. On every other row it
  ties or wins at the
  edges: equal at speed 0.3 (77 vs 77) and far ahead behind the base (sweep 2.5×). In front of
  the base at speed 1.0 it is clearly behind (75 vs 86%). If v24 wins its rules, the comparison is against v24.
- **Observations (v22_long):**
  - My expectation was about right overall (65–70% predicted, 71% measured) and too low
    behind the base (250+ predicted, 303 measured).
  - **The climb is flattening.** 160 → 200M: +15.6 points overall, +26 on the sweep; 200 →
    260M: +2.8 and +22. Most of the catch-up took ~40M extra steps, so "voxel sampling needs
    ~1.25–1.6× the training" is the honest summary.
  - v21's remaining lead is spread evenly over the front of the base, about 5 points in
    every orientation group (reachable, home, 1.0: position 90 vs 87, partial 82 vs 76, full
    82 vs 76, mixed 47 vs 43), so it isn't one kind of target. That fits the sampling: the
    benchmark is drawn by joint sampling and has about twice as many front targets per litre
    as voxel training gives the policy.
  - The wrong-way-gain count is not a reliable signal by itself: at 260M it rose to 16/26 at
    speed 1.0 while on-target holding stayed at 19/26 (one eigenvalue of a 3×3 gain matrix
    can be slightly negative and still be corrected over a few ticks by the others). Rank on
    "stays held".
  - **The overhead circle got worse after ~220M, because the policy switched strategy, not
    because it lost skill** (user spotted it; `runs/analysis/circle_laps.py`, 3 laps from home
    per checkpoint). The circle passes 3 cm in front of the base axis. Tuned DLS stays on one
    side (base 79–103°) and reaches over the top: 8.8 mm. The good checkpoints do the same
    (v22_long 180–220M: base 60–111°, 21–28 mm per lap; v21 @ 124M: 7–13 mm). From 228M most
    checkpoints instead swing the base right round to the other limit (−110°), which takes
    over a second at full speed and loses the target: 50–83 mm per lap, worst 210–270 mm. The
    choice flips from one update to the next: 260.000M swings (77 mm in-training eval) and the
    final policy one update later doesn't (22–26 mm). v21 shows the same thing late (140–160M:
    swings, 42–70 mm). Likely cause: reaching practice behind the base teaches "turn the base
    toward a target on the other side", and with no glides nothing teaches the tracking
    answer. The final `policies/v22_long.npz` happens to be on the good side. Not fixing it
    now; if the overhead circle matters for the report, the simplest test is glides back at a
    small share.
- **Results, v24** (finished 2026-11-26; benchmarks at low priority, 4 workers, alongside
  v22_xl and v24_xl training):
  - **Reach benchmark** (500 problems, held; full orientation = of 130, mixed included; front
    = 429 problems with the target in front of the base):

    | | home 1.0 | reached, home 1.0 | full-orientation, home 1.0 | front, home 1.0 | behind base, home 1.0 (of 51) | random 1.0 | home 0.3 |
    |---|---|---|---|---|---|---|---|
    | v24 @ 100M | 73.6% | 81.6% | 64.6% | 80.2% | 20 | 70.2% | 76.4% |
    | **v24 @ 160M** | **78.6%** | **84.6%** | **72.3%** | 85.3% | 22 | 73.4% | 77.2% |
    | v21 @ 160M | 76.2% | 82.6% | 70.8% | **86.0%** | 10 | 73.8% | 77.0% |
    | v23 @ 160M | 73.6% | 77.0% | 66.2% | – | 19 | – | – |
    | v22_long @ 260M | 71.0% | 82.4% | 66.2% | 75.1% | **29** | 66.0% | 77.0% |

  - **Behind-the-base sweep** (held, of 510; per speed 0.2 … 1.0, of 102): 100M 203
    (35, 43, 41, 44, 40); **160M 214** (43, 43, 47, 41, 40). v21 121, v23 191, v22_long 303.
  - **Start-on-target probe** (160M; 100M in brackets): behind stays held 18/26 [19] at speed
    1.0 and 21/26 [23] at 0.5; front 58/59 [57] and 58/59 [58]. Wrong-way gain behind 9/26 [8].
  - **Training curves** (140–160M means): in-training held 76.8, reached 87.2 (best of all
    runs), square 13.1 mm, overhead circle 35.5 mm, `std` 0.0106, flips 0.
  - **Overhead circle per checkpoint** (`circle_laps.py`): flips strategy like the others.
    100M swings (44–54 mm per lap), 120M doesn't (9–16 mm), 140–156M swing or wander
    (26–51 mm), the final 160M policy doesn't swing (14–17 mm, base 56–111°).
- **Rules applied (v24):**
  - *New baseline: pass.* Overall held 78.6% vs v21's 76.2% (bar: no more than 5 below), sweep
    214 vs 121 (bar: more than 16 above). **v24 is the new baseline.** [**Later, 2026-11-26
    (review):** on the held-out set v24 drops to 72.0% and v21 to 71.4%, so the overall lead
    disappears; the behind-the-base gain stands.]
  - *"Adds up fully": almost.* Sweep 214 beats v23's 191, but start-on-target behind is 18/26
    against v23's 22/26 (bar: within 3), a miss by one. At speed 0.5 it is within 3 (21 vs 24).
  - *v22_long against the new baseline: fails.* Overall 71.0% vs 78.6% is 7.6 points lower
    (bar 5); the sweep is far higher (303 vs 214). **Voxel sampling isn't adopted as the
    default;** v22_long stays the behind-the-base specialist, and both go on to fine-tuning
    (v22_xl, v24_xl) as the user asked. [**Later:** see the note under v22 above:
    averaged and on the held-out set, voxel sampling ties.]
- **Observations (v24):**
  - Expectation about right (75% / 180–200 predicted; 78.6% / 214 measured).
  - The gains over v21 are almost all behind the base. In front, with random starts and at
    speed 0.3, v24 and v21 tie (85 vs 86%, 73 vs 74%, 77 vs 77%). So behind practice with no
    glides costs nothing in front and buys +93 on the sweep.
  - The ranking behind the base is now: v22_long (voxel, 303) > v24 (214) > v23 (191) > v21
    (121). Behind practice alone gets two thirds of what even sampling does, at no cost in
    front.

## v22_xl and v24_xl: the two favourites fine-tuned with a decaying learning rate — branch `experiments`

- **Date:** 2026-11-26. v22_xl launched first; v24_xl as soon as v24 finishes (user's request).
- **Goal:** (user's request) give the two favourite setups another 160M each "to really fine
  tune them". v22_long's last stretch at a constant rate (200 → 260M: +2.8 points overall,
  +22 on the sweep) was flattening, and one update could flip the overhead-circle strategy.
  A rate falling to 0 makes the late updates small, the usual way to finish a PPO run.
- **Changes vs. the parent:** none to the environment or reward. The learning rate falls
  linearly from 3e-4 to 0 over the 160M extra steps (`training.LinearDecay`, new). The clip
  range (0.2) and the KL early stop (target 0.02) stay as they are. An entropy bonus was
  considered and not used: the random targets and starts already do the exploring, the
  action-rate penalty deliberately pushes the noise down, and a larger σ would make each
  update *bigger* under the KL limit (KL grows like (Δμ / σ)²).
- **Why linear to 0:** the most common PPO schedule. The PPO paper decays the rate linearly
  for Atari (its MuJoCo runs used a constant 3e-4, as we have so far); OpenAI Baselines does it
  by default; "The 37 Implementation Details of PPO" (Huang et al. 2022) and "Implementation
  Matters in Deep RL" (Engstrom et al. 2020) list it as one of the details that matter.
  Constant-then-decay, as here, is the usual way to fine-tune.
- **Gotcha avoided:** SB3 passes a schedule `1 − steps / total`, and on a resumed run `total`
  includes the earlier steps. A plain "3e-4 × progress" would have started v22_xl at 3e-4 ×
  (1 − 260/420) ≈ 1.1e-4. `LinearDecay` works in the run's own step count instead; tests pin
  the resumed case (3/4, 2/4, 1/4, 0 of the rate over four updates).
- **Config:**
  - v22_xl: `apps/train.py --resume runs/v22_long --name v22_xl --steps 160000000
    --lr-decay-start 260000000 --lr-decay-steps 160000000` (260M → 420M).
  - v24_xl: `apps/train.py --resume runs/v24 --name v24_xl --steps 160000000
    --lr-decay-start 160000000 --lr-decay-steps 160000000` (160M → 320M).
  - Check right after launch: `train/learning_rate` starts at 3e-4 and falls in a line.
- **Measurements:** the usual set (`eval_reach` home + random at 0.3 and 1.0; behind-the-base
  sweep; start-on-target probe; tracking), on the final policy and on checkpoints at +80M,
  +120M and +140M. Also the overhead circle per checkpoint (`runs/analysis/circle_laps.py`),
  since its strategy flips.
- **Decision rules (written before any results):**
  - *Fine-tuning was worth it* for a run if, against its parent's final policy, overall held
    (speed 1.0, home) rises by more than 5 points **or** the sweep by more than 16, and
    neither falls by more than that. This can't separate "decaying rate" from "more steps";
    v22_long's 200 → 260M (constant rate: +2.8 / +22 in 60M) is the only comparison for
    plain continuation.
  - *The policy we report* from each run is the benchmarked checkpoint with the highest
    overall held (speed 1.0, home), ties (within 2 points) broken by the sweep, not
    automatically the last one.
- **Expectations (to be wrong about):** +3–6 points overall and +20–40 on the sweep for each;
  late checkpoints barely differ from each other (small updates), so the overhead circle stops
  flipping, on whichever strategy it happens to hold at ~380M / ~280M.
- **Results, v22_xl** (finished 2026-11-26; benchmarks at low priority, 4 workers, alongside
  v24_xl training). **It collapsed in its last ~40M steps.**
  - `train/learning_rate` started at 2.9e-4 and fell in a straight line to 9e-6 (10M bins), as
    intended.
  - **Reach benchmark** (500 problems, held, same columns as v24's table):

    | | home 1.0 | reached, home 1.0 | full-orientation, home 1.0 | front, home 1.0 | behind base, home 1.0 (of 51) | random 1.0 | home 0.3 |
    |---|---|---|---|---|---|---|---|
    | v22_long @ 260M (parent) | 71.0% | 82.4% | 66.2% | 75.1% | 29 | 66.0% | 77.0% |
    | **v22_xl @ 340M** | 70.6% | **85.8%** | 62.3% | 73.0% | **37** | **67.0%** | 74.4% |
    | v22_xl @ 380M | 57.6% | 85.4% | 45.4% | 60.1% | 27 | 55.4% | 63.4% |
    | v22_xl @ 420M (final), first 100 problems only | 1% | 27% | – | – | – | – | – |

    400M and the final policy were not given the full benchmark: in-training held was 26% and
    0%, and the 100-problem check above settles it. **`policies/v22_xl.npz` (the final
    policy) is broken; don't use it.** The 340M checkpoint is saved as
    `policies/v22_xl-340M.npz`.
  - **Behind-the-base sweep** (held, of 510; per speed 0.2 … 1.0, of 102): **340M 332** (52,
    66, 72, 73, 69); 380M 259 (43, 50, 60, 60, 46). Parent 303.
  - **Start-on-target probe** (340M; 380M in brackets): behind stays held 14/26 [16] at speed
    1.0 and 17/26 [16] at 0.5; front 53/59 [41] and 54/59 [46]. Parent: 19, 19, 54, 57.
  - **Overhead circle per checkpoint** (`circle_laps.py`, per lap): 280M 20–71 mm (swings
    −93…110°); from 300M most checkpoints sit on the −110° side and reach over (300–360M:
    16–62 mm, best 360M 16–23 mm); 380–420M swing again (24–77 mm). It never stopped flipping.
  - **Training curves, the collapse** (10M bins):

    | steps | lr | `std` | `approx_kl` | `clip_fraction` | `env/success_rate` | `ep_rew_mean` | eval held (single evals) |
    |---|---|---|---|---|---|---|---|
    | 260M | 2.9e-4 | 0.0099 | 0.019 | 0.149 | 0.315 | −322 | 66–78 |
    | 300M | 2.2e-4 | 0.0091 | 0.030 | 0.146 | 0.309 | −304 | 72–80 |
    | 340M | 1.4e-4 | 0.0084 | 0.031 | 0.143 | 0.309 | −335 | 70–80 |
    | 370M | 8.4e-5 | 0.0080 | 0.028 | 0.151 | 0.280 | −332 | 66–70 |
    | 390M | 4.7e-5 | 0.0077 | 0.030 | 0.168 | 0.174 | −504 | 44 |
    | 410M | 9.4e-6 | 0.0073 | 0.020 | 0.147 | 0.015 | −1120 | 0 |

    `eval/flips_per_s` went from 0 to ~3 from 390M. The stochastic training policy collapsed
    as well (success 0.31 → 0.015), so it isn't only the deterministic eval.
  - **The weights carry it, not the observation normalisation.** Swapping `obs_mean` /
    `obs_var` between the 380M and 420M checkpoints (first 100 problems, home, 1.0): 380M
    weights hold 53% with either normalisation, 420M weights 0–1% with either.
- **Rules applied (v22_xl):**
  - *The policy we report:* **340M** (highest overall held of the benchmarked checkpoints:
    70.6% against 57.6% at 380M and a collapsed 400M / final).
  - *Fine-tuning was worth it: passes by the letter, but not for the reason planned.* Against
    v22_long's final policy, overall held is −0.4 points (bar: not more than 5 lower) and the
    sweep +29 (bar: more than 16 higher). At 340M the rate was still half its starting value,
    so this is "80M more steps at a moderate rate", the same kind of gain as 200 → 260M
    (+22 on the sweep). It says nothing for the decay, whose tail destroyed the policy.
- **Observations (v22_xl):**
  - **My premise was wrong: the falling rate did not make the updates smaller.** The KL early
    stop (SB3 abandons an update once the KL to the rollout policy passes 1.5 × target_kl =
    0.03) limits each update, not the rate. An update may take up to 40 minibatch steps (10
    epochs × 4); at a high rate the cap ends it after a few, at a low rate more steps run
    before it, so each update moves the policy about as far either way. `std` kept falling
    at its usual pace. I didn't see this coming when planning.
  - **Corrected 2026-11-26 (user's questions): how to read `approx_kl` and `clip_fraction`
    here.** I first read "`approx_kl` stays at 0.03 while the rate falls 8×" and "`clip_fraction`
    rises" as the policy behaving differently. SB3's code says otherwise: `approx_kl` is the
    mean over the minibatches of the update's *last epoch* only (the list is reset every
    epoch), and `clip_fraction` is the mean over every minibatch the update ran, including the
    first, measured before any step at exactly 0. So both read higher whenever an update runs
    longer, with the same end state. The rise from 0.019 (stopping in the first epoch) to 0.03
    (stopping in a later one) is evidence that low-rate updates ran more epochs, nothing more.
    I also argued "small σ makes tiny mean changes push many ratios past the clip". That is
    wrong: for a Gaussian the spread of the ratio depends only on Δμ / σ, which the KL cap
    already fixes; at a fixed average KL a *higher* clip fraction would mean the movement is
    spread more evenly over states, not concentrated in a few.
  - **Why it collapsed is not known; small σ is now the leading suspect.** Candidates:
    (a) many passes over the same 32k transitions at a low rate fit that batch's noise;
    (b) `std` getting small: the decline started at `std` ≈ 0.0080, lower than any
    constant-rate run has reached. (a) is weak: the PPO paper's MuJoCo setup ran ~320
    minibatch steps per update (10 epochs, minibatch 64) without collapsing, and RSL-RL's
    adaptive scheme (used by PolicyIK) always runs a fixed number of passes and adapts the
    rate instead. PolicyIK also uses an entropy bonus (0.01), which would hold σ up. The test
    is v22_const below: v22_long continued at a constant rate, with the steps per update
    logged. [**Later:** small σ was cleared. v22_const (constant rate) went past the
    same σ without collapsing, and v26_long reached σ 0.0041 healthy. The decaying rate is
    implicated; the mechanism is still open.]
  - **The 50-problem in-training eval lagged the damage.** At 380M it still read 66–68%
    held, while the 500-problem benchmark had already dropped to 57.6% and the training
    `env/success_rate` had started falling at ~370M. Watch `env/success_rate` and
    `ep_rew_mean` for the onset.
  - Expectation wrong on every count: predicted +3–6 overall, got −0.4 at best and a
    collapse at the end; predicted late checkpoints barely differing, got the largest
    changes of the run.
- **Results, v24_xl** (finished 2026-11-26; benchmarks at low priority, 4 workers). **The
  collapse repeated**, at the same point of the schedule.
  - **Reach benchmark** (500 problems, held, same columns as above):

    | | home 1.0 | reached, home 1.0 | full-orientation, home 1.0 | front, home 1.0 | behind base, home 1.0 (of 51) | random 1.0 | home 0.3 |
    |---|---|---|---|---|---|---|---|
    | **v24 @ 160M (parent)** | **78.6%** | 84.6% | 72.3% | **85.3%** | **22** | **73.4%** | 77.2% |
    | v24_xl @ 240M | 76.8% | 86.0% | **73.1%** | 84.4% | 19 | **73.4%** | **79.4%** |
    | v24_xl @ 280M | 75.6% | **86.2%** | 71.5% | 83.2% | 18 | 70.0% | 75.0% |
    | v24_xl @ 320M (final), first 100 problems only | 6% | 42% | – | – | – | – | – |

    300M and the final policy not fully benchmarked (in-training held 64 → 34% at 298–304M,
    6% at the end). **`policies/v24_xl.npz` (the final policy) is broken; don't use it.** The
    240M checkpoint is saved as `policies/v24_xl-240M.npz`.
  - **Behind-the-base sweep** (held, of 510; per speed 0.2 … 1.0, of 102): **240M 231** (46,
    52, 53, 46, 34); 280M 178 (36, 38, 40, 31, 33). Parent 214.
  - **Start-on-target probe** (240M; 280M in brackets): behind stays held 18/26 [15] at speed
    1.0 and 23/26 [19] at 0.5; front 58/59 [58] and 59/59 [57]. Parent: 18, 21, 58, 58.
  - **Overhead circle per checkpoint:** 9–33 mm per lap from 180M to 300M (best 180M, 10–19
    mm), worst laps 60–81 mm; the final policy 30–49 mm. Less flipping between levels than
    v22_xl, but no checkpoint is clearly better than the parent's 14–17 mm.
  - **Training curves** (10M bins), the same shape as v22_xl's, ~110M earlier in absolute
    steps and at the same rate:

    | steps | lr | `std` | `approx_kl` | `clip_fraction` | `env/success_rate` | `ep_rew_mean` |
    |---|---|---|---|---|---|---|
    | 240M | 1.4e-4 | 0.0081 | 0.030 | 0.134 | 0.405 | +60 |
    | 260M | 1.0e-4 | 0.0077 | 0.028 | 0.138 | 0.379 | +28 |
    | 280M | 6.6e-5 | 0.0074 | 0.029 | 0.144 | 0.335 | −40 |
    | 300M | 2.8e-5 | 0.0070 | 0.030 | 0.185 | 0.129 | −343 |
    | 310M | 9.4e-6 | 0.0067 | 0.020 | 0.145 | 0.034 | −645 |

- **Rules applied (v24_xl):**
  - *The policy we report:* **240M** (76.8% vs 75.6% at 280M is a tie within 2 points; the
    sweep breaks it, 231 vs 178).
  - *Fine-tuning was worth it: passes by one, which is noise.* Against v24's final policy,
    overall held is −1.8 points (bar: not more than 5 lower) and the sweep +17 (bar: more than
    16 higher). Overall held and behind-the-base held at 1.0 both went slightly *down*. **v24
    @ 160M stays the best policy overall**, and v22_xl @ 340M the best behind the base.
- **Observations (v24_xl, and both runs together):**
  - **The collapse is reproducible.** In both runs `env/success_rate` starts falling when the
    rate reaches ~1e-4 (about 2/3 of the way through the decay) and the policy is gone by the
    end. Both also had `std` ≈ 0.0077–0.0080 at the onset, so "low rate" and "small σ" are
    still not separated; v22_const (constant rate) does that.
  - **Fine-tuning bought nothing that survives the noise** in either run. The first 80M of
    each (rate 3e-4 → 1.5e-4) behaved like plain extra training: small changes, sweep up
    by 17–29, overall flat. The planned benefit, small and stable late updates, never
    happened, because the KL cap and not the rate sets the update size.
  - Expectation wrong again: predicted +3–6 points overall, measured −1.8 at best.
- **What this means for the report:** report v24 @ 160M as the main policy (78.6% held
  overall, sweep 214) and v22_xl @ 340M as the behind-the-base specialist (70.6%, sweep 332).
  Don't use either `_xl` final policy. [**Later:** superseded. v22_const @ 420M replaced
  v22_xl as the specialist the same day; then, judged on the held-out set with averaged
  checkpoints, v22_sw (2026-11-27), v26_long (ideal servo) and v28 (fitted servo, the one
  for the real arm) took over.]
- **Next steps (not scheduled):** if fine-tuning comes back, decay `target_kl` (or the clip
  range) along with the rate, since that's what actually limits each update, and save
  model.zip checkpoints too so a run can be restarted from before a collapse. Whether the
  collapse comes from the low rate or the small σ: v22_const, next.

## v22_const: v22_long continued at a constant rate, to find what collapsed the `_xl` runs — branch `main`

- **Date:** 2026-11-26 (user's request).
- **Goal:** separate the two explanations for the v22_xl / v24_xl collapse. Both runs
  collapsed when the rate reached ~1e-4 *and* `std` reached ~0.0078–0.0080, so they can't
  tell "low rate" from "small σ". Here the rate stays at 3e-4 while `std` keeps shrinking
  with training. Also log how many gradient steps each update really takes, so "a low rate
  means more passes per update" is measured instead of inferred.
- **Changes vs. the parent (v22_long @ 260M):** none to the environment, reward or PPO
  settings; same 160M as v22_xl but the rate stays constant. New in the code:
  `training.GradStepLogger` puts the gradient steps of each update (of at most 40) into
  TensorBoard as `train/grad_steps` (counted with a PyTorch hook on `optimizer.step()`;
  tests pin 8 of 8 with no KL stop and 1 with a tiny cap). It replaces SB3's `verbose=1`,
  which only prints the epoch it stopped in, plus a ~25-line table every update.
- **Config:** `apps/train.py --resume runs/v22_long --name v22_const --steps 160000000`
  (260M → 420M, constant 3e-4). Check after launch: `train/learning_rate` flat at 3e-4,
  `train/grad_steps` appears.
- **"Collapse" means:** `env/success_rate` (10M mean) below 0.20 (it sits at ~0.31 when
  healthy), or in-training eval held below 30% in three evals in a row.
- **Decision rules (written before any results):**
  - *It collapses:* the low rate is cleared; small σ (or something else that grows with
    training) is the suspect. Record `std` and `train/grad_steps` at the onset. The next fix
    to try would be holding σ up (PolicyIK's entropy bonus), not touching the rate.
  - *No collapse and `std` gets to 0.0075 or below* (past where v22_xl had already
    collapsed): small σ alone doesn't do it; the low rate is implicated. Compare
    `train/grad_steps` with v22_xl's regime (inferred: many steps per update at low rate).
  - *No collapse but `std` stays above 0.0078:* inconclusive on σ; says only that 160M more at
    3e-4 is safe.
  - If it doesn't collapse, benchmark the usual set on 340M, 380M and the final policy; the
    reported policy is the one with the highest overall held (home, 1.0), ties within 2
    points broken by the sweep, compared with v22_xl @ 340M.
- **Expectations (to be wrong about):** a collapse, at about the same `std` (~0.008, around
  360–390M), so small σ is the culprit: a weak guess, ~55%. `train/grad_steps` small at
  3e-4 (2–6: the KL cap ends most updates in the first epoch), and creeping up as σ shrinks.
- **Results** (finished 2026-11-26; benchmarks at low priority, 4 workers, alongside v22_ent).
  **No collapse.**
  - **Training curves** (20M bins):

    | steps | `std` | `train/grad_steps` | `approx_kl` | `clip_fraction` | `env/success_rate` | `ep_rew_mean` |
    |---|---|---|---|---|---|---|
    | 260M | 0.0098 | 3.07 | 0.019 | 0.151 | 0.310 | −306 |
    | 300M | 0.0090 | 2.95 | 0.018 | 0.151 | 0.333 | −282 |
    | 340M | 0.0084 | 2.83 | 0.018 | 0.151 | 0.326 | −309 |
    | 380M | 0.0079 | 2.78 | 0.018 | 0.152 | 0.344 | −267 |
    | 400M | 0.0077 | 2.73 | 0.018 | 0.151 | 0.347 | −253 |

    Final `std` 0.0076. `train/learning_rate` flat at 3e-4. In-training eval held 64–80%
    throughout, flips 0.
  - **Reach benchmark** (500 problems, held, same columns as v24's table):

    | | home 1.0 | reached, home 1.0 | full-orientation, home 1.0 | front, home 1.0 | behind base, home 1.0 (of 51) | random 1.0 | home 0.3 |
    |---|---|---|---|---|---|---|---|
    | v22_long @ 260M (parent) | **71.0%** | 82.4% | **66.2%** | **75.1%** | 29 | **66.0%** | 77.0% |
    | v22_const @ 340M | 69.6% | 84.2% | 58.5% | 71.6% | 37 | 63.6% | 76.6% |
    | v22_const @ 380M | 69.8% | 85.6% | 62.3% | 72.7% | 33 | 64.6% | 75.0% |
    | **v22_const @ 420M** | 70.0% | **86.8%** | 59.2% | 71.3% | **39** | 65.0% | **80.0%** |
    | v22_xl @ 340M | 70.6% | 85.8% | 62.3% | 73.0% | 37 | 67.0% | 74.4% |
    | v24 @ 160M (main policy) | 78.6% | 84.6% | 72.3% | 85.3% | 22 | 73.4% | 77.2% |

  - **Behind-the-base sweep** (held, of 510; per speed 0.2 … 1.0, of 102): 340M 347 (61, 73,
    73, 75, 65); 380M 350 (66, 75, 76, 70, 63); **420M 386** (71, 77, 82, 82, 74). Parent 303,
    v22_xl @ 340M 332, v24 214.
  - **Start-on-target probe** (420M; 340M, 380M in brackets): behind stays held 22/26 [21, 20]
    at speed 1.0 and 22/26 [19, 21] at 0.5; front 48/59 [46, 49] and 53/59 [53, 58]. Parent:
    19, 19, 54, 57.
  - **Overhead circle per checkpoint:** keeps flipping (13–86 mm per lap); the final policy is
    on a good side (18–24 mm, base 83–110°).
- **Rules applied:**
  - *Collapse:* none. `std` reached 0.0076, below both collapse onsets (0.0080 in v22_xl,
    0.0077 in v24_xl), while training success *rose* (0.31 → 0.35). By the letter, 0.0076
    falls between the two "no collapse" rules (≤ 0.0075: low rate implicated; > 0.0078:
    inconclusive), a gap I left when writing them. Read honestly: it's past both onsets
    and healthy, so **small σ alone doesn't cause the collapse; the low rate is implicated.**
  - *The policy we report:* **420M** (340M, 380M and 420M are within 2 points overall: 69.6,
    69.8, 70.0; the sweep breaks the tie, 386). It is the new behind-the-base specialist,
    replacing v22_xl @ 340M: same overall, +54 on the sweep. v24 @ 160M stays the main policy.
- **Observations:**
  - **My σ expectation was wrong** (I guessed ~55% for a collapse near σ 0.008). So was my
    earlier downgrading of the low-rate explanation: the low rate is now the main suspect.
  - **`train/grad_steps` tracks σ, as the KL math predicts.** Adam moves each weight by about
    the rate per step, so each step shifts the mean action by a roughly fixed amount, and
    KL ∝ (shift / σ)². Steps before the 0.03 cap then grow like σ / rate. Here σ × 0.79 →
    steps × 0.89 (3.07 → 2.73), and in v22_ent σ × 1.06 → steps × 1.07. My guess that steps
    would *creep up* as σ shrank had the direction backwards.
  - **What that says about the `_xl` runs (extrapolated, not measured):** at the collapse
    onset (rate ≈ 1e-4) updates would have taken ~9 steps, about 2 passes over the batch;
    all 40 only below ~2e-5. Standard PPO runs 10 passes, so "too many passes" looks weak as
    the cause of the onset. The other low-rate candidate, the critic (same rate) falling
    behind, isn't supported by v22_xl's value loss or explained variance either. **The
    mechanism is open.** The test would be a constant 1e-4 from v22_long (parked: the user
    called the training experiments good enough on 2026-11-26).
  - **The practical rule:** don't decay the learning rate under a KL cap. To fine-tune, lower
    the KL target instead, or use an adaptive rate (PolicyIK / RSL-RL), which raises the rate
    whenever the KL is small and so never sits in this regime.
  - **Voxel sampling keeps gaining behind the base with training** (sweep 255 → 303 → 386 over
    160 → 260 → 420M) while overall stays at ~70%; the front gap to v24 (71 vs 85%) doesn't
    close. 160M of extra training bought +83 on the sweep and nothing overall.
    [**Later, 2026-11-26 (review):** the front gap was mostly checkpoint noise: averaged, on
    the held-out set, v22_const holds 85.3% in front against v24's 89.1%.]

## v22_ent: v22_const plus an entropy bonus tuned to hold σ at a safe level — branch `main`

- **Date:** 2026-11-26 (user's request), launched alongside v22_const.
- **Goal:** if small σ is what collapsed the `_xl` runs, holding σ above ~0.008 should prevent
  it. The user preferred a bonus to a hard floor: let σ shrink to a balance point, and put that
  point at a safe level. Paired with v22_const (same 260M checkpoint, same constant rate),
  which is the control; not perfectly clean, since σ starts moving from the first update.
- **Calibration (`runs/analysis/entropy_balance.py`):** on v22_long @ 260M, with every noise
  std rescaled by one factor to a chosen mean (shape kept), the derivative of PPO's policy
  loss along "all stds × e^α", over 40 rollouts of 4,096 transitions each. The entropy loss
  has derivative exactly −5 (one per joint) along that direction, so the bonus that holds σ
  there is that derivative / 5:

  | mean σ | bonus that holds σ |
  |---|---|
  | 0.0099 (as trained) | −0.001 ± 0.005 |
  | 0.0125 | +0.0066 ± 0.006 |
  | 0.015 | +0.0065 ± 0.007 |
  | 0.020 | +0.0133 ± 0.006 |

  So 0.005 should settle σ around 0.012–0.014 and PolicyIK's 0.01 around 0.017 (the level
  v22 had at ~100M). The reward's size doesn't matter (advantages are normalized per
  minibatch, here and in RSL-RL); how hard our own reward pushes σ down does. Caveats: the
  policy adapts to its σ, so the curve will move; and at the trained σ the static push is ~0
  although σ was still shrinking ~2% per 10M, so something this measurement doesn't see
  (later steps in an update, Adam's handling of noise) also pulls σ down. The balance
  point may come out lower than predicted.
- **Changes vs. v22_const:** `--ent-coef 0.005` (new flag in `apps/train.py`; a resumed model
  otherwise keeps its saved 0).
- **Config:** `apps/train.py --resume runs/v22_long --name v22_ent --steps 160000000
  --ent-coef 0.005` (260M → 420M, constant 3e-4). Check after launch: the startup line says
  "entropy bonus 0.005".
- **Decision rules (written before any results; "collapse" as for v22_const):**
  - *v22_const collapses, v22_ent doesn't:* small σ is the cause, and a bonus of this size
    is the fix for long runs.
  - *Both collapse:* σ isn't the cause (or not the only one).
  - *Neither collapses:* nothing learned about the collapse; compare the benchmarks.
  - *Calibration check:* if v22_ent's `std` still falls below 0.009, the bonus was too weak to
    test the idea; say so rather than read the outcome as evidence.
  - If it doesn't collapse, benchmark the usual set on 340M, 380M and the final policy;
    reported policy by the usual rule, compared with v22_const and v22_xl @ 340M.
- **Expectations (to be wrong about):** `std` rises from 0.0099 to ~0.012 within ~40M and then
  stays flat; no collapse (only if σ is the culprit, ~55%); overall held within ±3 points of
  v22_long, possibly a little worse at holding still (more noise while training).
- **Results** (finished 2026-11-26; benchmarks at low priority, 4 workers). **No collapse.**
  - **Training curves** (40M bins): `std` 0.0101 → 0.0104 → 0.0106 → 0.0107, final 0.0109
    (still creeping up, ~+0.0001 per 20M); `train/grad_steps` 3.08 → 3.31 (rising with σ, as in
    v22_const's table); `approx_kl` 0.019 → 0.023; `env/success_rate` 0.30–0.32 throughout;
    `ep_rew_mean` −319 → −274. In-training eval held 58–80%.
  - **Reach benchmark** (500 problems, held, same columns as v24's table):

    | | home 1.0 | reached, home 1.0 | full-orientation, home 1.0 | front, home 1.0 | behind base, home 1.0 (of 51) | random 1.0 | home 0.3 |
    |---|---|---|---|---|---|---|---|
    | v22_long @ 260M (parent) | 71.0% | 82.4% | 66.2% | 75.1% | 29 | 66.0% | 77.0% |
    | v22_ent @ 340M | 68.0% | 84.2% | 59.2% | 74.8% | 17 | 62.6% | 74.6% |
    | **v22_ent @ 380M** | **76.6%** | 86.0% | **72.3%** | **80.0%** | 35 | **69.0%** | 77.4% |
    | v22_ent @ 420M (final) | 65.4% | 86.0% | 44.6% | 71.1% | 19 | 60.2% | 77.2% |
    | v22_const @ 420M (control) | 70.0% | 86.8% | 59.2% | 71.3% | **39** | 65.0% | **80.0%** |
    | v24 @ 160M (main policy) | 78.6% | 84.6% | 72.3% | 85.3% | 22 | 73.4% | 77.2% |

  - **Behind-the-base sweep** (held, of 510): 340M 212; **380M 340** (62, 70, 75, 69, 64); 420M
    253. Control 386, parent 303, v24 214.
  - **Start-on-target probe** (380M; 340M, 420M in brackets): behind stays held 19/26 [10, 14]
    at 1.0 and 21/26 [14, 20] at 0.5; front 52/59 [55, 55] and 56/59 [57, 56].
  - **Overhead circle per checkpoint:** 15–73 mm per lap, still flipping; the final policy is
    on a good side (15–24 mm).
- **Rules applied:**
  - *Neither collapses* (v22_const didn't either): the pair says nothing more about the
    collapse.
  - *Calibration check:* `std` stayed above 0.009 (it rose, to 0.0109), so the bonus did hold
    σ up. It settled lower than predicted (0.012–0.014): the static measurement over-estimated
    the balance point, as its caveat warned.
  - *The policy we report:* **380M** (76.6%, more than 2 points above the others).
- **Observations:**
  - **The checkpoints swing far more than v22_const's**: overall 68.0 → 76.6 → 65.4 and
    full-orientation 59 → 72 → 45 over 80M, against 69.6 / 69.8 / 70.0 for the control. A
    possible reason, not tested: the KL cap limits the mean's move to a fixed number of σ,
    so a larger σ allows larger moves in real units, and each update changes the policy more.
  - **380M is the best balance of any run** (2 points below v24 overall, ~+126 on the sweep),
    but it is the best of three noisy checkpoints, so some of that is selection luck. Its
    neighbours 40M either side are 9–11 points worse. Treat it as a candidate, not a finding. [**Later, 2026-11-26 (review):** on the held-out set it drops to 72.8%: much of the 76.6
    was selection luck.]
  - My expectations: σ rose but less than predicted; no collapse (right, but for the wrong
    reason); "overall within ±3 of v22_long" wrong both ways (+5.6 at 380M, −5.6 at 420M).
  - **Training experiments stop here** (user, 2026-11-26: "good enough for now"; on to the
    real arm). Policies for the arm: v24 @ 160M (main, `policies/v24.npz`), v22_const @ 420M
    (behind the base, `policies/v22_const.npz`), and v22_ent @ 380M as a candidate
    (`policies/v22_ent-380M.npz`).

## v22_sw and v22_ctl: target switches counted as time limits, an A/B fine-tune — branch `main`

- **Date:** 2026-11-27 (user's request; reopens training after "good enough" on 11-26).
- **Goal:** test the review's top finding (`runs/analysis/review-2026-11-26/DESIGN.md`, item 1)
  in training. The target jumps to a new random place ~3 times per episode. PPO's advantage
  sums the critic's surprises over the next ~20 ticks, and just before a jump that surprise is
  mostly about where the next random target lands, which no action changes and the critic can't
  see. Measured on the saved v22_const policy: the 0.5 s before a switch is ~9% of ticks but
  76% of the advantage variance; the critic explains 47% of real returns (TensorBoard's
  `explained_variance` shows 0.84 because SB3 scores it against targets built from its own
  predictions); and 24 batches agreed only 58% of the time (50% = coin flip) on whether to
  correct more or less strongly near the target. Counted as time limits: 100%, pointing the
  same way as a control that uses only ticks far from any switch ("correct less strongly").
  Untested so far: whether training on that cleaner signal makes a better policy.
- **Why v22_const (user's choice) and not v24 (the review's suggestion):** its checkpoints are
  the steadiest of any run (69.6 / 69.8 / 70.0 over 80M), so a real change should stand out of
  the checkpoint noise. Averaged over its last 10 checkpoints it already ties v24 on held-out
  (76.2 vs 75.2).
- **Changes vs. the parent (v22_const @ 420M):** v22_sw adds `--switch-as-time-limit`; v22_ctl
  is the same continuation without it. Nothing else differs: same seed (0), same env settings,
  same constant 3e-4, launched side by side, so both see the same random targets until their
  policies drift apart. New in the code:
  - `ReachEnv.step` puts `info["segment_end_obs"]` on each switch tick: the observation the
    policy would have got had the old target stayed, built from the *same* noisy sensor
    reading. (The review's sketch called `_observe()` twice, which would draw fresh noise and
    shift the random stream. Checked: old and new env give identical observations, rewards
    and dones over 1,350 ticks, glides and `fine_vel` included.)
  - `so101ik/switch_time_limit.py`: `TargetSwitchAsTimeLimit`, a VecEnv wrapper between
    VecMonitor and VecNormalize that turns that into `done` + `TimeLimit.truncated` +
    `terminal_observation`. PPO then bootstraps from V(old-target observation), exactly as
    at the 15 s limit. The arm is not reset. VecMonitor sits inside it, so `ep_rew_mean` and
    `ep_len_mean` still count whole 15 s episodes and stay comparable. Checked in SB3's
    rollout buffer: with the option, new advantage sums start at each switch (ticks 116, 206,
    240, …); without it, only at the episode start.
  - The option is saved in `config.json` and can be changed when resuming.
  - Side effect: VecNormalize also restarts its running return (used only to scale rewards)
    at each switch. Its statistics already hold 420M steps, so 80M more barely move them.
- **Config:**
  `apps/train.py --resume runs/v22_const --name v22_sw --steps 80000000 --switch-as-time-limit`
  and `apps/train.py --resume runs/v22_const --name v22_ctl --steps 80000000`
  (420M → 500M each, ~2 h side by side). Check after launch: v22_sw's startup line says
  "switch as time limit True", v22_ctl's says False.
- **How it's judged** (the review's method): the held-out set (`heldout_v2.npz`, 500
  problems), home start, full speed, held %, **each arm's last 10 checkpoints averaged**
  (`avg_ckpts.py`, i.e. 480–500M), compared as a paired difference on the same problems. Also
  reported, with the same rule: held % with 33 ms command delay (`robust.py --conditions
  cmd1`), behind the base, and the committed benchmark for continuity with older entries.
  The review chose among ~a dozen candidates on the held-out set, so gaps under ~4 points
  count as ties.
- **Decision rules (written before any results):**
  - *v22_sw ≥ v22_ctl + 4 points, nominal or with delay:* the fix helps. Keep it on for any
    later run, and v22_sw (averaged) becomes the candidate policy for the arm.
  - *Within ±4 on both:* no evidence it helps. Record it as a tested negative; the option
    stays off by default.
  - *v22_sw ≤ v22_ctl − 4 on either:* it hurts. Record it, and look at what changed (most
    likely suspect: the policy no longer cares about being well placed for the next target).
  - The control must not move much from its parent: if v22_ctl's averaged held % differs
    from v22_const avg10 (76.2) by more than 4, say so, because then 80M at this rate is
    itself a change and the comparison is weaker.
- **Expectations (to be wrong about):**
  - Nominal held: v22_sw +3 over v22_ctl, so only ~50% chance of clearing the 4-point bar.
  - With 33 ms delay: a clearer gain (~+10), because the cleaned-up gradient says "correct
    less strongly near the target", which is what delay punishes.
  - TensorBoard: `train/value_loss` jumps in v22_sw's first updates (the critic's targets
    change: no more drop at the end of a hold), then `train/explained_variance` ends above
    v22_ctl's (~0.84), since the unpredictable part is gone. `env/success_rate` rises a
    little faster in v22_sw. Near-target loop gain (`loop_gain.py`) lower in v22_sw.
- **Results** (both finished 2026-11-27, ~2.3 h side by side, slowed by other work on the
  machine). **The fix helps, clearly, and most of all under delay.**
  - **Held-out benchmark** (`robust.py`, `heldout_v2.npz`, 500 problems, home start, full
    speed, last 10 checkpoints averaged = 484–500M; output in
    `runs/analysis/review-2026-11-26/ab_sw/`). The parent's average reproduces the review's
    numbers exactly (76.2 / 42.4), so the setup matches.

    | held % | nominal | 33 ms command delay | behind base held (of 65), nominal / delay | `q_cmd` reversals/s, nominal / delay |
    |---|---|---|---|---|
    | v22_const avg10 (parent) | 76.2 | 42.4 | 49 / 20 | 2.6 / 8.3 |
    | v22_ctl avg10 (control) | 72.2 | 28.2 | 42 / 14 | 4.0 / 10.0 |
    | **v22_sw avg10** | **80.8** | **68.6** | **58 / 36** | **2.2 / 4.3** |

    Paired on the same 500 problems (bootstrap 95% CI): v22_sw − v22_ctl **+8.6 points
    nominal** [+5.0, +12.2] (66 problems only v22_sw holds, 23 only the control) and **+40.4
    with delay** [+35.6, +45.2] (217 vs 15). v22_sw − parent: +4.6 [+1.6, +7.8] and +26.2
    [+21.6, +31.0].
  - **Training curves** (20M bins, 420 → 480M):

    | | `value_loss` | `explained_variance` | `std` | `env/success_rate` | `ep_rew_mean` | `eval/held_pct` |
    |---|---|---|---|---|---|---|
    | v22_sw | 0.0098 → 0.0107 | 0.990 → 0.991 | 0.0074 → 0.0060 | 0.41 → 0.48 | −202 → −99 | 72 → 78 |
    | v22_ctl | 0.081 → 0.081 | 0.857 → 0.860 | 0.0075 → 0.0071 | 0.35 → 0.34 | −266 → −262 | 71 → 69 |

    `ep_rew_mean` and `env/success_rate` compare directly (VecMonitor sits inside the wrapper,
    so both count whole 15 s episodes). `value_loss` and `explained_variance` don't: v22_sw's
    critic is scored on returns that stop at each switch.
- **Rules applied:**
  - *v22_sw ≥ v22_ctl + 4, nominal or with delay:* yes, both (+8.6 and +40.4). **The fix
    helps: keep `--switch-as-time-limit` on for later runs. v22_sw (averaged) is the new
    candidate policy for the arm.** [**Later:** confirmed from scratch by v26; for the
    real arm, v28 (fitted servo) replaced v22_sw on 2026-11-28.]
  - *Control vs. its parent:* v22_ctl's average is 4.0 points below v22_const's (−14.2 with
    delay), right at the 4-point line I set. So 80M more at this rate is itself a small change
    (downhill), and part of v22_sw's lead over the control is the control slipping. Against
    the parent, v22_sw still gains +4.6 and +26.2.
- **Observations:**
  - **My expectations:** nominal +3 (actual +8.6: better than I guessed); delay ~+10 (actual
    +40: far better). The direction of the delay gain was right: v22_sw corrects less often
    (reversals 4.3/s against 10.0/s with delay). Wrong: I expected `value_loss` to *jump* at
    first as the critic's targets changed; it *fell* 8× from the first update and stayed there,
    since the new targets are much easier to predict (see the new entry in the TensorBoard
    guide). `env/success_rate` rose (0.41 → 0.48) while the control's stayed flat.
  - **σ shrank faster in v22_sw** (0.0074 → 0.0060 vs 0.0075 → 0.0071): a cleaner gradient
    lets the policy commit sooner. The `_xl` runs collapsed around σ ≈ 0.008 with a decaying
    rate; this run is at a constant rate and shows no sign of that, but watch it in longer runs.
  - **Not yet measured:** near-target loop gain (`loop_gain.py`), and the real arm. With delay
    being the real arm's main problem, v22_sw is the policy to try there next.

## v25 and v26: from-scratch run with same settings as v22_sw and v24 — branch `main`

- **Date:** 2026-11-27, ~19:45, launched side by side on the Windows desktop (first runs
  there; see Infrastructure notes). Two earlier launches were thrown away: the first v25 was
  missing `--reachable` (v22 had it), and the second pair ran at `--workers 4
  --envs-per-worker 64`, which turned out slower on this CPU.
- **Goal:** keep testing the review's top finding (`runs/analysis/review-2026-11-26/DESIGN.md`,
  item 1), since the v22_sw fine-tune beat its control (+8.6 points nominal, +40.4 with
  delay). The fine-tune only switched it on at 420M; these runs have it from step 0. They are
  also the new baselines for the fitted-servo experiment that comes next. v24 seems to suffer
  badly from servo lag, so it's worth seeing whether the fix helps it.
- **Changes:**
  - v25 vs v22: `--switch-as-time-limit`. Otherwise the same as v22 (voxel sampling,
    reachable, no glides, no behind practice).
  - v26 vs v24: `--switch-as-time-limit`. Otherwise the same.
  - Both on the ideal (vendored) servo, the default, like every run before them.
- **Config:**
  - v25: `apps/train.py --obs multi_w --reward v3_smooth --sde --squash --near --action-mode expo --zero-bias --workers 8 --envs-per-worker 32 --batch-size 8192 --limit-margin 1.0 --reachable --steps 160000000 --no-glides --sampling voxel --switch-as-time-limit --name v25`
  - v26: `apps/train.py --obs multi_w --reward v3_smooth --sde --squash --near --action-mode expo --zero-bias --workers 8 --envs-per-worker 32 --batch-size 8192 --limit-margin 1.0 --reachable --no-glides --behind-practice 0.25 --steps 160000000 --switch-as-time-limit --name v26`
- **Measurements:** as for v22_sw/v22_ctl: the held-out benchmark (`robust.py`,
  `heldout_v2.npz`, nominal and 33 ms delay, last 10 checkpoints averaged), against v22 and
  v24 at 160M.
- **Results** (both finished 2026-11-28 ~10:16, ~14.5 h side by side, ~3,100 fps each).
  **v26 clearly beats v24; v25 is *worse* than v22 nominally. On the fitted servo every
  policy collapses.**
  - **Held-out benchmark** (500 problems, home start, full speed, last 10 checkpoints
    averaged = 144–160M; run 2026-11-28 next to the two continuations, ~13 min per servo at 4
    workers). Run with `runs/analysis/review-2026-11-26/robust.py --servo ideal|fitted`, a
    new option (default `ideal`, unchanged numbers): the fitted servo's stiffness, damping,
    friction and one-tick delay underneath every condition, checked against `SimArm` on 90
    random commands (identical). Averaged with `avg_ckpts.py`. Output in `ab_v25v26/`.
    v22_sw's ideal-servo numbers reproduce the logged ones (80.8 nominal; 67.6 vs 68.6 with delay, likely Windows vs. Linux floating
    point, since the vendored servo equals `IDEAL_ACTUATOR` exactly).

    | held % (behind base held, of 65; flips/s) | ideal | ideal + 33 ms | fitted | fitted + 33 ms |
    |---|---|---|---|---|
    | tuned DLS | 83.0 (32; 0.0) | 83.4 (33; 0.0) | **66.4** (12; 0.7) | 0.4 (0; 2.3) |
    | v22 avg10 @ 160M | 56.6 (28; 3.1) | 35.4 (20; 6.2) | 6.0 (1; 8.2) | 1.4 (0; 8.5) |
    | **v25** avg10 @ 160M | 48.6 (21; 6.3) | 37.4 (12; 8.4) | 4.2 (0; 13.3) | 3.2 (0; 12.9) |
    | v24 avg10 @ 160M | 73.4 (30; 2.0) | 52.0 (23; 5.1) | 12.0 (3; 7.1) | 4.6 (3; 7.6) |
    | **v26** avg10 @ 160M | **81.8** (41; 1.8) | **73.8** (31; 3.6) | 8.2 (0; 8.2) | 4.6 (0; 8.5) |
    | v22_sw avg10 @ 500M | 80.8 (58; 2.3) | 67.6 (35; 4.3) | 21.4 (2; 8.4) | 12.2 (0; 9.2) |

    Paired on the same problems (bootstrap 95% CI), ideal servo: v26 − v24 **+8.4** [+5.2,
    +11.6] nominal and **+21.8** [+17.0, +26.6] with delay; v25 − v22 **−8.0** [−12.6, −3.4]
    nominal and +2.0 [−3.2, +7.2] with delay; v26 − v22_sw +1.0 [−2.0, +4.0] and +6.2 [+2.8,
    +10.0]. Fitted servo: v26 − v24 −3.8 [−7.2, −0.4]; v26 − v22_sw −13.2 [−17.0, −9.6].
  - **Training curves** (20M bins; parent run on the same steps underneath):

    | | `env/success_rate` 0–20 / 40–60 / 140–160M | `eval/held_pct` 40–60 / 140–160M (last) | `ep_rew_mean` 140–160M | `std` at 160M | `value_loss` / `explained_variance` 140–160M |
    |---|---|---|---|---|---|
    | v25 | 0.003 / 0.085 / 0.33 | 5 / 38 (46) | −588 | 0.0110 | 0.013 / 0.994 |
    | v22 | 0.002 / 0.026 / 0.18 | 7 / 52 (48) | −586 | 0.0139 | 0.079 / 0.865 |
    | v26 | 0.013 / 0.370 / 0.52 | 78 / 83 (80) | +196 | 0.0067 | 0.013 / 0.991 |
    | v24 | 0.004 / 0.067 / 0.36 | 20 / 77 (80) | −38 | 0.0102 | 0.089 / 0.861 |

    (`value_loss` and `explained_variance` don't compare across the option; see the
    TensorBoard guide.)
- **Observations:**
  - **v26 at 160M matches v22_sw at 500M** on the ideal servo (81.8 vs 80.8 nominal) and
    beats it with delay (73.8 vs 67.6), in a third of the steps: the switch fix from step 0
    helps v24's recipe a lot.
  - **v25 is the surprise:** −8 points against v22 nominally despite its higher training
    success rate, with the most thrashing (6.3 flips/s) and by far the most collisions (21
    self, 11 floor, 8 base episodes; the others have ≤ 7, 2 and 0). The 50-problem eval's
    flip count (6/s) was a real warning. Untested guess: v25 hasn't left an early aggressive
    phase that v22 had by 160M, or the voxel recipe needs longer with the option on; v25_long
    will show which. [**Later, 2026-12-03:** neither. v25_long got worse with more
    training (−6.4 points by 480M) and kept thrashing.]
  - **The fitted servo breaks every policy** (4–21% held, 7–13 flips/s), while tuned DLS
    still holds 66%. That matches what the user saw on the real arm. It's not just the delay:
    ideal + 33 ms costs v26 only 8 points, while fitted (the same 33 ms plus a soft, damped,
    stickier servo) costs it 74. A policy trained on a stiff servo that follows its command
    almost at once overshoots on one that lags by a time constant. All the gains above
    are on the ideal servo and don't carry over. **The servo experiment (`--actuator fitted`
    or `randomized`) matters more than anything else in the queue.**
  - **DLS has a cliff too:** fine on ideal + 33 ms (83%) and fitted (66%), but fitted + 33 ms
    drops it to 0.4%, so ~67 ms total plus a soft servo is past what its gain tolerates.
    **Retuning fixes it** (2026-11-28, `robust.py` controllers `dls:g…_d…_c…_l…`; output in
    `runs/analysis/review-2026-11-26/dls_fitted/`). Swept on the *committed* set, fitted
    servo, then scored on the held-out set:
    - Sweep 1 (gain, damping 0.1, clamp 0.05): gain 0.1 / 0.15 / 0.2 / 0.3 / 0.4 / 0.5 held
      54 / 74 / 84 / 86 / 87 / 69%. A plateau at 0.3–0.45. Lower gains are slower (median
      time to reach 2.0 s at 0.3, 1.7 s at 0.4 and 0.5).
    - A "lead" variant that measures the error at q + lead (q_cmd − q), counting part of what
      is commanded as done, is much worse (lead 0.25 / 0.5 / 1: 69 / 33 / 10%): it stops
      3–13 mm short, because friction leaves the arm short of its command.
    - Sweep 2 at gain 0.4: damping 0.05 changes nothing, 0.2 costs 16 points. The error clamp
      (0.03, 0.08, none) moves it by under a point.
    - Held-out, held % (ideal / ideal + 33 ms / fitted / fitted + 33 ms):

      | DLS | ideal | ideal + 33 ms | fitted | fitted + 33 ms |
      |---|---|---|---|---|
      | tuned (gain 0.5) | 83.0 | 83.4 | 66.4 | 0.4 |
      | gain 0.4 | 82.8 | 83.2 | 83.4 | 19.0 |
      | **gain 0.3** | 82.2 | 82.2 | **83.0** | **82.8** |

    - **Gain 0.3 is the robust choice:** within a point of its best everywhere, while 0.4 is
      still on the edge of the cliff with 33 ms more. (Chosen partly on the held-out delay
      column, a mild peek; 0.3 was already on the committed-set plateau, at 86.0.)
    - Reached ≈ held for every DLS row: its ~17% failures are targets it never gets to (stuck
      on joint limits from home), not precision.
    - **So the bar for v27/v28 on the fitted servo is ~83%, not 66%.** Note retuned DLS also
      beats every policy on the *ideal* servo (best: v26 81.8). The policies' edge is behind
      the base (v22_sw holds 58 of 65 there, DLS 32–34).
  - **v26 got to v24's final level in about a third of the steps:** `eval/held_pct` 78 in the
    40–60M bin, where v24 had 20; v24 reached 77 only at 140–160M. `ep_rew_mean` and
    `env/success_rate` (comparable across the option: VecMonitor counts whole episodes) are
    ahead from the start and still ahead at 160M (+196 vs −38; 0.52 vs 0.36).
  - **v25 vs v22 is mixed:** training success rate nearly double (0.33 vs 0.18) but the same
    `ep_rew_mean` and a similar 50-problem eval (46 vs 48 last; ±7 by chance). Its last two
    evals show 6 flips/s (v26: 0), so it may still thrash near some targets. The 500-problem
    benchmark has to decide this one.
  - **σ falls faster with the option**, as in v22_sw: v26 is already at 0.0067 at 160M with a
    constant rate, below the ~0.008 where the `_xl` runs collapsed (those had a decaying
    rate, so it may not be the same mechanism). Watch `train/std` and `eval/held_pct` in the
    continuation.
  - **New TensorBoard pattern:** without the option `value_loss` *climbs* through a run (v22
    0.05 → 0.08, v24 0.05 → 0.09); with it, it *falls* (v25 0.021 → 0.013). Added to the
    guide.
- **Next steps:** continue both for 320M more (v25_long, v26_long, below), then benchmark.
  The servo answer is v27/v28 (v25/v26 trained from scratch on the randomized servo, on the
  other machine): none of these ideal-servo policies works on the fitted servo, so they are
  the runs to watch. Their bar on the fitted servo is DLS retuned to gain 0.3: 83.0%, and
  82.8% with 33 ms more (see the DLS observation above).

## v25_long and v26_long: v25 and v26 continued for 320M — branch `main`

- **Date:** 2026-11-28, launched side by side on the Windows desktop. Expected ~29 h at
  ~3,100 fps each.
- **Goal:** both were still improving at 160M (v25's success rate still rising ~0.025 per 20M,
  v26's eval flat but `ep_rew_mean` still rising). Give them the length v22 got in total
  (v22 → v22_long → v22_const reached 420M) so they can be compared with v22_sw at a similar
  step count, and so the fitted-servo experiment starts from converged baselines.
- **Changes vs. the parents:** none. Same config (saved in `config.json`: switch as time limit
  on, ideal servo), constant rate 3e-4, seed 0, 8 × 32 envs. 160M → 480M.
- **Config:**
  - `apps/train.py --resume runs/v25 --name v25_long --steps 320000000 --workers 8 --envs-per-worker 32`
  - `apps/train.py --resume runs/v26 --name v26_long --steps 320000000 --workers 8 --envs-per-worker 32`
  - Check after launch: the startup line says "switch as time limit True", "actuator ideal",
    "starting at step 160,006,144".
- **Measurements:** held-out benchmark (`robust.py --servo ideal|fitted`, `heldout_v2.npz`, nominal and
  33 ms command delay, on both the ideal and the fitted servo), last 10 checkpoints averaged
  (`avg_ckpts.py`), at 320M and at 480M, against the 160M parents and v22_sw avg10
  (table in the v25/v26 entry).
- **Expectations (to be wrong about):**
  - v26_long holds at least as well as v22_sw by 480M (≥ 80 nominal), with less of a gain
    from 160M on than v25_long (it's already near its plateau).
  - v25_long gains more (+10 or so over 160M) and its flips/s comes down.
  - σ keeps shrinking; if `eval/held_pct` drops while σ falls below ~0.005, that's the `_xl`
    collapse again, at a constant rate this time.
- **Results** (both finished 2026-11-29 14:18, ~27 h side by side; benchmarked 2026-12-03,
  output in `runs/analysis/review-2026-11-26/ab_v25v26_long/`). **v26 plateaued near where
  it was at 160M, a little better; v25 got worse.**
  - **Held-out benchmark** (500 problems, home start, full speed, last 10 checkpoints
    averaged: 302–320M and 464–480M; `avg_ckpts.py` gained an optional "up to step"
    argument for the 320M one). Held % (behind base held, of 65; flips/s):

    | | ideal | ideal + 33 ms | fitted | fitted + 33 ms |
    |---|---|---|---|---|
    | v25 @ 160M | 48.6 (21; 6.3) | 37.4 (12; 8.4) | 4.2 | 3.2 |
    | v25_long @ 320M | 43.0 (26; 6.6) | 30.4 (13; 9.5) | 6.2 | 2.4 |
    | v25_long @ 480M | 42.2 (21; 6.8) | 29.4 (7; 9.5) | 2.8 | 2.6 |
    | v26 @ 160M | 81.8 (41; 1.8) | 73.8 (31; 3.6) | 8.2 | 4.6 |
    | v26_long @ 320M | 82.0 (51; 1.7) | 71.8 (28; 3.7) | 11.2 | 4.8 |
    | **v26_long @ 480M** | **83.6 (54; 1.5)** | **76.2 (31; 3.1)** | 9.6 | 4.6 |
    | v22_sw @ 500M | 80.8 (58; 2.3) | 67.6 (35; 4.3) | 21.4 | 12.2 |
    | DLS gain 0.3 | 82.2 (32; 0.0) | 82.2 (32; 0.0) | 83.0 | 82.8 |

    Paired (bootstrap 95% CI), ideal servo: v26_long@480 − v26@160 +1.8 [−0.6, +4.2]
    nominal, +2.4 [−0.2, +5.0] with delay; v25_long@480 − v25@160 **−6.4** [−10.8, −2.0]
    and **−8.0** [−12.2, −3.8]; v26_long@480 − v22_sw **+2.8** [+0.2, +5.4] and **+8.6**
    [+5.0, +12.2].
  - **Training curves** (40M bins, 160 → 480M): both flat. v25_long `env/success_rate`
    0.35 → 0.35, `eval/held_pct` 45 → 36, `std` 0.0103 → 0.0067. v26_long success 0.52 →
    0.51, eval 85 → 84 (83.8–87.7 throughout), `std` 0.0063 → 0.0041.
- **Expectations vs. results:**
  - v26_long ≥ 80 nominal: yes (83.6), and it beats v22_sw (+2.8 nominal, +8.6 with delay),
    with a third more targets behind the base than at 160M (54 vs 41 of 65). But the gain
    since 160M is small (+1.8, within noise), as expected.
  - v25_long +10 over 160M with fewer flips: **wrong**. It lost 6–8 points, and flips stayed
    at ~7/s. Its collisions also grew (20 floor and 21 self episodes nominal, 8 base).
  - σ collapse: **no**. v26_long's σ went to 0.0041 at a constant rate with `eval/held_pct`
    steady, so the `_xl` collapse needs more than a small σ (most likely the decaying rate).
- **Observations:**
  - **v26_long is the best ideal-servo policy so far,** and on that servo it matches
    retuned DLS overall (83.6 vs 82.2–83.0) while holding 54 of 65 behind the base against
    DLS's 32. With 33 ms of delay DLS is still ahead (82.2 vs 76.2).
  - **On the fitted servo nothing changed:** 9.6% for v26_long, like v26. More ideal-servo
    training doesn't transfer. The fitted-servo comparison is v27/v28 against DLS.
  - **v25 (the voxel recipe with the switch option) is a dead end as it stands.** v22's recipe
    without the option reached 56.6 at 160M and 76 by 420M; with it, v25 peaks near 49 and
    declines while thrashing. v26's recipe (joint sampling, behind practice) gets the full
    benefit of the option. Untested why: voxel sampling puts more targets in hard places,
    and with the critic no longer seeing past a switch maybe those hold attempts teach it
    to keep correcting. Not worth chasing unless voxel sampling is needed again.
- **Next steps:** v26_long (480M avg10) is the ideal-servo candidate. Fitted-servo work
  continues from v28 (v26's recipe), not v27.

## v27 and v28: v25 and v26 on the randomized, fitted servo, 320M — branch `main`

- **Date:** 2026-11-28, launched side by side on the WSL laptop (18 threads), while
  v25_long/v26_long run on the Windows desktop.
- **Goal:** the first runs with the servo fitted to the real arm (`so101ik/actuator.py`,
  `docs/real-arm-characterization.md`). The real STS3215s answer 2–3 ticks later than the
  vendored sim servo, rise slowly with no overshoot, and stop short. Every policy so far was
  trained on the stiff, instant servo, and they collapse under a 33–66 ms delay. Training on a
  servo drawn around the fit each episode (domain randomization) should give a policy that
  holds on the real arm, which is the sim-to-real fix the characterization doc named.
- **Changes vs. the parents:**
  - v27 vs v25: `--actuator randomized` and 320M steps instead of 160M. Otherwise the same
    (voxel sampling, reachable, no glides, no behind practice, switch as time limit).
  - v28 vs v26: `--actuator randomized` and 320M instead of 160M. Otherwise the same
    (behind practice 0.25, reachable, no glides, switch as time limit).
  - Twice the steps because a laggy, soft servo is a harder control problem and is expected to
    learn more slowly.
  - Randomized servo: each episode draws kp 10–20 N m/rad, kv 0.6–1.0 N m s/rad, friction
    0.06–0.2 N m and a command delay of 20–60 ms (`ACTUATOR_RANGES`, about ±30% around
    `FITTED_ACTUATOR`).
- **Config:**
  - v27: `apps/train.py --obs multi_w --reward v3_smooth --sde --squash --near --action-mode expo --zero-bias --workers 8 --envs-per-worker 32 --batch-size 8192 --limit-margin 1.0 --reachable --steps 320000000 --no-glides --sampling voxel --switch-as-time-limit --actuator randomized --name v27`
  - v28: `apps/train.py --obs multi_w --reward v3_smooth --sde --squash --near --action-mode expo --zero-bias --workers 8 --envs-per-worker 32 --batch-size 8192 --limit-margin 1.0 --reachable --no-glides --behind-practice 0.25 --steps 320000000 --switch-as-time-limit --actuator randomized --name v28`
  - Check after launch: each startup line says "actuator randomized" and "switch as time
    limit True". Expected ~9–11 h side by side (v22_sw/v22_ctl ran at ~9,700 fps each here).
- **Reading the curves:** these don't compare directly with v25/v26. `env/success_rate` and
  `ep_rew_mean` come from a laggier arm, and `eval/held_pct` is scored on `FITTED_ACTUATOR`
  (`training.eval_actuator`), not the ideal servo. Lower numbers than the parents' don't by
  themselves mean a worse policy.
- **Measurements:** held-out benchmark (`heldout_v2.npz`, 500 problems, home start, full speed,
  last 10 checkpoints averaged), against v25_long/v26_long at a similar step count, on (a) the
  ideal servo nominal and with 33 ms delay, as before, and (b) the fitted servo, for both these
  runs and their parents. `robust.py` has no fitted-servo condition yet; it needs one first.
  Then the real arm, which is the measurement that matters.
- **Expectations (to be wrong about):**
  - Slower learning than the parents: `env/success_rate` well behind v25/v26 at every step, and
    v28 still ahead of v27 (as v26 was of v25).
  - On the fitted servo, v28 beats v26_long by a wide margin (≥ +20 held %), since v26 never saw
    lag. On the ideal servo, nominal, it gives back a few points against v26_long.
  - σ settles higher than in the parents (more noise from the servo, so less pressure to
    shrink it), and the policy's near-target corrections are gentler (fewer `q_cmd`
    reversals/s).
- **Results** (both finished 2026-11-28 20:40, ~8.9 h side by side, ~9,940 fps each; memory
  ran at 12 of 13 GB with no trouble). **The servo collapse runs in reverse: v28 holds 75% on
  the fitted servo, where its ideal-servo parent holds 8%, and 15% on the ideal servo, where
  the parent holds 82%. v28 is still 8 points behind retuned DLS on the fitted servo.**
  - **Held-out benchmark** (`robust.py --servo ideal|fitted`, `heldout_v2.npz`, 500 problems,
    home start, full speed, last 10 checkpoints averaged = 304–320M, run 2026-11-28 on the WSL
    laptop at 2 × 6 workers; output and `paired.py` in `ab_v27v28/`). Reference rows are
    copied from the v25/v26 entry (`ab_v25v26/`, `dls_fitted/`); the problems are fixed, so
    rows pair across the runs.

    | held % (behind base held, of 65; flips/s) | ideal | ideal + 33 ms | fitted | fitted + 33 ms |
    |---|---|---|---|---|
    | DLS gain 0.3 (retuned) | 82.2 (32; 0.0) | 82.2 (32; 0.0) | **83.0** (34; 0.0) | **82.8** (33; 0.1) |
    | naive IK (pseudo-inverse, gain 0.5) | 72.6 (7; 1.0) | 74.4 (11; 0.7) | 42.8 (4; 1.8) | 0.0 (0; 2.5) |
    | naive IK, gain 0.3 | 72.4 (7; 1.0) | 74.4 (11; 0.7) | 77.4 (21; 0.4) | 71.0 (16; 0.8) |
    | v25 avg10 @ 160M (ideal-trained) | 48.6 (21; 6.3) | 37.4 (12; 8.4) | 4.2 (0; 13.3) | 3.2 (0; 12.9) |
    | v26 avg10 @ 160M (ideal-trained) | **81.8** (41; 1.8) | **73.8** (31; 3.6) | 8.2 (0; 8.2) | 4.6 (0; 8.5) |
    | v22_sw avg10 @ 500M (ideal-trained) | 80.8 (58; 2.3) | 67.6 (35; 4.3) | 21.4 (2; 8.4) | 12.2 (0; 9.2) |
    | **v27** avg10 @ 320M (randomized) | 7.0 (6; 14.6) | 2.8 (1; 15.0) | 48.8 (11; 7.2) | 38.8 (4; 7.6) |
    | **v28** avg10 @ 320M (randomized) | 15.0 (7; 14.2) | 8.8 (4; 14.0) | **75.2** (36; 3.8) | **70.6** (34; 4.1) |

    Paired on the same problems (bootstrap 95% CI), held-% points:

    | A − B | ideal | ideal + 33 ms | fitted | fitted + 33 ms |
    |---|---|---|---|---|
    | v28 − v26 @ 160M | −66.8 [−70.8, −62.6] | −65.0 [−69.4, −60.8] | **+67.0** [+62.6, +71.0] | **+66.0** [+61.4, +70.2] |
    | v27 − v25 @ 160M | −41.6 [−46.2, −36.8] | −34.6 [−38.8, −30.4] | +44.6 [+39.8, +49.2] | +35.6 [+31.0, +40.2] |
    | v28 − v27 | +8.0 [+4.6, +11.6] | +6.0 [+3.4, +8.8] | +26.4 [+22.0, +31.0] | +31.8 [+27.2, +36.2] |
    | v28 − v22_sw | −65.8 [−70.0, −61.4] | −58.8 [−63.2, −54.4] | +53.8 [+49.2, +58.2] | +58.4 [+54.0, +62.6] |
    | v28 − DLS gain 0.3 | −67.2 [−71.4, −62.8] | −73.4 [−77.2, −69.2] | **−7.8** [−10.6, −5.0] | **−12.2** [−15.6, −9.2] |
    | v28 − naive IK | −57.6 [−62.6, −52.8] | −65.6 [−70.0, −61.0] | **+32.4** [+27.8, +36.8] | **+70.6** [+66.6, +74.6] |
    | v28 − naive IK, gain 0.3 | −57.4 [−62.2, −52.8] | −65.6 [−70.0, −61.2] | −2.2 [−5.4, +1.0] | −0.4 [−4.2, +3.4] |
    | DLS gain 0.3 − naive IK, gain 0.3 | +9.8 [+7.0, +12.6] | +7.8 [+5.4, +10.4] | +5.6 [+3.4, +7.8] | +11.8 [+8.8, +14.8] |

    Naive IK (`DLSController(preset="naive")`: no damping, no error clamp) was added to
    `robust.py` as `naive` on 2026-11-28; the gain-0.3 variant is `dls:g0.3_d0_cnone`. Output
    in `naive/`. Naive IK has the most self-collision episodes of anything here (15–25 per
    condition; DLS 0–1, v28 6–11), and textbook naive on fitted + 33 ms hits the floor in 58
    episodes.

    Reached %, ideal / fitted servo, nominal: v27 75.0 / 73.4, v28 75.8 / 79.6. Self-collision
    episodes on the fitted servo: v28 10 (nominal) and 11 (+33 ms), DLS 1, v27 1–3.
  - **Training curves** (20M bins; the parents' rows are copied from the v25/v26 entry above;
    they ran on the ideal servo, so the columns compare only as rough levels):

    | | `env/success_rate` 0–20 / 40–60 / 140–160 / 300–320M | `eval/held_pct` 40–60 / 140–160 / 300–320M (last 5) | `ep_rew_mean` 140–160 / 300–320M | `std` at 160 / 320M | `eval/flips_per_s`, last 5 |
    |---|---|---|---|---|---|
    | v27 (randomized) | 0.003 / 0.105 / 0.270 / 0.298 | 21 / 53 / 52 (58, 52, 56, 48, 54) | −677 / −613 | 0.0117 / 0.0082 | 3.0–4.0 |
    | v25 (ideal) | 0.003 / 0.085 / 0.33 / – | 5 / 38 / – (46 last) | −588 / – | 0.0110 / – | ~6 (last two) |
    | v28 (randomized) | 0.005 / 0.158 / 0.368 / 0.399 | 55 / 70 / 78 (84, 78, 78, 80, 78) | −78 / −59 | 0.0093 / 0.0066 | 0.1–0.4 |
    | v26 (ideal) | 0.013 / 0.370 / 0.52 / – | 78 / 83 / – (80 last) | +196 / – | 0.0067 / – | 0 |

    `eval/held_pct` for v27/v28 is scored on `FITTED_ACTUATOR`, and v25/v26's on the ideal
    servo. Last eval (50 problems, fitted servo): v28 held 78%, median final error 2.4 mm;
    v27 held 54%, 3.3 mm. `value_loss` / `explained_variance` at 300–320M: v27 0.010 / 0.995,
    v28 0.012 / 0.993 (the same regime as the parents, since both have the switch option).
    `train/grad_steps` at 300–320M: 1.9 (v27), 1.7 (v28).
- **Observations:**
  - **The mismatch cuts both ways, and about equally.** Ideal-trained v26 loses 74 points
    moving to the fitted servo. Randomized-trained v28 loses 60 moving to the ideal one, and
    the paired gaps are mirror images (−66.8 / +67.0). The training range (kp 10–20 N m/rad,
    delay 20–60 ms) is nowhere near the ideal servo (kp 998, no delay), so the ideal servo is
    out of distribution for v27/v28. Neither family generalizes across that gap. DLS holds
    82–83% on both.
  - **On the ideal servo v27/v28 reach but can't hold:** reached 75% against held 7–15%, with
    ~14 flips/s, the most of any controller benchmarked. That fits a policy that learned to
    push hard because its servo answers slowly: a stiff, instant servo follows the push at
    once, so it overshoots and rings around the target. (An interpretation; the near-target
    gain wasn't measured.)
  - **On the fitted servo v28 is the best policy so far, but not better than DLS.** At 75.2% it
    is 7.8 points behind retuned DLS (−12.2 with 33 ms more). Of the problems only one of them
    holds, DLS has 47 and v28 8. Behind the base they tie (36 vs 34 of 65), so the policies'
    old edge there (v22_sw 58 vs DLS 32 on the ideal servo) is gone on this servo. Losing only
    4.6 points to 33 ms more delay (total ~67 ms, beyond the 60 ms it trained on) is the
    robustness the randomization was for; DLS at its old gain lost everything there.
  - **v28 still flips 3.8/s on the fitted servo** (DLS 0.0), and has 10× DLS's self-collision
    episodes (10 vs 1).
  - **Against naive IK, v28 wins on the fitted servo only if naive keeps its textbook gain.**
    Naive at gain 0.5 holds 42.8% there and 0.0% with 33 ms more, where v28 holds 75.2% and
    70.6% (+32.4 and +70.6). At gain 0.3 naive holds 77.4% and 71.0%, and v28 ties it (−2.2 and
    −0.4, both intervals spanning 0). Behind the base v28 is still ahead (36 vs 21 of 65). So
    on this servo the gain does most of the work: retuning it takes naive from 43% to 77%, and
    damping plus the error clamp add another 5.6 (11.8 with delay) on top. The policy learned
    roughly what a retuned textbook IK gets, without anyone picking its gain.
  - **Naive's gain barely matters on the ideal servo** (72.6 vs 72.4; tuned DLS 83.0 vs 82.2
    too). Likely because the stiff servo follows any of these steps within a tick, so the
    gain only shows up once the servo lags (not checked).
  - **v27 plateaued from ~180M.** `env/success_rate` sat at 0.28–0.30 for the last ~140M and
    `eval/held_pct` at ~46–58. The extra 160M bought almost nothing for v27 (+0.03 success,
    eval flat). v28 was still creeping up: success 0.368 → 0.399, eval held 70 → 78 from 160M
    to 320M.
  - **v27 thrashes near some targets; v28 doesn't.** v27's eval shows 3–4 flips/s to the end,
    and v25 already showed ~6 on the ideal servo, while v28 (like v26) stays near 0. So the
    voxel-sampled, no-behind-practice setup keeps a flipping habit regardless of servo, and the
    laggy servo didn't cure it. (This is the "thrashing near the target" pattern in the
    TensorBoard guide.)
  - **On the same steps, v28 trails v26** (success 0.37 vs 0.52 at 140–160M, `ep_rew_mean`
    −78 vs +196), as expected on a harder arm. **v27 doesn't clearly trail v25:** it was ahead
    at 40–60M (0.105 vs 0.085) and behind at 140–160M (0.27 vs 0.33). The servo cost the v24/v26
    setup more than the v22/v25 one.
  - **No collapse at a constant rate,** although v28's σ reached 0.0066, below both `_xl`
    collapse onsets (~0.0078–0.0080). It fits v22_const: small σ alone doesn't collapse a
    constant-rate run.
  - **My expectations:** "slower learning than the parents at every step" was right for v28 and
    only partly right for v27 (ahead early). "v28 ahead of v27": right. "σ settles higher": true
    at 160M (0.0117 vs 0.0110, 0.0093 vs 0.0067), but σ kept shrinking and v28 ended at v26's
    160M level, so the servo noise slows the shrink and doesn't stop it. "v28 beats v26 by
    ≥ +20 on the fitted servo": right, by far more (+67, against v26 at 160M; v26_long hasn't
    been benchmarked). **"On the ideal servo it gives back a few points": badly wrong.** It
    gave back 67 and collapsed, the mirror image of v26. I assumed a stiff, instant servo is
    an easier plant; for a policy tuned to lag it isn't. `q_cmd` reversals/s wasn't measured
    (`robust.py` reports flips/s, which I've used instead).
  - **On whether to continue at a lower rate:** the user suggested resuming the last 45M at
    1/10 the rate once both looked converged at 275M. We dropped it because 3e-5 is below the
    ~1e-4 at which the `_xl` runs collapsed, and the KL cap, not the rate, sets the update size
    (see v22_const). Both ran to 320M at 3e-4 instead.
- **Problems:** none in the runs. A wait-for-first-update loop on `runs/v27.log` never
  finished: SB3's progress table goes to TensorBoard only, so the log holds just the startup
  line and the 2M-step eval lines. Read `time/fps` from the event files instead.
- **Next steps:**
  - **v28 (averaged, `ckpts/v28_avg10.npz`) is the policy to try on the real arm**, ahead of
    v22_sw, since the fitted servo predicts the real arm far better than the ideal one (see
    `docs/real-arm-characterization.md`). The comparison to make there is v28 vs DLS gain 0.3.
  - The ideal-servo collapse doesn't matter for the real arm, but it says the policy is tuned
    to one band of servo behaviour. If the real arm turns out to sit outside the randomized
    range, widening the range is the fix to consider (future work, not scheduled).

## v29 and v30: v28 + clean error inputs, the 2 mm channel and a holding bonus; zero-bias on vs off — branch `main`

- **Date:** 2026-12-03, launched side by side on the Windows desktop (~29 h expected at
  ~3,100 fps each; the randomized servo may make it a little slower).
- **Goal:** two questions.
  1. **The PolicyIK package** (v29 vs v28): does a precise view of the last millimetres help
     once the reading noise stops drowning it? Our ±0.005 rad joint noise is applied before the
     pose error is computed, so the error inputs jitter by 1.1 mm median / 2.5 mm 95th pct
     at the hand (measured 2026-12-03 over 2,000 random poses). That is what broke the 2 mm
     channel in v18/v19 (it swung by ~0.5 per tick). PolicyIK keeps the noise on the joint
     channels only, and pairs a steep error channel with a tight success reward. The real
     encoders are much quieter (rounding to one tick is 0.2 mm median at the hand; the real
     arm's problem is the deadband and stopping short, which the randomized servo models).
  2. **Is zero-bias still needed?** (v30 vs v29). It was added (v11) because plain MLPs parked
     2–5 cm off: offset = bias ÷ near-target gain, and with noisy error inputs and a noisy
     advantage signal the network never learned a small enough bias. Both causes are now
     weaker: the switch option cleaned up the advantages, and clean error inputs plus the 2 mm
     channel allow a much steeper near-target gain. If v30 holds as well, zero-bias can go,
     which also lifts its one restriction: it can't output anything at exactly zero error, so
     it can't brake against servo lag at that moment.
- **Changes vs. the parent (v28):**
  - v29: `--clean-error` (new: the pose error and its tanh views are computed from the
    noise-free joints; `q`, the command gap and velocity keep the ±0.005 rad noise; see
    `env.ReachEnv`), `--obs multi_w_fine` (adds tanh(error / 2 mm) and tanh(weighted angle
    error / 1°), 38 inputs), `--reward v3_hold` (v3_smooth + 0.5 per tick inside 5 mm / 5°).
  - v30: v29 without `--zero-bias` (a plain MLP actor).
  - Three changes at once in v29 (the user's choice: the package as PolicyIK uses it), so
    v29 vs v28 can't say which part helped. v29 vs v30 changes one thing.
  - Not PolicyIK-tight: our bonus pays anywhere inside 5 mm (theirs: 1 mm), and the channel is
    2 mm (theirs: 0.5 mm).
- **Config:**
  - v29: `apps/train.py --obs multi_w_fine --reward v3_hold --clean-error --sde --squash --near --action-mode expo --zero-bias --workers 8 --envs-per-worker 32 --batch-size 8192 --limit-margin 1.0 --reachable --no-glides --behind-practice 0.25 --steps 320000000 --switch-as-time-limit --actuator randomized --name v29`
  - v30: the same without `--zero-bias`, `--name v30`.
  - Check after launch: startup lines say "obs multi_w_fine", "clean error True", "actuator
    randomized", "switch as time limit True", and "zero-bias True" (v29) / "False" (v30).
- **Measurements:** held-out benchmark (`robust.py`, `heldout_v2.npz`, home start, full
  speed, nominal and +33 ms, on the fitted servo, and the ideal servo for completeness), last
  10 checkpoints averaged at 320M, against v28 avg10 (75.2 / 70.6 on the fitted servo) and
  DLS gain 0.3 (83.0 / 82.8). Also median final error of held episodes and flips/s, since
  precision and settling are what the package targets. Paired differences with bootstrap
  CIs, as before.
- **Decision rules (written before any results; gaps under 4 points count as ties):**
  - *Package, v29 vs v28 on the fitted servo:* ≥ +4 (nominal or +33 ms) → it helps; keep
    it for later runs. Within ±4 on both → no evidence; keep the simpler v28 setup. ≤ −4 on
    either → it hurts; look first at flips/s (a steep channel overshooting, as in v18).
  - *Zero-bias, v30 vs v29 on the fitted servo:* v30 ≥ v29 − 4 on both → zero-bias isn't
    needed any more; drop it for later runs (and if v30 ≥ v29 + 4, it was costing us).
    v30 ≤ v29 − 4 on either → still needed. Then check whether v30 parks (median final
    error of reached-but-not-held episodes of several mm, flips ~0) or something else.
  - *Against DLS:* whichever is best is compared with DLS gain 0.3 (83.0 / 82.8) for the
    report, paired.
- **Expectations (to be wrong about):**
  - v29 vs v28: +4 on the fitted servo (≈ 79), mostly from fewer reached-then-lost episodes;
    flips/s down from 3.8. Coin flip whether it clears the bar.
  - v30 vs v29: within ±4. Early on (< 40M) v30 shows a parking offset in `eval/median_final_mm`
    that v29 doesn't, then catches up. 60% confident it ties.
  - The finer channel doesn't repeat v18's limit cycle (flips on the 50-problem eval stay
    under ~2/s), because its input is clean now.
- **Results** (finished 2026-12-04 16:42 (v30) and 16:47 (v29), ~27.7 h side by side).
  **Both are worse than v28, and both shake while holding: the policy alternates its own
  action tick to tick through the `prev_action` input. The soft servo smooths most of it out;
  the ideal servo doesn't (0% held). v30 doesn't park, so the reason zero-bias was added is
  gone, but without it the shake is much bigger. v28 stays the best policy.**
  - **Held-out benchmark** (`robust.py --servo ideal|fitted`, `heldout_v2.npz`, 500 problems,
    home start, full speed, last 10 checkpoints averaged = 304–320M, run 2026-12-04 on the
    Windows desktop at 8 workers; output and `paired.py` in `ab_v29v30/`). v28 and DLS rows
    are from `ab_v27v28/` and `dls_fitted/` (same problems).

    | held % (behind base held, of 65; flips/s) | ideal | ideal + 33 ms | fitted | fitted + 33 ms |
    |---|---|---|---|---|
    | DLS gain 0.3 (retuned) | 82.2 (32; 0.0) | 82.2 (32; 0.0) | **83.0** (34; 0.0) | **82.8** (33; 0.1) |
    | v28 avg10 @ 320M | 15.0 (7; 14.2) | 8.8 (4; 14.0) | **75.2** (36; 3.8) | **70.6** (34; 4.1) |
    | **v29** avg10 @ 320M (zero-bias) | 0.0 (0; 16.2) | 0.0 (0; 15.8) | 60.8 (9; 12.7) | 46.2 (7; 12.8) |
    | **v30** avg10 @ 320M (plain MLP) | 0.0 (0; 14.9) | 0.0 (0; 14.0) | 55.4 (26; 16.3) | 24.4 (10; 16.4) |

    Paired on the same problems (bootstrap 95% CI), held-% points:

    | A − B | ideal | ideal + 33 ms | fitted | fitted + 33 ms |
    |---|---|---|---|---|
    | v29 − v28 | −15.0 [−18.2, −12.2] | −8.8 [−11.4, −6.4] | **−14.4** [−18.2, −10.6] | **−24.4** [−29.0, −20.0] |
    | v30 − v29 | 0.0 | 0.0 | **−5.4** [−10.4, −0.2] | **−21.8** [−26.8, −17.0] |
    | v30 − v28 | −15.0 [−18.2, −12.0] | −8.8 [−11.4, −6.6] | −19.8 [−24.0, −15.4] | −46.2 [−50.8, −41.4] |
    | v29 − DLS gain 0.3 | −82.2 [−85.6, −78.8] | −82.2 [−85.6, −78.6] | −22.2 [−26.0, −18.8] | −36.6 [−40.6, −32.4] |

    Fitted servo, nominal: reached v28 79.6, v29 79.8, v30 83.0. Median final error of held
    episodes: v28 1.8 mm, v29 2.5, v30 2.0, DLS 0.3. Reached-but-not-held: v28 22, v29 95,
    v30 138, and those spent a median 25% / 69% / 76% of their last second inside
    tolerance. So v29/v30 miss by shaking across the 5 mm line, not by stopping short.
    Self-collision episodes: v28 10, v29 6, v30 15.
  - **Training curves** (20M bins from 10M ones; v28's row is copied from its entry):

    | | `env/success_rate` 0–20 / 40–60 / 140–160 / 300–320M | `eval/held_pct` 40–60 / 140–160 / 300–320M | `ep_rew_mean` 140–160 / 300–320M | `std` at 160 / 320M | `eval/flips_per_s` |
    |---|---|---|---|---|---|
    | v28 | 0.005 / 0.158 / 0.368 / 0.399 | 55 / 70 / 78 | −78 / −59 | 0.0093 / 0.0066 | 0.1–0.4 |
    | v29 | 0.009 / 0.239 / 0.376 / 0.398 | 11 / 52 / 64 | −196 / −129 | 0.0130 / 0.0090 | 13–16 from 30M on |
    | v30 | 0.035 / 0.312 / 0.403 / **0.449** | 31 / 31 / 47 | −209 / −102 | 0.0180 / 0.0121 | 16–18 from 20M on |

    `env/action_change` 0.47–0.60 for both from ~20M (v28: 0.27–0.31). `train/grad_steps`
    at 300–320M: v29 1.8, v30 2.0 (v28 1.6). Last eval (50 problems, fitted servo): v29 held
    70%, 3.2 mm; v30 held 50%, 2.6 mm.
  - **v30's `eval/held_pct` climbs in steps** (10M bins): ~35 at 40–50M, down to 17–25 over
    50–120M, back to ~35 by 160M, flat at 29–37 until 240M, then a step to 44–48 that held to
    320M. So the last flat stretch looks like the earlier ones, and v30 may not have been
    done. But `eval/flips_per_s` sat at 17 ± 0.5 from 20M to 320M through all of it.
  - **Diagnostics** (final policies, not averaged, on the first 50 benchmark problems, home
    start; scripts and output in `ab_v29v30/`):
    - *The shake is real joint motion, not sub-tick dither* (`hold_diag.py`; one encoder tick
      = 2π/4096 rad). Median command step per tick while holding: v28 0.07 ticks, v29 1.1,
      v30 16.5. Flips/s with steps under one tick ignored: v28 0, v29 10, v30 15. Hand error
      swing over the last second: v28 0.15 mm, v29 0.6, v30 4.1.
    - *It isn't caused by the servo delay* (`relay_probe.py`, fitted servo at 0 / 33 / 67 ms):
      hand swing v30 4.0 / 4.4 / 6.9 mm, v29 0.16 / 0.56 / 3.0, v28 0.09 / 0.12 / 0.18 (and 0
      flips at every delay). Delay makes v29/v30 worse, but v30 shakes ~4 mm with none.
    - *It isn't a relay on the 2 mm channel* (same script: move the target a few mm from a
      settled state and see how far one tick's command step moves the hand toward it). Near
      zero error v29 answers as gently as v28 (0.03–0.1 mm at 0.25–1 mm of error; v28
      0.025–0.12). No sign-like jump. v30's step barely depends on the error: median +1.7 mm
      at −0.25 mm and −0.8 mm (the wrong way) at +0.25 mm, with an IQR of ±10 mm. Something
      other than the error drives it.
    - *The policy oscillates by itself* (`self_osc.py`). Freeze the arm (q, q_cmd and target
      fixed) and feed the policy only its own previous action: v29's action reverses on 92%
      of ticks and v30's on 80%, swinging ~0.37 in action units; v28's doesn't move at all.
      Live lag-1 autocorrelation of the command steps: v29 −0.62, v30 −0.40 (alternating),
      v28 +1.00 (a smooth creep).
- **Observations:**
  - **The decision rules:** *package (v29 vs v28)*: −14.4 / −24.4 → it hurts, and flips/s is
    where it shows (12.7 vs 3.8), as the rule said to check. *Zero-bias (v30 vs v29)*:
    −5.4 / −21.8 → by the rule, still needed. But the reason it was added doesn't apply:
    v30 doesn't park. Its median final error was below v29's for the first ~100M (4.5 vs
    8.8 mm at 20–30M), then about equal, and its held finals are 2.0 mm. Zero-bias now buys stillness, not accuracy.
    *Against DLS*: the better of the two (v29) is 22 / 37 points behind; v28 remains the
    best policy at −7.8 / −12.2.
  - **The user's scepticism about the 2 mm channel was right, as far as "high gain" goes.** My
    hypothesis was that tanh(e / 2 mm) acts like a sign function near zero, making a relay
    that rings with the servo delay. The probe found no such step in v29, and v30 shakes
    without any delay. What remains is an oscillator inside the network: the action feeds
    back through `prev_action` and flips sign each tick. v28 has the same input and doesn't
    do it. *A guess at why, untested:* with zero-bias, v28's output is ~0 near the target no
    matter what `prev_action` says, because its error channels (1 cm, 8 cm) read nearly
    0 there, so f(x) − f(x₀) is tiny. The 2 mm channel reads ±0.85 already at 2.5 mm, so
    for v29 the "zero error" point is far away in input space, and the difference can depend
    on `prev_action` freely. v30 has no zero-bias at all. The channel may still be part of
    the cause, but through this route, not through gain.
  - **Why it would learn to alternate is open.** It costs little in training: the soft
    randomized servos (kp 10–20) low-pass a ~15 Hz alternation, so the hand barely moves,
    and only the gated action-rate penalty sees it. On the stiff ideal servo it passes
    straight through (30–40 mm swings, 0% held). It may even pay: v30 has the *highest*
    `env/success_rate` of the three (0.449 vs 0.399), which would fit dither breaking the
    servo friction (randomized 0.06–0.2), but that is a guess. The habit appears at 10–20M,
    while σ is still large, and never fades. [**Later, 2026-12-05 (user):** the shake
    turned out not to break servo friction, so that guess is out. Why the policy learns and
    keeps the alternation is open again. v31 (the same package with the adaptive rate) did
    unlearn it, from 16 flips/s to ~0 by 300M; see v31/v32.]
  - **The v18/v19 diagnosis ("the noisy error input broke the 2 mm channel") is refuted, or at
    least incomplete:** v29 has clean error inputs and shakes the same way (flips 13–16 vs
    v18's 3 → 12).
  - **The 2 mm channel is the common factor, not the holding bonus, clean error or the
    servo** (`self_osc.py` with `SERVO=ideal` on the ideal-trained policies, 2026-12-04). In the
    frozen-arm test the action reverses on 87% of ticks for v18 (2 mm channel, v3_smooth, noisy
    error) and 71% for v19 (+ holding bonus), with smaller swings than v29/v30 (0.04 and 0.09
    action units vs ~0.37). None of v13, v17 or v26 (no 2 mm channel) does it. Their
    d(action)/d(prev_action) at a settled state is exactly 0, the zero-bias cancellation
    working as intended. The median most-negative eigenvalue doesn't separate the groups
    (v30 −0.41, v28 −0.43 on the fitted servo), but the share of settled states below −1 does:
    19–23% for every 2 mm run, 2% for v28, 0% for v13/v17/v26. *Interpretation, untested:* a negative weight on
    `prev_action` means "undo part of what I did last tick", a brake against servo lag that
    uses the last action as a stand-in for velocity. Once it's stronger than −1 it sustains
    itself. Why the 2 mm channel brings it on isn't established either.
  - **The package didn't buy precision either:** median final error of held episodes 2.5 mm
    (v29) vs 1.8 (v28).
  - **My expectations:** "+4 for v29": badly wrong (−14). "Flips down from 3.8": wrong way
    (12.7). "v30 ties v29": wrong with delay (−21.8), borderline without (−5.4). "v30 shows an
    early parking offset": wrong, it was the more accurate of the two for the first ~100M. "The finer
    channel doesn't repeat v18's limit cycle": wrong.
- **Problems:** none in the runs. My first explanation (a relay from the 2 mm channel) was
  wrong; the probes above replaced it. The 50-problem held % of a shaking policy moves a lot
  between runs of the same file (v30's final policy: 50% in the training log, 30% rerun), so
  trust only the 500-problem benchmark for these.
- **Next steps** (the user is choosing the next experiment):
  - Test the self-oscillation directly. Options: drop `prev_action` from the observation (the
    network then can't oscillate without the arm); or charge the action-rate penalty for
    alternation in joint terms; or widen the servo randomization towards stiff servos, so an
    alternation stops being free.
  - v28 stays the real-arm candidate.


## v31 and v32: v30 with the adaptive learning rate, 640M; joint+behind vs voxel sampling — branch `main`

- **Date:** 2026-12-04, launched side by side on the WSL laptop (the Windows desktop is down).
- **Goal:** two questions.
  1. **Does the adaptive learning rate (RSL-RL's scheme, as PolicyIK) learn more per sample?**
     (v31 vs v30). Since v13 the KL early stop has ended nearly every update after ~1.2 of
     its 10 passes (~5–7 gradient steps per 32,768 samples). The adaptive rate runs every pass
     and shrinks the step instead. v31 at 320M vs v30 at 320M isolates that change; v31 at
     640M says whether v30's setup was still improving (the user's read of v30).
  2. **Joint sampling + behind practice vs voxel sampling, on the v30 package** (v32 vs
     v31). The last such pair was v27 (voxel) vs v28 (joint + behind), on the older package.
     Note: the user first asked for "v30 with voxel sampling replaced by joint + behind", but
     v30 already uses joint + behind (its config has no `--sampling`); v32 is therefore the
     swap the other way, the user's choice.
- **Changes vs. the parent (v30):**
  - Both: `--adaptive-lr` (new, `so101ik/adaptive_lr.py`): SB3's PPO with `train()` replaced.
    Before each minibatch's step, the KL from the rollout policy to the current one (SB3's
    estimator) sets the rate: above 2 × 0.01 → ÷ 1.5, below 0.01 / 2 → × 1.5, kept in
    [1e-5, 1e-2], starting at 3e-4; carried across updates and saved with the model. 5 passes
    (20 gradient steps per update), no KL early stop. RSL-RL's defaults throughout, except that
    the first minibatch of each update (KL exactly 0) doesn't adapt the rate. TensorBoard gets
    `train/learning_rate` (end of the update) and `train/learning_rate_mean` (over its steps).
  - Both: 640M steps (v30: 320M).
  - v32 only: `--sampling voxel`, no `--behind-practice`.
- **Checks before launch (2026-12-04):**
  - With the rate pinned, one update of `AdaptiveLRPPO` gives bit-identical weights to SB3's
    `PPO.train()` on the same rollout (gSDE + zero-bias policy, 3 passes): the loop is a
    faithful copy apart from the rate.
  - 3M-step smoke run of v31's config, alone: ~8,500 fps; `ep_rew_mean` and `std` on track
    with v28's first 3M (−2,220 vs −2,160 at 3M; `std` 0.124 vs 0.093, falling more slowly).
  - **`train/learning_rate` sat at the 1e-5 floor in the smoke run, and that's expected.** The
    KL is measured against the rollout policy, so it only grows within an update. Within each
    update the rate climbs ×1.5 per minibatch until the KL passes 0.02, then falls ÷1.5 for the
    remaining minibatches, often back to the floor by the end. Pinned at 1e-5 the KL over a
    whole update was only 0.0012, at 3e-4 it peaked at 0.097. Hence the new `_mean` graph.
  - Late in training (v28's final model, σ = 0.0066) the adaptive rate ends an update at a KL
    of 0.038, with the floor binding for the second half (1e-5 alone: 0.032). That is about the
    0.03 the old KL stop allowed, so late updates are no bigger than v28's.
- **Config:**
  - v31: `apps/train.py --obs multi_w_fine --reward v3_hold --clean-error --sde --squash --near --action-mode expo --workers 8 --envs-per-worker 32 --batch-size 8192 --limit-margin 1.0 --reachable --no-glides --behind-practice 0.25 --steps 640000000 --switch-as-time-limit --actuator randomized --adaptive-lr --name v31`
  - v32: `apps/train.py --obs multi_w_fine --reward v3_hold --clean-error --sde --squash --near --action-mode expo --workers 8 --envs-per-worker 32 --batch-size 8192 --limit-margin 1.0 --reachable --no-glides --sampling voxel --steps 640000000 --switch-as-time-limit --actuator randomized --adaptive-lr --name v32`
  - Check after launch: startup lines say "zero-bias False", "clean error True", "actuator
    randomized", "lr adaptive (now 0.0003, KL target 0.01, 5 passes, no KL stop)", and
    "sampling joint, behind practice 0.25" (v31) / "sampling voxel, behind practice 0.0" (v32).
  - Expected ~20–26 h side by side (v27/v28 ran at ~9,900 fps each here; each update now
    takes 20 gradient steps instead of ~6). The deadline is ~2026-12-06: if the runs have to
    stop early, the 320M checkpoints answer question 1 by themselves.
- **Measurements:** held-out benchmark (`robust.py`, `heldout_v2.npz`, home start, full
  speed, nominal and +33 ms, on the fitted servo), last 10 checkpoints averaged, at 320M and
  at 640M. v30 is compared with its final `policies/v30.npz` until its checkpoints are
  copied over (then avg10). DLS gain 0.3 (83.0 / 82.8) for the report. Paired differences
  with bootstrap CIs, as before. Also `train/grad_steps` (should be 20 throughout) and how fast
  `eval/held_pct` climbs against v30's curve once its TensorBoard files are here.
- **Decision rules (written before any results; gaps under 4 points count as ties):**
  - *Adaptive rate, v31 @ 320M vs v30 @ 320M, fitted servo:* ≥ +4 (nominal or +33 ms) → it
    helps; keep it. Within ±4 on both → no evidence either way; keep it only if v31 got there
    in fewer steps (its eval curve reaching v30's level clearly earlier). ≤ −4 on either → it
    hurts; look at `std` and `approx_kl` for updates that were too big or too small.
  - *Longer training, v31 @ 640M vs v31 @ 320M:* ≥ +4 → the extra time was worth it.
  - *Sampling, v32 vs v31 @ 640M:* ≥ +4 either way picks the sampling; otherwise also look
    behind the base (the policies' edge over DLS there) before choosing.
- **Expectations (to be wrong about):**
  - v31 reaches v30's 320M level by ~200M and ends +3–5 above it at 640M. 55% confident the
    rate change alone (at 320M) is a tie.
  - v32 vs v31: a tie overall, v32 better behind the base and v31 in front, as with v27/v28.
  - The mean rate settles around 3e-5–1e-4 by 100M and keeps falling with σ.
- **Later, 2026-12-05 (after pulling the v29/v30 results, written while v31/v32 run):** this
  entry was planned without them, and three things in them matter here.
  - **v30's package shakes.** Its 2 mm channel drives a self-oscillation through
    `prev_action` (flips 17 ± 0.5/s from 20M to 320M, unchanged by training), and v29/v30
    both fall well short of v28. v31/v32 inherit that package, so expect the shake too; judge
    them also on `eval/flips_per_s` and `ab_v29v30/self_osc.py`, not only on held %.
  - **v30_long** (v30 continued at a constant rate to 640M, on the desktop) is the closer
    control for v31 at 640M than v30 @ 320M, and v33 tests the shake directly.
  - **v32's sampling has a poor record with the switch option.** v25 (voxel + switch, ideal
    servo) got worse with training and thrashed; v27 (voxel + switch, randomized servo)
    plateaued from ~180M, flipped 3–4/s and held fewer behind the base than v28 (11 vs 36 of
    65 on the fitted servo). So "v32 better behind the base, as with v27/v28" above rests on
    a wrong recollection: v27 was worse there. I didn't check this before recommending v32.
  - **A possible risk in the adaptive rate:** late in training it spends many steps per
    update at rates of 1e-5–5e-5. The `_xl` collapses happened when a decaying rate reached
    ~1e-4 with several steps per update, by a mechanism never found. Watch
    `env/success_rate` and `ep_rew_mean` for a slide, as for the `_xl` runs.
- **Interim, 2026-12-05 (432M of 640M, last 10 checkpoints averaged, fitted servo, nominal;
  not the planned 320M/640M measurements):** held-out held % on `heldout_v2` / on the new
  voxel-uniform set (see "Analysis: a voxel-uniform held-out set, and hand swing" below):
  - v31: **82.4 / 73.6**, level with DLS gain 0.3 (−0.6 [−3.8, +2.4] / −0.4 [−2.6, +1.8]),
    ahead of v28 (+7.2 / +5.6) and of v30 @ 320M (+27.0 / +22.2). Its eval flips fell from
    ~16/s to ~0 by 300M: **the shake predicted above did not carry over; v31 unlearned it.**
    Hand swing (voxel set, reached episodes) median 0.17 mm, 90th percentile 1.95 mm.
  - v32: **53.8 / 55.2**, −28.6 / −18.4 against v31, and still shaking (flips 12/s, median
    swing 3.3 mm, 42% of its held episodes swing > 2 mm). Behind the base it ties v31 on the
    voxel set (38.6 both) and is behind on `heldout_v2` (56.0 vs 60.7): voxel sampling has
    bought nothing behind the base yet.
  - **v32's curves (backfilled eval graphs, to 560M): it learned to hold, then lost it.** Hand
    swing fell to ~0.5 mm and eval held % rose to ~70 by 200–330M; from ~330M swing climbs
    steadily to ~10 mm and held % falls to 18 by 560M. Meanwhile `ep_rew_mean` keeps
    improving (−630 at 200M → −440 at 460M) and held % behind the base on the voxel eval
    rises from 9 to 36% before slipping to ~24. KL, clip fraction and explained variance are
    flat throughout. Flips stayed at 15–18/s from 20M on (v31's fell to 0 by 300M): the
    joints dithered all along, too little to move the hand until ~330M. Reading (a
    hypothesis, not tested): the front-for-behind trade seen before in voxel runs, which the
    training objective scores as a gain; if so, more training won't undo it. The 432M avg10
    above was already mid-slide; v32's best stretch is ~280–340M, so compare sampling
    schemes there as well as at 640M.
  - **Later the same day (backfill to 568M): the "trade" reading only fits 330–480M.** Held %
    behind the base peaked at 32–42% around 430–490M, then fell back to 21–26% by 510–560M
    with front holding still falling (26–39%) and swing at 7.5–9 mm. `env/action_change` has
    risen since ~420M (0.33 → 0.37); training success is flat (~0.38). The reward stopped
    climbing at ~460M and has been flat since (40M means −447, −457, −466: a ~4% dip, against
    ±100 scatter between points; it reads as a plateau, and I first overstated it as a slide).
    So after ~480M eval holding collapses everywhere while the reward hardly moves: the reward
    is close to indifferent between holding and hovering (the streak-bonus measurement in
    Candidate ideas finds the same), so nothing in it stops the drift. Best stretches to keep:
    ~330M (overall, front) and ~440–490M (behind the base).
- **Stopped at 580M (2026-12-05, the user's call):** eval held % had fallen to ~20–28 with
  hand swing ~9 mm and no sign of recovery (see the notes above); its CPU goes to v31 and
  v34. Ctrl-C saved the full run (`runs/v32/model.zip`, `policies/v32.npz`). The best
  stretches to keep are ~330M and ~440–490M (checkpoints in `runs/v32/checkpoints/`).
  The 580M save is v34's parent (the streak-bonus fine-tune).
- **Results** (v32 stopped at 580M; v31 finished 640M at 19:02 on 2026-12-05, its final
  numbers are in "v31 at 640M" below the decision rules). Held-out benchmark,
  fitted servo, home start, full speed, last 10 checkpoints averaged, measured 2026-12-05
  (`runs/analysis/review-2026-11-26/v32_eval/`, `run.sh` and `summary.py`). Held % overall /
  in front / behind the base; hand swing = median over reached episodes, mm; "shaky" = held
  episodes that swing > 2 mm; settle = median time to settle, s, on problems both it and DLS
  held (DLS's time in brackets).

  `heldout_v2` (joint-sampled, 84 of 500 behind):

  | Policy | Nominal: held (front / behind) | +33 ms: held (front / behind) | Swing | Shaky | Flips/s | Settle (DLS) |
  |---|---|---|---|---|---|---|
  | DLS gain 0.3 | 83.0 (91.1 / 42.9) | 82.8 (91.1 / 41.7) | 0.35 | 0% | 0.0 | 2.00 |
  | v30 @ 320M | 55.6 (59.6 / 35.7) | 23.6 (25.7 / 13.1) | 6.48 | 87% | 16.4 | 2.20 (1.87) |
  | v31 @ 320M | 76.6 (83.4 / 42.9) | 69.0 (76.0 / 34.5) | 0.10 | 8% | 5.9 | 1.17 (1.90) |
  | v31 @ 432M | 82.4 (86.8 / 60.7) | 74.2 (79.6 / 47.6) | 0.14 | 9% | 6.4 | 1.20 (1.93) |
  | v32 @ 320M | 63.6 (70.0 / 32.1) | 42.8 (47.1 / 21.4) | 0.71 | 29% | 13.1 | 1.37 (1.90) |
  | v32 @ 470M | 49.8 (49.5 / 51.2) | 29.4 (28.8 / 32.1) | 5.51 | 57% | 13.6 | 2.30 (1.83) |
  | v32 @ 580M | 28.2 (28.1 / 28.6) | 17.0 (15.6 / 23.8) | 8.23 | 86% | 14.7 | 4.00 (1.77) |

  `heldout_voxel` (voxel-uniform, 132 of 500 behind):

  | Policy | Nominal: held (front / behind) | +33 ms: held (front / behind) | Swing | Shaky | Flips/s | Settle (DLS) |
  |---|---|---|---|---|---|---|
  | DLS gain 0.3 | 74.0 (89.4 / 31.1) | 74.0 (89.1 / 31.8) | 0.40 | 0% | 0.0 | 2.10 |
  | v30 @ 320M | 51.4 (59.8 / 28.0) | 20.0 (23.6 / 9.8) | 6.44 | 84% | 15.6 | 1.78 (1.90) |
  | v31 @ 320M | 73.0 (87.5 / 32.6) | 60.0 (72.0 / 26.5) | 0.12 | 6% | 7.7 | 1.27 (2.10) |
  | v31 @ 432M | 73.6 (86.1 / 38.6) | 67.8 (78.8 / 37.1) | 0.17 | 8% | 6.5 | 1.28 (2.10) |
  | v32 @ 320M | 64.8 (78.8 / 25.8) | 43.8 (53.5 / 16.7) | 0.48 | 22% | 11.1 | 1.37 (2.15) |
  | v32 @ 470M | 51.6 (55.4 / 40.9) | 31.4 (32.1 / 29.5) | 5.09 | 48% | 13.1 | 1.77 (2.07) |
  | v32 @ 580M | 24.8 (26.6 / 19.7) | 14.2 (14.9 / 12.1) | 8.91 | 80% | 14.0 | 2.33 (1.90) |

  Paired differences in held %, bootstrap 95% CIs, `heldout_v2` / `heldout_voxel`:

  | A − B | Nominal | +33 ms |
  |---|---|---|
  | v31 vs v30, both @ 320M (adaptive rate) | +21.0 [+16.8, +25.4] / +21.6 [+17.4, +25.8] | +45.4 [+40.6, +49.8] / +40.0 [+35.4, +45.0] |
  | v32 vs v31, both @ 320M (sampling) | −13.0 [−16.6, −9.4] / −8.2 [−11.2, −5.2] | −26.2 [−30.8, −21.6] / −16.2 [−20.4, −12.2] |
  | v32 @ 470M vs v32 @ 320M | −13.8 [−18.4, −9.4] / −13.2 [−17.4, −9.0] | −13.4 [−17.8, −9.0] / −12.4 [−17.0, −7.8] |
  | v32 @ 580M vs v32 @ 320M | −35.4 [−40.2, −30.8] / −40.0 [−44.6, −35.4] | −25.8 [−30.2, −21.0] / −29.6 [−34.0, −25.2] |
  | v31 @ 320M vs DLS | −6.4 [−9.2, −3.6] / −1.0 [−3.2, +1.2] | −13.8 [−17.2, −10.2] / −14.0 [−17.4, −10.8] |
  | v32 @ 320M vs DLS | −19.4 [−23.0, −16.0] / −9.2 [−12.2, −6.4] | −40.0 [−44.4, −35.6] / −30.2 [−34.4, −26.0] |

  Training: `train/grad_steps` was 20 in every update of v32, as planned. Its mean learning rate
  was 2.8e-5 at 100M, 2.0e-5 at 320M and 1.5e-5 at the end: a little under the 3e-5–1e-4 I
  expected, and falling with σ as expected. Eval held % (10-point moving average of the training eval): v30
  reached ~49 by 300M; v31 passed that before 100M (69 at 100M) and v32 by ~180M.

  **Decision rules:**
  - *Adaptive rate (v31 vs v30 @ 320M):* +21 nominal, +40–45 at +33 ms, on both sets.
    **It helps; keep it.** v31 also got to v30's 320M level in under a third of the steps.
    My 55% bet on a tie was wrong. Most of the gain is that v31 stopped shaking (median swing
    0.1 vs 6.5 mm, flips 6 vs 16/s) and v30 never did. So "the adaptive rate learns more per
    sample" and "the adaptive rate lets the policy unlearn the 2 mm-channel oscillation" are
    not separated here: one run each, and the oscillation is what decides held %.
  - *Sampling (v32 vs v31):* the plan compared them at 640M, but v32 was stopped at 580M and
    was getting worse, so it is judged at its best stretch, 320M, against v31 at 320M. There
    v32 is behind by −13.0 / −8.2 nominal and by −26 / −16 at +33 ms. **Joint + behind
    practice wins; voxel sampling is not adopted.** Behind the base, the other half of the
    rule, it doesn't help v32 either: at 320M v32 holds fewer behind (32.1 vs 42.9 on
    `heldout_v2`, 25.8 vs 32.6 on the voxel set). Its best behind-the-base point, 470M, ties
    v31 @ 432M on the voxel set (40.9 vs 38.6, 132 problems) and trails on `heldout_v2`
    (51.2 vs 60.7), at the cost of half its front holds. The expectation "a tie overall, v32
    better behind" was wrong on both counts.
  - *Longer training:* for v31, 640M vs 320M is +7.2 / +3.6 nominal and +7.8 / +11.6 at
    +33 ms (`heldout_v2` / voxel set), all with CIs clear of zero. **The extra time was worth
    it** (≥ +4 on `heldout_v2` and at +33 ms on both; +3.6 on the voxel set at nominal is a
    tie by the 4-point rule). Most of it came by 432M: 640M vs 432M is +1.4 / +3.0 nominal.
    For v32 it was harmful: 580M vs 320M is −35 / −40.
- **v31 at 640M** (last 10 checkpoints, 622–640M; `runs/analysis/review-2026-11-26/v31_eval/`,
  same sets and columns as the tables above):

  | Set, condition | Held (front / behind) | DLS | v31 − DLS [95% CI] | Swing p50 / p90 | Shaky | Settle (DLS) |
  |---|---|---|---|---|---|---|
  | `heldout_v2`, nominal | 83.8 (88.7 / 59.5) | 83.0 | +0.8 [−1.8, +3.4] | 0.12 / 1.70 | 8% | 1.23 (1.93) |
  | `heldout_v2`, +33 ms | 76.8 (80.8 / 57.1) | 82.8 | −6.0 [−9.6, −2.8] | 0.38 / 5.08 | 14% | 1.80 (2.70) |
  | voxel, nominal | 76.6 (88.3 / 43.9) | 74.0 | +2.6 [+0.4, +4.8] | 0.15 / 1.72 | 9% | 1.23 (2.10) |
  | voxel, +33 ms | 71.6 (82.9 / 40.2) | 74.0 | −2.4 [−5.2, +0.6] | 0.38 / 4.36 | 16% | 1.83 (2.60) |

  - **v31 ties DLS at the arm's measured delay on both sets**, and settles ~40% faster
    (1.23 s vs 1.93–2.10 s on problems both held). It holds fewer in front of the base than
    DLS (88.3–88.7 vs 89.4–91.1) and many more behind it (59.5 vs 42.9, 43.9 vs 31.1).
    DLS still ends closer: median final error 1.3 mm vs 0.3 mm at 432M (on problems both held).
  - At one tick past the training range (+33 ms) it trails DLS by 6 on `heldout_v2` and ties on
    the voxel set; that gap has shrunk with training (v31 @ 320M: −14 on both).
  - Against v30 @ 320M: +28.2 / +25.2 nominal, +53 / +52 at +33 ms. My expectation was
    "+3–5 above v30 at 640M": wrong by a factor of five or more.
  - **Flips: 7.6/s in `robust.py`, 0.4/s on the training eval, and both are right.** Same
    function, window and servo; `robust.py` prints the mean over episodes, the training eval
    logs the median. v31's flips are bimodal (`heldout_v2`, nominal): 44% of episodes have
    none, 40% have more than 5/s, so the median (1.4 here, 0.4 on the eval's 50 problems)
    sits in the quiet half. About 38% of its *held* episodes (160 of 419; voxel set 146 of
    383) dither at a median ~22 reversals/s, close to the 30/s maximum, yet their hand swing
    is 0.1 mm, the same as the quiet ones. Most of those reversals are under one encoder tick
    (one-tick flips: median 5.8/s in the dithering episodes, 0 overall). So the commands
    dither and the simulated servo doesn't pass it on; DLS has 0 on every episode. A guess,
    not tested: on the real servo the part over one tick (~6/s) is what shows up as the
    oscillation in some poses.
  - **v31 @ 640M is the final-policy candidate** (`policies/v31.npz` is the last checkpoint;
    the avg10 file is `runs/analysis/review-2026-11-26/ckpts/v31_640_avg10.npz`).
- **Observations (v32):**
  - **Even v32's best stretch was half-shaking.** At 320M its median swing (0.5–0.7 mm) looked
    still, but its 90th percentile was 8 mm, 22–29% of its held episodes swung > 2 mm and
    it flipped 11–13/s. The joints dithered all along (see the curve notes above) and only
    some of the time moved the hand. So the drift after 330M amplified a shake that was
    already there, rather than starting one. That fits the "reward is indifferent between
    holding and hovering" reading.
  - **Extra delay hits v32 harder than v31 (and both harder than DLS).** v32 @ 320M loses
    21 points at +33 ms on both sets; v31 @ 320M loses 8–13 and v31 @ 432M loses 6–8. DLS
    loses nothing. A policy that already dithers turns delay into swing (v32 @ 320M median
    swing 0.7 → 5.3 mm). The latency fragility noted in the 2026-11-26 review holds for these
    runs too.
  - **Hovering costs energy and speed, not only held %.** Work in the last second (held
    episodes, median) rises from 14–40 mJ at 320M to 187–222 mJ at 580M, the same as v30's
    shake (233–243). DLS needs ~3–4 mJ. Time to settle goes from faster than DLS (1.37 vs
    1.90 s) to twice as slow (4.00 vs 1.77 s on `heldout_v2`).
  - v31 @ 320M settles in 1.17–1.27 s against DLS's 1.90–2.10 s on the problems both held,
    and is level with DLS on the voxel set at nominal (−1.0 [−3.2, +1.2]). It is 6 behind on
    `heldout_v2` and 14 behind both at +33 ms.
- **Problems:** none in the runs. The planned 320M measurement for v32 only happened after it
  was stopped; the interim 432M average (above) caught it mid-slide and read worse than its
  best.
- **Next steps:** v31 @ 640M on the real arm as the final policy. v34 tests whether the streak bonus stops the drift from v32's 580M state, the hardest
  starting point; its decision rules are in its entry.


## v30_long: v30 continued as-is for 320M — branch `main`

- **Date:** first launched 2026-12-04 alone on the Windows desktop; it died at ~372M when the
  machine hung (see Problems). Relaunched from v30 @ 320M on 2026-12-05, side by side with
  v33 (the same resume with a 5× action-rate penalty), so the two compare step for step.
- **Goal:** v30 is the user's favourite in the playground (fast, reliable reaching; its one
  flaw is a gentle shake while holding), and its `eval/held_pct` was still climbing in
  steps (35 → 47 over 160–320M). Does more of the same training (1) keep raising held %, and
  (2) ever shrink the self-oscillation (`eval/flips_per_s` flat at 17 ± 0.5 from 20M to 320M)?
- **Changes vs. the parent (v30 @ 320M):** none. Same reward (v3_hold), observation,
  randomized servo, switch option and constant learning rate. The user chose this over
  resuming with a larger action-rate penalty.
- **Config:** `apps/train.py --resume runs/v30 --name v30_long --steps 320000000 --workers 8 --envs-per-worker 32`
  (→ 640M). Check after launch: "zero-bias False", "obs multi_w_fine", "clean error True",
  "actuator randomized", "switch as time limit True", starting at step 320,012,288.
- **Measurements:** the held-out benchmark on the fitted servo (nominal and +33 ms), avg10 at
  480M and 640M, paired against v30 avg10 @ 320M (55.4 / 24.4), v28 (75.2 / 70.6) and DLS gain
  0.3 (83.0 / 82.8). Self-oscillation with `ab_v29v30/self_osc.py` (frozen-arm reversal
  share, settled states with an eigenvalue below −1) and the hold shake with `hold_diag.py`.
  Watch `eval/flips_per_s` and `env/action_change` for any downward trend.
- **Expectations:** held % rises a few more points (+3 to +8 on the fitted servo by 640M),
  still below v28. Flips/s doesn't move (70% confident), because nothing in the training
  changed and 300M steps didn't move it.
- **Problems:** the first attempt reached ~372M (last checkpoint 2026-12-04 22:57), then the
  desktop hung hard: Windows logged an unexpected shutdown (Kernel-Power 41, no bugcheck code,
  no dump) and it was rebooted the next day at 12:50. The training script saved the full run
  only when it exits, so nothing resumable was left; the 2M checkpoints hold only the actor and
  normalization. Its 320–372M eval (50 problems): held 30–56%, flips 17–18.6/s, i.e. no clear
  change from v30's end. The folder is kept as `runs/v30_long_crashed/` (log
  `runs/v30_long_crashed.log`). The relaunch uses the same command; training now also saves the
  full run every 10M steps (`training.RunSaver`).
- **Results:** TODO.


## v33: v30 resumed with a 5× louder action-rate penalty (`v3_hold_calm`) — branch `main`

- **Date:** 2026-12-05, launched on the Windows desktop side by side with the v30_long relaunch.
- **Goal:** charge v30 directly for its tick-to-tick shake. The break-even measurement
  (`ab_v29v30/break_even.py`, 100 training episodes, see the v29/v30 entry's diagnostics)
  found that removing the shake costs v30 ~146 task reward per episode and saves 613 units of
  the gated action-rate penalty. So the shake stops paying at a weight of ~0.24 (95% CI
  0.15–0.33), against today's 0.1. [**Later, 2026-12-05:** that break-even isn't
  reliable. It removed the shake by averaging the policy's last two actions near the target,
  a filter v30 was never trained with, and that hurt the policy in other ways: holding success
  fell from 0.76 to 0.60 (`ab_v29v30/break_even.txt`). So most of the 146-point "cost of
  removing the shake" is damage from the filter, not value from the shake, and the weight at
  which the shake stops paying is unknown (likely well below 0.24). v33's test stands
  regardless: does a larger penalty remove the shake, whatever causes it.] A smooth policy (v28) holds just as well per tick in
  training (success 0.75 vs 0.76), so the shake is a local optimum v30 is built around, not
  something holding needs. The question: at 0.5 (~2× break-even), does v30 unlearn the shake
  and keep its fast reaching?
- **Changes vs. the parent (v30 @ 320M):** `--reward v3_hold_calm` (new): v3_hold with
  `action_rate_cost` 0.5 instead of 0.1, still distance-gated. Nothing else. The user preferred
  this to a flip-count or second-difference penalty for its simplicity. The second difference
  turned out barely more selective in the break-even run (it charges v30's shake 3.7× and
  v28's smooth motion 3.4×, per unit of rate penalty), because most of a smooth policy's
  penalty comes from reading-noise jitter, which it also charges.
- **Config:** `apps/train.py --resume runs/v30 --reward v3_hold_calm --name v33 --steps 320000000 --workers 8 --envs-per-worker 32`
  (→ 640M). Check after launch: "zero-bias False", "obs multi_w_fine", "clean error True",
  "actuator randomized", "switch as time limit True", "action_rate_cost=0.5", starting at step
  320,012,288. The user may stop it early once the answer is clear.
- **Measurements:** against v30_long at the same steps (same parent, same machine, side by
  side): `eval/flips_per_s` and `env/action_change` over time (`ep_rew_mean` doesn't compare:
  the rewards differ). Held-out benchmark on the fitted servo (nominal and +33 ms) and the
  ideal servo, avg10 at 480M and 640M (or wherever the runs stop), paired against v30_long,
  v30 @ 320M (55.4 / 24.4), v28 (75.2 / 70.6) and DLS gain 0.3 (83.0 / 82.8). Shake:
  `self_osc.py` (frozen-arm reversal share) and `hold_diag.py` (command step per tick, flips
  above one encoder tick, hand swing). Reach speed: median time to reach on the benchmark,
  since a louder change penalty could slow the braking.
- **Decision rules (written before any results; gaps under 4 points count as ties):**
  - *The shake:* `eval/flips_per_s` below ~5 and the frozen-arm reversal share below ~20% by
    480M → the penalty removed it. Still above ~10 at 400M → 0.5 can't pull v30 out of it by
    fine-tuning; next is a run from scratch with the penalty (or the network's prev_action
    weights), not a bigger weight.
  - *Held, v33 vs v30_long at the same step on the fitted servo:* ≥ +4 on either condition →
    the penalty helps; use `v3_hold_calm` for later runs. ≤ −4 → it costs more than it buys;
    look at time to reach and reached % (slower braking, or giving up on targets).
  - *Against v28 and DLS:* whichever is best is compared with both for the report.
- **Expectations (to be wrong about):**
  - The shake shrinks fast: `eval/flips_per_s` under 5 within ~40M (60% confident), since
    the measured break-even is well below 0.5.
  - Held on the fitted servo: v33 beats v30_long by ≥ +10 (nominal) and by more with 33 ms,
    and gets within ~5 of v28 by 640M. On the ideal servo it climbs off 0% (to 20–40%).
  - Reaching slows a little (median time to reach +5–15%), since braking gets more expensive.
  - `ep_rew_mean` drops at the switch (the same behaviour now costs ~5× more for changing the
    action), then recovers.
- **Results:** TODO.


## v34: v32 fine-tuned with a streak bonus for staying on target (`v3_hold_streak`) — branch `main`

- **Date:** 2026-12-05, launched on the WSL laptop from v32's save at 580M, side by side with
  v31's last ~50M. (First planned from v31 @ 640M; the user meant v32: the run that lost
  its hold is the one that tests whether the bonus fixes it.)
- **Goal:** does paying for continuity pull v32 back from hovering? v32 learned to hold
  (~300–340M: eval held ~70%, hand swing ~0.5 mm) and then drifted to hovering (580M: held
  ~20–28%, swing ~9 mm) while its reward stayed flat. In v32's own training env its still and
  hovering checkpoints spend the same ticks inside tolerance and the hoverer earns slightly
  more (Candidate ideas, "Streak bonus"): today's reward can't tell them apart. With the
  bonus, holding pays ~2 per tick more than hovering on the ticks where it matters.
- **Changes vs. the parent (v32 @ 580M):**
  - `--reward v3_hold_streak` (new): v3_hold plus `2 · min(k, 30) / 30` per tick, k =
    consecutive ticks inside 5 mm / 5°, restarting on leaving or on a target switch. Scale
    from the v32 measurement (break-even ~1.7 [−0.6, 4.6]); 2 is the user-agreed start.
  - The streak fraction min(k, 30)/30 is a new, **critic-only** observation entry (the user's
    choice): the critic needs it to predict the bonus, the actor doesn't see it
    (`so101ik/critic_only.py`; the actor's input is chosen by name from
    `env.critic_only_features`, and the startup line says what it ignores). The exported
    policy is unchanged in format, so the real arm and playground need nothing new.
  - Resuming a run without the entry onto one with it widens the saved run
    (`training.widen_saved_run`): actor, output layer, noise and value head copied as they
    are; the critic's first layer gets a zero-weight column for the streak (so it starts out
    predicting exactly what v32's did); observation statistics carried over, the streak's
    started at mean 0.3 / var 0.2; step count and adaptive rate carried over; Adam starts
    fresh. Everything else as v32 (voxel sampling, switch option, randomized servo).
- **Checks before launch (2026-12-05):** tests pin that changing only the streak entry leaves
  the actor's output unchanged and moves the critic's value; that the export has the policy's
  own observation size; and that a widened run gives the same actions and values as its
  parent on the same raw observations. A 20k-step dry run widening v32's save gave the same
  eval as v32's last ones (held 20%, swing 9.1 mm).
- **Config:** `apps/train.py --resume runs/v32 --reward v3_hold_streak --name v34 --steps 160000000 --workers 8 --envs-per-worker 32`
  (→ ~742M). Check after launch: "critic-only inputs: actor ignores: streak (entry 38 of 39)"
  (multi_w_fine has 38 entries), "sampling voxel", "behind practice 0.0", "lr adaptive",
  "switch as time limit True", "actuator randomized", "clean error True", "reward ...
  streak_bonus=2.0", starting at step ~581.8M.
- **Measurements:** TensorBoard `eval/` and `eval_voxel/` held %, hand swing (and the
  front/behind splits) against v32's own curve; `train/explained_variance` and `value_loss`
  early on (the reward scale jumps when the bonus starts; the critic has to catch up).
  Held-out sets (`heldout_voxel`, `heldout_v2`, fitted servo, nominal), avg10 at the end,
  paired against v32 @ 580M (where it starts), v32's best stretch (~330M, avg10) and v31 @
  640M: held %, reached %, hand swing (median, 90th percentile, held-but-swing > 2 mm share),
  time to settle; `robust.py` and `voxel_bench/summary.py`.
- **Decision rules (written before any results; gaps under 4 points count as ties):**
  - *It fixes the hovering:* hand swing back under ~1 mm (eval median) and held % ≥ +4 over
    v32 @ 580M on both held-out sets, reached % no worse by 4 → keep `v3_hold_streak`, and
    try it from scratch with voxel sampling next.
  - *Partial:* swing down and held % up but still below v32's ~330M stretch → the bonus
    pushes the right way; more steps or a larger scale (3–4, the top of the measured range).
  - *No effect:* swing and held % within the bars of v32 @ 580M after ~60M → 2 is too weak
    against whatever holds v32 in the hover; a larger scale before giving up on the idea.
  - *Harmful:* reached % down ≥ 4 or settling slower → the bonus makes it cautious.
- **Expectations (to be wrong about):** a dip in the first ~5–10M while the critic learns the
  new reward (explained variance down, value loss up), then hand swing falling within
  ~30–60M and held % recovering toward v32's ~330M level by the end. 55% confident it gets
  at least halfway back (eval held ≥ ~45%); behind-the-base unchanged.
- **Results** (finished 2026-12-05 ~23:00 at 741.8M; ~160M in ~6 h, sharing the laptop with v31
  and the backfill). Held-out sets, fitted servo, last 10 checkpoints averaged (724–742M,
  = `policies/v34.npz`), `runs/analysis/review-2026-11-26/v34_eval/`:

  | Set, condition | v34 held (front / behind) | v32 @ 580M (start) | v34 − start [95% CI] | v32 @ 320M | Swing p50 / p90, v34 (start) | Shaky | Settle (DLS) |
  |---|---|---|---|---|---|---|---|
  | `heldout_v2`, nominal | 36.6 (38.2 / 28.6) | 28.2 | +8.4 [+4.2, +12.8] | 63.6 | 7.65 / 13.7 (8.23 / 13.8) | 75% (86%) | 2.42 (1.83) |
  | `heldout_v2`, +33 ms | 21.4 (23.8 / 9.5) | 17.0 | +4.4 [+0.6, +8.2] | 42.8 | 10.7 / 21.5 (11.3 / 21.2) | 80% (89%) | 3.13 (2.73) |
  | voxel, nominal | 32.2 (36.4 / 20.5) | 24.8 | +7.4 [+3.6, +11.0] | 64.8 | 8.07 / 13.4 (8.91 / 14.7) | 70% (80%) | 1.75 (1.83) |
  | voxel, +33 ms | 20.6 (25.0 / 8.3) | 14.2 | +6.4 [+3.0, +10.0] | 43.8 | 11.5 / 24.0 (11.9 / 22.5) | 73% (76%) | 2.50 (2.55) |

  Reached % unchanged (79.0 vs 80.0 and 77.4 vs 77.2 nominal). Against v32 @ 320M it is
  −27 / −33, against v31 @ 640M −47 / −44. Training: σ 0.0098 → 0.0077, mean learning rate
  1.5e-5 → 1.2e-5, KL per update ~0.02 and explained variance 0.994–0.997 throughout (no
  dip when the bonus started, unlike my expectation); weights moved 2.4–2.8% per 20M steps,
  the same pace as v31/v32 late on.
- **Decision rule: partial.** Held % is up by +7 to +8 nominal on both sets with CIs clear of
  zero, time to settle is down (4.00 → 2.42 s on `heldout_v2`) and reached % is no worse;
  but hand swing only moved from ~8.5 to ~7.9 mm (the "fixed" bar was under ~1 mm), three
  quarters of its holds still swing over 2 mm, and it ends far below v32's 320M stretch. The
  rule's next step was "more steps or a larger scale (3–4)". My 55% bet that it would get at
  least halfway back (eval held ≥ ~45%) was wrong: the training eval ended at 32–40%, the
  held-out sets at 32–37%.
- **Observations:**
  - The bonus pushes the right way (held up, settles sooner) but didn't stop the hover: the
    hand still moves ~8 mm in the last second, and work in the last second went *up*
    (221 → 278 mJ on `heldout_v2`), as did flips (14.7 → 15.3/s). So it holds more often
    while hovering just as hard, rather than going still.
  - **Why so little, a hypothesis (the user's "local minimum late in training", made more
    precise):** the policy wasn't frozen (weights moved at the same ~3% per 20M that carried
    v32 from holding to hovering). But the adaptive rate holds KL per update at ~0.02, and for
    a Gaussian policy KL ≈ (Δ mean)² / (2σ²), so the mean action can move only ∝ σ per
    update; σ was 0.05 at 100M and 0.008–0.010 here, ~6× smaller steps and ~6× narrower
    exploration. Going from hovering to still is a coordinated change that small local
    perturbations don't find. Untested. The direct test: this same fine-tune with σ reset to
    its early value (~0.05).
- **Problems:** none.
- **Next steps** (the user decides): the final policy is v31 @ 640M either way. Options for
  the streak bonus: a σ-reset fine-tune of v34 (tests the exploration reading), or v31's
  config from scratch with `v3_hold_streak` (+ v33's penalty; the parked v35, stash
  `v35 prep`), once v33's results are in.


## v35 and v36: two ways to make voxel sampling hold — branch `main`

- **Date:** 2026-12-06 (overnight), launched side by side on the WSL laptop.
- **Goal:** make voxel sampling work (the user's goal: an arm equally good everywhere in reach;
  v31's joint + behind config is already good and isn't the target here). v32 (voxel, switch
  option on) learned to hold by ~200–330M and then drifted to hovering; v34 showed that the
  streak bonus pushes back only a little on a late, low-σ policy. Two independent attempts,
  each from scratch on v32's config:
  1. **v35: both reward fixes from the start.** v34's streak bonus (against hovering) plus v33's
     5× action-rate penalty (against the shake; on the desktop, v33 has cut flips sharply,
     per the user, without much change in success yet). Two changes at once, on purpose (the
     user's call): if it works, it's a voxel policy; if not, the next step is each change
     alone.
  2. **v36: the switch option turned on late, as v22 → v22_sw did.** Voxel + switch from
     scratch has failed every time (v25, v27, v32), while v22 trained without it (plateau at
     ~200–240M, eval held ~70–75%; 20M bins of v22/v22_long/v22_const) and then gained from
     it as a fine-tune (v22_sw). So: v32's config with the option **off** for 250M, then on
     (v36_sw, to 640M). The user is skeptical but it tests a different explanation: that the
     option hurts voxel runs early, while they are still learning to reach.
- **Changes vs. the parent (v32, both from scratch):**
  - v35: `--reward v3_hold_streak_calm` (new): v3_hold with the action-rate penalty 0.5 (was
    0.1) and `2 · min(k, 30) / 30` per tick of streak; the streak is a critic-only input as
    in v34. Everything else as v32.
  - v36: no `--switch-as-time-limit` until 250M; v36_sw resumes it with the option on.
    Everything else as v32 (reward v3_hold).
- **Config:**
  - v35: `apps/train.py --obs multi_w_fine --reward v3_hold_streak_calm --clean-error --sde --squash --near --action-mode expo --workers 8 --envs-per-worker 32 --batch-size 8192 --limit-margin 1.0 --reachable --no-glides --sampling voxel --steps 640000000 --switch-as-time-limit --actuator randomized --adaptive-lr --name v35`
  - v36: the same with `--reward v3_hold`, without `--switch-as-time-limit`, `--steps 250000000 --name v36`;
    then `apps/train.py --resume runs/v36 --switch-as-time-limit --steps 390000000 --name v36_sw`
    (chained in one script, so it happens overnight).
  - Check after launch: "sampling voxel, behind practice 0.0", "actuator randomized", "lr
    adaptive", and: v35 "critic-only inputs: actor ignores: streak (entry 38 of 39)",
    "switch as time limit True", reward with action_rate_cost=0.5, streak_bonus=2.0; v36
    "critic-only inputs: none", "switch as time limit False"; v36_sw "switch as time limit
    True", starting at step ~250M.
  - ~9,000 fps each side by side: ~10 h overnight reaches ~320M; 640M takes ~20 h.
- **Measurements:** both held-out sets (voxel set first: it's the goal), fitted servo, nominal
  and +33 ms, avg10, at 320M and at the end, paired with v32 @ 320M (its best), v31 at the
  same step and DLS; hand swing and shaky share as well as held %. The eval curves, for
  v32's drift: does held % stay up and hand swing stay low past ~330M?
- **Decision rules (written before any results; gaps under 4 points count as ties):**
  - *v35 at 320M, voxel set, nominal:* ≥ +4 over v32 @ 320M and swing p90 lower → the
    combination helps; then whether it keeps holding to the end decides if it fixes the drift
    (eval held within ~5 points of its peak, swing median under ~1 mm). Tie → run each change
    alone before concluding. ≤ −4 → one of the two hurts; run each alone.
  - *v36_sw at the end vs v32 @ 320M (and v36 @ 250M, before the option):* ≥ +4 on the voxel
    set → staging the option helps voxel runs. Also: does v36 hold better than v32 at 250M
    without it (v22's pattern)?
  - *Voxel "works":* either run ties or beats v31 at the same step on the voxel set without
    falling more than 4 behind it on `heldout_v2`.
- **Expectations (to be wrong about):** v35 holds better than v32 at 320M (60%) and doesn't
  drift (50%); flips well under v32's 12–15/s (75%, the penalty). v36 holds less than v32 at
  250M (no switch option = the "impossible holds" noise v22 had), and gains on turning the
  option on, ending level with v32's best (40% that it clears +4).
- **Results** (both ran to 640M; v36 handed over to v36_sw at 250M as planned; v36_sw ended
  18:14, v35 20:28 on 2026-12-06). `runs/analysis/review-2026-11-26/v35_v36_eval/`
  (`run.sh`, `summary.py`): avg10 of each run at 320M and 640M (the 640M ones are
  `policies/v35.npz` and `policies/v36_sw.npz`), fitted servo, 500 problems per set.
  - **Training curves (50-problem training evals):**
    - *v36, switch option off, 0–250M: learned nothing.* Held 0% on both evals the whole
      time; hand swing *grew* (30 → 100–200 mm); `ep_rew_mean` flat at about −1,600 from 50M;
      `explained_variance` stuck around 0.85 (with the option on, runs sit at 0.99); `std`
      fell anyway (0.13 → 0.018) and `learning_rate_mean` to 2e-5. v32 at the same step
      (option on from scratch) held 70% / 48% (joint / voxel eval).
    - *v36_sw, option on from 250M: learned fast.* Held 0 → 38% by 280M, 70% by 300M,
      ~80% by 340M, and kept climbing to 84% / 88% at 640M (behind the base 80% / 74%).
      Swing ~0.1 mm from 300M on. `explained_variance` jumped to 0.99 within ~40M. All this
      at σ ≈ 0.015 and a learning rate of ~1.6e-5.
    - *v35:* voxel eval held climbed steadily (64% at 220M, 76% at 320M, peak 84% at 600M,
      78% at 640M), swing 0.1–0.2 mm from 200M on. No v32-style turn after ~330M. The
      joint-sampled eval was flat at 70–76% from 160M.
  - **Voxel set (the goal), held % all / front / behind, swing p90, flips/s:**

    | controller | nominal | swing p90 mm | flips/s | +33 ms | swing p90 mm |
    |---|---|---|---|---|---|
    | DLS gain 0.3 | 74.0 / 89.4 / 31.1 | 0.66 | 0.0 | 74.0 / 89.1 / 31.8 | 1.38 |
    | v31 @ 320M | 73.0 / 87.5 / 32.6 | 1.59 | 7.7 | 60.0 / 72.0 / 26.5 | 13.46 |
    | v31 @ 640M | 76.6 / 88.3 / 43.9 | 1.72 | 7.7 | 71.6 / 82.9 / 40.2 | 4.36 |
    | v32 @ 320M | 64.8 / 78.8 / 25.8 | 8.13 | 11.1 | 43.8 / 53.5 / 16.7 | 18.23 |
    | v35 @ 320M | 73.6 / 85.3 / 40.9 | 1.02 | 6.0 | 70.2 / 83.2 / 34.1 | 2.22 |
    | v35 @ 640M | 74.8 / 85.3 / 45.5 | 0.93 | 8.1 | 72.6 / 84.2 / 40.2 | 2.00 |
    | v36_sw @ 320M | 69.2 / 81.0 / 36.4 | 6.61 | 1.8 | 63.0 / 75.0 / 29.5 | 15.08 |
    | **v36_sw @ 640M** | **85.4** / 87.8 / **78.8** | 0.82 | 3.1 | **81.2** / 85.6 / **68.9** | 2.67 |

  - **`heldout_v2` (joint-sampled), held % all / front / behind:**

    | controller | nominal | +33 ms |
    |---|---|---|
    | DLS gain 0.3 | 83.0 / 91.1 / 42.9 | 82.8 / 91.1 / 41.7 |
    | v31 @ 640M | 83.8 / 88.7 / 59.5 | 76.8 / 80.8 / 57.1 |
    | v32 @ 320M | 63.6 / 70.0 / 32.1 | 42.8 / 47.1 / 21.4 |
    | v35 @ 320M | 76.4 / 81.0 / 53.6 | 73.6 / 79.8 / 42.9 |
    | v35 @ 640M | 75.8 / 80.8 / 51.2 | 75.0 / 80.8 / 46.4 |
    | v36_sw @ 320M | 66.4 / 72.8 / 34.5 | 58.6 / 66.6 / 19.0 |
    | **v36_sw @ 640M** | **82.2** / 84.9 / **69.0** | 78.2 / 81.5 / 61.9 |

  - **Paired differences, held % [95% CI], voxel set / `heldout_v2`, nominal:**
    - v35 vs v32, both @ 320M: +8.8 [+5.6, +11.8] / +12.8 [+9.0, +16.8] (+33 ms: +26.4 / +30.8).
    - v35 640M vs 320M: +1.2 [−0.8, +3.2] / −0.6 [−3.0, +2.0]: no drift, no gain either.
    - v36_sw @ 640M vs v32 @ 320M: **+20.6** [+16.6, +25.0] / +18.6 [+14.6, +22.4].
    - v36_sw vs v35, both @ 640M: +10.6 [+7.6, +13.8] / +6.4 [+3.2, +9.8].
    - v36_sw vs v31, both @ 640M: **+8.8** [+5.6, +12.2] / −1.6 [−4.2, +1.4] (+33 ms: +9.6 / +1.4).
    - v35 vs v31, both @ 640M: −1.8 [−4.4, +0.6] / −8.0 [−11.2, −5.0].
    - vs DLS: v36_sw **+11.4** [+8.2, +14.8] / −0.8 [−3.8, +2.4] (+33 ms: +7.2 / −4.6);
      v35 +0.8 / −7.2.
  - **Decision rules:**
    - *v35 at 320M:* +8.8 on the voxel set and swing p90 1.02 vs 8.13 mm → **the combination
      helps**. To the end: held stays within 1 point of 320M and swing median ~0.1 mm → **it
      fixes v32's drift**. Which of the two changes does it is still open (both were on).
    - *v36_sw vs v32 @ 320M:* +20.6 → **staging the option helps voxel runs**, by a lot.
      v36 at 250M held 0%, far *worse* than v32 at 250M, not better (v22's pattern didn't
      repeat).
    - *Voxel "works":* **v36_sw yes**: +8.8 over v31 on the voxel set and a tie on
      `heldout_v2` (−1.6). v35 no: a tie on the voxel set but −8.0 on `heldout_v2`.
  - **Expectations vs. outcome:** v35 better than v32 at 320M (60%): right. v35 doesn't drift
    (50%): right. v35's flips well under 12–15/s (75%): **wrong**, 6–8/s (mean over episodes),
    about v31's level, while v36_sw got to 2–3/s without the extra penalty. v36 holds less
    than v32 at 250M: right, but for the wrong reason: I expected v22's "noisy but learning",
    and it learned nothing. v36_sw clearing +4 (40%): **wrong in the good direction**, +20.6.
- **Observations:**
  - **v36_sw is the best policy so far for the project's goal** (the same everywhere in
    reach): 85% on the voxel set against DLS's 74%, and 79% behind the base where DLS gets
    31% and v31 44%. It ties v31 and DLS on the front-heavy set at nominal and is 4.6 behind
    DLS at +33 ms. Its hand is as still as DLS's (swing p90 0.82 vs 0.66 mm) and it settles
    in 1.40 s vs DLS's 2.10 s.
  - **v32 and v36_sw differ only in the 250M warm-up** (same config, same option from the
    moment it came on). So what the warm-up gave it mattered, though the policy itself showed
    nothing: zero holds and a growing swing. Candidate explanations, none tested:
    (a) σ was 0.018 when the option came on, instead of 0.13 at v32's start, so v36_sw
    started from a narrow, calm policy; (b) the value network and the observation
    normalisation had 250M steps of the arm's dynamics; (c) the arm had learned to move
    near targets, which the evals can't see because it never stays in the ball.
  - **Without the option this config doesn't learn at all.** The earlier runs without it
    (v21–v24 and the v22 family, the only ones; every run from v25 on had the option) all
    learned: v22 (voxel) reached ~52% eval held by 140–160M. Their training statistics look
    like v36's: explained variance 0.82–0.90 the whole run (so v36's ~0.85 is just what the
    unforeseeable switches cost, not the fault), KL 0.02–0.04, clip fraction 0.13–0.19 (v36:
    0.19–0.26). The difference is in what was trained: v36 differs from v22 in five settings at
    once (MLP vs zero-bias network, `v3_hold` vs `v3_smooth`, randomized vs ideal servo,
    `multi_w_fine` + clean error inputs vs `multi_w`, adaptive vs constant 3e-4 learning
    rate), and no earlier run had any of them without the option. Suspects, untested: the
    randomized servo (holding is harder with 20–60 ms of delay, on top of the switch noise)
    and `v3_hold`'s reward shape. The learning rate looks less likely, since KL per update
    (the actual step size) was about the same as v22's.
  - **On the user's "late local minimum" idea:** v36_sw learned 0 → 80% at σ ≈ 0.015 and a
    learning rate of ~1.6e-5, about as small as v34's. So small σ and lr don't stop a policy
    from moving fast when the gradient has somewhere to go. That weakens the v34 hypothesis
    that low σ is what kept the streak bonus from acting; it fits better that v32 @ 580M was
    at a point the streak bonus barely changes (a local optimum, not just slow steps).
  - **v35's two reward changes:** they stopped the drift and gave a much calmer v32, but no
    better holding than v31 on the voxel set and worse in front (−8 on `heldout_v2`, front
    85 vs 88 on the voxel set). The 5× action-rate penalty may make the policy slower or
    more cautious in front; v35 settles as fast as v31 though (1.27 vs 1.23 s).
- **Problems:** none in training. The wait loop around the held-out eval failed on a `tail`
  typo; the eval itself finished cleanly (no errors in either log).
- **Next steps:** v36_sw goes next to v31 as a candidate for the report and the real arm
  (`policies/v36_sw.npz`, the avg10): the simplest next step is to run it on the arm and look
  for the poses where v31 oscillated. Parked, each a single run if wanted: v36's recipe on
  v35's reward (staging + streak + penalty); which half of v35 stopped the drift; a shorter
  warm-up (50–100M, since v36's reward went flat at ~50M) to test explanation (a) vs (b).


## Analysis: a voxel-uniform held-out set, and hand swing (2026-12-05) — no training

- **Why:** the user's goal is an arm that behaves well everywhere in reach, with no preferred
  region. Every benchmark so far (the committed set, `heldout_v2.npz`) draws targets by
  uniform *joint* sampling, which puts about twice as many targets per litre in front of the
  base as behind. So the benchmarks have been scoring against that goal, and every
  "voxel sampling loses" verdict was measured on front-heavy problems. Second, held % allows
  up to 10 mm of swing (anywhere inside its 5 mm ball) and the flip counter counts reversals
  ~150 times smaller than an encoder tick, so neither says how much the *hand* shakes.
- **What was built:**
  - `runs/analysis/review-2026-11-26/heldout_voxel.npz` (`make_heldout_voxel.py`): 500
    problems, new seed 20261205, targets drawn from the voxel-balanced pose pool (every 4 cm
    voxel of reachable space equally likely), filtered to the usual 0.9 joint margin
    (3,201 voxels; voxels with < 20 poses left dropped). 132 of 500 targets are behind the
    base (heldout_v2: 84).
  - **Hand swing** (`so101ik/benchmark.py`, also in `robust.py` and as `eval/hand_swing_mm`
    for new runs): the largest distance between any two hand positions in the last second,
    plus the same for the checked angles, only for episodes that reached the target (NaN
    otherwise, so sitting still far away doesn't score as steady). Also `flips_tick`: flips
    with a one-encoder-tick deadband. Held % stays as it was so old numbers compare.
  - `voxel_bench/run.sh`, `run_swing.sh`, `summary.py` score the averaged policies.
- **Held %, `heldout_v2` → voxel set (all / front / behind on the voxel set):**

  | servo | controller | heldout_v2 | voxel set | voxel front / behind |
  |---|---|---|---|---|
  | ideal | DLS (gain 0.5 or 0.3) | 83.0 | 73.2 | 89.1 / 28.8 |
  | ideal | v21 @ 160M (joint) | 75.2 | 69.0 | 85.9 / 22.0 |
  | ideal | v24 @ 160M (joint + behind) | 73.4 | 69.4 | 84.2 / 28.0 |
  | ideal | v22 @ 160M (voxel) | 56.6 | 54.6 | 58.2 / 44.7 |
  | ideal | v22_const (voxel, 420M) | 76.2 | 75.4 | 79.1 / 65.2 |
  | ideal | v22_sw (voxel, switch added late) | 80.8 | **81.8** | 83.7 / **76.5** |
  | ideal | v26_long (joint + behind, switch) | 83.6 | 80.4 | 87.0 / 62.1 |
  | ideal | v25_long (voxel, switch from scratch) | 42.2 | 39.8 | 43.5 / 29.5 |
  | fitted | DLS gain 0.3 | 83.0 | 74.0 | 89.4 / 31.1 |
  | fitted | v28 (joint + behind) | 75.2 | 68.0 | 78.3 / 39.4 |
  | fitted | v27 (voxel) | 48.8 | 46.4 | 58.4 / 12.9 |
  | fitted | v31 @ 432M (joint + behind) | 82.4 | 73.6 | 86.1 / 38.6 |
  | fitted | v32 @ 432M (voxel) | 53.8 | 55.2 | 61.1 / 38.6 |

- **What it shows:**
  - **DLS loses ~10 points on the voxel set** (83 → 73): it is strong in front and weak
    behind (29%), and the voxel set has more behind. The policies lose less, so on the
    voxel set **the best policies beat DLS**: v22_sw +8.6 [+4.8, +12.2], v26_long +7.2
    [+4.2, +10.2] (on `heldout_v2` both tie it). The report's "policy vs DLS" depends on the
    target distribution, and the voxel set is the one that matches the stated goal.
  - **The best "everywhere" policy is voxel-trained:** v22_sw, the only one above 75% behind
    the base. Voxel sampling *can* work; it learns more slowly at equal steps (v22 @ 160M
    −14.4 vs v21 on the voxel set; v22_const at 420M +6.0 [+2.0, +10.2] vs v24 at 160M).
  - **Voxel sampling with the switch option from scratch fails every time** (v25_long −40.6
    vs v26_long, v27 −21.6 vs v28, v32 −18.4 vs v31, all on the voxel set), while the
    switch option added to an already-trained voxel policy (v22_sw) is the best result. So
    the failure is in learning from scratch with both, not in either alone.
  - **Thrashing and recovery so far:** v22 (voxel, no switch) thrashed and recovered;
    v25, v27 (voxel + switch) never did; v30 (constant rate) never did; v31 (adaptive rate)
    recovered by 300M; v32 (voxel + switch + adaptive) hasn't by 432M.
- **Hand swing (voxel set, last second, over reached episodes):**

  | servo | controller | held % | swing median / 90th pct, mm | held but swing > 2 mm | flips/s (any / ≥ 1 tick) |
  |---|---|---|---|---|---|
  | ideal | DLS 0.3 | 73.2 | 0.01 / 0.31 | 0% | 0.0 / 0.0 |
  | ideal | v21 @ 160M | 69.0 | 0.01 / 0.54 | 1% | 3.2 / 1.6 |
  | ideal | v24 @ 160M | 69.4 | 0.01 / 1.74 | 3% | 2.2 / 1.0 |
  | ideal | v22_const | 75.4 | 0.03 / 8.46 | 7% | 2.7 / 1.2 |
  | ideal | v22_sw | 81.8 | 0.03 / 2.98 | 8% | 2.0 / 0.8 |
  | ideal | v26_long | 80.4 | 0.02 / 0.16 | 0% | 1.5 / 1.1 |
  | fitted | DLS 0.3 | 74.0 | 0.40 / 0.66 | 0% | 0.0 / 0.0 |
  | fitted | v28 | 68.0 | 0.36 / 3.55 | 12% | 4.3 / 2.5 |
  | fitted | v27 | 46.4 | 2.72 / 9.86 | 43% | 7.7 / 4.5 |
  | fitted | v29 | 55.4 | 1.08 / 9.85 | 26% | 12.9 / 8.1 |
  | fitted | v30 | 51.4 | **6.44** / 10.96 | **84%** | 15.6 / 12.1 |
  | fitted | v31 @ 432M | 73.6 | 0.17 / 1.95 | 8% | 6.5 / 2.6 |
  | fitted | v32 @ 432M | 55.2 | 3.27 / 10.59 | 42% | 12.3 / 6.8 |

  - **Held % hid v30's shake almost completely:** 84% of the episodes it "held" swung more
    than 2 mm (median 6.4 mm). The user's favourite in the playground is, at the hand, the
    shakiest policy measured. v29 and v27 are partway there.
  - **Most policies are steady in a typical episode and shaky in a tail.** Medians are
    ≤ 0.4 mm apart from v27/v29/v30/v32; the 90th percentile is where they part (v26_long
    0.16 mm, v22_sw 3 mm, v22_const 8.5 mm). Look at the tail, not the median.
  - **The flip counters overstate shaking.** On the ideal servo v21 flips 3.2/s and its median
    swing is 0.01 mm; v31 flips 6.5/s (2.6 at one tick) with a median swing of 0.17 mm.
    Dither below a tick, or flips that cancel across joints, don't move the hand. Flips and
    swing still rank the bad cases the same way (v30, v29, v32, v27 top both).
  - **DLS on the fitted servo swings a steady ~0.4 mm with zero flips**, the same whatever
    its time to reach, so it's not still settling. The command creeps one way and the hand
    moves in small jumps; most likely stick-slip against the servo's friction (not checked).
- **Speed and servo effort (added the same day; `voxel_bench/run_effort.sh`).** `robust.py`
  now also records time to *settle* (the start of the final unbroken stretch inside tolerance,
  held episodes only, so an overshoot doesn't count as arrived) and the servo torques at every
  physics substep: mechanical work ∫|τ·q̇| dt (motion and shaking, not static holding), ∫τ² dt
  (the classic control-effort cost, ∝ the servos' copper heating, includes holding against
  gravity), the share of substeps with a joint at its 3.35 N·m limit, and the work in the last
  second (shaking at rest). Times are paired with DLS: medians over the problems both held.

  | servo | controller | held % | reach / settle, s (DLS on the same problems) | work J | ∫τ² | saturated % | last-second work, mJ |
  |---|---|---|---|---|---|---|---|
  | fitted | DLS 0.3 | 74.0 | 2.07 / 2.10 | 4.7 | 6.3 | 0.34 | 4.3 |
  | fitted | DLS 0.5 | 64.0 | 1.70 / 2.53 (2.07 / 2.10) | 7.7 | — | 0.53 | 4.1 |
  | fitted | DLS 0.8 | 0.4 | unstable | 27.5 | — | 0.73 | — |
  | fitted | v28 | 68.0 | 1.33 / 1.67 (1.97 / 2.07) | 9.4 | 11.5 | 0.09 | 3.9 |
  | fitted | v30 | 51.4 | 1.07 / 1.78 (1.85 / 1.90) | 10.5 | 16.4 | 1.19 | **233** |
  | fitted | v31 @ 432M | 73.6 | **1.20 / 1.28** (2.07 / 2.10) | 8.7 | 10.1 | 1.03 | 3.7 |
  | fitted | v32 @ 432M | 55.2 | 1.13 / 1.60 (2.03 / 2.10) | 9.9 | 13.3 | 1.35 | 34.2 |
  | ideal | DLS 0.3 | 73.2 | 2.03 / 2.03 | 19.1 | 82.2 | 28.4 | 4.6 |
  | ideal | v26_long | 80.4 | 1.07 / 1.33 (2.03 / 2.03) | 33.3 | 74.0 | 31.4 | 0.7 |

  (`summary.py` prints every policy; v27, v29 sit with v30/v32.)
  - **The policies are ~40% faster than DLS, and DLS can't be tuned to match.** v31 settles
    in 1.28 s where DLS 0.3 takes 2.10 s on the same problems. Raising the DLS gain doesn't
    close the gap on the fitted servo: at 0.5 it reaches sooner (1.70 s) but overshoots and
    settles *later* (2.53 s), holding 10 points fewer; at 0.8 it goes unstable (0.4% held).
    The servo's delay and softness cap DLS's loop gain; the policies have learned to move
    fast and still stop. That is a clean point for the report: on the realistic servo the
    policy's advantage is speed at equal accuracy (v31 ties DLS on held %).
  - **The speed costs about twice the work** (8.7–10.5 J vs 4.7 J over 8 s; ∫τ² 1.6–2.6×).
    Expected: moving the same distance in less time takes harder accelerations and loses more
    in the servos' damping (∝ speed²). Saturation stays rare (≤ 1.35% of substeps).
  - **Effort at rest is a second shake detector, and agrees with hand swing:** v30 burns 233 mJ
    in the last second against 3.7–4.3 mJ for v31, v28 and DLS (60×); v32 34 mJ.
  - **DLS never overshoots** (reach = settle); v31 barely does (0.08 s), v30 and v32 do
    (0.5–0.7 s).
  - **Effort on the ideal servo says more about the servo than the controller:** the vendored
    servo pushes at its torque limit for any error over ~3 mrad, so even DLS is saturated 28%
    of the time. Use the fitted servo for effort.
  - Time to reach and settle also go into the training eval (`eval/median_t_reach_s`,
    `median_t_settle_s`, and the same under `eval_voxel/`). Effort doesn't: the eval runs
    through the `Arm` interface, which has no torque reading (the real servos report a load
    value, not wired up).

- **Caveats:** single averaged policy per run, one seed; the in-training numbers (v31/v32)
  are interim. The swing tail is a few dozen episodes (10% of those that reached), so 90th
  percentiles move by a millimetre or so between checkpoints.
- **Next:** judge v31/v32 at 640M on the voxel set as well as `heldout_v2`, and on swing (90th
  percentile, held-but-shaky share), not only on held %.
- **Done the same day, for runs launched from now on:** a committed voxel benchmark,
  `benchmarks/reach_voxel_v1.npz` (seed 1, 500 problems, 137 behind the base; made with
  `apps/make_benchmark.py`, which also remakes `reach_v1` exactly). Training logs it as
  `eval_voxel/` (first 50 problems, 19 behind the base; ~5.5 s per eval), alongside
  `eval/held_front_pct`, `held_behind_pct` and `hand_swing_mm`; `eval_reach.py --benchmark
  voxel` runs it offline. The held-out `heldout_voxel.npz` (other seed) stays held out for
  final numbers. DLS on the first 50: held 68 (ideal) / 70 (fitted, gain 0.3), 16 / 21
  behind the base.


## Roll error fix, and the real-arm pair evaluation (2026-12-15) — no training

- **The flaw.** `Kinematics.pose_error` took the roll error the short way round. The wrist covers
  about 320 degrees, so when a target needs more than 180 degrees of wrist travel, the short way
  leads through the joint limit and the controller pushes into the stop. The 2026-11-26 review
  found it (REVIEW.md, section 3); it had not been fixed.
- **The fix** is in `pose_error` itself, so DLS, the policies' observation, the training reward and
  the scoring all use it. Held %, random start to random target, the 415 unmixed problems of
  `heldout_voxel`, fitted servo, full speed (the "trapped" 30 are those the flaw affects):

  | controller | short way: all / trapped | fixed: all / trapped |
  |---|---|---|
  | naive IK | not measured on this set | 29.6 / 33.3 |
  | DLS gain 0.3 | not measured on this set | 64.1 / 76.7 |
  | v31 | 78.1 / 0.0 | 84.6 / 80.0 |
  | v35 | 75.4 / 0.0 | 82.2 / 90.0 |
  | v36_sw | 91.1 / 83.3 | 91.6 / 83.3 |

  On the 362 of them with both ends at least 5 cm up, DLS went from 0 of 26 trapped held before the fix.
- **I expected the fix to suit only DLS,** since the policies were trained on the short-way error and
  larger errors are new to them. Wrong: they gain 6-7 points (v36_sw, which had learned its way
  round, 0.5).
- **What it doesn't change:** no home-start problem is affected (the same runs from home give
  identical numbers), so every home-start result in this log stands. Random-start results from
  before today are too low, for DLS and the policies. A run resumed or started from now on trains
  on the corrected error, so it won't reproduce an older one exactly.
- **Still there:** pitch has a related ambiguity (three joints add up to it, over more than a full
  turn), where the short way can also be the wrong one. That needs planning ahead, not a better
  error; it is a limit of local IK rather than a bug.
- **Why random to random.** From home, at full speed, on targets in front, DLS holds 100% and the
  policies 98-99% in the sim: the planned real-arm test (20 such problems) would have been a tie
  by design. Between random poses the gap is large everywhere.
- **All final sim numbers** are in one place from now on: [sim-results.md](sim-results.md) (both
  held-out sets, home and random starts, speeds 1.0 and 0.3, nominal and +33 ms).
- **The real-arm test:** `apps/eval_pairs.py`, 20 pairs (`benchmarks/pairs_v1.npz`, seed 20261215),
  five controllers, both directions, at speeds 1.0 and 0.3. Design in `so101ik/pairs.py`. Then
  one square per controller, `apps/eval_square.py`.
- **How the pairs were chosen.** The first draw (plain voxel-uniform) covered the space badly: 3 of 40
  ends under 10 cm up (8 expected) and 8 behind the base line (11 expected). Replaced, before any
  real-arm run, by the most evenly spread of 2,000 draws, judged on gripper positions only.
  - *Does that choice bias the scores?* No: the same rule applied 300 times to the 415 problems
    above gives v36_sw - DLS = +27.9 +/- 0.4, against +27.5 on all of them
    (`final_eval/balance_bias.py`). It evens out the coverage but barely reduces the noise: a set
    of 40 still scatters by 4-7 points.
  - *This set is harder than average for DLS.* Not redrawn again: choosing pairs by their results
    *would* be a bias. So: compare the real arm with the sim on the same pairs, and take the size of
    the gap from a large set (numbers in the next item).
- **Every target asks for the whole pose** (both orientation weights 1; user's decision, 2026-12-16,
  before any real-arm run). At first the weights were drawn like the benchmark's (0, 0.1 or 1), so 14
  of the 40 targets were position only. But low weights exist for targets a 5-joint arm can't fully
  meet, and these all come from real joint poses. With full weights every leg is the same task, scored
  on all five numbers. The poses didn't change.
  - *It matters a little.* The 415 unmixed problems, random start, speed 1.0, drawn weights -> full
    (`final_eval/full_weights.py`): held % naive 29.6 -> 29.4, DLS 64.1 -> 60.7, v31 83.6 -> 82.2,
    v35 82.2 -> 78.3, v36_sw 91.6 -> 93.3. v36_sw - DLS: +27.5 -> +32.5 [+27.7, +37.3].
  - *In the sim, these pairs* (`results/pairs_sim_*`), held of 40 at 1.0 / 0.3: naive 12 / 8,
    DLS 20 / 17, v31 30 / 30, v35 27 / 29, v36_sw 36 / 39. So v36_sw - DLS is +40 here at full speed,
    against +32.5 on the 415: these pairs somewhat overstate it. `sim-results.md` still uses the drawn
    weights, so don't compare the real-arm results with it directly.
- **Time and effort:** `apps/summarize_pairs.py` also compares time to reach and settle, joint travel
  and control effort, on the moves both a controller and DLS held. Effort is the squared motor current
  (real) or torque (sim), summed over joints and time (`ticks.effort`). Units differ, so compare
  controllers within one arm, never real with sim. The servos' current readings have odd one-tick
  spikes (3-11% of a leg's effort in the trial), so a 3-tick median removes them first.
- **Real-arm results, speed 1.0** (2026-12-16, `results/pairs_real_s1`; all 200 legs scored, none
  skipped or marked failed). Held of 40; "agree" = same outcome as the sim on the same leg:

  | controller | reached | held | vs DLS, points [95%] | sim held | agree | settle, s (DLS) | effort, A^2 s (DLS) |
  |---|---|---|---|---|---|---|---|
  | naive IK | 23 | 14 (35%) | -8 [-22, +8] | 12 | 36 | 2.77 (3.10) | 0.063 (0.020) |
  | DLS gain 0.3 | 20 | 17 (42%) | - | 20 | 37 | - | - |
  | v31 | 29 | 20 (50%) | +8 [-15, +32] | 30 | 30 | 1.53 (3.12) | 0.052 (0.021) |
  | v35 | 28 | 21 (52%) | +10 [-8, +30] | 27 | 32 | 1.57 (3.13) | 0.096 (0.022) |
  | v36_sw | 39 | 34 (85%) | +42 [+20, +65] | 36 | 38 | 1.60 (3.13) | 0.041 (0.022) |

  Settle and effort are medians over the moves both the controller and DLS held (10-15 moves).
  - **v36_sw wins clearly, and carries over from the sim.** It also beats v31 by 35 [+18, +52] and
    v35 by 32 [+15, +50] points. It settles in half DLS's time.
  - **v31 and v35 don't carry over as well.** They reach as many targets as in the sim, but 9 and 7
    of those they then don't hold: the hand keeps swinging (often 10-40 mm). In the sim v31 held
    every target it reached.
  - **Effort is the price, and the sim understates it.** v36_sw takes 1.9 times DLS's effort on the
    real arm, against 1.15 times in the sim (v35: 4.4 times).
  - Behind the base DLS and naive IK held 0 of 8, v36_sw 7 of 8.
  - *Limits:* 20 pairs, one arm; the gripper pose comes from the arm's own encoders; these pairs
    overstate the gap to DLS somewhat (see above: +40 here in the sim, +32.5 on the large set).
- **29 legs were redone because of the power supply, never because of their score** (the originals are
  in `results/pairs_real_s1_dropped`). Legs 0-12 ran at 9 V (USB-C charger). In legs 19 and 134 the
  supply fell from 12 to 5 V and the arm went dead; legs 135-148 followed the second cut without
  telemetry, perhaps with the servos' gains reset. The second cut was on the bundled supply, with naive IK
  jamming the shoulder at 2.7 A. Leaving out the two power cuts, one of 27 outcomes changed when
  redone (naive, leg 8, miss to held).
- **Naive IK and the pitch weight.** Pair 0, B to A: naive holds it with pitch weight 0, and fails with
  0.1, 0.3 or 1 alike (sim, both speeds; on the real arm it failed every time with weight 1). Its exact inverse
  cancels any nonzero weight, and near a singular pose it asks for -409 degrees of elbow, which is 12
  degrees from its limit; the elbow stops and the other joints carry the hand away. DLS's damping
  keeps those steps small, and it gets there (at speed 1.0 it then shakes a little too much to count as
  held). A good example of what damping is for.
- **Still to do:** the square on the real arm; speed 0.3 if there is time.


## Candidate ideas (not scheduled)

- **Streak bonus for staying on target (user idea, 2026-12-05; scale measured, not built).**
  Each tick inside tolerance pays `b · min(k, K) / K`, k = consecutive ticks inside; leaving
  the ball or a target switch restarts k. It makes the reward pay for what held % measures:
  continuity, not just ticks inside. Today's reward can't tell holding from hovering: in
  v32's own training env (deterministic, 480 paired episodes × 3 checkpoints per stretch,
  `runs/analysis/review-2026-11-26/streak_scale/`), its still stretch (300–340M) and hover
  stretch (460–490M) spend 184 vs 182 ticks per episode inside tolerance, and the hoverer
  earns ~20 more reward per episode (−435 vs −457, CI includes 0): a small, steady push was
  enough to steer v32. Streak sums (K = 30): still 133, hover 120, late (550–566M) 106.
  Break-even b at K = 30: 1.7 [−0.6, 4.6] vs hover, 0.55 [−0.6, 1.9] vs late; K = 10 or 60
  similar. Suggested start: **b ≈ 2, K = 30** (full streak = 4× today's flat 0.5 success
  bonus, ~270 per episode for a still policy against a total of ~−450; training noise breaks
  streaks more than these deterministic runs, so not lower). The policy and critic must see
  the streak, e.g. `min(k, K)/K` as an observation; otherwise the bonus depends on something
  they can't observe. So: a new obs layout and a new run.
  - Side finding: **v31 @ 540M beats every v32 checkpoint in v32's own environment on v32's
    own reward** (−355 vs −435 to −457), with longer streaks (149). So v32 also optimises its
    own objective worse, not only a misaligned one; this fits every from-scratch voxel +
    switch run failing. The streak bonus targets the hovering, probably not that.

- **Voxel-balanced sampling, v20 / v21 (user idea, 2026-11-24; built, not yet run).**
  [**Later:** run as v22 (2026-11-24), then v22_long/const/ent/sw, v25, v27 and v32.] Uniform
  joint sampling puts about half as many targets per litre behind the base as in front, because
  the joint-to-position map stretches space unevenly. `--sampling voxel` draws start poses and
  far targets from a cached pool, with every 4 cm voxel equally likely. Measured on the pool:
  behind-the-base share 21.5% → 34.2%, leaning-back share 24% → 29%. Mixed targets stay at 20%.
  - **Pool** (`sampling.load_pose_pool`): 30M natural uniform joint draws (6.3 min over 6
    processes, cached in `runs/pose_pools/`), at most 300 kept per voxel. Voxels with fewer
    than 100 natural draws are left out: 77 of 3,670 slivers, 0.023% of the natural mass.
    Every kept voxel has ≥ 100 real poses (95% at the cap of 300), with no duplicates.
  - **A first version topped up sparse voxels by nudging existing poses (dropped).** A
    controlled check found it clustered. Keeping k natural seeds in rich voxels and topping
    up to 100, the synthetic poses sat 6–9× closer to each other than natural ones (at
    k = 2, 10 and 50), and the wrist-roll spread was 0.23× natural at k = 2. That would have
    affected 28% of training draws.
  - **Plan:** v20 = v15's config + `--sampling voxel --no-glides`; v21 = v15's config +
    `--no-glides` (the control for dropping glides). Write the decision rule first, naming
    the speeds: behind-the-base held summed over speeds 0.2–1.0, and overall held at 1.0.

- **Log-magnitude error input** (user idea, 2026-11-22): instead of (or alongside) the fine
  tanh channel, feed the error vector scaled by log(1 + |e| / 1 mm) / |e|. That gives equal
  input resolution per decade (1–10 mm as much as 1–10 cm), and it compresses the vector's
  *length* while keeping its direction. Per-axis squashing (tanh or log of each component)
  distorts direction far away: (20 cm, 1 cm) → tanh → (1.0, 0.76). That's harmless in v3
  only because the raw error is also fed in. Try only if v3a doesn't fix the thrashing;
  decided to keep the PolicyIK setup for now. [**Later:** never tried; the thrashing
  turned out to be an output problem (v4 diagnosis), not an input one.]
- **Targets near the joint limits** (user idea, 2026-11-23): `sampling.LIMIT_MARGIN` (0.9)
  keeps every training and benchmark target away from the hard stops, so the policy has never
  seen e.g. low points behind the base (around (−0.2, 0, 0.1), reachable only with elbow ≈ −90°
  and wrist ≈ −90°). Tuned DLS from home also fails there: it pins lift, elbow and wrist at
  their limits on the wrong wrist branch, 14 cm off (a local minimum). Measured with tuned DLS
  from home, 120 position-only targets: margin 0.9 → 98% reached; margin 1.0 → 93% (36% of
  targets come from poses beyond 90% of some joint's range, but most of their hand positions
  are reachable from ordinary poses). Parked because the policy can't yet settle within ~2 cm
  even at easy targets. Worth trying after a precision fix, with a *training-only* margin (keep
  the benchmark at 0.9 so numbers stay comparable): could RL learn to get round the traps that
  local IK falls into? That would be a place the policy beats DLS. Real arm: stay away from
  the hard stops regardless. **Scheduled as v15** (2026-11-23).
- **Finer precision window + holding reward** (user idea, 2026-11-23): a ~2 mm tanh channel (or
  rearranged scales) so sub-mm errors are loud, plus a reward for staying inside tolerance
  (PolicyIK's "dwell"; without it their policies "touched the tolerance and then left it").
  v1 had a +1/tick bonus inside 5 mm / 5°, but no run before v11 could settle, so it never got
  a fair test. Next pair if v14 doesn't improve holding precision by itself. Half of v13's
  5–20 mm near misses carry > 5° tilt error, so the angle channels matter too.
  [**Later:** run as v18/v19 (2026-11-24) and again with clean error inputs as v29/v30
  (2026-12-04). The 2 mm channel broke holding both times; see those entries.]
- **Adaptive learning rate** (user, 2026-11-23; **scheduled as v31/v32**, 2026-12-04): PolicyIK adapts the learning rate (raise it
  when an update's KL is small, lower it when large; RSL-RL's scheme) instead of our fixed
  3e-4 with a KL stop. Pairs naturally with bigger minibatches, which can take bigger steps.
- **Pose error in an arm-relative frame** (from PolicyIK, user, 2026-11-23): our position error
  is in the base frame, so which joints fix "+1 cm in x" depends on where the arm points; with
  the base swung ~180° every axis flips, and the network has to learn that rotation from
  the pan angle, with few samples behind the base (where v13 holds 4%). PolicyIK expresses
  the error in the gripper frame, R_tᵀ(p_g − p_t). For our 5-DOF arm, a simpler option may fit
  better: rotate by the pan angle only, giving (radial, sideways, up) errors that map onto
  pan (sideways) and lift/elbow (radial, up) wherever the arm points. The full gripper frame
  also turns with wrist roll, which changes the error's coordinates without moving the hand.
  User's preference: the full gripper frame, as PolicyIK. Lower priority for now. A new
  observation layout, numpy only (runtime-safe). May stack with v15's joint range for the
  behind-the-base gap. [**Later:** never tried. The behind-the-base sign flip it
  aimed at was learned with practice instead (v23, v24).]
- **Plain per-tick Gaussian noise instead of gSDE** (ablation, user, 2026-11-23): PolicyIK
  explores with white noise and a state-independent σ. That plausibly works for them because
  (a) the action is a step on the reference, so noise is integrated (smoothed), and (b) the
  error-dependent gain β shrinks it 10× near the target. We moved to gSDE in v5 partly
  because per-tick noise made near-target thrashing worse, but v13 now has both ingredients
  (Δq is added to q_cmd; expo's slope at 0 is 0.1). So "v13 without `--sde`" would test whether
  gSDE is still needed. [**Later:** never tried.]
- **Others from the v11–v13 discussion:** joint-reading noise only on the q input channels
  (PolicyIK) rather than on q before the error is computed (ours puts ~1–2 mm of noise on the
  error inputs); PolicyIK's progress reward (paid only for beating the best-so-far error) with
  the best-so-far as an input; fewer or slower glides (glides point toward the workspace
  centroid 91% of the time, and v11's leftover offsets lean that way); an entropy bonus or a
  floor on σ (it collapses ~2× faster with the zero-bias actor); oversampling targets that
  cross over the top of the base, if v15's wider range isn't enough; PolicyIK's
  error-dependent gain β instead of expo. [**Later:** noise only on the q channels became
  `--clean-error` (v29); fewer glides became `--no-glides` (v21, a clear win); the entropy bonus
  became v22_ent (no clear gain). The progress reward, the crossing targets and β were never
  tried.]

---

## Infrastructure notes

- **A "telemetry" warning on the real arm means: check the power (2026-12-16).** The first real pair
  session lost telemetry twice. The logged voltage showed the cause: the supply had collapsed to 5 V,
  once on a USB-C charger and once on the bundled supply. Position reads then repeat the last value, so
  a dead arm looks like a controller that missed. Stop, power-cycle, and redo the legs from there on.

- **`policies/<name>.npz` is now the average of the run's last 10 checkpoints (2026-12-05).**
  Checked on v31 first (`runs/analysis/review-2026-11-26/avg_check/`): its avg10 at 640M vs
  the single checkpoints at 622, 628, 634 and 640M, paired on both held-out sets, nominal and
  +33 ms. The average held more in 15 of 16 comparisons (+0.4 to +3.6; vs the final one
  +1.0 / +1.2 / +2.4 / +3.6), never less by over 0.6, and its hand swing p90 at +33 ms was
  below every single one (5.1 vs 5.9-7.0 mm on `heldout_v2`). Each gap alone is mostly inside
  its CI; together they are a small, consistent gain, plus insurance against a bad last
  checkpoint (v17's cost 7 points). `apps/train.py` now writes `policies/<name>.npz` with
  `training.export_deployed_policy` (average of the last `AVERAGE_LAST` = 10 checkpoints;
  the final model as is when there are fewer) and the raw final model to
  `policies/<name>_final.npz`. Regenerated for v31 (624.0-640.0M) and v34 (724.0-741.8M);
  older policy files are unchanged (still their final models).

- **New eval graphs added to old runs (2026-12-05).** `apps/backfill_eval.py` re-runs every
  saved checkpoint (v14 on) through the evaluation and writes the graphs that came later
  (`eval_voxel/`, hand swing, front/behind, times) to `runs/<run>/backfill/`, a separate
  TensorBoard run, because TensorBoard only keeps reading the newest event file in a folder
  and would stop updating a run still training. ~2 s per checkpoint with 5 workers; a rerun
  skips checkpoints already done (`backfill_eval.json`), for v31/v32 as they keep going.

- **The Windows desktop hung overnight and took a run with it (2026-12-04).** v30_long died at
  ~372M of 640M: an unexpected shutdown (Kernel-Power 41, no bugcheck, no dump: a hard hang
  or power loss, not a crash in Python), and the event log holds 27 earlier ones. The training
  script saved only at exit, so ~3 h of training was lost and the run had to restart from its
  parent. Since 2026-12-05 `apps/train.py` also saves the full, resumable run (model.zip,
  vecnorm.pkl, config.json) every 10M steps (`training.RunSaver`, `SAVE_EVERY`), so a hang
  costs at most ~35 min. Resume a dead run with `--resume runs/<name>` as usual.

- **Real arm recalibrated (2026-11-30).** New LeRobot calibration (`lerobot-calibrate`, same
  `--robot.id`). The sim mirror (`apps/check_calibration.py`) matched with
  `so101ik/real_mapping.json` unchanged (signs +1, offsets 0); servo registers unchanged (P 16,
  I 0, D 32). Both calibrations are saved in `assets/calibration/`. **All real-arm data before
  this date used the 2026-11-01 calibration**: the step responses (`results/step_real*.csv`)
  and the v22_const / v24 square traces (`results/trace_real_*`). Neither should be affected:
  the step responses measure servo dynamics, and the traces score error from the arm's own
  encoders, which a shift in joint zeros would not show. No real-arm reach benchmark existed yet.

- **Worker counts on the Windows desktop (2026-11-27).** With two runs side by side, `8 × 32`
  per run (16 workers plus 2 main processes on 12 threads, oversubscribed) beat `4 × 64` per
  run (fits the threads) by ~10%: ~2,650 vs ~2,400 fps per run at 2M steps. The hyperthreads
  help MuJoCo more than the oversubscription hurts. Both are 256 envs, so the PPO update is
  the same. GPU updates stay on (GTX 1070 Ti at ~2% use; the CPU is the bottleneck). Settles
  near ~3,100 fps per run, against ~7,800 for one run on the old machine.
  - `time/fps` is a running average since the start of the run (startup and evals included),
    so it climbs for the first ~10M steps. Compare runs only at the same step.
- **TensorBoard on Windows takes minutes to show new runs (2026-11-27).** After a restart,
  `--logdir runs` reads all ~42 event files (~390 MB) before it lists a new run. For a
  running comparison, start a second instance on just the relevant runs:
  `tensorboard --port 6007 --logdir_spec v25:runs/v25,v26:runs/v26,...`.
- **Two tests fail on native Windows (2026-11-27), neither from the code under test.**
  `test_playground_starts_and_stops_with_no_pad_and_no_arm` sends SIGINT (unsupported on
  Windows: `ValueError: Unsupported signal: 2`), and
  `test_run_loop_does_not_burst_after_stall` is a timing test that fails while training runs
  take every core.

- **2026-11-27: moved to a Windows desktop; training now runs natively on Windows x86-64**
  (Ryzen 5 2600X, 6 cores / 12 threads, 34 GB RAM, GTX 1070 Ti). Changes needed:
  - torch from the CUDA 12.6 index on Windows (`pyproject.toml` markers; Linux keeps cu130).
    CUDA 13 dropped Pascal GPUs, and the driver here (560) only goes up to CUDA 12.6.
  - Env workers start with `spawn` where there is no `fork` (`batched_vec_env.START_METHOD`).
    Each worker re-imports everything and loads its own MuJoCo model.
  - `runs/` is gitignored, so the old checkpoints did not come along: copy them over before
    any `--resume`.
  - **First test run crashed: C: was full (0 MB free).** Under spawn every worker imports
    torch, and on Windows that commits a lot of memory; with a system-managed 2 GB pagefile
    that could not grow, workers died with `mujoco.FatalError: Could not allocate memory`,
    plus a misleading "STL file ... is empty". Fixed by freeing disk space. Symptom to
    recognise: allocation errors at worker start-up although RAM looks free.
  - Throughput (SB3 `time/fps`, GPU updates, 0.5–1M steps): **10 × 16: 4,740 steps/s**,
    12 × 16: 4,780, 6 × 32: 3,690. The CPU saturates at ~10 workers, so use
    `--workers 10` here (the default 16 is for the old 18-thread laptop). About 2.6× slower
    than the laptop's 12,400: the env physics is CPU-bound, and 12 Zen+ threads are fewer
    and slower than the laptop's 18. [**Later, 2026-11-27:** with two runs side by
    side, `8 × 32` per run turned out best here (see "Worker counts on the Windows desktop"
    above).]

- **2026-11-25: WSL restarted (2026-11-24 19:35) and wiped `/tmp`, including the session
  scratchpad** with the analysis scripts (`gain_probe.py`, `tb_curve.py`, `practice_count.py`,
  `topup_check.py`) and earlier benchmark CSVs. Runs, checkpoints and this log were safe (all
  in the repo). `gain_probe.py` was rebuilt and checked against a logged result (v15 @ 100M:
  12/26 and 53/59, exact; the wrong-way count differs by 1, since the target is now placed
  exactly on the gripper). Lesson: analysis scripts we rely on should live in the repo.
- **2026-11-25: the post-run benchmarks (16 workers) made the PC unusable for the user**, and
  broke the DisplayLink dock's display. Likely reason: WSL2 is given all 18 logical CPUs by
  default and shares them with Windows. Sixteen benchmark workers are pure CPU at 100% each
  (training workers spend part of each rollout waiting on the GPU, so they load the CPU less),
  which starves Windows. DisplayLink compresses the screen image on the CPU, so it fails
  first. Remedies: run benchmarks with fewer workers (≤ 12) or under `nice -n 19` when someone
  is using the machine; for a lasting fix, `processors=14` under `[wsl2]` in
  `%UserProfile%\.wslconfig` leaves 4 threads to Windows (needs `wsl --shutdown`).
- **A resumed run re-ran every missed eval, one per step** (found 2026-11-25 on v22_long; v18_long
  and v19_long had it too). `EvalLogger` started counting at 2M even when the run resumed at
  160M, so the first ~80 steps each ran a full eval and wrote a checkpoint (~10 min lost, 80
  junk checkpoints and TensorBoard points at 160.00–160.01M). Fix: `_on_training_start` sets
  the next eval to the next multiple of 2M after the resumed step count; regression test.
- **Repeated a known mistake when stopping runs** (2026-11-25): `pkill -INT -f "python
  apps/train.py"` signalled the workers as well, so the saves failed half-way (as in the
  note above). The runs were being thrown away, so nothing was lost; next time signal only
  the main `python` process.

Things that cost time and are worth remembering.

- **WSL out-of-memory crashes (twice).** Root cause: each `SimArm` loaded its own ~100 MB copy
  of the MuJoCo model (detailed meshes), two per environment. Fixed by `sim.shared_model()`
  (one model per process) and by building the model before forking workers. Also: background
  jobs stopped via the harness can leave orphaned worker processes. Check with
  `ps -eo args | grep '[a]pps/'` before starting another heavy job.
- **Slow training (~2,000 steps/s).** SB3's `SubprocVecEnv` steps one env per process in
  lockstep, and each message round trip costs ~2 ms under WSL. Fixed with
  `BatchedSubprocVecEnv` (many envs per worker process).
- **GPU.** torch 2.14.1+cu130 works in WSL on this machine. With 256 batched envs the updates
  are ~2× faster on the GPU than the CPU, despite SB3's warning. More torch CPU threads (12 vs
  4) made CPU updates slower.
- **Memory budget.** WSL gets 9.3 GB; VS Code and the rest use ~3 GB. [**Later,
  2026-11-23:** raised to 13.9 GB (v12 entry); two 8 × 32 runs then fit with ~1–2 GB to
  spare.] One 16×16 run ≈ 2.7 GB;
  two 8×16 runs side by side leave ~3 GB free. Don't run the 8-worker benchmark alongside
  training.
- **Ctrl-C mid-step broke saving (v2b).** Stopping a run while it waited for workers' step
  replies left those replies unread; the save's `get_attr` then read a stale step result
  (`StopIteration`). model.zip and vecnorm.pkl were already written, so v2b's config.json and
  export were recreated by hand. Fixed: `BatchedSubprocVecEnv` discards pending step replies
  before any other command (regression test added).
- **Jitter metric caveat.** `env/action_change` includes exploration noise (see top). The clean
  measure is `flips_per_s` (direction reversals of `q_cmd` per joint per second, last second of
  each episode, deterministic policy), in the reach benchmark and in the periodic eval.
- **Periodic eval (from v3 on).** `EvalLogger` evaluates the deterministic policy every 2M
  steps: 50 benchmark problems from home at full speed (`eval/reached_pct`, `held_pct`,
  `median_final_mm`, `flips_per_s`), plus one lap each of the level square and the overhead
  circle (`eval/*_rms_mm`, and pictures in TensorBoard's Images tab).

- **Stopping a run: signal only the main process** (2026-11-23). `ps | grep "apps/train.py
  ... --name v5a"` also matches the env worker processes: forked workers keep the parent's
  command line. Sending SIGINT to all of them killed the workers, so the save's `get_attr`
  failed (EOFError): `model.zip` and `vecnorm.pkl` were written, `config.json` and the
  `policies/` export were not. Pick the process whose parent is `uv`, or signal only the
  lowest PID.
- **Near-target sampler hung a worker** (2026-11-23). `sample_near_target` re-drew nudges
  until the pose was valid, with no limit. When the arm itself was somewhere invalid (pressed
  into the floor under random early actions), no small nudge could ever pass, so one worker
  spun at 100% CPU forever and the whole run waited on it: 55 min lost, 0 steps logged.
  Symptom: no TensorBoard scalars, one worker at 100% and the rest idle. Fix: at most
  `MAX_NEAR_TRIES` (50), then fall back to an ordinary target; regression test plus a
  27k-step random-action stress test. Lesson: any rejection-sampling loop needs a cap.
- **Same seed = same run.** Physics and sampling are deterministic per seed, so relaunching a
  setup from scratch with the same seed replays it exactly. To extend a run, `--resume` it;
  to get an independent repeat, change `--seed`.
- **Don't run the test suite next to two training runs** (2026-11-23, 04:50). Two 8 × 16 runs
  leave ~1–1.5 GB free; `pytest` builds its own envs and models (~1 GB) and pushed WSL to
  17 MB available. The kernel OOM killer SIGKILLed v7a's main process at ~53M before the
  watchdog (5 s poll) could stop it gracefully: no model.zip, 8 orphaned workers. Run tests
  only with ≤ 1 training run active.
- **Policy tools burned ~7 cores (2026-11-23).** numpy's OpenBLAS keeps one worker thread per
  core, and idle workers spin rather than sleep. A policy stepping at 30 Hz never lets them
  sleep: the playground with one policy arm ran at ~500–700% CPU (measured 706% vs 3% with
  `OPENBLAS_NUM_THREADS=1`), stealing CPU from training runs alongside. `apps/train.py` and
  `apps/eval_reach.py` already set it; now `import so101ik` sets it (if unset), and
  `so101play` / `apps/trace.py` import `so101ik` before numpy so it takes effect.
