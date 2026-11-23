# Training log

A running record of every policy training run: why it was run, what changed, what happened,
and what we learned. Newest runs at the bottom. Update an entry **before** launching a run
(goal, changes, config) and **after** it finishes (results, observations, problems, next).

How to read the numbers (full graph-by-graph guide: [tensorboard-guide.md](tensorboard-guide.md)):

- `pos_err` / `success` / `action_change` are training-time averages over the random-path
  environment (moving targets, impossible holds and travel time included). They are noisier
  and worse than true performance; compare runs with them, judge runs with the benchmark.
- `action_change` (mean |a - a_prev| per joint) is measured on the *sampled* actions, so it
  includes exploration noise (σ). It only reflects real jitter once σ is small.
- `ep_rew` is only comparable between runs with the same reward version.
- Benchmark = `apps/eval_reach.py`: 500 fixed problems, 8 s each; "reached" = within
  5 mm / 5° at any tick, "held" = for the whole last second. Reference (tuned DLS, home start,
  full speed): 87% reached / 86% held.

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
- **Results:** (pending)
- **Observations:** (pending)
- **Caveat:** changes three reward terms at once; if it works, ablate (especially the
  action-rate penalty, which the user is lukewarm on).
- **Results (stopped at ~31M):** pos_err ~85–92 mm, success ~0.2%; σ 1.0 → 0.08; still
  thrashing: `action_change` 0.49 against ~0.09 from noise alone. Same small-σ stall as v2a
  (KL 0.11, clip fraction 0.52). Stopped early: stalled, and its question was answered.
- **Observations:** the reward change alone (fine terms + action-rate penalty) does **not**
  stop the thrashing. Consistent with the hypothesis that the policy can't *perceive* small
  errors (normalized 3 mm ≈ 0.03), so incentives alone can't help.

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
  clip 0.24: **target_kl prevented the small-σ stall.**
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
  mitigations if needed: divide by the actual elapsed time, or train with timing noise.)

## v4a: second (8 cm) scale in reward and observation

- **Date:** 2026-11-22. **Status:** running.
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
- **Results:** (pending)

## v4b: as v4a + louder, distance-gated action-rate penalty

- **Date:** 2026-11-22. **Status:** running.
- **Goal:** does an anti-oscillation penalty that only applies near the target stop the
  thrashing, without slowing far-away reaching?
- **Changes vs v4a:** reward `v3_smooth`: action-rate cost 0 → 0.1 (a typical thrash then
  costs ~0.3/tick, comparable to the distance terms instead of ~10× quieter), multiplied by
  1 − tanh(distance / 8 cm) (full at the target, ~0.02 at 20 cm).
- **Config:** as v4a.
- **Results:** (pending)

## Candidate ideas (not scheduled)

- **Log-magnitude error input** (user idea, 2026-11-22): instead of (or alongside) the fine
  tanh channel, feed the error vector scaled by log(1 + |e| / 1 mm) / |e|. That gives equal
  input resolution per decade (1–10 mm as much as 1–10 cm), and it compresses the vector's
  *length* while keeping its direction. Per-axis squashing (tanh or log of each component)
  distorts direction far away: (20 cm, 1 cm) → tanh → (1.0, 0.76). That's harmless in v3
  only because the raw error is also fed in. Try only if v3a doesn't fix the thrashing;
  decided to keep the PolicyIK setup for now.

---

## Infrastructure notes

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
- **Memory budget.** WSL gets 9.3 GB; VS Code and the rest use ~3 GB. One 16×16 run ≈ 2.7 GB;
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
