# Zero-bias policy: zero error gives exactly zero output — design note

## Why

Every policy so far (v1–v10, v7a_rerun) parks 2–5 cm from the target and never holds it.
Probing showed why: the network's output at zero pose error isn't zero. Write a step as
Δq = b(pose, …) + K·e. DLS has b = 0 by construction; the network has nothing forcing it, so the
arm settles where the error-driven pull cancels the bias (K·e = −b). Near the target the output
is a small difference of two terms whose sign flips easily, which is also the jitter. Reward,
input and action-curve changes (v2–v10) didn't move the parking distance. The user is
sceptical this will work but agreed it's a good experiment (2026-11-23).

## What

The actor's mean becomes

    mean = action_net(L(x)) − action_net(L(x₀))

where L is the actor MLP (2×256 tanh), x is the normalized observation, and x₀ is x with every
pose-error entry replaced by the value it has when the error is exactly zero. The output bias
of `action_net` cancels. So at zero error the mean is exactly 0 at every pose, whatever the
weights; near zero it is ≈ (∂mean/∂e)·e, a learned, pose-dependent gain. Holding still at zero
error is the right answer because Δq is added to `q_cmd`, which already integrates (gravity sag
becomes a steady `q_cmd − q` offset, not a need for output).

- **Error entries** (`obs.error_indices(layout)`): the raw pose error (indices 10–14) and its
  tanh views (`fine`: 23–27; `multi`: 23–32). Not `q_cmd − q`, `prev_action`, joints, weights,
  speed or velocity.
- **"Zero error" after normalization:** VecNormalize maps raw 0 to clip(−mean / √(var + ε)).
  The policy holds this as a non-trained buffer, refreshed from the VecNormalize statistics at
  the start of every rollout by a callback (stats are fixed during the update, so log-probs
  stay consistent). At deployment the numpy controller zeroes the raw error entries and
  normalizes, which is the same thing computed exactly.
- **Exploration (gSDE)** still uses L(x) as its noise features, not the difference, so the
  policy still explores at and near the target.
- **Tracking moving targets** now needs some lag (no error, no motion), exactly like DLS. Fair
  for the comparison.

## How

- `so101ik/obs.py`: `error_indices(layout) -> np.ndarray` (runtime, numpy).
- New `so101ik/zero_bias.py` (training side, torch): `ZeroBiasExtractor` (subclass of SB3's
  `MlpExtractor`; actor latent = [L(x), L(x₀)] concatenated), `ZeroBiasPolicy` (subclass of
  `ActorCriticPolicy`; builds that extractor and overrides `_get_action_dist_from_latent` to
  take the difference), `ZeroErrorSync` callback.
- `training.py`: `make_model(..., zero_bias=False)`; `save_run`/config and `export_policy`
  record `zero_bias` and the error indices.
- `controllers.PolicyController`: if the export says `zero_bias`, mean = net(x) − net(x₀).
  Older exports unchanged.
- `apps/train.py`: `--zero-bias`.
- `CLAUDE.md` rule relaxed to allow inheritance where it makes sense (user, 2026-11-23).

## Approaches considered

- **Subtract the zero-error output (chosen):** exact zero at zero error, everything else
  (reward, inputs, PPO, comparison with DLS) unchanged.
- **Network outputs a gain matrix multiplied by the error:** also zero at zero error, but a
  bigger change, and it must learn very large gains near singular poses (overhead circle).
- **Scale the output by the error size:** adds an attractor at the target but keeps the old
  equilibrium; not a real fix.
- **Residual RL on top of DLS:** would work best but stops being an RL-vs-IK comparison.

## First run

v11 = v7a's exact config (`--obs multi --reward v3_smooth --sde --squash --near
--action-mode absolute`, raw bound 3) + `--zero-bias`, 80M steps. One variable changed vs
v7a_rerun, so the comparison is clean. Success = held % above 0, median final error well under
v7a_rerun's ~28 mm, flips/s well under ~17.

## Tests

`error_indices` picks exactly the error entries (zero when the target is the current pose);
the SB3 policy's deterministic action is exactly 0 at zero error and not otherwise; sampled
actions at zero error are not all 0 (exploration kept); the sync callback sets the buffer to
the normalized zero; numpy `PolicyController` matches SB3 (squashed) on random observations and
outputs exactly zero dq at zero error; a saved run remembers `zero_bias` and resumes as a
`ZeroBiasPolicy`; old exports still load unchanged.
