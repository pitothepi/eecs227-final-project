# Zero-bias policy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A PPO actor whose mean is exactly 0 at zero pose error (mean = net(x) − net(x₀)), trainable with `--zero-bias` and runnable by the numpy `PolicyController`.

**Architecture:** SB3 `ActorCriticPolicy` subclass with an `MlpExtractor` subclass whose actor latent is [L(x), L(x₀)]; the policy takes the difference after `action_net`; a callback refreshes the normalized "zero error" values from VecNormalize each rollout. The numpy runtime zeroes the raw error entries and runs the net twice.

**Tech Stack:** Python 3.12, Stable-Baselines3 2.9.2, torch, numpy, pytest.

**Spec:** `docs/superpowers/specs/2026-11-23-zero-bias-policy-design.md`

## Global Constraints

- Runtime modules (`obs`, `controllers`) stay numpy-only; torch code lives in the new `so101ik/zero_bias.py`.
- Old exports and saved runs load and behave exactly as before (`zero_bias` defaults to False).
- CLAUDE.md style (docstrings with shapes/units, two blank lines between methods, test docstrings).

## Review Focus

1. Resuming a zero-bias run: `PPO.load` must rebuild a `ZeroBiasPolicy` with its buffers (test in Task 2).
2. Error indices for every layout, including `fine_vel` (velocity is not an error entry) (Task 1).
3. Exploration at zero error still non-zero with gSDE (Task 2).
4. Numpy vs SB3 parity for a zero-bias squashed export (Task 3).
5. A zero-bias run with `--sde` off (plain Gaussian) still works (Task 2).

---

### Task 1: `obs.error_indices`

**Files:** Modify `so101ik/obs.py`; Test `tests/test_obs.py`

**Produces:** `error_indices(layout: str) -> np.ndarray` (int array): base `10..14`; fine `10..14, 23..27`; fine_vel `10..14, 23..27`; multi `10..14, 23..32`.

- [ ] Tests: `test_error_indices_pick_the_error_entries` (exact index lists per layout); `test_error_entries_are_zero_at_the_target` (target = fk(q) with weights 1 → those entries are 0, and setting `q` elsewhere makes them non-zero).
- [ ] Implement, run `uv run pytest tests/test_obs.py -q`, commit.

### Task 2: `ZeroBiasPolicy`, training wiring

**Files:** Create `so101ik/zero_bias.py`; Modify `so101ik/training.py`, `apps/train.py`; Test `tests/test_zero_bias.py`, `tests/test_training.py`

**Produces:** `ZeroBiasExtractor(feature_dim, net_arch, activation_fn, device, error_idx)` with buffers `error_mask`, `zero_error_obs`; `ZeroBiasPolicy(..., error_idx: list[int])`; `normalized_zero(venv) -> np.ndarray` (clip(−mean/√(var+ε))); `ZeroErrorSync(BaseCallback)` (refresh at training start and each rollout start; no-op for other policies); `make_model(..., zero_bias=False)`; config key `"zero_bias"`; `train.py --zero-bias` (callback always added).

- [ ] Tests (`tests/test_zero_bias.py`, tiny 1-env venv, `multi`, squash, gSDE, a few hundred steps of learning so weights aren't trivial):
  - `test_mean_is_exactly_zero_at_zero_error`: obs whose error entries equal `normalized_zero(venv)` → deterministic action == 0 (atol 1e-6); a random obs → not 0.
  - `test_exploration_survives_at_zero_error`: sampled (non-deterministic) actions at zero error are not all 0.
  - `test_sync_sets_the_normalized_zero`: after a `learn` call, `zero_error_obs` equals `normalized_zero(venv)` at the error indices as of the last rollout start (compare after calling the callback's refresh).
  - `test_zero_bias_without_sde`: `make_model(zero_bias=True, sde=False)` learns 256 steps and is zero at zero error.
  - `test_training.py::test_saved_run_remembers_zero_bias`: save/resume → config has `zero_bias: true`, resumed policy is a `ZeroBiasPolicy`, still zero at zero error.
- [ ] Implement, run the two test files, commit.

### Task 3: numpy runtime

**Files:** Modify `so101ik/training.py` (`export_policy`), `so101ik/controllers.py` (`PolicyController`); Test `tests/test_policy_export.py`

**Produces:** npz keys `zero_bias` (bool) and `error_idx` (int array); `PolicyController.zero_bias`, `.error_idx`.

- [ ] Tests: `test_numpy_zero_bias_matches_sb3` (as `test_numpy_policy_matches_sb3_with_squash`, zero-bias fixture); `test_zero_bias_policy_holds_still_at_the_target` (step with target = fk(q) → dq == 0 exactly, whatever prev_action and q_cmd − q); old exports still load with `zero_bias` False.
- [ ] Implement, run `uv run pytest tests/test_policy_export.py -q`, then the full suite (memory check), commit.
