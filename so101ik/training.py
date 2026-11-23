"""PPO training setup (Stable-Baselines3) and export of the trained policy to plain numpy.

The pieces, in the order they're used:

* ``make_vec_env``: several copies of ``ReachEnv`` running in parallel processes, wrapped in
  ``VecNormalize``. VecNormalize keeps a running mean/std of every observation entry and feeds
  the network ``(obs - mean) / std``. Neural nets learn much better when inputs are roughly unit
  scale, and our inputs mix metres, radians and weights. It also rescales rewards for the same
  reason.
* ``make_model``: the PPO learner with a 2x256 MLP actor (the policy) and a separate 2x256 MLP
  critic (the value function, used only during training to judge how good a state is).
* ``SuccessLogger``: puts the env's ``success`` and ``pos_err`` into TensorBoard.
* ``export_policy``: writes the actor's weights and the normalization statistics to an .npz file
  that ``controllers.PolicyController`` runs with numpy alone (no torch on the real-arm side).

Sim/training side only (needs torch, SB3, MuJoCo).

Read next: ``apps/train.py``.
"""

from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

from so101ik.batched_vec_env import BatchedSubprocVecEnv
from so101ik.env import ReachEnv

#: Parallel environments: N_WORKERS processes, each stepping ENVS_PER_WORKER environments per
#: message (see batched_vec_env.py for why). Measured 2026-11-22 on this machine:
#:   SB3's SubprocVecEnv, 8 x 1:   ~4,000 steps/s, ~4.4 GB
#:   batched 8 x 8:                14,400 steps/s, ~1.1 GB
#:   batched 16 x 8 (chosen):      17,200 steps/s, ~1.7 GB
#:   batched 16 x 16:              20,700 steps/s, ~2.7 GB
#: More envs = faster, but each rollout gets bigger (see n_steps below) and uses more memory.
N_WORKERS = 16
ENVS_PER_WORKER = 8

#: Hidden layer sizes of both the actor and the critic.
NET_ARCH = [256, 256]

#: PPO hyperparameters. Each "rollout" collects n_steps per env (128 envs x 128 = 16,384
#: transitions), then the network trains on them for n_epochs passes in minibatches of batch_size.
#:   learning_rate: optimizer step size. Too high = unstable; too low = slow.
#:   gamma: discount. 0.99 at 30 Hz means rewards ~3 s ahead still matter.
#:   gae_lambda: bias/variance trade-off of the advantage estimate (0.95 is the usual choice).
#:   clip_range: how far one update may move the policy (PPO's "proximal" part).
#:   ent_coef: bonus for keeping the action distribution wide (exploration). 0 = none.
PPO_KWARGS = {
    "n_steps": 128,
    "batch_size": 4096,
    "n_epochs": 10,
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
}

#: Where the networks train. "auto" = the GPU if torch can see one, else the CPU. Only the
#: gradient updates benefit: the physics always runs on the CPU workers.
DEVICE = "auto"

#: Observations are clipped to +/- this many standard deviations after normalizing.
CLIP_OBS = 10.0


def make_vec_env(
    n_workers: int = N_WORKERS, envs_per_worker: int = ENVS_PER_WORKER, seed: int = 0
) -> VecNormalize:
    """Create n_workers x envs_per_worker ReachEnvs, wrapped in VecMonitor and VecNormalize.

    Args:
        n_workers: Worker processes. With 1 worker and 1 env, everything runs in this process
            (simplest, for tests).
        envs_per_worker: Environments per worker process.
        seed: Base random seed (env i gets seed + i).

    Returns:
        The normalized vectorized environment.
    """
    if n_workers == 1 and envs_per_worker == 1:
        venv = DummyVecEnv([ReachEnv])
    else:
        venv = BatchedSubprocVecEnv(ReachEnv, n_workers, envs_per_worker)
    venv.seed(seed)

    # VecMonitor records each episode's total reward and length (TensorBoard: rollout/ep_rew_mean).
    venv = VecMonitor(venv)

    return VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=CLIP_OBS)


def make_model(
    venv: VecNormalize, tensorboard_log: str | None = None, device: str = DEVICE, **overrides
) -> PPO:
    """Create the PPO learner.

    Args:
        venv: The (normalized) training environment.
        tensorboard_log: Folder for TensorBoard logs, or None.
        device: Where the networks live and train: "cuda", "cpu", or "auto" (GPU if available).
        **overrides: Replace any of PPO_KWARGS (e.g. n_steps=512 for a quick test).

    Returns:
        An untrained PPO model.
    """
    kwargs = {**PPO_KWARGS, **overrides}
    return PPO(
        "MlpPolicy",
        venv,
        policy_kwargs={"net_arch": {"pi": NET_ARCH, "vf": NET_ARCH}},
        tensorboard_log=tensorboard_log,
        device=device,
        verbose=0,
        **kwargs,
    )


class SuccessLogger(BaseCallback):
    """Log the env's ``success`` rate and mean ``pos_err`` (mm) to TensorBoard each rollout."""

    def _on_rollout_start(self) -> None:
        self._success, self._pos_err = [], []


    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            self._success.append(info["success"])
            self._pos_err.append(info["pos_err"])

        return True


    def _on_rollout_end(self) -> None:
        self.logger.record("env/success_rate", float(np.mean(self._success)))
        self.logger.record("env/pos_err_mm", 1000 * float(np.mean(self._pos_err)))


def export_policy(model: PPO, venv: VecNormalize, path: Path) -> None:
    """Save the actor network and observation normalization as plain numpy arrays.

    The actor is ``tanh(W0 x + b0) -> tanh(W1 . + b1) -> W2 . + b2`` (the action mean; at
    deployment we use the mean, not a random sample).

    Args:
        model: The trained PPO model.
        venv: Its VecNormalize wrapper (holds the observation mean/variance).
        path: Output .npz path.
    """
    layers = [m for m in model.policy.mlp_extractor.policy_net if hasattr(m, "weight")]
    layers.append(model.policy.action_net)
    arrays = {}

    for i, layer in enumerate(layers):
        arrays[f"W{i}"] = layer.weight.detach().cpu().numpy()
        arrays[f"b{i}"] = layer.bias.detach().cpu().numpy()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        obs_mean=venv.obs_rms.mean,
        obs_var=venv.obs_rms.var,
        epsilon=np.array(venv.epsilon),
        clip_obs=np.array(venv.clip_obs),
        n_layers=np.array(len(layers)),
        **arrays,
    )
