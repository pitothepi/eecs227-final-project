"""PPO with a learning rate that adapts to how far each update moves the policy (RSL-RL's scheme).

**Why.** Our PPO used a constant rate (3e-4) and SB3's KL early stop: once the policy has moved
1.5 x target_kl away from the one that collected the rollout, the update is abandoned. As the
action noise sigma shrinks, the same parameter change moves the policy further in KL (KL grows
like (change in mean / sigma)^2), so the stop cut almost every update after ~1.2 of its 10
passes: ~5-7 gradient steps per 32,768-sample rollout (see v13's "Correction" in
docs/training-log.md). Most of each rollout's information was thrown away.

**The scheme** (RSL-RL's "adaptive" schedule, which PolicyIK trains with). Every pass runs.
Before each minibatch's gradient step, measure the KL between the rollout policy and the
current one, then

    KL > 2 x desired_kl     ->  rate / 1.5     (moving too fast: smaller steps)
    KL < desired_kl / 2     ->  rate x 1.5     (barely moving: bigger steps)
    otherwise               ->  rate unchanged

and take the step at the new rate. So the rate follows sigma down instead of the stop cutting
the update short, and every sample is used for all N_EPOCHS passes. The rate carries over from
one update to the next (and is saved with the model).

**How it fits.** ``AdaptiveLRPPO`` is SB3's ``PPO`` with ``train()`` replaced: the same losses,
the same TensorBoard keys, plus ``train/learning_rate`` (at the end of each update) and
``train/learning_rate_mean`` (over its steps). ``training.make_model``
builds it with ``adaptive_lr=True`` (``apps/train.py --adaptive-lr``); ``training.resume_run``
reloads it. Sim/training side only (needs torch and SB3).

Read next: ``training.make_model``.
"""

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBufferSamples
from stable_baselines3.common.utils import explained_variance
from torch.nn import functional as F

#: The KL (rollout policy -> current policy, nats, mean over a minibatch) the rate steers
#: toward. RSL-RL's default. Larger = bigger updates (faster, less stable); smaller = gentler.
DESIRED_KL = 0.01

#: Factor the rate is multiplied or divided by when the KL leaves [DESIRED_KL / 2,
#: 2 x DESIRED_KL]. Larger = reacts faster but swings more. RSL-RL's value.
LR_FACTOR = 1.5

#: Lowest and highest rate allowed. RSL-RL's values. The floor keeps a run from freezing if the
#: KL spikes; the ceiling keeps a quiet stretch from winding the rate up without limit.
MIN_LR = 1e-5
MAX_LR = 1e-2

#: Passes over each rollout. RSL-RL's default (with 4 minibatches, as our 32,768 / 8,192 gives):
#: 20 gradient steps per update. More = more learning per sample, but more risk of fitting one
#: rollout's noise.
N_EPOCHS = 5


def adapt_lr(lr: float, kl: float, desired_kl: float) -> float:
    """The new learning rate after measuring one minibatch's KL.

    Args:
        lr: Current learning rate.
        kl: Mean KL from the rollout policy to the current policy on this minibatch, nats.
        desired_kl: The KL to steer toward, nats.

    Returns:
        The rate to use for this minibatch's step, within [MIN_LR, MAX_LR].
    """
    if kl > 2.0 * desired_kl:
        lr = lr / LR_FACTOR
    elif kl < desired_kl / 2.0:
        lr = lr * LR_FACTOR

    return min(max(lr, MIN_LR), MAX_LR)



class AdaptiveLRPPO(PPO):
    """SB3's PPO with a KL-adaptive learning rate and no early stop (see the module docstring).

    Supports what this project uses: continuous actions, no value-function clipping.

    Attributes:
        desired_kl: KL target, nats (DESIRED_KL unless changed).
        adaptive_lr: The current learning rate; starts at ``learning_rate`` (3e-4).
    """


    def __init__(self, *args, desired_kl: float = DESIRED_KL, **kwargs):
        """Create the learner; arguments as SB3's PPO, plus the KL target.

        Args:
            *args: Passed to PPO (policy, env).
            desired_kl: KL target, nats.
            **kwargs: Passed to PPO. ``learning_rate`` must be a number (the starting rate),
                and ``target_kl`` should be None (this replaces the early stop).

        Raises:
            ValueError: If value-function clipping (``clip_range_vf``) is requested.
        """
        super().__init__(*args, **kwargs)

        if self.clip_range_vf is not None:
            raise ValueError("AdaptiveLRPPO doesn't support clip_range_vf")

        self.desired_kl = desired_kl
        self.adaptive_lr = float(self.learning_rate)


    def train(self) -> None:
        """One PPO update on the current rollout: N passes, rate adapted every minibatch."""
        self.policy.set_training_mode(True)
        clip_range = self.clip_range(self._current_progress_remaining)
        stats = {
            "pg": [],
            "value": [],
            "entropy": [],
            "clip": [],
            "kl": [],
            "lr": [],
            "loss": 0.0,
        }

        # The very first minibatch has KL 0 (the policy hasn't moved yet), which says nothing
        # about the rate, so the rate is only adapted from the second one on.
        first = True

        for _ in range(self.n_epochs):
            stats["kl"] = []  # as SB3: the logged KL is the last pass's mean

            for batch in self.rollout_buffer.get(self.batch_size):
                self._minibatch_step(batch, clip_range, stats, adapt=not first)
                first = False

            self._n_updates += 1

        self._log_update(stats, clip_range)


    def _minibatch_step(self, batch: RolloutBufferSamples, clip_range: float, stats: dict,
                        adapt: bool) -> None:
        """Compute PPO's loss on one minibatch, adapt the rate from its KL, and take a step.

        Args:
            batch: One minibatch of the rollout.
            clip_range: PPO's clip epsilon for this update.
            stats: Lists of per-minibatch numbers for the logs (appended to).
            adapt: Whether to adapt the rate from this minibatch's KL.
        """
        values, log_prob, entropy = self.policy.evaluate_actions(batch.observations, batch.actions)
        values = values.flatten()

        # Advantage normalization, as SB3 (mean 0, std 1 within the minibatch).
        advantages = batch.advantages
        if self.normalize_advantage and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # PPO's clipped surrogate: the probability ratio new/old, kept within 1 +/- clip_range.
        ratio = th.exp(log_prob - batch.old_log_prob)
        clipped_ratio = th.clamp(ratio, 1 - clip_range, 1 + clip_range)
        policy_loss = -th.min(advantages * ratio, advantages * clipped_ratio).mean()

        value_loss = F.mse_loss(batch.returns, values)
        entropy_loss = -th.mean(entropy) if entropy is not None else -th.mean(-log_prob)
        loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

        # KL(rollout policy -> current), estimated from the sampled actions (Schulman's k3,
        # as SB3 logs it): mean of (r - 1) - log r, where r is the probability ratio.
        with th.no_grad():
            log_ratio = log_prob - batch.old_log_prob
            kl = float(th.mean(th.exp(log_ratio) - 1 - log_ratio).cpu())

        if adapt:
            self.adaptive_lr = adapt_lr(self.adaptive_lr, kl, self.desired_kl)

        for group in self.policy.optimizer.param_groups:
            group["lr"] = self.adaptive_lr

        self.policy.optimizer.zero_grad()
        loss.backward()
        th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.policy.optimizer.step()

        stats["pg"].append(policy_loss.item())
        stats["value"].append(value_loss.item())
        stats["entropy"].append(entropy_loss.item())
        stats["clip"].append(th.mean((th.abs(ratio - 1) > clip_range).float()).item())
        stats["kl"].append(kl)
        stats["lr"].append(self.adaptive_lr)
        stats["loss"] = loss.item()


    def _log_update(self, stats: dict, clip_range: float) -> None:
        """Write the update's numbers to TensorBoard, under SB3's keys plus the rate.

        Args:
            stats: What ``_minibatch_step`` collected.
            clip_range: PPO's clip epsilon for this update.
        """
        buffer = self.rollout_buffer
        explained_var = explained_variance(buffer.values.flatten(), buffer.returns.flatten())

        self.logger.record("train/entropy_loss", np.mean(stats["entropy"]))
        self.logger.record("train/policy_gradient_loss", np.mean(stats["pg"]))
        self.logger.record("train/value_loss", np.mean(stats["value"]))
        self.logger.record("train/approx_kl", np.mean(stats["kl"]))
        self.logger.record("train/clip_fraction", np.mean(stats["clip"]))
        self.logger.record("train/loss", stats["loss"])
        self.logger.record("train/explained_variance", explained_var)
        # The rate at the end of the update, and its mean over the update's steps. They differ a
        # lot: the KL is measured from the rollout policy, so it grows through an update and
        # the rate typically climbs early in an update and falls back late.
        self.logger.record("train/learning_rate", self.adaptive_lr)
        self.logger.record("train/learning_rate_mean", np.mean(stats["lr"]))
        self.logger.record("train/clip_range", clip_range)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")

        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())
