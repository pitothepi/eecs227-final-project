"""A PPO actor whose output is exactly zero when the pose error is zero.

**Why.** Every plain-MLP policy (v1–v10) parked 2–5 cm from the target: its output at zero
error wasn't zero. Write a step as dq = b(pose) + K e. DLS has b = 0 by construction; a plain
network doesn't, and the arm settles where the pull toward the target cancels the bias
(K e = -b). See "Diagnosis" under v10 in docs/training-log.md.

**The fix.** The actor's mean becomes

    mean = action_net(L(x)) - action_net(L(x0))

where L is the actor MLP, x the normalized observation, and x0 the same observation with every
pose-error entry (``obs.error_indices``) set to its "zero error" value. The output layer's bias
cancels, so at zero error the mean is exactly 0 at every pose; close to it, the mean is about
(d mean / d e) e, a learned pose-dependent gain. Holding still is the right answer at zero error
because dq is added to q_cmd, which already integrates.

**The pieces.**

* ``ZeroBiasExtractor``: SB3's actor/critic MLPs, but the actor returns [L(x), L(x0)] side by
  side, so the policy can take the difference after ``action_net``.
* ``ZeroBiasPolicy``: builds that extractor and takes the difference. gSDE's noise still uses
  L(x) as its features, so the policy keeps exploring at the target.
* ``ZeroErrorSync``: "zero error" after normalization is (0 - mean) / std, which changes as
  VecNormalize's statistics update. This callback copies it into the policy at the start of
  every rollout (the statistics don't change during the update that follows).

The numpy runtime (``controllers.PolicyController``) does the same subtraction, zeroing the
raw error entries before normalizing. Sim/training side only (needs torch and SB3).

Read next: ``training.make_model`` (``zero_bias=True``) and ``controllers.PolicyController``.
"""

import numpy as np
import torch as th
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.distributions import Distribution, StateDependentNoiseDistribution
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor
from stable_baselines3.common.vec_env import VecNormalize


class ZeroBiasExtractor(MlpExtractor):
    """SB3's MLP extractor, except the actor also runs on the zero-error copy of its input.

    ``forward_actor`` returns the two actor latents side by side, shape (batch, 2 * 256). The
    critic is unchanged. ``latent_dim_pi`` stays the size of *one* latent (256): that's what
    the output layer and gSDE see once ``ZeroBiasPolicy`` splits them apart.

    Attributes:
        error_mask: True at the observation's pose-error entries, shape (obs_dim,), bool.
        zero_error_obs: Their normalized "zero error" values, shape (obs_dim,) (only the masked
            entries are used). Kept current by ``ZeroErrorSync``.
    """

    def __init__(self, feature_dim: int, net_arch, activation_fn, device, error_idx: list[int]):
        """Build the actor and critic MLPs and the zero-error buffers.

        Args:
            feature_dim: Observation size (the features are the flattened observation).
            net_arch: Hidden layer sizes, as for SB3's MlpExtractor.
            activation_fn: Hidden-layer activation class (tanh).
            device: Torch device.
            error_idx: Indices of the pose-error entries (``obs.error_indices``).
        """
        super().__init__(feature_dim, net_arch=net_arch, activation_fn=activation_fn,
                         device=device)

        mask = th.zeros(feature_dim, dtype=th.bool)
        mask[list(error_idx)] = True

        # Buffers, not parameters: saved and moved to the GPU with the network, never trained.
        self.register_buffer("error_mask", mask.to(device))
        self.register_buffer("zero_error_obs", th.zeros(feature_dim, device=device))


    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        """Actor latents for the observation and for its zero-error copy.

        Args:
            features: Normalized observations, shape (batch, obs_dim).

        Returns:
            ``[L(x), L(x0)]`` concatenated, shape (batch, 2 * latent_dim_pi).
        """
        at_zero_error = th.where(self.error_mask, self.zero_error_obs, features)

        latent = self.policy_net(features)
        latent_at_zero_error = self.policy_net(at_zero_error)

        return th.cat([latent, latent_at_zero_error], dim=-1)


class ZeroBiasPolicy(ActorCriticPolicy):
    """PPO actor-critic whose action mean is exactly 0 at zero pose error (see module docstring).

    Use it through ``training.make_model(..., zero_bias=True)``, which passes ``error_idx``.
    """

    def __init__(self, *args, error_idx: list[int], **kwargs):
        """Same arguments as SB3's ActorCriticPolicy, plus where the error entries are.

        Args:
            *args: Passed to ActorCriticPolicy (observation space, action space, lr schedule).
            error_idx: Indices of the pose-error entries in the observation.
            **kwargs: Passed to ActorCriticPolicy (net_arch, use_sde, log_std_init, ...).
        """
        # Must be set before super().__init__, which builds the networks.
        self.error_idx = [int(i) for i in error_idx]
        super().__init__(*args, **kwargs)


    def _build_mlp_extractor(self) -> None:
        """Use the zero-bias extractor instead of SB3's plain one."""
        self.mlp_extractor = ZeroBiasExtractor(
            self.features_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
            error_idx=self.error_idx,
        )


    def _get_action_dist_from_latent(self, latent_pi: th.Tensor) -> Distribution:
        """Action distribution with mean = out(L(x)) - out(L(x0)).

        Args:
            latent_pi: The two actor latents side by side, shape (batch, 2 * latent_dim_pi).

        Returns:
            The Gaussian (plain or gSDE) over raw actions.
        """
        latent, latent_at_zero_error = th.chunk(latent_pi, 2, dim=-1)

        # The output layer's bias appears in both terms and cancels.
        mean = self.action_net(latent) - self.action_net(latent_at_zero_error)

        if isinstance(self.action_dist, StateDependentNoiseDistribution):
            # gSDE noise = theta @ L(x): explores even at zero error.
            return self.action_dist.proba_distribution(mean, self.log_std, latent)

        return self.action_dist.proba_distribution(mean, self.log_std)


    def _get_constructor_parameters(self) -> dict:
        """Include error_idx, so a saved model (model.zip) rebuilds the same policy."""
        data = super()._get_constructor_parameters()
        data["error_idx"] = self.error_idx

        return data


def normalized_zero(venv: VecNormalize) -> np.ndarray:
    """What a raw value of 0 becomes after VecNormalize: clip((0 - mean) / sqrt(var + eps)).

    Args:
        venv: The normalizing training environment.

    Returns:
        Shape (obs_dim,), float32: the normalized zero of every observation entry.
    """
    zeros = np.zeros(venv.observation_space.shape, dtype=np.float32)

    return venv.normalize_obs(zeros).astype(np.float32)


def sync_zero_error(model, venv: VecNormalize) -> None:
    """Copy the current normalized zero into a zero-bias policy (does nothing for other policies).

    Args:
        model: The PPO model.
        venv: Its VecNormalize environment.
    """
    extractor = model.policy.mlp_extractor

    if not isinstance(extractor, ZeroBiasExtractor):
        return

    zero = th.as_tensor(normalized_zero(venv), device=extractor.zero_error_obs.device)
    extractor.zero_error_obs.copy_(zero)


class ZeroErrorSync(BaseCallback):
    """Keep a zero-bias policy's "zero error" input in step with VecNormalize's statistics.

    Runs at the start of training and of every rollout. The statistics then stay fixed through
    the PPO update that follows, so the log-probabilities recorded while collecting and those
    recomputed while updating use the same zero. Harmless with a plain policy.
    """

    def _on_training_start(self) -> None:
        """Sync once before the first rollout."""
        sync_zero_error(self.model, self.model.get_env())


    def _on_rollout_start(self) -> None:
        """Sync before collecting each rollout."""
        sync_zero_error(self.model, self.model.get_env())


    def _on_step(self) -> bool:
        """Nothing to do per step; keep training."""
        return True
