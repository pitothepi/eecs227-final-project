"""An actor-critic where some observation entries reach the critic only (here: the streak).

**Why.** The ``v3_hold_streak`` reward pays a bonus that grows with how long the hand has stayed
inside tolerance. The critic predicts future reward, so it has to know that count; without it,
the bonus would look like noise. The actor doesn't need it: the right action at tick 3 and at
tick 25 of a hold is the same (stay put). Keeping it from the actor means the deployed policy
reads exactly the observation it always did (``obs.policy_obs``), so the exported file, the
real-arm loop and the playground don't change. Giving the critic extra, "privileged" inputs is
a standard trick (asymmetric actor-critic).

**The pieces.**

* ``CriticOnlyExtractor``: SB3's actor and critic MLPs, except the actor's first layer takes
  only the actor's entries. Which entries those are comes from the env's named list of
  critic-only entries (``env.critic_only_features``, e.g. ``{"streak": 38}`` for the
  multi_w_fine layout), not from position: the actor drops exactly the named entries, and
  ``describe()`` says which.
* ``CriticOnlyPolicy``: SB3's policy with that extractor.
* ``widen_to_critic_only``: start a run that has critic-only entries from a saved run that
  didn't (e.g. fine-tune v31 with the streak reward): the actor carries over unchanged, the
  critic gets a new input that starts with zero weight.

Read next: ``env.critic_only_features`` and ``training.export_policy`` (leaves them out).
"""

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor
from stable_baselines3.common.vec_env import VecNormalize
from torch import nn

#: Starting normalization statistics for a new critic-only entry when widening a run: the
#: streak fraction is in [0, 1] and mostly 0 or 1. Only a starting point: VecNormalize keeps
#: updating it, slowly at first because the old run's sample count carries over.
NEW_ENTRY_MEAN = 0.3
NEW_ENTRY_VAR = 0.2


def actor_indices(obs_size: int, critic_only: dict[str, int]) -> list[int]:
    """The observation entries the actor reads: all but the named critic-only ones.

    Args:
        obs_size: Size of the env's observation.
        critic_only: Name -> index of each critic-only entry (env.critic_only_features).

    Returns:
        Indices, ascending.
    """
    hidden = set(critic_only.values())

    return [i for i in range(obs_size) if i not in hidden]


class CriticOnlyExtractor(MlpExtractor):
    """SB3's MLP extractor, with the named critic-only entries left out of the actor's input.

    The critic's MLP reads the whole observation. The actor's MLP reads ``actor_idx`` (every
    entry except those in ``critic_only``), so its first layer has len(actor_idx) inputs and
    nothing it computes can depend on a critic-only entry.

    Attributes:
        critic_only: Name -> index of each entry kept from the actor, e.g. {"streak": 38}.
        actor_idx: The entries the actor reads, shape (len(actor_idx),), long (a buffer).
    """

    def __init__(self, feature_dim: int, net_arch, activation_fn, device,
                 critic_only: dict[str, int]):
        """Build the critic on the whole observation and the actor on the rest.

        Args:
            feature_dim: Observation size (the features are the flattened observation).
            net_arch: Hidden layer sizes, as for SB3's MlpExtractor ({"pi": [...], "vf": [...]}).
            activation_fn: Hidden-layer activation class (tanh).
            device: Torch device.
            critic_only: Name -> index of each critic-only entry (env.critic_only_features).
        """
        super().__init__(feature_dim, net_arch=net_arch, activation_fn=activation_fn,
                         device=device)
        self.critic_only = dict(critic_only)
        actor_idx = actor_indices(feature_dim, self.critic_only)

        # Replace SB3's actor MLP with the same layers on the smaller input.
        layers: list[nn.Module] = []
        last = len(actor_idx)
        for size in net_arch["pi"]:
            layers.append(nn.Linear(last, size))
            layers.append(activation_fn())
            last = size
        self.policy_net = nn.Sequential(*layers).to(device)

        # A buffer, not a parameter: saved and moved to the GPU with the network, never trained.
        self.register_buffer("actor_idx", th.tensor(actor_idx, dtype=th.long, device=device))


    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        """The actor's latent, from the observation without its critic-only entries.

        Args:
            features: Normalized observations, shape (batch, obs_dim).

        Returns:
            Latent, shape (batch, latent_dim_pi).
        """
        return self.policy_net(features.index_select(-1, self.actor_idx))


    def describe(self) -> str:
        """Say what the actor can't see, e.g. "actor ignores: streak (entry 38 of 39)"."""
        total = len(self.actor_idx) + len(self.critic_only)
        hidden = ", ".join(f"{name} (entry {i} of {total})" for name, i in self.critic_only.items())

        return f"actor ignores: {hidden}"



class CriticOnlyPolicy(ActorCriticPolicy):
    """PPO actor-critic whose actor never sees the critic-only entries (see module docstring).

    Use it through ``training.make_model``, which passes the env's ``critic_only``.
    """

    def __init__(self, *args, critic_only: dict[str, int], **kwargs):
        """Same arguments as SB3's ActorCriticPolicy, plus the critic-only entries.

        Args:
            *args: Passed to ActorCriticPolicy (observation space, action space, lr schedule).
            critic_only: Name -> index of each critic-only entry (env.critic_only_features).
            **kwargs: Passed to ActorCriticPolicy (net_arch, use_sde, log_std_init, ...).
        """
        # Must be set before super().__init__, which builds the networks.
        self.critic_only = {str(name): int(i) for name, i in critic_only.items()}
        super().__init__(*args, **kwargs)


    def _build_mlp_extractor(self) -> None:
        """Use the critic-only extractor instead of SB3's plain one."""
        self.mlp_extractor = CriticOnlyExtractor(
            self.features_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
            critic_only=self.critic_only,
        )


    def _get_constructor_parameters(self) -> dict:
        """Include critic_only, so a saved model (model.zip) rebuilds the same policy."""
        data = super()._get_constructor_parameters()
        data["critic_only"] = self.critic_only

        return data



def widen_to_critic_only(old: PPO, old_venv: VecNormalize, new: PPO,
                         new_venv: VecNormalize) -> None:
    """Copy a saved run into a new model whose observation adds critic-only entries.

    The actor (its MLP, output layer and exploration noise) is copied unchanged: its input is
    the old observation. The critic's first layer gets a zero-weight column per new entry, so
    it starts out predicting exactly what it did, and learns to use the new input. The
    observation statistics carry over, with NEW_ENTRY_MEAN / NEW_ENTRY_VAR for the new entries.
    The step count and an adaptive learning rate carry over too; Adam's state starts fresh.

    Args:
        old: The saved run's model (its observation: obs_dim entries).
        old_venv: Its VecNormalize (holds its statistics).
        new: A fresh model with a CriticOnlyPolicy on the wider observation.
        new_venv: The new model's VecNormalize.
    """
    old_policy, new_policy = old.policy, new.policy
    actor_idx = new_policy.mlp_extractor.actor_idx.cpu().numpy()

    with th.no_grad():
        # The actor, output layer, value head and noise: same shapes, copy as they are.
        new_policy.mlp_extractor.policy_net.load_state_dict(
            old_policy.mlp_extractor.policy_net.state_dict())
        new_policy.action_net.load_state_dict(old_policy.action_net.state_dict())
        new_policy.value_net.load_state_dict(old_policy.value_net.state_dict())
        new_policy.log_std.copy_(old_policy.log_std)

        # The critic MLP: the first layer gains zero-weight inputs, the rest copy as they are.
        old_critic = old_policy.mlp_extractor.value_net
        new_critic = new_policy.mlp_extractor.value_net
        new_critic.load_state_dict(old_critic.state_dict() | {"0.weight": new_critic[0].weight})
        new_critic[0].weight.zero_()
        new_critic[0].weight[:, actor_idx] = old_critic[0].weight

    # Observation statistics: old ones for the old entries, a starting guess for the new.
    mean = np.full(new_venv.obs_rms.mean.shape, NEW_ENTRY_MEAN)
    var = np.full(new_venv.obs_rms.var.shape, NEW_ENTRY_VAR)
    mean[actor_idx], var[actor_idx] = old_venv.obs_rms.mean, old_venv.obs_rms.var
    new_venv.obs_rms.mean, new_venv.obs_rms.var = mean, var
    new_venv.obs_rms.count = old_venv.obs_rms.count
    new_venv.ret_rms = old_venv.ret_rms

    new.num_timesteps = old.num_timesteps
    if hasattr(old, "adaptive_lr"):
        new.adaptive_lr = old.adaptive_lr
