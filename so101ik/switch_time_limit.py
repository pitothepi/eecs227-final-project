"""Report a target switch to PPO as a time limit, so the value estimate ends at the old target.

**Why.** PPO judges each action by its *advantage*: how much better things turned out than the
critic (the value network) expected. GAE adds those surprises up over the next ~20 ticks
(weights fall by gamma * lambda = 0.94 per tick). In ``ReachEnv`` the target jumps to a new
random place a few times per episode, and the critic sees neither when that happens nor where
the target goes. So just before a switch the "surprise" is mostly about the next random target,
which no action could have changed. Measured on v24 and v22_const (runs/analysis/
review-2026-11-26/DESIGN.md), the 0.5 s before a switch is ~9% of ticks but ~75% of the
advantage variance, and the gradient for holding still was close to pure noise.

**What this does.** On a switch tick it marks the step as "done, truncated by a time limit" and
hands PPO the observation the policy would have seen had the old target stayed. That is
exactly what already happens at the 15 s episode limit: PPO then counts the critic's value of
that final observation instead of the real future (``rewards += gamma * V(terminal_obs)``), and
starts a new advantage sum on the next tick. The environment itself carries on: the arm is not
reset. The policy then optimises each target on its own.

**Where it goes.** ``VecNormalize(TargetSwitchAsTimeLimit(VecMonitor(envs)))`` (see
``training.make_vec_env``). VecMonitor sits inside, so it never sees the extra "dones" and still
logs whole 15 s episodes (``rollout/ep_rew_mean`` stays comparable with earlier runs).
VecNormalize sits outside, so it normalizes the ``terminal_observation`` we add, as it does at
real episode ends. (It also restarts its running return there, used only to scale rewards; with
the hundreds of millions of steps already in a resumed run's statistics, that barely moves.)

Read next: ``training.make_vec_env``.
"""

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnvStepReturn, VecEnvWrapper


class TargetSwitchAsTimeLimit(VecEnvWrapper):
    """Turn every target switch into a time-limit "done" for PPO; the environments carry on.

    Expects each env to put ``info["segment_end_obs"]`` on its switch ticks (``ReachEnv`` does).
    """


    def reset(self) -> np.ndarray:
        """Reset all environments (unchanged).

        Returns:
            Observations, shape (n_envs, obs_dim).
        """
        return self.venv.reset()


    def step_wait(self) -> VecEnvStepReturn:
        """Step all environments, then mark target switches as time-limit ends.

        Returns:
            ``(obs, rewards, dones, infos)`` as SB3 expects: obs shape (n_envs, obs_dim),
            rewards and dones shape (n_envs,). On a switch tick, ``dones[i]`` is True,
            ``infos[i]["TimeLimit.truncated"]`` is True and ``infos[i]["terminal_observation"]``
            is the old target's observation. ``obs[i]`` is the next tick's, as usual (here the
            same arm with the new target, not a reset).
        """
        obs, rewards, dones, infos = self.venv.step_wait()
        dones = dones.copy()  # don't change the array the inner env handed us

        for i, info in enumerate(infos):
            end_obs = info.pop("segment_end_obs", None)

            # A real episode end on the same tick wins: its terminal observation is already set.
            if end_obs is None or dones[i]:
                continue

            dones[i] = True
            info["terminal_observation"] = end_obs
            info["TimeLimit.truncated"] = True

        return obs, rewards, dones, infos
