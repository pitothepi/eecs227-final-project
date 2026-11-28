"""Tests for TargetSwitchAsTimeLimit: a target switch looks like a time limit to PPO, nothing else."""

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from so101ik.env import EPISODE_TICKS, ReachEnv
from so101ik.switch_time_limit import TargetSwitchAsTimeLimit

ZEROS = np.zeros((1, 5), dtype=np.float32)


def make_wrapped(seed: int = 1) -> tuple[TargetSwitchAsTimeLimit, ReachEnv]:
    """One ReachEnv inside VecMonitor and the wrapper, as make_vec_env stacks them."""
    venv = TargetSwitchAsTimeLimit(VecMonitor(DummyVecEnv([ReachEnv])))
    venv.seed(seed)
    venv.reset()

    return venv, venv.venv.venv.envs[0]


def test_switch_is_reported_as_a_time_limit_with_the_old_targets_observation():
    """On a switch: done, truncated, and the terminal observation is the env's old-target one."""
    venv, env = make_wrapped()
    first_ticks = env.segment.ticks

    for _ in range(first_ticks - 1):
        _, _, dones, infos = venv.step(ZEROS)
        assert not dones[0]

    obs, _, dones, infos = venv.step(ZEROS)

    assert dones[0]
    assert infos[0]["TimeLimit.truncated"]
    assert "segment_end_obs" not in infos[0]  # consumed, not passed on
    assert not np.array_equal(infos[0]["terminal_observation"], obs[0])
    venv.close()


def test_switch_does_not_reset_the_arm():
    """After a reported switch the same episode carries on: the arm is where it was."""
    venv, env = make_wrapped()

    for _ in range(env.segment.ticks - 1):
        venv.step(ZEROS)
    q_before = env.sim.read_q()
    ticks_before = env.ticks
    venv.step(ZEROS)

    assert env.ticks == ticks_before + 1  # a reset would have restarted the count at 0
    assert np.max(np.abs(env.sim.read_q() - q_before)) < 0.1
    venv.close()


def test_monitor_still_logs_whole_episodes():
    """VecMonitor (inside the wrapper) reports one full-length episode despite the switches."""
    venv, _ = make_wrapped()
    episode_infos = []

    for _ in range(EPISODE_TICKS):
        _, _, _, infos = venv.step(ZEROS)
        if "episode" in infos[0]:
            episode_infos.append(infos[0]["episode"])

    assert len(episode_infos) == 1
    assert episode_infos[0]["l"] == EPISODE_TICKS
    venv.close()


def test_a_real_episode_end_on_a_switch_tick_keeps_its_own_terminal_observation():
    """If the time limit and a switch land on the same tick, the episode's own ending wins."""
    venv, _ = make_wrapped()
    real_end = np.ones(3, dtype=np.float32)
    switch_end = np.zeros(3, dtype=np.float32)
    info = {"terminal_observation": real_end, "TimeLimit.truncated": True,
            "segment_end_obs": switch_end}

    # Fake one inner step that is both an episode end and a switch.
    venv.venv.step_wait = lambda: (np.zeros((1, 3)), np.zeros(1), np.array([True]), [info])
    venv.step_async(ZEROS)
    _, _, dones, infos = venv.step_wait()

    assert dones[0]
    np.testing.assert_array_equal(infos[0]["terminal_observation"], real_end)
    venv.close()
