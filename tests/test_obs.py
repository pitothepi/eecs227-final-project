"""Tests for the observation layouts (see obs.OBS_LAYOUTS)."""

import numpy as np

from so101ik.arm import CONTROL_HZ
from so101ik.kinematics import HOME_Q, Kinematics, Target
from so101ik.obs import (FINE_ANGLE_SCALE, FINE_POS_SCALE, FINER_ANGLE_SCALE, FINER_POS_SCALE,
                         MID_POS_SCALE, OBS_LAYOUTS, error_indices, obs_dim, policy_obs)

KIN = Kinematics()
ZERO = np.zeros(5)


def test_obs_dims():
    """base has 23 inputs; fine adds 5 (fine-scale error); fine_vel adds 5 more (joint velocity)."""
    assert obs_dim("base") == 23
    assert obs_dim("fine") == 28
    assert obs_dim("fine_vel") == 33
    assert obs_dim("multi") == 33
    assert obs_dim("multi_w_fine") == 38
    for layout in OBS_LAYOUTS:
        obs = policy_obs(KIN, HOME_Q, HOME_Q, Target(pos=np.ones(3)), ZERO, HOME_Q, layout)
        assert obs.shape == (obs_dim(layout),)


def test_base_layout_is_unchanged():
    """The base layout is exactly the original 23 numbers (so v1/v2 policies still work)."""
    target = Target(pos=np.array([0.2, 0.05, 0.2]), w_pitch=1.0, speed=0.5)
    q_cmd = HOME_Q + 0.01
    prev = np.full(5, 0.3)
    obs = policy_obs(KIN, HOME_Q, q_cmd, target, prev, HOME_Q, "base")
    expected = np.concatenate([HOME_Q, q_cmd - HOME_Q, KIN.pose_error(HOME_Q, target),
                               [1.0, 0.0, 0.5], prev]).astype(np.float32)
    np.testing.assert_array_equal(obs, expected)


def test_fine_channel_magnifies_small_errors():
    """A 3 mm error shows up as tanh(0.3) ~ 0.29 in the fine channel (vs 0.003 in the raw error)."""
    x = KIN.task(HOME_Q)
    target = Target(pos=x[:3] + np.array([0.003, 0.0, 0.0]))
    obs = policy_obs(KIN, HOME_Q, HOME_Q, target, ZERO, HOME_Q, "fine")
    fine = obs[23:28]
    assert np.isclose(fine[0], np.tanh(0.003 / FINE_POS_SCALE), atol=1e-6)


def test_fine_channel_saturates_far_away():
    """Far from the target the fine channel sits near +/-1 (so normalization can't shrink it)."""
    target = Target(pos=KIN.task(HOME_Q)[:3] + np.array([0.2, 0.0, 0.0]))
    obs = policy_obs(KIN, HOME_Q, HOME_Q, target, ZERO, HOME_Q, "fine")
    assert obs[23] > 0.99


def test_velocity_channel_is_finite_difference():
    """The velocity inputs are (q - q_prev) * CONTROL_HZ, from measured joints only."""
    q_prev = HOME_Q - np.array([0.01, 0.0, -0.02, 0.0, 0.005])
    obs = policy_obs(KIN, HOME_Q, HOME_Q, Target(pos=np.ones(3)), ZERO, q_prev, "fine_vel")
    np.testing.assert_allclose(obs[28:33], (HOME_Q - q_prev) * CONTROL_HZ, atol=1e-5)


def test_multi_layout_adds_a_wider_scale():
    """"multi" = "fine" + tanh(error / 8 cm): a 3 cm error is ~0.995 in the 1 cm channel (blind)
    but ~0.36 in the 8 cm one, so the 2-6 cm oscillation band is visible."""
    target = Target(pos=KIN.task(HOME_Q)[:3] + np.array([0.03, 0.0, 0.0]))
    obs = policy_obs(KIN, HOME_Q, HOME_Q, target, ZERO, HOME_Q, "multi")
    np.testing.assert_array_equal(obs[:28], policy_obs(KIN, HOME_Q, HOME_Q, target, ZERO, HOME_Q, "fine"))
    assert np.isclose(obs[28], np.tanh(0.03 / MID_POS_SCALE), atol=1e-6)
    assert obs[23] > 0.99  # the 1 cm channel is saturated at 3 cm


def test_error_indices_pick_the_error_entries():
    """error_indices lists the raw pose error and its tanh views, nothing else, per layout."""
    raw = list(range(10, 15))
    fine = list(range(23, 28))
    mid = list(range(28, 33))

    assert error_indices("base").tolist() == raw
    assert error_indices("fine").tolist() == raw + fine
    assert error_indices("fine_vel").tolist() == raw + fine  # 28-32 is joint velocity, not error
    assert error_indices("multi").tolist() == raw + fine + mid
    assert error_indices("multi_w_fine").tolist() == raw + fine + mid + list(range(33, 38))


def test_error_entries_are_zero_at_the_target():
    """With the target at the arm's own pose, exactly the error entries read zero."""
    pos, _ = KIN.fk(HOME_Q)
    pitch, roll = KIN.task(HOME_Q)[3:]
    target = Target(pos=pos, pitch=float(pitch), roll=float(roll), w_pitch=1.0, w_roll=1.0)

    for layout in OBS_LAYOUTS:
        idx = error_indices(layout)
        at_target = policy_obs(KIN, HOME_Q, HOME_Q + 0.01, target, np.full(5, 0.3), HOME_Q, layout)
        elsewhere = policy_obs(KIN, HOME_Q + 0.05, HOME_Q, target, ZERO, HOME_Q, layout)

        np.testing.assert_allclose(at_target[idx], 0.0, atol=1e-6)
        assert np.all(np.abs(elsewhere[idx]) > 0)


def test_multi_w_weights_the_angle_errors():
    """multi_w feeds weight x angle error (raw and tanh views); position entries match multi."""
    target = Target(pos=np.array([0.2, 0.05, 0.2]), pitch=0.3, roll=-0.4, w_pitch=0.0, w_roll=0.1)
    multi = policy_obs(KIN, HOME_Q, HOME_Q, target, ZERO, HOME_Q, "multi")
    weighted = policy_obs(KIN, HOME_Q, HOME_Q, target, ZERO, HOME_Q, "multi_w")
    roll_error = KIN.pose_error(HOME_Q, target)[4]

    position = [10, 11, 12, 23, 24, 25, 28, 29, 30]
    np.testing.assert_allclose(weighted[position], multi[position])
    np.testing.assert_allclose(weighted[[13, 26, 31]], 0.0)          # pitch: weight 0
    assert np.isclose(weighted[14], 0.1 * roll_error)                # roll: weight 0.1
    assert np.isclose(weighted[27], np.tanh(0.1 * roll_error / FINE_ANGLE_SCALE))


def test_multi_w_equals_multi_at_full_weight():
    """With both weights 1, multi_w is exactly multi."""
    target = Target(pos=np.array([0.2, 0.05, 0.2]), pitch=0.3, roll=-0.4, w_pitch=1.0, w_roll=1.0)

    np.testing.assert_array_equal(policy_obs(KIN, HOME_Q, HOME_Q, target, ZERO, HOME_Q, "multi_w"),
                                  policy_obs(KIN, HOME_Q, HOME_Q, target, ZERO, HOME_Q, "multi"))


def test_multi_w_error_is_zero_on_a_position_only_target():
    """On a position-only target, the error entries read zero once the position matches, at any tilt."""
    pos, _ = KIN.fk(HOME_Q)
    target = Target(pos=pos, pitch=1.0, roll=1.0, w_pitch=0.0, w_roll=0.0)  # tilt far off, unweighted
    obs = policy_obs(KIN, HOME_Q, HOME_Q, target, ZERO, HOME_Q, "multi_w")

    np.testing.assert_allclose(obs[error_indices("multi_w")], 0.0, atol=1e-6)


def test_multi_w_fine_adds_a_millimetre_channel_to_multi_w():
    """"multi_w_fine" = "multi_w" + tanh(error / 2 mm): a 1 mm error reads ~0.46 there, ~0.1 in
    the 1 cm channel."""
    target = Target(pos=KIN.task(HOME_Q)[:3] + np.array([0.001, 0.0, 0.0]))
    obs = policy_obs(KIN, HOME_Q, HOME_Q, target, ZERO, HOME_Q, "multi_w_fine")
    multi_w = policy_obs(KIN, HOME_Q, HOME_Q, target, ZERO, HOME_Q, "multi_w")

    np.testing.assert_array_equal(obs[:33], multi_w)
    assert np.isclose(obs[33], np.tanh(0.001 / FINER_POS_SCALE), atol=1e-6)
    assert obs[33] > 4 * obs[23]


def test_multi_w_fine_weights_the_angles_in_its_millimetre_channel_too():
    """The new channel sees weight x angle error, like the rest of multi_w (0 = don't care)."""
    target = Target(pos=np.array([0.2, 0.05, 0.2]), pitch=0.01, roll=-0.01, w_pitch=0.0, w_roll=1.0)
    obs = policy_obs(KIN, HOME_Q, HOME_Q, target, ZERO, HOME_Q, "multi_w_fine")
    roll_error = KIN.pose_error(HOME_Q, target)[4]

    assert obs[36] == 0.0
    assert np.isclose(obs[37], np.tanh(roll_error / FINER_ANGLE_SCALE), atol=1e-6)
