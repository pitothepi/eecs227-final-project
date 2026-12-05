"""Tests for the KL-adaptive learning rate (so101ik/adaptive_lr.py)."""

import pytest

from so101ik.adaptive_lr import LR_FACTOR, MAX_LR, MIN_LR, AdaptiveLRPPO, adapt_lr
from so101ik.training import GradStepLogger, make_model, make_vec_env, resume_run, save_run


def test_adapt_lr_lowers_the_rate_when_the_kl_is_large():
    """A KL above twice the target divides the rate by LR_FACTOR."""
    assert adapt_lr(3e-4, kl=0.05, desired_kl=0.01) == pytest.approx(3e-4 / LR_FACTOR)


def test_adapt_lr_raises_the_rate_when_the_kl_is_small():
    """A KL below half the target multiplies the rate by LR_FACTOR."""
    assert adapt_lr(3e-4, kl=0.001, desired_kl=0.01) == pytest.approx(3e-4 * LR_FACTOR)


def test_adapt_lr_keeps_the_rate_inside_the_band():
    """A KL between half and twice the target leaves the rate alone."""
    assert adapt_lr(3e-4, kl=0.01, desired_kl=0.01) == 3e-4
    assert adapt_lr(3e-4, kl=0.019, desired_kl=0.01) == 3e-4
    assert adapt_lr(3e-4, kl=0.006, desired_kl=0.01) == 3e-4


def test_adapt_lr_stays_within_its_limits():
    """The rate never goes below MIN_LR or above MAX_LR."""
    assert adapt_lr(MIN_LR, kl=1.0, desired_kl=0.01) == MIN_LR
    assert adapt_lr(MAX_LR, kl=0.0001, desired_kl=0.01) == MAX_LR


def _tiny_model(desired_kl: float, n_epochs: int = 2):
    """A small CPU AdaptiveLRPPO: one env, 256-step rollouts, 4 minibatches of 64."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu", adaptive_lr=True, n_steps=256, batch_size=64,
                       n_epochs=n_epochs)
    model.desired_kl = desired_kl

    return model, venv


def test_make_model_adaptive_lr_runs_every_pass_without_a_kl_stop():
    """make_model(adaptive_lr=True) gives an AdaptiveLRPPO with no target_kl that runs all passes."""
    model, venv = _tiny_model(desired_kl=1e-9)
    assert isinstance(model, AdaptiveLRPPO) and model.target_kl is None

    logger = GradStepLogger()
    model.learn(total_timesteps=512, callback=logger)
    venv.close()

    # 2 passes x 4 minibatches every update, even though the KL target is tiny.
    assert logger.history == [8, 8]


def test_rate_falls_when_the_kl_target_is_tiny():
    """With a KL target nothing can stay under, the rate drops below where it started."""
    model, venv = _tiny_model(desired_kl=1e-9)
    start = model.adaptive_lr
    model.learn(total_timesteps=512)
    venv.close()

    assert model.adaptive_lr < start
    assert model.policy.optimizer.param_groups[0]["lr"] == model.adaptive_lr


def test_rate_rises_when_the_kl_target_is_huge():
    """With a KL target nothing can reach, the rate climbs above where it started."""
    model, venv = _tiny_model(desired_kl=100.0)
    start = model.adaptive_lr
    model.learn(total_timesteps=512)
    venv.close()

    assert model.adaptive_lr > start


def test_resume_keeps_the_adaptive_rate(tmp_path):
    """A saved adaptive run resumes as an AdaptiveLRPPO with the rate it had reached."""
    model, venv = _tiny_model(desired_kl=1e-9)
    model.learn(total_timesteps=512)
    save_run(model, venv, tmp_path)
    venv.close()

    resumed, resumed_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu")
    resumed_venv.close()

    assert isinstance(resumed, AdaptiveLRPPO)
    assert resumed.adaptive_lr == pytest.approx(model.adaptive_lr)
    assert resumed.desired_kl == model.desired_kl
