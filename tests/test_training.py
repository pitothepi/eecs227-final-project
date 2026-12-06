"""Tests for the training setup."""

import json

import numpy as np
import pytest
from stable_baselines3.common.callbacks import BaseCallback

from so101ik import env as env_module
from so101ik.env import EPISODE_TICKS
from so101ik.batched_vec_env import BatchedSubprocVecEnv
from so101ik.env import REWARDS
from so101ik.switch_time_limit import TargetSwitchAsTimeLimit
from so101ik.actuator import FITTED_ACTUATOR, IDEAL_ACTUATOR
from so101ik.training import (EvalLogger, GradStepLogger, LinearDecay, RunSaver, make_model,
                               eval_summary, make_vec_env, resume_run, save_run, set_lr_decay,
                               eval_actuator, average_checkpoints, export_deployed_policy,
                               export_policy)
from so101ik.zero_bias import ZeroBiasPolicy, ZeroErrorSync


def test_vec_env_reports_episode_returns():
    """Finished episodes report their return/length, so TensorBoard gets rollout/ep_rew_mean."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    venv.reset()
    infos = []

    for _ in range(EPISODE_TICKS):
        _, _, _, infos = venv.step(np.zeros((1, 5), dtype=np.float32))

    assert "episode" in infos[0]
    assert infos[0]["episode"]["l"] == EPISODE_TICKS
    venv.close()


def test_vec_env_uses_batched_workers():
    """make_vec_env lays out n_workers x envs_per_worker environments in batched worker processes."""
    venv = make_vec_env(n_workers=2, envs_per_worker=3)
    assert venv.num_envs == 6
    assert isinstance(venv.venv.venv, BatchedSubprocVecEnv)  # VecNormalize(VecMonitor(batched))
    venv.close()


def test_make_model_uses_requested_device():
    """make_model puts the networks on the requested device ("cpu" here, so it runs anywhere)."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu")
    assert model.device.type == "cpu"
    venv.close()


def test_vec_env_uses_requested_reward():
    """make_vec_env(reward=...) builds environments with that reward version."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, reward="v1")
    assert venv.get_attr("reward_weights")[0] is REWARDS["v1"]
    venv.close()


def test_resume_continues_where_it_left_off(tmp_path):
    """A saved run resumes with the same step count, weights and observation statistics."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1)
    model.learn(total_timesteps=512)
    save_run(model, venv, tmp_path)

    resumed, resumed_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu")

    assert resumed.num_timesteps == model.num_timesteps
    np.testing.assert_array_equal(resumed_venv.obs_rms.mean, venv.obs_rms.mean)
    for p_old, p_new in zip(model.policy.parameters(), resumed.policy.parameters()):
        np.testing.assert_array_equal(p_old.detach().numpy(), p_new.detach().numpy())
    venv.close()
    resumed_venv.close()


def test_linear_decay_is_constant_then_falls_to_zero_and_stays():
    """With decay from step 260 over 160: 3e-4 before 260, half at 340, 0 at 420 and after."""
    schedule = LinearDecay(start_lr=3e-4, decay_start=260, decay_steps=160, total_steps=500)

    np.testing.assert_allclose(schedule.at_step(0), 3e-4)
    np.testing.assert_allclose(schedule.at_step(260), 3e-4)
    np.testing.assert_allclose(schedule.at_step(340), 1.5e-4)
    np.testing.assert_allclose(schedule.at_step(420), 0.0, atol=1e-12)
    np.testing.assert_allclose(schedule.at_step(500), 0.0, atol=1e-12)


def test_linear_decay_reads_sb3_progress_as_a_step_count():
    """SB3's progress_remaining (1 - step / total) is turned back into the step it stands for."""
    schedule = LinearDecay(start_lr=3e-4, decay_start=260, decay_steps=160, total_steps=420)

    progress_at_340 = 1.0 - 340 / 420

    np.testing.assert_allclose(schedule(progress_at_340), schedule.at_step(340))


def test_linear_decay_rejects_a_zero_length_decay():
    """A decay over 0 steps is an error, not a division by zero."""
    with pytest.raises(ValueError):
        LinearDecay(start_lr=3e-4, decay_start=0, decay_steps=0, total_steps=100)


def test_lr_decay_on_a_resumed_run_starts_at_the_old_rate(tmp_path):
    """Resumed at 1,024 and decayed over the next 1,024, the updates use 3/4, 2/4, 1/4 and 0 of
    3e-4 (not a fraction of that already, as a plain "lr x progress" schedule would)."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1)
    model.learn(total_timesteps=1024)
    save_run(model, venv, tmp_path)
    resumed, resumed_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu")

    set_lr_decay(resumed, learn_steps=1024, decay_start=1024, decay_steps=1024)
    used = []
    resumed.learn(total_timesteps=1024, reset_num_timesteps=False,
                  callback=_RecordLearningRate(used))

    # One update per 256-step rollout; SB3 sets the rate just after each rollout is collected.
    np.testing.assert_allclose(used, [2.25e-4, 1.5e-4, 0.75e-4, 0.0], atol=1e-12)
    venv.close()
    resumed_venv.close()


def test_lr_decay_on_a_new_run_waits_for_its_start(tmp_path):
    """A new run with decay from step 512 over 512 keeps 3e-4 for its first two updates, then falls."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1)

    set_lr_decay(model, learn_steps=1024, decay_start=512, decay_steps=512)
    used = []
    model.learn(total_timesteps=1024, callback=_RecordLearningRate(used))

    np.testing.assert_allclose(used, [3e-4, 3e-4, 1.5e-4, 0.0], atol=1e-12)
    venv.close()


def test_grad_step_logger_counts_every_pass_when_nothing_stops_the_update():
    """With no KL stop, each update takes n_epochs x (rollout / minibatch) steps: 2 x 4 = 8."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=2,
                       target_kl=None)
    logger = GradStepLogger()

    model.learn(total_timesteps=768, callback=logger)

    assert logger.history == [8, 8, 8]
    venv.close()


def test_grad_step_logger_sees_the_kl_stop_end_an_update_early():
    """With a tiny KL cap, an update stops after its first step (the first minibatch is measured
    before any step, so its KL is exactly 0 and always passes)."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=2,
                       target_kl=1e-9)
    logger = GradStepLogger()

    model.learn(total_timesteps=768, callback=logger)

    assert logger.history == [1, 1, 1]
    venv.close()


class _RecordLearningRate(BaseCallback):
    """Test helper: after each update, note the learning rate the optimizer just used."""


    def __init__(self, used: list):
        super().__init__()
        self.used = used


    def _on_rollout_start(self) -> None:
        if self.model.num_timesteps > self.model._num_timesteps_at_start:
            self.used.append(self.model.policy.optimizer.param_groups[0]["lr"])


    def _on_step(self) -> bool:
        return True


    def _on_training_end(self) -> None:
        self.used.append(self.model.policy.optimizer.param_groups[0]["lr"])


def test_eval_logger_evaluates_periodically(tmp_path):
    """EvalLogger runs the deterministic benchmark subset during training and keeps its results."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1)
    evaluator = EvalLogger(every_steps=256, n_problems=2, voxel_problems=2, workdir=tmp_path)

    model.learn(total_timesteps=768, callback=evaluator)

    assert evaluator.n_evals >= 2
    keys = (
        "reached_pct",
        "held_pct",
        "median_final_mm",
        "flips_per_s",
        "hand_swing_mm",
        "median_t_reach_s",
        "median_t_settle_s",
        "reached_front_pct",
        "reached_behind_pct",
    )
    for key in keys:
        assert key in evaluator.last_results
        assert key in evaluator.last_voxel_results
    venv.close()


def test_eval_summary_splits_reached_and_held_by_side_of_the_base():
    """Front / behind percentages count only the targets on that side (x >= 0 / x < 0)."""
    def row(x: float, reached: bool, held: bool) -> dict:
        return {
            "target_x": x,
            "reached": reached,
            "held": held,
            "final_pos_mm": 1.0,
            "flips_per_s": 0.0,
            "hand_swing_mm": 0.1,
            "time_to_reach_s": 1.0,
            "time_to_settle_s": 1.0 if held else float("nan"),
        }

    rows = [row(0.2, True, True), row(0.2, True, False), row(-0.1, True, False),
            row(-0.1, False, False)]

    summary = eval_summary(rows)

    assert summary["reached_front_pct"] == 100.0 and summary["held_front_pct"] == 50.0
    assert summary["reached_behind_pct"] == 50.0 and summary["held_behind_pct"] == 0.0


def test_eval_logger_draws_trace_pictures(tmp_path):
    """Each evaluation also traces the level square and the overhead circle, as figures."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1)
    evaluator = EvalLogger(every_steps=10_000, n_problems=1, voxel_problems=0, workdir=tmp_path)

    model.learn(total_timesteps=256, callback=evaluator)  # evaluates once, at the end

    assert set(evaluator.last_figures) == {"square_level", "overhead_circle"}
    venv.close()


def test_saved_run_remembers_action_mode(tmp_path):
    """save_run records action mode, squashing and near practice; resume_run rebuilds the envs
    with them."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, action_mode="absolute", squash=True,
                        near=True, raw_bound=10.0)
    model = make_model(venv, device="cpu", sde=True, n_steps=256, batch_size=64, n_epochs=1)
    model.learn(total_timesteps=256)
    save_run(model, venv, tmp_path)

    resumed, resumed_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu")

    assert resumed_venv.get_attr("action_mode") == ["absolute"]
    assert resumed_venv.get_attr("squash") == [True]
    assert resumed_venv.get_attr("near") == [True]
    assert resumed_venv.get_attr("raw_bound") == [10.0]
    assert resumed.use_sde
    venv.close()
    resumed_venv.close()


def test_switch_as_time_limit_is_saved_and_can_be_turned_on_when_resuming(tmp_path):
    """The option trains, is recorded in config.json, and resuming keeps it or overrides it."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, switch_as_time_limit=True)
    assert isinstance(venv.venv, TargetSwitchAsTimeLimit)  # VecNormalize(wrapper(VecMonitor))
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1)
    model.learn(total_timesteps=512)  # crosses at least one switch
    save_run(model, venv, tmp_path)

    kept, kept_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu")
    off, off_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu",
                               switch_as_time_limit=False)

    assert json.loads((tmp_path / "config.json").read_text())["switch_as_time_limit"] is True
    assert isinstance(kept_venv.venv, TargetSwitchAsTimeLimit)
    assert not isinstance(off_venv.venv, TargetSwitchAsTimeLimit)
    for v in (venv, kept_venv, off_venv):
        v.close()


def test_clean_error_is_saved_and_kept_when_resuming(tmp_path):
    """clean_error is recorded in config.json and a resumed run measures the error the same way."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, clean_error=True)
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1)
    model.learn(total_timesteps=256)
    save_run(model, venv, tmp_path)

    _, resumed_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu")

    assert json.loads((tmp_path / "config.json").read_text())["clean_error"] is True
    assert resumed_venv.get_attr("clean_error") == [True]
    for v in (venv, resumed_venv):
        v.close()


def test_actuator_is_saved_and_can_be_changed_when_resuming(tmp_path):
    """The servo model is recorded in config.json; resuming keeps it unless told otherwise."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, actuator="randomized")
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1)
    model.learn(total_timesteps=256)
    save_run(model, venv, tmp_path)

    kept, kept_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu")
    fitted, fitted_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu",
                                     actuator="fitted")

    assert json.loads((tmp_path / "config.json").read_text())["actuator"] == "randomized"
    assert kept_venv.get_attr("actuator_mode") == ["randomized"]
    assert fitted_venv.get_attr("actuator_mode") == ["fitted"]
    for v in (venv, kept_venv, fitted_venv):
        v.close()


def test_evaluation_uses_the_fit_unless_training_on_the_ideal_servo():
    """In-training evals run on the servo trained on: the fit for a fitted or randomized run."""
    assert eval_actuator("ideal") == IDEAL_ACTUATOR
    assert eval_actuator("fitted") == FITTED_ACTUATOR
    assert eval_actuator("randomized") == FITTED_ACTUATOR


def test_saved_run_remembers_zero_bias(tmp_path):
    """A zero-bias run's config says so, and resuming rebuilds a ZeroBiasPolicy with its buffers."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, obs_layout="multi", squash=True)
    model = make_model(venv, device="cpu", sde=True, zero_bias=True,
                       n_steps=256, batch_size=64, n_epochs=1)
    model.learn(total_timesteps=256, callback=ZeroErrorSync())
    save_run(model, venv, tmp_path)

    resumed, resumed_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu")

    assert json.loads((tmp_path / "config.json").read_text())["zero_bias"] is True
    assert isinstance(resumed.policy, ZeroBiasPolicy)
    np.testing.assert_array_equal(resumed.policy.mlp_extractor.zero_error_obs.numpy(),
                                  model.policy.mlp_extractor.zero_error_obs.numpy())
    venv.close()
    resumed_venv.close()


def test_saved_run_remembers_limit_margin(tmp_path):
    """A run trained on the full joint range records it, and resuming keeps training on it."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, limit_margin=1.0)
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1)
    model.learn(total_timesteps=256)
    save_run(model, venv, tmp_path)

    resumed, resumed_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu")

    assert json.loads((tmp_path / "config.json").read_text())["limit_margin"] == 1.0
    assert resumed_venv.get_attr("limit_margin")[0] == 1.0
    venv.close()
    resumed_venv.close()


def test_saved_run_remembers_behind_practice(tmp_path):
    """A run trained with behind-the-base practice records it, and resuming keeps it."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1, behind_practice=0.3)
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1)
    model.learn(total_timesteps=256)
    save_run(model, venv, tmp_path)

    resumed, resumed_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu")

    assert json.loads((tmp_path / "config.json").read_text())["behind_practice"] == 0.3
    assert resumed_venv.get_attr("behind_practice")[0] == 0.3
    venv.close()
    resumed_venv.close()


def test_eval_logger_keeps_a_policy_per_evaluation(tmp_path):
    """Every evaluation leaves a deployable checkpoint, named by its step count."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1)
    evaluator = EvalLogger(every_steps=256, n_problems=1, voxel_problems=0, workdir=tmp_path)

    model.learn(total_timesteps=512, callback=evaluator)

    # Evaluations at 256 and 512 steps, plus the final one (also at 512: same file).
    saved = sorted(p.name for p in (tmp_path / "checkpoints").glob("*.npz"))
    assert saved == ["000000256.npz", "000000512.npz"]
    venv.close()


def test_run_saver_leaves_a_resumable_run_mid_training(tmp_path):
    """RunSaver writes a full run (model, normalization, config) that resumes at its step count."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1)

    model.learn(total_timesteps=768, callback=RunSaver(tmp_path, every_steps=512))

    # Saved once, at 512 steps; the run went on to 768 without saving again.
    resumed, resumed_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu")
    assert resumed.num_timesteps == 512
    venv.close()
    resumed_venv.close()


def test_eval_logger_on_a_resumed_run_waits_for_the_next_multiple(tmp_path):
    """A run resumed past many eval points evaluates once at the next multiple, not once per step."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1)
    model.learn(total_timesteps=1024)  # stands in for the earlier run: 4 eval points passed
    evaluator = EvalLogger(every_steps=256, n_problems=1, voxel_problems=0, workdir=tmp_path)

    model.learn(total_timesteps=512, callback=evaluator, reset_num_timesteps=False)

    # Evaluations at 1,280 and 1,536 steps (the second is also the final one: same file).
    saved = sorted(p.name for p in (tmp_path / "checkpoints").glob("*.npz"))
    assert saved == ["000001280.npz", "000001536.npz"]
    venv.close()


def test_saved_run_remembers_sampling_glides_and_reachable(tmp_path, monkeypatch, small_pool):
    """A run with voxel sampling, no glides and reachable segments records all three; resuming keeps them."""
    monkeypatch.setattr(env_module, "load_pose_pool", lambda margin: small_pool)
    venv = make_vec_env(n_workers=1, envs_per_worker=1, sampling="voxel", glides=False,
                        reachable=True)
    model = make_model(venv, device="cpu", n_steps=256, batch_size=64, n_epochs=1)
    model.learn(total_timesteps=256)
    save_run(model, venv, tmp_path)

    resumed, resumed_venv = resume_run(tmp_path, n_workers=1, envs_per_worker=1, device="cpu")
    config = json.loads((tmp_path / "config.json").read_text())

    assert config["sampling"] == "voxel"
    assert config["glides"] is False
    assert resumed_venv.get_attr("sampling")[0] == "voxel"
    assert resumed_venv.get_attr("glides")[0] is False
    assert config["reachable"] is True
    assert resumed_venv.get_attr("reachable")[0] is True
    venv.close()
    resumed_venv.close()


def fake_checkpoints(tmp_path, model, venv, n: int) -> list:
    """n checkpoint files of one policy whose W0 is shifted by its index (0, 1, ...), oldest first."""
    base = tmp_path / "base.npz"
    export_policy(model, venv, base)
    data = dict(np.load(base))
    paths = []

    for i in range(n):
        path = tmp_path / "run" / "checkpoints" / f"{(i + 1) * 2_000_000:09d}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **(data | {"W0": data["W0"] + i}))
        paths.append(path)

    return paths


def test_average_checkpoints_averages_weights_and_keeps_the_rest(tmp_path):
    """Weights and observation statistics are averaged; settings like the layout are kept."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu", n_steps=64, batch_size=64, n_epochs=1)
    paths = fake_checkpoints(tmp_path, model, venv, 3)

    average_checkpoints(paths, tmp_path / "avg.npz")
    avg, first = np.load(tmp_path / "avg.npz"), np.load(paths[0])

    np.testing.assert_allclose(avg["W0"], first["W0"] + 1.0, rtol=1e-6)   # mean of +0, +1, +2
    np.testing.assert_allclose(avg["W1"], first["W1"], rtol=1e-6)   # the same in all three
    assert avg["W0"].dtype == first["W0"].dtype
    assert str(avg["obs_layout"]) == str(first["obs_layout"])
    venv.close()


def test_deployed_policy_is_the_average_of_the_last_checkpoints(tmp_path):
    """<name>.npz averages the last AVERAGE_LAST checkpoints; <name>_final.npz is the model itself."""
    from so101ik.training import AVERAGE_LAST

    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu", n_steps=64, batch_size=64, n_epochs=1)
    fake_checkpoints(tmp_path, model, venv, AVERAGE_LAST + 2)   # shifts 0 .. AVERAGE_LAST + 1

    note = export_deployed_policy(model, venv, tmp_path / "run", "v", policy_dir=tmp_path / "out")
    deployed = np.load(tmp_path / "out" / "v.npz")
    final = np.load(tmp_path / "out" / "v_final.npz")

    # The last AVERAGE_LAST shifts are 2 .. AVERAGE_LAST + 1; their mean is (AVERAGE_LAST + 3) / 2.
    np.testing.assert_allclose(deployed["W0"], final["W0"] + (AVERAGE_LAST + 3) / 2, rtol=1e-5)
    assert note.startswith(f"average of {AVERAGE_LAST} checkpoints")
    venv.close()


def test_a_run_with_few_checkpoints_deploys_its_final_model(tmp_path):
    """With fewer than AVERAGE_LAST checkpoints (a short run) <name>.npz is the final model."""
    venv = make_vec_env(n_workers=1, envs_per_worker=1)
    model = make_model(venv, device="cpu", n_steps=64, batch_size=64, n_epochs=1)
    fake_checkpoints(tmp_path, model, venv, 2)

    export_deployed_policy(model, venv, tmp_path / "run", "v", policy_dir=tmp_path / "out")

    np.testing.assert_array_equal(np.load(tmp_path / "out" / "v.npz")["W0"],
                                  np.load(tmp_path / "out" / "v_final.npz")["W0"])
    venv.close()
