"""PPO training setup (Stable-Baselines3) and export of the trained policy to plain numpy.

The pieces, in the order they're used:

* ``make_vec_env``: several copies of ``ReachEnv`` running in parallel processes, wrapped in
  ``VecNormalize``. VecNormalize keeps a running mean/std of every observation entry and feeds
  the network ``(obs - mean) / std``. Neural nets learn much better when inputs are roughly unit
  scale, and our inputs mix metres, radians and weights. It also rescales rewards for the same
  reason.
* ``make_model``: the PPO learner with a 2x256 MLP actor (the policy) and a separate 2x256 MLP
  critic (the value function, used only during training to judge how good a state is).
  Optionally with a KL-adaptive learning rate (``adaptive_lr.AdaptiveLRPPO``).
* ``SuccessLogger``: puts the env's ``success`` and ``pos_err`` into TensorBoard.
* ``GradStepLogger``: puts the number of gradient steps each update took into TensorBoard.
* ``export_policy``: writes the actor's weights and the normalization statistics to an .npz file
  that ``controllers.PolicyController`` runs with numpy alone (no torch on the real-arm side).

Sim/training side only (needs torch, SB3, MuJoCo).

Read next: ``apps/train.py``.
"""

import json
import pickle
import shutil
import warnings
from functools import partial
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Figure as LoggedFigure
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

from so101ik.actuator import FITTED_ACTUATOR, IDEAL_ACTUATOR, Actuator
from so101ik.adaptive_lr import N_EPOCHS as ADAPTIVE_N_EPOCHS
from so101ik.adaptive_lr import AdaptiveLRPPO
from so101ik.batched_vec_env import BatchedSubprocVecEnv
from so101ik.benchmark import VOXEL_BENCHMARK_PATH, Problem, load_benchmark, run_episode
from so101ik.controllers import RAW_ACTION_BOUND, PolicyController
from so101ik.critic_only import CriticOnlyPolicy, actor_indices, widen_to_critic_only
from so101ik.env import DEFAULT_REWARD, REWARDS, ReachEnv, critic_only_features
from so101ik.kinematics import HOME_Q
from so101ik.loop import run_trace
from so101ik.obs import error_indices
from so101ik.plots import trace_figure
from so101ik.sampling import LIMIT_MARGIN
from so101ik.sim import SimArm
from so101ik.switch_time_limit import TargetSwitchAsTimeLimit
from so101ik.trajectories import DEFAULT_CENTER, DEFAULT_SIZE, SCENARIOS, circle, square
from so101ik.zero_bias import ZeroBiasPolicy

#: Parallel environments: N_WORKERS processes, each stepping ENVS_PER_WORKER environments per
#: message (see batched_vec_env.py for why). Measured 2026-11-22 on this machine, end to end
#: (physics + network updates):
#:   SB3's SubprocVecEnv 8 x 1, CPU updates:   ~2,000 steps/s, ~4.4 GB
#:   batched 16 x 8,  CPU updates:              5,300 steps/s, ~1.7 GB
#:   batched 16 x 8,  GPU updates:              8,600 steps/s
#:   batched 16 x 16, GPU updates (chosen):    12,400 steps/s, ~2.7 GB
#: More envs = faster, but each rollout gets bigger (see n_steps below) and uses more memory.
N_WORKERS = 16
ENVS_PER_WORKER = 16

#: Hidden layer sizes of both the actor and the critic.
NET_ARCH = [256, 256]

#: PPO hyperparameters. Each "rollout" collects n_steps per env (256 envs x 128 = 32,768
#: transitions), then the network trains on them for n_epochs passes in minibatches of batch_size.
#:   learning_rate: optimizer step size. Too high = unstable; too low = slow.
#:   gamma: discount. 0.99 at 30 Hz means rewards ~3 s ahead still matter.
#:   gae_lambda: bias/variance trade-off of the advantage estimate (0.95 is the usual choice).
#:   clip_range: how far one update may move the policy (PPO's "proximal" part).
#:   ent_coef: bonus for keeping the action distribution wide (exploration). 0 = none.
#:   target_kl: stop an update's passes early once the policy has changed this much (KL).
#:            Keeps updates small once sigma is small (v2a stalled without it: KL 0.14, 55%
#:            of samples clipped). Smaller = gentler, slower updates.
PPO_KWARGS = {
    "n_steps": 128,
    "batch_size": 4096,
    "n_epochs": 10,
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
    "target_kl": 0.02,
}

#: gSDE settings, used with ``sde=True`` ("generalized State-Dependent Exploration", Raffin et
#: al., "Smooth Exploration for Robotic RL", 2021). Instead of fresh noise every tick, the
#: noise is theta @ features(state): the actor's last hidden layer (256 numbers) times a random
#: matrix theta, redrawn once per rollout (n_steps ticks). So exploration is smooth in time and
#: the arm can actually settle while exploring (white noise random-walks q_cmd).
#: SB3's own ``squash_output`` is deliberately *not* used: v5a/v5b diverged with it (see
#: controllers.RAW_ACTION_BOUND). Squashing is done by the env instead (``squash=True``).
#:   log_std_init: starting log of the std of theta's entries (SB3 zoo's usual -2). The action
#:       noise is that std times the size of the feature vector, so it still starts sizeable.
#:       Higher = more exploration at the start.
SDE_POLICY_KWARGS = {
    "log_std_init": -2.0,
}

#: Where the networks train. "auto" = the GPU if torch can see one, else the CPU. Only the
#: gradient updates benefit: the physics always runs on the CPU workers.
DEVICE = "auto"

# SB3 warns that PPO with a small MLP is usually faster on the CPU. Not here: with 256 batched
# envs we measured 12,400 steps/s with GPU updates vs 5,300 on the CPU.
warnings.filterwarnings("ignore", message="You are trying to run PPO on the GPU")

#: How often to evaluate the policy during training (EvalLogger), environment steps.
EVAL_EVERY = 2_000_000

#: How often to save the full, resumable run (RunSaver), environment steps. A crash or power
#: loss then costs at most this many steps (~35 min at 4,700 steps/s) instead of the whole run.
#: Smaller = less to lose, more (cheap, ~2 MB) writes.
SAVE_EVERY = 10_000_000

#: Benchmark problems per evaluation (the first N of the committed reach benchmark). More = less
#: noisy eval curves, but each evaluation takes longer (~0.1 s per problem).
EVAL_PROBLEMS = 50

#: Problems from the voxel-sampled benchmark per evaluation (``eval_voxel/`` graphs; 0 = skip).
#: The first 50 have 19 targets behind the base (the joint set's first 50: 5), so
#: ``eval_voxel/held_behind_pct`` moves in steps of ~5 points. More = finer, slower.
VOXEL_EVAL_PROBLEMS = 50

#: Observations are clipped to +/- this many standard deviations after normalizing.
CLIP_OBS = 10.0

#: The deployed policy (policies/<name>.npz) is the average of the run's last this-many
#: evaluation checkpoints (2M steps apart, so the last ~20M steps). Measured on v31 @ 640M: the
#: average held 0.4-3.6 points more than each single checkpoint in 15 of 16 paired comparisons,
#: with less hand swing under extra delay, and it guards against ending on a bad checkpoint
#: (v17's final one cost 7 points). Larger = smoother, but reaches further back into training.
AVERAGE_LAST = 10

#: The arrays of an exported policy that get averaged: the actor's layers and the observation
#: statistics. Everything else (layout, action mode, ...) is the same in every checkpoint.
AVERAGED_KEYS = ("W", "b", "obs_mean", "obs_var")


def make_vec_env(
    n_workers: int = N_WORKERS,
    envs_per_worker: int = ENVS_PER_WORKER,
    seed: int = 0,
    reward: str = DEFAULT_REWARD,
    vecnorm_path: Path | None = None,
    obs_layout: str = "base",
    action_mode: str = "relative",
    squash: bool = False,
    near: bool = False,
    raw_bound: float = RAW_ACTION_BOUND,
    limit_margin: float = LIMIT_MARGIN,
    behind_practice: float = 0.0,
    sampling: str = "joint",
    glides: bool = True,
    reachable: bool = False,
    switch_as_time_limit: bool = False,
    actuator: str = "ideal",
    clean_error: bool = False,
) -> VecNormalize:
    """Create n_workers x envs_per_worker ReachEnvs, wrapped in VecMonitor and VecNormalize.

    Args:
        n_workers: Worker processes. With 1 worker and 1 env, everything runs in this process
            (simplest, for tests).
        envs_per_worker: Environments per worker process.
        seed: Base random seed (env i gets seed + i).
        reward: Reward version for the environments (a key of env.REWARDS).
        vecnorm_path: Saved normalization statistics to continue from (when resuming), or None.
        obs_layout: Observation layout for the environments (see obs.OBS_LAYOUTS).
        action_mode: How actions become joint steps (see controllers.ACTION_MODES).
        squash: The env executes tanh(raw action) (see controllers.RAW_ACTION_BOUND).
        near: Some hold targets are placed a few cm from the arm (see sampling.P_NEAR).
        raw_bound: Bound on the raw action when squashing (see controllers.RAW_ACTION_BOUND).
        limit_margin: Fraction of each joint's range that start poses and targets are drawn
            from (see sampling.LIMIT_MARGIN). Training only: the benchmark keeps the default.
        behind_practice: Probability that an episode starts leaning back past the base axis,
            holding a near target (see env.ReachEnv).
        sampling: How start poses and far targets are drawn, "joint" or "voxel" (see
            env.SAMPLING_MODES). "voxel" builds the pose pool on first use (~1 min, cached).
        glides: Include gliding (tracking) segments in the target paths.
        reachable: Give each reach time to arrive before its hold (see env.ReachEnv).
        switch_as_time_limit: Report each target switch to PPO as a time limit, so the value
            estimate ends at the old target (see switch_time_limit.py). Training only.
        actuator: Servo model of the simulated arms, one of env.ACTUATOR_MODES.
        clean_error: Measure the pose error on the noise-free joints (see env.ReachEnv).

    Returns:
        The normalized vectorized environment.
    """
    env_fn = partial(ReachEnv, reward=reward, obs_layout=obs_layout, action_mode=action_mode,
                     squash=squash, near=near, raw_bound=raw_bound, limit_margin=limit_margin,
                     behind_practice=behind_practice, sampling=sampling, glides=glides,
                     reachable=reachable, actuator=actuator, clean_error=clean_error)
    if n_workers == 1 and envs_per_worker == 1:
        venv = DummyVecEnv([env_fn])
    else:
        venv = BatchedSubprocVecEnv(env_fn, n_workers, envs_per_worker)
    venv.seed(seed)

    # VecMonitor records each episode's total reward and length (TensorBoard: rollout/ep_rew_mean).
    venv = VecMonitor(venv)

    # Above VecMonitor (it keeps logging whole episodes), below VecNormalize (it normalizes
    # the terminal observations this adds).
    if switch_as_time_limit:
        venv = TargetSwitchAsTimeLimit(venv)

    if vecnorm_path is not None:
        normalized = VecNormalize.load(str(vecnorm_path), venv)
        normalized.training = True  # keep updating the statistics as training continues
        return normalized

    return VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=CLIP_OBS)


def make_model(
    venv: VecNormalize,
    tensorboard_log: str | None = None,
    device: str = DEVICE,
    sde: bool = False,
    zero_bias: bool = False,
    adaptive_lr: bool = False,
    **overrides,
) -> PPO:
    """Create the PPO learner.

    Args:
        venv: The (normalized) training environment.
        tensorboard_log: Folder for TensorBoard logs, or None.
        device: Where the networks live and train: "cuda", "cpu", or "auto" (GPU if available).
        sde: Use gSDE exploration (see SDE_POLICY_KWARGS) instead of independent per-tick
            noise.
        zero_bias: Use ``ZeroBiasPolicy`` (action mean exactly 0 at zero pose error; see
            zero_bias.py). Train it with the ``ZeroErrorSync`` callback. When the env has
            critic-only entries (a streak reward), the policy is a ``CriticOnlyPolicy``
            instead, which keeps them from the actor (see critic_only.py).
        adaptive_lr: Use ``AdaptiveLRPPO``: the learning rate adapts to each minibatch's KL
            (starting at 3e-4), every one of its ADAPTIVE_N_EPOCHS passes runs, and there is
            no KL early stop (see adaptive_lr.py).
        **overrides: Replace any of PPO_KWARGS (e.g. n_steps=512 for a quick test).

    Returns:
        An untrained PPO model (an AdaptiveLRPPO with ``adaptive_lr``).

    Raises:
        ValueError: If asked for a zero-bias policy on an env with critic-only entries (the
            two aren't combined).
    """
    learner = PPO
    adaptive_defaults = {}

    if adaptive_lr:
        learner = AdaptiveLRPPO
        adaptive_defaults = {
            "n_epochs": ADAPTIVE_N_EPOCHS,
            "target_kl": None,
        }

    kwargs = {**PPO_KWARGS, **adaptive_defaults, **overrides}
    policy_kwargs = {"net_arch": {"pi": NET_ARCH, "vf": NET_ARCH}}
    policy = "MlpPolicy"

    if sde:
        kwargs["use_sde"] = True
        policy_kwargs.update(SDE_POLICY_KWARGS)

    if zero_bias:
        policy = ZeroBiasPolicy
        layout = venv.get_attr("obs_layout")[0]
        policy_kwargs["error_idx"] = error_indices(layout).tolist()

    # Observation entries only the critic may see (the streak, with a streak reward).
    critic_only = venv.get_attr("critic_only")[0]
    if critic_only:
        if zero_bias:
            raise ValueError("a zero-bias policy can't be combined with critic-only entries")
        policy = CriticOnlyPolicy
        policy_kwargs["critic_only"] = critic_only

    return learner(
        policy,
        venv,
        policy_kwargs=policy_kwargs,
        tensorboard_log=tensorboard_log,
        device=device,
        verbose=0,
        **kwargs,
    )


class LinearDecay:
    """A learning rate that is constant until ``decay_start``, then falls in a straight line to
    0 over ``decay_steps`` (and stays 0 after).

    Linear decay to 0 is the usual PPO schedule (the PPO paper's Atari runs, OpenAI Baselines,
    RL Zoo): late updates make small, careful changes, which suits fine-tuning. Steps are the
    run's own step count (e.g. 260M), so the same numbers mean the same schedule for a new run
    and for a resumed one.

    The catch this class handles: SB3 doesn't pass the step count to a schedule, only
    ``progress_remaining = 1 - steps / total``, where ``total`` is where the current ``learn()``
    call will end, *including* any earlier steps of a resumed run. So it needs ``total`` to turn
    that back into a step count.
    """


    def __init__(self, start_lr: float, decay_start: int, decay_steps: int, total_steps: int):
        """Set up the schedule.

        Args:
            start_lr: Learning rate before the decay starts (e.g. 3e-4).
            decay_start: Step count at which the decay begins.
            decay_steps: Steps over which the rate falls from ``start_lr`` to 0; must be > 0.
            total_steps: Step count at which the current ``learn()`` call ends (the model's
                step count when it starts plus the steps it adds). SB3's ``total_timesteps``.

        Raises:
            ValueError: If ``decay_steps`` is not positive.
        """
        if decay_steps <= 0:
            raise ValueError(f"decay_steps must be positive, got {decay_steps}")

        self.start_lr = start_lr
        self.decay_start = decay_start
        self.decay_steps = decay_steps
        self.total_steps = total_steps


    def at_step(self, step: float) -> float:
        """The learning rate at a step count (the run's own count, e.g. 300e6)."""
        fraction_left = 1.0 - (step - self.decay_start) / self.decay_steps
        fraction_left = min(max(fraction_left, 0.0), 1.0)

        return self.start_lr * fraction_left


    def __call__(self, progress_remaining: float) -> float:
        """The learning rate for SB3's ``progress_remaining`` (1 at step 0, 0 at the end)."""
        step = (1.0 - progress_remaining) * self.total_steps

        return self.at_step(step)


def set_lr_decay(model: PPO, learn_steps: int, decay_start: int, decay_steps: int) -> None:
    """Give the model a LinearDecay learning rate for its next ``learn()`` call.

    Call just before ``model.learn(learn_steps, ...)``. The rate before the decay is the model's
    constant ``learning_rate`` (3e-4). Only that call is affected: a saved run that is resumed
    again goes back to the constant rate unless this is called again (SB3 rebuilds the schedule
    from ``model.learning_rate`` when loading), so pass the same decay numbers when resuming.

    Args:
        model: The PPO model, new or resumed, with a constant ``learning_rate``.
        learn_steps: Environment steps the next ``learn()`` call will add.
        decay_start: Step count at which the decay begins (e.g. 260_000_000).
        decay_steps: Steps over which the rate falls to 0 (e.g. 160_000_000).
    """
    total_steps = model.num_timesteps + learn_steps
    model.lr_schedule = LinearDecay(float(model.learning_rate), decay_start, decay_steps,
                                    total_steps)


class SuccessLogger(BaseCallback):
    """Log the env's ``success`` rate, mean ``pos_err`` (mm) and mean ``action_change`` (the
    jitter metric: how much the action changes per tick) to TensorBoard each rollout."""

    def _on_rollout_start(self) -> None:
        self._success, self._pos_err, self._action_change = [], [], []


    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            self._success.append(info["success"])
            self._pos_err.append(info["pos_err"])
            self._action_change.append(info["action_change"])

        return True


    def _on_rollout_end(self) -> None:
        self.logger.record("env/success_rate", float(np.mean(self._success)))
        self.logger.record("env/pos_err_mm", 1000 * float(np.mean(self._pos_err)))
        self.logger.record("env/action_change", float(np.mean(self._action_change)))



class GradStepLogger(BaseCallback):
    """Log how many gradient steps each PPO update actually took (TensorBoard
    ``train/grad_steps``).

    An update may take up to n_epochs x (rollout size / batch_size) steps (10 x 4 = 40 with
    PPO_KWARGS), but SB3 abandons it as soon as the KL to the rollout policy passes
    1.5 x target_kl. So this count shows what limited each update: a few steps = the KL cap
    stopped it quickly (each step was big); 40 = it ran every pass (each step was small, or
    the KL never reached the cap). SB3 itself only prints the epoch it stopped in, and only
    with verbose=1.

    Attributes:
        history: Steps taken by each finished update, oldest first (for tests and scripts).
    """


    def __init__(self) -> None:
        super().__init__()
        self.history: list[int] = []
        self._steps = 0
        self._epochs_seen = 0
        self._hook = None


    def _on_training_start(self) -> None:
        # PyTorch calls this hook after every optimizer.step(), i.e. once per gradient step.
        optimizer = self.model.policy.optimizer
        self._hook = optimizer.register_step_post_hook(self._count_step)

        # SB3 counts epochs run in _n_updates (it carries over on a resumed run).
        self._epochs_seen = self.model._n_updates


    def _count_step(self, optimizer, args, kwargs) -> None:
        """Hook: called by PyTorch after each optimizer step (arguments unused)."""
        self._steps += 1


    def _on_step(self) -> bool:
        return True


    def _on_rollout_start(self) -> None:
        # SB3 runs an update between one rollout and the next, so arriving here after the
        # first rollout means an update has just finished.
        self._record_if_updated()


    def _on_training_end(self) -> None:
        # The last update finishes after the last rollout.
        self._record_if_updated()
        self._hook.remove()


    def _record_if_updated(self) -> None:
        """Log the step count of the update that just finished (if one did) and reset it."""
        if self.model._n_updates == self._epochs_seen:
            return  # no update since the last check (this is the first rollout)

        self.history.append(self._steps)
        self.logger.record("train/grad_steps", self._steps)

        self._steps = 0
        self._epochs_seen = self.model._n_updates



class RunSaver(BaseCallback):
    """Every so often, save the full run (``save_run``), so it can be resumed after a crash.

    The training script also saves when it stops, but only if it gets the chance: a hard hang
    or power loss (v30_long, 2026-12-04, 52M steps lost) skips that. The per-evaluation
    checkpoints (EvalLogger) hold only the deployable actor, not the critic, optimizer and
    exploration noise a resume needs. Each save overwrites the last one in the run folder.
    """


    def __init__(self, run_dir: Path, every_steps: int = SAVE_EVERY) -> None:
        """Set up the saver.

        Args:
            run_dir: The run's folder; model.zip, vecnorm.pkl and config.json go there.
            every_steps: Save whenever this many more environment steps have passed.
        """
        super().__init__()
        self.run_dir = Path(run_dir)
        self.every_steps = every_steps
        self._next_save = every_steps


    def _on_training_start(self) -> None:
        # A resumed run starts at its saved step count: wait for the next multiple, as EvalLogger does.
        saves_already_passed = self.num_timesteps // self.every_steps
        self._next_save = (saves_already_passed + 1) * self.every_steps


    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next_save:
            self._next_save += self.every_steps
            save_run(self.model, self.model.get_env(), self.run_dir)

        return True



def eval_actuator(actuator_mode: str) -> Actuator:
    """The servo the in-training evaluation should use for a run with this servo model.

    A run on the ideal servo is judged on it; a run on the fitted or randomized servo is judged
    on the fitted one (the middle of the randomized ranges, and the closest to the real arm).

    Args:
        actuator_mode: One of env.ACTUATOR_MODES.

    Returns:
        The servo settings.
    """
    return IDEAL_ACTUATOR if actuator_mode == "ideal" else FITTED_ACTUATOR


class EvalLogger(BaseCallback):
    """Every so often, test the current policy the way it will be deployed, and log the results.

    The training curves average over noisy, partly impossible training targets, with
    exploration noise switched on. This evaluation instead runs the *deterministic* policy
    (through the same numpy PolicyController the real arm uses) on the first few problems of
    the fixed reach benchmark, from the home pose. TensorBoard gets ``eval/reached_pct``,
    ``eval/held_pct``, ``eval/median_final_mm``, ``eval/flips_per_s`` (thrashing) and
    ``eval/hand_swing_mm`` (how far the hand shakes in the last second, median over the episodes
    that reached; NaN if none did).

    It also traces two shapes (the level square and the overhead circle, one lap each) and logs
    their pictures to TensorBoard's Images tab, plus their RMS errors as ``eval/..._rms_mm``.

    The joint-sampled benchmark is front-heavy, so the same episodes also run on the first few
    problems of the voxel-sampled one (targets uniform over reachable space), logged as the same
    names under ``eval_voxel/``. Both groups also get ``reached_`` and ``held_front_pct`` /
    ``_behind_pct`` (targets in front of / behind the base; only 5 of the joint set's 50 are behind, so read
    behind-the-base progress from ``eval_voxel/``).
    """

    def __init__(
        self,
        every_steps: int = EVAL_EVERY,
        n_problems: int = EVAL_PROBLEMS,
        voxel_problems: int = VOXEL_EVAL_PROBLEMS,
        workdir: Path = Path("runs"),
        start: str = "home",
        speed: float = 1.0,
        actuator: Actuator = IDEAL_ACTUATOR,
    ):
        """Set up the evaluator.

        Args:
            every_steps: Evaluate whenever this many more environment steps have passed.
            n_problems: How many benchmark problems to run each time.
            voxel_problems: How many voxel-benchmark problems to run each time (0 = none).
            workdir: Folder for the exported policy (eval_policy.npz) and a copy of it per
                evaluation (checkpoints/<steps>.npz, e.g. 064000000.npz), so a good moment
                mid-training can be loaded in the playground or traced later.
            start: "home" or "random" start poses (see benchmark.START_POSES).
            speed: Target.speed for the episodes.
            actuator: Servo model of the evaluation arm (see eval_actuator).
        """
        super().__init__()
        self.every_steps = every_steps
        self.problems = load_benchmark()[:n_problems]
        self.voxel_problems = load_benchmark(VOXEL_BENCHMARK_PATH)[:voxel_problems]
        self.policy_path = Path(workdir) / "eval_policy.npz"
        self.checkpoint_dir = Path(workdir) / "checkpoints"
        self.start = start
        self.speed = speed
        self.actuator = actuator

        self.n_evals = 0
        self.last_results: dict = {}
        self.last_voxel_results: dict = {}
        self.last_figures: dict = {}
        self._next_eval = every_steps
        self._sim = None


    def _trace_pictures(self, policy: PolicyController) -> dict:
        """Trace the level square and the overhead circle; log their figures; return RMS errors."""
        overhead = SCENARIOS["overhead"]
        shapes = {
            "square_level": (square(np.array(DEFAULT_CENTER), DEFAULT_SIZE, 8.0, level=True),
                             np.array(DEFAULT_CENTER)),
            "overhead_circle": (circle(np.array(overhead["center"]), overhead["size"] / 2, 8.0),
                                np.array(overhead["center"])),
        }
        rms = {}

        for name, (shape, center) in shapes.items():
            self._sim.reset(HOME_Q)
            rows = run_trace(self._sim, policy, shape, period_s=8.0, laps=1)

            title = f"{name} @ {self.num_timesteps:,} steps"
            fig = trace_figure(rows, center, title, show_pitch=(name == "square_level"))
            # Images go to TensorBoard only (not to the text/CSV logs).
            self.logger.record(f"eval/{name}", LoggedFigure(fig, close=True),
                               exclude=("stdout", "log", "json", "csv"))
            self.last_figures[name] = fig

            errors = np.array([np.linalg.norm(row["err"][:3]) for row in rows])
            rms[f"{name}_rms_mm"] = 1000 * float(np.sqrt(np.mean(errors**2)))

        return rms


    def _on_training_start(self) -> None:
        # A resumed run starts at its saved step count (e.g. 160M), not 0. Without this, the
        # first check would find 2M, 4M, ... all "due" and evaluate once per step to catch up.
        evals_already_passed = self.num_timesteps // self.every_steps
        self._next_eval = (evals_already_passed + 1) * self.every_steps


    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next_eval:
            self._next_eval += self.every_steps
            self.evaluate()

        return True


    def _on_training_end(self) -> None:
        self.evaluate()
        self.logger.dump(self.num_timesteps)  # nothing else will write these final values


    def evaluate(self) -> dict:
        """Run the benchmark subset with the current policy and log the summary.

        Returns:
            The joint-benchmark summary (see eval_summary) plus the trace RMS errors. The voxel
            summary is kept in ``last_voxel_results``.
        """
        if self._sim is None:
            self._sim = SimArm(actuator=self.actuator)

        # Export exactly what deployment would use, and run it through the numpy controller.
        export_policy(self.model, self.model.get_env(), self.policy_path)
        policy = PolicyController(self._sim.kin, self.policy_path)

        # Keep this moment's policy (~300 KB). Zero-padded so the files sort by step count.
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.policy_path, self.checkpoint_dir / f"{self.num_timesteps:09d}.npz")

        results = eval_summary(self._run(policy, self.problems))
        results.update(self._trace_pictures(policy))
        voxel_results = {}
        if self.voxel_problems:
            voxel_results = eval_summary(self._run(policy, self.voxel_problems))

        for key, value in results.items():
            self.logger.record(f"eval/{key}", value)
        for key, value in voxel_results.items():
            self.logger.record(f"eval_voxel/{key}", value)

        self.n_evals += 1
        self.last_results = results
        self.last_voxel_results = voxel_results
        print(f"[eval @ {self.num_timesteps:,} steps] " +
              ", ".join(f"{k} {v:.1f}" for k, v in results.items()))
        if voxel_results:
            print("  [voxel] " + ", ".join(f"{k} {v:.1f}" for k, v in voxel_results.items()))

        return results


    def _run(self, policy: PolicyController, problems: list[Problem]) -> list[dict]:
        """Run problems with the evaluation's start and speed; one benchmark row each."""
        return [run_episode(self._sim, policy, problem, self.speed, i, self.start)
                for i, problem in enumerate(problems)]



def eval_summary(rows: list[dict]) -> dict:
    """Summarize benchmark rows the way the training evaluation logs them.

    Also used by ``apps/backfill_eval.py`` to add these numbers to finished runs.

    Args:
        rows: Results of ``benchmark.run_episode``, one per problem.

    Returns:
        reached_pct, held_pct, median_final_mm, flips_per_s, hand_swing_mm; plus
        reached_front_pct, reached_behind_pct, held_front_pct and held_behind_pct (target
        x >= 0 / < 0), median_t_reach_s (over reached episodes) and median_t_settle_s (over
        held ones); NaN where there are none.
    """
    # Swing and times only exist for some episodes; leave the others out of their medians.
    swings = [row["hand_swing_mm"] for row in rows if row["reached"]]
    t_reach = [row["time_to_reach_s"] for row in rows if row["reached"]]
    t_settle = [row["time_to_settle_s"] for row in rows if row["held"]]
    front = [row for row in rows if row["target_x"] >= 0]
    behind = [row for row in rows if row["target_x"] < 0]

    def median_or_nan(values: list[float]) -> float:
        return float(np.median(values)) if values else float("nan")

    def pct_or_nan(flags: list[bool]) -> float:
        return 100 * float(np.mean(flags)) if flags else float("nan")

    return {
        "reached_pct": pct_or_nan([row["reached"] for row in rows]),
        "held_pct": pct_or_nan([row["held"] for row in rows]),
        "reached_front_pct": pct_or_nan([row["reached"] for row in front]),
        "reached_behind_pct": pct_or_nan([row["reached"] for row in behind]),
        "held_front_pct": pct_or_nan([row["held"] for row in front]),
        "held_behind_pct": pct_or_nan([row["held"] for row in behind]),
        "median_final_mm": median_or_nan([row["final_pos_mm"] for row in rows]),
        "flips_per_s": median_or_nan([row["flips_per_s"] for row in rows]),
        "hand_swing_mm": median_or_nan(swings),
        "median_t_reach_s": median_or_nan(t_reach),
        "median_t_settle_s": median_or_nan(t_settle),
    }


def save_run(model: PPO, venv: VecNormalize, run_dir: Path) -> None:
    """Save everything needed to resume or deploy a run: model, normalization, reward version.

    Args:
        model: The PPO model.
        venv: Its VecNormalize environment.
        run_dir: Output folder (created if needed).
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    model.save(run_dir / "model.zip")
    venv.save(str(run_dir / "vecnorm.pkl"))

    weights = venv.get_attr("reward_weights")[0]
    reward = next(name for name, w in REWARDS.items() if w == weights)
    config = {
        "reward": reward,
        "obs_layout": venv.get_attr("obs_layout")[0],
        "action_mode": venv.get_attr("action_mode")[0],
        "squash": bool(venv.get_attr("squash")[0]),
        "near": bool(venv.get_attr("near")[0]),
        "raw_bound": float(venv.get_attr("raw_bound")[0]),
        "zero_bias": isinstance(model.policy, ZeroBiasPolicy),
        "limit_margin": float(venv.get_attr("limit_margin")[0]),
        "batch_size": int(model.batch_size),
        "behind_practice": float(venv.get_attr("behind_practice")[0]),
        "sampling": venv.get_attr("sampling")[0],
        "glides": bool(venv.get_attr("glides")[0]),
        "reachable": bool(venv.get_attr("reachable")[0]),
        "switch_as_time_limit": isinstance(venv.venv, TargetSwitchAsTimeLimit),
        "actuator": venv.get_attr("actuator_mode")[0],
        "clean_error": bool(venv.get_attr("clean_error")[0]),
        "adaptive_lr": isinstance(model, AdaptiveLRPPO),
    }
    (run_dir / "config.json").write_text(json.dumps(config))


def resume_run(
    run_dir: Path,
    n_workers: int = N_WORKERS,
    envs_per_worker: int = ENVS_PER_WORKER,
    device: str = DEVICE,
    reward: str | None = None,
    seed: int = 0,
    tensorboard_log: str | None = None,
    switch_as_time_limit: bool | None = None,
    actuator: str | None = None,
) -> tuple[PPO, VecNormalize]:
    """Load a saved run so training can continue from where it stopped.

    The number of environments may differ from the original run; the network, optimizer
    state, step counter and normalization statistics carry over. If the new reward adds
    critic-only entries the saved run didn't have (a streak reward on a run without one), the
    run is widened instead (see widen_saved_run).

    Args:
        run_dir: Folder written by save_run.
        n_workers: Worker processes for the continued run.
        envs_per_worker: Environments per worker.
        device: "cuda", "cpu" or "auto".
        reward: Reward version; None = the one the run was trained with.
        seed: Random seed for the new environments.
        tensorboard_log: Folder for TensorBoard logs, or None.
        switch_as_time_limit: Report target switches to PPO as time limits (see
            switch_time_limit.py); None = as the saved run did (off for runs before the
            option existed). Changing it changes only PPO's bookkeeping, not the env.
        actuator: Servo model (env.ACTUATOR_MODES); None = as the saved run ("ideal" for runs
            before the option existed). Changing it fine-tunes on a different simulated arm.

    Returns:
        ``(model, venv)`` ready for ``model.learn(..., reset_num_timesteps=False)``.
    """
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    if reward is None:
        reward = config["reward"]
    if switch_as_time_limit is None:
        switch_as_time_limit = config.get("switch_as_time_limit", False)
    if actuator is None:
        actuator = config.get("actuator", "ideal")

    # Does the new reward need critic-only entries the saved run's observation lacks?
    layout = config.get("obs_layout", "base")
    widening = (bool(critic_only_features(layout, REWARDS[reward]))
                and not critic_only_features(layout, REWARDS[config["reward"]]))

    venv = make_vec_env(n_workers, envs_per_worker, seed=seed, reward=reward,
                        vecnorm_path=None if widening else run_dir / "vecnorm.pkl",
                        obs_layout=layout,
                        action_mode=config.get("action_mode", "relative"),
                        squash=config.get("squash", False),
                        near=config.get("near", False),
                        raw_bound=config.get("raw_bound", RAW_ACTION_BOUND),
                        limit_margin=config.get("limit_margin", LIMIT_MARGIN),
                        behind_practice=config.get("behind_practice", 0.0),
                        sampling=config.get("sampling", "joint"),
                        glides=config.get("glides", True),
                        reachable=config.get("reachable", False),
                        switch_as_time_limit=switch_as_time_limit,
                        actuator=actuator,
                        clean_error=config.get("clean_error", False))
    # Load with the class it was trained with: PPO.load would quietly drop the adaptive rate.
    learner = AdaptiveLRPPO if config.get("adaptive_lr", False) else PPO
    if widening:
        return widen_saved_run(run_dir, learner, venv, device, tensorboard_log), venv

    model = learner.load(run_dir / "model.zip", env=venv, device=device,
                         tensorboard_log=tensorboard_log)

    return model, venv


def widen_saved_run(run_dir: Path, learner: type[PPO], venv: VecNormalize, device: str,
                    tensorboard_log: str | None) -> PPO:
    """Continue a saved run on an env whose observation adds critic-only entries.

    The saved model can't be loaded onto the wider observation directly, so a fresh model with
    the same settings is built on the new env and the saved one is copied in (see
    critic_only.widen_to_critic_only): the actor unchanged, the critic with a new zero-weight
    input, the step count and adaptive rate carried over.

    Args:
        run_dir: Folder written by save_run.
        learner: The saved run's class (PPO or AdaptiveLRPPO).
        venv: The new, wider environment (a fresh VecNormalize; its statistics get filled in).
        device: "cuda", "cpu" or "auto".
        tensorboard_log: Folder for TensorBoard logs, or None.

    Returns:
        The new model, ready for ``model.learn(..., reset_num_timesteps=False)``.
    """
    old = learner.load(run_dir / "model.zip", device=device)  # on its own, narrower observation
    with open(run_dir / "vecnorm.pkl", "rb") as f:
        old_venv = pickle.load(f)  # only its statistics are used

    same_settings = {
        "n_steps": old.n_steps,
        "batch_size": old.batch_size,
        "n_epochs": old.n_epochs,
        "ent_coef": old.ent_coef,
    }
    new = make_model(venv, tensorboard_log=tensorboard_log, device=device, sde=old.use_sde,
                     adaptive_lr=isinstance(old, AdaptiveLRPPO), **same_settings)
    widen_to_critic_only(old, old_venv, new, venv)

    return new


def export_policy(model: PPO, venv: VecNormalize, path: Path) -> None:
    """Save the actor network and observation normalization as plain numpy arrays.

    The actor is ``tanh(W0 x + b0) -> tanh(W1 . + b1) -> W2 . + b2`` (the action mean; at
    deployment we use the mean, not a random sample). Also saved: the observation layout, the
    action mode, whether the env squashed actions (tanh of the raw action) or clipped them, and
    whether it's a zero-bias policy (then the runtime subtracts the actor's output at zero
    error; ``error_idx`` says which inputs are the error). Critic-only entries (the streak)
    are left out of the saved statistics, so the file matches ``obs.policy_obs`` exactly.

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

    # The actor's inputs: all but any critic-only entries.
    critic_only = getattr(model.policy, "critic_only", {})
    keep = actor_indices(len(venv.obs_rms.mean), critic_only)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        obs_mean=venv.obs_rms.mean[keep],
        obs_var=venv.obs_rms.var[keep],
        epsilon=np.array(venv.epsilon),
        clip_obs=np.array(venv.clip_obs),
        n_layers=np.array(len(layers)),
        obs_layout=np.array(venv.get_attr("obs_layout")[0]),
        action_mode=np.array(venv.get_attr("action_mode")[0]),
        squash=np.array(bool(venv.get_attr("squash")[0])),
        raw_bound=np.array(float(venv.get_attr("raw_bound")[0])),
        zero_bias=np.array(isinstance(model.policy, ZeroBiasPolicy)),
        error_idx=error_indices(venv.get_attr("obs_layout")[0]),
        **arrays,
    )


def average_checkpoints(paths: list[Path], out: Path) -> None:
    """Average several exported policies (same network shape) into one policy file.

    Each weight matrix, bias and observation statistic is the element-wise mean over the files;
    the rest (layout, action mode, ...) comes from the last file. Averaging weights only works
    for checkpoints of one run close together in training, where the networks are still nearly
    the same function (here: the last ~20M steps of a run).

    Args:
        paths: Exported policy files (.npz, as export_policy writes), oldest first.
        out: Output .npz path.

    Raises:
        ValueError: If paths is empty.
    """
    if not paths:
        raise ValueError("no checkpoints to average")

    data = [np.load(path) for path in paths]
    merged = {key: data[-1][key] for key in data[-1].files}

    for key in merged:
        if key.startswith(AVERAGED_KEYS):
            # Keep the stored dtype (float32 weights stay float32).
            merged[key] = np.mean([d[key] for d in data], axis=0).astype(merged[key].dtype)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **merged)


def export_deployed_policy(model: PPO, venv: VecNormalize, run_dir: Path, name: str,
                           policy_dir: Path = Path("policies")) -> str:
    """Write the policies a finished run deploys: the averaged one, and the raw final one.

    ``<policy_dir>/<name>.npz`` is the average of the run's last AVERAGE_LAST checkpoints
    (``<run_dir>/checkpoints/``), the file the arm, the playground and the benchmarks use.
    ``<policy_dir>/<name>_final.npz`` is the model as training left it. A run with fewer than
    AVERAGE_LAST checkpoints (a short or test run) deploys the final model as is.

    Args:
        model: The trained PPO model.
        venv: Its VecNormalize wrapper.
        run_dir: The run folder (holds checkpoints/).
        name: Run name.
        policy_dir: Where policy files go.

    Returns:
        What <name>.npz holds, e.g. "average of 10 checkpoints, 622,000,128-640,000,000".
    """
    final = policy_dir / f"{name}_final.npz"
    export_policy(model, venv, final)

    # Checkpoint names are step counts, zero-padded; sort by number to be safe past 1e9.
    checkpoints = sorted((Path(run_dir) / "checkpoints").glob("*.npz"), key=lambda p: int(p.stem))
    last = checkpoints[-AVERAGE_LAST:]

    if len(last) < AVERAGE_LAST:
        shutil.copyfile(final, policy_dir / f"{name}.npz")
        return f"the final model (only {len(last)} checkpoints)"

    average_checkpoints(last, policy_dir / f"{name}.npz")

    return f"average of {len(last)} checkpoints, {int(last[0].stem):,}-{int(last[-1].stem):,}"
