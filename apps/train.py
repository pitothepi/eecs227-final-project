"""Train the PPO policy in simulation.

Example (from the repo root)::

    uv run python apps/train.py --steps 10_000_000 --name v1
    uv run tensorboard --logdir runs           # watch progress at http://localhost:6006

Continue an earlier run (here: v1's network, with its original reward, 40M more steps)::

    uv run python apps/train.py --resume runs/v1 --reward v1 --steps 40_000_000 --name v2a

Writes ``runs/<name>/model.zip`` (full SB3 model), ``runs/<name>/vecnorm.pkl`` (observation
normalization), ``runs/<name>/config.json`` (reward version), TensorBoard logs in
``runs/<name>/``, and the deployable numpy policy ``policies/<name>.npz``: the average of the last
10 evaluation checkpoints (``training.AVERAGE_LAST``), with the final model as is in
``policies/<name>_final.npz``. Ctrl-C stops early and still saves everything.

Read next: ``so101ik/training.py`` (what the model and environments are).
"""

import os

# One math-library thread per process: the 16 env worker processes plus the learner would otherwise
# each spawn a thread per core and fight over the CPU.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from stable_baselines3.common.callbacks import CallbackList  # noqa: E402

from so101ik.adaptive_lr import AdaptiveLRPPO  # noqa: E402
from so101ik.controllers import ACTION_MODES, RAW_ACTION_BOUND  # noqa: E402
from so101ik.critic_only import CriticOnlyPolicy  # noqa: E402
from so101ik.env import ACTUATOR_MODES, DEFAULT_REWARD, REWARDS, SAMPLING_MODES  # noqa: E402
from so101ik.obs import OBS_LAYOUTS  # noqa: E402
from so101ik.sampling import LIMIT_MARGIN  # noqa: E402
from so101ik.training import (  # noqa: E402
    DEVICE,
    ENVS_PER_WORKER,
    EvalLogger,
    GradStepLogger,
    N_WORKERS,
    PPO_KWARGS,
    RunSaver,
    SuccessLogger,
    eval_actuator,
    export_deployed_policy,
    make_model,
    make_vec_env,
    resume_run,
    save_run,
    set_lr_decay,
)
from so101ik.switch_time_limit import TargetSwitchAsTimeLimit  # noqa: E402
from so101ik.zero_bias import ZeroBiasPolicy, ZeroErrorSync  # noqa: E402

#: Threads torch may use for the gradient updates. Measured: 4 -> 5,500 steps/s end to end,
#: 12 -> 4,300 (our matrices are small, so coordinating more threads costs more than it saves).
TORCH_THREADS = 4


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--steps", type=int, default=10_000_000, help="total environment steps")
    p.add_argument("--workers", type=int, default=N_WORKERS, help="worker processes")
    p.add_argument("--envs-per-worker", type=int, default=ENVS_PER_WORKER)
    p.add_argument("--name", required=True, help="run name (folder under runs/)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=DEVICE, help='"auto" (GPU if available), "cuda" or "cpu"')
    p.add_argument("--reward", choices=list(REWARDS), default=None,
                   help=f"reward version (default {DEFAULT_REWARD}, or the resumed run's)")
    p.add_argument("--obs", choices=list(OBS_LAYOUTS), default="base",
                   help="observation layout (see so101ik/obs.py); ignored when resuming")
    p.add_argument("--action-mode", choices=list(ACTION_MODES), default="relative",
                   help="how actions become joint steps (see controllers.ACTION_MODES); "
                        "ignored when resuming")
    p.add_argument("--sde", action="store_true",
                   help="gSDE exploration (see training.SDE_POLICY_KWARGS)")
    p.add_argument("--squash", action="store_true",
                   help="env executes tanh(raw action), effort cost on raw (see controllers.RAW_ACTION_BOUND); "
                        "ignored when resuming")
    p.add_argument("--near", action="store_true",
                   help="close-in practice: some hold targets a few cm from the arm (see "
                        "sampling.P_NEAR); ignored when resuming")
    p.add_argument("--raw-bound", type=float, default=RAW_ACTION_BOUND,
                   help="bound on the raw (pre-tanh) action with --squash (see "
                        "controllers.RAW_ACTION_BOUND); ignored when resuming")
    p.add_argument("--zero-bias", action="store_true",
                   help="zero-bias policy: action exactly 0 at zero pose error (see "
                        "so101ik/zero_bias.py); ignored when resuming")
    p.add_argument("--batch-size", type=int, default=PPO_KWARGS["batch_size"],
                   help="PPO minibatch: transitions averaged per gradient step. Scale it with "
                        "the rollout (workers x envs x n_steps) to keep the steps per update; "
                        "ignored when resuming")
    p.add_argument("--limit-margin", type=float, default=LIMIT_MARGIN,
                   help="fraction of each joint's range that training start poses and targets "
                        "come from (see sampling.LIMIT_MARGIN; the benchmark always uses the "
                        "default); ignored when resuming")
    p.add_argument("--behind-practice", type=float, default=0.0,
                   help="probability that an episode starts with the arm leaning back past the "
                        "base axis, holding a near target (see env.ReachEnv); ignored when resuming")
    p.add_argument("--sampling", choices=SAMPLING_MODES, default="joint",
                   help="how start poses and far targets are drawn: uniformly in joint space, or "
                        "from the voxel-balanced pose pool (evens out targets per litre; see "
                        "sampling.load_pose_pool); ignored when resuming")
    p.add_argument("--no-glides", action="store_true",
                   help="no gliding (tracking) segments: every target is jump-and-hold; "
                        "ignored when resuming")
    p.add_argument("--reachable", action="store_true",
                   help="give each jump-and-hold target time to arrive first: 1.5x the fastest "
                        "travel time plus the usual hold (see sampling.TRAVEL_SLACK); ignored "
                        "when resuming")
    p.add_argument("--clean-error", action="store_true",
                   help="measure the pose error (and its tanh views) on the noise-free joints, "
                        "so the reading noise only reaches the joint channels (as PolicyIK); "
                        "see env.ReachEnv; ignored when resuming")
    p.add_argument("--adaptive-lr", action="store_true",
                   help="adapt the learning rate to each minibatch's KL (RSL-RL's scheme, as "
                        "PolicyIK) instead of a constant rate with a KL early stop; runs all "
                        "passes (see so101ik/adaptive_lr.py). Ignored when resuming (the saved "
                        "run decides)")
    p.add_argument("--lr-decay-start", type=int, default=None,
                   help="step count (the run's own, e.g. 260000000) at which the learning rate "
                        "starts falling linearly from 3e-4 to 0 (see training.LinearDecay); "
                        "default: constant. Give the same numbers again when resuming")
    p.add_argument("--lr-decay-steps", type=int, default=None,
                   help="steps over which the learning rate falls to 0 (with --lr-decay-start)")
    p.add_argument("--ent-coef", type=float, default=None,
                   help="entropy bonus: a steady push to keep the action noise from shrinking. "
                        "sigma settles where the reward's push down balances it (measured on "
                        "v22_long: ~0.005 settles near 0.012-0.014, 0.01 near 0.017). Default: "
                        "PPO_KWARGS's 0 for a new run, the saved value when resuming")
    p.add_argument("--switch-as-time-limit", action=argparse.BooleanOptionalAction, default=None,
                   help="report each target switch to PPO as a time limit, so the value "
                        "estimate ends at the old target and the random next target stops "
                        "adding noise (see so101ik/switch_time_limit.py). Default: off for a "
                        "new run, the saved setting when resuming (this one may be changed "
                        "on resume)")
    p.add_argument("--actuator", choices=ACTUATOR_MODES, default=None,
                   help="servo model of the simulated arm (see so101ik/actuator.py): ideal = as "
                        "vendored, fitted = fitted to the real arm, randomized = a new servo "
                        "around the fit every episode. Default: ideal for a new run, the saved "
                        "one when resuming (this one may be changed on resume)")
    p.add_argument("--resume", type=Path, default=None,
                   help="continue training a saved run (e.g. runs/v1); --steps are then *extra* steps")

    args = p.parse_args()
    if (args.lr_decay_start is None) != (args.lr_decay_steps is None):
        p.error("--lr-decay-start and --lr-decay-steps go together")
    if args.adaptive_lr and args.lr_decay_start is not None:
        p.error("--adaptive-lr sets its own rate; it can't be combined with --lr-decay-*")

    return args


def describe_lr(model) -> str:
    """How the model's learning rate behaves, for the startup line."""
    if isinstance(model, AdaptiveLRPPO):
        return (f"adaptive (now {model.adaptive_lr:.3g}, KL target {model.desired_kl}, "
                f"{model.n_epochs} passes, no KL stop)")

    return f"{model.learning_rate} constant"


def main() -> None:
    args = parse_args()
    torch.set_num_threads(TORCH_THREADS)
    run_dir = Path("runs") / args.name

    if args.resume is not None:
        model, venv = resume_run(args.resume, args.workers, args.envs_per_worker, args.device,
                                 reward=args.reward, seed=args.seed, tensorboard_log=str(run_dir),
                                 switch_as_time_limit=args.switch_as_time_limit,
                                 actuator=args.actuator)
    else:
        venv = make_vec_env(args.workers, args.envs_per_worker, seed=args.seed,
                            reward=args.reward or DEFAULT_REWARD, obs_layout=args.obs,
                            action_mode=args.action_mode, squash=args.squash, near=args.near,
                            raw_bound=args.raw_bound, limit_margin=args.limit_margin,
                            behind_practice=args.behind_practice, sampling=args.sampling,
                            glides=not args.no_glides, reachable=args.reachable,
                            switch_as_time_limit=bool(args.switch_as_time_limit),
                            actuator=args.actuator or "ideal", clean_error=args.clean_error)
        model = make_model(venv, tensorboard_log=str(run_dir), device=args.device, sde=args.sde,
                           zero_bias=args.zero_bias, adaptive_lr=args.adaptive_lr,
                           seed=args.seed, batch_size=args.batch_size)

    lr_note = describe_lr(model)
    if args.lr_decay_start is not None:
        if isinstance(model, AdaptiveLRPPO):
            raise SystemExit("this run adapts its own learning rate; drop --lr-decay-*")

        set_lr_decay(model, args.steps, args.lr_decay_start, args.lr_decay_steps)
        lr_note = (f"{model.learning_rate} decaying to 0 from step {args.lr_decay_start:,} "
                   f"over {args.lr_decay_steps:,}")

    if args.ent_coef is not None:
        model.ent_coef = args.ent_coef

    reward = venv.get_attr("reward_weights")[0]
    critic_only = "none"
    if isinstance(model.policy, CriticOnlyPolicy):
        critic_only = model.policy.mlp_extractor.describe()
    print(f"training on {model.device}, {venv.num_envs} envs, obs {venv.get_attr('obs_layout')[0]}, "
          f"actions {venv.get_attr('action_mode')[0]}, squash {venv.get_attr('squash')[0]}, "
          f"near {venv.get_attr('near')[0]}, raw bound {venv.get_attr('raw_bound')[0]}, "
          f"gSDE {model.use_sde}, zero-bias {isinstance(model.policy, ZeroBiasPolicy)}, "
          f"minibatch {model.batch_size}, joint margin {venv.get_attr('limit_margin')[0]}, "
          f"behind practice {venv.get_attr('behind_practice')[0]}, "
          f"sampling {venv.get_attr('sampling')[0]}, glides {venv.get_attr('glides')[0]}, "
          f"reachable {venv.get_attr('reachable')[0]}, "
          f"switch as time limit {isinstance(venv.venv, TargetSwitchAsTimeLimit)}, "
          f"actuator {venv.get_attr('actuator_mode')[0]}, "
          f"clean error {venv.get_attr('clean_error')[0]}, "
          f"critic-only inputs: {critic_only}, "
          f"lr {lr_note}, entropy bonus {model.ent_coef}, "
          f"starting at step {model.num_timesteps:,}, "
          f"reward {reward}", flush=True)

    # Callbacks: training-time averages every rollout, the gradient steps each update took
    # ("train/grad_steps"), a deterministic benchmark eval every EVAL_EVERY steps (TensorBoard
    # "eval/..." graphs), a resumable save every SAVE_EVERY steps (in case the machine dies),
    # and, for a zero-bias policy, keeping its "zero error" input in step with the
    # normalization (does nothing otherwise).
    run_dir.mkdir(parents=True, exist_ok=True)
    # The evaluation runs on the servo being trained on (the fitted one for a randomized run).
    evaluator = EvalLogger(workdir=run_dir, actuator=eval_actuator(venv.get_attr("actuator_mode")[0]))
    callbacks = CallbackList([ZeroErrorSync(), SuccessLogger(), GradStepLogger(), evaluator,
                              RunSaver(run_dir)])

    try:
        model.learn(total_timesteps=args.steps, callback=callbacks, tb_log_name="ppo",
                    reset_num_timesteps=args.resume is None)
    except KeyboardInterrupt:
        print("\nstopped early; saving what we have")
    finally:
        save_run(model, venv, run_dir)
        deployed = export_deployed_policy(model, venv, run_dir, args.name)
        venv.close()

    print(f"saved {run_dir}/, policies/{args.name}.npz ({deployed}) "
          f"and policies/{args.name}_final.npz (the final model)")


if __name__ == "__main__":
    main()
