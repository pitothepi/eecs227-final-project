"""How big should a "streak" bonus for staying on target be? Measured on v32's own checkpoints.

The idea (2026-12-05): each tick inside tolerance pays a bonus that grows with the number of
consecutive ticks inside, and drops back to the start when the hand leaves (or the target
switches). Here, ramp length K ticks and scale b:

    bonus = b * min(k, K) / K        k = consecutive in-tolerance ticks, this one included

v32 drifted from holding still (~300-340M, eval held ~70%) to hovering (~460-490M, eval held
~45%) because the current reward paid the hoverer more (training reward -481 -> -440). A
streak bonus fixes that if the still checkpoints earn more bonus than the hoverers by more
than the hoverers' lead on the rest of the reward. This runs checkpoints from each stretch in
v32's exact training environment (voxel targets, switches, randomized servo, the same noise),
deterministically, on the same seeds, records every tick's reward and in-tolerance flag, and
works the bonus out afterwards for any b and K:

    break-even b = (base reward lead of the hoverer) / (streak-sum lead of the still one)

Caveats: static (a policy trained with the bonus would change); deterministic actions, where
training adds exploration noise; single checkpoints, 3 per stretch.

Usage (from the repo root):
    python runs/analysis/review-2026-11-26/streak_scale/streak_scale.py
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from so101ik.controllers import PolicyController  # noqa: E402
from so101ik.env import ReachEnv  # noqa: E402

#: v32's environment, as its startup line reports (v31's differs only in sampling joint +
#: behind practice 0.25).
V32_ENV = {
    "reward": "v3_hold",
    "obs_layout": "multi_w_fine",
    "action_mode": "expo",
    "squash": True,
    "near": True,
    "limit_margin": 1.0,
    "sampling": "voxel",
    "glides": False,
    "reachable": True,
    "actuator": "randomized",
    "clean_error": True,
}

#: Stretches to compare: name -> (run, checkpoint steps in millions).
STRETCHES = {
    "v32 still (300-340M)": ("v32", [310, 320, 330]),
    "v32 hover (460-490M)": ("v32", [460, 470, 480]),
    "v32 late (550-566M)": ("v32", [550, 558, 566]),
    "v31 (540M), for reference": ("v31", [530, 540, 550]),
}

#: Episodes per checkpoint (15 s each), on seeds 0..N-1 for every checkpoint (paired).
N_EPISODES = 480

#: Ramp lengths to try, ticks (30 = 1 s, the length "held" checks).
RAMPS = (10, 30, 60)

#: Bootstrap resamples for the break-even interval.
BOOT = 2000

RUNS = Path(__file__).resolve().parents[3]


def checkpoint(run: str, millions: int) -> Path:
    """The saved checkpoint nearest a step count."""
    paths = sorted((RUNS / run / "checkpoints").glob("*.npz"))
    return min(paths, key=lambda path: abs(int(path.stem) - millions * 1_000_000))


def raw_action(policy: PolicyController, obs: np.ndarray) -> np.ndarray:
    """The policy's deterministic raw (pre-squash) action, as PolicyController.act computes it."""
    mean = policy.network_mean(obs)

    if policy.zero_bias:
        at_zero_error = obs.copy()
        at_zero_error[policy.error_idx] = 0.0
        mean = mean - policy.network_mean(at_zero_error)

    return np.clip(mean, -policy.raw_bound, policy.raw_bound)


def episode_stats(env: ReachEnv, policy: PolicyController, seed: int) -> dict:
    """One training episode: total reward, and the streak sums for each ramp length."""
    obs, _ = env.reset(seed=seed)
    streak_sums = {ramp: 0.0 for ramp in RAMPS}
    total, k, in_tol = 0.0, 0, 0

    while True:
        obs, reward, _, truncated, info = env.step(raw_action(policy, obs))
        total += reward

        # The streak: grows while inside, restarts on leaving and on a target switch.
        k = k + 1 if info["success"] else 0
        in_tol += info["success"]
        for ramp in RAMPS:
            streak_sums[ramp] += min(k, ramp) / ramp
        if "segment_end_obs" in info:
            k = 0

        if truncated:
            break

    return {"reward": total, "in_tol": in_tol, **{f"S{ramp}": s for ramp, s in streak_sums.items()}}


def run_job(job: tuple[str, str, int]) -> tuple[str, list[dict]]:
    """All episodes for one checkpoint."""
    name, run, millions = job
    env = ReachEnv(**V32_ENV)
    policy = PolicyController(env.sim.kin, checkpoint(run, millions))

    return name, [episode_stats(env, policy, seed) for seed in range(N_EPISODES)]


def stack(results: list[tuple[str, list[dict]]]) -> dict:
    """name -> {column: array over (checkpoint, episode), shape (3 * N_EPISODES,)}."""
    out = {}
    for name, episodes in results:
        for column in episodes[0]:
            values = [episode[column] for episode in episodes]
            out.setdefault(name, {}).setdefault(column, []).extend(values)

    return {name: {c: np.array(v) for c, v in cols.items()} for name, cols in out.items()}


def break_even(still: dict, hover: dict, ramp: int, rng: np.random.Generator) -> str:
    """Scale b at which still and hover earn the same, with a paired bootstrap interval."""
    d_reward = hover["reward"] - still["reward"]       # the hoverer's lead without the bonus
    d_streak = still[f"S{ramp}"] - hover[f"S{ramp}"]   # the still one's lead in streak sum
    point = d_reward.mean() / d_streak.mean()

    boot = []
    for _ in range(BOOT):
        i = rng.integers(0, len(d_reward), len(d_reward))
        boot.append(d_reward[i].mean() / d_streak[i].mean())
    low, high = np.percentile(boot, [2.5, 97.5])

    return f"{point:6.2f} [{low:.2f}, {high:.2f}]"


def main() -> None:
    jobs = [(name, run, m) for name, (run, steps) in STRETCHES.items() for m in steps]
    with Pool(min(6, len(jobs))) as pool:
        data = stack(pool.map(run_job, jobs))

    print(f"v32's training env, deterministic, {N_EPISODES} episodes x 3 checkpoints per stretch")
    print(f"{'stretch':28s} {'reward/ep':>10s} {'in-tol ticks':>12s} "
          + " ".join(f"{'streak sum K=' + str(r):>16s}" for r in RAMPS))
    for name, d in data.items():
        print(f"{name:28s} {d['reward'].mean():10.1f} {d['in_tol'].mean():12.1f} "
              + " ".join(f"{d[f'S{r}'].mean():16.1f}" for r in RAMPS))

    rng = np.random.default_rng(0)
    still = data["v32 still (300-340M)"]
    print("\nbreak-even scale b (per tick at full streak) [95% CI], still vs:")
    for other in ("v32 hover (460-490M)", "v32 late (550-566M)"):
        cells = "   ".join(f"K={r}: {break_even(still, data[other], r, rng)}" for r in RAMPS)
        print(f"  {other:24s} {cells}")


if __name__ == "__main__":
    main()
