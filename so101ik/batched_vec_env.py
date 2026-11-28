"""Run many environments in a few worker processes, several per process.

**Why this exists.** SB3's ``SubprocVecEnv`` puts one environment in each process and steps
them in lockstep: send every worker its action, wait for every reply. Under WSL each of those
message round trips costs ~2 ms, while one physics step of our env costs only ~0.3 ms. So the
CPU sat mostly idle (~22%) waiting on messages: ~4,000 steps/s from an 18-core machine.

Here each worker owns ``envs_per_worker`` environments and steps them all for one message, which
spreads the messaging cost over several env steps. It behaves exactly like SB3's simple
``DummyVecEnv`` (same seeding, same automatic reset at episode end), which the tests check.

Read next: ``training.py`` (where it's used).
"""

import multiprocessing as mp
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

#: How worker processes start. "fork" (Linux) copies this process: fast, and the workers share
#: the already-loaded MuJoCo model. Windows has no fork, so there each worker is a fresh Python
#: ("spawn") that re-imports everything and loads its own model copy (~100 MB per worker,
#: a few seconds at startup). The env factory must then be picklable (a class or a
#: functools.partial of one, as training.py passes).
START_METHOD = "fork" if "fork" in mp.get_all_start_methods() else "spawn"


def _step_one(env: gym.Env, action: np.ndarray) -> tuple:
    """Step one env using SB3's conventions (auto-reset; final obs kept in info)."""
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

    # Tell SB3 a timeout isn't a real ending, so it still counts the value of the future.
    info["TimeLimit.truncated"] = truncated and not terminated

    if done:
        info["terminal_observation"] = obs
        obs, _ = env.reset()

    return obs, reward, done, info


def _worker(remote, env_fn: Callable[[], gym.Env], n_envs: int) -> None:
    """Worker process loop: own n_envs environments, obey commands from the main process."""
    envs = [env_fn() for _ in range(n_envs)]

    while True:
        command, data = remote.recv()

        if command == "step":
            remote.send([_step_one(env, action) for env, action in zip(envs, data)])
        elif command == "reset":
            remote.send([env.reset(seed=seed, options=opts)[0] for env, (seed, opts) in zip(envs, data)])
        elif command == "get_attr":
            remote.send([getattr(env, data) for env in envs])
        elif command == "set_attr":
            name, value = data
            for env in envs:
                setattr(env, name, value)
            remote.send(None)
        elif command == "call":
            name, args, kwargs = data
            remote.send([getattr(env, name)(*args, **kwargs) for env in envs])
        elif command == "close":
            for env in envs:
                env.close()
            remote.close()
            return


class BatchedSubprocVecEnv(VecEnv):
    """``n_workers`` processes x ``envs_per_worker`` environments, stepped in lockstep.

    Env i lives in worker ``i // envs_per_worker``.
    """

    def __init__(self, env_fn: Callable[[], gym.Env], n_workers: int, envs_per_worker: int):
        """Start the worker processes.

        Args:
            env_fn: Function (or class) that creates one environment.
            n_workers: Number of worker processes.
            envs_per_worker: Environments in each worker. More = less messaging per env step,
                but a slower round trip (each worker steps its envs one after another).
        """
        self.envs_per_worker = envs_per_worker

        # Build one env here first: it reads the spaces, and it loads anything the env caches per
        # process (like sim.shared_model) BEFORE forking, so the workers share that memory
        # instead of each loading their own copy. It also builds any on-disk cache (the voxel
        # pose pool) once, here, before the workers want it.
        probe = env_fn()

        context = mp.get_context(START_METHOD)
        self.remotes, self.processes = [], []

        for _ in range(n_workers):
            parent_end, child_end = context.Pipe()
            process = context.Process(target=_worker, args=(child_end, env_fn, envs_per_worker),
                                      daemon=True)  # daemon: dies with the main process
            process.start()
            child_end.close()
            self.remotes.append(parent_end)
            self.processes.append(process)

        super().__init__(n_workers * envs_per_worker, probe.observation_space, probe.action_space)
        probe.close()
        self._closed = False

        # Which workers still owe us the reply to a "step". Normally none between calls, but a
        # Ctrl-C while waiting for replies leaves some unread; they must be discarded before any
        # other command, or that command would read a stale step result as its answer.
        self._step_reply_pending = [False] * n_workers


    def _chunks(self, items: list) -> list[list]:
        """Split a per-env list into one list per worker."""
        k = self.envs_per_worker
        return [items[i * k:(i + 1) * k] for i in range(len(self.remotes))]


    def _gather(self) -> list:
        """Receive one reply from every worker and flatten them into a per-env list."""
        items = []
        for i, remote in enumerate(self.remotes):
            items.extend(remote.recv())
            self._step_reply_pending[i] = False

        return items


    def _discard_stale_step_replies(self) -> None:
        """Read and throw away step replies left unread by an interrupted step_wait."""
        for i, remote in enumerate(self.remotes):
            if self._step_reply_pending[i]:
                remote.recv()
                self._step_reply_pending[i] = False


    def step_async(self, actions: np.ndarray) -> None:
        """Send each worker the actions for its environments."""
        self._discard_stale_step_replies()

        for i, (remote, chunk) in enumerate(zip(self.remotes, self._chunks(list(actions)))):
            remote.send(("step", chunk))
            self._step_reply_pending[i] = True


    def step_wait(self):
        """Collect the results: (obs, rewards, dones, infos) for all environments."""
        obs, rewards, dones, infos = zip(*self._gather())

        return (
            np.stack(obs),
            np.array(rewards, dtype=np.float32),
            np.array(dones, dtype=bool),
            list(infos),
        )


    def reset(self) -> np.ndarray:
        """Reset every environment (using any seeds set with ``seed()``)."""
        self._discard_stale_step_replies()
        seeds_and_options = list(zip(self._seeds, self._options))

        for remote, chunk in zip(self.remotes, self._chunks(seeds_and_options)):
            remote.send(("reset", chunk))
        obs = self._gather()

        self._reset_seeds()  # seeds apply to one reset only, as in SB3
        self._reset_options()

        return np.stack(obs)


    def close(self) -> None:
        """Stop every worker process."""
        if self._closed:
            return

        self._discard_stale_step_replies()
        for remote in self.remotes:
            remote.send(("close", None))
        for process in self.processes:
            process.join()

        self._closed = True


    def get_attr(self, attr_name: str, indices=None) -> list[Any]:
        """Read an attribute from each (selected) environment."""
        self._discard_stale_step_replies()
        for remote in self.remotes:
            remote.send(("get_attr", attr_name))

        return self._select(self._gather(), indices)


    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        """Set an attribute on every environment (per-env selection isn't needed here)."""
        self._discard_stale_step_replies()
        for remote in self.remotes:
            remote.send(("set_attr", (attr_name, value)))
        for remote in self.remotes:
            remote.recv()


    def env_method(self, method_name: str, *args, indices=None, **kwargs) -> list[Any]:
        """Call a method on each (selected) environment."""
        self._discard_stale_step_replies()
        for remote in self.remotes:
            remote.send(("call", (method_name, args, kwargs)))

        return self._select(self._gather(), indices)


    def env_is_wrapped(self, wrapper_class, indices=None) -> list[bool]:
        """Our environments are never wrapped (VecMonitor wraps this whole VecEnv instead)."""
        return self._select([False] * self.num_envs, indices)


    def _select(self, values: list, indices) -> list:
        """Pick the entries for the requested env indices (all of them if None)."""
        if indices is None:
            return values

        if isinstance(indices, int):
            indices = [indices]

        return [values[i] for i in indices]
