# CLAUDE.md

EECS 221 final project: compare a Jacobian damped-least-squares (DLS) IK controller with a PPO
policy trained in MuJoCo, on a LeRobot SO-101 arm. Spec: `docs/superpowers/specs/`, plan:
`docs/superpowers/plans/`.

## Code style: written to be learned from and hand-edited

The author is new to RL and will read and modify this code by hand.

- Every module starts with a docstring of a few sentences: what it is for, how it fits the
  system, and what to read next.
- Every public function, class and method has a Google-style docstring (`Args:`, `Returns:`,
  `Raises:` where relevant). Each argument and return value states its **shape and units**
  (e.g. `q: Joint angles, shape (5,), radians, sim convention.`).
- Comments explain *why*, and point to the math where useful. RL-specific ideas get a one- or
  two-line plain-English comment where they appear.
- Tunable constants are UPPER_CASE at the top of their module, each with a comment saying what
  it does and what happens if it goes up or down.
- Keep it simple: plain functions and small classes, type hints throughout, no metaprogramming,
  no clever one-liners. Inheritance where it makes sense (e.g. subclassing a framework class
  such as SB3's policy); for our own interfaces prefer `typing.Protocol` over base classes.
  Prefer clear and explicit to short. Functions stay under about 40 lines.
- Tests are documentation too: each test has a one-line docstring stating the behaviour it pins.
- **Whitespace** (the author finds dense code hard to read): one blank line separates logical
  steps *within* a function (gather inputs / compute / return); **two** blank lines separate
  functions, methods and classes (including methods inside a class, unlike PEP 8). Put a short
  comment heading each step that isn't obvious, split dense one-liners into named intermediate
  steps, and write dicts with one key per line. This is a feel, not a rule: do what reads best.

## Hard rules

- Runtime modules (`kinematics`, `controllers`, `obs`, `arm`, `gamepad`, `trajectories`, `loop`,
  `pairs`, `keys`, `ticks`, `operator_session`)
  must not import `mujoco`, `torch`, `gymnasium` or `stable_baselines3`, even transitively
  (`tests/test_imports.py` enforces this). They must run on native Windows ARM.
- Joint order everywhere: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll.
  The gripper is held fixed.
- Controllers output Δq, which is added to the commanded target `q_cmd`, never to measured `q`.

## Training log

Every policy training run gets an entry in `docs/training-log.md`, using the template the
existing entries follow. Write the goal, changes vs. the parent run, and config **before**
launching. Fill in results (training curves and reach benchmark), observations, problems and
next steps **after** it finishes. Infrastructure problems that cost time go in its
"Infrastructure notes" section. Keep it honest: record failures and wrong hypotheses too.
When a run shows a new pattern in the TensorBoard graphs (a failure mode, or a metric that
behaves surprisingly), add it to "Patterns seen so far" in `docs/tensorboard-guide.md`.

## Commands

- `uv sync --extra sim` — install everything (WSL2).
- `uv run pytest -q` — run tests.
