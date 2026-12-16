"""The pair evaluation: the schedule, the scripted resets, and the operator's pause menu."""

import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from so101ik.actuator import FITTED_ACTUATOR
from so101ik.benchmark import EPISODE_TICKS
from so101ik.controllers import make_controller
from so101ik.kinematics import HOME_Q
from so101ik.pairs import load_pairs, make_schedule, reset_to, run_leg, unevenness
from so101ik.sim import SimArm

APPS = Path(__file__).resolve().parent.parent / "apps"


def load_app(name: str):
    """Import a script from apps/ as a module."""
    spec = importlib.util.spec_from_file_location(name, APPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


class ScriptedKeys:
    """Stands in for KeyReader: presses the given keys at the given polls, then answers the menu."""


    def __init__(self, press_space_at: set[int], answers: str):
        self.press_space_at = press_space_at
        self.answers = list(answers)
        self.polls = 0


    def __enter__(self):
        return self


    def __exit__(self, *exc_info):
        pass


    def poll(self):
        self.polls += 1
        return " " if self.polls in self.press_space_at else None


    def wait(self, allowed: str) -> str:
        return self.answers.pop(0)


def no_pause() -> None:
    """A check that never pauses."""


@pytest.mark.parametrize("names", [["a", "b", "c", "d", "e"], ["a", "b", "c", "d"]])
def test_every_controller_gets_both_directions_of_every_pair(names):
    """Odd or even number of controllers: each does A->B and B->A once per pair, and legs alternate."""
    legs = make_schedule(6, names)

    assert Counter((leg.pair, leg.controller, leg.start) for leg in legs) == Counter(
        (pair, name, start) for pair in range(6) for name in names for start in (0, 1))
    for before, after in zip(legs, legs[1:]):
        assert after.start == before.goal or after.pair != before.pair


def test_fewer_pairs_is_a_prefix_of_the_same_schedule():
    """Running 1 pair first and all of them later does the same legs, so a session can be extended."""
    assert make_schedule(5, ["a", "b"])[:4] == make_schedule(1, ["a", "b"])


def test_committed_pairs_are_reachable_by_construction():
    """Each end's joint pose is inside the limits and gives exactly that end's target."""
    kin = SimArm().kin

    for pair in load_pairs():
        for q, target in zip(pair.q, pair.targets):
            assert np.all(q >= kin.q_lo) and np.all(q <= kin.q_hi)
            np.testing.assert_allclose(kin.pose_error(q, target), 0.0, atol=1e-9)


def test_committed_pairs_ask_for_the_whole_pose():
    """Every target is reachable, so pitch and roll count in full in all of them."""
    for pair in load_pairs():
        for target in pair.targets:
            assert (target.w_pitch, target.w_roll) == (1.0, 1.0)


def test_unevenness_is_zero_only_when_every_slice_has_its_share():
    """Five equal slices per axis: one end in each scores 0, all ends in one slice scores high."""
    edges = np.tile(np.array([[0.2], [0.4], [0.6], [0.8]]), (1, 3))
    spread = np.tile(np.array([[0.1], [0.3], [0.5], [0.7], [0.9]]), (1, 3))

    assert unevenness(spread, edges) == 0.0
    assert unevenness(np.full((5, 3), 0.1), edges) == 3 * (4**2 + 4 * 1**2)


def test_reset_reaches_the_start_pose_from_anywhere():
    """From far away and from close by, the scripted reset ends at the pose (within servo sag)."""
    arm = SimArm(actuator=FITTED_ACTUATOR)

    for pair in load_pairs()[:5]:
        for q_start in pair.q:
            reset_to(arm, q_start, no_pause)
            assert np.max(np.abs(arm.read_q() - q_start)) < np.deg2rad(6)


def test_run_leg_scores_a_full_uninterrupted_leg():
    """The row says which leg it was and has every column the app saves; the log has every tick."""
    app = load_app("eval_pairs")
    arm = SimArm(actuator=FITTED_ACTUATOR)
    leg = make_schedule(1, ["fitted"])[0]

    row, ticks = run_leg(arm, make_controller("fitted", arm.kin), load_pairs()[0], leg, 1.0, no_pause)

    assert list(row) == app.COLUMNS
    assert len(ticks) == EPISODE_TICKS
    assert (row["pair"], row["start"], row["goal"], row["status"]) == (0, "A", "B", "ok")


@pytest.mark.parametrize("answer, status", [("s", "skipped"), ("f", "failed")])
def test_space_then_skip_or_fail(answer, status):
    """Space in the middle of a leg abandons it; S leaves it out, F counts it as not held."""
    app = load_app("eval_pairs")
    arm = SimArm(q0=HOME_Q, actuator=FITTED_ACTUATOR)
    keys = ScriptedKeys(press_space_at={200}, answers=answer)
    leg = make_schedule(1, ["fitted"])[0]

    row, ticks = app.finish_leg(arm, make_controller("fitted", arm.kin), load_pairs()[0], leg, 1.0, keys)

    assert row["status"] == status and ticks == []
    assert row.get("held") == (False if status == "failed" else None)


def test_space_then_space_redoes_the_leg_from_its_start():
    """After a pause the leg is run again in full, so a scored leg never has a pause in it."""
    app = load_app("eval_pairs")
    arm = SimArm(q0=HOME_Q, actuator=FITTED_ACTUATOR)
    keys = ScriptedKeys(press_space_at={200}, answers=" ")
    leg = make_schedule(1, ["fitted"])[0]

    row, ticks = app.finish_leg(arm, make_controller("fitted", arm.kin), load_pairs()[0], leg, 1.0, keys)

    assert row["status"] == "ok" and len(ticks) == EPISODE_TICKS
    assert row["start_error_deg"] < 6


def test_quit_saves_finished_legs_and_the_same_command_carries_on(tmp_path, monkeypatch, capsys):
    """Q during the second leg keeps the first; running again does the rest, each leg once."""
    app = load_app("eval_pairs")
    out = tmp_path / "session"
    monkeypatch.setattr(sys, "argv", ["eval_pairs.py", "--arm", "sim", "--speed", "1.0", "--pairs", "1",
                                      "--controllers", "naive", "fitted", "--out", str(out)])

    # Every leg polls at least EPISODE_TICKS times, and no reset takes 300 ticks: poll 560 is in leg 2.
    monkeypatch.setattr(app, "KeyReader", lambda: ScriptedKeys(press_space_at={560}, answers="q"))
    app.main()
    first = (out / "legs.csv").read_text().splitlines()

    monkeypatch.setattr(app, "KeyReader", lambda: ScriptedKeys(press_space_at=set(), answers=""))
    app.main()
    legs = (out / "legs.csv").read_text().splitlines()

    assert 2 <= len(first) < 5 and legs[:len(first)] == first
    assert [line.split(",")[0] for line in legs[1:]] == ["0", "1", "2", "3"]
    assert len(list((out / "ticks").iterdir())) == 4


def test_a_folder_with_other_settings_is_refused(tmp_path, monkeypatch):
    """Leg numbers mean different legs under other settings, so mixing them must fail."""
    app = load_app("eval_pairs")
    common = ["eval_pairs.py", "--arm", "sim", "--pairs", "1", "--controllers", "fitted", "--out", str(tmp_path)]

    monkeypatch.setattr(sys, "argv", common + ["--speed", "1.0"])
    app.open_results(app.parse_args())
    monkeypatch.setattr(sys, "argv", common + ["--speed", "0.3"])

    with pytest.raises(SystemExit):
        app.open_results(app.parse_args())


def test_summary_counts_failures_and_leaves_out_skipped_legs(tmp_path):
    """A failed leg lowers held %, a skipped one changes nothing, and the comparison is leg by leg."""
    app, summary = load_app("eval_pairs"), load_app("summarize_pairs")
    base = {"pair": 0, "speed": 1.0, "target_x": 0.2, "reached": True, "held": True,
            "time_to_settle_s": 1.0, "final_pos_mm": 1.0, "hand_swing_mm": 0.1, "status": "ok"}
    rows = [
        base | {"leg": 0, "controller": "fitted", "goal": "B", "reached": False, "held": False, "status": "failed"},
        base | {"leg": 1, "controller": "v31", "goal": "A"},
        base | {"leg": 2, "controller": "v31", "goal": "B"},
        {"leg": 3, "pair": 0, "controller": "fitted", "goal": "A", "status": "skipped"},
    ]
    for row in rows:
        app.save_leg(tmp_path, row, [])

    table = summary.summarize(tmp_path)

    assert "1 skipped, 1 marked failed" in table
    assert "| fitted | 0/1 (0%) | 0/1 (0%) |" in table
    assert "| v31 | 2/2 (100%) | 2/2 (100%) |" in table
    assert "+100 [+100, +100]" in table
