"""Tests for random sampling and the reach benchmark."""

import numpy as np

from so101ik.benchmark import (
    BENCHMARK_PATH,
    EPISODE_TICKS,
    flips_per_second,
    load_benchmark,
    make_benchmark,
    run_episode,
)
from so101ik.controllers import DLSController
from so101ik.kinematics import HOME_Q
from so101ik.sampling import WEIGHT_CHOICES, sample_target, sample_valid_q
from so101ik.sim import SimArm

ROW_FIELDS = (
    "id", "controller", "speed", "preset", "mixed", "reached", "held", "time_to_reach_s",
    "final_pos_mm", "final_pitch_deg", "final_roll_deg", "path_len_rad", "step_us", "flips_per_s",
    "target_x",
)


def test_sample_valid_q_is_collision_free_and_above_floor():
    """Sampled start poses are inside the limits, collision-free, with the gripper above 3 cm."""
    sim = SimArm()
    rng = np.random.default_rng(0)

    for _ in range(50):
        q = sample_valid_q(sim, rng)
        assert np.all(q >= sim.kin.q_lo) and np.all(q <= sim.kin.q_hi)
        sim.reset(q)
        assert not sim.in_collision()
        assert sim.site_pos()[2] > 0.03


def test_unmixed_targets_are_exactly_reachable():
    """A target that isn't 'mixed' is the pose of a real joint configuration (so it's reachable)."""
    sim = SimArm()
    rng = np.random.default_rng(1)

    for _ in range(50):
        target, mixed, q_goal = sample_target(sim, rng)
        assert target.w_pitch in WEIGHT_CHOICES and target.w_roll in WEIGHT_CHOICES

        if not mixed:
            x = sim.kin.task(q_goal)
            np.testing.assert_allclose(target.pos, x[:3])
            assert np.isclose(target.pitch, x[3]) and np.isclose(target.roll, x[4])


def test_benchmark_deterministic():
    """The same seed always gives the same problems."""
    a, b = make_benchmark(5, seed=3), make_benchmark(5, seed=3)

    for pa, pb in zip(a, b):
        np.testing.assert_array_equal(pa.q_start, pb.q_start)
        np.testing.assert_array_equal(pa.target.pos, pb.target.pos)
        assert pa.mixed == pb.mixed


def test_saved_benchmark_matches_generator():
    """The committed benchmark file is exactly what make_benchmark produces for its seed."""
    saved = load_benchmark(BENCHMARK_PATH)
    fresh = make_benchmark(3, seed=0)

    # Start poses come straight from the random generator: bit-exact on every platform. Target
    # positions go through forward kinematics (sin/cos), whose last bit differs between Linux
    # and Windows math libraries (seen: 5.6e-17 m), so those get a tolerance far below 1 nm.
    for ps, pf in zip(saved[:3], fresh):
        np.testing.assert_array_equal(ps.q_start, pf.q_start)
        np.testing.assert_allclose(ps.target.pos, pf.target.pos, rtol=0, atol=1e-12)


def test_episode_row_fields():
    """Running an episode gives one result row with every field filled and sensible values."""
    sim = SimArm()
    problem = make_benchmark(1, seed=4)[0]
    row = run_episode(sim, DLSController(sim.kin), problem, speed=1.0, problem_id=0)
    assert set(ROW_FIELDS) <= set(row)
    assert row["speed"] == 1.0 and row["controller"] == "tuned"
    assert row["final_pos_mm"] >= 0 and row["path_len_rad"] > 0
    assert row["held"] <= row["reached"]  # holding implies having reached


def test_episode_uses_requested_speed():
    """At 30% speed no measured joint moves faster than about 30% of the cap allows."""
    sim = SimArm()
    problem = make_benchmark(1, seed=5)[0]
    row = run_episode(sim, DLSController(sim.kin), problem, speed=0.3, problem_id=0)
    # 8 s at 0.9 rad/s bounds the total motion of the fastest joint; path_len sums all 5 joints.
    assert row["path_len_rad"] <= 5 * 0.3 * 3.0 * EPISODE_TICKS / 30 * 1.2


def test_home_start_begins_at_home_pose():
    """start="home" runs the same target from HOME_Q instead of the problem's random start."""
    sim = SimArm()
    problem = make_benchmark(1, seed=6)[0]
    first_q = []
    run_episode(sim, DLSController(sim.kin), problem, speed=1.0, problem_id=0, start="home",
                on_tick=lambda row: first_q.append(row["q_cmd"]) if not first_q else None)
    assert np.max(np.abs(first_q[0] - HOME_Q)) <= 3.0 / 30 + 1e-9  # one step away from home


def test_row_records_start_kind():
    """Each result row says which kind of start it used."""
    sim = SimArm()
    problem = make_benchmark(1, seed=6)[0]

    for start in ("random", "home"):
        row = run_episode(sim, DLSController(sim.kin), problem, speed=1.0, problem_id=0, start=start)
        assert row["start"] == start


def test_flips_per_second_counts_direction_changes():
    """A command that reverses every tick flips ~30 times/s; a steady or still command doesn't."""
    ticks = 31  # 30 steps = 1 s at 30 Hz
    zigzag = np.zeros((ticks, 5))
    zigzag[:, 0] = 0.01 * (np.arange(ticks) % 2)          # joint 0 goes up, down, up, ...
    steady = np.outer(np.arange(ticks), np.full(5, 0.01))  # every joint moves one way
    still = np.zeros((ticks, 5))

    assert np.isclose(flips_per_second(zigzag), 29 / 5)    # 29 reversals on 1 of 5 joints, per s
    assert flips_per_second(steady) == 0.0
    assert flips_per_second(still) == 0.0


def test_dls_barely_flips_when_holding():
    """Tuned DLS holding a reachable target from home settles: well under 1 flip per second."""
    sim = SimArm()
    problem = make_benchmark(1, seed=8)[0]
    row = run_episode(sim, DLSController(sim.kin), problem, speed=1.0, problem_id=0, start="home")
    assert row["held"] and row["flips_per_s"] < 1.0
