"""Tests for shape trajectories and the control loop."""

import time

import numpy as np

from so101ik.arm import CONTROL_HZ
from so101ik.controllers import DLSController, within_tolerance
from so101ik.kinematics import HOME_Q
from so101ik.loop import run_loop, run_to_target
from so101ik.sim import SimArm
from so101ik.trajectories import DEFAULT_CENTER, DEFAULT_SIZE, SCENARIOS, circle, square

CENTER = np.array(DEFAULT_CENTER)


def test_circle_radius():
    """Every point of a circle is exactly `radius` from its center."""
    shape = circle(CENTER, radius=0.05, period_s=8.0)

    for t in np.linspace(0, 8, 50):
        assert np.isclose(np.linalg.norm(shape(t).pos - CENTER), 0.05, atol=1e-9)


def test_circle_period():
    """A circle returns to its start after one period."""
    shape = circle(CENTER, radius=0.05, period_s=8.0)
    np.testing.assert_allclose(shape(0.0).pos, shape(8.0).pos, atol=1e-12)


def test_circle_is_in_vertical_plane_facing_arm():
    """The circle spans up/down and left/right as seen from the base: no motion toward the base."""
    shape = circle(CENTER, radius=0.05, period_s=8.0)
    heading = CENTER[:2] / np.linalg.norm(CENTER[:2])

    for t in np.linspace(0, 8, 20):
        offset = shape(t).pos - CENTER
        assert abs(offset[:2] @ heading) < 1e-12


def test_square_corners_and_constant_speed():
    """A square visits its 4 corners at quarter periods and moves at constant speed along edges."""
    side, period = 0.08, 8.0
    shape = square(CENTER, side=side, period_s=period)
    corners = [shape(k * period / 4).pos for k in range(4)]

    for k in range(4):
        assert np.isclose(np.linalg.norm(corners[(k + 1) % 4] - corners[k]), side)

    times = np.linspace(0, period, 401)
    steps = np.linalg.norm(np.diff([shape(t).pos for t in times], axis=0), axis=1)
    np.testing.assert_allclose(steps, 4 * side / 400, rtol=1e-9)


def test_level_option_sets_pitch_weight():
    """level=True asks for pitch 0 with full pitch weight; otherwise orientation is free."""
    assert circle(CENTER, 0.05, 8.0, level=True)(0.0).w_pitch == 1.0
    assert circle(CENTER, 0.05, 8.0, level=True)(0.0).pitch == 0.0
    assert circle(CENTER, 0.05, 8.0)(0.0).w_pitch == 0.0


def test_default_shapes_reachable():
    """Every point of the default-size circle and square, level or not, is reachable from HOME_Q."""
    arm = SimArm()
    dls = DLSController(arm.kin)
    shapes = [make(CENTER, size, 8.0, level=level)
              for make, size in ((circle, DEFAULT_SIZE / 2), (square, DEFAULT_SIZE))
              for level in (True, False)]

    for shape in shapes:
        for t in np.linspace(0, 8, 16, endpoint=False):
            arm.reset(HOME_Q)
            target = shape(t)
            log = run_to_target(arm, dls, target, ticks=150)
            assert within_tolerance(log["err"][-1], target), f"t={t}: {log['err'][-1]}"


def test_run_loop_sim():
    """A 2 s run of DLS on a circle logs one complete row per tick."""
    arm = SimArm()
    arm.reset(HOME_Q)
    rows = run_loop(arm, DLSController(arm.kin), circle(CENTER, 0.05, 8.0), ticks=2 * CONTROL_HZ)
    assert len(rows) == 2 * CONTROL_HZ

    for key in ("t", "q", "q_cmd", "x", "target", "err", "step_us"):
        assert key in rows[0]

    assert np.isclose(rows[-1]["t"], (2 * CONTROL_HZ - 1) / CONTROL_HZ)


def test_run_loop_first_command_near_measured():
    """The loop starts its command at the measured joints, so the first command is one small step away."""
    arm = SimArm()
    arm.reset(HOME_Q)
    rows = run_loop(arm, DLSController(arm.kin), circle(CENTER, 0.05, 8.0), ticks=1)
    assert np.max(np.abs(rows[0]["q_cmd"] - HOME_Q)) <= 3.0 / CONTROL_HZ + 1e-9


class StallingArm:
    """A fake real-time arm whose 3rd write stalls for 0.3 s (like a serial hiccup or a pause)."""

    realtime = True


    def __init__(self):
        self.write_times = []


    def read_q(self):
        return HOME_Q.copy()


    def write_q_cmd(self, q_cmd):
        self.write_times.append(time.perf_counter())

        if len(self.write_times) == 3:
            time.sleep(0.3)


    def close(self):
        pass


def test_run_loop_does_not_burst_after_stall():
    """After a stall, the loop resumes its normal rate instead of racing to catch up."""
    arm = StallingArm()
    run_loop(arm, DLSController(SimArm().kin), circle(CENTER, 0.05, 8.0), ticks=10)
    gaps = np.diff(arm.write_times[3:])  # intervals after the stall
    assert np.all(gaps > 0.8 / CONTROL_HZ)


def test_overhead_scenario_passes_near_base_axis():
    """The overhead circle comes within 4 cm of the base's vertical axis (that's its point)."""
    sc = SCENARIOS["overhead"]
    shape = circle(np.array(sc["center"]), sc["size"] / 2, 8.0)
    closest = min(np.linalg.norm(shape(t).pos[:2]) for t in np.linspace(0, 8, 200))
    assert closest < 0.04


def test_overhead_scenario_reachable():
    """Every sampled point of the overhead circle is reachable from HOME_Q or a few other poses."""
    sc = SCENARIOS["overhead"]
    shape = circle(np.array(sc["center"]), sc["size"] / 2, 8.0)
    arm = SimArm()
    dls = DLSController(arm.kin)
    starts = [HOME_Q, np.array([1.6, -1.4, 0.9, 0.9, 0.0]), np.array([-1.6, -1.4, 0.9, 0.9, 0.0])]

    for t in np.linspace(0, 8, 8, endpoint=False):
        target = shape(t)
        best = np.inf

        for q0 in starts:
            arm.reset(q0)
            best = min(best, np.linalg.norm(run_to_target(arm, dls, target, 240)["err"][-1][:3]))

        assert best < 0.005, f"t={t}: best {1000 * best:.1f} mm"


def tilted_plane() -> tuple[np.ndarray, np.ndarray]:
    """An arbitrary orthonormal pair of in-plane axes (a plane tilted in every direction)."""
    u = np.array([1.0, 2.0, 0.5])
    u = u / np.linalg.norm(u)
    v = np.cross(u, np.array([0.3, -0.2, 1.0]))
    v = v / np.linalg.norm(v)

    return u, v


def test_explicit_default_plane_matches_default():
    """Passing the facing-the-arm plane explicitly gives exactly the old default shapes."""
    from so101ik.trajectories import _plane_axes

    plane = _plane_axes(CENTER)

    for make, size in ((circle, 0.05), (square, 0.1)):
        default = make(CENTER, size, 8.0)
        explicit = make(CENTER, size, 8.0, plane=plane)

        for t in np.linspace(0, 8, 13):
            np.testing.assert_array_equal(default(t).pos, explicit(t).pos)


def test_shapes_lie_in_an_arbitrary_plane():
    """With a custom plane, every circle and square point stays in that plane through the center."""
    u, v = tilted_plane()
    normal = np.cross(u, v)

    for make, size in ((circle, 0.05), (square, 0.1)):
        shape = make(CENTER, size, 8.0, plane=(u, v))

        for t in np.linspace(0, 8, 21):
            assert abs((shape(t).pos - CENTER) @ normal) < 1e-12


def test_square_in_arbitrary_plane_keeps_side_length():
    """A square in a tilted plane still has 4 corners exactly `side` apart."""
    side, period = 0.08, 8.0
    shape = square(CENTER, side, period, plane=tilted_plane())
    corners = [shape(k * period / 4).pos for k in range(4)]

    for k in range(4):
        assert np.isclose(np.linalg.norm(corners[(k + 1) % 4] - corners[k]), side)
