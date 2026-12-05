"""Rerun the reach benchmark with contact bookkeeping and sim-to-real disturbances.

Read-only with respect to the repo: it imports so101ik and uses private copies of the MuJoCo
model. Same episode length and scoring as benchmark.run_episode; scoring always uses the *true*
joints, while the controller sees the disturbed reading.

``--servo fitted`` (added 2026-11-28) puts the servo fitted to the real arm (so101ik/actuator.py:
softer, more damped, more friction, plus its delay at substep resolution) underneath every
condition, so ``--servo fitted --conditions cmd1`` is the fit plus one more tick of delay. The
default, ``ideal``, is the vendored servo, which gives the same numbers as before. Workers start
with fork where there is one, spawn elsewhere (Windows).

Usage:
    python robust.py REPO SCRATCH OUT.csv --controllers dls,v24 --conditions nominal,cmd1 \
        --problems 200 --start home --speed 1.0 --workers 4
"""

import argparse
import copy
import csv
import os
import sys
from collections import deque
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

parser = argparse.ArgumentParser()
parser.add_argument("repo", type=Path)
parser.add_argument("scratch", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--controllers", default="dls")
parser.add_argument("--conditions", default="nominal")
parser.add_argument("--problems", type=int, default=500)
parser.add_argument("--start", default="home")
parser.add_argument("--speed", type=float, default=1.0)
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--servo", choices=["ideal", "fitted"], default="ideal")
parser.add_argument("--bench", type=Path, default=None, help="problem file (default: committed)")
ARGS = parser.parse_args()
ARGS.repo, ARGS.scratch = ARGS.repo.resolve(), ARGS.scratch.resolve()  # basecol needs absolute mesh paths
sys.path[:0] = [str(ARGS.repo), str(ARGS.scratch)]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from basecol import build_checker  # noqa: E402
from so101ik.benchmark import (ENCODER_TICK, EPISODE_TICKS, HOLD_TICKS,  # noqa: E402
                               START_POSES, flips_per_second, hand_swing_deg,
                               hand_swing_mm, load_benchmark, weight_preset)
from so101ik.controllers import (DLSController, PolicyController, apply_dq,  # noqa: E402
                                 within_tolerance)
from so101ik.actuator import FITTED_ACTUATOR, IDEAL_ACTUATOR  # noqa: E402
from so101ik.arm import CONTROL_HZ  # noqa: E402
from so101ik.sim import SUBSTEPS, SimArm, shared_model  # noqa: E402

SERVO = {"ideal": IDEAL_ACTUATOR, "fitted": FITTED_ACTUATOR}[ARGS.servo]
#: The servo's own delay: whole ticks back, plus substeps of the tick still on the older command.
SERVO_TICKS, SERVO_SPLIT = divmod(round(SERVO.delay_s * CONTROL_HZ * SUBSTEPS), SUBSTEPS)
from so101ik.kinematics import Kinematics  # noqa: E402

#: One encoder tick of the STS3215, radians (4096 ticks per turn).
TICK = 2 * np.pi / 4096

#: Disturbances. Missing keys mean "off". Delays are in control ticks (33 ms each).
CONDITIONS = {
    "nominal": {},
    "cmd1": {"cmd_delay": 1},
    "cmd2": {"cmd_delay": 2},
    "cmd3": {"cmd_delay": 3},
    "obs1": {"obs_delay": 1},
    "obs2": {"obs_delay": 2},
    "cmd1obs1": {"cmd_delay": 1, "obs_delay": 1},
    "enc": {"quant": True, "noise": 0.002},
    "noise005": {"quant": True, "noise": 0.005},
    "kp50": {"kp": 0.5},
    "kp25": {"kp": 0.25},
    "kp10": {"kp": 0.1},
    "kp5": {"kp": 0.05},
    "fric4": {"friction": 4.0},
    "fric10": {"friction": 10.0},
    "payload100g": {"payload": 0.1},
    "stale": {"stale_p": 1 / 60, "stale_ticks": 6},
    "stall": {"stall_p": 1 / 60, "stall_ticks": 6},
    "ctrl20hz": {"substeps": int(SUBSTEPS * 1.5)},
    # Sub-tick command latency: the previous command stays applied for this many substeps.
    "ms8": {"cmd_substeps": 4},
    "ms17": {"cmd_substeps": 8},
    "ms25": {"cmd_substeps": 12},
}

POLICIES = {
    "v21": "policies/v21.npz",
    "v24": "policies/v24.npz",
    "v22_const": "policies/v22_const.npz",
    "v22_xl340": "policies/v22_xl-340M.npz",
    "v15": "policies/v15.npz",
    "v13": "policies/v13.npz",
}

W = {}


def make_model(cond: dict) -> mujoco.MjModel:
    """A private copy of the physics model with the condition's changes."""
    m = copy.deepcopy(shared_model())
    dofs = m.jnt_dofadr[m.actuator_trnid[:5, 0]]
    m.actuator_gainprm[:5, 0] = SERVO.kp
    m.actuator_biasprm[:5, 1] = -SERVO.kp
    m.actuator_biasprm[:5, 2] = -SERVO.kv
    m.dof_frictionloss[dofs] = SERVO.friction
    kp = cond.get("kp", 1.0)

    if kp != 1.0:
        m.actuator_gainprm[:, 0] *= kp
        m.actuator_biasprm[:, 1] *= kp

    if "friction" in cond:
        m.dof_frictionloss[:] *= cond["friction"]

    if "payload" in cond:
        m.body_mass[m.body("gripper").id] += cond["payload"]
        mujoco.mj_setConst(m, mujoco.MjData(m))

    return m


def init_worker():
    W["problems"] = load_benchmark(ARGS.bench) if ARGS.bench else load_benchmark()
    W["checker"] = build_checker(ARGS.repo, ARGS.scratch / f"model_basecol_{os.getpid()}")
    W["sims"] = {}
    W["ctrls"] = {}


def get_sim(name: str) -> SimArm:
    if name not in W["sims"]:
        sim = SimArm()
        cond = CONDITIONS[name]
        sim.model = make_model(cond)
        sim.data = mujoco.MjData(sim.model)
        W["sims"][name] = sim

    return W["sims"][name]


class Scaled:
    """A controller whose joint steps are multiplied by k (lower loop gain)."""

    def __init__(self, inner, k):
        self.inner, self.k, self.kin = inner, k, inner.kin

    def reset(self):
        self.inner.reset()

    def step(self, q, q_cmd, target):
        return self.k * self.inner.step(q, q_cmd, target)


class ErrorGain:
    """PolicyIK-style error-dependent gain applied at deployment: full step far away, BETA_MIN
    once the position error is under LO and the weighted angle errors are under LO_ANG."""

    BETA_MIN, LO, HI, LO_ANG, HI_ANG = 0.2, 0.003, 0.03, np.deg2rad(2.0), np.deg2rad(15.0)

    def __init__(self, inner):
        self.inner, self.kin = inner, inner.kin

    def reset(self):
        self.inner.reset()

    def step(self, q, q_cmd, target):
        e = self.kin.pose_error(q, target)
        ang = max(abs(e[3]) * target.w_pitch, abs(e[4]) * target.w_roll)
        g_pos = np.clip((np.linalg.norm(e[:3]) - self.LO) / (self.HI - self.LO), 0, 1)
        g_ang = np.clip((ang - self.LO_ANG) / (self.HI_ANG - self.LO_ANG), 0, 1)
        beta = self.BETA_MIN + (1 - self.BETA_MIN) * max(g_pos, g_ang)
        return beta * self.inner.step(q, q_cmd, target)


class HandOff:
    """The policy for the first ``ticks`` ticks, then tuned DLS."""

    def __init__(self, policy, dls, ticks):
        self.policy, self.dls, self.ticks, self.kin = policy, dls, ticks, policy.kin

    def reset(self):
        self.policy.reset()
        self.dls.reset()
        self.t = 0

    def step(self, q, q_cmd, target):
        active = self.policy if self.t < self.ticks else self.dls
        self.t += 1
        return active.step(q, q_cmd, target)


#: roll = ROLL_CONST - wrist_roll (checked numerically in wrap_trap.py).
ROLL_CONST = np.radians(2.79)


class RollFixedKinematics(Kinematics):
    """Roll error measured the way the wrist can actually turn, not the short way round."""

    def pose_error(self, q, target):
        e = super().pose_error(q, target)
        lo, hi = self.q_lo[4], self.q_hi[4]
        goal = ROLL_CONST - target.roll
        options = goal + 2 * np.pi * np.arange(-2, 3)
        outside = np.maximum(lo - options, 0) + np.maximum(options - hi, 0)
        best = options[np.lexsort((np.abs(options - q[4]), np.round(outside, 6)))[0]]
        e[4] = q[4] - best
        return e


class LeadDLS:
    """DLS that measures its error at q + lead * (q_cmd - q) instead of at q.

    lead = 0 is plain DLS. With a lagging servo, plain DLS keeps adding corrections the arm
    hasn't shown yet (q_cmd runs ahead of q), and overshoots; lead > 0 counts part of what is
    already commanded as done. lead = 1 works on q_cmd alone, which ignores the arm entirely
    (it can't correct sag or friction stopping it short).
    """

    def __init__(self, inner, lead):
        self.inner, self.lead, self.kin = inner, lead, inner.kin

    def reset(self):
        self.inner.reset()

    def step(self, q, q_cmd, target):
        return self.inner.step(q + self.lead * (q_cmd - q), q_cmd, target)


def make_dls(spec: str, kin):
    """A DLS from "dls:g0.3_d0.1_c0.05_l0.5": gain, damping, error clamp (metres; "none" =
    off), lead (see LeadDLS). Missing keys keep the "tuned" preset's values (lead 0)."""
    ctrl = DLSController(kin, "tuned")
    lead = 0.0

    for part in spec.split("_"):
        key, value = part[0], part[1:]
        if key == "g":
            ctrl.gain = float(value)
        elif key == "d":
            ctrl.damping = float(value)
        elif key == "c":
            ctrl.max_task_error = None if value == "none" else float(value)
        elif key == "l":
            lead = float(value)
        else:
            raise ValueError(f"unknown DLS setting {part!r}")

    return LeadDLS(ctrl, lead) if lead else ctrl


def load_policy(name: str, kin):
    path = ARGS.scratch / "ckpts" / f"{name[5:]}.npz" if name.startswith("file:") else ARGS.repo / POLICIES[name]
    return PolicyController(kin, path)


def get_ctrl(name: str, kin):
    if name not in W["ctrls"]:
        if name == "dls":
            ctrl = DLSController(kin, "tuned")
        elif name == "naive":
            # Textbook pseudo-inverse IK: no damping, no error clamp, gain 0.5.
            ctrl = DLSController(kin, "naive")
        elif name.startswith("dls:"):
            ctrl = make_dls(name[4:], kin)
        elif name == "dls_rollfix":
            ctrl = DLSController(RollFixedKinematics(), "tuned")
        elif name.startswith("pz:"):
            # Zero-bias variant: also zero the previous action (obs 18-22 in multi_w) in the
            # reference copy, so the output is forced to 0 only when on target *and* not moving.
            ctrl = load_policy(name[3:], kin)
            assert ctrl.obs_layout == "multi_w"
            ctrl.error_idx = np.concatenate([ctrl.error_idx, np.arange(18, 23)])
        elif name.startswith("h2sfix:"):
            ctrl = HandOff(load_policy(name[7:], kin), DLSController(RollFixedKinematics(), "tuned"), 60)
        elif "*" in name:
            base, k = name.split("*")
            ctrl = Scaled(load_policy(base, kin), float(k))
        elif name.startswith("beta:"):
            ctrl = ErrorGain(load_policy(name[5:], kin))
        elif name.startswith("h2s:"):
            ctrl = HandOff(load_policy(name[4:], kin), DLSController(kin, "tuned"), 60)
        else:
            ctrl = load_policy(name, kin)
        W["ctrls"][name] = ctrl

    return W["ctrls"][name]


def physics(sim, nstep: int, effort: list) -> None:
    """Advance the physics nstep substeps, adding this stretch's servo effort to effort.

    Steps one substep at a time (same physics as one mj_step(nstep=...) call) so the servo
    torques can be read at every substep: the ideal servo's torque swings within a tick.

    Args:
        sim: The SimArm.
        nstep: Substeps to run.
        effort: [work J, integral of tau^2 N^2 m^2 s, substeps at the torque limit, substeps];
            added to in place.
    """
    dt = sim.model.opt.timestep
    limit = sim.model.actuator_forcerange[:5, 1]

    for _ in range(nstep):
        mujoco.mj_step(sim.model, sim.data)
        tau = sim.data.actuator_force[:5]
        qdot = sim.data.qvel[:5]
        effort[0] += float(np.abs(tau * qdot).sum()) * dt
        effort[1] += float((tau**2).sum()) * dt
        effort[2] += int(np.any(np.abs(tau) >= 0.99 * limit))
        effort[3] += 1


def episode(job):
    ctrl_name, cond_name, pid = job
    cond = CONDITIONS[cond_name]
    problem = W["problems"][pid]
    sim = get_sim(cond_name)
    kin = sim.kin
    ctrl = get_ctrl(ctrl_name, kin)
    rng = np.random.default_rng(1000 + pid)  # same disturbance draws for every controller
    target = replace(problem.target, speed=ARGS.speed)
    q_start = START_POSES[ARGS.start](problem)
    sim.reset(q_start)
    ctrl.reset()
    q_cmd = sim.read_q()
    cmd_queue = deque([q_cmd.copy()] * cond.get("cmd_delay", 0))
    obs_queue = deque([sim.read_q()] * (cond.get("obs_delay", 0) + 1),
                      maxlen=cond.get("obs_delay", 0) + 1)
    stale_left, stall_left, held_obs = 0, 0, None
    previous = q_cmd.copy()
    servo_line = deque([q_cmd.copy()] * (SERVO_TICKS + 2), maxlen=SERVO_TICKS + 2)
    errs, cmds, floor, self_, base, lead = [], [], [], [], [], []
    efforts = []  # per tick: [work, tau^2 integral, substeps at limit, substeps] (see physics)

    for tick in range(EPISODE_TICKS):
        # What the controller reads this tick.
        q_obs = obs_queue[0].copy()

        if cond.get("quant"):
            q_obs = np.round(q_obs / TICK) * TICK

        if "noise" in cond:
            q_obs = q_obs + rng.uniform(-cond["noise"], cond["noise"], size=5)

        if "stale_p" in cond:
            if stale_left == 0 and held_obs is not None and rng.random() < cond["stale_p"]:
                stale_left = cond["stale_ticks"]
            if stale_left > 0:
                q_obs, stale_left = held_obs, stale_left - 1
            held_obs = q_obs

        # A loop stall: the controller does nothing while the servos hold the last command.
        if "stall_p" in cond:
            if stall_left == 0 and rng.random() < cond["stall_p"]:
                stall_left = cond["stall_ticks"]

        if stall_left > 0:
            stall_left -= 1
            send = q_cmd
        else:
            dq = ctrl.step(q_obs, q_cmd, target)
            q_cmd = apply_dq(q_cmd, dq, kin)
            send = q_cmd

        # Command transport delay, then physics.
        cmd_queue.append(send.copy())
        applied = cmd_queue.popleft()
        late = cond.get("cmd_substeps", 0)
        effort = [0.0, 0.0, 0, 0]

        # The servo's own delay (as SimArm.write_q_cmd): the first SERVO_SPLIT substeps follow
        # the older command in the line, the rest the newer one.
        servo_line.append(applied.copy())
        if SERVO_SPLIT or SERVO_TICKS:
            assert not late and "substeps" not in cond, "sub-tick conditions need the ideal servo"
            sim.data.ctrl[5] = 0.0
            if SERVO_SPLIT:
                sim.data.ctrl[:5] = servo_line[0]
                physics(sim, SERVO_SPLIT, effort)
            sim.data.ctrl[:5] = servo_line[1]
            physics(sim, SUBSTEPS - SERVO_SPLIT, effort)
            applied = None
        if applied is not None:
            sim.data.ctrl[5] = 0.0
            if late:
                sim.data.ctrl[:5] = previous
                physics(sim, late, effort)
            sim.data.ctrl[:5] = applied
            physics(sim, cond.get("substeps", SUBSTEPS) - late, effort)
            previous = applied
        efforts.append(effort)
        q_true = sim.read_q()
        obs_queue.append(q_true)

        errs.append(kin.pose_error(q_true, target))
        cmds.append(q_cmd.copy())
        contact = W["checker"].contacts(q_true)
        floor.append(contact["floor"])
        self_.append(contact["self"])
        base.append(contact["base"])
        lead.append(np.max(np.abs(q_cmd - q_true)))

    err = np.array(errs)
    ok = np.array([within_tolerance(e, target) for e in err])
    floor, self_, base = np.array(floor), np.array(self_), np.array(base)
    lead = np.array(lead)
    last_cmds = np.array(cmds)[-(HOLD_TICKS + 1):]
    reached = bool(ok.any())
    held = bool(ok[-HOLD_TICKS:].all())
    efforts = np.array(efforts)

    # Settled: the start of the final unbroken stretch inside tolerance (held episodes only).
    # Unlike t_reach, an arm that overshoots through the target doesn't count as there yet.
    outside = np.flatnonzero(~ok)
    settle_tick = outside[-1] + 1 if len(outside) else 0

    return {
        "controller": ctrl_name,
        "condition": cond_name,
        "id": pid,
        "preset": weight_preset(target),
        "mixed": problem.mixed,
        "target_x": float(target.pos[0]),
        "target_z": float(target.pos[2]),
        "reached": reached,
        "held": held,
        "within_frac": float(ok.mean()),
        "t_reach": float(np.argmax(ok) / 30) if ok.any() else float("nan"),
        # Added 2026-12-05 (CSVs before then lack these): time to settle, and servo effort over
        # the whole episode (work: motion and shaking; tau2: also holding against gravity;
        # sat_frac: share of substeps with a joint at its torque limit) and in the last second.
        "t_settle": float(settle_tick / CONTROL_HZ) if held else float("nan"),
        "work_j": float(efforts[:, 0].sum()),
        "tau2": float(efforts[:, 1].sum()),
        "sat_frac": float(efforts[:, 2].sum() / efforts[:, 3].sum()),
        "work_hold_j": float(efforts[-HOLD_TICKS:, 0].sum()),
        "final_mm": float(1000 * np.linalg.norm(err[-HOLD_TICKS:, :3], axis=1).mean()),
        "flips": flips_per_second(last_cmds),
        # Added 2026-12-05 (CSVs before then lack these): one-tick flips, and hand swing over
        # the last second, NaN unless the target was reached (see so101ik/benchmark.py).
        "flips_tick": flips_per_second(last_cmds, deadband=ENCODER_TICK),
        "swing_mm": hand_swing_mm(err[-HOLD_TICKS:]) if reached else float("nan"),
        "swing_deg": hand_swing_deg(err[-HOLD_TICKS:], target) if reached else float("nan"),
        "floor_ticks": int((floor > 0).sum()),
        "self_ticks": int((self_ > 0).sum()),
        "base_ticks": int((base > 0).sum()),
        "floor_hold_ticks": int((floor[-HOLD_TICKS:] > 0).sum()),
        "self_hold_ticks": int((self_[-HOLD_TICKS:] > 0).sum()),
        "servo": ARGS.servo,
        "max_lead": float(lead.max()),
        "p99_lead": float(np.percentile(lead, 99)),
    }


def main():
    jobs = [(c, cond, pid) for cond in ARGS.conditions.split(",")
            for c in ARGS.controllers.split(",") for pid in range(ARGS.problems)]

    with get_context("fork" if hasattr(os, "fork") else "spawn").Pool(ARGS.workers, initializer=init_worker) as pool:
        rows = []
        for i, row in enumerate(pool.imap(episode, jobs, chunksize=4)):
            rows.append(row)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)

    ARGS.out.parent.mkdir(parents=True, exist_ok=True)

    with open(ARGS.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for cond in ARGS.conditions.split(","):
        for c in ARGS.controllers.split(","):
            sel = [r for r in rows if r["controller"] == c and r["condition"] == cond]
            held = np.mean([r["held"] for r in sel])
            reached = np.mean([r["reached"] for r in sel])
            behind = [r for r in sel if r["target_x"] < 0 and not r["mixed"]]
            print(f"{ARGS.servo:6s} {cond:12s} {c:10s} n={len(sel)} reached {100 * reached:5.1f} held "
                  f"{100 * held:5.1f}  behind held {sum(r['held'] for r in behind)}/{len(behind)}  "
                  f"flips {np.mean([r['flips'] for r in sel]):5.2f}  floor eps "
                  f"{sum(r['floor_ticks'] > 0 for r in sel)}  self eps "
                  f"{sum(r['self_ticks'] > 0 for r in sel)}  base eps "
                  f"{sum(r['base_ticks'] > 0 for r in sel)}", flush=True)


if __name__ == "__main__":
    main()
