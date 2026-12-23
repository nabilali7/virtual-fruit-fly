"""Walking controller: stands in for the nerve cord, which is not in the brain map.

Input is only `speed` (mm/s, negative = backwards) and `turn` (-1 right .. +1 left).
In stage 3 those two numbers come from descending neurons. Everything in this file is
hand-made; the shape of one step is a recording of a real fly that ships with FlyGym.

It only sets target joint angles and foot grip. It never touches the body's position:
the body moves because the feet push on the ground.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import mujoco as mj
import numpy as np
from numba import njit

from .air import LEGS_POSE, PUSH, REACH, WALK, wing_forces
from .body import LEGS, Body

SWING_TIME = 0.032        # s a foot is in the air; nearly constant in real flies
MIN_FREQ, MAX_FREQ = 4.0, 15.0  # steps per second
STEP_LENGTH = 1.7         # mm travelled per step cycle at full stride (calibrated)
CONTROL_DT = 0.001        # s between controller updates
BINS = 512
TRIPOD = np.array([0.0, 0.5, 0.0, 0.5, 0.0, 0.5])  # lf+lh+rm versus lm+rf+rh
SIDE = np.array([1, 1, 1, -1, -1, -1])             # +1 = left leg
TWO_PI = 2 * np.pi
KICK = 0.8  # rad, how far the middle legs straighten to jump


TURN_LOSS, BACK_TURN = 0.6, 2.5  # measured, see the README

# MuJoCo's own step function, called directly from compiled code. That keeps Python (busy
# drawing the window) from interrupting the physics a thousand times a second.
_mj_step = ctypes.CDLL(str(Path(mj.__file__).with_name("mujoco.dll"))).mj_step
_mj_step.argtypes, _mj_step.restype = (ctypes.c_void_p, ctypes.c_void_p), None


@njit(nogil=True, cache=True)
def _clip(x, low, high):
    return min(max(x, low), high)


class Walker:

    def __init__(self, body: Body):
        self.body = body
        steps, order = body.steps, body.dof_order
        grid = np.linspace(0, TWO_PI, BINS + 1)
        self.table = np.stack([
            steps.get_joint_angles_by_dof_order(np.full(6, p), np.ones(6), order) for p in grid])
        self.neutral = steps.get_joint_angles_by_dof_order(np.full(6, np.pi), np.ones(6), order)
        self.dof_leg = np.array([LEGS.index(d.child.name[:2]) for d in order])
        self.swing_end = np.array([steps.swing_period[l][1] for l in LEGS])
        self.substeps = max(1, round(CONTROL_DT / body.model.opt.timestep))
        self.dt = self.substeps * body.model.opt.timestep
        self.speed = 0.0
        self.turn = 0.0
        # In the air: legs tucked (as in mid-step), reaching down to land, or pushing off.
        lifted = np.array([steps.swing_period[l][1] / 2 for l in LEGS])
        tuck = steps.get_joint_angles_by_dof_order(lifted, np.ones(6), order)
        kick = self.neutral.copy()
        for k, d in enumerate(order):
            if d.child.name[:2] in ("lm", "rm") and d.child.name.endswith("tibia"):
                kick[k] += KICK
        self.poses = np.stack([self.neutral, tuck, self.neutral, kick])
        self.order = np.zeros(5)  # orders for wings and legs, see air.py
        m = body.model
        parts = [i for i in range(m.nbody) if m.body(i).name.startswith("fly/")]
        self.mass = float(m.body_mass[parts].sum())
        self.inertia = body.whole_inertia(parts)
        self.reset()

    def reset(self):
        self.phase = TRIPOD.copy()  # 0..1 through each leg's cycle; the swing comes first
        self.phase[self.phase == 0] = 0.95
        self.stride = np.zeros(6)   # signed stride size per leg
        self.grip = np.ones(6)
        self.order[:] = 0

    @property
    def freq(self) -> float:
        """Steps per second right now."""
        return _rhythm(float(self.speed), float(self.turn))[2]

    def run(self, ticks: int):
        """Alternate controller and physics for `ticks` control steps."""
        b = self.body
        _run(_mj_step, b.model._address, b.data._address, ticks, self.substeps, self.dt,
             float(self.speed), float(self.turn), self.phase, self.stride, self.grip,
             self.table, self.neutral, self.dof_leg, self.swing_end,
             b.data.ctrl, b.joint_ctrl, b.adhesion_ctrl, self.poses, self.order, self.mass,
             self.inertia, b.data.xmat[b.thorax], b.data.subtree_com[b.thorax],
             b.data.xipos[b.thorax], b.data.qvel[b.free_v:b.free_v + 6],
             b.data.xfrc_applied[b.thorax])


@njit(nogil=True, cache=True)
def _rhythm(speed, turn):
    """Asked speed and turn -> speed to aim for, turn, steps per second (0 = stand)."""
    speed, turn = _clip(speed, -30.0, 30.0), _clip(turn, -1.0, 1.0)
    walking = abs(speed) > 0.5 or abs(turn) > 0.03
    # Calibration: real speed comes out lower than asked (feet give a little),
    # so ask for more. Measured in tests/check_stage1.py.
    if speed > 0.5:
        speed = (speed + 2.3) / 0.87
    elif speed < -0.5:
        speed = speed * 1.8 - 4
    drive = max(abs(speed), 14 * abs(turn))
    freq = _clip(drive / STEP_LENGTH, MIN_FREQ, MAX_FREQ) if walking else 0.0
    return speed, turn, freq


# Not cached: Numba would not notice a change in air.py and quietly run the old version.
@njit(nogil=True)
def _run(step, model, data, ticks, substeps, dt, speed, turn, phase, stride, grip,
         table, neutral, dof_leg, swing_end, ctrl, joint_ctrl, adhesion_ctrl,
         poses, order, mass, inertia, xmat, com, at, qvel, push):
    for _ in range(ticks):
        pose = int(order[LEGS_POSE])
        if pose == WALK:
            _update(dt, speed, turn, phase, stride, grip, table, neutral, dof_leg, swing_end,
                    ctrl, joint_ctrl, adhesion_ctrl)
        else:
            quick = 1.0 if pose == PUSH else dt / 0.02
            for k in range(len(joint_ctrl)):
                ctrl[joint_ctrl[k]] += (poses[pose, k] - ctrl[joint_ctrl[k]]) * quick
            for leg in range(6):  # feet can grip when they reach down to land
                ctrl[adhesion_ctrl[leg]] = 1.0 if pose == REACH else 0.0
                stride[leg] = 0.0
        wing_forces(order, mass, inertia, xmat, com, at, qvel, push)
        for _ in range(substeps):
            step(model, data)


@njit(nogil=True, cache=True)
def _update(dt, speed, turn, phase, stride, grip, table, neutral, dof_leg, swing_end,
            ctrl, joint_ctrl, adhesion_ctrl):
    """Advance the rhythm by one control tick and set the motors."""
    speed, turn, freq = _rhythm(speed, turn)
    walking = freq > 0
    swing_frac = SWING_TIME * (freq if walking else MIN_FREQ)

    # Stride: shared forward part, plus opposite-sign part on each side to turn.
    forward = _clip(speed / (STEP_LENGTH * freq), -1.35, 1.35) if walking else 0.0
    # Soft legs and grippy feet swallow small strides, so turning (nearly) on the spot
    # needs a head start, and turning while backing up needs more push.
    slow = max(0.0, 1 - abs(forward)) * min(1.0, abs(turn) / 0.1)
    steer = np.sign(turn) * (0.9 * abs(turn) * (BACK_TURN if speed < 0 else 1.0)
                             + TURN_LOSS * slow)
    place, size = np.empty(6), np.empty(6)
    lag = phase - TRIPOD
    for leg in range(6):
        if walking:
            target = _clip(forward - SIDE[leg] * steer, -1.35, 1.35)
            stride[leg] += (target - stride[leg]) * dt / 0.04
            # Rhythm: six coupled clocks held in a tripod pattern.
            pull = 0.0
            for other in range(6):
                pull += np.sin(TWO_PI * (lag[other] - lag[leg])) / 6
            rate = freq * _clip(1 + 0.6 * pull, 0.2, 2.0)
        else:  # stopping: a foot in the air lands first, planted feet stay put
            rate = swing_frac / SWING_TIME if phase[leg] < swing_frac else 0.0
        p = phase[leg] = (phase[leg] + rate * dt) % 1.0

        # Time within the cycle -> place in the recorded step.
        swinging = p < swing_frac
        u = p / swing_frac if swinging else (p - swing_frac) / (1 - swing_frac)
        if stride[leg] < 0:  # backwards = the same path reversed
            u = 1 - u
        end = swing_end[leg]
        place[leg] = u * end if swinging else end + u * (TWO_PI - end)
        size[leg] = abs(stride[leg])
        grip[leg] = 0.0 if swinging else 1.0
        ctrl[adhesion_ctrl[leg]] = grip[leg]
    for dof in range(len(joint_ctrl)):
        leg = dof_leg[dof]
        x = _clip(place[leg] / TWO_PI * BINS, 0.0, BINS - 1e-6)
        i = int(x)
        w = x - i
        angle = table[i, dof] * (1 - w) + table[i + 1, dof] * w
        ctrl[joint_ctrl[dof]] = neutral[dof] + size[leg] * (angle - neutral[dof])
