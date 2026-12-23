"""Walking controller: stands in for the nerve cord, which is not in the brain map.

Input is only `speed` (mm/s, negative = backwards) and `turn` (-1 right .. +1 left).
In stage 3 those two numbers come from descending neurons. Everything in this file is
hand-made; the shape of one step is a recording of a real fly that ships with FlyGym.

It only sets target joint angles and foot grip. It never touches the body's position:
the body moves because the feet push on the ground.
"""
from __future__ import annotations

import numpy as np

from .body import LEGS, Body

SWING_TIME = 0.032        # s a foot is in the air; nearly constant in real flies
MIN_FREQ, MAX_FREQ = 4.0, 15.0  # steps per second
STEP_LENGTH = 1.7         # mm travelled per step cycle at full stride (calibrated)
CONTROL_DT = 0.001        # s between controller updates
BINS = 512
TRIPOD = np.array([0.0, 0.5, 0.0, 0.5, 0.0, 0.5])  # lf+lh+rm versus lm+rf+rh
SIDE = np.array([1, 1, 1, -1, -1, -1])             # +1 = left leg
TWO_PI = 2 * np.pi


class Walker:
    TURN_LOSS, BACK_TURN = 0.6, 2.5  # measured, see the README

    def __init__(self, body: Body):
        self.body = body
        steps, order = body.steps, body.dof_order
        grid = np.linspace(0, TWO_PI, BINS + 1)
        self.table = np.stack([
            steps.get_joint_angles_by_dof_order(np.full(6, p), np.ones(6), order) for p in grid])
        self.neutral = steps.get_joint_angles_by_dof_order(np.full(6, np.pi), np.ones(6), order)
        self.dof_leg = np.array([LEGS.index(d.child.name[:2]) for d in order])
        self.dofs = np.arange(len(order))
        self.swing_end = np.array([steps.swing_period[l][1] for l in LEGS])
        self.substeps = max(1, round(CONTROL_DT / body.model.opt.timestep))
        self.dt = self.substeps * body.model.opt.timestep
        self.speed = 0.0
        self.turn = 0.0
        self.reset()

    def reset(self):
        self.phase = TRIPOD.copy()  # 0..1 through each leg's cycle; the swing comes first
        self.phase[self.phase == 0] = 0.95
        self.stride = np.zeros(6)   # signed stride size per leg
        self.grip = np.ones(6)
        self.swinging = np.zeros(6, bool)
        self.freq = 0.0

    def update(self):
        """Advance the rhythm by one control tick and set the motors."""
        speed = float(np.clip(self.speed, -30, 30))
        turn = float(np.clip(self.turn, -1, 1))
        walking = abs(speed) > 0.5 or abs(turn) > 0.03
        # Calibration: real speed comes out lower than asked (feet give a little),
        # so ask for more. Measured in tests/check_stage1.py.
        if speed > 0.5:
            speed = (speed + 2.3) / 0.87
        elif speed < -0.5:
            speed = speed * 1.8 - 4
        drive = max(abs(speed), 14 * abs(turn))
        self.freq = float(np.clip(drive / STEP_LENGTH, MIN_FREQ, MAX_FREQ)) if walking else 0.0
        swing_frac = SWING_TIME * (self.freq or MIN_FREQ)

        # Stride: shared forward part, plus opposite-sign part on each side to turn.
        forward = np.clip(speed / (STEP_LENGTH * self.freq), -1.35, 1.35) if walking else 0.0
        # Soft legs and grippy feet swallow small strides, so turning (nearly) on the spot
        # needs a head start, and turning while backing up needs more push.
        slow = max(0.0, 1 - abs(forward)) * min(1.0, abs(turn) / 0.1)
        steer = np.sign(turn) * (0.9 * abs(turn) * (self.BACK_TURN if speed < 0 else 1)
                                 + self.TURN_LOSS * slow)
        target = np.clip(forward - SIDE * steer, -1.35, 1.35) if walking else self.stride
        self.stride += (target - self.stride) * self.dt / 0.04

        # Rhythm: six coupled clocks held in a tripod pattern.
        if walking:
            lag = self.phase - TRIPOD
            pull = np.sin(TWO_PI * (lag[None, :] - lag[:, None])).mean(axis=1)
            rate = self.freq * np.clip(1 + 0.6 * pull, 0.2, 2)
        else:  # stopping: a foot in the air lands first, planted feet stay put
            rate = np.where(self.phase < swing_frac, 1 / SWING_TIME * swing_frac, 0.0)
        self.phase = (self.phase + rate * self.dt) % 1.0

        # Time within the cycle -> place in the recorded step.
        self.swinging = self.phase < swing_frac
        u = np.where(self.swinging, self.phase / swing_frac,
                     (self.phase - swing_frac) / (1 - swing_frac))
        u = np.where(self.stride < 0, 1 - u, u)  # backwards = the same path reversed
        place = np.where(self.swinging, u * self.swing_end,
                         self.swing_end + u * (TWO_PI - self.swing_end))
        x = np.clip(place / TWO_PI * BINS, 0, BINS - 1e-6)[self.dof_leg]
        i = x.astype(int)
        w = x - i
        angles = self.table[i, self.dofs] * (1 - w) + self.table[i + 1, self.dofs] * w
        angles = self.neutral + np.abs(self.stride)[self.dof_leg] * (angles - self.neutral)
        self.grip = np.where(self.swinging, 0.0, 1.0)

        ctrl = self.body.data.ctrl
        ctrl[self.body.joint_ctrl] = angles
        ctrl[self.body.adhesion_ctrl] = self.grip
