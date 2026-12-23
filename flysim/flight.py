"""Flying: which neurons start a flight, steer it and end it, and what the wings are told.

From the wiring (read by link.py): the jump (DNp01), steering in the air (DNb01, DNa04,
DNa15) and stretching the legs out to land (DNp07, DNp10).
HAND-MADE: everything else here. Speeds, heights, how long a flight lasts, and the wish to
come down again.
"""
from __future__ import annotations

import numpy as np

from . import world as W
from .air import CLIMB, LEGS_POSE, PUSH, REACH, SPEED, TUCK, WALK, WINGS, YAW

CRUISE, HEIGHT = 110.0, 13.0   # mm/s and mm
MAX_TURN = 7.0           # rad/s, about 400 degrees a second
STANDING = 1.05          # mm, height of the thorax above what the fly stands on


def surface(x: float, y: float) -> float:
    """Height of the ground or flower below a point."""
    r2 = ((x - W.FLOWER[0]) ** 2 + (y - W.FLOWER[1]) ** 2) / W.FLOWER_R ** 2
    return W.FLOWER_H * np.sqrt(1 - r2) if r2 < 1 else 0.0


class Flight:
    def __init__(self, fly):
        self.fly, self.order = fly, fly.walker.order
        self.reset()

    def reset(self):
        self.mode = "ground"     # ground, jump, air, landing
        self.clock = 1.0         # seconds in this mode
        self.left = 0.0          # seconds until it wants to come down
        self.why = ""
        self.flights = 0
        self.aimed = False       # coming down on something it wants
        self.turn = 0.0
        self.touching = 0.0
        self.order[:] = 0

    @property
    def flying(self) -> bool:
        return self.mode != "ground"

    @property
    def height(self) -> float:
        """Gap between the feet's usual level and what is below, in mm."""
        x, y, z = self.fly.body.position()
        return float(z - STANDING - surface(x, y))

    @property
    def coming_down(self) -> bool:
        return self.mode in ("air", "landing") and self.left <= 0

    def _go(self, mode):
        self.mode, self.clock = mode, 0.0

    def step(self, dt, link, wings_connected, target_distance, tired):
        o = self.order
        self.clock += dt
        if not wings_connected:  # brain cut off: no orders reach the wings, so it drops
            if self.flying:
                self._go("ground")
            o[:] = 0
            return
        if self.mode == "ground":
            o[:] = 0
            why = link.jump()
            if why and self.clock > 0.6 and self.fly.body.upright() > 0.8:
                self.why, self.flights = why, self.flights + 1
                self.left = 0.8 if why == "escape" else 5.0
                self.aimed = False
                self._go("jump")
        if self.mode == "jump":  # legs push for 10 ms, then the wings take over
            o[LEGS_POSE] = PUSH if self.clock < 0.01 else TUCK
            o[WINGS] = 1.0
            o[SPEED], o[CLIMB], o[YAW] = 30.0, 120.0, 0.0
            if self.clock > 0.08:
                self._go("air")
        elif self.mode == "air":
            self.left -= dt
            near = target_distance is not None and target_distance < 9.0
            if tired or (near and self.why != "escape"):
                self.left = min(self.left, 0.0)
                self.aimed = self.aimed or near
            self.turn = link.air_turn
            o[LEGS_POSE], o[WINGS], o[YAW] = TUCK, 1.0, MAX_TURN * self.turn
            if self.left > 0:
                o[SPEED] = CRUISE * (1 - 0.5 * abs(self.turn))
                if target_distance is not None:  # do not overshoot
                    o[SPEED] = min(o[SPEED], 5 + 4 * target_distance)
                o[CLIMB] = np.clip(6 * (HEIGHT - self.height), -80, 120)
            else:
                # Come down and hover just above the ground until the brain says "land".
                # Above what it aimed for it stops; otherwise it glides on a little.
                if target_distance is not None:
                    o[SPEED] = min(35.0, 4 * target_distance)
                else:
                    o[SPEED] = 0.0 if self.aimed else 35.0
                o[CLIMB] = np.clip(6 * (2.0 - self.height), -70, 80)
                if self.height < 4 and link.land():
                    self._go("landing")
                    self.touching = 0.0
        elif self.mode == "landing":
            o[LEGS_POSE], o[WINGS], o[YAW] = REACH, 1.0, 0.0
            o[SPEED], o[CLIMB] = 0.0, -25.0
            self.touching = self.touching + dt if self.fly.body.ground_contacts().sum() >= 3 else 0.0
            if self.touching > 0.03:
                self._go("ground")
                self.left = 0.0
                o[:] = 0
            elif self.clock > 1.0:  # missed: go round again
                self._go("air")
                self.left = 0.5
