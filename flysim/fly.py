"""One fly: body + walking controller, stepped together."""
from __future__ import annotations

import numpy as np

from .body import Body
from .walker import Walker


class Fly:
    def __init__(self, **body_options):
        self.body = Body(**body_options)
        self.walker = Walker(self.body)
        self.reset()

    def reset(self):
        self.body.sim.reset()
        self.body.reach(0)
        self.walker.speed = self.walker.turn = 0.0
        self.walker.reset()
        self.advance(0.15)  # drop the last bit onto its feet and settle
        self.body.data.time = 0.0

    def advance(self, seconds: float):
        """Run the physics forward. Only motor targets are written, never positions."""
        self.walker.run(max(1, round(seconds / self.walker.dt)))

    def command(self, speed: float, turn: float = 0.0):
        self.walker.speed, self.walker.turn = speed, turn

    @property
    def time(self) -> float:
        return self.body.data.time

    def is_ok(self) -> bool:
        return bool(np.isfinite(self.body.data.qpos).all()) and self.body.upright() > 0.7
