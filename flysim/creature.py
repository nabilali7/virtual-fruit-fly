"""Brain and body together, exchanging signals every 10 ms of simulated time."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .brain import Brain
from .fly import Fly
from .link import Link
from .probe import group

STEP = 0.01  # s


class Urge:
    """Urge to wander. HAND-MADE: without it a fly that senses nothing would never move.

    It nudges only the left and right DNp09 walking neurons, in bouts with pauses, a bit
    more on one side at a time. What the rest of the brain makes of that is the wiring's
    doing: for example it recruits the turning neuron DNa02 on the stronger side.
    """

    def __init__(self):
        self.reset(1)

    def reset(self, seed):
        self.random = np.random.default_rng(seed)
        self.walking, self.left, self.next_lean, self.rates = False, 0.5, 0.0, (0, 0)

    def step(self, dt):
        r = self.random
        self.left -= dt
        self.next_lean -= dt
        if self.left <= 0:  # next bout or pause
            self.walking = not self.walking
            self.left = float(0.8 + r.exponential(2.2) if self.walking else 0.3 + r.exponential(0.9))
            self.next_lean = 0.0
        if not self.walking:
            self.rates = (0, 0)
        elif self.next_lean <= 0:
            self.next_lean = float(r.uniform(0.4, 1.4))
            drive, lean = r.uniform(70, 130), r.uniform(-0.9, 0.9)
            self.rates = (round(drive * (1 + lean)), round(drive * (1 - lean)))
        return self.rates


class Creature:
    def __init__(self, seed: int = 1, fly: Fly | None = None, brain: Brain | None = None):
        self.fly, self.brain = fly or Fly(), brain or Brain()
        self.link = Link(self.brain)
        self.worker = ThreadPoolExecutor(1)  # the brain gets its own CPU core
        self.groups = {}
        self.stimuli = {}   # name -> (neuron group, side or None, Hz)
        self.connected = True
        self.urge, self.wander = Urge(), False
        self.reset(seed)

    def reset(self, seed: int = 1):
        self.fly.reset()
        self.brain.reset(seed)
        self.link.reset()
        self.urge.reset(seed)
        self.applied = None

    def _inputs(self):
        wanted = [(g, s or "", hz) for g, s, hz in self.stimuli.values()]
        if self.wander:
            wanted += [("DNp09", side, hz) for side, hz in
                       zip(("left", "right"), self.urge.step(STEP)) if hz]
        wanted = tuple(sorted(wanted))
        if wanted != self.applied:
            self.applied = wanted
            pairs = []
            for g, s, hz in wanted:
                if (g, s) not in self.groups:
                    self.groups[g, s] = group(self.brain, g, s or None)
                pairs.append((self.groups[g, s], hz))
            self.brain.set_inputs(pairs)

    def step(self) -> np.ndarray:
        """Advance 10 ms. The legs act on what the brain did in the previous 10 ms."""
        self._inputs()
        thinking = self.worker.submit(self.brain.run, STEP * 1000)
        self.fly.advance(STEP)
        spikes = thinking.result()
        speed, turn = self.link.update(spikes, STEP * 1000)
        self.fly.command(*((speed, turn) if self.connected else (0.0, 0.0)))
        return spikes
