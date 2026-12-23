"""Brain and body together, exchanging signals every 10 ms of simulated time."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .brain import Brain
from .fly import Fly
from .link import Link
from .probe import group
from .senses import Needs, Senses
from .world import Things

STEP = 0.01  # s
HOME_RANGE = 30.0  # mm from the start; further out, the urge leans back towards it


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

    def step(self, dt, homeward=None):
        """homeward: lean from -1 (right) to +1 (left) to use instead of a random one."""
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
            if homeward is not None:
                lean, self.next_lean = 0.9 * homeward, 0.3
            self.rates = (round(drive * (1 + lean)), round(drive * (1 - lean)))
        return self.rates


class Creature:
    """`world=True` gives it plants, senses and needs. Without, it stands on bare ground and
    only gets the inputs put in `stimuli`."""

    def __init__(self, seed: int = 1, world: bool = False, brain: Brain | None = None):
        self.fly, self.brain = Fly(plants=world), brain or Brain()
        self.link = Link(self.brain)
        self.worker = ThreadPoolExecutor(1)  # the brain gets its own CPU core
        self.groups = {}
        self.stimuli = {}   # name -> (neuron group, side or None, Hz), switched on by hand
        self.connected = True
        self.urge, self.wander = Urge(), False
        body = self.fly.body
        self.things = Things(body.model, body.data) if world else None
        self.senses = Senses(body, self.things) if world else None
        self.needs = Needs()
        self.reset(seed)

    def reset(self, seed: int = 1):
        self.fly.reset()
        self.brain.reset(seed)
        self.link.reset()
        self.urge.reset(seed)
        self.random = np.random.default_rng(seed)
        self.applied = None
        self.ticks = 0
        self.sensed = []
        self.eating = self.drinking = False
        self.on_back = 0.0
        self.rescues = 0
        self.last = self.fly.body.position()
        self.speed = 0.0
        if self.things:
            self.things.reset()
            self.senses.reset()
            self.needs.reset()

    def _inputs(self):
        wanted = [(g, s or "", hz) for g, s, hz in self.stimuli.values()]
        if self.senses:
            if self.ticks % 5 == 0:  # look around every 50 ms
                self.sensed = [(g, s or "", hz) for g, s, hz in self.senses.rates(self.needs)]
            wanted += self.sensed
        if self.wander:
            rates = self.urge.step(STEP, self._homeward())
            # The urge gives way when the fly rests or has something to go to or eat.
            busy = self.senses and (self.needs.on["tired"] or self.senses.target or self.link.mouth > 0)
            if not busy:
                wanted += [("DNp09", side, hz) for side, hz in zip(("left", "right"), rates) if hz]
        wanted = tuple(sorted(wanted))
        if wanted != self.applied:
            self.applied = wanted
            pairs = []
            for g, s, hz in wanted:
                if (g, s) not in self.groups:
                    self.groups[g, s] = group(self.brain, g, s or None)
                pairs.append((self.groups[g, s], hz))
            self.brain.set_inputs(pairs)

    def _homeward(self) -> float | None:
        """Which way to lean to get back to the plants, once far from them."""
        x, y, _ = self.fly.body.position()
        if not self.senses or np.hypot(x, y) < HOME_RANGE:
            return None
        off = np.arctan2(-y, -x) - self.fly.body.heading()
        # full lean when facing away, gentler as it lines up
        return float(np.sin(off) if np.cos(off) > 0 else np.copysign(1, np.sin(off)))

    def step(self) -> np.ndarray:
        """Advance 10 ms. The legs act on what the brain did in the previous 10 ms."""
        self._inputs()
        self.ticks += 1
        thinking = self.worker.submit(self.brain.run, STEP * 1000)
        self.fly.advance(STEP)
        spikes = thinking.result()
        speed, turn = self.link.update(spikes, STEP * 1000)
        self.fly.command(*((speed, turn) if self.connected else (0.0, 0.0)))
        self.fly.body.reach(self.link.mouth if self.connected else 0.0)
        p = self.fly.body.position()
        self.speed += (np.hypot(*(p - self.last)[:2]) / STEP - self.speed) * 0.05
        self.last = p
        if self.things:
            self._live(p)
        return spikes

    def _live(self, p):
        """Eating, drinking and needs. Eating takes a mouth that the brain has extended."""
        s, t = self.senses, self.things
        out = self.link.mouth > 0.3 and self.connected
        self.eating = bool(out and s.on_food)
        self.drinking = bool(out and s.on_water)
        self.needs.step(STEP, self.speed, self.eating, self.drinking)
        if self.eating and s.crumb is not None:
            t.crumb_left[s.crumb] = max(0.0, t.crumb_left[s.crumb] - STEP / 4)
        t.step(STEP, p[:2])
        # On its back for 2 s: set it on its feet again. It cannot right itself.
        self.on_back = self.on_back + STEP if self.fly.body.upright() < 0.3 else 0.0
        if self.on_back > 2:
            self.on_back = 0.0
            self.rescues += 1
            self.fly.body.stand_up()

    # ---- controls
    def drop_food(self):
        b = self.fly.body
        a = b.heading() + self.random.uniform(-0.9, 0.9)
        self.things.drop_crumb(b.position()[:2] + self.random.uniform(5, 8) * np.array([np.cos(a), np.sin(a)]))

    def cast_shadow(self):
        self.things.cast_shadow(str(self.random.choice(["left", "right"])))
