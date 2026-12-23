"""Brain and body together, exchanging signals every 10 ms of simulated time."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .brain import Brain
from .flight import Flight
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
        self.off_left, self.air_left, self.air_rates = 12.0, 0.0, (0, 0)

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

    def step_flight(self, dt, flying, ready, homeward):
        """Now and then: take off. In the air: turn this way or that. Same idea, other cells."""
        r = self.random
        if not flying:
            self.air_left, self.air_rates = 0.0, (0, 0)
            self.off_left = self.off_left - dt if ready else max(self.off_left, 1.0)
            if self.off_left > 0:
                return ()
            if self.off_left < -0.4:
                self.off_left = float(6 + r.exponential(14))
            return (("DNp11", "left", 120), ("DNp11", "right", 120))
        self.air_left -= dt
        if self.air_left <= 0:
            self.air_left = float(r.uniform(0.15, 0.5))
            lean = r.uniform(-1, 1) * (r.random() < 0.6) if homeward is None else homeward
            if homeward is not None:
                self.air_left = 0.1
            self.air_rates = tuple(5 * round(100 * max(0.0, x) / 5) for x in (lean, -lean))
        return tuple(("DNb01", side, hz) for side, hz in zip(("left", "right"), self.air_rates) if hz)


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
        self.flight = Flight(self.fly) if world else None
        self.can_fly = world
        self.take_off = 0.0  # seconds left of a take-off asked for by key
        self.reset(seed)

    def reset(self, seed: int = 1):
        self.fly.reset()
        self.brain.reset(seed)
        self.link.reset()
        self.urge.reset(seed)
        self.random = np.random.default_rng(seed)
        self.applied = None
        self.ticks = 0
        self.take_off = 0.0
        if self.flight:
            self.flight.reset()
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
                self.sensed = [(g, s or "", hz) for g, s, hz in self.senses.rates(self.needs, self.flight)]
            wanted += self.sensed
        if self.wander:
            rates = self.urge.step(STEP, self._homeward())
            # The urge gives way when the fly rests or has something to go to or eat.
            busy = self.senses and (self.needs.on["tired"] or self.senses.target or self.link.mouth > 0)
            flying = bool(self.flight and self.flight.flying)
            if self.can_fly:
                wanted += self.urge.step_flight(STEP, flying, not busy or self._far_target(), self._homeward()) if (
                    not flying or not busy) else ()
            if not busy and not flying:
                wanted += [("DNp09", side, hz) for side, hz in zip(("left", "right"), rates) if hz]
        if self.take_off > 0:
            self.take_off -= STEP
            wanted += [("DNp11", side, 150) for side in ("left", "right")]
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

    def _far_target(self) -> bool:
        """Something it needs is in sight, but a long walk away: a reason to fly."""
        s = self.senses
        return bool(s.target and s.distance > 25 and not self.needs.on["tired"])

    def step(self) -> np.ndarray:
        """Advance 10 ms. The legs act on what the brain did in the previous 10 ms."""
        self._inputs()
        self.ticks += 1
        thinking = self.worker.submit(self.brain.run, STEP * 1000)
        self.fly.advance(STEP)
        spikes = thinking.result()
        speed, turn = self.link.update(spikes, STEP * 1000)
        self.fly.command(*((speed, turn) if self.connected else (0.0, 0.0)))
        if self.flight and self.can_fly:
            s = self.senses
            self.flight.step(STEP, self.link, self.connected, s.distance if s.target else None,
                             self.needs.on["tired"])
        self.fly.body.reach(self.link.mouth if self.connected and not (self.flight and self.flight.flying) else 0.0)
        p = self.fly.body.position()
        self.speed += (np.hypot(*(p - self.last)[:2]) / STEP - self.speed) * 0.05
        self.last = p
        if self.things:
            self._live(p)
        return spikes

    def _live(self, p):
        """Eating, drinking and needs. Eating takes a mouth that the brain has extended."""
        s, t = self.senses, self.things
        out = self.link.mouth > 0.3 and self.connected and not self.flight.flying
        self.eating = bool(out and s.on_food)
        self.drinking = bool(out and s.on_water)
        # flying is as tiring as walking at 15 mm/s
        self.needs.step(STEP, 15.0 if self.flight.flying else self.speed, self.eating, self.drinking)
        if self.eating and s.crumb is not None:
            t.crumb_left[s.crumb] = max(0.0, t.crumb_left[s.crumb] - STEP / 4)
        t.step(STEP, p[:2])
        # On its back for 2 s: set it on its feet again. It cannot right itself.
        self.on_back = self.on_back + STEP if self.fly.body.upright() < 0.3 and not self.flight.flying else 0.0
        if self.on_back > 2:
            self.on_back = 0.0
            self.rescues += 1
            self.fly.body.stand_up()

    # ---- controls
    def drop_food(self):
        b = self.fly.body
        a = b.heading() + self.random.uniform(-0.9, 0.9)
        self.things.drop_crumb(b.position()[:2] + self.random.uniform(5, 8) * np.array([np.cos(a), np.sin(a)]))

    def fly_now(self):
        """The urge to take off, by key: nudges both DNp11 neurons for a moment."""
        self.take_off = 0.4

    def cast_shadow(self):
        self.things.cast_shadow(str(self.random.choice(["left", "right"])))
