"""The fly's senses and needs: what is around it -> which input neurons fire, how fast.

HAND-MADE, all of it. The model has no working eye or tongue, so this file looks at where
things are and drives the neurons a real eye, tongue or bristle would drive. What the fly
then does is up to the wiring.
"""
from __future__ import annotations

import numpy as np

from . import world as W

SIGHT = 60.0       # mm; further away the flower is too small for a fly's eye
SMELL_RANGE = 9.0  # mm, distance at which a smell has faded to about a third


class Needs:
    """Hunger, thirst and tiredness, each 0..1. A need switches on when high and stays on
    until it is nearly satisfied. Sped up a lot compared with a real fly."""
    START = dict(hunger=0.60, thirst=0.35, tired=0.10)
    ON = dict(hunger=0.55, thirst=0.55, tired=0.90)
    OFF = dict(hunger=0.08, thirst=0.08, tired=0.25)

    def __init__(self):
        self.reset()

    def reset(self):
        self.level = dict(self.START)
        self.on = {k: v >= self.ON[k] for k, v in self.level.items()}

    def set(self, **levels):
        self.level.update(levels)
        self.on = {k: v >= self.ON[k] for k, v in self.level.items()}

    def step(self, dt, speed, eating, drinking):
        n = self.level
        n["hunger"] += dt * (-1 / 7 if eating else 1 / 200)
        n["thirst"] += dt * (-1 / 6 if drinking else 1 / 160)
        n["tired"] += dt * (abs(speed) / 10 / 70 if abs(speed) > 1.5
                            else -1 / 20 if self.on["tired"] else -1 / 200)
        for k in n:
            n[k] = float(np.clip(n[k], 0, 1))
            self.on[k] = n[k] > (self.OFF[k] if self.on[k] else self.ON[k])


class Senses:
    def __init__(self, body, things):
        self.body, self.things = body, things
        self.smell_on = True
        self.reset()

    def reset(self):
        self.now = []          # plain words for the panel
        self.target, self.distance = None, 0.0
        self.on_food = self.on_water = None
        self.crumb = None

    # ---- where things are
    def _see(self, xy):
        """Direction (degrees, + = left) and distance from the head."""
        b = self.body
        p, h = b.position()[:2], b.heading()
        d = np.asarray(xy) - p - 0.8 * np.array([np.cos(h), np.sin(h)])
        a = np.degrees(np.arctan2(d[1], d[0]) - h)
        return (a + 180) % 360 - 180, float(np.hypot(*d))

    def _food_spots(self):
        t = self.things
        spots = [(W.FLOWER, W.NECTAR_R, None)]
        return spots + [(t.crumb_xy[k], W.CRUMB_R + 0.7, k) for k in range(W.CRUMBS) if t.crumb_left[k] > 0]

    def _feel(self):
        """What the feet and the mouth are standing in."""
        d = self.body.data
        feet = d.xpos[self.body.foot_bodies][self.body.ground_contacts(), :2]
        points = np.vstack([feet, d.geom_xpos[self.body.mouth][None, :2]])

        def within(xy, r):
            return bool((np.hypot(*(points - xy).T) < r).any())

        self.on_food = self.on_water = self.crumb = None
        for xy, r, k in self._food_spots():
            if within(xy, r):
                self.on_food, self.crumb = "crumb" if k is not None else "nectar", k
        if within(W.WATER, W.WATER_R):
            self.on_water = "water"

    def rates(self, needs: Needs, flight=None) -> list:
        """[(neuron group, side, Hz)] for this moment."""
        out, words = [], []
        flying = flight is not None and flight.flying
        self._feel()
        if flying:  # feet and mouth are in the air
            self.on_food = self.on_water = self.crumb = None

        def add(group, left, right):
            for side, hz in (("left", left), ("right", right)):
                hz = 5 * round(hz / 5)
                if hz >= 5:
                    out.append((group, side, hz))

        # --- taste. Real feet taste sugar through the nerve cord, which is missing here, so
        #     feet and mouth both drive the mouth's sugar / water cells. Needs set the gain.
        if self.on_food:
            words.append(f"tastes {self.on_food}")
            if needs.on["hunger"]:
                out.append(("neu_sugar", None, 150))
        if self.on_water:
            words.append("tastes water")
            if needs.on["thirst"]:
                out.append(("neu_water", None, 240))

        # --- sight of something it needs: LC10a on the side it is on, LC9 when it is ahead.
        self.target = None
        resting = needs.on["tired"]
        tasting = (self.on_food and needs.on["hunger"]) or (self.on_water and needs.on["thirst"])
        if not resting and not tasting:
            wanted = []
            if needs.on["hunger"]:
                spots = [(self._see(xy), "flower" if k is None else "crumb") for xy, _, k in self._food_spots()]
                wanted.append((needs.level["hunger"], min(spots, key=lambda s: s[0][1])))
            if needs.on["thirst"]:
                wanted.append((needs.level["thirst"], (self._see(W.WATER), "water")))
            wanted = [w for w in wanted if w[1][0][1] < SIGHT]
            if wanted:
                (angle, distance), name = max(wanted, key=lambda w: w[0])[1]
                if abs(angle) < 150:  # flies see nearly all round, except straight behind
                    self.target, self.distance = name, distance
                    words.append(f"sees {name} {'left' if angle > 0 else 'right'}, {distance:.0f} mm")
                    pull = 100 * min(1.0, abs(angle) / 25)
                    add("LC10a", pull if angle > 0 else 0, pull if angle < 0 else 0)
                    ahead = 50 * max(0.0, 1 - abs(angle) / 50)
                    if not flying:  # LC9 is for walking
                        add("LC9", ahead, ahead)

        # --- a grass stem close by: LC16 on that side, stronger the nearer it is
        near = [0.0, 0.0]
        for xy in W.GRASS:
            angle, distance = self._see(xy)
            reach = 12 if flying else 4  # things come closer faster in the air
            if distance < reach and abs(angle) < 80:
                near[int(angle < 0)] = max(near[int(angle < 0)], 100 * (1 - distance / reach))
        if max(near) >= 10:
            words.append("grass close " + ("left" if near[0] > near[1] else "right"))
            add("LPLC2" if flying else "LC16", *near)

        # --- the ground coming up to meet it, on both sides
        if flight is not None and flight.coming_down and flight.height < 5:
            words.append("ground close below")
            add("LPLC4", 100, 100)

        # --- grass touching the head: eye bristles
        left, right = self.body.head_on_grass()
        if left or right:
            words.append("grass on its head")
            add("BM_InOm", 100 * left, 100 * right)

        # --- a growing shadow: looming cells, stronger on the side it comes from
        s = self.things.shadow_strength()
        if s:
            words.append("shadow!")
            strong, weak = 140 * s, 50 * s
            add("looming", *((strong, weak) if self.things.shadow_side == "left" else (weak, strong)))

        # --- smell of nectar at the two antennae. Ignored while resting.
        if self.smell_on and not resting and not flying:
            angle, distance = self._see(W.FLOWER)
            strength = 40 * np.exp(-max(0.0, distance - W.FLOWER_R) / SMELL_RANGE)
            lean = 0.2 * np.sin(np.radians(angle))
            if strength >= 8:
                words.append("smells nectar")
            add("smell", strength * (1 + lean), strength * (1 - lean))
        self.now = words
        return out
