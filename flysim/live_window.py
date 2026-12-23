"""The main window: the fly, driven by its brain."""
from __future__ import annotations

import sys
import time

import glfw
import mujoco as mj
import numpy as np

from .air import BEATS, WINGS
from .brain_window import READOUTS, SIDES, STIMULI, BrainCloud, _trace
from .creature import STEP, Creature
from .window import SPEEDS, Runner, Window

READOUTS = (*READOUTS, ("DNb01", "DNb01", "steer in the air"), ("DNp11", "DNp11", "take off"),
            ("DNp07", "DNp07", "legs out, land"))
HINGE = np.array([[-0.674, 0.395, 0.081], [-0.674, -0.395, 0.081]])  # wing roots, thorax frame

HELP = (("F", "drop food"), ("T", "take off"), ("X", "cast a shadow"), ("N", "make it hungry and thirsty now"),
        ("1 - 8", "force a sense on / off"), ("S", "side: both, left, right"),
        ("0", "forced senses off"), ("W", "urge to wander on / off"),
        ("B", "cut / reconnect brain to body"), ("Space", "pause"),
        ("- and =", "slower / faster time"), ("R", "reset"), ("C", "camera follow on / off"),
        ("Drag, wheel", "orbit, zoom (right button: pan)"), ("H", "next page here"), ("Esc", "quit"))


class LiveRunner(Runner):
    chunk = STEP

    def __init__(self, creature: Creature):
        self.creature = creature
        self.on: set[int] = set()
        self.side = 0
        self.todo = []  # key presses, carried out between two physics steps
        n = creature.brain.n
        self.recent, self.glow = np.zeros(n, np.float32), np.zeros(n, np.float32)
        self.active, self.spin = 0, 0.0
        self.heading = creature.fly.body.heading()
        self.hz = np.zeros((len(READOUTS), 2))
        super().__init__(creature.fly)

    def restart(self):
        self.creature.reset(int(time.perf_counter() * 1000) % 2**31)
        self.recent[:] = 0
        self.glow[:] = 0
        self.spin, self.heading = 0.0, self.fly.body.heading()

    def steer(self, dt):
        side = SIDES[self.side][1]
        self.creature.stimuli = {
            k: (STIMULI[k][2], side if STIMULI[k][4] else None, STIMULI[k][3])
            for k in tuple(self.on)}

    def advance(self, dt):
        c = self.creature
        while self.todo:
            self.todo.pop(0)()
        spikes = c.step()
        self.active = _trace(self.recent, self.glow, spikes, np.float32(np.exp(-dt / 0.1)))
        self.hz = np.array([c.link.hz[cell] for cell, _, _ in READOUTS])
        h = self.fly.body.heading()
        turned = (h - self.heading + np.pi) % (2 * np.pi) - np.pi
        self.heading = h
        self.spin += (np.degrees(turned) / dt - self.spin) * (1 - np.exp(-dt / 0.25))
        self.caption = self.describe()

    def describe(self) -> str:
        """What the body is measurably doing (not what it was told to do)."""
        c = self.creature
        if c.on_back:
            return "fallen over"
        if c.eating or c.drinking:
            return "eating" if c.eating else "drinking"
        if c.flight and c.flight.flying:
            f = c.flight
            if f.mode == "air":
                if f.coming_down:
                    return "coming down"
                side = ", turning " + ("left" if self.spin > 0 else "right") if abs(self.spin) > 60 else ""
                return ("fleeing" if f.why == "escape" else "flying") + side
            return "jumping!" if f.mode == "jump" else "landing"
        v = self.speed_estimate()
        side = "left" if self.spin > 0 else "right"
        turning = abs(self.spin) > 20
        if abs(v) < 1.5:
            return f"turning {side} on the spot" if turning else "resting" if c.senses and c.needs.on["tired"] else "standing"
        doing = "walking" if v > 0 else "backing up"
        return f"{doing}, turning {side}" if turning else doing


class LiveWindow(Window):
    title = "Virtual fruit fly"

    def __init__(self, creature: Creature, size=(1360, 800)):
        super().__init__(creature.fly, size, LiveRunner(creature))
        self.creature = creature
        self.page = 0  # bottom left: 0 needs and senses, 1 switches, 2 keys
        self.cam.distance = 13.0
        self.cloud = BrainCloud(creature.brain)
        sys.setswitchinterval(0.0005)

    def on_focus(self, _w, _focused):
        pass

    def on_key(self, _w, key, _sc, action, _mods):
        if action != glfw.PRESS:
            return
        r, c = self.runner, self.creature
        if glfw.KEY_1 <= key < glfw.KEY_1 + len(STIMULI):
            r.on = r.on ^ {key - glfw.KEY_1}
        elif key == glfw.KEY_0:
            r.on = set()
        elif key == glfw.KEY_S:
            r.side = (r.side + 1) % 3
        elif key == glfw.KEY_W:
            c.wander = not c.wander
        elif key == glfw.KEY_F:
            r.todo.append(c.drop_food)
        elif key == glfw.KEY_T:
            r.todo.append(c.fly_now)
        elif key == glfw.KEY_X:
            r.todo.append(c.cast_shadow)
        elif key == glfw.KEY_N:
            r.todo.append(lambda: c.needs.set(hunger=0.8, thirst=0.7, tired=min(c.needs.level["tired"], 0.3)))
        elif key == glfw.KEY_H:
            self.page = (self.page + 1) % 3
        elif key == glfw.KEY_B:
            c.connected = not c.connected
        elif key in (glfw.KEY_SPACE, glfw.KEY_R, glfw.KEY_C, glfw.KEY_ESCAPE,
                     glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT, glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
            super().on_key(_w, key, _sc, action, _mods)

    def _wing(self, side, stroke):
        """Where a wing is at a point (-1..1) of its beat: position and orientation."""
        d, geom, out = self.view, self.creature.fly.body.wings[side], 1 if side == 0 else -1
        body = d.xmat[self.thorax].reshape(3, 3)
        sweep = -out * np.radians(90 + 65 * stroke)  # from folded back to straight out, and beyond
        c, s = np.cos(sweep), np.sin(sweep)
        turn = body @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ body.T
        root = d.xpos[self.thorax] + body @ HINGE[side]
        return root + turn @ (self.rest[side][0] - root), turn @ self.rest[side][1]

    def place_wings(self):
        """The beats are drawn only: the physics uses their average force (see air.py)."""
        r, d = self.runner, self.view
        self.beating = r.creature.flight.order[WINGS] > 0
        if not self.beating:
            return
        wings = self.creature.fly.body.wings
        self.rest = [(d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy()) for g in wings]
        for side, g in enumerate(wings):
            at, mat = self._wing(side, np.sin(2 * np.pi * BEATS * r.snapshot[1]))
            d.geom_xpos[g], d.geom_xmat[g] = at, mat.ravel()

    def decorate(self):
        """At normal speed 200 beats a second are a blur. In slow motion you see each beat."""
        if not self.beating or self.runner.rate < 0.2:
            return
        scene = self.scene
        for side, g in enumerate(self.creature.fly.body.wings):
            for stroke in np.linspace(-1, 1, 7):
                at, mat = self._wing(side, stroke)
                ghost = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(ghost, mj.mjtGeom.mjGEOM_MESH, np.ones(3), at, mat.ravel(),
                                np.array([.85, .9, .95, .13], np.float32))
                ghost.dataid = 2 * self.model.geom_dataid[g]
                scene.ngeom += 1

    def panels(self, rect):
        r, c = self.runner, self.creature
        _, t, feet, speed, caption = r.snapshot
        box_w, box_h = int(rect.width * 0.32), int(rect.width * 0.17)
        inset = mj.MjrRect(rect.width - box_w, 0, box_w, box_h)
        mj.mjr_rectangle(inset, .03, .03, .05, 1)
        self.cloud.draw((inset.left, inset.bottom, box_w, box_h), r.glow, 1.35, 0, 0, (0, -.05), 0.75)

        grid, font = mj.mjtGridPos, mj.mjtFont.mjFONT_NORMAL
        wishes = ", ".join(c.link.wishes())
        flow = "PAUSED" if r.paused else f"{r.achieved:.2f}x real time (asked {r.rate:g}x)"
        legs = (f"{c.link.speed:.0f} mm/s, turn {c.link.turn:+.2f}" if c.connected
                else "CUT: the body gets nothing")
        if c.flight.flying and c.connected:
            legs = f"turn {c.link.air_turn:+.2f}, height {c.flight.height:.0f} mm"
        mj.mjr_overlay(font, grid.mjGRID_TOPLEFT, rect,
                       "Fly is\nSpeed\nBrain tells " + ("wings" if c.flight.flying else "legs") + "\nBrain also wants\nFeet down\nUrge to wander\n"
                       "Clock\nTime flow",
                       f"{caption}\n{speed:.0f} mm/s\n{legs}\n"
                       f"{wishes + '  (body cannot yet)' if wishes else '-'}\n"
                       + "  ".join(n if f else "--" for n, f in zip(("LF", "LM", "LH", "RF", "RM", "RH"), feet))
                       + f"\n{'on (added by hand)' if c.wander else 'off'}\n{t:.1f} s\n{flow}", self.ctx)
        names, rates = ["Key neurons"], ["left | right   known job"]
        for (_, name, job), (a, b) in zip(READOUTS, r.hz):
            names.append(name)
            rates.append(f"{a:3.0f} | {b:3.0f} Hz   {job}")
        mj.mjr_overlay(font, grid.mjGRID_TOPRIGHT, rect, "\n".join(names), "\n".join(rates), self.ctx)
        for geom, size in c.things.looks():
            self.model.geom_size[geom] = size
        if self.page == 0:
            left, right = ["Hunger", "Thirst", "Tiredness"], []
            for need in ("hunger", "thirst", "tired"):
                n = c.needs.level[need]
                right.append("|" * round(20 * n) + "." * (20 - round(20 * n))
                             + f"  {100 * n:.0f}%" + ("  ACTING ON IT" if c.needs.on[need] else ""))
            words = (list(c.senses.now) + [""] * 3)[:3]
            left += ["Senses", "", "", "F", "X", "T", "H"]
            right += [words[0] or "nothing special", *words[1:], "drop food", "cast a shadow", "take off", "more keys"]
        elif self.page == 2:
            left, right = [k for k, _ in HELP], [v for _, v in HELP]
        else:
            left = ["Force"] + [f"[{k}]" for k, *_ in STIMULI] + ["H"]
            right = [f"side: {SIDES[r.side][0]}  (S changes it)"]
            right += [("ON   " if i in r.on else "off  ") + s[1]
                      + ("" if s[4] else " (left cells only)") for i, s in enumerate(STIMULI)]
            right += ["next page"]
        mj.mjr_overlay(font, grid.mjGRID_BOTTOMLEFT, rect, "\n".join(left), "\n".join(right), self.ctx)
        label = mj.MjrRect(inset.left, box_h - 34, box_w, 34)
        mj.mjr_label(label, font, f"Brain: {r.active} neurons firing", 0, 0, 0, .6, .9, .9, .9, self.ctx)
