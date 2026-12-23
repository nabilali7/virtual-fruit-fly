"""The main window: the fly, driven by its brain."""
from __future__ import annotations

import sys
import time

import glfw
import mujoco as mj
import numpy as np

from .brain_window import READOUTS, SIDES, STIMULI, BrainCloud, _trace
from .creature import STEP, Creature
from .window import SPEEDS, Runner, Window

HELP = (("F", "drop food"), ("X", "cast a shadow"), ("N", "make it hungry and thirsty now"),
        ("1 - 8", "force a sense on / off"), ("S", "side: both, left, right"),
        ("0", "forced senses off"), ("W", "urge to wander on / off"),
        ("B", "cut / reconnect brain to legs"), ("Space", "pause"),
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
                else "CUT: the legs get nothing")
        mj.mjr_overlay(font, grid.mjGRID_TOPLEFT, rect,
                       "Fly is\nSpeed\nBrain tells legs\nBrain also wants\nFeet down\nUrge to wander\n"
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
            left += ["Senses", "", "", "F", "X", "H"]
            right += [words[0] or "nothing special", *words[1:], "drop food", "cast a shadow", "more keys"]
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
