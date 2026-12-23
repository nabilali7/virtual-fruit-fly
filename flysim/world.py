"""The little world: grass that bends, a low flower with nectar, a water drop, crumbs, a shadow.

Everything here is physics or bookkeeping. Nothing in this file moves the fly.
Lengths are in mm.
"""
from __future__ import annotations

import mujoco as mj
import numpy as np
from flygym.compose import FlatGroundWorld
from flygym.utils.mjcf import add_texture

FLOWER, FLOWER_R, FLOWER_H = np.array([17.0, 9.0]), 5.0, 0.45
NECTAR_R = 2.2
WATER, WATER_R = np.array([9.0, -15.0]), 2.0
GRASS = np.array([[9, -4], [12, 17], [-8, 6], [-6, -9], [24, -5], [1, 14]], float)
BLADE, PARTS = 13.5, 3          # height, number of bending pieces
CRUMBS, CRUMB_R = 3, 0.5
FAR = 500.0                     # where unused crumbs wait
SHAPE = mj.mjtGeom


class Meadow(FlatGroundWorld):
    """Flat ground, plus the plants and drops when `full` is set."""

    def __init__(self, full: bool = True):
        super().__init__(name="meadow", half_size=600)
        self.full = full
        root = self.mjcf_root
        for tex in root.textures:
            if tex.name == "checker":
                tex.rgb1, tex.rgb2 = (0.62, 0.56, 0.42), (0.68, 0.62, 0.48)
        for mat in root.materials:
            if mat.name == "grid":
                mat.reflectance = 0.0
                mat.texrepeat = (300, 300)
        root.visual.headlight.ambient = (0.35, 0.35, 0.35)
        root.visual.headlight.diffuse = (0.25, 0.25, 0.25)
        root.visual.quality.shadowsize = 2048
        if full:
            self._flower()
            self._water()
            for k, (x, y) in enumerate(GRASS):
                self._blade(k, x, y)
            self._crumbs()
            self._shadow()

    def _add_skybox(self):
        add_texture(self.mjcf_root, name="skybox", type="skybox", builtin="gradient",
                    rgb1=(0.55, 0.72, 0.90), rgb2=(0.93, 0.95, 0.96), width=256, height=256)

    def add_sun(self, body):
        """A light that travels with the fly, so its shadow stays sharp."""
        body.add_light(name="sun", type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
                       mode=mj.mjtCamLight.mjCAMLIGHT_TRACK, pos=(-3, 4, 12), dir=(3, -4, -12),
                       diffuse=(0.75, 0.72, 0.65), castshadow=True)

    def _show(self, body, shape, size, rgba, name=None, **kw):
        """A shape that is only seen, never touched."""
        return body.add_geom(type=shape, size=size, rgba=rgba, contype=0, conaffinity=0,
                             mass=0, **({"name": name} if name else {}), **kw)

    def _flower(self):
        base = self.mjcf_root.worldbody
        x, y = FLOWER
        # What the feet stand on: one flat dome. It joins the ground surfaces, so every body
        # part that can touch the ground can also touch the flower.
        dome = base.add_geom(name="flower", type=SHAPE.mjGEOM_ELLIPSOID, pos=(x, y, 0),
                             size=(FLOWER_R, FLOWER_R, FLOWER_H), rgba=(0.93, 0.45, 0.62, 1),
                             contype=0, conaffinity=0)
        self.ground_geoms.append(dome)
        for k in range(8):  # petals around the dome, flat on the ground
            a = k * np.pi / 4
            self._show(base, SHAPE.mjGEOM_ELLIPSOID, (2.6, 1.7, 0.10), (0.97, 0.62, 0.76, 1),
                       pos=(x + 4.6 * np.cos(a), y + 4.6 * np.sin(a), 0.05),
                       quat=(np.cos(a / 2), 0, 0, np.sin(a / 2)))
        self._show(base, SHAPE.mjGEOM_ELLIPSOID, (NECTAR_R, NECTAR_R, 0.40), (1.0, 0.80, 0.15, 1),
                   pos=(x, y, 0.12), name="nectar")

    def _water(self):
        self._show(self.mjcf_root.worldbody, SHAPE.mjGEOM_ELLIPSOID, (WATER_R, WATER_R, 0.55),
                   (0.45, 0.70, 0.95, 0.55), pos=(*WATER, 0), name="water")

    def _blade(self, k, x, y):
        """A stiff-springed chain. Pushing it bends it; it swings back."""
        turn = 0.9 * k
        parent, z, length = self.mjcf_root.worldbody, 0.0, BLADE / PARTS
        for p in range(PARTS):
            body = parent.add_body(name=f"grass{k}_{p}", pos=(x, y, 0) if p == 0 else (0, 0, length),
                                   quat=(np.cos(turn / 2), 0, 0, np.sin(turn / 2)) if p == 0
                                   else (np.cos(.05), 0, np.sin(.05), 0), gravcomp=1)
            for axis, name in (((1, 0, 0), "a"), ((0, 1, 0), "b")):
                j = body.add_joint(name=f"grass{k}_{p}{name}", type=mj.mjtJoint.mjJNT_HINGE, axis=axis)
                j.stiffness[0] = (6, 6, 4)[p]     # softer than this is limp, stiffer trips the fly
                j.damping[0] = (0.4, 0.25, 0.10)[p]
            r = 0.16 - 0.04 * p
            body.add_geom(name=f"grass{k}_{p}", type=SHAPE.mjGEOM_CAPSULE, size=(r, 0, 0),
                          fromto=(0, 0, r, 0, 0, length), density=3e-4, contype=0, conaffinity=0,
                          rgba=(0.30, 0.55, 0.20, 1))
            self._show(body, SHAPE.mjGEOM_ELLIPSOID, (0.09, (0.55, 0.45, 0.28)[p], length * 0.56),
                       (0.36, 0.64, 0.24, 1), pos=(0, 0, length / 2))
            parent = body

    def _crumbs(self):
        for k in range(CRUMBS):
            b = self.mjcf_root.worldbody.add_body(name=f"crumb{k}", pos=(FAR + 5 * k, 0, 0), mocap=True)
            self._show(b, SHAPE.mjGEOM_SPHERE, (CRUMB_R, 0, 0), (1.0, 0.95, 0.80, 1), name=f"crumb{k}")

    def _shadow(self):
        b = self.mjcf_root.worldbody.add_body(name="shadow", pos=(FAR, 0, 0), mocap=True)
        self._show(b, SHAPE.mjGEOM_CYLINDER, (1, 0.004, 0), (0.05, 0.05, 0.08, 0.55), name="shadow")

    def connect_grass(self, fly_name: str, geoms: list[str]):
        """Let the listed fly parts push the lower two pieces of every blade."""
        for k in range(len(GRASS)):
            for p in range(2):
                for g in geoms:
                    self.mjcf_root.add_pair(name=f"{g}-grass{k}_{p}", geomname1=g,
                                            geomname2=f"grass{k}_{p}", friction=(.3, .3, .01, 1e-4, 1e-4),
                                            solref=(6e-4, 1), solimp=(.9, .95, .01, .5, 2), condim=3)


class Things:
    """Where the food, water and shadow are right now, and how much is left."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        mocap = lambda n: model.body(n).mocapid[0]  # noqa: E731
        self.crumb_mocap = [mocap(f"crumb{k}") for k in range(CRUMBS)]
        self.crumb_geom = [model.geom(f"crumb{k}").id for k in range(CRUMBS)]
        self.shadow_mocap, self.shadow_geom = mocap("shadow"), model.geom("shadow").id
        self.reset()

    def reset(self):
        self.crumb_left = np.zeros(CRUMBS)
        self.crumb_xy = np.full((CRUMBS, 2), FAR)
        self.crumb_z = np.zeros(CRUMBS)
        self.next = 0
        self.shadow_t, self.shadow_side = None, "left"
        self._place()

    def drop_crumb(self, xy):
        k = self.next
        self.next = (k + 1) % CRUMBS
        self.crumb_left[k], self.crumb_xy[k], self.crumb_z[k] = 1.0, xy, 8.0

    def cast_shadow(self, side: str):
        self.shadow_t, self.shadow_side = 0.0, side

    def shadow_strength(self) -> float:
        """0..1: how strongly the shadow is looming right now. It grows for 0.6 s, then passes."""
        t = self.shadow_t
        return 0.0 if t is None or t > 0.7 else min(1.0, t / 0.4)

    def step(self, dt, fly_xy):
        self.crumb_z = np.maximum(self.crumb_z - 60 * dt, 0.25)
        if self.shadow_t is not None:
            self.shadow_t += dt
            self.shadow_xy = fly_xy
            if self.shadow_t > 1.0:
                self.shadow_t = None
        self._place()

    def _place(self):
        d = self.data
        for k, m in enumerate(self.crumb_mocap):
            there = self.crumb_left[k] > 0
            d.mocap_pos[m] = (*(self.crumb_xy[k] if there else (FAR + 5 * k, 0)), self.crumb_z[k])
        d.mocap_pos[self.shadow_mocap] = ((*self.shadow_xy, 0.01) if self.shadow_t is not None
                                          else (FAR, 20, 0))

    def looks(self):
        """Changing sizes, for the drawing side: [(geom, size)]."""
        r = 0.01 + 16 * min(1.0, (self.shadow_t or 0) / 0.6)
        return [(g, (CRUMB_R * max(left, 0.05) ** (1 / 3), 0, 0))
                for g, left in zip(self.crumb_geom, self.crumb_left)] + [(self.shadow_geom, (r, .004, 0))]
