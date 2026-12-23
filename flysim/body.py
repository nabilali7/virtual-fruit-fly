"""The fly's body (NeuroMechFly, via FlyGym) standing in a simple world."""
from __future__ import annotations

import mujoco as mj
import numpy as np
from flygym import Simulation
from flygym.anatomy import ContactBodiesPreset
from flygym.compose import ContactParams, FlatGroundWorld
from flygym.utils.math import Rotation3D
from flygym.utils.mjcf import add_texture
from flygym_demo.complex_terrain import PreprogrammedSteps, make_locomotion_fly

LEGS = ("lf", "lm", "lh", "rf", "rm", "rh")  # left/right, front/middle/hind
TIMESTEP = 2e-4  # s


class Meadow(FlatGroundWorld):
    """Flat ground with softer colours. Grass, flower and water come in stage 4."""

    def __init__(self):
        super().__init__(name="meadow", half_size=500)
        for tex in self.mjcf_root.textures:
            if tex.name == "checker":
                tex.rgb1, tex.rgb2 = (0.62, 0.56, 0.42), (0.68, 0.62, 0.48)
        for mat in self.mjcf_root.materials:
            if mat.name == "grid":
                mat.reflectance = 0.0
                mat.texrepeat = (250, 250)  # one full checker = 4 mm, square = 2 mm

        self.mjcf_root.visual.headlight.ambient = (0.35, 0.35, 0.35)
        self.mjcf_root.visual.headlight.diffuse = (0.25, 0.25, 0.25)
        self.mjcf_root.visual.quality.shadowsize = 2048

    def add_sun(self, body):
        """A light that travels with the fly, so its shadow stays sharp."""
        body.add_light(name="sun", type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
                       mode=mj.mjtCamLight.mjCAMLIGHT_TRACK, pos=(-3, 4, 12), dir=(3, -4, -12),
                       diffuse=(0.75, 0.72, 0.65), castshadow=True)

    def _add_skybox(self):
        add_texture(self.mjcf_root, name="skybox", type="skybox", builtin="gradient",
                    rgb1=(0.55, 0.72, 0.90), rgb2=(0.93, 0.95, 0.96), width=256, height=256)


class Body:
    """Compiled physics model plus the few index lookups the rest of the code needs."""

    def __init__(self, timestep: float = TIMESTEP, friction: float = 1.0, adhesion: float = 40.0):
        fly = make_locomotion_fly(name="fly", colorize=True, adhesion_gain=adhesion)
        world = Meadow()
        world.add_fly(
            fly, [0, 0, 0.8], Rotation3D("quat", [1, 0, 0, 0]),
            bodysegs_with_ground_contact=ContactBodiesPreset.LEGS_THORAX_ABDOMEN_HEAD,
            ground_contact_params=ContactParams(sliding_friction=friction),
            add_ground_contact_sensors=False,
        )
        world.add_sun(fly.bodyseg_to_mjcfbody[fly.root_segment])
        self.sim = Simulation(world, timestep=timestep)
        self.model, self.data = self.sim.mj_model, self.sim.mj_data
        m = self.model
        # FlyGym's extra anti-slip pass costs a third of the time; foot slip measured
        # the same without it (about 1-4 mm/s while walking).
        m.opt.noslip_iterations = 0
        self.dof_order = fly.get_actuated_jointdofs_order("position")
        self.steps = PreprogrammedSteps()

        def actuator(name):
            i = mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, name)
            assert i >= 0, name
            return i

        self.joint_ctrl = np.array(
            [actuator(f"fly/{d.name}-position") for d in self.dof_order])
        self.adhesion_ctrl = np.array([actuator(f"fly/{l}_tarsus5-adhesion") for l in LEGS])
        self.foot_bodies = np.array([m.body(f"fly/{l}_tarsus5").id for l in LEGS])
        self.thorax = m.body("fly/c_thorax").id
        self.ground = m.geom("ground_plane").id
        # geom id -> leg number (-1 = not a leg)
        self.geom_leg = np.full(m.ngeom, -1)
        self.geom_is_fly = np.array([m.geom(i).name.startswith("fly/") for i in range(m.ngeom)])
        for g in range(m.ngeom):
            part = m.geom(g).name.removeprefix("fly/")
            if part[:2] in LEGS and part[2:3] == "_":
                self.geom_leg[g] = LEGS.index(part[:2])

    def ground_contacts(self) -> np.ndarray:
        """Which of the six legs physically touch the ground right now."""
        c = self.data.contact
        touching = np.zeros(6, bool)
        if self.data.ncon:
            g1, g2 = c.geom1, c.geom2
            other = np.where(g1 == self.ground, g2, np.where(g2 == self.ground, g1, -1))
            legs = self.geom_leg[other[(other >= 0) & (c.dist < 0.002)]]
            touching[legs[legs >= 0]] = True
        return touching

    def body_touching_ground(self) -> bool:
        """True if the head, thorax or abdomen is on the floor (the fly has fallen)."""
        c = self.data.contact
        if not self.data.ncon:
            return False
        other = np.where(c.geom1 == self.ground, c.geom2, c.geom1)
        return bool(np.any((self.geom_leg[other] < 0) & self.geom_is_fly[other]))

    def heading(self) -> float:
        r = self.data.xmat[self.thorax]
        return float(np.arctan2(r[3], r[0]))

    def upright(self) -> float:
        """1 = level, 0 = on its side, -1 = upside down."""
        return float(self.data.xmat[self.thorax][8])

    def position(self) -> np.ndarray:
        return self.data.xpos[self.thorax].copy()
