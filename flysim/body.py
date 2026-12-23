"""The fly's body (NeuroMechFly, via FlyGym) standing in a simple world."""
from __future__ import annotations

import mujoco as mj
import numpy as np
from flygym import Simulation
from flygym.anatomy import BodySegment, ContactBodiesPreset
from flygym.compose import ContactParams
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import PreprogrammedSteps, make_locomotion_fly

from .world import Meadow

LEGS = ("lf", "lm", "lh", "rf", "rm", "rh")  # left/right, front/middle/hind
TIMESTEP = 2e-4  # s


class Body:
    """Compiled physics model plus the few index lookups the rest of the code needs."""

    def __init__(self, timestep: float = TIMESTEP, friction: float = 1.0, adhesion: float = 40.0,
                 plants: bool = False):
        fly = make_locomotion_fly(name="fly", colorize=True, adhesion_gain=adhesion)
        self._add_mouth(fly)
        world = Meadow(plants)
        world.add_fly(
            fly, [0, 0, 0.8], Rotation3D("quat", [1, 0, 0, 0]),
            bodysegs_with_ground_contact=ContactBodiesPreset.LEGS_THORAX_ABDOMEN_HEAD,
            ground_contact_params=ContactParams(sliding_friction=friction),
            add_ground_contact_sensors=False,
        )
        if plants:
            parts = ["c_head", "l_eye", "r_eye", "c_thorax"] + [
                f"{l}_{link}" for l in LEGS for link in ("tibia", "tarsus1")]
            world.connect_grass("fly", [f"fly/{p}" for p in parts])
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
        free = next(j for j in range(m.njnt) if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE)
        self.free_q, self.free_v = m.jnt_qposadr[free], m.jnt_dofadr[free]
        self.wings = [m.geom(f"fly/{w}_wing").id for w in "lr"]
        self.grounds = np.array([m.geom(g.name).id for g in world.ground_geoms])
        self.mouth_ctrl = np.array([actuator("fly/rostrum-reach"), actuator("fly/haustellum-reach")])
        self.mouth = m.geom("fly/c_haustellum").id
        self.geom_grass = np.array([m.geom(i).name.startswith("grass") for i in range(m.ngeom)])
        head = {"l_eye": 0, "r_eye": 1, "c_head": 2}  # left, right, both
        self.geom_head = np.array([head.get(m.geom(i).name.removeprefix("fly/"), -1)
                                   for i in range(m.ngeom)])
        # geom id -> leg number (-1 = not a leg)
        self.geom_leg = np.full(m.ngeom, -1)
        for g in range(m.ngeom):
            part = m.geom(g).name.removeprefix("fly/")
            if part[:2] in LEGS and part[2:3] == "_":
                self.geom_leg[g] = LEGS.index(part[:2])

    def place(self, x: float, y: float, heading: float):
        """Put the fly somewhere. Only for tests and resets, never while it walks."""
        m, d = self.model, self.data
        a = self.free_q
        d.qpos[a:a + 2] = x, y
        d.qpos[a + 3:a + 7] = np.cos(heading / 2), 0, 0, np.sin(heading / 2)
        mj.mj_forward(m, d)

    def whole_inertia(self, parts) -> np.ndarray:
        """How hard the whole fly is to roll, pitch and yaw, about its centre of mass."""
        m, d = self.model, self.data
        mj.mj_forward(m, d)
        total = np.zeros(3)
        for i in parts:
            r = d.ximat[i].reshape(3, 3)
            o = d.xipos[i] - d.subtree_com[self.thorax]
            total += np.diag(r @ np.diag(m.body_inertia[i]) @ r.T) + m.body_mass[i] * (o @ o - o ** 2)
        return total

    def stand_up(self):
        """Lift a fallen fly and set it on its feet where it is."""
        x, y, _ = self.position()
        h = self.heading()
        m, d = self.model, self.data
        for j in range(m.njnt):  # legs back to the starting pose, grass left alone
            if m.joint(j).name.startswith("fly"):
                q, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
                n, k = (7, 6) if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE else (1, 1)
                d.qpos[q:q + n] = m.key("neutral").qpos[q:q + n]
                d.qvel[v:v + k] = 0
        self.place(x, y, h)

    @staticmethod
    def _add_mouth(fly):
        """Two joints and motors so the mouth (proboscis) can fold out. FlyGym's is rigid."""
        for name, kp in (("rostrum", 6.0), ("haustellum", 3.0)):
            j = fly.bodyseg_to_mjcfbody[BodySegment(f"c_{name}")].add_joint(
                name=f"{name}-reach", type=mj.mjtJoint.mjJNT_HINGE, axis=(0, 1, 0), armature=1e-4)
            j.damping[0] = 0.05
            a = fly.mjcf_root.add_actuator(name=f"{name}-reach", target=f"{name}-reach",
                                           trntype=mj.mjtTrn.mjTRN_JOINT)
            a.set_to_position(kp=kp)

    def reach(self, amount: float):
        """0 = mouth folded away, 1 = fully extended."""
        self.data.ctrl[self.mouth_ctrl] = -0.55 * amount, 1.5 * amount

    def _touching(self):
        """Parts of the fly that touch something to stand on."""
        c = self.data.contact
        first, second = np.isin(c.geom1, self.grounds), np.isin(c.geom2, self.grounds)
        return np.where(first, c.geom2, c.geom1)[(first | second) & (c.dist < 0.002)]

    def ground_contacts(self) -> np.ndarray:
        """Which of the six legs physically touch the ground (or the flower) right now."""
        touching = np.zeros(6, bool)
        if self.data.ncon:
            legs = self.geom_leg[self._touching()]
            touching[legs[legs >= 0]] = True
        return touching

    def body_touching_ground(self) -> bool:
        """True if the head, thorax or abdomen is on the floor."""
        return bool(self.data.ncon and np.any(self.geom_leg[self._touching()] < 0))

    def head_on_grass(self) -> tuple[bool, bool]:
        """Is grass touching the left / right side of the head?"""
        c = self.data.contact
        if not self.data.ncon:
            return False, False
        grass1, grass2 = self.geom_grass[c.geom1], self.geom_grass[c.geom2]
        hit = np.where(grass1, c.geom2, c.geom1)[(grass1 | grass2) & (c.dist < 0.01)]
        part = self.geom_head[hit]
        return bool(np.isin(part, (0, 2)).any()), bool(np.isin(part, (1, 2)).any())

    def heading(self) -> float:
        r = self.data.xmat[self.thorax]
        return float(np.arctan2(r[3], r[0]))

    def upright(self) -> float:
        """1 = level, 0 = on its side, -1 = upside down."""
        return float(self.data.xmat[self.thorax][8])

    def position(self) -> np.ndarray:
        return self.data.xpos[self.thorax].copy()
