"""Static B601-DM manipulation with a free rigid body and contact-based scoring."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

TASK = "sx_pick_place"
PROMPT = "Pick up the red cube with the left gripper and place it on the green circle."
TABLE_Z = 0.75
HALF = 0.022
REST = TABLE_Z + HALF
FINGERS = ("left_gripper_left", "left_gripper_right")
HOME = (-0.55, -1.65, -1.5, 1.42079633, 0, -0.55)


def add_scene(spec):
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    # The one-piece URDF convex hull bridges the pad to the rack across
    # the jaw opening. Retain that hull for table contact. For block
    # contact approximate the two parts separately in each finger frame.
    for side in ("left", "right"):
        for finger, sign in (("left", 1), ("right", -1)):
            body = spec.body(f"{side}_gripper_{finger}")
            for geom in body.geoms:
                if geom.contype:
                    geom.contype = 8
            for pos, size in (
                ([0.006, sign * 0.013, 0], [0.006, 0.029, 0.008]),
                ([-0.012, -sign * 0.031, 0], [0.046, 0.016, 0.019]),
            ):
                body.add_geom(
                    type=mj.mjtGeom.mjGEOM_BOX, pos=pos, size=size, contype=1, conaffinity=0, rgba=[0] * 4, mass=0
                )
    block = spec.worldbody.add_body(name="block", pos=[0.46, 0.41, REST])
    block.add_freejoint(name="block")
    block.add_geom(
        name="block",
        type=mj.mjtGeom.mjGEOM_BOX,
        size=[HALF] * 3,
        rgba=[0.95, 0.04, 0.02, 1],
        mass=0.045,
        friction=[1.2, 0.003, 0.0001],
        condim=4,
        solref=[0.005, 1],
        priority=1,
        contype=4,
        conaffinity=3,
    )
    spec.worldbody.add_site(
        name="target",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.54, 0.22, TABLE_Z + 0.0002],
        size=[0.065, 0.0002, 0],
        rgba=[0.02, 0.8, 0.13, 1],
    )


def place(model, data, rng):
    pick = [0.46, 0.41] + rng.uniform(-0.045, 0.045, 2)
    goal = [0.54, 0.22] + rng.uniform(-0.045, 0.045, 2)
    data.joint("block").qpos[:3] = [*pick, REST]
    model.site("target").pos[:2] = goal
    mj.mj_forward(model, data)
    return np.array([*goal, REST])


@dataclass
class Progress:
    start: np.ndarray
    peak: float = 0.0
    lifted: bool = False
    carried: bool = False
    lowered: bool = False
    settled: int = 0
    table_hit: bool = False

    def update(self, model, data, *, tick=False):
        fingers = set()
        support = touch = False
        for contact in data.contact:
            if contact.efc_address < 0:
                continue
            a, b = (model.geom(g) for g in contact.geom)
            names = {a.name, b.name}
            if "block" in names:
                other = b if a.name == "block" else a
                if other.name == "table":
                    support = True
                else:
                    touch = True
                    fingers.add(model.body(other.bodyid[0]).name)
            elif "table" in names:
                self.table_hit = True
        held = all(f in fingers for f in FINGERS)
        # mj_step leaves contacts and xpos at the beginning of its interval.
        # Check continuity there, then score at each forwarded control boundary.
        if not held and not self.lowered:
            self.lifted = self.carried = False
        if not tick:
            return
        block = data.body("block").xpos
        distance = np.linalg.norm(block[:2] - data.site("target").xpos[:2])
        lift = block[2] - REST
        if held:
            self.peak = max(self.peak, float(lift))
            if lift >= 0.05:
                if np.linalg.norm(block[:2] - self.start) <= 0.03:
                    self.lifted = True
                if self.lifted and distance <= 0.03:
                    self.carried = True
            if self.carried and distance <= 0.03 and lift <= 0.012:
                self.lowered = True
        v = data.joint("block").qvel
        released = (
            self.lowered
            and support
            and not touch
            and distance <= 0.03
            and data.site("left").xpos[2] > 0.85
            and np.linalg.norm(v[:3]) < 0.02
            and np.linalg.norm(v[3:]) < 0.3
        )
        self.settled = self.settled + 1 if released else 0

    def metrics(self):
        return dict(
            peak_held_lift_m=self.peak,
            lifted=self.lifted,
            carried=self.carried,
            lowered=self.lowered,
            settled_ticks=self.settled,
            table_hit=self.table_hit,
            success=self.settled >= 15 and not self.table_hit,
        )
