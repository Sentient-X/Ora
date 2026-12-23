"""Registry-backed cell calibration and native joint layout. No policy or task state."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from sx_embodiments import PlacedEmbodiment, compose_embodiments, development_embodiments, embodiments
from sx_embodiments.layout import ChannelKind
from sx_geometry import Pose6D, mat_to_quat, solve_ik

from ora.robot.controllers import EefPoseController
from ora.utils.math_utils import rotmat_to_rot6d
from serving.sglang.omni_yam.kinematics import IK_FRAME_ORIGINS

SIDES = ("left", "right")
PIPER = "bimanual-piper"
STATIC = "sentient-static-upper-body"
B601 = "bimanual-b601-dm"


@dataclass(frozen=True)
class Mount:
    # Root in world X, centered at y=0. Heights relative to the work surface.
    x: float
    # Pick the roll of the symmetric jaw axis in the wrist camera.
    jaw_sign: int
    left: tuple[float, ...]
    right: tuple[float, ...]
    height: float = 0.0
    table_edge: float = -0.1


# Offline IK solutions for the two grasp sites of Ora's YAM at HOME_Q.
# Both physical poses and all native joint limits are checked in test_sx_transfer.
MOUNTS = {
    B601: Mount(
        0.185,
        1,
        (-1.131251, -1.135603, -1.106372, 0.464665, -1.196648, -0.737119),
        (1.327696, -1.035851, -1.110090, 0.515265, 1.230299, 0.825609),
    ),
    PIPER: Mount(
        0.185,
        -1,
        (-0.134371, 0.808835, -0.775518, 0.807991, 0.331137, -1.095207),
        (-0.097982, 0.639421, -0.800220, 0.405841, 0.423898, 0.009957),
    ),
    # The clamped torso sits on a lower support behind the working surface.
    STATIC: Mount(
        0.0,
        -1,
        (-1.396328, 0.684714, -0.206434, -0.107287, -0.383299, -1.628044, 0.318415),
        (1.346693, -1.135495, -0.025412, 0.017694, 1.028098, 1.485248, -0.641764),
        height=-0.20,
        table_edge=0.16,
    ),
}


def resolve(variant):
    if variant == PIPER:
        return compose_embodiments(
            PIPER,
            {
                side: PlacedEmbodiment(embodiments["piper"], xyz=(0.0, origin[1], 0.0))
                for side, origin in zip(SIDES, IK_FRAME_ORIGINS, strict=True)
            },
            label="Bimanual Piper",
        )
    if variant == STATIC:
        return development_embodiments[STATIC]
    return embodiments[variant]


class Layout:
    """Actuator indices are registry indices. qpos and dof addresses are model-specific."""

    def __init__(self, robot, model, mount):
        ids = np.array([model.joint(name).id for name in robot.joint_names])
        self.qpos = model.jnt_qposadr[ids]
        self.dofs = model.jnt_dofadr[ids]
        self.lo, self.hi = model.jnt_range[ids].T
        self.home = np.zeros(len(ids))
        if robot.name == STATIC:
            # Park the head clear of the overhead camera, with neutral camera tilt.
            self.home[robot.joint_names.index("so101_shoulder_lift_joint")] = -0.7
            self.home[robot.joint_names.index("so101_camera_tilt_joint")] = 0.4135

        def groups(kind):
            return tuple(
                np.array(
                    [
                        i
                        for i, c in enumerate(robot.state.coordinates)
                        if c.kind == kind and c.instance.startswith((side + "_", side + "."))
                    ],
                    dtype=int,
                )
                for side in SIDES
            )

        self.arms = groups(ChannelKind.ARM_JOINT)
        self.jaws = groups(ChannelKind.GRIPPER)
        self.opened = self.hi.copy()
        self.closed = self.lo.copy()
        for arm, jaw, home in zip(self.arms, self.jaws, (mount.left, mount.right), strict=True):
            if len(home) != len(arm) or not len(jaw):
                raise ValueError("unresolved arm or jaw layout")
            self.home[arm] = home
            if robot.name == STATIC:
                # Two independent revolute fingers, with opposite signed excursions.
                self.opened[jaw] = np.where(abs(self.lo[jaw]) > abs(self.hi[jaw]), self.lo[jaw], self.hi[jaw])
                self.closed[jaw] = 0
            self.home[jaw] = self.opened[jaw]
        if np.any(self.home < self.lo) or np.any(self.home > self.hi):
            raise ValueError(f"{robot.name} home is outside joint limits")

    def closure(self, native, jaw):
        return np.clip(((native[jaw] - self.opened[jaw]) / (self.closed[jaw] - self.opened[jaw])).mean(), 0, 1)

    def fingers(self, jaw, closure):
        return self.opened[jaw] + closure * (self.closed[jaw] - self.opened[jaw])


class Transfer:
    """Ora grasp state and action codec for a mounted pair of native arms.

    IK uses only the independent robot coordinates. Other simulation state,
    instructions, images, task geometry and scoring are outside this boundary.
    """

    def __init__(self, model, layout: Layout):
        self.model = model
        self.layout = layout
        self.plan = mj.MjData(model)

    def encode(self, data) -> np.ndarray:
        native = data.qpos[self.layout.qpos]
        state = np.empty((2, 10), dtype=np.float32)
        for i, side in enumerate(SIDES):
            site = data.site(side)
            state[i, :3] = site.xpos
            state[i, 3:9] = rotmat_to_rot6d(site.xmat.reshape(3, 3))
            state[i, 9] = self.layout.closure(native, self.layout.jaws[i])
        return state.ravel()

    def _solve(self, i: int, goal):
        m, d = self.model, self.plan
        site = d.site(SIDES[i])
        arm = self.layout.arms[i]
        indices = self.layout.qpos[arm]

        def forward(q):
            d.qpos[indices] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            return site.xpos.copy(), mat_to_quat(site.xmat.reshape(3, 3))

        def jacobian(q):
            jac = np.empty((6, m.nv))
            mj.mj_jacSite(m, d, jac[:3], jac[3:], site.id)
            return jac[:, self.layout.dofs[arm]]

        return solve_ik(
            forward,
            jacobian,
            goal,
            d.qpos[indices],
            joint_limits=(self.layout.lo[arm], self.layout.hi[arm]),
            max_iters=16,
            rot_weight=0.08,
            step_clip=0.08,
            damping=0.01,
        )

    def targets(self, actions, anchor, measured):
        chunk = np.asarray(actions, dtype=np.float64)
        if chunk.shape != (5, 20) or not np.isfinite(chunk).all():
            raise ValueError("expected five finite 20D Ora actions")
        rows = chunk.reshape(-1, 2, 10)
        if np.any((rows[:, :, 9] < 0) | (rows[:, :, 9] > 1)):
            raise ValueError("gripper closure must be in [0, 1]")
        # Validate and plan every row against one capture before touching the simulation.
        base = anchor.astype(np.float64).reshape(2, 10)
        rotation = EefPoseController._rot6d_to_matrix
        self.plan.qpos[self.layout.qpos] = measured
        knots = []
        residuals = []
        for row in rows:
            goals = []
            target = self.layout.home.copy()
            for i, (ref, delta) in enumerate(zip(base, row, strict=True)):
                goal = Pose6D(ref[:3] + delta[:3], rotation(delta[3:9], "action") @ rotation(ref[3:9], "state"))
                goals.append(goal.to_pose())
                result = self._solve(i, goals[-1])
                residuals.append(result)
                target[self.layout.arms[i]] = result.q
                jaw = self.layout.jaws[i]
                target[jaw] = self.layout.fingers(jaw, delta[9])
            self.plan.qpos[self.layout.qpos] = target
            knots.append((target.ravel(), goals))
        return knots, residuals
