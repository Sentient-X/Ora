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
YAM_SPAN_M = 0.095
# Per 30 Hz goal in the simulated workspace. This is a continuity constraint
# on the IK commands, not a velocity rating or a limit on measured motion.
MAX_ARM_STEP = 0.125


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
    # Offset of the YAM-equivalent grasp point along the native approach axis.
    depth: float = 0.0
    aperture: float | None = None


# Offline IK solutions for the two grasp sites of Ora's YAM at HOME_Q.
# Both physical poses and all native joint limits are checked in test_sx_transfer.
MOUNTS = {
    B601: Mount(
        0.185,
        1,
        (-1.0897258, -1.1388231, -1.0883724, 0.3981167, -1.1596727, -0.6880428),
        (1.2797355, -1.0361587, -1.089265, 0.4432934, 1.1864399, 0.7712292),
        depth=-0.010,
        aperture=0.143,
    ),
    PIPER: Mount(
        0.185,
        -1,
        (-0.2134534, 0.7342762, -0.7682315, 0.8273551, 0.4346841, -1.1085517),
        (-0.3399935, 0.571177, -0.8057868, 0.747213, 0.6142396, -0.3024093),
        depth=0.0208,
        aperture=0.070,
    ),
    # The clamped torso sits on a lower support behind the working surface.
    STATIC: Mount(
        0.0,
        -1,
        (-1.4001023, 0.6759659, -0.1982063, -0.1580528, -0.3746405, -1.5794811, 0.307532),
        (1.3570759, -1.1101416, -0.0476255, 0.0537395, 1.0051401, 1.4573855, -0.6255855),
        height=-0.20,
        table_edge=0.16,
        depth=-0.010,
        aperture=0.174,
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
        # Report unreachable openings honestly in YAM units.
        self.min_closure = 0.0 if mount.aperture is None else max(0.0, 1.0 - mount.aperture / YAM_SPAN_M)
        for arm, jaw, home in zip(self.arms, self.jaws, (mount.left, mount.right), strict=True):
            if len(home) != len(arm) or not len(jaw):
                raise ValueError("unresolved arm or jaw layout")
            self.home[arm] = home
            if robot.name == STATIC:
                # Two independent revolute fingers, with opposite signed excursions.
                self.opened[jaw] = np.where(abs(self.lo[jaw]) > abs(self.hi[jaw]), self.lo[jaw], self.hi[jaw])
                self.closed[jaw] = 0
            if mount.aperture is not None:
                # Clip the policy opening to the physical travel. The rotatable
                # fingers are symmetric for equal angles about the closed pose.
                if robot.name == STATIC:
                    self.opened[jaw] = np.sign(self.opened[jaw]) * np.arcsin(YAM_SPAN_M / 0.2)
                else:
                    self.opened[jaw] *= min(1, YAM_SPAN_M / mount.aperture)
            self.home[jaw] = self.opened[jaw]
        if np.any(self.home < self.lo) or np.any(self.home > self.hi):
            raise ValueError(f"{robot.name} home is outside joint limits")

    def closure(self, native, jaw):
        travel = ((native[jaw] - self.opened[jaw]) / (self.closed[jaw] - self.opened[jaw])).mean()
        return self.min_closure + (1 - self.min_closure) * np.clip(travel, 0, 1)

    def fingers(self, jaw, closure):
        travel = max(0, closure - self.min_closure) / (1 - self.min_closure)
        return self.opened[jaw] + travel * (self.closed[jaw] - self.opened[jaw])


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
        arm = self.layout.arms[i]
        return solve_site(
            self.model,
            self.plan,
            SIDES[i],
            self.layout.qpos[arm],
            self.layout.dofs[arm],
            (self.layout.lo[arm], self.layout.hi[arm]),
            goal,
        )

    def targets(self, actions, anchor, measured, clearance=None, *, previous=None):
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
                orient = rotation(delta[3:9], "action") @ rotation(ref[3:9], "state")
                xyz = ref[:3] + delta[:3]
                closure = delta[9]
                if clearance is not None:
                    xyz, orient, closure = clearance.project(i, ref, delta, orient, xyz)
                goal = Pose6D(xyz, orient)
                goals.append(goal.to_pose())
                result = self._solve(i, goals[-1])
                residuals.append(result)
                arm = self.layout.arms[i]
                target[arm] = result.q
                if previous is not None:
                    # Limit a branch jump as one vector. Clipping joints
                    # separately can drive the hand into the support plane.
                    joint_step = result.q - previous[arm]
                    peak = np.max(np.abs(joint_step))
                    if peak > MAX_ARM_STEP:
                        target[arm] = previous[arm] + joint_step * (MAX_ARM_STEP / peak)
                jaw = self.layout.jaws[i]
                target[jaw] = self.layout.fingers(jaw, closure)
            self.plan.qpos[self.layout.qpos] = target
            if previous is not None:
                previous = target
            knots.append((target.ravel(), goals))
        return knots, residuals


def solve_site(m, d, name, indices, dofs, limits, goal):
    """Fit one grasp pose in the native controller or the visual reference model."""
    site = d.site(name)

    def forward(q):
        d.qpos[indices] = q
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        return site.xpos.copy(), mat_to_quat(site.xmat.reshape(3, 3))

    def jacobian(q):
        jac = np.empty((6, m.nv))
        mj.mj_jacSite(m, d, jac[:3], jac[3:], site.id)
        return jac[:, dofs]

    return solve_ik(
        forward,
        jacobian,
        goal,
        d.qpos[indices],
        joint_limits=limits,
        max_iters=16,
        rot_weight=0.08,
        step_clip=0.08,
        damping=0.01,
    )
