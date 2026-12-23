"""Simulation-only Ora station for paired arms from the Sentient-X registry."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Callable
from functools import cache

import mujoco as mj
import numpy as np
from sx_embodiments import embodiments
from sx_embodiments.kinematics import Kinematics
from sx_embodiments.layout import ChannelKind
from sx_embodiments.materialize import materialized
from sx_embodiments.tool_frames import Jaws, tool_frames
from sx_geometry import Pose6D, mat_to_quat, quat_angle, solve_ik
from sx_geometry.frames import FLU, RDF, RUB, Frame, Transform, recorded

from ora.playground.stations import sx_pick
from ora.robot.controllers import EefPoseController
from ora.utils.math_utils import rotmat_to_rot6d
from serving.sglang.omni_yam.kinematics import STATION_MJCF, package_root

# Simulator starting configurations, radians. Mirror the pan for the right arm.
START = {
    "bimanual-b601-dm": (-0.50, -1.25, -1.20, 1.05, 0.0, 0.0),
    "bimanual-so101": (0.35, -0.4, 0.35, 0.46, 1.57),
}
SIDES = ("left", "right")
TASK = "sx_reach"
WIDE = "sx_reach_wide"
PROMPT = "Hold the center of the left gripper 10 cm above the red disk."
TABLE_Z = sx_pick.TABLE_Z
SUBSTEPS = 20
SHAPE = (450, 600, 3)
WORLD = Frame("world", FLU)


@cache
def _yam_cameras() -> dict[str, tuple[Transform, float]]:
    """Read the ABC encoder's MJCF. Retain only the fixed mounts and vertical FOVs."""
    model = mj.MjModel.from_xml_path(str(package_root() / STATION_MJCF))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    mounts = {}
    for name in ("top", *SIDES):
        camera = data.cam(name)
        # MuJoCo uses right/up/back for cameras. YAM grasp sites are
        # right/down/forward, with +Z approaching and X across the jaws.
        mount = recorded(
            WORLD,
            Frame(f"{name}_camera", RUB),
            space=FLU,
            local=RUB,
            translation=camera.xpos,
            rotation=camera.xmat.reshape(3, 3),
        )
        if name in SIDES:
            site = data.site(f"{name}_grasp_site")
            world_from_grasp = recorded(
                WORLD,
                Frame(f"{name}_grasp", RDF),
                space=FLU,
                local=RDF,
                translation=site.xpos,
                rotation=site.xmat.reshape(3, 3),
            )
            mount = world_from_grasp.inverse().compose(mount)
        mounts[name] = mount, float(model.cam_fovy[camera.id])
    return mounts


def _scene(robot, tree: Kinematics, pick: bool) -> mj.MjModel:
    path = materialized(robot)
    root = ET.fromstring(path.read_bytes())
    ET.SubElement(
        ET.SubElement(root, "mujoco"), "compiler", meshdir=str(path.parent), discardvisual="false", fusestatic="false"
    )
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.option.timestep = 1 / (30 * SUBSTEPS)
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.body("bimanual_origin").pos = [0.2525, 0, TABLE_Z]
    # Nominal gravity-compensated servos. URDF mesh hulls overlap at assembled
    # joints, so allow table contacts but exclude robot-robot contacts.
    for body in spec.bodies[1:]:
        body.gravcomp = 1
    for geom in spec.geoms:
        if geom.contype:
            geom.contype, geom.conaffinity = 1, 2
            geom.rgba = [0] * 4
    for joint in spec.joints:
        joint.armature = 0.01
        mimic = tree.joints[joint.name].mimic
        if mimic:
            spec.add_equality(
                type=mj.mjtEq.mjEQ_JOINT,
                objtype=mj.mjtObj.mjOBJ_JOINT,
                name1=joint.name,
                name2=mimic.leader,
                data=[mimic.offset, mimic.multiplier] + [0] * 9,
            )
    for name in robot.joint_names:
        actuator = spec.add_actuator(name=name, target=name, trntype=mj.mjtTrn.mjTRN_JOINT)
        actuator.set_to_position(kp=350, dampratio=1, inheritrange=True)

    for side, tool in zip(SIDES, tool_frames(robot), strict=True):
        grip = tool.grip
        if not isinstance(grip, Jaws) or not tool.component.startswith(side + "_"):
            raise ValueError(f"expected a {side} jaw tool")
        # The registry signs parallel jaws by their largest component. Resolve
        # the sign once at assembly so +X is image-right in the YAM wrist view.
        x = np.array(grip.closing_axis) * (-1 if robot.name == "bimanual-so101" else 1)
        z = np.array(grip.approach_axis)
        grasp_from_camera, fovy = _yam_cameras()[side]
        tool_from_grasp = recorded(
            Frame(tool.frame, FLU),
            Frame(f"{side}_grasp", RDF),
            space=FLU,
            local=RDF,
            translation=grip.grasp_point_m,
            rotation=np.column_stack((x, np.cross(z, x), z)),
        )
        body = spec.body(tool.frame)
        body.add_site(name=side, pos=tool_from_grasp.translation, quat=tool_from_grasp.pose.quaternion, rgba=[0] * 4)
        tool_from_camera = tool_from_grasp.compose(grasp_from_camera)
        body.add_camera(name=side, pos=tool_from_camera.translation, quat=tool_from_camera.pose.quaternion, fovy=fovy)

    world = spec.worldbody
    world.add_geom(
        name="table",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[0.55, 0, TABLE_Z - 0.025],
        size=[0.65, 0.85, 0.025],
        rgba=[0.83, 0.80, 0.73, 1],
        contype=2,
        conaffinity=1,
    )
    if pick:
        sx_pick.add_scene(spec)
    else:
        world.add_site(
            name="disk",
            pos=[0, 0, TABLE_Z + 0.001],
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.035, 0.001, 0],
            rgba=[0.95, 0.04, 0.02, 1],
        )
    top, fovy = _yam_cameras()["top"]
    world.add_camera(name="top", pos=top.translation, quat=top.pose.quaternion, fovy=fovy)
    world.add_light(pos=[0.6, 0, 2], dir=[0, 0, -1])
    return spec.compile()


class Station:
    def __init__(self, variant: str, seed: int, task: str = TASK):
        self.pick = task == sx_pick.TASK
        if self.pick and variant != "bimanual-b601-dm":
            raise ValueError("pick and place requires bimanual-b601-dm")
        self.tasks = (sx_pick.TASK,) if self.pick else (TASK, WIDE)
        self.prompt = sx_pick.PROMPT if self.pick else PROMPT
        if variant not in START:
            raise ValueError(f"choose an sx_sim variant from {tuple(START)}")
        self.variant = variant
        self.robot = embodiments[variant]
        self.name = f"{self.robot.label} (MuJoCo)"
        width = len(START[variant]) + 1
        state = self.robot.state
        if state.width != 2 * width or state.indices(ChannelKind.GRIPPER) != (width - 1, 2 * width - 1):
            raise ValueError("expected two arm blocks, each ending in one gripper")
        for i, coord in enumerate(state.coordinates):
            if not coord.instance.startswith(SIDES[i // width] + "_"):
                raise ValueError("registry must order the left arm before the right arm")
        self.tree = Kinematics.of(self.robot.urdf_bytes)
        self.model = m = _scene(self.robot, self.tree, self.pick)
        self.data, self.plan = mj.MjData(m), mj.MjData(m)
        self.renderer = None
        self.timing = {}
        # Never assume MuJoCo order equals registry order. B601 has two extra mimic joints.
        ids = np.array([m.joint(name).id for name in self.robot.joint_names]).reshape(2, width)
        self.qpos, self.dofs = m.jnt_qposadr[ids], m.jnt_dofadr[ids]
        self.lo, self.hi = np.moveaxis(m.jnt_range[ids], -1, 0)
        self.reset(seed, task)

    def describe(self) -> dict:
        return dict(
            task=self.task,
            prompt=self.prompt,
            seed=self.seed,
            variant=self.variant,
            state_dim=20,
            gripper="linear" if self.variant == "bimanual-b601-dm" else "crank",
            shapes=[SHAPE] * 3,
            preset="abc-sim",
            sim_clock="lockstep",
            catalog=[
                dict(suite="Sentient-X", tasks=[dict(name=t, prompt=self.prompt, ready=True) for t in self.tasks])
            ],
        )

    def reset(self, seed=None, task=None, variant=None) -> dict:
        if task not in (None, *self.tasks) or variant not in (None, self.variant):
            raise ValueError(f"this station runs {self.tasks} on {self.variant}")
        self.task = self.task if task is None else task
        self.seed = self.seed if seed is None else seed
        rng = np.random.default_rng(self.seed)
        mj.mj_resetData(self.model, self.data)
        home = self.hi.copy()
        home[:, :-1] = START[self.variant]
        home[1, 0] *= -1
        if self.pick:
            home[0, :-1] = sx_pick.HOME
        self.data.ctrl[:] = home.ravel()
        initial = self.tree.coordinates(dict(zip(self.robot.joint_names, home.ravel(), strict=True)))
        for name, value in initial.items():
            self.data.joint(name).qpos[0] = value
        mj.mj_forward(self.model, self.data)
        if self.pick:
            self.goal = sx_pick.place(self.model, self.data, rng)
            self.progress = sx_pick.Progress(self.data.body("block").xpos[:2].copy())
            self.anchor = None
        else:
            if self.task == WIDE:
                # Every target lies outside the scoring radius of a vertical-only reach.
                angle = rng.uniform(0, 2 * np.pi)
                offset = rng.uniform(0.05, 0.075) * np.array([np.cos(angle), np.sin(angle)])
            else:
                offset = rng.uniform(-0.025, 0.025, 2)
            self.place_disk(offset)
        self.max_tracking_m = self.max_tracking_rad = 0.0
        self.timing.clear()
        return self.describe()

    def place_disk(self, offset: np.ndarray) -> None:
        xy = self.data.site("left").xpos[:2] + offset
        self.model.site("disk").pos[:] = [*xy, TABLE_Z + 0.001]
        self.goal = np.array([*xy, TABLE_Z + 0.10])
        mj.mj_forward(self.model, self.data)
        self.anchor = None
        self.held = 0

    def home(self, on_tick, speed=1.0, if_away=False):
        self.reset()
        on_tick()
        return self.metrics()

    def joints(self) -> np.ndarray:
        # q14 is UI telemetry only. Leave SO-101's absent sixth joint at zero.
        native = self.data.qpos[self.qpos]
        out = np.zeros((2, 7), dtype=np.float32)
        out[:, : native.shape[1] - 1] = native[:, :-1]
        out[:, 6] = np.clip((self.hi[:, -1] - native[:, -1]) / (self.hi[:, -1] - self.lo[:, -1]), 0, 1)
        return out.ravel()

    def views(self) -> list[np.ndarray]:
        if self.renderer is None:
            self.renderer = mj.Renderer(self.model, height=SHAPE[0], width=SHAPE[1])
        images = []
        for camera in ("top", *SIDES):
            self.renderer.update_scene(self.data, camera=camera)
            images.append(self.renderer.render())
        return images

    frames = views

    def state(self) -> np.ndarray:
        q = self.joints()
        state = np.empty((2, 10), dtype=np.float32)
        for i, side in enumerate(SIDES):
            site = self.data.site(side)
            state[i, :3] = site.xpos
            state[i, 3:9] = rotmat_to_rot6d(site.xmat.reshape(3, 3))
            state[i, 9] = q[7 * i + 6]
        return state.ravel()

    def capture_state(self) -> np.ndarray:
        self.anchor = self.state()
        return self.anchor.copy()

    def capture(self) -> dict:
        return dict(images=self.views(), q=self.joints(), state=self.capture_state(), metrics=self.metrics())

    def distance(self) -> float:
        if self.pick:
            return float(np.linalg.norm(self.data.body("block").xpos[:2] - self.goal[:2]))
        return float(np.linalg.norm(self.data.site("left").xpos - self.goal))

    def metrics(self) -> dict:
        return dict(
            variant=self.variant,
            embodiment_id=str(self.robot.id),
            sim_s=self.data.time,
            distance_m=self.distance(),
            max_tracking_m=self.max_tracking_m,
            max_tracking_rad=self.max_tracking_rad,
            **(self.progress.metrics() if self.pick else dict(success=self.held >= 3)),
        )

    def _solve(self, i: int, goal):
        m, d = self.model, self.plan
        site = d.site(SIDES[i])
        indices = self.qpos[i, :-1]

        def forward(q):
            d.qpos[indices] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            return site.xpos.copy(), mat_to_quat(site.xmat.reshape(3, 3))

        def jacobian(q):
            jac = np.empty((6, m.nv))
            mj.mj_jacSite(m, d, jac[:3], jac[3:], site.id)
            return jac[:, self.dofs[i, :-1]]

        return solve_ik(
            forward,
            jacobian,
            goal,
            d.qpos[indices],
            joint_limits=(self.lo[i, :-1], self.hi[i, :-1]),
            max_iters=16,
            rot_weight=0.08,
            step_clip=0.08,
            damping=0.01,
        )

    def execute(self, actions, anchor, on_tick: Callable, speed=1.0, on_start=None) -> dict:
        if self.anchor is None or (anchor is not None and not np.array_equal(anchor, self.anchor)):
            raise ValueError("capture a fresh observation before executing")
        chunk = np.asarray(actions, dtype=np.float64)
        if chunk.shape != (5, 20) or not np.isfinite(chunk).all():
            raise ValueError("expected five finite 20D Ora actions")
        rows = chunk.reshape(-1, 2, 10)
        if np.any((rows[:, :, 9] < 0) | (rows[:, :, 9] > 1)):
            raise ValueError("gripper closure must be in [0, 1]")
        # Validate and plan every row against one capture before touching the simulation.
        base = self.anchor.astype(np.float64).reshape(2, 10)
        rotation = EefPoseController._rot6d_to_matrix
        self.plan.qpos[:] = self.data.qpos
        knots = []
        for row in rows:
            goals = []
            target = np.empty_like(self.lo)
            for i, (ref, delta) in enumerate(zip(base, row, strict=True)):
                goal = Pose6D(ref[:3] + delta[:3], rotation(delta[3:9], "action") @ rotation(ref[3:9], "state"))
                goals.append(goal.to_pose())
                result = self._solve(i, goals[-1])
                target[i, :-1] = result.q
                target[i, -1] = self.hi[i, -1] - delta[9] * (self.hi[i, -1] - self.lo[i, -1])
            self.plan.qpos[self.qpos] = target
            knots.append((target.ravel(), goals))
        self.anchor = None
        if on_start is not None:
            on_start()  # pipelined client captures the next anchor before the first tick
        for knot, goals in knots:
            self.data.ctrl[:] = knot
            if self.pick:
                for _ in range(SUBSTEPS):
                    mj.mj_step(self.model, self.data)
                    self.progress.update(self.model, self.data)
            else:
                mj.mj_step(self.model, self.data, nstep=SUBSTEPS)
            mj.mj_forward(self.model, self.data)
            # Measure actual tracking after physics, including underactuation and servo lag.
            for side, goal in zip(SIDES, goals, strict=True):
                site = self.data.site(side)
                angle = quat_angle(mat_to_quat(site.xmat.reshape(3, 3)), goal.quaternion)
                self.max_tracking_rad = max(self.max_tracking_rad, angle)
                self.max_tracking_m = max(self.max_tracking_m, float(np.linalg.norm(site.xpos - goal.position)))
            if self.pick:
                self.progress.update(self.model, self.data, tick=True)
            else:
                self.held = self.held + 1 if self.distance() < 0.035 else 0
            on_tick()
        return self.metrics()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def make(args) -> Station:
    if args.preset not in (None, "abc-sim") or args.sim_clock not in (None, "lockstep"):
        raise ValueError("sx_sim requires the abc-sim preset and lockstep clock")
    return Station(args.variant or "bimanual-b601-dm", args.seed, args.task or TASK)
