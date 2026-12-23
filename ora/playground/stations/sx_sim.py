"""Simulation-only Ora station for paired arms from the Sentient-X registry."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Callable
from functools import cache
from pathlib import Path

import mujoco as mj
import numpy as np
from sx_embodiments.kinematics import Kinematics
from sx_embodiments.layout import ChannelKind
from sx_embodiments.materialize import loadable_description
from sx_embodiments.tool_frames import Jaws, tool_frames
from sx_geometry import mat_to_quat, quat_angle
from sx_geometry.frames import FLU, RDF, RUB, Frame, Transform, recorded

from ora.playground.stations import sx_pick
from ora.playground.stations.sx_body import B601, MOUNTS, SIDES, STATIC, Layout, Mount, Transfer, resolve
from ora.playground.stations.sx_clearance import Clearance, surfaces
from ora.playground.stations.sx_contact import ContactProjection, Response
from ora.playground.stations.sx_wrist import ReferenceViews
from serving.sglang.omni_yam.kinematics import STATION_MJCF, package_root

# Simulator starting configurations, radians. Mirror the pan for the right arm.
START = {
    "bimanual-b601-dm": (-0.50, -1.25, -1.20, 1.05, 0.0, 0.0),
    "bimanual-so101": (0.35, -0.4, 0.35, 0.46, 1.57),
}
WORKSPACE = "sx_workspace"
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


def _split_fingers(spec):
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


def _attach_objects(spec, path: Path):
    """Namespace a passive prop collection in the cell's world frame."""
    props = mj.MjSpec.from_file(str(path.resolve(strict=True)))
    if props.actuators or props.cameras or props.keys:
        raise ValueError("supply passive objects without actuators, cameras or keyframes")
    for geom in props.geoms:
        if geom.contype or geom.conaffinity:
            # Props contact the robot (1), work surface (2) and each other (4).
            geom.contype, geom.conaffinity = 4, 7
    spec.attach(props, prefix="scene/", frame=spec.worldbody.add_frame())


def _scene(robot, tree: Kinematics, mount: Mount, workspace: bool, scene: Path | None) -> mj.MjModel:
    root = ET.fromstring(loadable_description(robot))
    if robot.name == STATIC:
        # Imported CAD reuses display names across multiple links.
        for node in root.findall(".//visual") + root.findall(".//collision"):
            node.attrib.pop("name", None)
    ET.SubElement(
        ET.SubElement(root, "mujoco"), "compiler", strippath="false", discardvisual="false", fusestatic="false"
    )
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.option.timestep = 1 / (30 * SUBSTEPS)
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    if robot.name == STATIC:
        # Thin CAD surfaces cannot define a solid volume. The URDF supplies link inertials.
        for mesh in spec.meshes:
            mesh.inertia = mj.mjtMeshInertia.mjMESH_INERTIA_SHELL
    spec.bodies[1].pos = [mount.x, 0, TABLE_Z + mount.height]
    # Nominal gravity-compensated servos. URDF mesh hulls overlap at assembled
    # joints, so allow table contacts but exclude robot-robot contacts.
    for body in spec.bodies[1:]:
        body.gravcomp = 1
    for geom in spec.geoms:
        if geom.contype:
            geom.contype, geom.conaffinity = 1, 2
            geom.rgba = [0] * 4

    fingers = {
        n for n, c in zip(robot.joint_names, robot.state.coordinates, strict=True) if c.kind == ChannelKind.GRIPPER
    }
    for joint in spec.joints:
        joint.armature = 0.00025 if robot.name == STATIC and joint.name in fingers else 0.01
        mimic = tree.joints[joint.name].mimic
        if mimic:
            spec.add_equality(
                type=mj.mjtEq.mjEQ_JOINT,
                objtype=mj.mjtObj.mjOBJ_JOINT,
                solref=[0.004 if mount.aperture else 0.02, 1],
                name1=joint.name,
                name2=mimic.leader,
                data=[mimic.offset, mimic.multiplier] + [0] * 9,
            )
    for name in robot.joint_names:
        actuator = spec.add_actuator(name=name, target=name, trntype=mj.mjtTrn.mjTRN_JOINT)
        kp = 350
        if mount.aperture is not None:
            kp = 1800 if name not in fingers else (30 if robot.name == STATIC else 500)
        actuator.set_to_position(kp=kp, dampratio=1, inheritrange=True)

    for side, tool in zip(SIDES, tool_frames(robot), strict=True):
        grip = tool.grip
        if not isinstance(grip, Jaws) or not tool.component.startswith((side + "_", side + ".")):
            raise ValueError(f"expected a {side} jaw tool")
        # The registry signs parallel jaws by their largest component. Resolve
        # the sign once at assembly so +X is image-right in the YAM wrist view.
        x = np.array(grip.closing_axis) * mount.jaw_sign
        z = np.array(grip.approach_axis)
        grasp_from_camera, fovy = _yam_cameras()[side]
        tool_from_grasp = recorded(
            Frame(tool.frame, FLU),
            Frame(f"{side}_grasp", RDF),
            space=FLU,
            local=RDF,
            translation=np.asarray(grip.grasp_point_m) + mount.depth * z,
            rotation=np.column_stack((x, np.cross(z, x), z)),
        )
        body = spec.body(tool.frame)
        body.add_site(name=side, pos=tool_from_grasp.translation, quat=tool_from_grasp.pose.quaternion, rgba=[0] * 4)
        tool_from_camera = tool_from_grasp.compose(grasp_from_camera)
        body.add_camera(name=side, pos=tool_from_camera.translation, quat=tool_from_camera.pose.quaternion, fovy=fovy)

    world = spec.worldbody
    # The clamped torso sits behind the rear table edge.
    rear = mount.table_edge
    world.add_geom(
        name="table",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[(1.2 + rear) / 2, 0, TABLE_Z - 0.025],
        size=[(1.2 - rear) / 2, 0.85, 0.025],
        rgba=[0.83, 0.80, 0.73, 1],
        contype=2,
        conaffinity=1,
    )
    if workspace:
        spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10
        if robot.name == B601:
            _split_fingers(spec)
        if scene is None:
            sx_pick.add_scene(spec)
        else:
            _attach_objects(spec, scene)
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
    def __init__(
        self,
        variant: str,
        seed: int,
        task: str = TASK,
        *,
        scene: Path | None = None,
        depth_alignment: bool = False,
        adapter: Path | None = None,
    ):
        self.pick = task == sx_pick.TASK
        self.workspace = task == WORKSPACE
        self.scene = scene
        if adapter is not None and (not self.workspace or depth_alignment):
            raise ValueError("select the learned adapter alone in the free workspace")
        self.depth_alignment = depth_alignment or adapter is not None
        if scene is not None and not self.workspace:
            raise ValueError("custom scenes require sx_workspace")
        if self.pick and variant != B601:
            raise ValueError("pick and place requires bimanual-b601-dm")
        if self.workspace and variant not in MOUNTS:
            raise ValueError(f"choose a calibrated cell from {tuple(MOUNTS)}")
        self.tasks = (task,) if self.pick or self.workspace else (TASK, WIDE)
        self.prompt = "Move the left gripper up." if self.workspace else sx_pick.PROMPT if self.pick else PROMPT
        # Preserve the original reach and pick benchmarks' starting scenes.
        if variant in START and not self.workspace:
            left = START[variant]
            mount = Mount(
                0.2525,
                -1 if variant == "bimanual-so101" else 1,
                sx_pick.HOME if self.pick else left,
                (-left[0], *left[1:]),
            )
        elif variant in MOUNTS:
            mount = MOUNTS[variant]
        else:
            raise ValueError(f"unsupported sx_sim variant {variant}")
        self.variant = variant
        self.robot = resolve(variant)
        self.response = Response(adapter, variant, self.robot.id) if adapter is not None else None
        self.name = f"{self.robot.label} (MuJoCo)"
        self.tree = Kinematics.of(self.robot.urdf_bytes)
        self.model = m = _scene(self.robot, self.tree, mount, self.pick or self.workspace, self.scene)
        self.data = mj.MjData(m)
        self.renderer = None
        self.reference = None
        self.timing = {}
        self.layout = Layout(self.robot, m, mount)
        self.transfer = Transfer(m, self.layout)
        self.reset(seed, task)

    def describe(self) -> dict:
        return dict(
            task=self.task,
            prompt=self.prompt,
            seed=self.seed,
            variant=self.variant,
            state_dim=20,
            gripper="crank" if self.variant in ("bimanual-so101", STATIC) else "linear",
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
        self.clearance = Clearance(TABLE_Z, np.empty((0, 3))) if self.workspace and not self.depth_alignment else None
        if self.reference is not None:
            self.reference.reset()
        self.seed = self.seed if seed is None else seed
        rng = np.random.default_rng(self.seed)
        mj.mj_resetData(self.model, self.data)
        home = self.layout.home
        self.data.ctrl[:] = home.ravel()
        initial = self.tree.coordinates(dict(zip(self.robot.joint_names, home.ravel(), strict=True)))
        for name, value in initial.items():
            self.data.joint(name).qpos[0] = value
        mj.mj_forward(self.model, self.data)
        if self.pick or self.workspace:
            if self.scene is None:
                self.goal = sx_pick.place(self.model, self.data, rng)
            if self.pick:
                self.progress = sx_pick.Progress(self.data.body("block").xpos[:2].copy())
            else:
                self.table_hit = False
                self.table_id = self.model.geom("table").id
                self.robot_collision = (self.model.geom_contype & (1 | 8)) != 0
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
        self.ik_error_m = self.ik_error_rad = 0.0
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
        # q14 is the playground display only. Full FK and IK always use native joints.
        native = self.data.qpos[self.layout.qpos]
        out = np.zeros((2, 7), dtype=np.float32)
        for row, arm, jaw in zip(out, self.layout.arms, self.layout.jaws, strict=True):
            row[: min(6, len(arm))] = native[arm[:6]]
            row[6] = self.layout.closure(native, jaw)
        return out.ravel()

    def views(self, *, canonical=False) -> list[np.ndarray]:
        if self.renderer is None:
            self.renderer = mj.Renderer(self.model, height=SHAPE[0], width=SHAPE[1])
        if canonical:
            if self.reference is None:
                self.reference = ReferenceViews(SHAPE, self.model, self.layout)
            top = self.reference.top(self.renderer, self.data, self.state())
            return [top, *[self.reference.wrist(self.renderer, self.data, i) for i in range(2)]]
        images = []
        for camera in ("top", *SIDES):
            self.renderer.update_scene(self.data, camera=camera)
            images.append(self.renderer.render())
        return images

    frames = views

    def state(self) -> np.ndarray:
        return self.transfer.encode(self.data)

    def capture_state(self) -> np.ndarray:
        self.anchor = self.state()
        return self.anchor.copy()

    def capture(self) -> dict:
        return dict(images=self.views(), q=self.joints(), state=self.capture_state(), metrics=self.metrics())

    def distance(self) -> float:
        if self.workspace:
            raise ValueError("free instructions have no scoring target")
        if self.pick:
            return float(np.linalg.norm(self.data.body("block").xpos[:2] - self.goal[:2]))
        return float(np.linalg.norm(self.data.site("left").xpos - self.goal))

    def metrics(self) -> dict:
        if self.workspace:
            # Free instructions have no automatic success oracle.
            return dict(
                variant=self.variant,
                embodiment_id=str(self.robot.id),
                sim_s=self.data.time,
                native_q=self.data.qpos[self.layout.qpos].tolist(),
                max_tracking_m=self.max_tracking_m,
                max_tracking_rad=self.max_tracking_rad,
                table_hit=self.table_hit,
                alignment_m=self.clearance.peak if self.clearance else 0.0,
                **(
                    dict(
                        engagements=self.clearance.engagements,
                        inclination_rad=self.clearance.peak_angle,
                        closure_change=self.clearance.peak_grip,
                    )
                    if isinstance(self.clearance, ContactProjection)
                    else {}
                ),
                max_ik_m=self.ik_error_m,
                max_ik_rad=self.ik_error_rad,
            )
        return dict(
            variant=self.variant,
            embodiment_id=str(self.robot.id),
            sim_s=self.data.time,
            distance_m=self.distance(),
            max_tracking_m=self.max_tracking_m,
            max_tracking_rad=self.max_tracking_rad,
            **(self.progress.metrics() if self.pick else dict(success=self.held >= 3)),
        )

    def _contacts(self, tick=False):
        if self.pick:
            self.progress.update(self.model, self.data, tick=tick)
        else:
            for contact in self.data.contact:
                if (
                    contact.efc_address >= 0
                    and self.table_id in contact.geom
                    and self.robot_collision[contact.geom].any()
                ):
                    self.table_hit = True
                    break

    def execute(self, actions, anchor, on_tick: Callable, speed=1.0, on_start=None) -> dict:
        if self.anchor is None or (anchor is not None and not np.array_equal(anchor, self.anchor)):
            raise ValueError("capture a fresh observation before executing")
        if self.workspace and self.clearance is None:
            if self.renderer is None:
                self.renderer = mj.Renderer(self.model, height=SHAPE[0], width=SHAPE[1])
            self.renderer.update_scene(self.data, camera="top")
            self.renderer.enable_depth_rendering()
            try:
                depth = self.renderer.render()
            finally:
                self.renderer.disable_depth_rendering()
            cam = self.data.cam("top")
            patches = surfaces(
                depth,
                cam,
                self.model.cam_fovy[cam.id],
                TABLE_Z,
                measure_width=self.response is not None,
                obstacles=self.response is not None,
            )
            self.clearance = (
                ContactProjection(TABLE_Z, patches[0], self.response, patches[1])
                if self.response is not None
                else Clearance(TABLE_Z, patches)
            )
        knots, solves = self.transfer.targets(
            actions,
            self.anchor,
            self.data.qpos[self.layout.qpos],
            self.clearance,
            previous=self.data.ctrl if self.workspace else None,
        )
        self.ik_error_m = max(self.ik_error_m, max(r.position_error for r in solves))
        self.ik_error_rad = max(self.ik_error_rad, max(r.orientation_error for r in solves))
        self.anchor = None
        if on_start is not None:
            on_start()  # pipelined client captures the next anchor before the first tick
        for knot, goals in knots:
            if self.workspace:
                # Interpolate the five 30 Hz position samples at the servo clock.
                start = self.data.ctrl.copy()
                for step in range(1, SUBSTEPS + 1):
                    self.data.ctrl[:] = start + (knot - start) * (step / SUBSTEPS)
                    mj.mj_step(self.model, self.data)
                    self._contacts()
            elif self.pick:
                self.data.ctrl[:] = knot
                for _ in range(SUBSTEPS):
                    mj.mj_step(self.model, self.data)
                    self._contacts()
            else:
                self.data.ctrl[:] = knot
                mj.mj_step(self.model, self.data, nstep=SUBSTEPS)
            mj.mj_forward(self.model, self.data)
            # Measure actual tracking after physics, including underactuation and servo lag.
            for side, goal in zip(SIDES, goals, strict=True):
                site = self.data.site(side)
                angle = quat_angle(mat_to_quat(site.xmat.reshape(3, 3)), goal.quaternion)
                self.max_tracking_rad = max(self.max_tracking_rad, angle)
                self.max_tracking_m = max(self.max_tracking_m, float(np.linalg.norm(site.xpos - goal.position)))
            if self.pick or self.workspace:
                self._contacts(tick=True)
            else:
                self.held = self.held + 1 if self.distance() < 0.035 else 0
            on_tick()
        return self.metrics()

    def close(self) -> None:
        if self.reference is not None:
            self.reference.close()
            self.reference = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def make(args) -> Station:
    if args.preset not in (None, "abc-sim") or args.sim_clock not in (None, "lockstep"):
        raise ValueError("sx_sim requires the abc-sim preset and lockstep clock")
    return Station(
        args.variant or "bimanual-b601-dm",
        args.seed,
        TASK if args.task in (None, "hang_mug_on_mug_rack") else args.task,
    )
