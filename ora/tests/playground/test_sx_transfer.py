"""Contract against the original YAM MJCF, independent of scene scores and policy weights."""

import numpy as np
import pytest

pytest.importorskip("sx_embodiments")
pytest.importorskip("sx_geometry")
mj = pytest.importorskip("mujoco", minversion="3.11")

from ora.playground.stations.sx_body import MOUNTS, PIPER, SIDES, STATIC  # noqa: E402
from ora.playground.stations.sx_sim import WORKSPACE, Station  # noqa: E402
from ora.robot.poses import HOME_Q  # noqa: E402
from serving.sglang.omni_yam.kinematics import STATION_MJCF, package_root  # noqa: E402

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module", params=MOUNTS)
def cell(request):
    sim = Station(request.param, 56, WORKSPACE, depth_alignment=True)
    try:
        yield sim
    finally:
        sim.close()


def test_reference_home_and_cameras(cell):
    model = mj.MjModel.from_xml_path(str(package_root() / STATION_MJCF))
    data = mj.MjData(model)
    for side, q in zip(SIDES, HOME_Q.reshape(2, 7), strict=True):
        for j, value in enumerate(q[:6], 1):
            data.joint(f"{side}_joint{j}").qpos[0] = value
    mj.mj_forward(model, data)
    cell.reset(56)
    measured = cell.state().reshape(2, 10)
    assert not cell.data.ncon
    for side, row in zip(SIDES, measured, strict=True):
        ref = data.site(f"{side}_grasp_site")
        np.testing.assert_allclose(row[:3], ref.xpos, atol=0.0001)
        np.testing.assert_allclose(row[3:9], ref.xmat.reshape(3, 3).T[:2].ravel(), atol=0.0003)
        assert row[9] == pytest.approx(1 - 70 / 95 if cell.variant == PIPER else 0)
    for cam in ("top", *SIDES):
        np.testing.assert_allclose(cell.data.cam(cam).xpos, data.cam(cam).xpos, atol=0.00015)
        np.testing.assert_allclose(cell.data.cam(cam).xmat, data.cam(cam).xmat, atol=0.0003)
    assert "success" not in cell.metrics()


def test_native_joints_and_both_hands(cell):
    cell.reset(57)
    layout = cell.layout
    static = cell.variant == STATIC
    assert cell.model.nu == (25 if static else 14)
    assert len(cell.metrics()["native_q"]) == cell.model.nu
    for arm, jaw in zip(layout.arms, layout.jaws, strict=True):
        assert len(arm) == (7 if static else 6)
        assert len(jaw) == (2 if static else 1)
        assert np.all(layout.home[arm] >= layout.lo[arm]) and np.all(layout.home[arm] <= layout.hi[arm])
    base = cell.state()
    target = base.copy()
    target[[2, 12]] += [0.012, -0.012]
    chunk = np.tile(np.array([0.0, 0, 0, 1, 0, 0, 0, 1, 0, 0] * 2), (5, 1))
    chunk[:, [9, 19]] = [0.35, 0.65]
    for i in range(4):
        anchor = cell.capture_state()
        chunk[:, [2, 12]] = np.linspace(0.2, 1, 5)[:, None] * (target - anchor)[[2, 12]]
        cell.execute(chunk, anchor, lambda: None)
    end = cell.state()
    np.testing.assert_allclose(end[[2, 12]], target[[2, 12]], atol=0.003)
    np.testing.assert_allclose(end[[9, 19]], [0.35, 0.65], atol=0.03)
    if static:
        for jaw in layout.jaws:
            assert cell.data.ctrl[jaw[0]] < 0 < cell.data.ctrl[jaw[1]]
        other = np.setdiff1d(np.arange(cell.model.nu), np.concatenate((*layout.arms, *layout.jaws)))
        np.testing.assert_array_equal(cell.data.ctrl[other], layout.home[other])
    assert not cell.metrics()["table_hit"]


def test_new_scene_requires_no_controller_change(cell):
    from pathlib import Path

    scene = Path(__file__).resolve().parents[3] / "envs/sx-sim/objects.xml"
    other = Station(cell.variant, 56, WORKSPACE, scene=scene)
    try:
        cell.reset(56)
        assert other.model.nu == cell.model.nu
        assert other.model.nq == cell.model.nq + 7
        np.testing.assert_array_equal(other.state(), cell.state())
        assert not np.array_equal(other.views()[0], cell.views()[0])
        chunk = np.tile(np.array([0.0, 0, 0.0, 1, 0, 0, 0, 1, 0, 0] * 2), (5, 1))
        chunk[:, 0] = np.linspace(0, 0.008, 5)
        chunk[:, 12] = np.linspace(0, -0.01, 5)
        for s in (cell, other):
            s.execute(chunk, s.capture_state(), lambda: None)
        np.testing.assert_allclose(other.data.ctrl, cell.data.ctrl, atol=1e-7)
        np.testing.assert_allclose(other.state(), cell.state(), atol=1e-6)
        assert not other.metrics()["table_hit"]
        assert other.clearance.patches.shape == (0, 3)
        assert other.clearance.peak == 0
        assert other.data.body("scene/cylinder").xpos[2] == pytest.approx(0.79, abs=0.001)
    finally:
        other.close()


def test_policy_aperture_matches_jaw_travel(cell):
    layout = cell.layout
    for jaw in layout.jaws:
        q = layout.home.copy()
        for closure in (0.0, 0.25, 0.55, 1.0):
            q[jaw] = layout.fingers(jaw, closure)
            if cell.variant != STATIC:
                maximum = 0.070 if cell.variant == PIPER else 0.143
                assert 2 * q[jaw[0]] == pytest.approx(min(maximum, 0.095 * (1 - closure)))
            else:
                np.testing.assert_allclose(q[jaw[0]], -q[jaw[1]])
            assert layout.closure(q, jaw) == pytest.approx(max(closure, layout.min_closure))


def test_local_assistance_needs_a_nearby_open_descent():
    from scipy.spatial.transform import Rotation

    from ora.playground.stations.sx_clearance import Clearance

    down = Rotation.from_rotvec([np.pi, 0, 0]).as_matrix()
    servo = Clearance(0.75, np.array([[0.48, 0.30, 0.81]]))
    ref = np.zeros(10)
    req = np.zeros(10)
    above = np.array([0.45, 0.3, 0.81])
    np.testing.assert_array_equal(servo.adjust(0, ref, req, down, above), above)
    req[2] = -0.01
    far = above + [0.2, 0, 0]
    np.testing.assert_array_equal(servo.adjust(0, ref, req, down, far), far)

    def settle(rotation):
        previous = servo.offset[0].copy()
        for _ in range(6):
            result = servo.adjust(0, ref, req, rotation, above)
            assert np.linalg.norm(servo.offset[0] - previous) <= 0.00750001
            previous = servo.offset[0].copy()
        return result

    adjusted = settle(down)
    np.testing.assert_allclose(adjusted, [0.48, 0.30, 0.794])
    # A slight tilt across the 0.70 acquisition threshold must retain alignment.
    tilted = Rotation.from_euler("x", 131, degrees=True).as_matrix()
    np.testing.assert_allclose(settle(tilted), adjusted)
    req[9] = 0.95
    np.testing.assert_allclose(settle(down), above)
    assert servo.adjust(1, ref, req, down, np.array([0.45, 0.3, 0.74]))[2] > 0.76


def test_depth_uses_measured_surface_without_goal_or_color(cell):
    cell.reset(54)
    zeros = np.tile([0.0, 0, 0, 1, 0, 0, 0, 1, 0, 0] * 2, (5, 1))
    cell.execute(zeros, cell.capture_state(), lambda: None)
    patches = cell.clearance.patches
    assert np.min(np.linalg.norm(patches - [[0.435, 0.41167, 0.794]], axis=1)) < 0.003
    assert np.min(np.linalg.norm(patches[:, :2] - cell.goal[:2], axis=1)) > 0.04
    assert cell.clearance.peak == 0


def test_reference_views_are_observations_only(cell):
    cell.reset(54)
    before = cell.views()
    mask = cell.model.geom_group.copy()
    joints = cell.data.qpos.copy()
    control = cell.data.ctrl.copy()
    projected = cell.views(canonical=True)
    np.testing.assert_array_equal(mask, cell.model.geom_group)
    np.testing.assert_array_equal(joints, cell.data.qpos)
    np.testing.assert_array_equal(control, cell.data.ctrl)
    assert not np.array_equal(before[0], projected[0])
    assert cell.reference.top_fallbacks == 0
    assert cell.table_id not in cell.reference.robot
    for side in SIDES:
        site = cell.reference.data.site(side + "_grasp_site")
        np.testing.assert_allclose(site.xpos, cell.data.site(side).xpos, atol=1e-4)
        np.testing.assert_allclose(site.xmat, cell.data.site(side).xmat, atol=3e-4)
    for raw, restored in zip(before, cell.views(), strict=True):
        np.testing.assert_array_equal(raw, restored)
    for i in (1, 2):
        assert not np.array_equal(before[i], projected[i])
    # A new measured closure must move the rendered YAM fingers.
    jaw = cell.layout.jaws[0]
    cell.data.qpos[cell.layout.qpos[jaw]] = cell.layout.fingers(jaw, 0.85)
    mj.mj_forward(cell.model, cell.data)
    assert not np.array_equal(cell.views(canonical=True)[1], projected[1])

    # An unreachable pose must never display a hand in the wrong place.
    cell.data.site("left").xpos[0] += 2.0
    np.testing.assert_array_equal(cell.views(canonical=True)[0], cell.views()[0])
    assert cell.reference.top_fallbacks == 1
    cell.reset(54)
    assert cell.reference.top_fallbacks == 0


def test_workspace_limits_joint_changes_across_chunks(cell):
    from ora.playground.stations.sx_body import MAX_ARM_STEP

    cell.reset(57)
    # Exercise a jump to a distant pose, then reverse the request. The first
    # row of the second chunk must use the last command even with servo lag.
    raw = np.tile([0.0, 0, 0, 1, 0, 0, 0, 1, 0, 0] * 2, (5, 1))
    arms = np.concatenate(cell.layout.arms)
    prior = cell.data.ctrl.copy()
    measured = cell.data.qpos[cell.layout.qpos].copy()
    initial = measured.copy()
    state = cell.capture_state()
    peak = 0
    for step in (0.30, -0.30):
        raw[:, [0, 10]] = step
        knots, _ = cell.transfer.targets(raw, state, measured, previous=prior)
        for cmd, _ in knots:
            change = np.max(np.abs(cmd[arms] - prior[arms]))
            peak = max(peak, change)
            assert change <= MAX_ARM_STEP + 1e-9
            assert np.all(cmd[arms] >= cell.layout.lo[arms]) and np.all(cmd[arms] <= cell.layout.hi[arms])
            prior = cmd
    assert peak == pytest.approx(MAX_ARM_STEP)
    np.testing.assert_array_equal(measured, initial)
    np.testing.assert_array_equal(cell.data.ctrl, initial)
