"""Exercise the optional Sentient-X stations with real registry meshes and MuJoCo."""

import numpy as np
import pytest

pytest.importorskip("sx_embodiments")
pytest.importorskip("sx_geometry")
pytest.importorskip("mujoco", minversion="3.11")

from ora.playground.stations.sx_sim import Station  # noqa: E402

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module", params=["bimanual-b601-dm", "bimanual-so101"])
def station(request):
    sim = Station(request.param, seed=0)
    try:
        yield sim
    finally:
        sim.close()


@pytest.fixture
def capture(station):
    station.reset(seed=0)
    return station.capture()


def hold():
    # Zero translation, identity rotation (first two columns), open jaws.
    return np.tile(np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0] * 2, np.float32), (5, 1))


def test_observation(station, capture):
    state = capture["state"]
    assert state.shape == (20,) and state.dtype == np.float32
    assert capture["q"].shape == (14,)
    np.testing.assert_allclose(state[[9, 19]], 0, atol=1e-5)
    for side, arm in zip(("left", "right"), state.reshape(2, 10), strict=True):
        site = station.data.site(side)
        np.testing.assert_allclose(arm[:3], site.xpos)
        np.testing.assert_allclose(arm[3:9], site.xmat.reshape(3, 3).T[:2].ravel())
    for camera, image in zip(("top", "left", "right"), capture["images"], strict=True):
        assert image.shape == (450, 600, 3) and image.dtype == np.uint8
        assert image.std() > 5
        station.renderer.update_scene(station.data, camera=camera)
        assert np.abs(image.astype(float) - station.renderer.render()).mean() < 0.1
    top = capture["images"][0].astype(int)
    assert (top[:, :, 0] - top[:, :, 1] > 100).sum() > 50  # red disk visible in RGB
    np.testing.assert_allclose(station.data.site("disk").xpos[:2], station.goal[:2])


def test_reach_and_reset(station, capture):
    initial = capture["state"]
    actions = hold()
    actions[:, 2] = -0.02  # every row is relative to the same capture
    actions[:, 19] = 0.5
    ticks = []
    metrics = station.execute(actions, initial, lambda: ticks.append(station.data.time))
    np.testing.assert_allclose(ticks, np.arange(1, 6) / 30)
    assert not metrics["success"]
    anchor = station.capture()["state"]
    np.testing.assert_allclose(anchor[:3] - initial[:3], [0, 0, -0.02], atol=0.002)
    np.testing.assert_allclose(anchor[10:13], initial[10:13], atol=0.001)
    np.testing.assert_allclose(anchor[[9, 19]], [0, 0.5], atol=0.05)
    if station.variant == "bimanual-b601-dm":
        fingers = [station.data.joint(f"right_gripper_joint{i}").qpos[0] for i in (1, 2)]
        np.testing.assert_allclose(fingers, 0.0715 / 2, atol=0.001)
    for _ in range(3):
        actions[:, :3] = np.linspace(0.2, 1, 5)[:, None] * (station.goal - anchor[:3])
        metrics = station.execute(actions, anchor, lambda: None)
        anchor = station.capture()["state"]
    assert metrics["success"] and metrics["distance_m"] < 0.005
    station.reset(seed=0)
    with pytest.raises(ValueError):
        station.execute(actions, anchor, lambda: None)
    np.testing.assert_array_equal(station.capture()["state"], initial)
    assert station.data.time == 0 and not station.metrics()["success"]


def test_invalid_chunk_never_steps(station, capture):
    start = station.data.qpos.copy()
    for column, value in ((0, np.nan), (3, 0), (19, 1.1)):
        actions = hold()
        actions[0, 2] = -0.02
        actions[-1, column] = value
        with pytest.raises(ValueError):
            station.execute(actions, capture["state"], lambda: pytest.fail("partial chunk played"))
        assert station.data.time == 0
        np.testing.assert_array_equal(station.data.qpos, start)


def test_pipeline_anchors_successor_before_first_tick(station, capture):
    first = hold()
    first[:, 2] = -0.02
    successor = []
    station.execute(first, capture["state"], lambda: None, on_start=lambda: successor.append(station.capture()))
    np.testing.assert_array_equal(successor[0]["state"], capture["state"])
    second = hold()
    second[:, 2] = -0.04
    # The headless suite omits the anchor on the wire. Use the start capture
    # even though the first chunk has finished by the time this one arrives.
    result = station.execute(second, None, lambda: None)
    assert station.data.site("left").xpos[2] == pytest.approx(capture["state"][2] - 0.04, abs=0.002)
    assert result["max_tracking_m"] > 0
    with pytest.raises(ValueError, match="fresh observation"):
        station.execute(second, None, lambda: None)


def test_world_rotation_left_multiplies_measured_pose(station, capture):
    from scipy.spatial.transform import Rotation

    state = capture["state"]
    actions = hold()
    before = station.data.site("left").xmat.copy().reshape(3, 3)
    # A small world-frame turn about the measured approach vector.
    delta = Rotation.from_rotvec(0.08 * before[:, 2]).as_matrix()
    actions[:, 3:9] = delta.T[:2].ravel()
    station.execute(actions, state, lambda: None)
    actual = station.data.site("left").xmat.reshape(3, 3)
    np.testing.assert_allclose(actual, delta @ before, atol=0.012)
    np.testing.assert_allclose(station.data.site("left").xpos, state[:3], atol=0.002)


@pytest.fixture(scope="module")
def yam():
    """Match B601 reset pan and net pitch, independently of the adapter."""
    import mujoco as mj

    from serving.sglang.omni_yam.kinematics import STATION_MJCF, package_root

    model = mj.MjModel.from_xml_path(str(package_root() / STATION_MJCF))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    for side, pan in (("left", -0.5), ("right", 0.5)):
        data.joint(f"{side}_joint1").qpos[0] = pan
        data.joint(f"{side}_joint4").qpos[0] = -1.1
    mj.mj_forward(model, data)
    return data


def test_yam_camera_mounts(station, capture, yam):
    # Compare actual MuJoCo poses, including after an asymmetric movement.
    def check():
        top = station.data.cam("top")
        np.testing.assert_allclose(top.xpos, yam.cam("top").xpos, atol=1e-9)
        np.testing.assert_allclose(top.xmat, yam.cam("top").xmat, atol=1e-9)
        for side in ("left", "right"):
            wrist = station.data.cam(side)
            site = station.data.site(side)
            ref = yam.site(f"{side}_grasp_site")
            local = site.xmat.reshape(3, 3).T
            expected = ref.xmat.reshape(3, 3).T
            np.testing.assert_allclose(
                local @ (wrist.xpos - site.xpos), expected @ (yam.cam(side).xpos - ref.xpos), atol=1e-9
            )
            np.testing.assert_allclose(
                local @ wrist.xmat.reshape(3, 3), expected @ yam.cam(side).xmat.reshape(3, 3), atol=1e-9
            )
            # The own grasp centre projects to a fixed pixel in both wrist images.
            x, y, z = wrist.xmat.reshape(3, 3).T @ (site.xpos - wrist.xpos)
            f = 225 / np.tan(np.deg2rad(station.model.cam_fovy[wrist.id] / 2))
            assert z < 0
            np.testing.assert_allclose([300 - f * x / z, 225 + f * y / z], [294.226, 242.864], atol=0.001)

    np.testing.assert_allclose(station.model.cam_fovy, 58)
    check()
    actions = hold()
    actions[:, 2] = -0.02
    actions[:, 10] = 0.015
    station.execute(actions, capture["state"], lambda: None)
    check()


def test_b601_grasp_convention(yam):
    # Compare at equivalent tool angles so a half turn of the jaw axis
    # cannot pass just by rotating the camera and the site together.
    s = Station("bimanual-b601-dm", seed=0)
    try:
        for side in ("left", "right"):
            grasp = s.data.site(side)
            np.testing.assert_allclose(grasp.xmat, yam.site(f"{side}_grasp_site").xmat, atol=1e-5)
            # Preserve the B601 tool's own TCP and base spacing.
            np.testing.assert_allclose(grasp.xpos, s.data.body(f"{side}_gripper_link").xpos, atol=1e-6)
            assert abs(s.data.body(f"{side}_base_link").xpos[1]) == pytest.approx(0.5)
    finally:
        s.close()


def test_wide_task_excludes_a_blind_vertical_reach(station):
    try:
        for seed in range(300, 320):
            info = station.reset(seed=seed, task="sx_reach_wide")
            assert info["task"] == "sx_reach_wide"
            offset = station.goal[:2] - station.state()[:2]
            assert 0.05 <= np.linalg.norm(offset) <= 0.075
            np.testing.assert_allclose(station.data.site("disk").xpos[:2], station.goal[:2])
    finally:
        station.reset(seed=0, task="sx_reach")
    expected = np.random.default_rng(0).uniform(-0.025, 0.025, 2)
    np.testing.assert_allclose(station.goal[:2] - station.state()[:2], expected, atol=1e-7)
