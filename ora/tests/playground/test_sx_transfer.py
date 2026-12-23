"""Contract against the original YAM MJCF, independent of scene scores and policy weights."""

import numpy as np
import pytest

pytest.importorskip("sx_embodiments")
pytest.importorskip("sx_geometry")
mj = pytest.importorskip("mujoco", minversion="3.11")

from ora.playground.stations.sx_body import MOUNTS, SIDES, STATIC  # noqa: E402
from ora.playground.stations.sx_sim import WORKSPACE, Station  # noqa: E402
from ora.robot.poses import HOME_Q  # noqa: E402
from serving.sglang.omni_yam.kinematics import STATION_MJCF, package_root  # noqa: E402

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module", params=MOUNTS)
def cell(request):
    sim = Station(request.param, 56, WORKSPACE)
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
        assert row[9] == 0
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
        assert other.data.body("scene/cylinder").xpos[2] == pytest.approx(0.79, abs=0.001)
    finally:
        other.close()
