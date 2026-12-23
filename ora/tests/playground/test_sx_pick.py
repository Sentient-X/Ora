"""B601-DM pick and place, including physical negative controls."""

import numpy as np
import pytest

pytest.importorskip("sx_embodiments")
pytest.importorskip("sx_geometry")
mj = pytest.importorskip("mujoco", minversion="3.11")

from ora.playground.stations import sx_pick  # noqa: E402
from ora.playground.stations.sx_sim import Station  # noqa: E402
from scripts.eval.sx_pick_policy import fit, predict, read  # noqa: E402
from scripts.eval.sx_pick_sim import VARIANT, actions, collect, teacher  # noqa: E402

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def station():
    sim = Station(VARIANT, 0, sx_pick.TASK)
    try:
        yield sim
    finally:
        sim.close()


def drive(s, path):
    for rows in path:
        anchor = s.capture_state()
        s.execute(actions(rows, anchor), anchor, lambda: None)
    return s.metrics()


def test_views_exclude_privileged_state(station, tmp_path):
    views = tmp_path / "views.npz"
    collect(station, [8, 9], views, False)
    data = read(views)
    assert set(data) == {"images", "states", "prompt", "embodiment_id"}
    np.testing.assert_array_equal(*data["states"])
    assert data["images"][0, 0] != data["images"][1, 0]
    assert data["states"].shape == (2, 20)
    with pytest.raises(ValueError, match="bimanual-b601-dm"):
        Station("bimanual-so101", 0, sx_pick.TASK)


def test_grasp_transport_release_reset(station):
    s = station
    s.reset(7)
    pos = s.data.body("block").xpos.copy()
    goal = s.goal.copy()
    np.testing.assert_allclose(s.data.site("target").xpos[:2], goal[:2])
    assert s.model.joint("block").type[0] == mj.mjtJoint.mjJNT_FREE
    path = teacher(s)
    lifted = drive(s, path[:20])
    assert lifted["lifted"] and lifted["peak_held_lift_m"] > 0.09 and not lifted["success"]
    lowered = drive(s, path[20:34])
    assert lowered["carried"] and lowered["lowered"] and not lowered["success"]
    assert not drive(s, path[34:-2])["success"]
    released = drive(s, path[-2:])
    assert released["success"] and not released["table_hit"]
    assert released["settled_ticks"] >= 15 and released["distance_m"] < 0.005
    s.reset(8)
    assert not np.array_equal(pos, s.data.body("block").xpos) and not np.array_equal(goal, s.goal)
    s.reset(7)
    np.testing.assert_array_equal(pos, s.data.body("block").xpos)
    np.testing.assert_array_equal(goal, s.goal)
    assert not s.metrics()["success"] and s.metrics()["peak_held_lift_m"] == 0


def test_resting_at_goal_without_pick_fails(station):
    s = station
    s.reset(2)
    s.data.joint("block").qpos[:3] = s.goal
    mj.mj_forward(s.model, s.data)
    idle = np.tile(np.r_[s.state()[:3], 0.0], (6, 5, 1))
    result = drive(s, idle)
    assert result["distance_m"] < 0.001 and not result["success"]


def test_releasing_in_air_fails_even_over_goal(station):
    station.reset(4)
    path = teacher(station)
    path[27:, :, 3] = 0.32
    assert drive(station, path[:27])["carried"]
    result = drive(station, path[27:])
    assert result["distance_m"] < 0.03
    assert not result["lowered"] and not result["success"]


def test_table_strike_latches(station):
    station.reset(1)
    path = teacher(station)
    path[:11, :, 2] -= 0.018
    result = drive(station, path[:11])
    assert result["table_hit"]
    assert drive(station, path[-5:])["table_hit"]
    station.reset(1)
    assert not station.metrics()["table_hit"]


def test_trajectory_head_predicts_independent_pick_and_place():
    rng = np.random.default_rng(53)
    features = rng.normal(size=(81, 4))
    paths = np.zeros((81, 2, 5, 4))
    paths[:, :, :, :2] = features.reshape(-1, 2, 1, 2) * 0.04
    paths[:, :, :, 3] = 0.3
    head = fit(features[:-1], paths[:-1])
    assert len(head["basis"]) == 4
    np.testing.assert_allclose(predict(head, features[-1:]), paths[-1:], atol=0.004)
