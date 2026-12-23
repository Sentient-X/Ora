"""Exercise an independent replay with actions recorded by the real station."""

import hashlib
import json

import numpy as np
import pytest

pytest.importorskip("sx_embodiments")
pytest.importorskip("sx_geometry")
pytest.importorskip("mujoco", minversion="3.11")

from ora.playground.stations.sx_body import B601, MOUNTS  # noqa: E402
from ora.playground.stations.sx_sim import WORKSPACE, Station  # noqa: E402
from scripts.eval.sx_audit import audit  # noqa: E402

pytestmark = pytest.mark.cpu


def record(tmp_path, variant, with_goal):
    scene = tmp_path / "scene.xml"
    goal = '<site name="goal" pos="0.45 0.25 0.75"/>' if with_goal else ""
    scene.write_text(f"""<mujoco><worldbody>
        <body name="item" pos="0.45 0.25 0.77"><freejoint/>
            <geom type="box" size="0.02 0.02 0.02" mass="0.04"/>
        </body>{goal}</worldbody></mujoco>""")
    sim = Station(variant, 121, WORKSPACE, scene=scene)
    log = tmp_path / "actions.jsonl"
    try:
        records = [
            dict(
                variant=variant,
                seed=121,
                prompt="Raise both hands",
                server="ora",
                checkpoint="a" * 64,
                embodiment_id=str(sim.robot.id),
                scene_xml_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
            )
        ]
        actions = np.tile([0, 0, 0.01, 1, 0, 0, 0, 1, 0, 0] * 2, (5, 1))
        sim.capture_state()
        for i in range(4):
            anchor = sim.anchor
            metrics = sim.execute(actions, anchor, lambda: None, on_start=sim.capture_state)
            records.append(
                dict(
                    chunk=i,
                    anchor=anchor.tolist(),
                    actions=actions.tolist(),
                    state=sim.state().tolist(),
                    metrics=metrics,
                    text_turns=0,
                )
            )
            if i == 0:
                records.append(dict(chat="Continue?", reply="Yes."))
        records.append(dict(termination="chunk_budget", chunks=4))
        log.write_text("\n".join(map(json.dumps, records)))
        return log, scene
    finally:
        sim.close()


@pytest.mark.parametrize("variant", MOUNTS)
def test_replay_stationary_object_is_not_placed(tmp_path, variant):
    goal = variant == B601
    log, scene = record(tmp_path, variant, goal)
    result = audit(log, scene, "a" * 64)
    json.dumps(result, allow_nan=False)
    summary, trace = result["summary"], result["trace"]
    assert len(trace) == 21
    assert trace[-1]["t"] == pytest.approx(20 / 30)
    assert trace[-1]["supported"] and trace[-1]["clear"]
    assert not summary["placed"] and not summary["table_hit"]
    assert summary["longest_hold_s"] == 0 and summary["peak_held_lift_m"] == 0
    assert summary["min_left_m"] == summary["start_left_m"] < summary["end_left_m"]
    if goal:
        assert summary["final_goal_xy_m"] == pytest.approx(0.0, abs=1e-5)
    else:
        assert summary["final_goal_xy_m"] is summary["min_goal_xy_m"] is None


def test_tamper_and_partial_run_fail_closed(tmp_path):
    log, scene = record(tmp_path, B601, True)
    with pytest.raises(ValueError, match="checkpoint"):
        audit(log, scene, "b" * 64)
    rows = list(map(json.loads, log.read_text().splitlines()))
    log.write_text("\n".join(map(json.dumps, rows[:-1])))
    with pytest.raises(ValueError, match="incomplete"):
        audit(log, scene)
    for row, key in [
        (rows[0], "scene_xml_sha256"),
        (rows[0], "embodiment_id"),
        (rows[1], "anchor"),
        (rows[1], "state"),
        (rows[1]["metrics"], "native_q"),
        (rows[1], "actions"),
        (rows[3], "chunk"),
    ]:
        original = row[key]
        row[key] = [] if isinstance(original, list) else 999
        log.write_text("\n".join(map(json.dumps, rows)))
        with pytest.raises(ValueError):
            audit(log, scene)
        row[key] = original


def test_observer_tracks_contact_carry_release_and_settle(tmp_path):
    """An offline physical fixture exercises the observer. No policy receives its trajectory."""
    from scipy.spatial.transform import Rotation, Slerp

    from ora.robot.controllers import EefPoseController
    from ora.utils.math_utils import rotmat_to_rot6d
    from scripts.eval.sx_audit import _Replay

    scene = tmp_path / "carry.xml"
    scene.write_text("""<mujoco><worldbody>
      <body name="item" pos=".46 .32 .77"><freejoint/>
        <geom type="box" size=".02 .02 .02" mass=".04" condim="4"
              friction="1.2 .003 .0001" solref=".005 1" priority="1"/>
      </body><site name="goal" pos=".46 .23 .7502" size=".04"/>
    </worldbody></mujoco>""")
    sim = _Replay(B601, 122, scene)
    try:
        sim.capture_state()
        position = sim.state()[:3]
        start = Rotation.from_matrix(sim.data.site("left").xmat.reshape(3, 3))
        down = Rotation.from_euler("zx", [90, 180], degrees=True)
        closure = 0
        for y, z, grip, chunks in [
            (0.32, 0.785, 0, 8),
            (0.32, 0.785, 1, 3),
            (0.32, 0.88, 1, 5),
            (0.23, 0.88, 1, 4),
            (0.23, 0.785, 1, 4),
            (0.23, 0.785, 0, 3),
            (0.23, 0.91, 0, 5),
            (0.23, 0.91, 0, 4),
        ]:
            destination = np.array([0.46, y, z])
            rotate = Slerp([0, 1], Rotation.concatenate([start, down]))
            for i in range(chunks):
                alpha = (i + np.arange(1, 6) / 5) / chunks
                anchor = sim.anchor
                actions = np.tile([0.0, 0, 0, 1, 0, 0, 0, 1, 0, 0] * 2, (5, 1))
                base = EefPoseController._rot6d_to_matrix(anchor[3:9], "state")
                actions[:, :3] = position + alpha[:, None] * (destination - position) - anchor[:3]
                actions[:, 3:9] = [rotmat_to_rot6d(r.as_matrix() @ base.T) for r in rotate(alpha)]
                actions[:, 9] = closure + alpha * (grip - closure)
                sim.execute(actions, anchor, lambda: None, on_start=sim.capture_state)
            position, start, closure = destination, down, grip
        result = sim.result({}, {})["summary"]
        assert result["longest_hold_s"] > 0.1 and result["peak_held_lift_m"] > 0.075
        assert result["displacement_xy_m"] > 0.07 and not result["end_held"]
        assert result["placed"] and result["settled_ticks"] >= 15
    finally:
        sim.close()
