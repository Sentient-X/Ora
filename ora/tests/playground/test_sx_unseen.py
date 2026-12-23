"""Only evaluator tests use scripted commands. No adapter receives trial geometry."""

import hashlib
import json

import numpy as np
import pytest

pytest.importorskip("sx_embodiments")
pytest.importorskip("sx_geometry")
mj = pytest.importorskip("mujoco", minversion="3.11")
from ora.playground.stations.sx_body import MOUNTS  # noqa: E402
from scripts.eval.sx_audit import _Replay  # noqa: E402
from scripts.eval.sx_unseen import evaluate, trials  # noqa: E402

pytestmark = pytest.mark.cpu


def test_separate_scenes():
    scenes = trials(301)
    assert json.dumps(scenes) == json.dumps(trials(301))
    assert len(set(t["shape"] for t in scenes)) == len(scenes) == 6
    assert {t["seed"] for t in scenes} == set(range(301, 307))
    assert {(t["task"], t["side"]) for t in scenes} == {
        (task, side) for task in ("extract", "cross", "deposit") for side in ("left", "right")
    }
    for trial in scenes:
        assert trial["side"] in trial["prompt"]
        m = mj.MjModel.from_xml_string(trial["xml"])
        assert (m.nq, m.nv, m.nu, m.ncam) == (14, 12, 0, 0)
        assert m.body("fixture").jntnum[0] == 0
        assert m.body("fixture").geomnum[0] == (1 if trial["task"] == "cross" else 4)
        assert m.nsite == int(trial["task"] != "extract")
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        assert d.ncon == 0


def _motion(sim, trial):
    """Construct a physical positive control independent of the model and inference code."""
    from scipy.spatial.transform import Rotation, Slerp

    from ora.robot.controllers import EefPoseController
    from ora.utils.math_utils import rotmat_to_rot6d

    side = trial["side"]
    offset = 0 if side == "left" else 10
    xy = sim.start[:2]
    goal = sim.goal
    above = 0.89
    contact = 0.788
    points = [(xy, above, 0.0, 7), (xy, contact, 0.0, 5), (xy, contact, 1.0, 3), (xy, above, 1.0, 5)]
    if goal is not None:
        points.append((goal, above, 1.0, 7))
        if trial["task"] == "deposit":
            points.extend([(goal, contact, 1.0, 5), (goal, contact, 0.0, 3), (goal, 0.935, 0.0, 6)])
    xy, z, grip, _ = points[-1]
    points.append((xy, z, grip, trial["chunks"] - sum(p[3] for p in points)))
    sim.capture_state()
    xyz = sim.state()[offset : offset + 3]
    start = Rotation.from_matrix(sim.data.site(side).xmat.reshape(3, 3))
    down = Rotation.from_euler("zx", [90, 180], degrees=True)
    closure = 0
    for xy, z, grip, chunks in points:
        end = np.r_[xy, z]
        rotation = Slerp([0, 1], Rotation.concatenate([start, down]))
        for j in range(chunks):
            alpha = (j + np.arange(1, 6) / 5) / chunks
            ref = sim.anchor[offset : offset + 10]
            actions = np.tile([0.0, 0, 0, 1, 0, 0, 0, 1, 0, 0] * 2, (5, 1))
            goal_rows = actions[:, offset : offset + 10]
            base = EefPoseController._rot6d_to_matrix(ref[3:9], "state")
            goal_rows[:, :3] = xyz + alpha[:, None] * (end - xyz) - ref[:3]
            goal_rows[:, 3:9] = [rotmat_to_rot6d(r.as_matrix() @ base.T) for r in rotation(alpha)]
            goal_rows[:, 9] = closure + alpha * (grip - closure)
            sim.execute(actions, sim.anchor, lambda: None, on_start=sim.capture_state)
        xyz, start, closure = end, down, grip


@pytest.mark.parametrize("variant", MOUNTS)
@pytest.mark.parametrize("trial", trials(301), ids=lambda t: t["shape"])
def test_physical_probe(tmp_path, variant, trial):
    path = tmp_path / "probe.xml"
    path.write_text(trial["xml"])
    sim = _Replay(variant, trial["seed"], path)
    try:
        _motion(sim, trial)
        report = sim.result(
            dict(
                seed=trial["seed"],
                prompt=trial["prompt"],
                scene_xml_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            ),
            dict(chunks=trial["chunks"], termination="chunk_budget"),
        )
    finally:
        sim.close()
    assert evaluate(trial, report)["success"]
    summary = report["summary"]
    trace = report["trace"]

    def score(**changes):
        return evaluate(trial, dict(summary=summary | changes, trace=trace))["success"]

    with pytest.raises(ValueError):
        score(scene_xml_sha256="0" * 64)
    with pytest.raises(ValueError):
        score(chunks=trial["chunks"] - 1)
    assert not score(other_motion_m=0.01)
    assert not score(table_hit=True)
    if trial["task"] == "extract":
        assert not score(end_hold_s={trial["side"]: 0.49})
    elif trial["task"] == "deposit":
        assert not score(placed=False)
        # Releasing and settling the object after a push does not count.
        for t in trace:
            t["held"] = []
        assert not score()
    else:
        # Neither bypassing the barrier nor throwing across it qualifies.
        middle = (trace[0]["item"][1] + summary["goal_xy"][1]) / 2
        between = [t for t in trace if abs(t["item"][1] - middle) < 0.02]
        assert between
        for t in between:
            t["item"][0] += 0.18
        assert not score()
        for t in between:
            t["item"][0] -= 0.18
            t["held"] = []
        assert not score()
