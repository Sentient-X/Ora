"""Test the shipped response with actual body identities and physics replay."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sx_embodiments")
pytest.importorskip("sx_geometry")
pytest.importorskip("mujoco", minversion="3.11")

from ora.playground.stations.sx_body import MOUNTS, resolve
from ora.playground.stations.sx_contact import ContactProjection, Response, approach_frame
from ora.playground.stations.sx_sim import WORKSPACE, Station
from scripts.eval.sx_audit import audit

pytestmark = pytest.mark.cpu
WEIGHTS = Path(__file__).resolve().parents[3] / "envs/sx-sim/contact-v2.npz"


def test_calibration_binding_and_pose():
    digest = json.loads(WEIGHTS.with_suffix(".json").read_text())["sha256"]
    poses = []
    for variant in MOUNTS:
        model = Response(WEIGHTS, variant, resolve(variant).id)
        assert model.digest == digest
        with pytest.raises(ValueError, match="embodiment"):
            Response(WEIGHTS, variant, "other")
        pose = model.optimum(0.044, 0.060)
        poses.append(pose)
        assert model.predict(pose[None])[0, 0] > 0.80
        r, _ = approach_frame(np.diag([1, -1, -1]), *pose[5:7])
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-8)
        np.testing.assert_allclose(r[2, :2], pose[5:7])
        assert np.linalg.det(r) == pytest.approx(1.0)
    assert np.ptp(np.array(poses)[:, 6]) > 0.02


def test_projection_has_no_free_space_effect():
    name = next(iter(MOUNTS))
    model = Response(WEIGHTS, name, resolve(name).id)
    control = ContactProjection(0.75, np.array([[0.48, 0.3, 0.81, 0.044]]), model)
    ref = np.zeros(10)
    request = ref.copy()
    request[2] = -0.01
    pose = np.array([0.36, 0.32, 0.8])
    down = np.diag([1.0, -1.0, -1.0])
    pos, r, c = control.project(0, ref, request, down, pose)
    np.testing.assert_array_equal(pos, pose)
    np.testing.assert_array_equal(r, down)
    assert c == 0
    near = np.array([0.46, 0.32, 0.808])
    for _ in range(10):
        pos, r, c = control.project(0, ref, request, down, near)
    assert np.linalg.norm(pos[:2] - [0.48, 0.30]) < 0.009
    assert control.engagements == 1 and c == 0
    request[9] = 0.65
    assert 0.65 < control.project(0, ref, request, down, near)[2] <= 1
    request[9] = 0
    assert control.project(0, ref, request, down, near)[2] == 0


@pytest.mark.parametrize("variant", MOUNTS)
def test_partial_grip_needs_sustained_overlap_and_releases(variant):
    model = Response(WEIGHTS, variant, resolve(variant).id)
    at = np.array([0.45, 0.31, 0.788])
    control = ContactProjection(0.75, np.array([[0.45, 0.31, 0.81, 0.044]]), model)
    for pos in (at + [0.020, 0, 0], at + [0, 0, 0.023]):
        for _ in range(8):
            assert control._pressure(0, 0, pos, 0.23) == 0.23
    for _ in range(6):
        assert control._pressure(0, 0, at, 0.23) == 0.23
    assert control._pressure(0, 0, at, 0.23) == pytest.approx(control.solutions[0][-1])
    assert control._pressure(1, None, at, 0.23) == 0.23
    assert control._pressure(0, None, at, 1.0) == 1.0
    assert control._pressure(0, None, at, 0.4) == 0.4
    assert control._pressure(0, None, at, 0.0) == 0.0


@pytest.mark.parametrize("variant", MOUNTS)
def test_swept_radius_reduces_risk_near_a_step(variant):
    model = Response(WEIGHTS, variant, resolve(variant).id)
    edge = np.column_stack((np.zeros(51), np.linspace(-0.2, 0.2, 51)))
    controller = ContactProjection(0.75, np.array([[0.4, 0.3, 0.81, 0.044]]), model, edge)
    radius = model.margin(0.044, 0.060)
    assert 0.03 < radius <= 0.09
    for sign in (-1, 1):
        x = np.array([sign * 0.02, 0.0, 0.79])
        d = controller._repel(x, radius)
        assert d[0] * sign > 0 and abs(d[1]) < 0.005
        assert np.linalg.norm(d) <= 0.045
        assert not controller._repel(x, 0).any()
        assert not controller._repel(x + [0.2, 0, 0], radius).any()
        # An unladen hand over a step stays on the original trajectory.
        ref, row = np.zeros(10), np.zeros(10)
        row[2] = -0.008
        np.testing.assert_allclose(controller.project(0, ref, row, np.diag([1.0, -1.0, -1.0]), x)[0], x)


def test_deadline_replay_keeps_the_earlier_state(tmp_path):
    scene = tmp_path / "test.xml"
    scene.write_text(
        '<mujoco><worldbody><body name="item" pos=".44 .3 .78"><freejoint/>'
        '<geom type="box" size=".02 .02 .03" mass=".05"/></body></worldbody></mujoco>'
    )
    sim = Station(next(iter(MOUNTS)), 7, WORKSPACE, scene=scene, adapter=WEIGHTS)
    try:
        header = dict(
            variant=sim.variant,
            seed=7,
            prompt="Move",
            server="ora",
            checkpoint="a" * 64,
            embodiment_id=str(sim.robot.id),
            scene_xml_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
            adapter_sha256=sim.response.digest,
            depth_alignment=True,
        )
        act = np.tile([0.0, 0, -0.01, 1, 0, 0, 0, 1, 0, 0] * 2, (5, 1))
        anchor = sim.capture_state()
        rows = []
        for step in range(2):
            metrics = sim.execute(act, anchor, lambda: None, on_start=sim.capture_state)
            rows.append(
                dict(
                    chunk=step,
                    anchor=anchor.tolist(),
                    actions=act.tolist(),
                    state=sim.state().tolist(),
                    metrics=metrics,
                )
            )
            anchor = sim.anchor.copy()
        log = tmp_path / "trial.jsonl"
        log.write_text("\n".join(map(json.dumps, [header, *rows, dict(chunks=2, termination="chunk_budget")])))
        assert len(sim.clearance.solutions) > 0
        with pytest.raises(ValueError, match="adapter"):
            audit(log, scene)
        with pytest.raises(ValueError, match="adapter"):
            audit(log, scene, adapter=scene)
        entire = audit(log, scene, adapter=WEIGHTS)
        assert entire["summary"]["adapter_sha256"] == header["adapter_sha256"]
        early = audit(log, scene, adapter=WEIGHTS, prefix=1)
        assert early["trace"] == entire["trace"][:6]
        assert early["summary"]["chunks"] == 1
        assert entire["summary"]["chunks"] == 2
        with pytest.raises(ValueError, match="invalid prefix"):
            audit(log, scene, adapter=WEIGHTS, prefix=0)
    finally:
        sim.close()
