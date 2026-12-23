"""Scoring is independent of control, and a satisfied subgoal cannot complete a longer request."""

import pytest

pytest.importorskip("sx_embodiments")
pytest.importorskip("sx_geometry")
mj = pytest.importorskip("mujoco", minversion="3.11")
from scripts.eval.sx_transfer_suite import CASES, case, evaluate  # noqa: E402

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("spec", CASES)
def test_passive_cases(spec):
    trial = case(1937, *spec)
    scene = mj.MjModel.from_xml_string(trial["xml"])
    assert (scene.nu, scene.nq, scene.nv) == (0, 14, 12)
    assert scene.nsite == int(trial["task"] in ("carry", "place"))
    assert scene.body("item").pos[2] == pytest.approx((trial["surface_z"] + 0.75) / 2)
    assert trial["side"] in trial["prompt"]


def test_hover_needs_sustained_clearance():
    trial = case(1985, "hover", "drum", "right")
    summary = dict(
        seed=trial["seed"],
        prompt=trial["prompt"],
        chunks=18,
        termination="chunk_budget",
        finger_touch=[],
        table_hit=False,
        other_motion_m=0,
    )
    trace = [
        dict(item=[0.4, -0.3, 0.78], held=[], right=[0.4, -0.3, trial["surface_z"] + 0.10], touched=False)
        for _ in range(91)
    ]
    result = dict(summary=summary, trace=trace)
    assert evaluate(trial, result)["success"]
    trace[4]["touched"] = True
    assert not evaluate(trial, result)["success"]
    trace[4]["touched"] = False
    trace[-10]["right"][2] += 0.041
    assert not evaluate(trial, result)["success"]


def test_place_needs_requested_hand_and_settle():
    trial = case(1986, "place", "packet", "left")
    summary = dict(
        seed=trial["seed"],
        prompt=trial["prompt"],
        chunks=46,
        termination="chunk_budget",
        finger_touch=["left"],
        table_hit=False,
        other_motion_m=0,
        placed=False,
    )
    trace = [dict(held=["left"], lift_m=0.08, supported=False, goal_xy_m=0.01)]
    result = dict(summary=summary, trace=trace)
    assert not evaluate(trial, result)["success"]
    summary["placed"] = True
    assert evaluate(trial, result)["success"]
    trace[0]["held"] = ["right"]
    assert not evaluate(trial, result)["success"]
    trace[0]["held"] = ["left"]
    summary["other_motion_m"] = 0.01
    assert not evaluate(trial, result)["success"]
