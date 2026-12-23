"""Check the optional static-scene policy head without model weights or a GPU."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from scripts.eval.sx_reach import ReachSession, regress  # noqa: E402

pytestmark = pytest.mark.cpu


def test_separate_static_scene_and_measured_feedback():
    rng = np.random.default_rng(17)
    images = rng.normal(size=(60, 4))
    states = rng.normal(size=(60, 8, 20))
    actions = np.zeros((60, 8, 5, 20))
    # Distinct gains on each step and axis detect accidental flattening or broadcasting.
    gains = np.arange(1, 16).reshape(5, 3) * 0.01
    actions[:, :, :, :3] = (images[:, None, None, :3] - states[:, :, None, :3]) * gains
    head = regress(images, states, actions)
    obs = rng.normal(size=3)
    for image in rng.normal(size=(5, 4)):
        visual = (image - head["mean"]) @ head["weights"] + head["bias"]
        actual = (visual + obs @ head["feedback"]).reshape(5, 3)
        np.testing.assert_allclose(actual, (image[:3] - obs) * gains, atol=0.001)


@pytest.mark.parametrize(("robot", "prompt"), [("other", "hold"), ("b601", "lift")])
def test_head_rejects_other_robots_and_tasks(robot, prompt):
    backend = SimpleNamespace(head={"embodiment_id": "b601", "prompt": "hold"})
    with pytest.raises(ValueError, match="embodiment and prompt"):
        ReachSession(backend, SimpleNamespace(robot_id=robot, prompt=prompt))
