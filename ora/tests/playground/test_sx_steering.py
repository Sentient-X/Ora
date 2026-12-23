"""Test visual residuals against real SX identities and the bundled arrays."""

import asyncio
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sx_embodiments")
pytest.importorskip("sx_geometry")
pytest.importorskip("mujoco", minversion="3.11")
from ora.playground.stations.sx_body import MOUNTS, resolve  # noqa: E402
from scripts.eval.sx_native import check_steering  # noqa: E402
from scripts.eval.sx_steer_fit import regress  # noqa: E402
from scripts.eval.sx_steering import Steering  # noqa: E402
from scripts.eval.sx_transfer_suite import CHECKPOINT  # noqa: E402

pytestmark = pytest.mark.cpu
WEIGHTS = Path(__file__).resolve().parents[3] / "envs/sx-sim/steering-v1.npz"


def test_binding_and_explicit_selection():
    receipt = json.loads(WEIGHTS.with_suffix(".json").read_text())
    m = Steering(WEIGHTS, CHECKPOINT, "cpu")
    assert m.digest == receipt["sha256"] == hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    assert m.identities == tuple(str(resolve(k).id) for k in MOUNTS)
    assert m.down.shape[1] == receipt["rank"]
    assert len(receipt["train"]) == 72 and len(receipt["test"]) == 24
    for field in (0, 1):
        assert not {pair[field] for pair in receipt["train"]} & {pair[field] for pair in receipt["test"]}
    with pytest.raises(ValueError, match="checkpoint"):
        Steering(WEIGHTS, "other", "cpu")
    assert check_steering("ora", None) is None
    name = "sx-steer-" + m.digest
    assert check_steering(name, WEIGHTS) == m.digest
    with pytest.raises(ValueError):
        check_steering(name, None)
    with pytest.raises(ValueError):
        check_steering("ora", WEIGHTS)


def test_residual_is_scoped_to_one_worker_and_resets_on_failure():
    m = Steering(WEIGHTS, CHECKPOINT, "cpu")
    x = torch.zeros((798, 4096), dtype=torch.bfloat16)
    grid = torch.tensor(m.grid)
    assert m(None, (), x) is x

    async def trial(j):
        with m.activate(m.identities[j], grid):
            await asyncio.sleep(0)
            y = await asyncio.to_thread(m, None, (), x)
            assert y.dtype == x.dtype
            torch.testing.assert_close(y, (m.bias[j] @ m.up).reshape_as(x).to(y.dtype))

    async def run():
        await asyncio.gather(*(trial(j) for j in range(3)))

    asyncio.run(run())
    with pytest.raises(ValueError, match="merged"):
        with m.activate(m.identities[0], grid):
            m(None, (), x[:1])
    for identity, bad in [("other", grid), (m.identities[0], grid[:1])]:
        with pytest.raises(ValueError), m.activate(identity, bad):
            pass
    assert m(None, (), x) is x


def test_regression_recovers_low_rank_change_on_new_inputs():
    torch.manual_seed(3)
    x = torch.randn(3, 24, 2, 5, 8)
    target = torch.randn(8, 2) @ torch.randn(2, 8)
    down, up, bias = regress(x, x @ target, 2, ridge=0.0001)
    test = torch.randn(3, 5, 2, 5, 8)
    assert torch.mean(((test @ down + bias[:, None]) @ up - test @ target) ** 2) < 1e-5
    assert np.isfinite(bias.numpy()).all()


def test_action_probe_counts_slots_separately_from_pairs():
    from scripts.eval.sx_steer_probe import summarize

    high = dict(kl=[2.0] * 5, matched=1)
    low = dict(kl=[0.5] * 5, matched=4)
    a, b, c = MOUNTS
    reports = [dict(variant=v, native=high, steered=low) for v in (a, b, c)]
    reports.append(dict(variant=b, native=low, steered=high))
    totals = summarize(reports)
    assert totals[a]["kl_reduction"] == 0.75
    assert totals[b]["kl_reduction"] == 0
    assert totals["all"]["closer"] == 3 and totals["all"]["pairs"] == 4
    assert totals["all"]["steered"] == dict(mean_kl=0.875, top1=13, slots=20)
    with pytest.raises(ValueError, match="empty"):
        summarize([])
    with pytest.raises(ValueError, match="divergence"):
        summarize([dict(variant=a, native=high, steered=dict(kl=[float("nan")] * 5, matched=5))])


def test_win_gate_rejects_a_second_miss_on_the_same_body_only():
    from scripts.eval.sx_transfer_suite import unreachable

    a, b, c = MOUNTS
    results = [dict(variant=v, success=False) for v in (a, b, c)]
    assert unreachable(results, 6, 5) == []
    results.extend(dict(variant=v, success=v != b) for v in (a, b, c))
    assert unreachable(results, 6, 5) == [b]
    assert unreachable(results, 6, 4) == []
