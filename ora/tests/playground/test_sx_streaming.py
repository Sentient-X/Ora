"""Exercise the Spark turn loop on deterministic CPU logits, without a checkpoint."""

import asyncio
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from scripts.eval.serve_sx_sim import TransformersEngine  # noqa: E402
from serving.sglang.serve import PreparedTurn  # noqa: E402

pytestmark = pytest.mark.cpu


def run_turn(tokens, *, chat=False, force=None, prefill=False, base=None, capacity=128, video=None):
    # IDs 1/2 are reasoning/direct reply, 3/4 the stop and newline, 5 the
    # unconsumed terminal, and 7 the task-done token.
    protocol = SimpleNamespace(
        action_schedule=((8,), (9,)), model_dump_json=lambda: "{}", think_token_id=1, done_token_id=7
    )
    config = SimpleNamespace(newline_token_id=4, max_context_tokens=capacity, max_text_tokens=16)
    calls = []

    def forward(input_ids, position_ids, **kwargs):
        logits = torch.full((1, 1, 10), -torch.inf)
        logits[0, 0, tokens[len(calls)]] = 0
        calls.append((position_ids, kwargs))
        cache = SimpleNamespace(get_seq_length=lambda: 2 + len(calls) - 1)
        return SimpleNamespace(logits=logits, past_key_values=cache)

    def processor(logits, params):
        assert params[0]["chat"] is chat
        assert params[0]["force"] == force
        return logits

    engine = TransformersEngine(forward, config, protocol, processor, (5, 6), "cpu", 0)
    engine.rng, engine.cache, engine.next_position = torch.Generator(), None, 20
    turn = PreparedTurn(torch.tensor([8, 9]), torch.arange(2).expand(3, 2), None, None, video)
    result = asyncio.run(engine.generate(turn, [0, 1, 0, 1], force=force, chat=chat, prefill=prefill, base=base))
    return engine, result, calls


@pytest.mark.parametrize(("route", "chat"), [(1, False), (2, True)])
def test_text_and_direct_follow_up_keep_attention(route, chat):
    engine, result, calls = run_turn([route, 8, 3, 4, 5], force=route, chat=chat)
    assert result == ("text", [route, 8, 3], False)
    assert engine.next_position == 26 and engine.resident_tokens == 6
    assert "pixel_values" not in calls[0][1]


def test_prefill_consumes_only_supplied_tokens_at_shared_origin():
    video = {"pixel_values_videos": torch.zeros((1, 2)), "video_grid_thw": torch.tensor([[1, 1, 2]])}
    engine, result, calls = run_turn([1], prefill=True, force=1, base=7, video=video)
    assert result == ("text", [], False)
    assert len(calls) == 1 and engine.next_position == 9 and engine.resident_tokens == 2
    assert torch.equal(calls[0][1]["video_grid_thw"], video["video_grid_thw"])


def test_done_and_context_exhaustion():
    _, result, _ = run_turn([7])
    assert result == ("done", [7], False)
    with pytest.raises(RuntimeError, match="context budget"):
        run_turn([], capacity=6)
