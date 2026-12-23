"""Single-client BF16 Ora evaluation on a CUDA host without the x86 serving stacks.

Run from a source checkout with python -m scripts.eval.serve_sx_sim. Simulation
only. The Transformers fallback trades latency for portability, and supports
native observation, operator chat and assistant prefill turns in the same session.
"""

import argparse
import asyncio
import hashlib
import random
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch

from ora.inference.checkpoint import policy_precision
from ora.inference.streaming import (
    StreamingInferenceServer,
    StreamingServerCfg,
)
from ora.playground.presets import SERVING, SIM
from serving.sglang.serve import (
    CAMERAS,
    EMBODIMENT,
    EngineSession,
    FastProtocolProcessor,
    Policy,
    SglangBackend,
    SglangSession,
)

CONTEXT = 8192


class TransformersEngine(EngineSession):
    """Use the same per-episode scheduler and masks as SGLang with a local HF cache."""

    steering = None

    async def open(self):
        self.cache = None
        self.rng = torch.Generator(device="cuda").manual_seed(self.seed)
        # FastProtocolProcessor uses the Python RNG for the repeat guard.
        random.seed(self.seed)

    async def close(self):
        self.cache = None

    async def generate(
        self, prepared, sampling_rule, *, force=None, chat=False, guard=None, prefill=False, base=None, evict=False
    ):
        # asyncio.to_thread propagates this episode's ContextVar. Leave user
        # attachments, language-only turns and arbitrary videos alone.
        ctx = nullcontext()
        if self.steering is not None and prepared.pixel_values is not None and not (chat or prepared.video):
            ctx = self.steering.activate(self.robot_id, prepared.image_grid_thw)
        with ctx:
            return await asyncio.to_thread(
                self._generate, prepared, sampling_rule, force, chat, guard, prefill, base, evict
            )

    @torch.inference_mode()
    def _generate(self, turn, rule, force, chat, guard, prefill, base, evict):
        device = self.rng.device
        ids = turn.input_ids[None].to(device)
        origin = self.next_position if base is None else base
        pos = turn.position_ids.reshape(3, 1, -1).to(device) + origin
        # A follow-up may be text only. Media chat can also contain video segments
        # with their own K/V lifetimes and a common position origin.
        media = {key: value.to(device) for key, value in (turn.video or {}).items()}
        if turn.pixel_values is not None:
            media.update(pixel_values=turn.pixel_values, image_grid_thw=turn.image_grid_thw.to(device))
        retained = self.resident_tokens
        available = self.cfg.max_context_tokens - retained - ids.numel()
        if available < self.n_slots + 3:
            raise RuntimeError("context budget exhausted")
        output = []
        params = dict(
            self.custom_params,
            sampling=rule,
            guard=guard,
            force=force,
            chat=chat,
            __req__=SimpleNamespace(output_ids=output),
        )
        self.tokens["in"] += ids.numel()
        self.tokens["turn_in"] = ids.numel()
        for _ in range(min(self.cfg.max_text_tokens + 2, available)):
            result = self.engine(
                input_ids=ids, position_ids=pos, past_key_values=self.cache, use_cache=True, logits_to_keep=1, **media
            )
            self.cache = result.past_key_values
            if prefill:
                # The forced boundary is discarded before consumption, so only
                # the supplied prompt updates the recurrent state.
                return self._finish("text", [], pos, evict)
            logits = self.processor(result.logits[:, -1].float(), [params])
            token = torch.multinomial(logits.softmax(-1), 1, generator=self.rng)
            value = token.item()
            if value == self.protocol.done_token_id:
                return self._finish("done", [*output, value], pos, False)
            if value in (self.terminal_id, self.terminal_b_id):
                # <im_end> and newline were both consumed. Keep the stop token
                # for reasoning/chat events, omit both from FSQ action codes.
                if force is not None or output[0] == self.protocol.think_token_id:
                    return self._finish("text", output[:-1], pos, False)
                if len(output) != self.n_slots + 2:
                    raise RuntimeError("incomplete Ora action suffix")
                return self._finish("action", output[:-2], pos, True, value == self.terminal_b_id)
            output.append(value)
            ids, pos, media = token, (pos.max() + 1).expand(3, 1, 1), {}
        # The final sampled token has not entered the cache.
        return self._finish("truncated", output, pos - 1, False)

    def _finish(self, kind, tokens, last_position, evict, fired=False):
        self.tokens["out"] += len(tokens)
        self.tokens["turn_out"] = len(tokens)
        self.turn += 1
        if evict:
            from transformers.cache_utils import DynamicLayer

            # Evict only attention. Recurrent state survives action turns and
            # intermediate video segments, as in the upstream streaming engine.
            for layer in self.cache.layers:
                if isinstance(layer, DynamicLayer):
                    layer.crop(self.resident_tokens)
            if self.cache.get_seq_length() != self.resident_tokens:
                raise RuntimeError("failed to evict turn attention")
        else:
            self.next_position = int(last_position.max()) + 1
            self.resident_tokens = self.cache.get_seq_length()
        return kind, tokens, fired


class Episode(SglangSession):
    engine_session_cls = TransformersEngine


class Backend(SglangBackend):
    """Reuse Ora's capabilities and media budgeting with an in-process decoder."""

    default_sampling = SIM
    prevent_repeats = adaptive_action_temperature = force_opening_reasoning = True

    def __init__(self, checkpoint, head_path=None):
        from transformers import Qwen3_5ForConditionalGeneration

        self.action_temperature_max = 1.0
        self.head = None
        self.steering = None
        if head_path is not None:
            import numpy as np

            with np.load(head_path, allow_pickle=False) as head:
                self.head = dict(head)
            self.supports_decode_options_override = False
            self.supports_chat_attachments = self.supports_chat_attachments_with_observation = False
            self.supports_assistant_prefill = self.supports_chat_reasoning_override = False
            self.supports_chat_video_sampling = self.supports_proprioception_options = False
        if policy_precision(checkpoint) != "bf16":
            raise ValueError("supply the released Ora BF16 checkpoint")
        self.policy = Policy(checkpoint, max_input_tokens=CONTEXT)
        self.processor = FastProtocolProcessor()
        self.fsq = self
        self.session_cfg = SimpleNamespace(
            newline_token_id=self.policy.newline_token_id,
            max_context_tokens=CONTEXT,
            max_text_tokens=SERVING["max_text_tokens"],
        )
        self.engine = (
            Qwen3_5ForConditionalGeneration.from_pretrained(
                checkpoint,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                local_files_only=True,
            )
            .eval()
            .cuda()
        )

    async def decode(self, ids):
        actions = self.policy.decode(ids)
        print(f"action_ids={ids}", flush=True)
        return actions

    async def open_session(self, context):
        if self.head is not None:
            from scripts.eval.sx_reach import ReachSession

            return ReachSession(self, context)
        episode = Episode(self, context)
        if self.steering is not None:
            if context.robot_id not in self.steering.identities:
                raise ValueError("unknown steering embodiment")
            episode.session.steering = self.steering
            episode.session.robot_id = context.robot_id
        return episode


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18379)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--steering", type=Path, help="Steer native SX camera tokens toward the virtual YAM view")
    group.add_argument("--reach-head", type=Path, help="B601-DM static reach adaptation (simulation only)")
    args = parser.parse_args()
    path = args.checkpoint.resolve(strict=True)
    backend = Backend(path, args.reach_head)
    server_id = "ora" if args.reach_head is None else "sx-reach-" + digest(args.reach_head)
    await serve(backend, path, args.port, server_id, args.steering)


async def serve(backend, path, port, server_id, steering=None):
    checkpoint = digest(path / "model.safetensors")
    if steering is not None:
        from scripts.eval.sx_steering import Steering

        backend.steering = Steering(steering, checkpoint, "cuda")
        backend.engine.model.visual.merger.register_forward_hook(backend.steering)
        server_id = "sx-steer-" + backend.steering.digest
    cfg = backend.policy.model_cfg
    server = StreamingInferenceServer(
        backend,
        StreamingServerCfg(
            checkpoint_sha256=checkpoint,
            config_sha256=digest(path / "config.json"),
            camera_keys=CAMERAS,
            camera_shapes=((450, 600, 3),) * 3,
            state_dim=20,
            action_dim=20,
            action_space_id=EMBODIMENT,
            action_horizon=cfg.emitted_action_horizon,
            replan_stride=cfg.trained_replan_stride,
            action_start_offset_steps=cfg.trained_action_start_offset_steps,
            max_context_tokens=CONTEXT,
            port=port,
            server_id=server_id,
        ),
    )
    async with server.serve():
        print(f"SIM_READY {torch.cuda.get_device_name()} 127.0.0.1:{port}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
