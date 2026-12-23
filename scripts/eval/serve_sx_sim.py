"""Single-client BF16 Ora evaluation on a CUDA host without the x86 serving stacks.

Run from a source checkout with python -m scripts.eval.serve_sx_sim. Simulation
only. The Transformers fallback trades latency for portability, and supports
the fixed camera contract and observation turns used by the headless suite.
"""

import argparse
import asyncio
import hashlib
import random
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen3_5ForConditionalGeneration
from transformers.cache_utils import DynamicLayer

from ora.inference.checkpoint import policy_precision
from ora.inference.streaming import (
    StreamingInferenceServer,
    StreamingServerCfg,
)
from ora.playground.presets import SIM
from serving.sglang.serve import CAMERAS, EMBODIMENT, EngineSession, FastProtocolProcessor, Policy, SglangSession

CONTEXT = 8192
MAX_DECODE = 512


class TransformersEngine(EngineSession):
    """Use the same per-episode scheduler and masks as SGLang with a local HF cache."""

    async def open(self):
        self.cache = None
        self.rng = torch.Generator(device="cuda").manual_seed(self.seed)
        # FastProtocolProcessor uses the Python RNG for the repeat guard.
        random.seed(self.seed)

    async def close(self):
        self.cache = None

    async def generate(self, prepared, sampling_rule, *, force=None, guard=None):
        return await asyncio.to_thread(self._generate, prepared, sampling_rule, force, guard)

    @torch.inference_mode()
    def _generate(self, turn, rule, force, guard):
        ids = turn.input_ids[None].cuda()
        pos = turn.position_ids[:, None].cuda() + self.next_position
        media = dict(pixel_values=turn.pixel_values, image_grid_thw=turn.image_grid_thw.cuda())
        retained = self.resident_tokens
        if retained + ids.numel() + MAX_DECODE > CONTEXT:
            raise RuntimeError("context budget exhausted")
        output = []
        params = dict(
            self.custom_params, sampling=rule, guard=guard, force=force, __req__=SimpleNamespace(output_ids=output)
        )
        self.tokens["in"] += ids.numel()
        self.tokens["turn_in"] = ids.numel()
        for _ in range(MAX_DECODE):
            result = self.engine(
                input_ids=ids, position_ids=pos, past_key_values=self.cache, use_cache=True, logits_to_keep=1, **media
            )
            self.cache = result.past_key_values
            logits = self.processor(result.logits[:, -1].float(), [params])
            token = torch.multinomial(logits.softmax(-1), 1, generator=self.rng)
            value = token.item()
            if value == self.protocol.done_token_id:
                return "done", [value], False
            if value in (self.terminal_id, self.terminal_b_id):
                tokens = output[:-2]
                self.tokens["out"] += len(tokens)
                self.tokens["turn_out"] = len(tokens)
                if output[0] == self.protocol.think_token_id:
                    self.next_position = int(pos.max()) + 1
                    self.resident_tokens = self.cache.get_seq_length()
                    return "text", tokens + [self.protocol.stop_token_id], False
                if len(tokens) != self.n_slots:
                    raise RuntimeError("incomplete Ora action suffix")
                # Action turns update the recurrent state but leave no attention
                # history. Text turns keep both, as in Ora's streaming engines.
                for layer in self.cache.layers:
                    if isinstance(layer, DynamicLayer):
                        layer.crop(retained)
                if self.cache.get_seq_length() != retained:
                    raise RuntimeError("failed to evict action attention")
                return "action", tokens, value == self.terminal_b_id
            output.append(value)
            ids, pos, media = token, (pos.max() + 1).expand(3, 1, 1), {}
        raise RuntimeError("simulation decode limit reached")


class Episode(SglangSession):
    engine_session_cls = TransformersEngine

    async def infer_chat(self, chat):
        raise ValueError("this simulation evaluator accepts observation turns only")
        yield  # async generator contract


class Backend:
    supports_chat_attachments = False
    supports_decode_options_override = True
    action_temperature_max = 1.0
    default_sampling = SIM
    prevent_repeats = adaptive_action_temperature = force_opening_reasoning = True

    def __init__(self, checkpoint, head_path=None):
        self.head = None
        if head_path is not None:
            import numpy as np

            with np.load(head_path, allow_pickle=False) as head:
                self.head = dict(head)
            self.supports_decode_options_override = False
        if policy_precision(checkpoint) != "bf16":
            raise ValueError("supply the released Ora BF16 checkpoint")
        self.policy = Policy(checkpoint, max_input_tokens=CONTEXT)
        self.processor = FastProtocolProcessor()
        self.fsq = self
        self.session_cfg = SimpleNamespace(newline_token_id=self.policy.newline_token_id)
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
        return Episode(self, context)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18379)
    parser.add_argument("--reach-head", type=Path, help="B601-DM static reach adaptation (simulation only)")
    args = parser.parse_args()
    path = args.checkpoint.resolve(strict=True)
    backend = Backend(path, args.reach_head)
    server_id = "ora" if args.reach_head is None else "sx-reach-" + digest(args.reach_head)
    cfg = backend.policy.model_cfg
    server = StreamingInferenceServer(
        backend,
        StreamingServerCfg(
            checkpoint_sha256=digest(path / "model.safetensors"),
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
            port=args.port,
            server_id=server_id,
        ),
    )
    async with server.serve():
        print(f"SIM_READY {torch.cuda.get_device_name()} 127.0.0.1:{args.port}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
