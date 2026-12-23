"""Fit a static-scene action head to frozen Ora features for B601-DM simulation."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ora.inference.streaming.backend import StreamingObservation
from ora.robot.protocol import decode_jpeg_rgb


@torch.inference_mode()
def features(backend, observation, prompt):
    """Pool the final multimodal transformer layer separately by camera."""
    policy = backend.policy
    turn = policy.prepare_gpu(observation, prompt)
    hidden = backend.engine.model(
        input_ids=turn.input_ids[None].cuda(),
        position_ids=turn.position_ids[:, None].cuda(),
        pixel_values=turn.pixel_values,
        image_grid_thw=turn.image_grid_thw.cuda(),
        use_cache=True,
    ).last_hidden_state[0]
    images = hidden[(turn.input_ids == policy.image_token_id).cuda()].float()
    return images.reshape(3, -1, hidden.shape[-1]).mean(1).flatten().cpu().numpy()


def regress(features, states, actions):
    """Within-trajectory variation identifies feedback independently of the image."""
    xyz = states[:, :, :3].astype(np.float64)
    targets = actions[:, :, :, :3].astype(np.float64).reshape(*xyz.shape[:2], 15)

    def centered(rows):
        return (rows - rows.mean(1, keepdims=True)).reshape(-1, rows.shape[-1])

    feedback = np.linalg.lstsq(centered(xyz), centered(targets), rcond=None)[0]
    residual = (targets - xyz @ feedback).mean(1)
    bias = residual.mean(0)
    mean = features.mean(0)
    x = (features - mean).astype(np.float64)
    kernel = x @ x.T
    penalty = 0.01 * kernel.diagonal().mean()
    weights = x.T @ np.linalg.solve(kernel + penalty * np.eye(len(x)), residual - bias)
    return dict(
        mean=mean,
        weights=weights.astype(np.float32),
        feedback=feedback.astype(np.float32),
        bias=bias.astype(np.float32),
    )


def fit(backend, demos: Path, output: Path):
    with np.load(demos, allow_pickle=False) as data:
        prompt = str(data["prompt"])
        states, actions, images = data["states"], data["actions"], data["images"]
        feats = []
        for i, row in enumerate(images):
            rgb = tuple(decode_jpeg_rgb(bytes(img), (450, 600, 3)) for img in row)
            observation = StreamingObservation(0, 0, 2000.0, rgb, states[i, 0])
            feats.append(features(backend, observation, prompt))
            if i % 10 == 0:
                print(f"{i + 1}/{len(images)}", flush=True)
        head = regress(np.stack(feats), states, actions)
        np.savez_compressed(output, **head, prompt=prompt, embodiment_id=data["embodiment_id"])
        print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    from scripts.eval.serve_sx_sim import Backend

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fit(Backend(args.checkpoint.resolve()), args.demos, args.output)


class ReachSession:
    """One frozen scene embedding and a fresh proprioceptive input for each chunk."""

    def __init__(self, backend, context):
        self.backend = backend
        head = backend.head
        if context.robot_id != str(head["embodiment_id"]) or context.prompt != str(head["prompt"]):
            raise ValueError("reach head requires its training embodiment and prompt")
        self.context = context
        self.visual = None

    def _plan(self, observation):
        from ora.models.base_adapter import FMVLAAdapter

        policy = self.backend.policy
        head = self.backend.head
        if self.visual is None:
            x = features(self.backend, observation, self.context.prompt)
            self.visual = (x - head["mean"]) @ head["weights"] + head["bias"]
        xyz = (self.visual + observation.state[:3] @ head["feedback"]).reshape(5, 3)
        chunk = np.tile(np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0] * 2, np.float32), (5, 1))
        chunk[:, :3] = xyz
        normalized = FMVLAAdapter._normalize(chunk, policy.model_cfg.action_norm_type, policy.norm_stats.action)
        ids = policy.adapter._action_tokenizer.encode(normalized)
        ids = tuple(i + policy.adapter._base_tokenizer_len for i in ids)
        return ids, policy.decode(ids)

    async def infer(self, observation):
        import asyncio
        import time

        from ora.inference.streaming.backend import BackendActionResult, BackendDebugEvent, BackendRouteEvent, Route

        start = time.perf_counter()
        ids, actions = await asyncio.to_thread(self._plan, observation)
        ms = 1000 * (time.perf_counter() - start)
        yield BackendRouteEvent(Route.ACTION, ids[0])
        yield BackendActionResult(ids, actions, {"total_ms": ms})
        if self.context.debug_fields:
            yield BackendDebugEvent(fields={"server.turn_ms": ms, "server.action_tokens": len(ids)})

    async def infer_chat(self, chat):
        raise ValueError("the static reach head does not serve chat")
        yield

    async def reset(self):
        self.visual = None

    async def close(self):
        self.visual = None
