"""Run arbitrary instructions with Ora's native streaming client in an SX MuJoCo cell."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from ora.playground.presets import PRESETS
from ora.playground.station_server import CAMERA_KEYS
from ora.playground.stations.sx_sim import MOUNTS, WORKSPACE, Station
from ora.robot.client import Observation, StreamingPolicyClient


def check_steering(server, weights):
    """Require explicit agreement before switching from YAM renders to native cameras."""
    if weights is None:
        if server.startswith("sx-steer-"):
            raise ValueError("steering server needs matching --steering weights")
        return None
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if server != "sx-steer-" + digest:
        raise ValueError("wrong steering server or weights")
    return digest


async def run(args, station, log):
    async with StreamingPolicyClient(args.model, robot_id=str(station.robot.id)) as policy:
        hello = policy.hello
        steering = check_steering(hello["session_id"], args.steering)
        native = steering is not None or args.native_views
        if hello["session_id"].startswith("sx-reach-") or not hello.get("decode_options_override"):
            raise ValueError("native evaluation requires the full policy server")
        if (
            tuple(hello["camera_keys"]) != CAMERA_KEYS
            or hello["action_space_id"] != "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
            or (hello["state_dim"], hello["action_dim"], hello["action_horizon"]) != (20, 20, 5)
        ):
            raise ValueError("expected Ora's ABC measured-anchor action space and camera order")
        print(
            json.dumps(
                dict(
                    variant=station.variant,
                    wrists="native" if native else "yam",
                    steering_sha256=steering,
                    depth_alignment=station.depth_alignment,
                    adapter_sha256=station.response.digest if station.response is not None else None,
                    overhead="native" if native else "yam_with_native_fallback",
                    embodiment_id=str(station.robot.id),
                    seed=args.seed,
                    scene_xml_sha256=hashlib.sha256(args.scene.read_bytes()).hexdigest() if args.scene else None,
                    prompt=args.prompt,
                    server=hello["session_id"],
                    checkpoint=hello["checkpoint_sha256"],
                )
            ),
            file=log,
            flush=True,
        )
        await policy.start(args.prompt, sampling=PRESETS["abc-sim"]["decode"], seed=args.seed)

        def capture():
            nonlocal images, anchor
            images, anchor = station.views(canonical=not native), station.capture_state()

        images, anchor = station.views(canonical=not native), station.capture_state()
        for index in range(args.chunks):
            # The only model inputs are the user instruction, RGB and measured grasp state.
            if index == 1 and args.chat:
                reply = await policy.chat(args.chat, observation=Observation(images, anchor), enable_thinking=False)
                print(json.dumps(dict(chat=args.chat, reply=reply)), file=log, flush=True)
            turn = await policy.act(images, anchor)
            if turn.actions is None:
                print(json.dumps(dict(termination="model_done", chunks=index)), file=log, flush=True)
                return
            # Capture the next turn at chunk start as in the ABC lockstep client.
            reference = anchor
            metrics = station.execute(
                turn.actions, reference, lambda: None, on_start=capture if index + 1 < args.chunks else None
            )
            print(
                json.dumps(
                    dict(
                        chunk=index,
                        anchor=reference.tolist(),
                        actions=turn.actions.tolist(),
                        state=station.state().tolist(),
                        text_turns=len(turn.reasoning),
                        overhead_fallbacks=None if native else station.reference.top_fallbacks,
                        metrics=metrics,
                    )
                ),
                file=log,
                flush=True,
            )
            print(index, station.state().reshape(2, 10)[:, [0, 1, 2, 9]].astype(float).round(4).tolist(), flush=True)
        print(json.dumps(dict(termination="chunk_budget", chunks=args.chunks)), file=log)


def add_view_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--native-views", action="store_true", help="Control with native RGB and no steering")
    group.add_argument("--steering", type=Path, help="Match server weights and transmit native RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=MOUNTS)
    parser.add_argument("--prompt", required=True)
    add_view_options(parser)
    parser.add_argument("--model", default="ws://127.0.0.1:18379")
    parser.add_argument("--scene", type=Path, help="Passive object MJCF in world metres, table at z=0.75")
    parser.add_argument(
        "--depth-alignment",
        action="store_true",
        help="Use initial overhead depth to center open approaches to compact stationary objects",
    )
    parser.add_argument(
        "--adapter", type=Path, help="Shared contact response NPZ. Reads initial depth, replaces geometric centering."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunks", type=int, default=30)
    parser.add_argument("--chat", help="Optional instruction or question after the first chunk")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.chunks < 1 or (args.chat and args.chunks < 2) or not args.prompt.strip():
        parser.error("supply a prompt and at least one chunk, or two with --chat")
    station = Station(
        args.variant, args.seed, WORKSPACE, scene=args.scene, depth_alignment=args.depth_alignment, adapter=args.adapter
    )
    try:
        with args.output.open("x") as log:
            asyncio.run(run(args, station, log))
    finally:
        station.close()


if __name__ == "__main__":
    main()
