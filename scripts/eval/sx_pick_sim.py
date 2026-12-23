"""Generate B601-DM demonstrations, capture unseen views and execute predicted paths."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ora.playground.stations import sx_pick
from ora.playground.stations.sx_sim import Station

VARIANT = "bimanual-b601-dm"


def teacher(s):
    """Privileged demonstration targets, used only during training."""
    a = s.data.body("block").xpos[:2]
    b = s.goal[:2]
    previous = np.r_[s.state()[:3], 0.0]
    path = []
    for ticks, point, z, grip in [
        (20, a, 0.871, 0.32),
        (25, a, 0.761, 0.32),
        (10, a, 0.761, 0.32),
        (10, a, 0.761, 0.96),
        (10, a, 0.761, 0.96),
        (25, a, 0.871, 0.96),
        (35, b, 0.871, 0.96),
        (25, b, 0.765, 0.96),
        (10, b, 0.765, 0.96),
        (10, b, 0.765, 0.32),
        (10, b, 0.765, 0.32),
        (25, b, 0.88, 0.32),
        (15, b, 0.88, 0.32),
    ]:
        dest = np.r_[point, z, grip]
        t = np.linspace(0, 1, ticks + 1)[1:, None]
        path.append(previous + (dest - previous) * t * t * (3 - 2 * t))
        previous = dest
    return np.vstack(path).astype(np.float32).reshape(-1, 5, 4)


def actions(path, anchor):
    chunk = np.tile(np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0] * 2, np.float32), (5, 1))
    chunk[:, :3] = path[:, :3] - anchor[:3]
    chunk[:, 9] = path[:, 3]
    return chunk


def collect(s, seeds, output, demos):
    from ora.playground.presets import JPEG_QUALITY
    from ora.robot.protocol import encode_jpeg_rgb

    images, states, paths = [], [], []
    for i, seed in enumerate(seeds):
        s.reset(seed)
        obs = s.capture()
        images.append([encode_jpeg_rgb(v, JPEG_QUALITY) for v in obs["images"]])
        states.append(obs["state"])
        if demos:
            path = teacher(s)
            for rows in path:
                a = s.capture_state()
                s.execute(actions(rows, a), a, lambda: None)
            if not s.metrics()["success"]:
                raise RuntimeError(f"demo {seed} failed: {s.metrics()}")
            paths.append(path)
        if i % 20 == 0:
            print(i, len(seeds), flush=True)
    np.savez_compressed(
        output,
        images=images,
        states=states,
        prompt=s.prompt,
        embodiment_id=str(s.robot.id),
        **(dict(paths=paths) if demos else {}),
    )


def execute(s, path, log):
    for rows in path:
        anchor = s.capture_state()
        chunk = actions(rows, anchor)
        metrics = s.execute(chunk, anchor, lambda: None)
        record = dict(
            actions=chunk.tolist(),
            anchor=anchor.tolist(),
            metrics=metrics,
            left=s.data.site("left").xpos.tolist(),
            block=s.data.body("block").xpos.tolist(),
            goal=s.goal.tolist(),
        )
        print(json.dumps(record), file=log)


def evaluate(s, seeds, views, predictions, output, shuffle):
    from ora.playground.presets import JPEG_QUALITY
    from ora.robot.protocol import encode_jpeg_rgb
    from scripts.eval.sx_pick_policy import digest, read

    data = read(views)
    result = read(predictions)
    if "paths" in data or result["source_sha256"] != digest(views):
        raise ValueError("expected predictions from the matching evaluation views")
    if str(result["embodiment_id"]) != str(s.robot.id) or str(result["prompt"]) != s.prompt:
        raise ValueError("incompatible embodiment or prompt")
    paths = result["paths"]
    if shuffle:
        paths = np.roll(paths, 1, axis=0)
    trials = output / sx_pick.TASK
    trials.mkdir(parents=True, exist_ok=False)
    successes = 0
    errors = []
    for seed, images, state, path in zip(seeds, data["images"], data["states"], paths, strict=True):
        s.reset(seed)
        obs = s.capture()
        if not np.array_equal(obs["state"], state) or any(
            encode_jpeg_rgb(v, JPEG_QUALITY) != bytes(img) for v, img in zip(obs["images"], images, strict=True)
        ):
            raise ValueError(f"observation mismatch at seed {seed}")
        start = time.monotonic()
        with (output / f"{seed}.jsonl").open("x") as log:
            execute(s, path, log)
        metrics = s.metrics()
        trial = dict(
            task=s.task,
            prompt=s.prompt,
            seed=seed,
            status="complete",
            success=metrics["success"],
            chunks=len(path),
            metrics=metrics,
            elapsed_seconds=time.monotonic() - start,
            head_sha256=str(result["head_sha256"]),
            source_sha256=str(result["source_sha256"]),
            shuffled=shuffle,
        )
        (trials / f"seed-{seed:03}.json").write_text(json.dumps(trial, indent=2) + "\n")
        successes += trial["success"]
        errors.append(metrics["distance_m"] * 1000)
        if not trial["success"]:
            print(seed, metrics, flush=True)
    print(f"{successes}/{len(seeds)} mean {np.mean(errors):.2f} mm worst {np.max(errors):.2f} mm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("demos", "views", "evaluate"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--views", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument(
        "--shuffle", action="store_true", help="Negative control using predictions for the previous scene"
    )
    args = parser.parse_args()
    if args.count < 1 or args.first < 0:
        parser.error("use a nonnegative first seed and a positive sample count")
    if args.shuffle and (args.mode != "evaluate" or args.count < 2):
        parser.error("shuffling requires at least two evaluation scenes")
    seeds = range(args.first, args.first + args.count)
    s = Station(VARIANT, args.first, sx_pick.TASK)
    try:
        if args.mode == "evaluate":
            if not args.views or not args.predictions:
                parser.error("evaluation requires --views and --predictions")
            evaluate(s, seeds, args.views, args.predictions, args.output, args.shuffle)
        else:
            collect(s, seeds, args.output, args.mode == "demos")
    finally:
        s.close()


if __name__ == "__main__":
    main()
