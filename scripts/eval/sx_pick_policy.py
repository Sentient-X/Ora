"""Fit and apply a continuous B601-DM trajectory head on frozen Ora features."""

import argparse
import hashlib
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def embed(backend, source, output):
    from ora.inference.streaming.backend import StreamingObservation
    from ora.robot.protocol import decode_jpeg_rgb
    from scripts.eval.sx_reach import features

    with np.load(source, allow_pickle=False) as data:
        prompt = str(data["prompt"])
        images, states = data["images"], data["states"]
        rows = []
        for i, (row, state) in enumerate(zip(images, states, strict=True)):
            views = tuple(decode_jpeg_rgb(bytes(view), (450, 600, 3)) for view in row)
            observation = StreamingObservation(0, 0, 2000.0, views, state)
            rows.append(features(backend, observation, prompt))
            if i % 20 == 0:
                print(f"{i + 1}/{len(images)}", flush=True)
        np.savez_compressed(
            output, features=rows, prompt=prompt, embodiment_id=data["embodiment_id"], source_sha256=digest(source)
        )


def fit(x, paths):
    """Learn a low-rank temporal basis and predict its coefficients by dual ridge regression."""
    x = x.astype(np.float64)
    mean = x.mean(0)
    x -= mean
    y = paths.reshape(len(x), -1).astype(np.float64)
    bias = y.mean(0)
    u, s, vt = np.linalg.svd(y - bias, full_matrices=False)
    keep = s > 1e-5 * s[0]
    kernel = x @ x.T
    penalty = 0.01 * kernel.diagonal().mean()
    weights = x.T @ np.linalg.solve(kernel + penalty * np.eye(len(x)), u[:, keep] * s[keep])
    return dict(mean=mean, weights=weights, basis=vt[keep], bias=bias)


def predict(head, x):
    y = ((x - head["mean"]) @ head["weights"]) @ head["basis"] + head["bias"]
    return y.astype(np.float32).reshape(len(x), -1, 5, 4)


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def run(backend, argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["embed", "fit", "predict"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--demos", type=Path)
    parser.add_argument("--head", type=Path)
    args = parser.parse_args(argv)
    if args.command == "fit" and not args.demos:
        parser.error("fit requires --demos")
    if args.command == "predict" and not args.head:
        parser.error("predict requires --head")
    if args.command == "embed":
        if backend is None:
            if not args.checkpoint:
                parser.error("embed requires --checkpoint")
            from scripts.eval.serve_sx_sim import Backend

            backend = Backend(args.checkpoint.resolve())
        embed(backend, args.source, args.output)
        return
    data = read(args.source)
    identity = {key: data[key] for key in ("embodiment_id", "prompt")}
    if args.command == "fit":
        if data["source_sha256"] != digest(args.demos):
            raise ValueError("demonstration archive does not match features")
        head = fit(data["features"], read(args.demos)["paths"])
        np.savez_compressed(args.output, **identity, **head, training_sha256=data["source_sha256"])
    else:
        head = read(args.head)
        if any(head[key] != value for key, value in identity.items()):
            raise ValueError("incompatible prompt or embodiment")
        paths = predict(head, data["features"])
        np.savez_compressed(
            args.output, **identity, paths=paths, head_sha256=digest(args.head), source_sha256=data["source_sha256"]
        )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    run(None, None)
