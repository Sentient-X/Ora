"""Distill the matched YAM visual stream into an additive low-rank steering map."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ora.inference.streaming.backend import StreamingObservation
from ora.robot.protocol import decode_jpeg_rgb


def observation(pair, key):
    rgb = tuple(decode_jpeg_rgb(bytes(img), (450, 600, 3)) for img in pair[key])
    return StreamingObservation(0, 0, 2000.0, rgb, pair["state"])


@torch.inference_mode()
def capture(backend, directory, cache, test):
    cache.mkdir(exist_ok=True, parents=True)
    visual = backend.engine.model.visual
    files = sorted(directory.glob("[a-z]*.npz"))
    if not files:
        raise ValueError("empty image split")
    for i, file in enumerate(files):
        target = cache / file.name
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if target.exists():
            with np.load(target, allow_pickle=False) as existing:
                if str(existing["digest"]) != digest:
                    raise ValueError("changed pair")
            continue
        with np.load(file, allow_pickle=False) as pair:
            if bool(pair["test"]) != test:
                raise ValueError("wrong split")
            native, teacher = [backend.policy.prepare_gpu(observation(pair, k), None) for k in ("native", "teacher")]
            grid = native.image_grid_thw
            if not torch.equal(grid, teacher.image_grid_thw) or not torch.equal(native.input_ids, teacher.input_ids):
                raise ValueError("pair differs outside RGB")
            values = visual(
                torch.cat([native.pixel_values, teacher.pixel_values]),
                grid_thw=grid.repeat(2, 1).cuda(),
                return_dict=True,
            ).pooler_output
            values = values.reshape(2, 3, -1, values.shape[-1]).half().cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("nonfinite activation")
            with target.with_suffix(".partial").open("wb") as stream:
                np.savez(
                    stream,
                    values=values,
                    grid=grid.cpu().numpy(),
                    variant=pair["variant"],
                    identity=pair["identity"],
                    seed=pair["seed"],
                    test=test,
                    digest=digest,
                )
            target.with_suffix(".partial").replace(target)
        if i % 8 == 0 or i == len(files) - 1:
            print("captured", directory.name, i + 1, len(files), values.shape, flush=True)


def load_split(directory, test, device):
    cases = {}
    grid = None
    for path in sorted(directory.glob("[a-z]*.npz")):
        with np.load(path, allow_pickle=False) as f:
            if bool(f["test"]) != test:
                raise ValueError("data split mismatch")
            if grid is None:
                grid = f["grid"]
            if not np.array_equal(grid, f["grid"]):
                raise ValueError("grid changed")
            key = (str(f["variant"]), str(f["identity"]))
            cases.setdefault(key, []).append((int(f["seed"]), str(f["digest"]), f["values"]))
    if len(cases) != 3 or len({v[1] for v in cases}) != 3 or len({len(rows) for rows in cases.values()}) != 1:
        raise ValueError("expected balanced data from three distinct bodies")
    values = np.stack([[row[2] for row in cases[key]] for key in sorted(cases)])
    samples = [(seed, digest) for key in sorted(cases) for seed, digest, _ in cases[key]]
    if len(set(samples)) != len(samples):
        raise ValueError("duplicate pairs")
    return torch.as_tensor(values, device=device).float(), sorted(cases), grid, samples


def regress(x, delta, rank, ridge=0.05, shrink=0.5):
    """Reduced-rank ridge with a regularized intercept per body, camera and patch."""
    if x.ndim != 5 or x.shape != delta.shape or not 0 < rank <= x.shape[-1] or not 0 <= shrink <= 1 or ridge <= 0:
        raise ValueError("invalid visual regression")
    mx = x.mean(1)
    my = delta.mean(1)
    # Eliminate the intercept. The centering transform is the square root
    # of I - shrink * P, with P the within-position averaging projection.
    factor = 1 - (1 - shrink) ** 0.5
    a = (x - factor * mx[:, None]).flatten(0, -2)
    d = (delta - factor * my[:, None]).flatten(0, -2)
    gram = a.T @ a
    penalty = ridge * gram.diagonal().mean()
    gram.diagonal().add_(penalty)
    lower = torch.linalg.cholesky(gram)
    target = torch.linalg.solve_triangular(lower, a.T @ d, upper=False)
    _, _, v = torch.pca_lowrank(target, q=min(rank + 24, target.shape[-1]), center=False, niter=3)
    up = v[:, :rank].T.contiguous()
    down = torch.linalg.solve_triangular(lower.T, target @ up.T, upper=True)
    bias = shrink * (my @ up.T - mx @ down)
    return down, up, bias


@torch.inference_mode()
def train(root, rank, checkpoint):
    data, keys, grid, training = load_split(root / "act", False, "cuda")
    validation, other, g, tests = load_split(root / "held", True, "cuda")
    if (
        keys != other
        or not np.array_equal(grid, g)
        or any(set(a) & set(b) for a, b in zip(zip(*training), zip(*tests), strict=True))
    ):
        raise ValueError("invalid test set")
    x, y = data.unbind(2)
    torch.manual_seed(91237)
    down, up, bias = regress(x, y - x, rank)
    path = root / "steering.npz"
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            version=1,
            checkpoint=checkpoint,
            variants=[v for v, _ in keys],
            identities=[i for _, i in keys],
            grid=grid,
            down=down.cpu().numpy(),
            up=up.cpu().numpy(),
            bias=bias.cpu().numpy(),
        )
    print("saved", path, down.shape, bias.shape, flush=True)
    metrics = dict(
        checkpoint=checkpoint, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rank=rank, train=training, views={}
    )
    data = validation
    metrics["test"] = tests
    x, y = data.unbind(2)
    raw = (y - x).square()
    for j, (variant, _) in enumerate(keys):
        metrics["views"][variant] = {}
        for name, intercept in [("matched", bias[j]), ("wrong_body", bias[(j + 1) % 3])]:
            corrected = x[j] + (x[j] @ down + intercept) @ up
            error = (y[j] - corrected.bfloat16().float()).square()
            reduction = 1 - error.mean((0, 2, 3)) / raw[j].mean((0, 2, 3))
            total = float(1 - error.mean() / raw[j].mean())
            metrics["views"][variant][name] = dict(mse_reduction=total, cameras=reduction.tolist())
        print(variant, metrics["views"][variant], flush=True)
    path.with_suffix(".json").write_text(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    from scripts.eval.serve_sx_sim import Backend, digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=48)
    args = parser.parse_args()
    path = args.checkpoint.resolve(strict=True)
    signature = digest(path / "model.safetensors")
    root = args.root
    binding = root / "capture.json"
    inputs = {
        str(p.relative_to(root)): digest(p) for folder in ("fit", "test") for p in (root / folder).glob("[a-z]*.npz")
    }
    expected = dict(checkpoint=signature, inputs=inputs)
    if binding.exists():
        if json.loads(binding.read_text()) != expected:
            raise ValueError("changed inputs or checkpoint")
    else:
        if any((root / name).exists() for name in ("act", "held")):
            raise ValueError("unbound cache")
        binding.write_text(json.dumps(expected, sort_keys=True))
    backend = Backend(path)
    capture(backend, root / "fit", root / "act", False)
    capture(backend, root / "test", root / "held", True)
    train(root, args.rank, signature)
