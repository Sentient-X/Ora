"""Compare frozen Ora action distributions with a common assistant prefill, at matched poses."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from scripts.eval.sx_steer_fit import observation
from scripts.eval.sx_steering import Steering


def instruction(index):
    side = "left" if index % 2 == 0 else "right"
    color = "red" if side == "left" else "blue"
    return (
        f"Raise the {side} gripper.",
        f"Open the {side} gripper and move it away from the table.",
        f"Reach toward the {color} cylinder with the {side} hand.",
        f"Pick up the {color} cylinder using the {side} hand.",
    )[(index // 2) % 4]


@torch.inference_mode()
def logits(b, obs, prompt, condition=None, steering=None, body=None):
    p = b.policy
    # Use the same fixed, content-free assistant reply in all views. This removes
    # free-text sampling as a confound without comparing unrelated action prefixes.
    first = p.prepare_gpu(obs, prompt)
    second = p.prepare_gpu(obs, None)
    suffix = p.authored_suffix("I will follow the instruction.", 256)

    def forward(turn, ids, pos, cache, n):
        ctx = steering.activate(body, turn.image_grid_thw) if steering and turn else nullcontext()
        media = dict(pixel_values=turn.pixel_values, image_grid_thw=turn.image_grid_thw.cuda()) if turn else {}
        with ctx:
            return b.engine(
                input_ids=ids[None].cuda(),
                position_ids=pos[:, None].cuda(),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=n,
                **media,
            )

    def append(turn, extra, start):
        pos = turn.position_ids + start
        tail = torch.arange(len(extra))[None].expand(3, -1) + pos.max() + 1
        return torch.cat([turn.input_ids, turn.input_ids.new_tensor(extra)]), torch.cat([pos, tail], dim=1)

    ids, pos = append(first, suffix, 0)
    out = forward(first, ids, pos, None, 1)
    ids, pos = append(second, [] if condition is None else condition[:-1], int(pos.max()) + 1)
    out = forward(second, ids, pos, out.past_key_values, 1 if condition is None else len(condition))
    rows = []
    chosen = []
    for i, slot in enumerate(p.protocol.action_schedule):
        if condition is None and i:
            pos = (pos.max() + 1).expand(3, 1)
            out = forward(None, torch.tensor(chosen[-1:]), pos, out.past_key_values, 1)
        allowed = torch.tensor(slot, device="cuda")
        row = out.logits[0, 0 if condition is None else i, allowed].float()
        rows.append(row.log_softmax(-1))
        chosen.append(int(allowed[row.argmax()]))
    return torch.stack(rows), chosen


def summarize(reports):
    if not reports:
        raise ValueError("empty probe")
    totals = {}
    for body in sorted({r["variant"] for r in reports}) + ["all"]:
        group = [r for r in reports if body == "all" or r["variant"] == body]
        result = {"pairs": len(group)}
        for name in ("native", "steered"):
            kl = np.asarray([r[name]["kl"] for r in group])
            if kl.shape != (len(group), 5) or not np.isfinite(kl).all():
                raise ValueError("invalid action divergence")
            result[name] = dict(mean_kl=float(kl.mean()), top1=sum(r[name]["matched"] for r in group), slots=kl.size)
        baseline = result["native"]["mean_kl"]
        result["kl_reduction"] = 1 - result["steered"]["mean_kl"] / baseline if baseline > 0 else None
        result["closer"] = sum(int(sum(r["steered"]["kl"]) < sum(r["native"]["kl"])) for r in group)
        totals[body] = result
    return totals


def compare(b, root, output, checkpoint):
    steer = Steering(root / "steering.npz", checkpoint, "cuda")
    receipt = json.loads((root / "steering.json").read_text())
    if (receipt["sha256"], receipt["checkpoint"]) != (steer.digest, checkpoint):
        raise ValueError("wrong steering receipt")
    seeds, hashes = map(set, zip(*receipt["train"], strict=True))
    reports = []
    h = b.engine.model.visual.merger.register_forward_hook(steer)
    try:
        output.mkdir(exist_ok=True, parents=True)
        for path in sorted((root / "test").glob("[a-z]*.npz")):
            dest = output / path.with_suffix(".json").name
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as pair:
                if not pair["test"] or int(pair["seed"]) in seeds or digest in hashes:
                    raise ValueError("expected held-out data")
                body = str(pair["identity"])
                prompt = str(pair["prompt"]) if "prompt" in pair else instruction(int(pair["index"]))
                if dest.exists():
                    previous = json.loads(dest.read_text())
                    if (previous["checkpoint"], previous["steering"], previous["input_sha256"], previous["prompt"]) != (
                        checkpoint,
                        steer.digest,
                        digest,
                        prompt,
                    ):
                        raise ValueError("changed evaluation inputs")
                    reports.append(previous)
                    continue
                teacher, codes = logits(b, observation(pair, "teacher"), prompt)
                report = dict(
                    input_sha256=digest,
                    variant=str(pair["variant"]),
                    prompt=prompt,
                    checkpoint=checkpoint,
                    steering=steer.digest,
                    reference=codes,
                )
                for key, s in [("native", None), ("steered", steer)]:
                    logp, ids = logits(b, observation(pair, "native"), prompt, codes, s, body)
                    kl = (teacher.exp() * (teacher - logp)).sum(-1)
                    report[key] = dict(
                        kl=kl.tolist(), tokens=ids, matched=sum(x == y for x, y in zip(codes, ids, strict=True))
                    )
                pending = dest.with_suffix(".partial")
                pending.write_text(json.dumps(report, allow_nan=False))
                pending.replace(dest)
                reports.append(report)
                print(
                    path.name,
                    [(k, round(np.mean(report[k]["kl"]), 4), report[k]["matched"]) for k in ("native", "steered")],
                    flush=True,
                )
    finally:
        h.remove()
    summary = json.dumps(summarize(reports), indent=2, allow_nan=False)
    (output.parent / "metrics.json").write_text(summary)
    print(summary)


if __name__ == "__main__":
    from scripts.eval.serve_sx_sim import Backend, digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    path = args.checkpoint.resolve(strict=True)
    compare(Backend(path), args.root, args.root / "scores", digest(path / "model.safetensors"))
