"""Train one contact response model on all bodies, with no policy or task inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def footprint(x, radius, split):
    """Fit the 90th percentile of swept radius to size and embodiment, in centimetres."""
    fit = (radius > 0) & ~split
    if not fit.any() or not np.isfinite(radius).all():
        raise ValueError("invalid release measurements")
    features = x[:, [3, 4, 8, 9, 10]]
    rows = features[fit]
    target = torch.tensor(radius[fit] * 100, device=x.device)
    model = nn.Linear(5, 1, device=x.device)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(350):
        opt.zero_grad(set_to_none=True)
        residual = target - model(rows).squeeze(1)
        torch.maximum(0.90 * residual, -0.10 * residual).mean().backward()
        opt.step()
    with torch.no_grad():
        prediction = model(features).squeeze(1).cpu().numpy() / 100
        coeff = torch.cat([model.weight[0], model.bias]).cpu().numpy() / 100
    return coeff, prediction


def train(paths, output, seed=7181):
    labels = []
    identities = []
    hashes = []
    rows = []
    radii = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            labels.append(str(data["variant"]))
            identities.append(str(data["embodiment"]))
            rows.append(data["probe"])
            radii.append(data["radius"])
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    if len(set(labels)) != 3 or len(set(identities)) != 3:
        raise ValueError("need three distinct calibrated bodies")
    batch = np.concatenate(rows)
    if batch.shape[1] != 13 or not np.isfinite(batch).all():
        raise ValueError("invalid probe matrix")
    # Split by stock dimensions, never by adjacent samples. Keep size group 6 out of fitting.
    split = batch[:, 0] == 6
    bodies = np.repeat(np.arange(3), [len(r) for r in rows])
    inputs = np.column_stack((batch[:, 2:10], np.eye(3)[bodies])).astype(np.float32)
    mean = inputs[~split].mean(0)
    scale = inputs[~split].std(0).clip(min=1e-5)
    x = torch.tensor((inputs - mean) / scale, device="cuda")
    y = torch.tensor(batch[:, 10:], device="cuda")
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(11, 64), nn.Tanh(), nn.Linear(64, 48), nn.Tanh(), nn.Linear(48, 3)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.006)
    train_ids = torch.tensor(np.where(~split)[0], device="cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=0.0002)
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(100):
        model.train()
        order = train_ids[torch.randperm(len(train_ids), device="cuda")]
        for ids in order.split(512):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[ids]), y[ids])
            loss.backward()
            opt.step()
        schedule.step()
        if epoch in (0, 24, 49, 74, 99):
            print("epoch", epoch + 1, "loss", float(loss.detach()), flush=True)
    model.eval()
    with torch.no_grad():
        logits = model(x).cpu().numpy()
    prob = 1 / (1 + np.exp(-logits))
    radius = np.concatenate(radii)
    if radius.shape != (len(batch),) or not np.array_equal(radius > 0, batch[:, 10].astype(bool)):
        raise ValueError("expected a radius for each retained probe")
    coeff, extent = footprint(x, radius, split)
    report = dict(
        gpu=torch.cuda.get_device_name(),
        seed=seed,
        train=int((~split).sum()),
        validation=int(split.sum()),
        data=dict(zip(labels, hashes, strict=True)),
        dimensions=["hold", "contact", "table"],
        metrics={},
    )
    for i, name in enumerate(labels):
        keep = (bodies == i) & split
        target = batch[keep, 10:]
        prior = batch[(bodies == i) & ~split, 10:].mean(0)
        held = keep & (radius > 0)
        report["metrics"][name] = dict(
            radius_train=int(((bodies == i) & ~split & (radius > 0)).sum()),
            radius_validation=int(held.sum()),
            coverage=float(np.mean(radius[held] <= extent[held])),
            predicted_m=float(extent[held].mean()),
            observed_p90_m=float(np.quantile(radius[held], 0.90)),
            samples=int(keep.sum()),
            rate=target.mean(0).tolist(),
            brier=np.mean((prob[keep] - target) ** 2, axis=0).tolist(),
            prior_brier=np.mean((prior - target) ** 2, axis=0).tolist(),
        )
    # Export arrays only. The station uses NumPy and never loads a pickled module.
    arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    with output.open("xb") as stream:
        np.savez(
            stream, version=2, footprint=coeff, variants=labels, identities=identities, mean=mean, scale=scale, **arrays
        )
    report["sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("probes", type=Path, nargs=3)
    args = parser.parse_args()
    train(args.probes, args.output)
