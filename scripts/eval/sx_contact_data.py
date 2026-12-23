"""Identify native hand contact response with isolated randomized MuJoCo probes."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from sx_geometry import Pose6D

from ora.playground.stations.sx_body import MOUNTS, SIDES
from ora.playground.stations.sx_sim import TABLE_Z, WORKSPACE, Station
from scripts.eval.sx_audit import _FINGERS

# Calibration stock only. Each pair is (width, height) in millimetres.
GAUGES = ((32, 44), (38, 66), (44, 54), (50, 70), (54, 46), (36, 56), (46, 62))


def release_radius(sim, side, jaw, width, height):
    """Maximum horizontal distance from the release axis to any stock vertex."""
    d = sim.data
    origin = d.site(side).xpos[:2].copy()
    stock = d.body("scene/gauge")
    vertices = np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1
    vertices = vertices * np.array([width, width, height]) / 2
    peak = 0.0
    d.ctrl[jaw] = sim.layout.opened[jaw]
    for _ in range(18):
        mj.mj_step(sim.model, d, nstep=10)
        points = vertices @ stock.xmat.reshape(3, 3)[:2].T + stock.xpos[:2]
        peak = max(peak, float(np.max(np.linalg.norm(points - origin, axis=1))))
    return peak


def probe(sim, rng, side, width, height):
    """A single blind squeeze, followed by a short upward load. No Ora data."""
    model, data, layout = sim.model, sim.data, sim.layout
    i = SIDES.index(side)
    sim.reset(0)
    arm, jaw = layout.arms[i], layout.jaws[i]
    yaw = rng.uniform(-0.44, 0.44)
    rot = Rotation.from_euler(
        "yxz", [rng.uniform(-0.34, 0.34), np.pi + rng.uniform(-0.09, 0.94), yaw - np.pi / 2]
    ).as_matrix()
    center = np.array([rng.uniform(0.40, 0.51), (1 - 2 * i) * rng.uniform(0.225, 0.36), TABLE_Z + height / 2])
    offset = rng.uniform([-0.016, -0.034, -0.012], [0.016, 0.034, 0.036])
    if rng.random() < 0.46:
        offset[:2] *= 0.3
    position = center + Rotation.from_euler("z", yaw - np.pi / 2).apply(offset)
    sim.transfer.plan.qpos[:] = data.qpos
    solutions = []
    for dz in (0.0, 0.075):
        goal = Pose6D(position + [0, 0, dz], rot).to_pose()
        for _ in range(5):
            sol = sim.transfer._solve(i, goal)
            sim.transfer.plan.qpos[layout.qpos[arm]] = sol.q
            if sol.position_error < 0.001 and sol.orientation_error < 0.045:
                break
        else:
            return None
        solutions.append(sol.q)
    a, b = solutions
    if np.max(np.abs(b - a)) > 0.7:
        return None
    data.qpos[layout.qpos[arm]] = data.ctrl[arm] = a
    q = data.joint("scene/stock").qpos
    q[:3] = center
    angle = yaw + rng.uniform(-0.24, 0.24)
    q[3:] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
    mj.mj_forward(model, data)
    site = data.site(side)
    measured = site.xpos.copy()
    frame = site.xmat.copy().reshape(3, 3)
    grip = rng.uniform(0.48, 1.0) if rng.random() < 0.75 else 1.0
    # A local description, invariant to side, yaw and absolute placement.
    transverse = frame[:2, 0].copy()
    transverse /= np.linalg.norm(transverse)
    basis = np.array([transverse, [transverse[1], -transverse[0]]])
    xy = basis @ (measured[:2] - center[:2])
    features = [*xy, measured[2] - TABLE_Z, width, height, *frame[2, :2], grip]
    block = data.body("scene/gauge")
    fingers = {model.body(side + name).id for name in _FINGERS[sim.variant]}
    held = 0
    touched = False
    strike = False
    for tick in range(36):
        ramp = np.clip((tick - 10) / 18, 0.0, 1.0)
        data.ctrl[arm] = a + (b - a) * (ramp * ramp * (3 - 2 * ramp))
        data.ctrl[jaw] = layout.fingers(jaw, grip * min(1.0, (tick + 1) / 9))
        mj.mj_step(model, data, nstep=10)
        contacts = set()
        for c in data.contact:
            if c.efc_address < 0:
                continue
            if sim.table_id in c.geom and sim.robot_collision[c.geom].any():
                strike = True
            pair = set(model.geom_bodyid[c.geom])
            if block.id in pair:
                contacts.update(pair & fingers)
        touched |= bool(contacts)
        if tick >= 28 and fingers <= contacts and block.xpos[2] - center[2] > 0.05:
            held += 1
    retained = held == 8 and not strike
    radius = release_radius(sim, side, jaw, width, height) if retained else 0.0
    return features, [float(retained), float(touched), float(strike)], radius


def collect(path, variant, count, seed):
    rng = np.random.default_rng(seed)
    samples = []
    radii = []
    with TemporaryDirectory() as tmp:
        scene = Path(tmp) / "stock.xml"
        for group, (w, h) in enumerate(GAUGES):
            scene.write_text(f"""<mujoco><worldbody><body name="gauge" pos=".45 .32 .80">
            <freejoint name="stock"/><geom type="box" size="{w / 2000} {w / 2000} {h / 2000}" mass=".05"
            friction="1.2 .003 .0001" condim="4" solref=".005 1" priority="1"/>
            </body></worldbody></mujoco>""")
            sim = Station(variant, seed, WORKSPACE, scene=scene)
            try:
                n = 0
                for _ in range(count * 4):
                    side = SIDES[n % 2]
                    row = probe(sim, rng, side, w / 1000, h / 1000)
                    if row is None:
                        continue
                    samples.append([group, n % 2, *row[0], *row[1]])
                    radii.append(row[2])
                    n += 1
                    if n == count:
                        break
                if n < count:
                    raise RuntimeError(f"insufficient poses for {variant} {w}x{h}")
                print(
                    variant, group, len(samples), np.mean(np.array(samples)[-count:, -3:], axis=0).round(3), flush=True
                )
            finally:
                sim.close()
    with path.open("xb") as stream:
        np.savez(
            stream,
            radius=np.asarray(radii, dtype=np.float32),
            probe=np.array(samples, dtype=np.float32),
            seed=seed,
            variant=variant,
            embodiment=str(sim.robot.id),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--variant", required=True, choices=MOUNTS)
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--seed", required=True, type=int)
    args = p.parse_args()
    collect(args.output, args.variant, args.count, args.seed)
