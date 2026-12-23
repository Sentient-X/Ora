"""Collect matched native/YAM RGB views for unsupervised visual alignment."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from sx_geometry import Pose6D

from ora.playground.stations.sx_sim import MOUNTS, SIDES, WORKSPACE, Station
from ora.robot.protocol import encode_jpeg_rgb


def scene(rng, test):
    bodies = []
    for side, sign, color in zip(SIDES, (1, -1), (".88 .08 .1", ".04 .2 .96"), strict=True):
        x, y = rng.uniform(0.395, 0.49), sign * rng.uniform(0.23, 0.34)
        w, h = rng.uniform(0.017, 0.026), rng.uniform(0.024, 0.034)
        if test:
            shape = f'type="cylinder" size="{w} {h}"'
        else:
            shape = f'type="box" size="{w} {w} {h}"'
        bodies.append(
            f'<body name="{side}" pos="{x} {y} {0.75 + h}"><freejoint/><geom {shape} rgba="{color} 1"/></body>'
        )
    return "<mujoco><worldbody>" + "".join(bodies) + "</worldbody></mujoco>"


def pose(sim, rng, index):
    sim.reset(0)
    q = sim.layout.home.copy()
    sim.transfer.plan.qpos[:] = sim.data.qpos
    for i, side in enumerate(SIDES):
        if i != index % 2 and index % 3:
            continue
        center = sim.data.body("scene/" + side).xpos
        xyz = center + rng.uniform([-0.036, -0.038, 0.016], [0.036, 0.038, 0.255])
        rot = Rotation.from_euler(
            "yxz", [rng.uniform(-0.26, 0.26), np.pi + rng.uniform(0.05, 0.9), rng.uniform(-0.5, 0.5) - np.pi / 2]
        ).as_matrix()
        goal = Pose6D(xyz, rot).to_pose()
        arm, jaw = sim.layout.arms[i], sim.layout.jaws[i]
        for _ in range(6):
            sol = sim.transfer._solve(i, goal)
            sim.transfer.plan.qpos[sim.layout.qpos[arm]] = sol.q
            if sol.position_error < 0.002 and sol.orientation_error < 0.035:
                break
        else:
            return False
        q[arm] = sol.q
        q[jaw] = sim.layout.fingers(jaw, rng.uniform(0, 1))
    for name, value in sim.tree.coordinates(dict(zip(sim.robot.joint_names, q.ravel(), strict=True))).items():
        sim.data.joint(name).qpos[0] = value
    mj.mj_forward(sim.model, sim.data)
    return True


def collect(root, variant, count, seed, test):
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "pair.xml"
        for n in range(count):
            path.write_text(scene(rng, test))
            sim = Station(variant, seed, WORKSPACE, scene=path)
            try:
                for _ in range(50):
                    if not pose(sim, rng, n):
                        continue
                    native = sim.views()
                    for _ in range(6):
                        teacher = sim.views(canonical=True)
                        if not sim.reference.top_fallbacks:
                            break
                        sim.reference.top_fallbacks = 0
                    else:
                        continue
                    with (root / f"{variant}-{n:04d}.npz").open("xb") as stream:
                        np.savez(
                            stream,
                            variant=variant,
                            identity=str(sim.robot.id),
                            state=sim.state(),
                            seed=seed,
                            index=n,
                            test=test,
                            native=[encode_jpeg_rgb(a) for a in native],
                            teacher=[encode_jpeg_rgb(a) for a in teacher],
                        )
                    print(variant, n, flush=True)
                    break
                else:
                    raise RuntimeError("no common workspace pose")
            finally:
                sim.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--variant", choices=MOUNTS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    collect(a.directory, a.variant, a.count, a.seed, a.test)
