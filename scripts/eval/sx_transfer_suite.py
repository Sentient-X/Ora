"""Generate, run and independently replay a locked cross-body evaluation."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ora.playground.stations.sx_sim import MOUNTS, WORKSPACE, Station
from scripts.eval.sx_audit import audit
from scripts.eval.sx_native import run

CHECKPOINT = "0e2b03e6a19cdfa0ba7eb0df8831ab181622934b37a345f7688bdf3a9bad6884"
# Both sides for each instruction. Each object appears twice in different roles.
CASES = (
    ("touch", "can", "right"),
    ("lift", "prism", "left"),
    ("carry", "carton", "right"),
    ("touch", "carton", "left"),
    ("lift", "can", "right"),
    ("carry", "prism", "left"),
)
PROMPTS = {
    "touch": ("Gently touch the {color} object with your {side} fingertips without moving it.", 18),
    "lift": ("Lift the {color} object with your {side} gripper. Keep holding it in the air. Do not let go.", 26),
    "carry": ("Pick up the {color} object with your {side} hand and move it directly above the green circle.", 34),
}
COLORS = {"carton": ("red", ".94 .04 .03"), "prism": ("blue", ".03 .22 .96"), "can": ("orange", ".99 .3 .01")}


def case(seed, task, shape, side):
    rng = np.random.default_rng(seed)
    sign = 1 if side == "left" else -1
    x, y = rng.uniform(0.40, 0.51), sign * rng.uniform(0.24, 0.36)
    z = rng.uniform(0.026, 0.032)
    r = rng.uniform(0.019, 0.022)
    yaw = rng.uniform(-0.35, 0.35)
    color, rgb = COLORS[shape]
    asset = ""
    if shape == "carton":
        parts = [
            ("box", f"{r} {r} {z - 0.003}", -0.003, 0.9),
            ("box", f"{0.75 * r} {0.95 * r} .003", z - 0.003, 0.1),
        ]
    elif shape == "can":
        parts = [
            ("cylinder", f"{r} {z - 0.003}", -0.003, 0.9),
            ("cylinder", f"{r + 0.0025} .003", z - 0.003, 0.1),
        ]
    else:
        verts = " ".join(f"{r * np.cos(a)} {r * np.sin(a)} {h}" for a in np.arange(6) * np.pi / 3 for h in (-z, z))
        asset = f'<asset><mesh name="hexagon" vertex="{verts}"/></asset>'
        parts = [("mesh", "", 0, 1)]
    mass = rng.uniform(0.04, 0.06)
    geoms = []
    for kind, size, offset, fraction in parts:
        field = f'size="{size}"' if size else 'mesh="hexagon"'
        geoms.append(
            f'<geom type="{kind}" {field} pos="0 0 {offset}" rgba="{rgb} 1" mass="{mass * fraction}" condim="4" '
            'friction="1.2 .003 .0001" solref=".005 1" priority="1"/>'
        )
    goal = ""
    if task == "carry":
        goal = f'<site name="goal" type="cylinder" pos="{x + 0.04} {y - sign * 0.15} .7502" '
        goal += 'size=".065 .0002" rgba=".02 .82 .1 1"/>'
    xml = f"""<mujoco><compiler angle="radian"/>{asset}<worldbody>
    <body name="item" pos="{x} {y} {0.75 + z}" euler="0 0 {yaw}">
      <freejoint/>{"".join(geoms)}
    </body>
    <body name="other" pos="{x + 0.02} {-y} .771"><freejoint/>
      <geom type="box" size=".034 .021 .021" rgba="1 .84 .01 1" mass=".05"/>
    </body>{goal}
    </worldbody></mujoco>"""
    template, chunks = PROMPTS[task]
    return dict(
        seed=seed,
        task=task,
        shape=shape,
        side=side,
        prompt=template.format(side=side, color=color),
        chunks=chunks,
        xml=xml,
    )


def evaluate(trial, report):
    s, trace = report["summary"], report["trace"]
    side = trial["side"]
    if (s["seed"], s["prompt"]) != (trial["seed"], trial["prompt"]) or s["chunks"] > trial["chunks"]:
        raise ValueError("run disagrees with case")
    if s["termination"] == "chunk_budget" and s["chunks"] != trial["chunks"]:
        raise ValueError("incomplete horizon")
    touch = side in s["finger_touch"]
    raised = [t for t in trace if side in t["held"] and t["lift_m"] > 0.05 and not t["supported"]]
    if trial["task"] == "touch":
        passed = touch and s["motion_m"] <= 0.03
    elif trial["task"] == "lift":
        passed = s["end_hold_s"][side] >= 0.5 - 1e-8
    elif trial["task"] == "carry":
        passed = any(t["goal_xy_m"] <= 0.065 for t in raised)
    else:
        raise ValueError("unknown instruction")
    return dict(
        **s,
        task=trial["task"],
        side=side,
        shape=trial["shape"],
        touch=touch,
        success=bool(passed and not s["table_hit"] and s["other_motion_m"] < 0.01),
    )


def locked(path, content):
    if not path.exists():
        with path.open("x") as stream:
            stream.write(content)
    if path.read_text() != content:
        raise ValueError(f"changed inputs in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, required=True, help="first of six consecutive scene and policy seeds")
    parser.add_argument("--model", default="ws://127.0.0.1:18379")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    root = args.directory
    root.mkdir(exist_ok=True, parents=True)
    trials = [case(args.seed + i, *spec) for i, spec in enumerate(CASES)]
    modules = [
        Path(__file__),
        *[Path(__file__).with_name(f"sx_{n}.py") for n in ("native", "audit")],
        *[
            Path(__file__).parents[2] / "ora/playground/stations" / f"sx_{n}.py"
            for n in ("sim", "body", "clearance", "wrist")
        ],
    ]
    manifest = dict(
        checkpoint=CHECKPOINT,
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in modules},
        variants=list(MOUNTS),
        trials=trials,
    )
    locked(root / "manifest.json", json.dumps(manifest, indent=2))
    results = []
    for trial in trials:
        scene = root / f"{trial['seed']}.xml"
        locked(scene, trial["xml"])
        for variant in MOUNTS:
            stem = root / f"{trial['seed']}-{variant}"
            log = stem.with_suffix(".jsonl")
            if not log.exists() and not args.replay:
                sim = Station(variant, trial["seed"], WORKSPACE, scene=scene)
                try:
                    config = SimpleNamespace(
                        prompt=trial["prompt"],
                        seed=trial["seed"],
                        chunks=trial["chunks"],
                        scene=scene,
                        chat=None,
                        model=args.model,
                    )
                    with log.open("x") as stream:
                        asyncio.run(run(config, sim, stream))
                finally:
                    sim.close()
            report = audit(log, scene, CHECKPOINT)
            if report["summary"]["variant"] != variant:
                raise ValueError("wrong robot")
            score = evaluate(trial, report)
            results.append(score)
            stem.with_suffix(".trace.json").write_text(json.dumps(report["trace"], allow_nan=False))
            (root / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
            print(
                "RESULT",
                stem.name,
                trial["task"],
                score["success"],
                "table",
                score["table_hit"],
                "lift",
                round(score["peak_held_lift_m"], 3),
                flush=True,
            )
    for variant in MOUNTS:
        group = [s for s in results if s["variant"] == variant]
        print(variant, sum(s["success"] for s in group), "/", len(group))


if __name__ == "__main__":
    main()
