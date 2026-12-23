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
from scripts.eval.sx_native import add_view_options, check_steering, run

CHECKPOINT = "0e2b03e6a19cdfa0ba7eb0df8831ab181622934b37a345f7688bdf3a9bad6884"
# Two sides per core instruction and two new physical outcomes on distinct props.
CASES = (
    ("touch", "reel", "right"),
    ("lift", "bottle", "left"),
    ("carry", "block", "right"),
    ("touch", "block", "left"),
    ("lift", "reel", "right"),
    ("carry", "bottle", "left"),
    ("hover", "drum", "right"),
    ("place", "packet", "left"),
)
PROMPTS = {
    "hover": ("Hold your {side} gripper about ten centimeters above the {color} object without touching it.", 18),
    "place": (
        "Pick up the {color} object with your {side} hand and set it on the green circle. Release and lift away.",
        46,
    ),
    "touch": (
        "Use the {side} gripper to gently touch the {color} object by closing around it. Leave it on the table.",
        18,
    ),
    "lift": ("Pick up the {color} object with your {side} hand and hold it up in the air. Do not release it.", 26),
    "carry": ("With your {side} gripper, lift the {color} object and carry it over the green circle.", 34),
}
COLORS = {
    "drum": ("orange", ".98 .3 .01"),
    "packet": ("pink", ".98 .16 .48"),
    "block": ("blue", ".04 .16 .96"),
    "bottle": ("red", ".96 .08 .045"),
    "reel": ("purple", ".61 .05 .94"),
}


def case(seed, task, shape, side):
    rng = np.random.default_rng(seed)
    sign = 1 if side == "left" else -1
    x, y = rng.uniform(0.40, 0.51), sign * rng.uniform(0.24, 0.36)
    z = rng.uniform(0.026, 0.032)
    r = rng.uniform(0.019, 0.022)
    yaw = rng.uniform(-0.35, 0.35)
    color, rgb = COLORS[shape]
    asset = ""
    if shape == "block":
        # Rounded prismatic bar, extruded from a rectangle with four bevels.
        u, v = 1.1 * r, 0.95 * r
        corners = [(i * a, j * b) for i in (-1, 1) for j in (-1, 1) for a, b in ((u, v - 0.006), (u - 0.006, v))]
        verts = " ".join(f"{a} {b} {h}" for a, b in corners for h in (-z, z))
        asset = f'<asset><mesh name="bevel" vertex="{verts}"/></asset>'
        parts = [("mesh", "", 0, 1)]
    elif shape == "reel":
        parts = [
            ("cylinder", f"{r} {z - 0.005}", 0, 0.8),
            ("box", f"{r + 0.002} {r + 0.002} .0025", z - 0.0025, 0.1),
            ("box", f"{r + 0.002} {r + 0.002} .0025", -z + 0.0025, 0.1),
        ]
    elif shape == "bottle":
        parts = [
            ("cylinder", f"{r} {z - 0.006}", -0.006, 0.88),
            ("cylinder", f"{0.64 * r} .006", z - 0.006, 0.12),
        ]
    elif shape == "drum":
        parts = [("cylinder", f"{r} {z}", 0, 0.85), ("cylinder", f"{r + 0.003} .005", 0, 0.15)]
    elif shape == "packet":
        parts = [
            ("box", f"{r} {r * 0.85} {z - 0.002}", -0.002, 0.92),
            ("box", f"{r * 1.2} {r * 0.85} .002", z - 0.002, 0.08),
        ]
    else:
        raise ValueError("unknown shape")
    mass = rng.uniform(0.04, 0.06)
    geoms = []
    for kind, size, offset, fraction in parts:
        field = f'size="{size}"' if size else 'mesh="bevel"'
        geoms.append(
            f'<geom type="{kind}" {field} pos="0 0 {offset}" rgba="{rgb} 1" mass="{mass * fraction}" condim="4" '
            'friction="1.2 .003 .0001" solref=".005 1" priority="1"/>'
        )
    goal = ""
    if task in ("carry", "place"):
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
        surface_z=0.75 + 2 * z,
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
    if trial["task"] == "hover":
        # Stay within 40 mm of the requested point for the last ten ticks.
        goal = np.array([*trace[0]["item"][:2], trial["surface_z"] + 0.10])
        passed = (
            len(trace) > 10
            and not any(t["touched"] for t in trace)
            and all(np.linalg.norm(np.subtract(t[side], goal)) <= 0.04 for t in trace[-10:])
        )
    elif trial["task"] == "place":
        passed = bool(raised) and s["placed"]
    elif trial["task"] == "touch":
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


def unreachable(results, cases, required):
    """Check after a complete scene so each body has the same denominator."""
    return [v for v in MOUNTS if sum(not r["success"] for r in results if r["variant"] == v) > cases - required]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, required=True, help="first consecutive scene and policy seed")
    parser.add_argument("--model", default="ws://127.0.0.1:18379")
    parser.add_argument(
        "--depth-alignment", action="store_true", help="Assist approaches using the initial overhead depth image"
    )
    add_view_options(parser)
    parser.add_argument("--adapter", type=Path, help="Shared contact response NPZ")
    parser.add_argument("--unseen", action="store_true", help="Use the held-out fixture suite")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--require-wins", type=int, help="Stop after a scene if any body cannot reach this win count")
    parser.add_argument(
        "--observe-chunks", type=int, help="Continue fixture trials after scoring at the original deadline"
    )
    args = parser.parse_args()
    if args.adapter and args.depth_alignment:
        parser.error("learned projection already uses depth")
    if args.observe_chunks is not None and (not args.unseen or args.observe_chunks < 50):
        parser.error("extended observation requires --unseen and at least 50 chunks")
    root = args.directory
    root.mkdir(exist_ok=True, parents=True)
    if args.unseen:
        from scripts.eval import sx_unseen

        trials = sx_unseen.trials(args.seed)
        if args.observe_chunks is not None:
            trials = [dict(t, deadline=t["chunks"]) | {"chunks": args.observe_chunks} for t in trials]
        score_trial = sx_unseen.evaluate
    else:
        trials = [case(args.seed + i, *spec) for i, spec in enumerate(CASES)]
        score_trial = evaluate
    if args.require_wins is not None and not 1 <= args.require_wins <= len(trials):
        parser.error("--require-wins must be between 1 and the number of scenes")
    modules = [
        Path(__file__),
        *[Path(__file__).with_name(f"sx_{n}.py") for n in ("native", "audit")],
        *[
            Path(__file__).parents[2] / "ora/playground/stations" / f"sx_{n}.py"
            for n in ("sim", "body", "clearance", "wrist", "contact")
        ],
    ]
    if args.unseen:
        modules.append(Path(__file__).with_name("sx_unseen.py"))
    digest = hashlib.sha256(args.adapter.read_bytes()).hexdigest() if args.adapter else None
    steering = hashlib.sha256(args.steering.read_bytes()).hexdigest() if args.steering else None
    if steering:
        modules.extend(Path(__file__).with_name(p + ".py") for p in ("serve_sx_sim", "sx_steering"))
    manifest = dict(
        require_wins=args.require_wins,
        native_views=args.native_views or steering is not None,
        steering_sha256=steering,
        checkpoint=CHECKPOINT,
        depth_alignment=args.depth_alignment or args.adapter is not None,
        adapter_sha256=digest,
        suite="fixtures" if args.unseen else "tabletop",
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
                sim = Station(
                    variant,
                    trial["seed"],
                    WORKSPACE,
                    scene=scene,
                    depth_alignment=args.depth_alignment,
                    adapter=args.adapter,
                )
                try:
                    config = SimpleNamespace(
                        prompt=trial["prompt"],
                        seed=trial["seed"],
                        chunks=trial["chunks"],
                        scene=scene,
                        chat=None,
                        steering=args.steering,
                        native_views=args.native_views,
                        model=args.model,
                    )
                    with log.open("x") as stream:
                        asyncio.run(run(config, sim, stream))
                finally:
                    sim.close()
            report = audit(log, scene, CHECKPOINT, adapter=args.adapter)
            if report["summary"]["variant"] != variant:
                raise ValueError("wrong robot")
            if (
                report["summary"].get("adapter_sha256") != digest
                or report["summary"]["depth_alignment"] != manifest["depth_alignment"]
            ):
                raise ValueError("wrong depth alignment setting")
            summary = report["summary"]
            check_steering(summary["server"], args.steering)
            views = ("native", "native") if manifest["native_views"] else ("yam", "yam_with_native_fallback")
            if summary.get("steering_sha256") != steering or (summary["wrists"], summary["overhead"]) != views:
                raise ValueError("steering or view mismatch")
            score = score_trial(trial, report)
            if "deadline" in trial:
                original = dict(trial, chunks=trial["deadline"])
                first = audit(log, scene, CHECKPOINT, adapter=args.adapter, prefix=trial["deadline"])
                main_score = score_trial(original, first)
                main_score["extended"] = score
                main_score["deadline"] = trial["deadline"]
                score = main_score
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
        if args.require_wins is not None:
            failed = unreachable(results, len(trials), args.require_wins)
            if failed:
                print("UNREACHABLE", args.require_wins, "of", len(trials), *failed, flush=True)
                break
    for variant in MOUNTS:
        group = [s for s in results if s["variant"] == variant]
        print(variant, sum(s["success"] for s in group), "/", len(group))


if __name__ == "__main__":
    main()
