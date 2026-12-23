"""Held-out physical fixtures and outcome checks. Only the evaluator knows the trial specification."""

import hashlib

import numpy as np

_FLOOR = 0.75
# Distinct stock on each side. Profile radii from base to top define convex solids.
_CASES = (
    ("extract", "left", "pentagonal plug", "blue", ".03 .2 .97", 5, (1, 1, 0.83)),
    ("cross", "right", "tapered spindle", "red", ".98 .05 .04", 16, (0.86, 1, 1)),
    ("deposit", "left", "flared insert", "orange", ".98 .28 .01", 8, (0.88, 0.94, 1)),
    ("extract", "right", "domed stop", "purple", ".54 .04 .86", 12, (1, 1, 0.57)),
    ("cross", "left", "heptagonal stud", "orange", ".98 .28 .01", 7, (1, 1, 1)),
    ("deposit", "right", "faceted bead", "blue", ".03 .2 .97", 10, (0.88, 1, 0.85)),
)
_REQUESTS = {
    "extract": (
        30,
        "With your {side} hand, lift the {color} object out of the gray frame. Hold it up without letting go.",
    ),
    "cross": (
        38,
        "With your {side} hand, carry the {color} object over the gray barrier to above the green circle.",
    ),
    "deposit": (
        50,
        "Use your {side} hand to put the {color} object in the green tray. Release it and lift your hand away.",
    ),
}
_HALF_SPAN = 0.135
_ZONE = 0.06


def _frame(x, y, green):
    # The shared work surface is the floor inside the four solid walls. A second
    # coincident floor would duplicate contact impulses and defeat the support audit.
    half = 0.084
    rgb = ".04 .63 .12" if green else ".33 .34 .37"
    walls = []
    for d in (-half, half):
        for u, v, a, b in ((d, 0, 0.004, half + 0.004), (0, d, half - 0.004, 0.004)):
            walls.append(
                f'<geom type="box" size="{a} {b} .009" pos="{x + u} {y + v} {_FLOOR + 0.009}" rgba="{rgb} 1"/>'
            )
    return "".join(walls)


def _trial(seed, task, side, shape, color, rgb, faces, profile):
    rng = np.random.default_rng(seed)
    sign = 1 if side == "left" else -1
    x, y = rng.uniform(0.416, 0.488), sign * rng.uniform(0.264, 0.35)
    h, r = rng.uniform(0.026, 0.032), rng.uniform(0.020, 0.0225)
    yaw, mass = rng.uniform(-0.35, 0.35), rng.uniform(0.04, 0.06)
    vertices = " ".join(
        f"{radius * r * np.cos(a)} {radius * r * np.sin(a)} {z}"
        for z, radius in zip((-h, 0.0, h), profile, strict=True)
        for a in np.arange(faces) * (2 * np.pi / faces)
    )
    goal = ""
    if task == "extract":
        fixture = _frame(x, y, False)
    else:
        gx = x + rng.uniform(0.015, 0.045)
        gy = y - sign * rng.uniform(0.18, 0.196)
        if task == "cross":
            fixture = (
                f'<geom type="box" size="{_HALF_SPAN} .005 .012" pos="{(x + gx) / 2} {(y + gy) / 2} {_FLOOR + 0.012}" '
                'rgba=".33 .34 .37 1"/>'
            )
            marker = f' type="cylinder" size="{_ZONE} .0002"'
        else:
            fixture = _frame(gx, gy, True)
            marker = ' type="box" size=".08 .08 .0002"'
        goal = f'<site name="goal"{marker} pos="{gx} {gy} {_FLOOR + 0.0002}" rgba=".04 .83 .12 1"/>'
    dx, dy = rng.uniform(0.41, 0.51), -sign * rng.uniform(0.23, 0.35)
    xml = f"""<mujoco><compiler angle="radian"/>
    <asset><mesh name="solid" vertex="{vertices}"/></asset><worldbody>
    <body name="item" pos="{x} {y} {_FLOOR + h}" euler="0 0 {yaw}"><freejoint/>
      <geom type="mesh" mesh="solid" rgba="{rgb} 1" mass="{mass}" condim="4"
        friction="1.2 .003 .0001" solref=".005 1" priority="1"/>
    </body>
    <body name="other" pos="{dx} {dy} {_FLOOR + 0.023}" euler="0 0 {rng.uniform(-0.55, 0.55)}">
      <freejoint/><geom type="box" size=".032 .021 .023" mass=".05" rgba="1 .84 .01 1"/>
    </body>
    <body name="fixture">{fixture}</body>{goal}
    </worldbody></mujoco>"""
    chunks, template = _REQUESTS[task]
    return dict(
        seed=seed,
        task=task,
        side=side,
        shape=shape,
        prompt=template.format(side=side, color=color),
        chunks=chunks,
        surface_z=_FLOOR + 2 * h,
        xml=xml,
    )


def trials(base_seed):
    """One consecutive scene and policy seed per case, identical across embodiments."""
    return [_trial(base_seed + i, *spec) for i, spec in enumerate(_CASES)]


def _transport(trace, side, goal, barrier):
    # Every 30 Hz sample from the source side to the goal must show both fingers in contact.
    # The lowest point of any solid is <40 mm below its center. At 50 mm lift
    # the entire item clears the 24 mm barrier, regardless of orientation.
    start = np.array(trace[0]["item"][:2])
    middle = (start + goal) / 2
    direction = np.sign(goal[1] - start[1])
    previous = None
    crossed = False
    for t in trace:
        if side not in t["held"] or t["supported"] or t["lift_m"] <= 0.05:
            previous = None
            crossed = False
            continue
        xy = np.array(t["item"][:2])
        if previous is None:
            if np.linalg.norm(xy - start) > 0.07:
                continue
        elif barrier:
            a, b = (previous[1] - middle[1]) * direction, (xy[1] - middle[1]) * direction
            if a <= 0 < b:
                x = previous[0] + (xy[0] - previous[0]) * (-a) / (b - a)
                crossed = abs(x - middle[0]) < _HALF_SPAN - 0.04
        if (not barrier or crossed) and np.linalg.norm(xy - goal) <= _ZONE:
            return True
        previous = xy
    return False


def evaluate(trial, report):
    """Score an audited replay. No terminal token, near miss or subgoal earns a pass."""
    s, trace = report["summary"], report["trace"]
    side, task = trial["side"], trial["task"]
    if (s["seed"], s["prompt"], s["scene_xml_sha256"]) != (
        trial["seed"],
        trial["prompt"],
        hashlib.sha256(trial["xml"].encode()).hexdigest(),
    ):
        raise ValueError("wrong scene or instruction")
    if (
        s["termination"] not in ("chunk_budget", "model_done")
        or s["chunks"] > trial["chunks"]
        or (s["termination"] == "chunk_budget" and s["chunks"] != trial["chunks"])
        or len(trace) != 5 * s["chunks"] + 1
    ):
        raise ValueError("invalid episode horizon")
    if task == "extract":
        passed = s["end_hold_s"][side] >= 0.5 - 1e-8
    elif task in ("cross", "deposit"):
        passed = _transport(trace, side, np.asarray(s["goal_xy"]), task == "cross")
        if task == "deposit":
            passed = passed and s["placed"]
    else:
        raise ValueError("unknown held-out task")
    return dict(
        **s,
        task=task,
        side=side,
        shape=trial["shape"],
        touch=side in s["finger_touch"],
        success=bool(passed and not s["table_hit"] and s["other_motion_m"] < 0.01),
    )
