"""Replay an sx_native log against its passive MJCF. The policy never sees this scorer."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from ora.playground.stations.sx_body import B601, MOUNTS, PIPER, SIDES, STATIC
from ora.playground.stations.sx_sim import WORKSPACE, Station

_FINGERS = {
    B601: ("_gripper_left", "_gripper_right"),
    PIPER: ("/link7", "/link8"),
    STATIC: ("_gripper_left_finger_link", "_gripper_right_finger_link"),
}


class _Replay(Station):
    """Track actual body contacts at every physics step without a global MuJoCo callback."""

    def __init__(self, variant, seed, scene, *, depth_alignment=False, adapter=None):
        super().__init__(variant, seed, WORKSPACE, scene=scene, depth_alignment=depth_alignment, adapter=adapter)
        m, d = self.model, self.data
        self.item = d.body("scene/item")
        joint = m.body_jntadr[self.item.id]
        if joint < 0 or m.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError("scene/item must be a free body")
        self.velocity = d.joint(joint).qvel
        self.start = self.item.xpos.copy()
        other = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "scene/other")
        self.other = None if other < 0 else d.body(other)
        self.origin = None if self.other is None else self.other.xpos.copy()
        self.other_motion = 0.0
        goal = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, "scene/goal")
        self.goal = None if goal < 0 else d.site(goal).xpos[:2].copy()
        self.pairs = {side: {m.body(side + name).id for name in _FINGERS[variant]} for side in SIDES}
        self.hold_start = {}
        self.touch = set()
        self.motion = 0.0
        self.longest = 0.0
        self.peak = 0.0
        self.settled = 0
        self.trace = []
        self._contacts(tick=True)

    def _contacts(self, tick=False):
        super()._contacts(tick)
        m, d = self.model, self.data
        if self.other is not None:
            self.other_motion = max(self.other_motion, float(np.linalg.norm(self.other.xpos - self.origin)))
        touched = set()
        supported = False
        for contact in d.contact:
            if contact.efc_address < 0:
                continue
            a, b = contact.geom
            if m.geom_bodyid[b] == self.item.id:
                a, b = b, a
            if m.geom_bodyid[a] != self.item.id:
                continue
            if b == self.table_id:
                supported = True
            elif self.robot_collision[b]:
                touched.add(m.geom_bodyid[b])
        self.touch.update(side for side, pair in self.pairs.items() if pair & touched)
        held = [side for side, pair in self.pairs.items() if pair <= touched]
        xyz = self.item.xpos
        self.motion = max(self.motion, float(np.linalg.norm(xyz - self.start)))
        lift = float(xyz[2] - self.start[2])
        if held and not supported:
            self.peak = max(self.peak, lift)
        # mj_step advances time but leaves xpos and contacts at the start of
        # the interval. Only forwarded control boundaries are at d.time.
        observed_at = d.time if tick else d.time - m.opt.timestep
        for side in SIDES:
            if side in held and not supported and lift > 0.05:
                self.longest = max(self.longest, observed_at - self.hold_start.setdefault(side, observed_at))
            else:
                self.hold_start.pop(side, None)
        if touched or not supported:
            self.settled = 0
        if not tick:
            return
        distance = None if self.goal is None else float(np.linalg.norm(xyz[:2] - self.goal))
        speed, spin = np.linalg.norm(self.velocity.reshape(2, 3), axis=1).tolist()
        state = self.state().reshape(2, 10)
        clear = bool(np.all(np.linalg.norm(state[:, :3] - xyz, axis=1) >= 0.10))
        stable = (
            self.peak > 0.05
            and distance is not None
            and distance <= 0.04
            and supported
            and not touched
            and clear
            and speed < 0.02
            and spin < 0.3
        )
        self.settled = self.settled + 1 if stable else 0
        self.trace.append(
            dict(
                t=d.time,
                item=xyz.tolist(),
                lift_m=lift,
                goal_xy_m=distance,
                speed_m_s=speed,
                spin_rad_s=spin,
                left=state[0, :3].tolist(),
                right=state[1, :3].tolist(),
                left_closure=float(state[0, 9]),
                right_closure=float(state[1, 9]),
                held=held,
                supported=supported,
                touched=bool(touched),
                clear=clear,
                fingers=sorted(m.body(i).name for i in touched if any(i in pair for pair in self.pairs.values())),
                table_hit=self.table_hit,
            )
        )

    def result(self, header, footer):
        end = self.trace[-1]
        summary = dict(
            **header,
            **footer,
            table_hit=self.table_hit,
            other_motion_m=self.other_motion,
            motion_m=self.motion,
            finger_touch=sorted(self.touch),
            end_hold_s={side: end["t"] - self.hold_start.get(side, end["t"]) for side in SIDES},
            alignment_m=self.clearance.peak if self.clearance else 0.0,
            goal_xy=None if self.goal is None else self.goal.tolist(),
            final_goal_xy_m=end["goal_xy_m"],
            min_goal_xy_m=None if self.goal is None else min(t["goal_xy_m"] for t in self.trace),
            displacement_xy_m=float(np.linalg.norm(self.item.xpos[:2] - self.start[:2])),
            displacement_z_m=end["lift_m"],
            peak_lift_m=max(t["lift_m"] for t in self.trace),
            end_held=end["held"],
            peak_held_lift_m=self.peak,
            longest_hold_s=self.longest,
            settled_ticks=self.settled,
            placed=self.settled >= 15 and not self.table_hit,
        )
        for side in SIDES:
            distances = [float(np.linalg.norm(np.subtract(t[side], t["item"]))) for t in self.trace]
            for label, distance in (("start", distances[0]), ("min", min(distances)), ("end", distances[-1])):
                summary[f"{label}_{side}_m"] = distance
        return dict(summary=summary, trace=self.trace)


def _check(key, row, measured):
    value = np.asarray(row[key])
    if (
        value.dtype.kind not in "iuf"
        or value.shape != np.shape(measured)
        or not np.isfinite(value).all()
        or not np.allclose(value, measured, atol=1e-6, rtol=0)
    ):
        raise ValueError(f"replay mismatch for {key}")


def audit(
    log: Path, scene: Path, checkpoint: str | None = None, *, adapter: Path | None = None, prefix: int | None = None
) -> dict:
    """Validate identity, chunk sequence and measured motion. An interrupted log has no score."""
    header, *rows, footer = map(json.loads, log.read_text().splitlines())
    if header["scene_xml_sha256"] != hashlib.sha256(scene.read_bytes()).hexdigest():
        raise ValueError("scene digest mismatch")
    if (
        not isinstance(header["checkpoint"], str)
        or not header["checkpoint"].strip()
        or (checkpoint is not None and header["checkpoint"] != checkpoint)
    ):
        raise ValueError("checkpoint mismatch")
    if (
        header["variant"] not in MOUNTS
        or not header["prompt"].strip()
        or not header["server"].strip()
        or header["server"].startswith("sx-reach-")
        or type(header["seed"]) is not int
    ):
        raise ValueError("invalid native run")
    if footer.get("termination") not in ("chunk_budget", "model_done"):
        raise ValueError("incomplete run")
    if len(rows) > 1 and set(rows[1]) == {"chat", "reply"}:
        rows.pop(1)
    if (
        type(footer["chunks"]) is not int
        or footer["chunks"] != len(rows)
        or (not rows and footer["termination"] == "chunk_budget")
    ):
        raise ValueError("chunk count mismatch")
    if prefix is not None:
        if prefix <= 0:
            raise ValueError("invalid prefix")
        if len(rows) > prefix:
            rows = rows[:prefix]
            footer = dict(chunks=prefix, termination="chunk_budget")
    alignment = header.get("depth_alignment", False)
    if type(alignment) is not bool:
        raise ValueError("invalid depth alignment flag")
    expected = header.get("adapter_sha256")
    if (adapter is None and expected is not None) or (
        adapter is not None and (not alignment or hashlib.sha256(adapter.read_bytes()).hexdigest() != expected)
    ):
        raise ValueError("adapter mismatch")
    sim = _Replay(
        header["variant"], header["seed"], scene, depth_alignment=alignment and adapter is None, adapter=adapter
    )
    try:
        if header["embodiment_id"] != str(sim.robot.id):
            raise ValueError("embodiment mismatch")
        sim.capture_state()
        for i, row in enumerate(rows):
            if type(row["chunk"]) is not int or row["chunk"] != i:
                raise ValueError("chunk sequence mismatch")
            _check("anchor", row, sim.anchor)
            actions = np.asarray(row["actions"])
            if actions.dtype.kind not in "iuf":
                raise ValueError("invalid actions")
            # Transfer validates action dimensions, finite values, rotations and closures.
            metrics = sim.execute(actions, sim.anchor, lambda: None, on_start=sim.capture_state)
            _check("state", row, sim.state())
            for key, value in metrics.items():
                if isinstance(value, (str, bool)):
                    if row["metrics"][key] != value:
                        raise ValueError(f"replay mismatch for {key}")
                else:
                    _check(key, row["metrics"], value)
        return sim.result(header, footer)
    finally:
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.log, args.scene, args.checkpoint, adapter=args.adapter), allow_nan=False))
