"""Task-independent contact projection in a local gripper frame. Simulation only."""

import hashlib
import io
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ora.playground.stations.sx_clearance import Clearance


class Response:
    """Inference for the three probabilities learned from independent physical probes."""

    def __init__(self, path: Path, variant, identity):
        raw = path.read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            version = archive["version"].item()
            if version not in (1, 2) or len(set(archive["variants"])) != 3:
                raise ValueError("unknown contact calibration")
            i = archive["variants"].tolist().index(variant)
            if str(archive["identities"][i]) != str(identity):
                raise ValueError("wrong calibrated embodiment")
            self.code = np.eye(3)[i]

            def read(key, shape):
                a = archive[key]
                if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
                    raise ValueError(f"invalid calibration parameter {key}")
                return a.astype(np.float64)

            self.footprint = read("footprint", (6,)) if version == 2 else None
            self.mean = read("mean", (11,))
            self.scale = read("scale", (11,))
            if np.any(self.scale <= 0):
                raise ValueError("invalid contact normalization")
            self.layers = [
                (read(f"{k}.weight", (n, m)).T, read(f"{k}.bias", (n,)))
                for k, m, n in ((0, 11, 64), (2, 64, 48), (4, 48, 3))
            ]

    def margin(self, width, height):
        """Calibrated radial reach of released stock, relative to the grasp axis."""
        if self.footprint is None:
            return 0.0
        features = np.r_[np.clip(width, 0.032, 0.054), np.clip(height, 0.044, 0.070), self.code]
        indices = [3, 4, 8, 9, 10]
        x = (features - self.mean[indices]) / self.scale[indices]
        return float(np.clip(np.r_[x, 1] @ self.footprint, 0, 0.09))

    def predict(self, x):
        body = np.broadcast_to(self.code, (len(x), 3))
        z = (np.column_stack((x, body)) - self.mean) / self.scale
        for weight, bias in self.layers[:-1]:
            z = np.tanh(z @ weight + bias)
        weight, bias = self.layers[-1]
        return 1 / (1 + np.exp(-np.clip(z @ weight + bias, -40, 40)))

    def optimum(self, width, height):
        """Search local contact poses, with a small penalty for moving away from center."""
        width = np.clip(width, 0.032, 0.054)
        height = np.clip(height, 0.044, 0.070)
        axes = (
            [-0.004, 0, 0.004],
            [-0.008, -0.004, 0, 0.004, 0.008],
            np.linspace(max(0.024, 0.40 * height), 0.84 * height, 6),
            [width],
            [height],
            [-0.10, 0, 0.10],
            [-0.45, -0.3, -0.15, 0],
            [0.70, 0.85, 1.0],
        )
        candidates = np.array(np.meshgrid(*axes, indexing="ij")).reshape(8, -1).T
        # Evaluate the lower tail across pose, angle and squeeze errors.
        # A nominal pose alone often gives near-unit probability everywhere.
        stress = np.array(
            [[0.0, 0, 0, 0, 0, 0, 0, 0]]
            + [
                [i * 0.009, j * 0.015, k * 0.009, 0, 0, i * 0.14, -0.18, -0.12]
                for i in (-1, 1)
                for j in (-1, 1)
                for k in (-1, 1)
            ]
        )
        tests = (candidates[:, None, :] + stress).reshape(-1, 8)
        stable, touch, collision = self.predict(tests).T
        utility = (stable + 0.1 * touch - 1.5 * collision).reshape(len(candidates), -1)
        score = 0.65 * utility.mean(1) + 0.35 * utility.min(1) - 3 * np.linalg.norm(candidates[:, :2], axis=1)
        # Average good solutions to avoid hard switches between adjacent poses.
        weights = np.exp((score - score.max()) / 0.025)
        return np.average(candidates, axis=0, weights=weights)


def approach_frame(rotation, tx, ty):
    """Retain the horizontal jaw direction and set the two learned inclination components."""
    x = rotation[:2, 0].astype(float)
    x /= np.linalg.norm(x)
    y = np.array([x[1], -x[0]])
    horizontal = np.sqrt(1 - tx**2)
    a = np.r_[x * horizontal, tx]
    b = np.r_[(-tx * ty * x + np.sqrt(1 - tx**2 - ty**2) * y) / horizontal, ty]
    return np.stack([a, b, np.cross(a, b)], axis=1), np.stack([x, y])


def limit(v, max_step):
    return v * min(1, max_step / max(np.linalg.norm(v), 1e-10))


_GRID = np.arange(-9, 10) * 0.005
_STEPS = np.stack(np.meshgrid(_GRID, _GRID), axis=-1).reshape(-1, 2)
_STEPS = _STEPS[np.linalg.norm(_STEPS, axis=1) <= 0.045]


class ContactProjection(Clearance):
    """One local residual per hand. Nothing here selects an instruction, hand or destination."""

    def __init__(self, floor, patches, response, edges=None):
        super().__init__(floor, patches[:, :3])
        self.solutions = [response.optimum(width, z - floor) for _, _, z, width in patches]
        self.turn = np.zeros((2, 3))
        self.engagements = 0
        self.peak_angle = 0.0
        self.peak_grip = 0.0
        self.edges = cKDTree(edges) if edges is not None and len(edges) else None
        self.margins = [response.margin(width, z - floor) for _, _, z, width in patches]
        self.margin = np.zeros(2)
        self.dwell = np.zeros(2, dtype=int)
        self.overlap = np.zeros(2)
        self.squeeze = np.zeros(2)
        self.previous = np.zeros(2)

    def _repel(self, xyz, radius):
        """Nearest low-displacement correction that clears raised surfaces."""
        if self.edges is None or not radius or self.edges.query(xyz[:2])[0] >= radius:
            return np.zeros(2)
        candidates = _STEPS + xyz[:2]
        distance = self.edges.query(candidates)[0]
        cost = np.maximum(radius - distance, 0) + 0.38 * np.linalg.norm(_STEPS, axis=1)
        return _STEPS[cost.argmin()]

    def _pressure(self, i, patch, position, command):
        # Partial close commands can leave a gap wider than the stock.
        # Require a sustained, centered approach before using the predicted
        # loaded squeeze. Keep the response continuous in the overlap.
        weight = 0.0
        if patch is not None:
            center = self.patches[patch]
            distance = np.linalg.norm(position[:2] - center[:2])
            depth = center[2] - position[2]
            weight = np.clip((0.016 - distance) / 0.008, 0, 1) * np.clip((depth - 0.004) / 0.008, 0, 1)
        self.dwell[i] = self.dwell[i] + 1 if weight > 0.2 and command > 0.08 else 0
        if self.dwell[i] >= 7:
            self.overlap[i] = max(self.overlap[i], weight)
            self.squeeze[i] = self.solutions[patch][-1]
        if command <= 0.08 or self.previous[i] >= 0.5 > command:
            self.overlap[i] = 0
        self.previous[i] = command
        gain = np.clip((command - 0.08) / 0.145, 0, 1)
        return command + self.overlap[i] * gain * max(0, self.squeeze[i] - command)

    def project(self, i, ref, row, rotation, xyz):
        prior_patch = self.active[i]
        grip = row[9]
        down = -rotation[2, 2]
        offset = np.zeros(3)
        angle = np.zeros(3)
        if down < 0.4 or xyz[2] > self.floor + 0.19 or ref[9] > 0.66:
            self.active[i] = None
        elif len(self.patches):
            distance = np.linalg.norm(self.patches[:, :2] - xyz[:2], axis=1)
            k = distance.argmin()
            if (
                self.active[i] is None
                and down > 0.64
                and row[2] < -0.002
                and ref[9] < 0.34
                and grip < 0.54
                and distance[k] < 0.08
                and xyz[2] < self.patches[k, 2] + 0.104
            ):
                self.active[i] = k
                self.engagements += 1
                self.margin[i] = self.margins[k]
            if self.active[i] is not None:
                k = self.active[i]
                patch = self.patches[k]
                dz = xyz[2] - patch[2]
                if distance[k] > 0.095 or dz > 0.115:
                    self.active[i] = None
                else:
                    dx, dy, z, _, _, tx, ty, squeeze = self.solutions[k]
                    target, basis = approach_frame(rotation, tx, ty)
                    gain = np.clip((0.106 - dz) / 0.082, 0.0, 1.0)
                    # Once the hand starts leaving, do not oppose the carry.
                    if grip > 0.55 and row[2] > 0.005:
                        gain *= np.clip(1 - row[2] / 0.032, 0, 1)
                    offset[:2] = gain * (patch[:2] + np.array([dx, dy]) @ basis - xyz[:2])
                    if row[2] < 0.004 and grip < 0.75:
                        offset[2] = np.clip(self.floor + z - xyz[2], -0.027, 0.012) * np.clip(
                            (0.053 - dz) / 0.038, 0, 1
                        )
                    angle = gain * Rotation.from_matrix(target @ rotation.T).as_rotvec()
                    # Monotone remapping. Opening and fully closed commands stay exact.
                    if grip > max(ref[9], 0.32):
                        grip += gain * max(0, squeeze - 0.65) * min((grip - 0.32) / 0.33, (1 - grip) / 0.35)
                    if row[9] > 0.72:
                        self.active[i] = None
        # The fingers have closed partway and Ora is lowering the load.
        # Use only the noncompact depth points, never the scoring geometry.
        if self.active[i] is None and 0.32 < ref[9] < 0.88 and grip > 0.32 and row[2] < -0.001:
            low = np.clip((self.floor + 0.153 - xyz[2]) / 0.052, 0, 1)
            if low:
                offset[:2] = low * self._repel(xyz, self.margin[i])
        self.offset[i] += limit(offset - self.offset[i], 0.008)
        self.turn[i] += limit(angle - self.turn[i], 0.055)
        orient = Rotation.from_rotvec(self.turn[i]).as_matrix() @ rotation
        target = xyz + self.offset[i]
        if -orient[2, 2] > 0.6:
            target[2] = max(target[2], self.lower_bound(orient, grip))
        patch = self.active[i] if prior_patch is None else prior_patch
        grip = max(grip, self._pressure(i, patch, target, row[9]))
        self.peak = max(self.peak, float(np.linalg.norm(target - xyz)))
        self.peak_angle = max(self.peak_angle, float(np.linalg.norm(self.turn[i])))
        self.peak_grip = max(self.peak_grip, float(abs(grip - row[9])))
        return target, orient, grip
