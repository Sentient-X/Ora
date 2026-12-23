"""Local tabletop alignment from calibrated depth and gripper proprioception."""

import cv2
import numpy as np


def surfaces(depth, camera, fovy, floor, *, measure_width=False, obstacles=False):
    """Backproject the overhead range image. Keep isolated compact surfaces above the support plane."""
    h, w = depth.shape
    f = h / (2 * np.tan(np.deg2rad(fovy) / 2))
    y, x = np.indices(depth.shape)
    rays = np.stack(((x + 0.5 - w / 2) / f, (h / 2 - y - 0.5) / f, -np.ones_like(depth)), axis=-1)
    xyz = (rays @ camera.xmat.reshape(3, 3).T) * depth[..., None] + camera.xpos
    height = xyz[..., 2] - floor
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8((height > 0.008) & (height < 0.13)))
    result = []
    edges = labels > 0 if obstacles else None
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 35:
            continue
        cloud = xyz[labels == i]
        small, large = cloud.min(axis=0), cloud.max(axis=0)
        extent = large - small
        if min(extent[:2]) < 0.012 or max(extent[:2]) > 0.12 or large[2] > floor + 0.125:
            continue
        if obstacles:
            edges[labels == i] = False
        patch = [*((small[:2] + large[:2]) / 2), large[2]]
        if measure_width:
            _, dims, _ = cv2.minAreaRect(np.ascontiguousarray(cloud[:, :2], dtype=np.float32))
            patch.append(min(dims))
        result.append(patch)
    patches = np.array(result).reshape(-1, 4 if measure_width else 3)
    return (patches, xyz[edges, :2]) if obstacles else patches


class Clearance:
    """No access to task, scene, object identities, goals, or policy text."""

    def __init__(self, floor, patches):
        self.floor = floor
        self.patches = patches
        self.active = [None, None]
        self.peak = 0.0
        self.offset = np.zeros((2, 3))

    def project(self, i, ref, row, rotation, xyz):
        return self.adjust(i, ref, row, rotation, xyz), rotation, row[9]

    def lower_bound(self, rotation, grip):
        tip = 0.011 + abs(rotation[2, 0]) * (0.013 + 0.0475 * (1 - grip)) + abs(rotation[2, 1]) * 0.013
        return self.floor + tip + 0.004

    def adjust(self, i, ref, row, rotation, xyz):
        """Ramp in near an open-hand approach. Never jump on a threshold crossing."""
        target = xyz.copy()
        down = -rotation[2, 2]
        safe_z = self.lower_bound(rotation, row[9])
        if down < 0.5 or target[2] > self.floor + 0.17 or row[9] > 0.7 or ref[9] > 0.65:
            self.active[i] = None
        elif len(self.patches):
            distance = np.linalg.norm(self.patches[:, :2] - target[:2], axis=1)
            k = distance.argmin()
            if (
                self.active[i] is None
                and down > 0.7
                and row[2] < -0.002
                and ref[9] < 0.32
                and distance[k] < 0.075
                and target[2] < self.patches[k, 2] + 0.100
            ):
                self.active[i] = k
            if self.active[i] is not None:
                k = self.active[i]
                patch = self.patches[k]
                dz = target[2] - patch[2]
                if distance[k] < 0.085 and dz < 0.105:
                    gain = np.clip((0.105 - dz) / 0.085, 0, 1)
                    target[:2] += gain * (patch[:2] - target[:2])
                    if dz < 0.040:
                        target[2] -= np.clip(target[2] - max(patch[2] - 0.016, safe_z), 0, min(0.020, 0.04 - dz))
                else:
                    self.active[i] = None

        # Only rate-limit the alignment residual, never the raw model command.
        error = target - xyz - self.offset[i]
        self.offset[i] += error * min(1, 0.0075 / max(np.linalg.norm(error), 1e-9))
        target = xyz + self.offset[i]
        if down > 0.6:
            target[2] = max(target[2], safe_z)
        self.peak = max(self.peak, float(np.linalg.norm(target - xyz)))
        return target
