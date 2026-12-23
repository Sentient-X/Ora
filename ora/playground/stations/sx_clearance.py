"""Local tabletop alignment from calibrated depth and gripper proprioception."""

import cv2
import numpy as np


def surfaces(depth, camera, fovy, floor):
    """Backproject the overhead range image. Keep isolated compact surfaces above the support plane."""
    h, w = depth.shape
    f = h / (2 * np.tan(np.deg2rad(fovy) / 2))
    y, x = np.indices(depth.shape)
    rays = np.stack(((x + 0.5 - w / 2) / f, (h / 2 - y - 0.5) / f, -np.ones_like(depth)), axis=-1)
    xyz = (rays @ camera.xmat.reshape(3, 3).T) * depth[..., None] + camera.xpos
    height = xyz[..., 2] - floor
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8((height > 0.008) & (height < 0.13)))
    result = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 35:
            continue
        cloud = xyz[labels == i]
        small, large = cloud.min(axis=0), cloud.max(axis=0)
        extent = large - small
        if min(extent[:2]) < 0.012 or max(extent[:2]) > 0.12 or large[2] > floor + 0.125:
            continue
        result.append([*((small[:2] + large[:2]) / 2), large[2]])
    return np.array(result).reshape(-1, 3)


class Clearance:
    """No access to task, scene, object identities, goals, or policy text."""

    def __init__(self, floor, patches):
        self.floor = floor
        self.patches = patches
        self.active = [None, None]
        self.peak = 0.0

    def adjust(self, i, ref, row, rotation, xyz):
        target = xyz.copy()
        # Avoid swiping a pad through the table, including on tilted descents.
        if rotation[2, 2] < -0.65:
            tip = 0.011 + abs(rotation[2, 0]) * (0.013 + 0.0475 * (1 - row[9])) + abs(rotation[2, 1]) * 0.013
            target[2] = max(target[2], self.floor + tip + 0.004)
        if ref[9] > 0.52 or row[9] > 0.60 or target[2] > self.floor + 0.17:
            self.active[i] = None
        elif len(self.patches) and rotation[2, 2] < -0.70:
            d = np.linalg.norm(self.patches[:, :2] - target[:2], axis=1)
            k = d.argmin()
            if (
                self.active[i] is None
                and row[2] < -0.002
                and ref[9] < 0.32
                and d[k] < 0.075
                and target[2] < self.patches[k, 2] + 0.100
            ):
                self.active[i] = k
            if self.active[i] is not None:
                patch = self.patches[self.active[i]]
                offset = patch[:2] - target[:2]
                if np.linalg.norm(offset) < 0.075 and target[2] < patch[2] + 0.105:
                    gain = np.clip((patch[2] + 0.105 - target[2]) / 0.085, 0, 1)
                    target[:2] += gain * offset
                    # A shallow downward approach can leave only the pad corners
                    # at the contact surface. Limit extra travel to 20 mm.
                    if target[2] < patch[2] + 0.04:
                        pad_height = max(patch[2] - 0.016, self.floor + tip + 0.004)
                        target[2] -= np.clip(target[2] - pad_height, 0, min(0.020, patch[2] + 0.04 - target[2]))
        self.peak = max(self.peak, float(np.linalg.norm(target - xyz)))
        return target
