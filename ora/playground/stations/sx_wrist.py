"""Canonical wrist RGB using the YAM gripper at the two measured openings."""

import mujoco as mj
import numpy as np

from ora.playground.stations.sx_body import SIDES, YAM_SPAN_M
from ora.robot.poses import HOME_Q
from serving.sglang.omni_yam.kinematics import STATION_MJCF, package_root


class Wrist:
    def __init__(self, shape, model, layout):
        self.model = m = mj.MjModel.from_xml_path(str(package_root() / STATION_MJCF))
        self.data = d = mj.MjData(m)
        self.renderer = mj.Renderer(m, height=shape[0], width=shape[1])
        self.fingers = []
        self.native = model
        for i, (side, q) in enumerate(zip(SIDES, HOME_Q.reshape(2, 7), strict=True)):
            for j, v in enumerate(q[:6], 1):
                d.joint(f"{side}_joint{j}").qpos[0] = v
            joints = np.isin(model.jnt_qposadr, layout.qpos[layout.jaws[i]])
            # Include coupled followers, which have no independent command.
            mounts = model.body_parentid[model.jnt_bodyid[joints]]
            links = np.flatnonzero(np.isin(model.body_parentid, mounts))
            self.fingers.append(np.flatnonzero(np.isin(model.geom_bodyid, links)))
        # Isolate the bundled reference gripper visuals. The remainder of
        # each image comes from the scene seen at the native wrist pose.
        for k in range(m.ngeom):
            link = m.body(m.geom_bodyid[k]).name
            if not link.endswith(("_link_left_finger", "_link_right_finger")):
                m.geom_group[k] = 4

    def image(self, renderer, data, i, closure):
        side = SIDES[i]
        indices = self.fingers[i]
        # Only hide native finger meshes in this wrist render. The top
        # image, observation depth sensor and physics stay native.
        group = self.native.geom_group[indices]
        try:
            self.native.geom_group[indices] = 5
            renderer.update_scene(data, camera=side)
        finally:
            self.native.geom_group[indices] = group
        rgb = renderer.render()
        q = (YAM_SPAN_M / 2) * (1 - closure)
        self.data.joint(side + "_left_finger").qpos[0] = q
        self.data.joint(side + "_right_finger").qpos[0] = -q
        mj.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=side)
        yam = self.renderer.render()
        # A missing reference pixel means far plane. Clipping at the
        # physical range of the wrist avoids comparing two far planes.
        ref = self._depth(self.renderer)
        mask = (ref < 0.18) & (ref < self._depth(renderer))
        rgb[mask] = yam[mask]
        return rgb

    @staticmethod
    def _depth(renderer):
        renderer.enable_depth_rendering()
        try:
            return renderer.render()
        finally:
            renderer.disable_depth_rendering()

    def close(self):
        self.renderer.close()
