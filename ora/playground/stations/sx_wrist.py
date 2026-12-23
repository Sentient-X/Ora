"""Render the YAM arms at the measured grasp poses for the policy only."""

import mujoco as mj
import numpy as np
from sx_geometry import Pose6D

from ora.playground.stations.sx_body import SIDES, YAM_SPAN_M, solve_site
from ora.robot.poses import HOME_Q
from serving.sglang.omni_yam.kinematics import STATION_MJCF, package_root


class ReferenceViews:
    def __init__(self, shape, model, layout):
        self.model = m = mj.MjModel.from_xml_path(str(package_root() / STATION_MJCF))
        self.data = d = mj.MjData(m)
        self.renderer = mj.Renderer(m, height=shape[0], width=shape[1])
        self.fingers = []
        self.native = model
        roots = model.body_rootid[model.jnt_bodyid[np.isin(model.jnt_qposadr, layout.qpos)]]
        self.robot = np.flatnonzero(np.isin(model.body_rootid[model.geom_bodyid], roots))
        self.arms = []
        for i, (side, q) in enumerate(zip(SIDES, HOME_Q.reshape(2, 7), strict=True)):
            for j, v in enumerate(q[:6], 1):
                d.joint(f"{side}_joint{j}").qpos[0] = v
            self.arms.append(np.array([m.joint(f"{side}_joint{j}").id for j in range(1, 7)]))
            joints = np.isin(model.jnt_qposadr, layout.qpos[layout.jaws[i]])
            # Include coupled followers, which have no independent command.
            mounts = model.body_parentid[model.jnt_bodyid[joints]]
            links = np.flatnonzero(np.isin(model.body_parentid, mounts))
            self.fingers.append(np.flatnonzero(np.isin(model.geom_bodyid, links)))
        self.home = d.qpos.copy()
        self.top_fallbacks = 0
        # The bundled station uses group 2 for arm visuals and 3 for collision hulls.
        for k in range(m.ngeom):
            link = m.body(m.geom_bodyid[k]).name
            if not link.startswith(("left_", "right_")):
                m.geom_group[k] = 4
            elif link.endswith(("_link_left_finger", "_link_right_finger")):
                m.geom_group[k] = 1
        self.pads = mj.MjvOption()
        self.pads.geomgroup[:] = [0, 1, 0, 0, 0, 0]

    def reset(self):
        self.data.qpos[:] = self.home
        self.top_fallbacks = 0

    def top(self, renderer, data, state):
        m, d = self.model, self.data
        for i, side in enumerate(SIDES):
            site = data.site(side)
            arm = self.arms[i]
            target = Pose6D(site.xpos.copy(), site.xmat.reshape(3, 3).copy()).to_pose()
            solution = solve_site(
                m, d, side + "_grasp_site", m.jnt_qposadr[arm], m.jnt_dofadr[arm], tuple(m.jnt_range[arm].T), target
            )
            d.qpos[m.jnt_qposadr[arm]] = solution.q
            q = (YAM_SPAN_M / 2) * (1 - state[10 * i + 9])
            d.joint(side + "_left_finger").qpos[0] = q
            d.joint(side + "_right_finger").qpos[0] = -q
        mj.mj_forward(m, d)
        # Some poses are unreachable on YAM. Keep the real image in that case.
        for side in SIDES:
            a, b = d.site(side + "_grasp_site"), data.site(side)
            if np.linalg.norm(a.xpos - b.xpos) > 0.005 or np.linalg.norm(a.xmat - b.xmat) > 0.12:
                self.top_fallbacks += 1
                renderer.update_scene(data, camera="top")
                return renderer.render()
        return self._composite(renderer, data, "top", self.robot, None, 3.0)

    def wrist(self, renderer, data, i):
        # Wrist cameras move with their grasp sites so only the opening matters.
        return self._composite(renderer, data, SIDES[i], self.fingers[i], self.pads, 0.18)

    def _composite(self, renderer, data, camera, indices, option, far):
        group = self.native.geom_group[indices]
        try:
            self.native.geom_group[indices] = 5
            renderer.update_scene(data, camera=camera)
        finally:
            self.native.geom_group[indices] = group
        rgb = renderer.render()
        self.renderer.update_scene(self.data, camera=camera, scene_option=option)
        yam = self.renderer.render()
        ref = self._depth(self.renderer)
        mask = (ref < far) & (ref < self._depth(renderer))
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
