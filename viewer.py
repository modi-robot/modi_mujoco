#!/usr/bin/env python3
"""将物理端回传的实测关节渲染在独立窗口，慢显卡不阻塞控制循环。"""
import os
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
import glfw
import mujoco as mj
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState


class Viewer(Node):
    def __init__(self):
        super().__init__('coarm7_viewer')
        scene = Path(get_package_share_directory('coarm7_mujoco')) / 'scenes/pedestal.xml'
        # 此进程只根据回读的角度画图，不做积分。物理进程始终载入原 MJCF。
        visuals = os.environ.get('COARM7_VIEW_MESHES')
        if visuals:
            spec = mj.MjSpec.from_file(str(scene))
            for mesh in spec.meshes:
                replacement = Path(visuals) / Path(mesh.file).name
                if replacement.is_file():
                    mesh.file = str(replacement)
            self.model = spec.compile()
        else:
            self.model = mj.MjModel.from_xml_path(str(scene))
        self.joints = [self.model.joint(i).name for i in range(self.model.njnt)]
        self.data = mj.MjData(self.model)
        mj.mj_resetDataKeyframe(self.model, self.data, self.model.key('home').id)
        self.last_update = 0.0
        self.seq = None
        self.create_subscription(JointState, '/coarm7/mujoco/state', self.state,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.camera = mj.MjvCamera()
        self.options = mj.MjvOption()
        self.scene = mj.MjvScene(self.model, maxgeom=1000)
        self.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        self.model.vis.quality.shadowsize = 768
        if os.environ.get('LIBGL_ALWAYS_SOFTWARE') == '1':
            # 软件 OpenGL 绘制阴影需要再次遍历所有网格。保留材质和双光源。
            self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        self.redraw = True
        # 额外两幅小图只绘制本侧夹爪，在远景也能看清指尖开合。
        self.details = mj.MjvScene(self.model, maxgeom=128)
        self.details.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        self.detail_options = mj.MjvOption()
        for index in range(self.model.ngeom):
            name = self.model.geom(index).name
            if name.startswith(('L_4C2_', 'R_4C2_')):
                self.model.geom_group[index] = 1 if name.startswith('L') else 2
        self.prev = (0, 0)

    def state(self, msg):
        if len(msg.position) != 26 or len(msg.name) != 26 or not np.isfinite(msg.position).all():
            return
        if msg.name != self.seq:
            if set(msg.name) != set(self.joints):
                return
            self.indices = [self.model.joint(n).qposadr[0] for n in msg.name]
            self.seq = msg.name
        # 这里只改只读渲染副本。真正的仿真状态仅在 bridge.py 中用 mj_step 更新。
        self.data.qpos[self.indices] = msg.position
        self.last_update = time.monotonic()

    def camera_move(self, window, x, y):
        dx, dy = x - self.prev[0], y - self.prev[1]
        self.prev = (x, y)
        height = max(glfw.get_window_size(window)[1], 1)
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT):
            action = mj.mjtMouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT):
            action = mj.mjtMouse.mjMOUSE_MOVE_V
        else:
            return
        mj.mjv_moveCamera(self.model, action, dx / height, dy / height, self.scene, self.camera)
        self.redraw = True

    def zoom(self, window, x, y):
        mj.mjv_moveCamera(self.model, mj.mjtMouse.mjMOUSE_ZOOM, 0, -0.06 * y,
                          self.scene, self.camera)
        self.redraw = True

    def refresh(self, window):
        self.redraw = True

    def reset_view(self, window):
        mj.mjv_defaultFreeCamera(self.model, self.camera)
        width, height = glfw.get_window_size(window)
        self.camera.distance = max(2.55, 3.02 * height / max(1, width))
        self.camera.lookat[:] = [0.3, 0, 0.45]
        self.camera.azimuth = 0
        self.camera.elevation = -32
        self.redraw = True

    def draw_grips(self, context, width, height):
        side = min(int(width * 0.26), int(height * 0.24))
        if side < 78:
            return
        model, data = self.model, self.data
        for idx, (prefix, rgb) in enumerate((('L', (.07, .58, .8)), ('R', (.98, .41, .105)))):
            x = 12 if idx == 0 else width - side - 12
            rect = mj.MjrRect(x, 12, side, side)
            mj.mjr_rectangle(mj.MjrRect(x - 2, 10, side + 4, side + 4), *rgb, 1.0)
            self.detail_options.geomgroup[:] = 0
            self.detail_options.geomgroup[idx + 1] = 1
            mj.mjv_updateScene(model, data, self.detail_options, None, self.camera,
                               mj.mjtCatBit.mjCAT_ALL, self.details)
            tcp = data.body(prefix + '_4C2_ee_link_4')
            axes = tcp.xmat.reshape(3, 3)
            center = tcp.xpos - 0.045 * axes[:, 2]
            forward = -0.96 * axes[:, 0] - 0.28 * axes[:, 2]
            for eye in self.details.camera:
                eye.pos[:] = center - 0.29 * forward
                eye.forward[:] = forward
                eye.up[:] = 0.96 * axes[:, 2] - 0.28 * axes[:, 0]
            mj.mjr_render(rect, self.details, context)

    def run(self):
        if not glfw.init():
            raise RuntimeError('GLFW failed to open display. For headless mode set viewer:=false.')
        window = glfw.create_window(595, 620, 'CoArm7 | MuJoCo - measured state', None, None)
        if not window:
            glfw.terminate()
            raise RuntimeError('Could not create the MuJoCo OpenGL window')
        glfw.set_window_pos(window, 675, 88)
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        glfw.set_cursor_pos_callback(window, self.camera_move)
        glfw.set_scroll_callback(window, self.zoom)
        glfw.set_window_refresh_callback(window, self.refresh)
        self.reset_view(window)
        context = mj.MjrContext(self.model, mj.mjtFontScale.mjFONTSCALE_100)
        d = self.data
        drawn = d.qpos.copy()
        last_size = None
        last_stale = None
        try:
            while rclpy.ok() and not glfw.window_should_close(window):
                glfw.poll_events()
                rclpy.spin_once(self, timeout_sec=0.006)
                if glfw.get_key(window, glfw.KEY_HOME):
                    self.reset_view(window)
                width, height = glfw.get_framebuffer_size(window)
                if not width or not height:
                    time.sleep(0.05)
                    continue
                start = time.monotonic()
                stale = start - self.last_update > 0.5
                # 和上一幅已显示的实测姿态比较，慢速运动也会累积到重绘阈值。
                if (not self.redraw and last_size == (width, height) and stale == last_stale
                        and np.max(np.abs(d.qpos - drawn)) < 0.0001):
                    continue
                # 只更新姿态、几何和灯光，跳过速度与加速度求解。
                mj.mj_fwdPosition(self.model, d)
                mj.mjv_updateScene(self.model, d, self.options, None, self.camera,
                                   mj.mjtCatBit.mjCAT_ALL, self.scene)
                rect = mj.MjrRect(0, 0, width, height)
                mj.mjr_render(rect, self.scene, context)
                self.draw_grips(context, width, height)
                if stale:
                    status = 'Waiting for MuJoCo state'
                else:
                    left, right = [d.joint(p + '_4C2_r_1_joint').qpos[0] for p in 'LR']
                    status = f'Grip [rad]    L  {abs(left):.3f}    R  {abs(right):.3f}'
                mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT,
                               rect, status, '', context)
                glfw.swap_buffers(window)
                drawn[:] = d.qpos
                last_size = (width, height)
                last_stale = stale
                self.redraw = False
                # 运动中限制绘制负载；静止时等待下一条状态，不因帧率上限延迟首帧。
                time.sleep(max(0, 1 / 65 - (time.monotonic() - start)))
        finally:
            context.free()
            glfw.destroy_window(window)
            glfw.terminate()


if __name__ == '__main__':
    rclpy.init()
    viewer = Viewer()
    try:
        viewer.run()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        viewer.destroy_node()
        rclpy.try_shutdown()
