"""Run the native MuJoCo render loop on the main thread, including teardown."""
import glfw
import mujoco as mj


class Window:
    def __init__(self, env):
        self.env, self.camera = env, env.camera()
        self.options = mj.MjvOption()
        self.window = self.context = None
        self.paused = False

    def __enter__(self):
        if not glfw.init():
            raise RuntimeError("GLFW could not open a desktop. Use --video with MUJOCO_GL=egl.")
        try:
            self.window = w = glfw.create_window(1080, 720, "CoArm7 | MuJoCo", None, None)
            if not w:
                raise RuntimeError("No OpenGL window. Use --video with MUJOCO_GL=egl.")
            glfw.make_context_current(w)
            glfw.swap_interval(1)
            self.scene = mj.MjvScene(self.env.model, maxgeom=1200)
            self.context = mj.MjrContext(self.env.model, mj.mjtFontScale.mjFONTSCALE_100)
            self.last = glfw.get_cursor_pos(w)
            glfw.set_cursor_pos_callback(w, self._move)
            glfw.set_scroll_callback(w, self._zoom)
            glfw.set_key_callback(w, self._key)
            return self
        except BaseException:
            self.close()
            raise

    def _key(self, window, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_SPACE:
            self.paused = not self.paused
        elif key == glfw.KEY_HOME:
            self.camera = self.env.camera()

    def _move(self, window, x, y):
        dx, dy = x - self.last[0], y - self.last[1]
        self.last = x, y
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT):
            mode = mj.mjtMouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT):
            mode = mj.mjtMouse.mjMOUSE_MOVE_V
        else:
            return
        h = max(1, glfw.get_window_size(window)[1])
        mj.mjv_moveCamera(self.env.model, mode, dx / h, dy / h, self.scene, self.camera)

    def _zoom(self, window, dx, dy):
        mj.mjv_moveCamera(self.env.model, mj.mjtMouse.mjMOUSE_ZOOM, 0., -.05 * dy,
                          self.scene, self.camera)

    def is_running(self):
        return not glfw.window_should_close(self.window)

    def sync(self):
        while self.is_running():
            w, h = glfw.get_framebuffer_size(self.window)
            if w and h:
                mj.mjv_updateScene(self.env.model, self.env.data, self.options, None,
                                   self.camera, mj.mjtCatBit.mjCAT_ALL, self.scene)
                mj.mjr_render(mj.MjrRect(0, 0, w, h), self.scene, self.context)
                glfw.swap_buffers(self.window)
            glfw.poll_events()
            if not self.paused:
                break
            glfw.wait_events_timeout(.03)

    def close(self):
        if self.context:
            self.context.free()
            self.context = None
        if self.window:
            glfw.destroy_window(self.window)
            self.window = None
        glfw.terminate()

    def __exit__(self, *args):
        self.close()
