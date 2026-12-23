"""CoArm7 Cube Lift. Both arms are driven only by the action supplied to step.

The block is a free body. Observations use simulator state (including object
relative position and fingertip contacts), not RGB. The optional demonstration
teacher uses a private forward kinematics buffer and never runs inside step().
"""
import xml.etree.ElementTree as ET

import gymnasium as gym
import mujoco as mj
import numpy as np

from .. import scene_path

TABLE = .496
HALF = .025
DT = .04
GRASP_RADIUS = .060
SPEED = np.tile([.75, .7, .68, 1., .8, .9, .73, 1.12], 2)
LAG = np.tile([.075] * 7 + [.055], 2)
# One neutral downward-facing wrist configuration. Its mirror initializes R.
READY = np.array([-.78016023, -1.61142095, 1.97850592, -1.41273284,
                  .39943137, -.86451988, .63475684])


def _model(width, height):
    scene = scene_path()
    assets = scene.parent.parent / "assets"
    root = ET.parse(assets / "robot.xml").getroot()
    root.remove(root.find("keyframe"))
    root.find("compiler").set("meshdir", str(assets))
    for include in root.findall("include"):
        include.set("file", str((assets / include.get("file")).resolve()))
    root.find("option").set("impratio", "30")
    for side in "LR":
        for jaw in "lr":
            pad = root.find(f".//geom[@name='{side}_4C2_{jaw}_3']")
            pad.attrib.update(condim="4", friction="1.35 .010 .0001", priority="2",
                              solref=".003 1", solimp=".985 .998 .001")
    style = ET.parse(scene).getroot()
    style.find("visual/global").attrib.update(offwidth=str(width), offheight=str(height))
    for tag in ("visual", "statistic"):
        root.append(style.find(tag))
    for tag in ("worldbody", "asset"):
        root.find(tag).extend(style.find(tag))
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="table", type="box", pos=".37 0 .476",
                  size=".192 .472 .020", rgba=".29 .38 .45 1", friction="1 .005 .0001")
    for x in (.205, .535):
        for y in (-.445, .445):
            ET.SubElement(world, "geom", type="box", pos=f"{x} {y} .228",
                          size=".017 .017 .228", rgba=".14 .20 .26 1")
    body = ET.SubElement(world, "body", name="cube", pos=".34 .26 .521")
    ET.SubElement(body, "freejoint", name="cube_free")
    ET.SubElement(body, "inertial", pos="0 0 0", mass=".06", diaginertia=".000025 .000025 .000025")
    ET.SubElement(body, "geom", name="cube", type="box", size=".025 .025 .025",
                  rgba="1 .32 .035 1", friction="1.2 .008 .0001", solref=".003 1")
    # Render a non-colliding wireframe with sites only. A nonzero initial
    # offset avoids MuJoCo's same-frame optimization for world-centred sites.
    ET.SubElement(world, "site", name="target", type="box", pos=".34 .26 .63",
                  size=".03 .03 .03", rgba=".08 1 .7 .045")
    for edge in range(12):
        axis = edge // 4
        half = [.00085] * 3
        half[axis] = .031
        ET.SubElement(world, "site", name=f"edge{edge}", type="box", pos=".34 .26 .63",
                      size=" ".join(map(str, half)), rgba=".10 1 .74 .73")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class LiftEnv(gym.Env):
    """Reach, squeeze and lift a cube with either selected arm.

    Action is 16 normalized position increments, L J1..7 + grip then R J1..7
    + grip. Positive gripper action closes the fingers. Observation contains
    16 joint positions, 16 velocities, 16 servo errors, active hand sign,
    cube minus hand, goal minus cube, cube linear velocity and 2 pad contacts.
    """
    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}
    dt = DT

    def __init__(self, render_mode=None, width=960, height=640, arm="random", horizon=100):
        super().__init__()
        if arm not in ("left", "right", "random") or render_mode not in (None, "rgb_array"):
            raise ValueError("Expected arm left/right/random and render_mode None/rgb_array")
        if min(width, height, horizon) < 1:
            raise ValueError("width, height and horizon must be positive")
        self.render_mode, self.width, self.height = render_mode, width, height
        self._default_arm, self.horizon = arm, horizon
        self.action_space = gym.spaces.Box(-1., 1., (16,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (60,), np.float32)
        self.model = m = _model(width, height)
        self.data, self._scratch = mj.MjData(m), mj.MjData(m)
        self._substeps = round(DT / m.opt.timestep)
        self._read = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        self._wrists = [m.body(f"{s}_4C2_base_link").id for s in "LR"]
        self._pads = {m.geom(f"{s}_4C2_{f}_{link}").id: (i, j)
                      for i, s in enumerate("LR") for j, f in enumerate("lr") for link in "34"}
        self._cube = m.geom("cube").id
        self._table = m.geom("table").id
        self._renderer = None
        self._jac = np.zeros((6, m.nv))
        self._neutral = np.zeros(26)
        self._rot = []
        for i, sign in enumerate((1, -1)):
            q = READY * sign
            _, rot = self._fk(i, q)
            self._rot.append(rot.copy())
            dest = np.array([.323, sign * .26, .636])
            self._neutral[i*13:i*13+7] = self._ik(i, q, dest, 20)
            self._neutral[i*13+7:i*13+13] = .055

    def _fk(self, i, q):
        d = self._scratch
        d.qpos[i*13:i*13+7] = q
        mj.mj_kinematics(self.model, d)
        rot = d.xmat[self._wrists[i]].reshape(3, 3)
        return d.xpos[self._wrists[i]] + .130 * rot[:, 2], rot

    def _ik(self, i, q, target, iterations):
        """Damped least squares in a separate buffer, only for reset and demos."""
        m, d = self.model, self._scratch
        col = slice(i*13, i*13+7)
        q = q.copy()
        for _ in range(iterations):
            p, rot = self._fk(i, q)
            r = self._rot[i] @ rot.T
            err = np.array([*(target-p), .09*(r[2, 1]-r[1, 2]), .09*(r[0, 2]-r[2, 0]),
                            .09*(r[1, 0]-r[0, 1])])
            if err @ err < 1.e-13:
                break
            mj.mj_comPos(m, d)
            mj.mj_jac(m, d, self._jac[:3], self._jac[3:], p, self._wrists[i])
            j = self._jac[:, col]
            j[3:] *= .18
            # A wrist at its limit cannot keep correcting orientation. Lock
            # saturated axes, then redistribute the error over free joints.
            lo, hi = m.jnt_range[col].T
            for _axis in range(8):
                dq = j.T @ np.linalg.solve(j @ j.T + np.eye(6)*1.e-5, err)
                blocked = ((q <= lo+1e-8) & (dq < 0)) | ((q >= hi-1e-8) & (dq > 0))
                if not blocked.any():
                    break
                j[:, blocked] = 0.
            q = np.clip(q + dq, lo, hi)
        return q

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        arm = (options or {}).get("arm", self._default_arm)
        if arm not in ("left", "right", "random"):
            raise ValueError("arm must be left, right or random")
        self.arm = str(self.np_random.choice(["left", "right"])) if arm == "random" else arm
        self._i = int(self.arm == "right")
        sign = 1 - 2*self._i
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[:26] = self._neutral
        d.ctrl[:] = d.qpos[self._read]
        d.qpos[26:29] = [.34 + self.np_random.uniform(-.020, .020),
                         sign*.26 + self.np_random.uniform(-.015, .015), TABLE+HALF+.00002]
        self.goal = np.array([.34, sign*.26, .644]) + self.np_random.uniform(
            [-.024, -.020, -.015], [.024, .020, .015])
        m.site("target").pos[:] = self.goal
        for edge in range(12):
            offset = np.roll([0, 1 if edge & 1 else -1, 1 if edge & 2 else -1], edge // 4)
            m.site(f"edge{edge}").pos[:] = self.goal + .031*offset
        mj.mj_forward(m, d)
        self._steps = self._stable = 0
        self._measure()
        return self._observe(), self._info()

    def _measure(self):
        d = self.data
        wrist = self._wrists[self._i]
        self._tcp = d.xpos[wrist] + .130*d.xmat[wrist].reshape(3, 3)[:, 2]
        self._forces = np.zeros(2)
        self._support = self._collision = False
        for contact in d.contact:
            if contact.efc_address < 0:
                continue
            a, b = contact.geom
            if b == self._cube:
                a, b = b, a
            if a != self._cube:
                self._collision = True
            elif b == self._table:
                self._support = True
            elif b in self._pads:
                side, finger = self._pads[b]
                if side == self._i:
                    self._forces[finger] += d.efc_force[contact.efc_address]
                else:
                    self._collision = True
            else:
                self._collision = True  # cube against palm, wrist, stand or floor
        self._delta = d.qpos[26:29] - self._tcp
        self._reach = float(np.linalg.norm(self._delta))
        self._grasp = bool(self._reach < GRASP_RADIUS and np.all(self._forces > .04)
                           and not self._collision)
        self._error = self.goal - d.qpos[26:29]
        self._distance = float(np.linalg.norm(self._error))
        self._lift = float(d.qpos[28] - TABLE - HALF)

    def _observe(self):
        d = self.data
        q = d.qpos[self._read]
        return np.concatenate((q, d.qvel[self._read], 10*(d.ctrl-q),
                               [1 - self._i*2], self._delta*20, self._error*10,
                               d.qvel[26:29]*5, self._forces > .04)).astype(np.float32)

    def _info(self):
        return dict(is_success=bool(self._stable >= 6), position_error=self._distance,
                    arm=self.arm, grasped=self._grasp, lift_height=self._lift,
                    tcp_distance=self._reach, table_contact=self._support,
                    stable_steps=self._stable, collision=bool(self._collision),
                    max_force=float(self._forces.max()))

    def _potential(self):
        # Only approach has a gradient outside 6 cm. Both lift and goal
        # progress require opposing measured forces inside this radius.
        near = np.exp(-20*self._reach)
        return near + near*self._grasp*(2. + 3.*np.clip(self._lift/.11, 0, 1)
                                         + 4.*np.exp(-15*self._distance))

    def step(self, action):
        a = np.asarray(action, dtype=np.float64)
        if a.shape != (16,) or not np.isfinite(a).all():
            raise ValueError("Expected 16 finite normalized actions")
        a = a.clip(-1., 1.)
        before = self._potential()
        m, d = self.model, self.data
        q = d.qpos[self._read]
        command = np.clip(d.ctrl + DT*SPEED*a, q-LAG, q+LAG)
        d.ctrl[:] = np.clip(command, *m.actuator_ctrlrange.T)
        mj.mj_step(m, d, nstep=self._substeps)
        # Integrator advances qpos after solving the final substep. Refresh
        # transforms and contacts to sample them at the same instant as qpos.
        mj.mj_forward(m, d)
        self._steps += 1
        self._measure()
        unsafe = self._collision or self._lift < -.04
        held = (self._grasp and not self._support and self._lift > .075 and
                self._distance < .025 and np.linalg.norm(d.qvel[26:29]) < .055 and not unsafe)
        self._stable = self._stable + 1 if held else 0
        info = self._info()
        reward = (self._potential() - before - .01 - .003*np.mean(a*a)
                  + 8.*info["is_success"] - 2.*unsafe)
        terminated = bool(info["is_success"] or unsafe)
        return self._observe(), float(reward), terminated, self._steps >= self.horizon and not terminated, info

    def expert_action(self):
        """Offline demonstrator only. Close and lift using current measured feedback."""
        i = self._i
        cmd = self.data.ctrl[i*8:i*8+8]
        pos, _ = self._fk(i, cmd[:7])
        grasp = self.data.qpos[26:29] + [0., 0., .006]
        approach = grasp - pos
        close = self._grasp or np.linalg.norm(approach) < .006
        lift = self._grasp and cmd[7] > .26
        delta = self._error if lift else approach
        target = pos + np.clip(delta*.35, [-.003, -.003, -.006], [.003, .003, .006])
        desired = np.zeros(16)
        desired[i*8:i*8+7] = self._ik(i, cmd[:7], target, 3) - cmd[:7]
        desired[i*8+7] = (.274 if close else .055) - cmd[7]
        return np.clip(desired / (DT*SPEED), -1., 1.).astype(np.float32)

    def camera(self):
        view = mj.MjvCamera()
        view.azimuth, view.elevation, view.distance = 150, -21, 2.64
        view.lookat[:] = [.20, 0., .49]
        return view

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            self._renderer = mj.Renderer(self.model, height=self.height, width=self.width)
        self._renderer.update_scene(self.data, camera=self.camera())
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
