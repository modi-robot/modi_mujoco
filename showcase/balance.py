"""Two-axis cooperative tilt control with a free rolling ball.

The initial grasp is mechanically secured at both tray handles (two MuJoCo
weld constraints). Nothing kinematic steers the tray or ball. The two desired
slopes drive only the arm servos via a rigid-body transform and inverse
kinematics. The training expert is callable separately and never used by step().
"""
from collections import deque
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

import rig

LABELS = ['前沿下倾', '左沿下倾']
CENTER = np.array([.35, 0., .57])
RADIUS = .026
GRIP = .604
PITCH_LIMIT = .14
GOAL = .042


def xyz(vec):
    return ' '.join(f'{x:.10g}' for x in vec)


def scene():
    root = rig.scene()
    world = root.find('worldbody')
    asset = root.find('asset')
    palette = {
        'deck': '.055 .225 .27', 'side': '.022 .065 .105', 'silver': '.56 .70 .74',
        'mint': '.06 .85 .60', 'line': '.78 .98 .91', 'grid': '.105 .34 .37',
        'trim': '.12 .51 .60', 'grip': '.09 .12 .14', 'orange': '1 .266 .012',
        'cream': '1 .91 .46',
    }
    for name, rgb in palette.items():
        ET.SubElement(asset, 'material', name='tray_'+name, rgba=rgb+' 1',
                      shininess='.42', specular='.38' if name in ('silver','orange') else '.12',
                      emission='.17' if name in ('mint','line','orange') else '0')
    tray = ET.SubElement(world, 'body', name='tray', pos=xyz(CENTER))
    ET.SubElement(tray, 'freejoint', name='tray_joint')
    ET.SubElement(tray, 'inertial', mass='.55', pos='0 0 -.004', diaginertia='.019 .008 .026')
    def part(material, pos, size, kind='box', name=None, **attrs):
        if name:
            attrs.update(name=name, friction='.8 .001 .0001', solref='.004 1')
        else:
            attrs.update(contype='0', conaffinity='0')
        ET.SubElement(tray, 'geom', type=kind, size=xyz(size), pos=xyz(pos),
                      material='tray_'+material, **attrs)

    part('side', (0,0,-.013), (.202,.289,.009))
    part('silver', (0,0,-.008), (.203,.290,.002))
    part('deck', (0,0,-.003), (.199,.286,.003), name='tray_deck')
    # Distinct corner brackets and etched polar markings have no contact.
    for sign in (-1,1):
        part('side', (.197*sign,0,.008), (.006,.29,.013), name='tray_x'+str(sign))
        part('side', (0,.284*sign,.008), (.191,.006,.013), name='tray_y'+str(sign))
        part('silver', (.197*sign,0,.0215), (.005,.29,.0005))
        part('silver', (0,.284*sign,.0215), (.191,.005,.0005))
        part('mint', (.185*sign,0,.00005), (.001,.272,.00005))
        part('mint', (0,.272*sign,.00005), (.186,.001,.00005))
        part('trim', (0,.314*sign,-.015), (.044,.034,.006))
        part('silver', (0,.325*sign,.006), (.015,.024,.021))
        part('grip', (0,.325*sign,.051), (.0098,.022,.024), name='handle_'+str(sign))
        part('mint', (0,.325*sign,.0755), (.0098,.022,.0005))
        for s in (-1,1):
            part('trim', (.177*s,.285*sign,.009), (.021,.007,.014))
            part('silver', (.177*s,.285*sign,.024), (.003,.001), 'cylinder')
    for r,width,n,mat in ((GOAL,.0024,56,'mint'),(.052,.0009,64,'line'),
                          (.114,.00068,64,'grid'),(.167,.00068,84,'grid')):
        for i in range(n):
            if mat=='grid' and i%2:
                continue
            a = i*2*np.pi/n
            part(mat, (r*np.cos(a),r*np.sin(a),.00008), (width,r*np.pi/n+.0002,.00006),
                 euler=xyz([0,0,a]))
    for i in range(4):
        a = i*np.pi/2
        part('line', (.071*np.cos(a),.071*np.sin(a),.00008), (.010,.00125,.00006),
             euler=xyz([0,0,a]))
    part('mint', (0,0,.00008), (.006,.00006), 'cylinder')
    ball = ET.SubElement(world,'body', name='ball', pos=xyz(CENTER+[0,0,RADIUS]))
    ET.SubElement(ball, 'freejoint', name='ball_joint')
    inertia = .4 * .062 * RADIUS**2
    ET.SubElement(ball, 'inertial', pos='0 0 0', mass='.062', diaginertia=xyz([inertia]*3))
    ET.SubElement(ball, 'geom', name='ball', type='sphere', size=xyz([RADIUS]),
                  material='tray_orange', friction='.8 .001 .0001', solref='.004 1')
    # A contrasting painted stripe makes the ball's rotation visible.
    ET.SubElement(ball,'geom', type='cylinder', size=xyz([RADIUS+.00007,.0017]),
                  material='tray_cream', contype='0', conaffinity='0')
    eq = ET.SubElement(root,'equality')
    for sign,arm in ((1,'L'),(-1,'R')):
        ET.SubElement(eq,'weld', name='tray_'+arm, body1='tray', body2=arm+'_4C2_base_link',
                      relpose=xyz([0,sign*.325,.19,0,.707106781,-sign*.707106781,0]),
                      solref='.004 1', solimp='.99 .999 .001', torquescale='.16')
    return rig.build(root)


class Task:
    dim = 2
    dt = .025
    horizon = 240
    camera = (155, -26, 2.68, [.2, .0, .54])

    def __init__(self):
        self.m, self.d = scene()
        self.solvers = [rig.IK(self.m, side) for side in 'LR']
        self.tray = self.d.body('tray')
        self.ball = self.d.body('ball')
        self.substeps = round(self.dt / self.m.opt.timestep)
        self.history = deque(maxlen=4)
        q = np.asarray(rig.SEEDS['pick']['q'][0])
        self.q0 = np.stack([q, -q])
        self.hands = np.array([[0,.325,.06], [0,-.325,.06]])
        self.rotations = np.array([[[0,-1,0],[-1,0,0],[0,0,-1]],
                                   [[0,1,0],[1,0,0],[0,0,-1]]])
        self.pose = self.d.qpos[26:33]
        self.ball_pose = self.d.qpos[33:40]

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        mj.mj_resetData(self.m,self.d)
        self.commands = self.q0.copy()
        self.d.qpos[:26].reshape(2,13)[:,:7] = self.commands
        self.d.qpos[:26].reshape(2,13)[:,7:] = GRIP
        self.d.ctrl.reshape(2,8)[:,:7] = self.commands
        self.d.ctrl.reshape(2,8)[:,7] = GRIP
        self.pose[:] = [*CENTER,1,0,0,0]
        angle = rng.uniform(-np.pi, np.pi)
        x = .122*np.cos(angle)
        y = .204*np.sin(angle)
        v = rng.uniform(-.12,.12,size=2)
        self.ball_pose[:] = [*(CENTER+[x,y,RADIUS+.00005]),1,0,0,0]
        self.d.qvel[-6:] = [*v,0,-v[1]/RADIUS,v[0]/RADIUS,0]
        mj.mj_forward(self.m,self.d)
        self.t = self.stable = 0
        self.tilt = np.zeros(2)
        self.history.clear()
        self.last = np.zeros(2)
        self.error = np.hypot(x,y)
        return self._observe()

    def _observe(self):
        # Ideal rectified image of the tray plane, at two pixels/mm. The network
        # receives the measured pixel displacement, its finite difference and
        # the current commanded slopes. No world-coordinate velocity or time.
        local = self.tray.xmat.reshape(3,3).T @ (self.ball.xpos-self.tray.xpos)
        uv = np.rint(local[:2]*2000)
        self.history.append(uv)
        self.pixel_velocity = (uv-self.history[0])/(max(len(self.history)-1,1)*self.dt)
        self.uv = uv
        return np.r_[uv/400, self.pixel_velocity/800, self.tilt].astype(np.float32)

    def expert(self):
        """Offline demonstration only. Stabilizing feedback on pixel measurements."""
        return np.clip(-(.005*self.uv+.00225*self.pixel_velocity), -1.,1.)

    def _apply(self, action):
        # A shared kinematic adapter converts the learned roll/pitch command
        # to consistent wrist targets. It has no access to the ball or goal.
        self.tilt += np.clip(.30*(action-self.tilt),-.13,.13)
        x,y = self.tilt*PITCH_LIMIT
        sx,sy = np.sin([x,y])
        cx,cy = np.cos([x,y])
        r = np.array([[cx,-sx*sy,sx*cy],[0,cy,sy],[-sx,-cx*sy,cx*cy]])
        for j, ik in enumerate(self.solvers):
            self.commands[j] = ik.solve(self.commands[j], CENTER+r@self.hands[j],
                                        r@self.rotations[j], iterations=3)
        self.d.ctrl.reshape(2,8)[:,:7] = self.commands

    def step(self,action):
        a = np.clip(np.asarray(action).reshape(2),-1.,1.)
        self._apply(a)
        mj.mj_step(self.m,self.d,nstep=self.substeps)
        mj.mj_forward(self.m,self.d)
        self.t += 1
        obs = self._observe()
        speed = np.linalg.norm(self.pixel_velocity)*.0005
        error = np.linalg.norm(self.uv)*.0005
        z = self.tray.xmat.reshape(3,3)[:,2] @ (self.ball.xpos-self.tray.xpos)
        on_deck = abs(z-RADIUS)<.001
        settled = error<GOAL and speed<.035 and on_deck
        self.stable = self.stable+1 if settled else 0
        success = self.stable>=48
        lost = z<-.015 or z>.15 or np.any(np.abs(self.uv)>[410,600])
        done = success or lost or self.t>=self.horizon
        reward = (18*(self.error-error) + .09*float(settled) -.006
                  -.009*np.sum((a-self.last)**2) -.001*np.sum(a*a)
                  +5.*float(success)-2.*float(lost))
        self.error = error
        self.last = a.copy()
        stage = 3 if success else 2 if settled else 1 if error<GOAL else 0
        return obs,float(reward),bool(done),dict(
            success=bool(success),stage=stage,error_mm=float(error*1000),
            speed_mm_s=float(speed*1000),stable_s=float(self.stable*self.dt),
            tilt_deg=float(np.degrees(np.arccos(np.clip(self.tray.xmat[8],-1,1)))),
            on_deck=bool(on_deck),lost=bool(lost))
