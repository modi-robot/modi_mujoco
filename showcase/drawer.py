"""Contact-only cabinet manipulation with the left CoArm7.

The slide has no actuator. The policy requests wrist X/Z speed and finger
speed. The same low-level, fixed-orientation IK drives the real MJCF joints
during demonstration collection, autonomous learning and manual correction.
"""
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

import rig

LABELS = ['向柜体前进 X+', '抬起 Z+', '闭合夹爪']
FRONT, Y, HEIGHT = .470, .345, .565
HANDLE_X = FRONT - .078
ORIENTATION = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])


def cabinet(root):
    world, assets = root.find('worldbody'), root.find('asset')
    colors = {
        'frame': '.076 .108 .146', 'drawer': '.189 .261 .337', 'edge': '.38 .48 .57',
        'graphite': '.033 .052 .074', 'metal': '.64 .73 .78', 'orange': '.98 .36 .045',
        'liner': '.046 .153 .178', 'cyan': '.055 .61 .66', 'label': '.82 .87 .88',
    }
    for name, color in colors.items():
        specular = '.52' if name == 'metal' else '.17'
        ET.SubElement(assets, 'material', name='dr_'+name, rgba=color+' 1',
                      shininess='.43', specular=specular)

    def piece(body, pos, size, mat, collision=False, **kw):
        shape = kw.pop('type', 'box')
        if not collision:
            kw.update(contype='0', conaffinity='0')
        ET.SubElement(body, 'geom', type=shape, material='dr_'+mat,
                      pos=' '.join(str(v) for v in pos),
                      size=' '.join(str(v/2) for v in size), **kw)

    case = ET.SubElement(world, 'body', name='cabinet', pos=f'{FRONT} {Y} 0')
    # Open upper compartment. The lower stacks are fixed tool drawers.
    piece(case, (.152, 0, .038), (.29,.292,.034), 'graphite', True)
    piece(case, (.15, 0, .264), (.289,.30,.422), 'frame', True)
    piece(case, (.295, 0, .562), (.014,.30,.175), 'frame', True)
    piece(case, (.146,0,.65), (.316,.329,.019), 'graphite', True)
    piece(case, (.146,0,.660), (.307,.32,.004), 'metal')
    for sign in (-1,1):
        for x in (.04,.263):
            piece(case,(x,sign*.118,.007),(.045,.028),'graphite',type='cylinder')
            piece(case,(x,sign*.118,.018),(.039,.013),'edge',type='cylinder')
        piece(case, (.15,sign*.153,.344), (.305,.014,.595), 'frame', True)
        piece(case, (.151,sign*.16,.344), (.247,.003,.534), 'drawer')
        piece(case, (.006,sign*.161,.345), (.01,.004,.577), 'orange')
        piece(case, (.010,sign*.146,.344), (.028,.008,.589), 'edge')
        for j in range(7):
            piece(case,(.154,sign*.162,.55-j*.013),(.123,.003,.005),'graphite')
    for i in range(3):
        z = .128 + .138*i
        piece(case,(-.003,0,z),(.015,.282,.128),'drawer',True)
        piece(case,(-.011,0,z+.055),(.003,.273,.006),'edge')
        piece(case,(-.023,0,z+.019),(.027,.151,.025),'graphite',True)
        piece(case,(-.037,0,z+.024),(.003,.146,.011),'metal')
        piece(case,(-.012,.098,z-.031),(.003,.050,.019),'label')
        for j in range(i+1):
            piece(case,(-.014,.112-j*.010,z-.031),(.002,.006,.009),'frame')

    part = ET.SubElement(world,'body',name='tool_drawer',pos=f'{FRONT} {Y} {HEIGHT}')
    ET.SubElement(part,'inertial',pos='.117 0 -.034',mass='1.1',diaginertia='.01 .01 .016')
    ET.SubElement(part,'joint',name='slide',type='slide',limited='true',range='0 .177',
                  axis='-1 0 0',damping='5',frictionloss='.8',solreflimit='.005 1')
    # Cabinet and drawer slide surfaces have a designed clearance. The
    # prismatic joint models the rail bearings including Coulomb resistance.
    piece(part,(-.004,0,0),(.014,.279,.139),'drawer',True,name='front')
    piece(part,(-.012,0,.059),(.003,.27,.009),'orange')
    piece(part,(.133,0,-.064),(.26,.267,.011),'frame',True)
    piece(part,(.261,0,-.009),(.011,.27,.11),'drawer',True)
    piece(part,(.13,0,-.056),(.246,.254,.007),'liner')
    for s in (-1,1):
        piece(part,(.132,s*.13,-.009),(.261,.010,.11),'drawer',True)
        piece(part,(.132,s*.136,-.006),(.24,.004,.021),'metal')
        piece(part,(.132,s*.138,-.006),(.23,.001,.006),'graphite')
        piece(part,(.132,s*.13,.047),(.263,.011,.003),'edge')
        piece(part,(-.018,s*.078,0),(.015,.035,.05),'graphite',True)
        piece(part,(-.051,s*.078,0),(.07,.021,.022),'metal',True)
        piece(part,(-.078,s*.078,0),(.029,.024,.032),'graphite',True)
        piece(part,(-.093,s*.078,0),(.012,.003),'metal',type='cylinder',euler='0 1.570796 0')
    piece(part,(-.078,0,0),(.024,.132,.029),'orange',True,name='handle',
          friction='1.2 .01 .0001',solref='.003 1')
    for y in (-.054,-.048,.048,.054):
        piece(part,(-.078,y,0),(.0244,.003,.0294),'graphite')
    # Fixed inserts and tool sockets in the moving tray make its depth visible.
    for y in (-.084,0,.084):
        piece(part,(.081,y,-.046),(.133,.078,.015),'graphite')
        for x in (.046,.083,.120):
            piece(part,(x,y,-.031),(.027,.021),'metal',type='cylinder')
            piece(part,(x,y,-.020),(.016,.002),'frame',type='cylinder')
            piece(part,(x,y+.026,-.036),(.020,.005,.003),'cyan')


class Task:
    dim, horizon, dt = 3, 260, .025
    camera = (-64, -25, 2.98, [.28,.17,.5])

    def __init__(self):
        root = rig.scene()
        cabinet(root)
        self.m, self.d = rig.build(root)
        self.ik = rig.IK(self.m, 'L')
        self._pads = [self.m.geom(f'L_4C2_{side}_3').id for side in 'lr']
        self._handle = self.m.geom('handle').id
        self._joint = self.m.joint('slide').id
        self._nstep = round(self.dt/self.m.opt.timestep)
        self._wrist = self.m.body('L_4C2_base_link').id
        self._r = rig.SEEDS['pick_up']['q'][1]
        self._l = rig.SEEDS['pick']['q'][0]
        self._force = np.empty(6)

    def reset(self,seed):
        rng = np.random.default_rng(seed)
        m, d = self.m, self.d
        mj.mj_resetData(m,d)
        m.dof_frictionloss[-1] = rng.uniform(.56,1.12)
        m.dof_damping[-1] = rng.uniform(3.2,6.8)
        self.goal = np.array([rng.uniform(.290,.320), Y, rng.uniform(.650,.678)])
        self.g = rng.uniform(.12,.18)
        q = self.ik.solve(self._l,self.goal,ORIENTATION,iterations=25)
        d.qpos[:13] = np.r_[q,np.full(6,self.g)]
        d.qpos[13:26] = np.r_[self._r,np.full(6,.20)]
        d.qpos[-1] = rng.uniform(.0,.018)
        d.ctrl[:] = d.qpos[m.actuator_trnid[:,0]]
        mj.mj_forward(m,d)
        self.start_slide = float(d.qpos[-1])
        self.steps = self.stage = self.held = self.settled = 0
        self.last = np.zeros(3)
        self.vel = np.zeros(3)
        self.peak = 0.
        self.bad = False
        self.bilateral = 0.
        self.contact = np.zeros(2)
        self.best = 0.
        return self.observe()

    def tcp(self):
        return self.d.xpos[self._wrist]+.13*self.d.xmat[self._wrist].reshape(3,3)[:,2]

    def observe(self):
        # Idealized fixed side camera. Only the 2-D marker projection, no
        # world-space slide state or task phase, is passed to the policy.
        x,y,z = self.d.geom_xpos[self._handle]
        pixel = np.rint(900.*(x-.30)/(y+.50))
        return np.array([*self.d.qpos[:7], self.d.qpos[7]*2- .7,
                         (self.goal[0]-.30)*10, (self.goal[2]-.60)*14,
                         (self.g-.36)*4, pixel/100, *self.vel],dtype=np.float32)

    def _contacts(self):
        self.contact.fill(0.)
        for i,c in enumerate(self.d.contact):
            a,b = map(int,c.geom)
            if a == self._handle:
                a,b = b,a
            if b == self._handle and a in self._pads:
                mj.mj_contactForce(self.m,self.d,i,self._force)
                self.contact[self._pads.index(a)] += self._force[0]
            else:
                self.bad = True
        self.peak = max(self.peak,float(self.contact.max()))

    def step(self,action):
        a = np.clip(np.asarray(action,float),-1,1)
        self.steps += 1
        self.vel += .43*(a-self.vel)
        self.goal[[0,2]] += self.dt*self.vel[:2]*[.18,.15]
        self.goal = np.clip(self.goal,[.20,.30,.535],[.44,.395,.70])
        self.g = np.clip(self.g+self.dt*1.28*self.vel[2],.065,.615)
        self.d.ctrl[:7] = self.ik.solve(self.d.ctrl[:7],self.goal,ORIENTATION,iterations=3)
        self.d.ctrl[7] = self.g
        mj.mj_step(self.m,self.d,nstep=self._nstep)
        self._contacts()
        x = float(self.d.qpos[-1])
        tcp = self.tcp()
        dist = np.linalg.norm(tcp - self.d.geom_xpos[self._handle])
        held = self.contact.min() > .2
        self.held = self.held+1 if held else 0
        if held:
            self.bilateral = max(self.bilateral,x-self.start_slide)
        before = self.stage
        if self.stage==0 and self.held>=3 and x<.036:
            self.stage = 1
        if self.stage==1 and self.bilateral>.130 and x>.15:
            self.stage = 2
        released = self.contact.max()<.02 and self.d.qpos[7]<.275
        if self.stage==2 and released and x>.15:
            self.stage = 3
        stable = released and x>.15 and tcp[2]>HEIGHT+.072 and abs(self.d.qvel[-1])<.015
        self.settled = self.settled+1 if self.stage==3 and stable else 0
        if self.settled>=8 and not self.bad:
            self.stage = 4
        success = self.stage==4
        progress = (max(0.,1.-dist/.17) if before==0 else
                    x/.17 if before==1 else (1.-self.g/.615) if before==2 else
                    np.clip((tcp[2]-HEIGHT)/.09,0.,1.))
        reward = 2.*max(0., progress-self.best) - .005 - .004*np.square(a-self.last).mean()
        self.best = max(self.best,progress)
        if self.stage > before:
            reward += (0.,2.,4.,2.,7.)[self.stage]
            self.best = 0.
        reward -= .001*max(0.,self.contact.max()-18.)
        self.last = a
        if self.bad:
            reward -= 3.
        info = dict(success=bool(success),stage=int(self.stage),open_mm=round(x*1000,2),
                    peak_N=round(self.peak,2),bilateral_mm=round(self.bilateral*1000,2),
                    contact_N=self.contact.round(2).tolist(),collision=self.bad)
        return self.observe(), float(reward), bool(success or self.bad or self.steps>=self.horizon),info

    def expert(self):
        """Offline teacher. Never called by step(), reset() or deployment."""
        x,z = self.goal[[0,2]]
        slide = self.d.qpos[-1]
        target = HANDLE_X-slide
        grip = .145
        if slide < .155:
            if abs(target-x)>.009 and self.g<.3:
                vx = 15*(target-x)
                vz = 11*(HEIGHT+.041-z)
            else:
                vx = 13*(target-x)
                vz = 12*(HEIGHT-z)
                if z < HEIGHT+.010 or self.g>.27:
                    grip = .578
                if self.g>.569:
                    vx = -.67
        else:
            vx = 0.
            vz = 0. if self.g>.265 else 13*(HEIGHT+.104-z)
        return np.clip([vx,vz,3.8*(grip-self.g)],-.88,.88)
