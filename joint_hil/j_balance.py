"""Joint-level CoArm7 tray task. Both objects are free dynamic bodies.

The reset starts with the jaws open around the two handles. A physical
stand carries the tray until the fingers actually lift it. Only the
offline demonstration method uses IK. Joint servos never receive a pose
target for either the tray or the ball.
"""
from collections import deque
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

import rig

LABELS = [f'{side}_{j}' for side in 'LR' for j in ('J1','J2','J3','J4','J5','J6','J7','grip')]
CENTER = np.array([.35, 0., .50])
RADIUS = .026
GOAL = .042
OPEN = .502
GRIP = .638
LIFT = .070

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

    part('side', (0,0,-.013), (.202,.289,.009), name='tray_bottom')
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
    support_z = CENTER[2] - .022
    for sign in (-1,1):
        for x in (.24,.46):
            ET.SubElement(world,'geom',type='box',pos=xyz([x,.145*sign,(support_z-.028)/2]),
                          size=xyz([.016,.016,(support_z-.028)/2]),material='tray_silver')
        ET.SubElement(world,'geom',type='box',pos=xyz([.35,.145*sign,support_z-.014]),
                      size='.15 .020 .014',material='tray_side',name=f'stand_{sign}')
    return rig.build(root)


class Task:
    dim = 16
    dt = .025
    horizon = 280
    camera = (155, -26, 2.68, [.2, .0, .54])

    def __init__(self):
        self.m, self.d = scene()
        m,d=self.m,self.d
        assert m.nu == self.dim and not np.any(m.eq_type == mj.mjtEq.mjEQ_WELD)
        self.tray,self.ball=d.body('tray'),d.body('ball')
        self.substeps=round(self.dt/m.opt.timestep)
        self.history=deque(maxlen=4)
        self.read=m.actuator_trnid[:,0].copy()
        self.rate=np.tile([1.14, .88, .7, 1.5, 1.0, 1.6, 1.3, 1.2], 2)
        self.low,self.high=m.actuator_ctrlrange.T.copy()
        self.solvers=[rig.IK(m, side) for side in 'LR']
        self.hands=np.array([[0,.325,.06],[0,-.325,.06]])
        self.rotations=np.array([[[0,-1,0],[-1,0,0],[0,0,-1]],
                                 [[0,1,0],[1,0,0],[0,0,-1]]])
        q=np.asarray(rig.SEEDS['pick']['q'][0])
        self.q0=np.stack([s.solve(a,CENTER+p,r,25) for s,a,p,r in zip(
            self.solvers,(q,-q),self.hands,self.rotations)])
        self.neutral=np.column_stack((self.q0,np.full(2,OPEN))).ravel()
        self.span=np.tile([.525,.35,.24,.44,.42,.6,.50,.24],2)
        self.pad_pairs={}
        for i,(side,sign) in enumerate(zip('LR',(1,-1))):
            h=m.geom(f'handle_{sign}').id
            for j,jaw in enumerate('lr'):
                for link in '34':
                    pad=m.geom(f'{side}_4C2_{jaw}_{link}').id
                    self.pad_pairs[tuple(sorted((h,pad)))]=2*i+j
        self.ball_pair=tuple(sorted([m.geom('tray_deck').id,m.geom('ball').id]))
        self.force=np.empty(6)

    def reset(self,seed):
        rng=np.random.default_rng(seed)
        m,d=self.m,self.d
        mj.mj_resetData(m,d)
        joints=d.qpos[:26].reshape(2,13)
        joints[:,:7]=self.q0
        joints[:,7:]=OPEN
        d.ctrl[:]=d.qpos[self.read]
        angle=rng.uniform(-np.pi,np.pi)
        x=.122*np.cos(angle)
        y=.204*np.sin(angle)
        v=rng.uniform(-.12,.12,size=2)
        d.qpos[26:33]=[*CENTER,1,0,0,0]
        d.qpos[33:40]=[*(CENTER+[x,y,RADIUS+.00005]),1,0,0,0]
        d.qvel[-6:]=[*v,0,-v[1]/RADIUS,v[0]/RADIUS,0]
        mj.mj_forward(m,d)
        self.t=self.stable=0
        self.best_stable=0
        self.history.clear()
        self.last=np.zeros(16)
        self.error=np.hypot(x,y)
        self.best=0.
        self.stage=0
        self.peak=0.
        return self._observe()

    def _observe(self):
        # Idealized rectified tray pixels, velocity by finite difference.
        local=self.tray.xmat.reshape(3,3).T@(self.ball.xpos-self.tray.xpos)
        self.uv=np.rint(local[:2]*2000)
        self.history.append(self.uv)
        self.pixel_velocity=(self.uv-self.history[0])/(max(len(self.history)-1,1)*self.dt)
        q=self.d.qpos[self.read]
        # Wrist heights are forward kinematics of the encoders. The constant
        # reference is the reset plane, never the moving tray or ball pose.
        self.height=np.mean([self.d.body(s+'_4C2_base_link').xpos[2] for s in 'LR'])-.19-CENTER[2]
        self.aperture=float(np.mean(q[[7,15]]))
        return np.r_[self.uv/400,self.pixel_velocity/800,self.height*10,
                     (self.aperture-OPEN)*7,self.last].astype(np.float32)

    def _loads(self):
        d=self.d
        loads=np.zeros(4)
        ball=False
        for j,c in enumerate(d.contact):
            key=tuple(sorted((c.geom1,c.geom2)))
            if key==self.ball_pair:
                ball=True
            elif key in self.pad_pairs:
                mj.mj_contactForce(self.m,d,j,self.force)
                loads[self.pad_pairs[key]]+=self.force[0]
        self.peak=max(self.peak,float(loads.max()))
        return loads,ball

    def manual_action(self,delta):
        step=self.rate*self.dt*np.asarray(delta).reshape(16)
        return np.clip((self.d.ctrl+step/.245-self.neutral)/self.span,-1,1).astype(np.float32)

    def step(self,action):
        a=np.asarray(action,dtype=float).reshape(16).clip(-1.,1.)
        d,m=self.d,self.m
        # Sixteen independent joint setpoints around reset. The same
        # low-pass and motor slew limits apply regardless of tray state.
        target=np.clip(self.neutral+self.span*a,self.low,self.high)
        d.ctrl[:]+=np.clip(.245*(target-d.ctrl),-self.rate*self.dt,self.rate*self.dt)
        mj.mj_step(m,d,nstep=self.substeps)
        mj.mj_forward(m,d)
        self.t+=1
        delta=np.mean((a-self.last)**2)
        self.last=a.copy()
        obs=self._observe()
        loads,ball_contact=self._loads()
        held=bool(loads.min()>.2)
        lift=self.tray.xpos[2]-CENTER[2]
        xy=self.tray.xpos[:2]-CENTER[:2]
        tilt=float(np.arccos(np.clip(self.tray.xmat[8],-1.,1.)))
        support_free=lift-.20*abs(self.tray.xmat[6])-.29*abs(self.tray.xmat[7])>.004
        raised=bool(held and lift>.040 and support_free)
        speed=.0005*np.linalg.norm(self.pixel_velocity)
        error=.0005*np.linalg.norm(self.uv)
        z=self.tray.xmat.reshape(3,3)[:,2]@(self.ball.xpos-self.tray.xpos)
        on_deck=bool(ball_contact and abs(z-RADIUS)<.001)
        stable=raised and error<GOAL and speed<.035 and on_deck and tilt<.10
        self.stable=self.stable+1 if stable else 0
        success=self.stable>=48
        lost=bool(z<-.015 or z>.15 or np.any(np.abs(self.uv)>[410,600]) or
                  lift<-.024 or np.linalg.norm(xy)>.11 or tilt>.42)
        stage=5 if success else 4 if stable else 3 if raised and error<GOAL else 2 if raised else int(held)
        self.stage=max(self.stage,stage)
        progress=.45*np.sum(np.minimum(loads/2,1))+4.*np.clip(lift/LIFT,0.,1.)*held
        # 只奖励最长连续稳定时间的新增部分，短暂失稳再回圈不会反复加分。
        new_hold=max(0,self.stable-self.best_stable)
        self.best_stable=max(self.best_stable,self.stable)
        reward=(max(0.,progress-self.best)+18*(self.error-error)+.09*new_hold-.006
                -.025*delta-.002*np.mean(a*a)-.001*np.maximum(loads-20,0.).sum()
                +5.*success-2.*lost)
        self.best=max(self.best,float(progress))
        self.error=error
        return obs,float(reward),bool(success or lost or self.t>=self.horizon),dict(
            success=bool(success),stage=int(self.stage),error_mm=float(error*1000),
            speed_mm_s=float(speed*1000),stable_s=float(self.stable*self.dt),
            tilt_deg=float(np.degrees(tilt)),on_deck=on_deck,lost=lost,
            held=held,lift_mm=float(1000*lift),load_N=loads.tolist(),peak_N=self.peak)

    def expert(self):
        # For offline data collection only. The output is in the same
        # normalized joint motor space as online actions.
        c=self.d.ctrl.reshape(2,8)
        lift=LIFT*np.clip((self.aperture-.60)/.008,0,1)
        tilt=np.clip(-.00045*self.uv-.00022*self.pixel_velocity,-.10,.10)
        x,y=tilt*np.clip((self.height-.042)/.02,0,1)
        sx,sy=np.sin([x,y])
        cx,cy=np.cos([x,y])
        r=np.array([[cx,-sx*sy,sx*cy],[0,cy,sy],[-sx,-cx*sy,cx*cy]])
        dest=c.copy()
        for i,ik in enumerate(self.solvers):
            aim=CENTER+[0.,0.,lift]+r@self.hands[i]
            dest[i,:7]=ik.solve(self.q0[i],aim,r@self.rotations[i],9)
        dest[:,7]=GRIP
        return ((dest.ravel()-self.neutral)/self.span).clip(-1,1).astype(np.float32)
