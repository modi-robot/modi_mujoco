"""CoArm7 | Dual conveyor colour routing, with two independent friction grasps.

The two parts are free rigid bodies from reset through final settling. The
belt drive is a sliding surface. The moving tread marks are decoration only.
Only the offline recorder calls Task.expert; no oracle is queried by step.
"""
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

import rig

LABELS = ['左 X+', '左 Y+', '左升', '左合', '右 X+', '右 Y+', '右升', '右合']
Y_FEED = .270
Y_TRAY = .478
FEED = .496
TRAY = .478
XC = np.array([.216, .368])
SIGNS = np.array([1., -1.])
COLORS = ('1 .076 .034 1', '.025 .404 1 1')
DARK = '.066 .096 .147 1'
RAIL = '.212 .280 .378 1'
ALUM = '.65 .715 .79 1'
YELLOW = '1 .65 .024 1'
GHOST = dict(contype='0', conaffinity='0')
SCALE = np.array([.155, .18, .16, 1.0])


def vec(values):
    return ' '.join(f'{v:.7g}' for v in values)


def geom(owner, color, pos, dims, shape='box', physical=False, **kw):
    if not physical:
        kw.update(GHOST)
    ET.SubElement(owner, 'geom', type=shape, size=vec(np.array(dims)*.5),
                  pos=vec(pos), rgba=color, **kw)


def stand(world, x, y, w, l, height):
    geom(world, RAIL, (x, y, height-.018), (w,l,.036))
    for i in (-1., 1.):
        for j in (-1., 1.):
            u, v = x+i*(w*.5-.027), y+j*(l*.5-.027)
            geom(world, ALUM, (u,v,(height-.026)/2), (.029,.029,height-.048))
            geom(world, RAIL, (u+.0145,v,(height-.026)/2), (.001,.006,height-.054))
            geom(world, DARK, (u,v,.003), (.042,.02), 'cylinder')
        geom(world, RAIL, (x,y+i*(l*.5-.027),.100), (w-.054,.019,.025))


def belt(world, side, y):
    top = FEED
    # Flush physical surface. The box is long enough for the whole drive
    # excursion, and ends under the two outboard rails in Y.
    support = ET.SubElement(world, 'body', name=f'belt_{side}', pos=vec([.414,y,top-.010]))
    ET.SubElement(support, 'joint', type='slide', axis='-1 0 0', limited='false')
    ET.SubElement(support, 'inertial', pos='0 0 0', mass='80', diaginertia='.23 3 3')
    geom(support, '0 0 0 0', (0,0,0), (.66,.174,.02), name=f'surface_{side}',
         physical=True, friction='1.0 .005 .0001', solref='.003 1')
    stand(world, .42,y,.432,.168,top-.017)
    geom(world, '.075 .132 .166 1', (.42,y,top-.009), (.53,.172,.018))
    tread = ET.SubElement(world,'body',name=f'tread_{side}',mocap='true',pos=vec([.42,y,top]))
    for k in range(12):
        x = (k-5)*.04
        geom(tread, RAIL,(x,0,.00004),(.0015,.172,.00008))
        for sign in (-1,1):
            geom(tread,YELLOW,(x,sign*.070,.00007),(.005,.025,.00014))
    for sign in (-1,1):
        v = y+sign*.092
        geom(world, RAIL,(.42,v,top-.022),(.54,.012,.041))
        geom(world, ALUM,(.42,v,top-.002),(.54,.012,.004))
        geom(world, '.012 .61 .61 1',(.42,v+sign*.0062,top-.015),(.528,.001,.005))
        for color, size in ((ALUM,(.038,.176)),(RAIL,(.030,.199)),(YELLOW,(.020,.202)),(DARK,(.010,.204))):
            geom(world,color,(.685 if sign>0 else .155,y,top-.019),size,'cylinder',euler='1.570796 0 0')


def bins(world, i):
    y=SIGNS[i]*Y_TRAY
    stand(world,.292,y,.315,.169,TRAY-.01)
    for j,(x,color) in enumerate(zip(XC,COLORS)):
        body=ET.SubElement(world,'body',pos=vec((x,y,TRAY)))
        geom(body, color, (0,0,-.005), (.144,.158,.010), physical=True,
             name=f'liner_{i}_{j}', solref='.006 1',friction='1 .01 .0001')
        for s in (-1,1):
            geom(body, color, (s*.069,0,.023), (.006,.158,.046), physical=True)
            geom(body, color, (0,s*.076,.023), (.132,.006,.046), physical=True)
            geom(body, color, (s*.069,0,.046), (.011,.158,.006))
            geom(body, color, (0,s*.076,.046), (.132,.010,.006))
            geom(body, DARK, (.0721,s*.049,.022),(.0004,.023,.005))
            geom(body, '.93 .94 .96 1',(.0721,0,.022),(.0005,.044,.016))


def model():
    root = rig.scene()
    world = root.find('worldbody')
    for i,side in enumerate('LR'):
        belt(world,side,SIGNS[i]*Y_FEED)
        bins(world,i)
    for j,color in enumerate(COLORS):
        part=ET.SubElement(world,'body',name=f'part_{j}',pos=vec([.34,SIGNS[j]*Y_FEED,FEED+.03]))
        ET.SubElement(part,'freejoint')
        ET.SubElement(part,'inertial',pos='0 0 0', mass='.055', diaginertia='.000028 .000024 .000019')
        geom(part,color,(0,0,0),(.040,.050,.060),name=f'cargo_{j}',physical=True,
             friction='1.2 .008 .0001',solref='.003 1')
        geom(part,'.98 .985 .99 1',(0,0,.0301),(.027,.026,.0002))
        for k in range(5):
            geom(part,DARK,(0,.004*(k-2),.0303),(.018,.001 if k%2 else .002,.0002))
        for s in (-1,1):
            geom(part,DARK,(s*.0201,0,-.022),(.0002,.050,.003))
    return rig.build(root)


class Task:
    dim, horizon, dt = 8, 148, .04
    camera = (160, -23, 2.88, [.285,0.,.49])

    def __init__(self):
        self.m, self.d = model()
        self.ik = [rig.IK(self.m,side) for side in 'LR']
        q = np.array(rig.SEEDS['pick']['q'][0])
        self.origin = np.array([[.308,y,.642,.065] for y in SIGNS*Y_FEED])
        self.R = [f.pose(a)[1] for f,a in zip(self.ik,[q,-q])]
        self.initial = np.array([f.solve(a,p[:3],r,24)
                                 for f,a,p,r in zip(self.ik,[q,-q],self.origin,self.R)])
        self.substeps = round(self.dt/self.m.opt.timestep)
        self.grips = np.array([self.m.joint(f'{s}_4C2_r_1_joint').qposadr[0] for s in 'LR'])
        self.cargo = np.array([self.m.geom(f'cargo_{i}').id for i in range(2)])
        self.liner = np.array([[self.m.geom(f'liner_{i}_{j}').id for j in range(2)] for i in range(2)])
        self.pad = np.zeros(self.m.ngeom,dtype=int)
        for side in 'LR':
            for finger,code in zip('lr',[1,2]):
                for link in '34':
                    self.pad[self.m.geom(f'{side}_4C2_{finger}_{link}').id] = code

    def reset(self, seed):
        d, m = self.d, self.m
        mj.mj_resetData(m,d)
        rng = np.random.default_rng(seed)
        self.freq = rng.uniform(.031,.041,size=2)
        self.order = rng.permutation(2)
        self.X = .291 + 1.39*self.freq + rng.uniform(-.004,.004,size=2)
        self.Y = SIGNS*Y_FEED+rng.uniform(-.0025,.0025,size=2)
        self.goal = np.column_stack((XC[self.order], SIGNS*Y_TRAY, np.full(2,TRAY+.03)))
        self.cmd = self.origin.copy()
        for i,j in enumerate(self.order):
            d.qpos[i*13:i*13+7]=self.initial[i]
            d.qpos[i*13+7:i*13+13]=self.origin[i,3]
            d.ctrl[i*8:i*8+7]=self.initial[i]
            d.ctrl[i*8+7]=self.origin[i,3]
            d.qpos[28+j*7:31+j*7] = [self.X[i],self.Y[i],FEED+.03002]
            d.qvel[28+j*6] = -self.freq[i]
        d.qvel[26:28]=self.freq
        mj.mj_forward(m,d)
        self.t = self.stable = 0
        self.picked = np.zeros(2,bool)
        self.carried = np.zeros(2,bool)
        self.best = np.zeros(2)
        self.last = np.zeros((2,4))
        self.stage=0
        return self.observe()

    def positions(self):
        return self.d.qpos[28:].reshape(2,7)[self.order,:3]

    def observe(self):
        # Ideal wrist colour detections and a quantized 2D image projection.
        # No depth, world coordinates, elapsed time or task phase in the state.
        tcp=np.array([f.pose(self.d.qpos[i*13:i*13+7])[0] for i,f in enumerate(self.ik)])
        xyz=self.positions()-tcp
        uv=np.rint(256*xyz[:,:2]/np.maximum(.055,.13-xyz[:,2:]))/256.
        uv=np.clip(uv,-.45,.45)
        measured=np.column_stack((tcp,self.d.qpos[self.grips]))
        state=np.column_stack(((self.cmd-self.origin)/[.1,.2,.12,.36],
                              (measured-self.origin)/[.1,.2,.12,.36],
                              self.last,uv*2,2*self.order-1))
        return state.flatten().astype(np.float32)

    def step(self, action):
        action = np.clip(np.asarray(action).reshape(2,4),-1.,1.)
        self.t+=1
        self.cmd += self.dt*SCALE*action
        self.cmd = np.clip(self.cmd,[.175,-.55,.519,.01],[.406,.55,.666,.405])
        d,m=self.d,self.m
        for i,f in enumerate(self.ik):
            q=d.ctrl[i*8:i*8+7]
            q[:]=f.solve(q,self.cmd[i,:3],self.R[i],3)
            d.ctrl[i*8+7]=self.cmd[i,3]
        d.qvel[26:28]=self.freq
        mj.mj_step(m,d,nstep=self.substeps)
        d.mocap_pos[:,0]=.42-d.qpos[26:28]%.04
        finger = np.zeros(2,int)
        correct = np.zeros(2,bool)
        for a,b in d.contact.geom:
            for i,j in enumerate(self.order):
                if a==self.cargo[j] or b==self.cargo[j]:
                    other = b if a==self.cargo[j] else a
                    finger[i] |= self.pad[other]
                    correct[i] |= other == self.liner[i,j]
        pos=self.positions()
        self.picked |= finger==3
        self.carried |= (finger==3)&(pos[:,2]>FEED+.073)
        settled=np.linalg.norm(d.qvel[28:].reshape(2,6)[self.order,:3],axis=1)<.03
        released=(finger==0)&(d.qpos[self.grips]<.25)
        good=correct & self.carried & released & settled
        self.stable=self.stable+1 if good.all() else 0
        success=self.stable>=17
        drop=bool((pos[:,2] < TRAY-.05).any())
        reach=np.linalg.norm(pos-self.cmd[:,:3],axis=1)
        dist=np.linalg.norm(pos-self.goal,axis=1)
        score = np.exp(-reach*25) + self.picked*2. + self.carried*(3.+4.*np.exp(-dist*8)) + good*3.
        reward = np.maximum(0,score-self.best).sum() + success*12. - .01 - 3.*drop
        reward -= .01*np.square(action-self.last).mean()+.002*np.square(action).mean()
        self.last=action.copy()
        self.best=np.maximum(score,self.best)
        self.stage=max(self.stage,int(self.picked.all())+int(self.carried.all())+
                       int(self.carried.all() and (dist<.115).all())+int(good.all())+int(success))
        info=dict(success=bool(success),stage=int(self.stage),red_left=bool(self.order[0]==0),
                  picked=int(self.picked.sum()),carried=int(self.carried.sum()),sorted=int(good.sum()))
        return self.observe(),float(reward),bool(success or drop or self.t>=self.horizon),info

    def expert(self):
        """Offline teacher. Compute a distinct trajectory for each new belt reset."""
        target=self.origin.copy()
        t=(self.t+1)*self.dt
        def s(a,b):
            x=np.clip((t-a)/(b-a),0.,1.)
            return x*x*(3.-2.*x)
        descent=s(0.,1.2)
        lift=s(1.38,2.46)
        horizontal=s(1.96,3.82)
        lower=s(3.37,4.16)
        retract=s(4.22,4.95)
        intercept=self.X-self.freq*min(t+.035,1.39)
        target[:,0]+=(intercept-target[:,0])*s(0.,.68)+(self.goal[:,0]-intercept)*horizontal
        target[:,1]+=(self.Y-target[:,1])*descent+(self.goal[:,1]-self.Y)*horizontal
        target[:,2]+=-.109*descent+.098*lift-.077*lower+.074*retract
        target[:,3]+=.331*(s(.96,1.50)-s(3.93,4.48))
        return np.clip((target-self.cmd)/self.dt/SCALE,-1,1).flatten().astype(np.float32)
