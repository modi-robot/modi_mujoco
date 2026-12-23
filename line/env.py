"""MuJoCo CPU rollouts, parallel native workers and batched Torch observations.

The policy controls the same 16 motors as the physical model. Only resets may
write the free body's state. The feed motor sets belt speed each control tick.
"""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import torch
import mujoco as mj
from mujoco.rollout import Rollout
from model import xml

HERE=Path(__file__).resolve().parent
SIDE=['L','R']
PADS=[s+'_4C2_'+f+'_'+j for s in SIDE for f in 'lr' for j in '34']
SLOT=['slot_floor','slot_x_neg','slot_x_pos','slot_y_neg','slot_y_pos']
MODES=('pick_up','pick','transfer','place_up')


def instrument():
    root=ET.fromstring(xml())
    # Only two frame poses and contact signals. Rewards use the unprojected
    # physics state, never a hidden point or motion target supplied to PPO.
    sensors=ET.SubElement(root,'sensor')
    for side in SIDE:
        for kind in ('framepos','framequat'):
            ET.SubElement(sensors,kind,objtype='xbody',objname=side+'_4C2_base_link')
    for name in PADS+SLOT+['belt']:
        ET.SubElement(sensors,'contact',geom1='board',geom2=name,data='force',
                      reduce='maxforce',num='1')
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))


def rotate(q,v,inverse=False):
    qv=-q[...,1:] if inverse else q[...,1:]
    t=2*torch.linalg.cross(qv,v)
    return v+q[...,:1]*t+torch.linalg.cross(qv,t)


class LineTask:
    def __init__(self,n,device,training,threads):
        self.n,self.device=n,device
        m=self.model=instrument()
        assert (m.nq,m.nv,m.nu,m.nmocap,m.nsensordata)==(34,33,16,1,56)
        self.names=[m.joint(j).name for j in range(26)]
        self.read=m.actuator_trnid[:,0].copy()
        assert m.joint('module_free').qposadr[0]==27 and m.joint('belt_slide').dofadr[0]==26
        self.steps=round(.018/m.opt.timestep)
        self.period=self.steps*m.opt.timestep
        self.data=[mj.MjData(m) for _ in range(threads)]
        self.pool=Rollout(nthread=threads)
        state=mj.mjtState
        self.spec=int(state.mjSTATE_CTRL)|int(state.mjSTATE_MOCAP_POS)|int(state.mjSTATE_MOCAP_QUAT)
        assert mj.mj_stateSize(m,state.mjSTATE_FULLPHYSICS)==1+m.nq+m.nv
        self.states=np.zeros((n,1+m.nq+m.nv))
        self.controls=np.zeros((n,self.steps,23))
        self.controls[:,:,19]=1.
        self.sensor=torch.zeros((n,m.nsensordata))
        self.mode=(torch.arange(n)%8)//2
        self.mode[training:]=0
        self.row=torch.arange(n)
        self.slot=torch.tensor([.35,-.26,.59]).repeat(n,1)
        self.belt_v=torch.zeros(n,3)
        self.lo,self.hi=torch.tensor(m.actuator_ctrlrange.T,dtype=torch.float32)
        self.rate=torch.tensor([.58]*7+[1.95]).repeat(2)
        self.vmax=torch.tensor([3.56]*4+[4.084]*3+[2.]).repeat(2)
        self.cmd=torch.zeros((n,16))
        self.prev=self.cmd.clone()
        self.pad_offset=torch.tensor([0.,0.,.130]).expand(n,2,3)
        self.axis=torch.tensor([[0.,.065,.010],[0.,-.065,.010]]).expand(n,2,3)
        self.edge_offset=torch.tensor([[0.,.085,-.030],[0.,-.085,-.030]]).expand(n,2,3)
        self.inserts=torch.tensor([[0.,.085,0.],[0.,-.085,0.]])
        self.lens=torch.tensor([.055,-.055])[None,:,None]
        self.age=torch.zeros(n,dtype=torch.long)
        self.stage=self.age.clone()
        self.timer=self.age.clone()
        self.stable=self.age.clone()
        self.lost=self.age.clone()
        self.returns=self.age.float()
        self.peak=self.returns.clone()
        self.fees=torch.tensor([1.,2.,2.,4.,2.,5.,12.,0.])
        self.limits=torch.tensor([170,120,260,100,270,120,96,1])
        seeds=json.loads((HERE / 'data/starts.json').read_text())
        self.q0=torch.tensor([seeds[key]['q'] for key in MODES],dtype=torch.float32)
        self.p0=torch.tensor([seeds[key]['center'] for key in MODES])
        self.seed_sensor=torch.zeros(4,14)
        for j in range(4):
            d=self.data[0]
            mj.mj_resetData(m,d)
            d.qpos[:7],d.qpos[13:20]=self.q0[j].numpy()
            mj.mj_forward(m,d)
            self.seed_sensor[j]=torch.as_tensor(d.sensordata[:14])

    def restart(self,ids,level):
        ids=ids.cpu()
        if not len(ids):
            return
        mode=self.mode[ids]
        n=len(ids)
        for x in (self.stable,self.age,self.timer,self.lost,self.returns,self.peak,self.prev):
            x[ids]=0
        self.stage[ids]=torch.tensor([0,0,2,4])[mode]
        a,b,c,x,y=torch.rand(5,n)*2-1
        self.slot[ids,0]=.35+x*(.002+.005*level)
        self.slot[ids,1]=-.26+y*(.002+.005*level)
        self.belt_v[ids,0]=torch.where(mode==1,.005+.012*level+.002*a,.024+.006*a)
        grip=torch.tensor([[.09,.09],[.535-.19*level,.09],[.654,.53-.22*level],[.09,.654]])[mode]
        q=torch.cat((self.q0[mode],grip[:,:,None].repeat(1,1,6)),dim=2).flatten(1)
        self.cmd[ids]=q[:,self.read]
        self.cmd[ids[mode==2],7]=.666
        self.cmd[ids[mode==3],15]=.666
        pos=self.p0[mode]
        pos[:,0]=torch.where(mode<2,torch.where(mode==0,.325+b*.009,.349+b*.0008),pos[:,0])
        pos[:,1]+=torch.where(mode<2,.004*c,0.)
        pos[:,2]=torch.where(mode<2,.62005,pos[:,2])
        use=ids.numpy()
        self.states[use]=0
        self.states[use,1:27]=q.numpy()
        self.states[use,28:31]=pos.numpy()
        self.states[use,31]=1.
        self.states[use,35+26]=self.belt_v[ids,0].numpy()
        self.states[use,35+27]=torch.where(mode<2,self.belt_v[ids,0],0.).numpy()
        self.sensor[ids]=0
        self.sensor[ids,:14]=self.seed_sensor[mode]
        self.controls[use,:,16:19]=self.slot[ids,None].numpy()
        self.refresh()

    def refresh(self):
        self.arr=torch.from_numpy(self.states).float()
        self.q=self.arr[:,1:27][:,self.read]
        self.pos=self.arr[:,28:31]
        self.quat=self.arr[:,31:35]
        hand=self.sensor[:,:14].reshape(self.n,2,7)
        self.anchor,self.rot=hand[:,:,:3],hand[:,:,3:]
        self.palms_xyz=self.anchor+rotate(self.rot,self.pad_offset)
        self.targets=self.pos[:,None]+rotate(self.quat[:,None],self.axis)

    def frame(self):
        return self.states[:,1:27],self.states[:,28:31],self.states[:,31:35]

    def observe(self):
        landmarks=torch.cat((self.targets,self.slot[:,None]+self.inserts),dim=1)
        local=rotate(self.rot[:,:,None],landmarks[:,None]-self.anchor[:,:,None],inverse=True)
        local[:,:,:,1]+=self.lens
        depth=local[:,:,:,2]
        uv=local[:,:,:,:2]/(depth.clamp_min(.04)[:,:,:,None]*1.2)
        mask=(depth>.04)&(uv.abs().amax(-1)<1.)
        vision=torch.cat(((uv*128).round()/128*mask[:,:,:,None],mask[:,:,:,None]),3)
        return torch.cat(((self.q-self.lo)*2/(self.hi-self.lo)-1,
            self.arr[:,35:61][:,self.read]/self.vmax,(self.cmd-self.q)/.1,self.prev,
            vision.flatten(1)),dim=1).to(self.device)

    def step(self,action):
        action=action.cpu()
        cost=.001*action.square().mean(1)+.0015*(action-self.prev).square().mean(1)
        self.cmd=(self.cmd+action.clamp(-1,1)*self.rate*self.period).clamp(self.q-.095,self.q+.095).clamp(self.lo,self.hi)
        self.prev.copy_(action)
        self.controls[:,:,:16]=self.cmd.numpy()[:,None,:]
        self.states[:,35+26]=self.belt_v[:,0].numpy()
        result,sensors=self.pool.rollout(self.model,self.data,self.states,self.controls,
                            control_spec=self.spec,nstep=self.steps)
        if (result[:,-1,0]<=self.states[:,0]).any() or not np.isfinite(result[:,-1]).all():
            raise FloatingPointError('Unstable MuJoCo state')
        self.states[:]=result[:,-1]
        if getattr(self,'record_peaks',False):
            forces=np.linalg.norm(sensors[:,:,14:].reshape(self.n,self.steps,14,3),axis=-1)
            self.peaks=np.column_stack((forces[:,:,:4].max((1,2)),forces[:,:,4:8].max((1,2)),
                                        forces[:,:,8:13].sum(2).max(1)))
        self.sensor=torch.from_numpy(sensors[:,-1]).float()
        self.refresh()
        return tuple(x.to(self.device) for x in self.score(cost))

    def contact_forces(self):
        force=self.sensor[:,14:].reshape(self.n,14,3).norm(dim=2)
        return force[:,:8].reshape(self.n,2,2,2).amax(-1),force[:,8:13].sum(1),force[:,13]

    def ends(self):
        return self.pos[:,None]+rotate(self.quat[:,None],self.edge_offset)
    def score(self,cost):
        self.age+=1
        self.timer+=1
        s=self.stage
        pad,fixture,belt=self.contact_forces()
        q=self.q[:,[7,15]]
        dist=(self.targets-self.palms_xyz).norm(dim=2)
        held=(pad.amin(-1)>.04)&(dist<.023)
        open_hand=(q<.535)&(pad.amax(-1)<.02)
        left,right=held.unbind(1)
        bottom=self.ends()
        delta=bottom-(self.slot[:,None]+self.inserts)
        # The worse of the two edge errors matters. The midpoint alone is insufficient.
        xy=delta[:,:,:2].norm(dim=-1).amax(1)
        dz=delta[:,:,2]
        high=dz.amax(1)
        low=dz.amin(1)
        tilt=high-low
        free=(belt<.03)&(fixture<.03)&(low>.021)
        speed=self.arr[:,62:65].norm(dim=1)
        omega=self.arr[:,65:68].norm(dim=1)
        lined=(xy<.0038)&(low>=.013)&(high<.100)&(tilt<.004)
        seated=(xy<.0048)&(dz.abs().amax(1)<.0015)&(fixture>.08)&(tilt<.002)
        released=open_hand.all(1)&(speed<.012)&(omega<.20)
        # Each milestone must persist for consecutive frames in its own stage.
        tests=torch.stack([left,left&free,left&right&free,right&open_hand[:,0]&free,
                           right&open_hand[:,0]&(lined|seated),
                           right&seated,seated&released],dim=1)
        achieved=tests[self.row,s]
        self.stable=torch.where(achieved,self.stable+1,0)
        required=torch.where(s==6,12,torch.where(s==3,6,3))
        advance=self.stable>=required
        contact_quality=(pad.amin(-1)/1.2).clamp(0,1)
        grip_progress=((q-.09)/.56).clamp(0,1)
        def approach(j):
            d=dist[:,j]
            return .35*torch.exp(-d/.055)+torch.exp(-d/.014)*(.35+.55*grip_progress[:,j])+.35*contact_quality[:,j]
        # Running best progress per stage, no per-step reward for holding still.
        ready=.68*torch.exp(-xy/.14)+.65*torch.exp(-xy/.022)+.45*torch.exp(-tilt/.006)
        near_slot=ready+torch.exp(-xy/.009)*torch.exp(-high.abs()/.055)
        progress=torch.stack([
            approach(0),left*(low/.035).clamp(0,1),
            left*(approach(1)+1.6*torch.exp(-dist[:,1]/.19)),
            right*(.85*(1-grip_progress[:,0])+.4*contact_quality[:,1]),
            right*near_slot,right*torch.exp(-xy/.008)*torch.exp(-high.abs()/.020)*2.,
            seated*(1-grip_progress[:,1])+self.stable.clamp_max(12)*.04],1)[self.row,s]
        gain=(progress-self.peak).clamp_min(0.)
        self.peak=torch.maximum(self.peak,progress)
        too_hard=((fixture-9.).clamp(0,20)+(belt-10.).clamp(0,20))*.002
        reward=gain+advance*self.fees[s]-cost-.003-too_hard
        # Only a deliberate dual grip may change possession. Loss before the
        # supported release cannot be rescued by landing in the socket by chance.
        slip=(((s==1)|(s==2))&~left)|(((s>=3)&(s<=5))&~right)
        self.lost=torch.where(slip,self.lost+1,0)
        dropped=(low<-.045)|(tilt>.084)|(self.lost>=4)
        missed=(s==0)&(self.pos[:,0]>.57)
        failed=dropped|missed|((self.timer>=self.limits[s])&~advance)
        success=(s==6)&advance&~failed
        reward+=torch.where(failed,-2.,0.)
        self.returns+=reward
        self.stage=s+advance.long()
        for arr in (self.peak,self.stable,self.lost,self.timer):
            arr.masked_fill_(advance,0)
        terminal=failed|success
        trunc=(self.age>=820)&~terminal
        done=terminal|trunc
        # Statistics are separated by reset mode, only mode 0 counts as full-chain.
        stat=torch.stack((done,self.mode,self.stage,self.returns,success),dim=-1)
        return reward,terminal,trunc,stat
