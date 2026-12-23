"""Wrist image features -> grasp transform -> constrained IK and compliant placement.

Only project() uses simulator poses to synthesize camera measurements. No
stage, ground-truth transforms, contact readings or reference paths in control.
"""
import json
from pathlib import Path
import cv2
import mujoco as mj
import numpy as np
import torch
from soft_pick import SoftPick
from env import rotate

# Known dimensions in m, right camera offset and calibrated fixture rim height.
FEATURES = np.array([[x, y, z] for y in [-.08, -.04, 0., .04, .078]
                     for x,z in [(-.008,.030),(.008,.030),(.008,0.),(.008,-.022)]])
RIM = np.array([[x,y,.014] for x in [-.015,.015] for y in [-.086, 0., .086]])
PTS = torch.tensor(FEATURES,dtype=torch.float32)
RAILS = torch.tensor(RIM,dtype=torch.float32)
OFFSET = np.array([0.,.055,0.])
D = np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
SEEDS = Path(__file__).resolve().parent / 'data/starts.json'
DEFAULT = np.array([.033, .92, .038, .017, .00055, .684, 24.])
def project(env):
    """Idealized keypoints of the DIMM and rails, rounded to 1280 px. No occlusion model."""
    points = torch.cat((env.pos[:,None]+rotate(env.quat[:,None], PTS[None]),
                        env.slot[:,None]+RAILS[None]),1)
    v = rotate(env.rot[:,1:2], points-env.anchor[:,1:2],inverse=True).numpy()
    v -= OFFSET
    depth = v[:,:,2]
    uv = v[:,:,:2]/np.maximum(depth[:,:,None],.04)
    valid = (depth>.04) & (np.abs(uv).max(2)<1.2)
    return np.where(valid[:,:,None],np.rint(uv*(640/1.2))*(1.2/640),np.nan).astype(float)

def pose(pixels):
    keep = np.isfinite(pixels[:,0])
    if keep.sum()<8:
        return
    ok, vec, shift = cv2.solvePnP(FEATURES[keep],pixels[keep],np.eye(3),None,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or not (.09 < shift[2,0] < .19):
        return
    R = cv2.Rodrigues(vec)[0]
    if (D*R).sum()<2.5:
        return
    return shift[:,0]+OFFSET, R

def dls(J,e,damping=.0001):
    A = J.T
    return A @ np.linalg.solve(J@A+damping*np.eye(6),e)

class Assembly(SoftPick):
    def __init__(self,model,n,params=DEFAULT):
        super().__init__(model,n)
        self.params=np.broadcast_to(params,(n,len(DEFAULT))).copy()
        self.ready=np.zeros(n,int)
        self.dest=np.zeros((n,3))
        self.seen=np.zeros(n,int)
        self.ph=np.zeros(n,int)
        self.countdown=np.zeros(n,int)
        self.goal_q=np.zeros((n,7))
        self.vel=np.zeros((n,7))
        self.grasp=np.zeros((n,3))
        self.rel=np.zeros((n,3,3))
        self.seed=np.array(json.loads(SEEDS.read_text())['place_up']['q'][1])
        self.height=np.zeros(n)
        self.dist=np.zeros((n,3))
        self.last_error=np.zeros((n,3))
        self.lock=np.zeros(n,int)

    def solve(self,seed,xyz,rot):
        lo,hi=self.m.actuator_ctrlrange[8:15].T
        a=seed.copy()
        body=self.ids[1]
        tmp=np.empty((6,self.m.nv))
        for _ in range(18):
            self.d.qpos[13:20]=a
            mj.mj_kinematics(self.m,self.d)
            mj.mj_comPos(self.m,self.d)
            R=self.d.xmat[body].reshape(3,3)
            e=np.r_[xyz-self.d.xpos[body],.075*np.cross(R.T,rot.T).sum(0)]
            if np.linalg.norm(e)<.00002:
                break
            mj.mj_jacBody(self.m,self.d,tmp[:3],tmp[3:],body)
            J=tmp[:,13:20]
            J[3:]*=.15
            change=dls(J,e)
            for _ in range(3):
                clamp=((a<=lo+.0001)&(change<0))|((a>=hi-.0001)&(change>0))
                if not clamp.any(): break
                J[:,clamp]=0.
                change=dls(J,e)
            a=np.clip(a+np.clip(change,-.2,.2),lo,hi)
        return a

    def control(self,obs,raw,uv):
        original=super().act(obs,raw).cpu()
        o=obs.cpu().numpy()
        lo,hi=self.m.actuator_ctrlrange.T
        q=lo+(hi-lo)*(o[:,:16]+1)*.5
        ctrl=q+.1*o[:,32:48]
        b,r,J=self.kinematics(q)
        # Recover the fixture location by intersecting wrist rays with the known rim plane.
        rails=uv[:,len(FEATURES):]
        rays=np.concatenate((rails,np.ones_like(rails[:,:,:1])),2)@r[:,1].transpose(0,2,1)
        origin=(b[:,1]+r[:,1]@OFFSET)[:,None]
        t=(.604-origin[:,:,2])/np.minimum(rays[:,:,2],-.0001)
        centre=origin+t[:,:,None]*rays-RIM
        valid=np.isfinite(centre[:,:,0]) & (rays[:,:,2]<-.5) & (self.seen[:,None]<150)
        self.dest+=np.where(valid[:,:,None],centre,0).sum(1)
        self.seen+=valid.sum(1)
        self.ready+=(self.state==4)
        act=original.numpy()
        for i in np.flatnonzero((self.ready>=self.params[:,6])&(self.seen>0)):
            clearance, vmax, fast, slow, preload, grip, delay=self.params[i]
            xyz=self.dest[i]/self.seen[i]
            cmd=ctrl[i,8:15]
            prev=self.vel[i]
            if self.ph[i] in (0,2,3):
                result=pose(uv[i,:len(FEATURES)])
                if result is None:
                    act[i,8:15]=0.
                    continue
                offset,rot=result
                beta=1. if self.ph[i]==0 else .26
                self.grasp[i]+=beta*(offset-self.grasp[i])
                self.rel[i]+=beta*(rot-self.rel[i])
            if self.ph[i]==0:
                self.height[i]=clearance
                target=xyz+[0.,0.,.03+clearance]-self.rel[i].T@self.grasp[i]
                self.goal_q[i]=self.solve(self.seed,target,self.rel[i].T)
                self.ph[i]=1
            if self.ph[i]==1:
                diff=self.goal_q[i]-cmd
                largest=np.max(np.abs(diff))
                speed=min(vmax,np.sqrt(.088*largest/.01044),largest/.01044*.34)
                u=diff*(speed/max(largest,1.e-6))
                if largest<.048:
                    self.ph[i]=2
            else:
                R=r[i,1]
                ctr=b[i,1]+R@self.grasp[i]
                board=R@self.rel[i]
                errors=ctr-xyz+[0.,0.,-.03]+np.array([[0,.085,-.03],[0,-.085,-.03]])@(board-np.eye(3)).T
                xy=np.linalg.norm(errors[:,:2],axis=1).max()
                tilt=np.ptp(errors[:,2])
                self.dist[i]=[xy,*errors[:,2]]
                if self.ph[i]==2:
                    good=xy<.0018 and tilt<.002 and abs(ctr[2]-xyz[2]-.03-clearance)<.003
                    self.lock[i]=self.lock[i]+1 if good else 0
                    if self.lock[i]>=5:
                        self.ph[i]=3
                        self.lock[i]=0
                elif self.ph[i]==3:
                    rate=fast if self.height[i]>.016 else slow
                    if self.height[i]<.004:
                        rate=min(rate,.008)
                    if xy<.0025 and tilt<.0025:
                        self.height[i]=max(-preload,self.height[i]-rate*.018)
                    if np.max(errors[:,2])<.00031 and self.height[i]<=0.:
                        self.lock[i]+=1
                    else:
                        self.lock[i]=0
                    if self.lock[i]>=10:
                        self.ph[i]=4
                elif self.ph[i]==4:
                    if q[i,15]<.46:
                        self.ph[i]=5
                target=xyz+[0.,0.,.03+self.height[i]]-self.rel[i].T@self.grasp[i]
                desired=self.rel[i].T
                angular=np.cross(R.T,desired.T).sum(0)*.5
                e=np.r_[target-b[i,1],.15*angular]
                A=J[i,1].copy()
                A[3:]*=.15
                # Feedback includes position already ordered but not yet reached.
                u=(dls(A,e)-(cmd-q[i,8:15]))*.30/.01044
                u/=max(1.,np.max(abs(u))/.45)
                if self.ph[i]==4:
                    u[:]=0.
                if self.ph[i]==5:
                    self.countdown[i]+=1
                    dh=.055*min(1.,self.countdown[i]/15.,max(0.,(68-self.countdown[i])/15.))
                    u=dls(A,np.array([0.,0.,dh/.58,0.,0.,0.]))
            self.vel[i]+=np.clip(u-prev,-.053,.053)
            act[i,8:15]=self.vel[i]
            act[i,15]=np.clip(((grip if self.ph[i]<4 else .32)-ctrl[i,15])/.065,-.56,.40)
        return original
