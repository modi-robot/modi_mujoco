"""Wrist alignment and jaw speed limits for PPO pickup and handoff.

Uses only measured angles, command lag and projected wrist pixels. The known
belt plane (0.590 m) and module grasp height (0.040 m) set the ray depth.
The controller does not use ground-truth forces as a control signal.
"""
import numpy as np
import torch
from wrist_servo import WristServo, mv


class SoftPick(WristServo):
    def __init__(self, model, n, *args, **kwargs):
        super().__init__(model,n,*args,**kwargs)
        self.phase = np.zeros(n,int)
        self.yoff = np.zeros(n)+.009
        self.zoff = np.zeros(n)+.002
        self.k = np.zeros(n)+.35

    def act(self,obs,raw):
        o=obs.cpu().numpy()
        lo,hi=self.m.actuator_ctrlrange.T
        q=lo+(hi-lo)*(o[:,:16]+1)*.5
        ctrl=q+.1*o[:,32:48]
        last=self.out.copy()
        super().act(obs,raw)
        # PPO starts reaching. Intercept its fast closure near the belt.
        self.phase[(self.phase==0)&(q[:,7]>.161)]=1
        n=len(q)
        if (self.phase==1).any():
            b,r,A=self.kinematics(q)
            b,r,A=b[:,0],r[:,0],A[:,0]
            # Intersect the left grasp ray with the calibrated grasp plane.
            ray=mv(r,np.column_stack((1.2*o[:,64:66],np.ones(n))))
            orig=b-.055*r[:,:,1]
            pos=orig+ray*((.63-orig[:,2])/ray[:,2])[:,None]
            err=pos-(b+.13*r[:,:,2])
            # Belt lead, small jaw offset for the left end, and vertical clearance.
            err[:,0]+=.0025
            err[:,1]+=self.yoff
            err[:,2]+=self.zoff
            desired=np.array([[0,-1.,0],[-1.,0,0],[0,0,-1.]])
            angular=.5*np.cross(r.transpose(0,2,1),desired.T).sum(1)
            # Shift the wrist Jacobian to the pad centre before damped IK.
            A[:,:3]+=np.cross(A[:,3:].transpose(0,2,1),.13*r[:,None,:,2]).transpose(0,2,1)
            A[:,3:]*=.12
            e=np.column_stack((err,.12*angular))
            step=mv(A.transpose(0,2,1),np.linalg.solve(A@A.transpose(0,2,1)+.0005*np.eye(6),e[...,None])[...,0])
            change=(step*.24-(ctrl[:,:7]-q[:,:7])*.7)/.01044
            change/=np.maximum(1.,np.abs(change).max(1,keepdims=True)/.9)
            index=self.phase==1
            self.out[index,:7]=(last[:,:7]+np.clip((change-last[:,:7])*.45,-.28,.28))[index]
            touch=np.linalg.norm(err,axis=1)<.005
            target=np.where(touch,.69,np.where(np.abs(err[:,0])<.008,.47,.12))
            self.out[index,7]=np.clip((target-ctrl[:,7])/.045,-.35,np.where(ctrl[:,7]<.50,.68,self.k))[index]
            self.phase[index&(q[:,7]>.634)&(ctrl[:,7]-q[:,7]>.014)]=2
        self.out[:,7]=np.minimum(self.out[:,7],np.maximum(0.,(.69-ctrl[:,7])/.0351))
        # Raise both approaching wrists if the left hand is low. Remove
        # the bias before contact, so neither arm pulls on the shared load.
        joint=self.state==1
        if joint.any():
            b,r,_=self.kinematics(q)
            z=(b[:,0,2]+.13*r[:,0,2,2])
            gap=self.debug['gap']
            lift=np.clip((.670-z)*3.,0,.09)*np.clip((gap-.007)/.014,0,1)
            self.out[joint,0]=np.maximum(-1.,self.out[joint,0]-lift[joint])
            self.out[joint,8]=np.minimum(1.,self.out[joint,8]+lift[joint])
            pre=joint&(gap<.022)
            self.out[pre,15]=np.clip((.18-ctrl[pre,15])/.06,-.45,.65)
        # Reduce the right jaw speed only near the expected contact band.
        slow=(self.state==2)&(ctrl[:,15]>.53)
        self.out[slow,15]=np.minimum(.19,self.out[slow,15])
        shared=(self.state==2)|(self.state==3)
        self.out[shared,15]=np.minimum(self.out[shared,15],(.674-ctrl[shared,15])/.0351)
        return torch.as_tensor(self.out,dtype=torch.float32)
