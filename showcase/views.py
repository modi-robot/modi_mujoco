"""Compose camera views from actual state samples, with no pose generation."""
from importlib import import_module
import os
from pathlib import Path
import numpy as np
from PIL import Image
import mujoco as mj

ANGLES={
 'sorter':[(156,-21,2.94,[.24,0,.52]), (179,-57,1.76,[.33,0,.567]),(203,-24,2.40,[.21,0,.658])],
 'drawer':[(-59,-22,2.83,[.28,.15,.52]),(-57,-34,1.12,[.385,.34,.59]),(-28,-37,2.25,[.28,.18,.665])],
 'balance':[(156,-26,2.72,[.215,0,.49]),(171,-55,1.39,[.35,0,.572]), (201,-22,2.12,[.18,0,.657]),(181,-67,1.57,[.31,0,.57]),(165,-30,2.39,[.205,0,.63])],
}


def view(angle,delta=0.):
    az,el,dist,target=angle
    cam=mj.MjvCamera()
    cam.azimuth,cam.elevation,cam.distance=az+delta,el,dist
    cam.lookat[:]=target
    return cam


def draw(renderer,model,data,q,mocap,cam):
    data.qpos[:]=q
    data.mocap_pos[:]=mocap
    mj.mj_forward(model,data)
    data.light_xdir[-1]=[0,0,-1]
    renderer.update_scene(data,camera=cam)
    return renderer.render()


def preview(name,path,seed):
    t=import_module(name).Task()
    m,d=t.m,t.d
    t.reset(seed)
    montage=Image.new('RGB',(3*512,3*288))
    with np.load(path/f'{seed}.npz') as z, mj.Renderer(m,288,512,max_geom=5000) as renderer:
        for j,a in enumerate(ANGLES[name]):
            for i,p in enumerate([0,.545,1.]):
                idx=round((len(z['qpos'])-1)*p)
                img=draw(renderer,m,d,z['qpos'][idx],z['mocap'][idx],view(a,(p-.5)*10))
                montage.paste(Image.fromarray(img),(512*i,288*j))
    montage.save(path/f'angles_{name}.jpg',quality=92)


if __name__=='__main__':
    root=Path(os.environ['BASE'])
    for name,seed in [('drawer',945300),('balance',945331),('sorter',945315)]:
        preview(name,root/(name+'01')/'sac/evaluation',seed)
