"""Render held-out episodes from physics substeps. Verify policy and all actions before encoding."""
import argparse
from functools import lru_cache
from importlib import import_module
import json
from pathlib import Path
import subprocess
import os
import time
from unittest.mock import patch
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw,ImageFont
from views import ANGLES,draw,view
from actor import Player,checksum

W,H,FPS=1920,1080,50
TITLES={'sorter':'双臂动态分拣','drawer':'拉开工具抽屉','balance':'双臂托盘平衡'}
STAGES={'sorter':['接近来料','双爪夹稳','提离带面','移向料箱','松爪检查','分拣完成'],
        'drawer':['接近把手','夹持拉出','松开把手','抬升撤离','开启完成'],
        'balance':['调节倾角','进入目标圈','保持稳定','平衡完成']}
MINT='#7cf6cd'
WHITE='#f6faff'
GRAY='#d4e4f1'


def replay(env,actor,path):
    z=np.load(path,allow_pickle=False)
    actions=z['actions']
    obs=z['observations']
    qpos=z['qpos']
    mc=z['mocap']
    ctrl=z['controls']
    x=env.reset(int(z['seed']))
    states=[(0.,qpos[0],mc[0],None)]
    dt=float(env.m.opt.timestep)
    assert abs(dt-.001)<1.e-10
    original=mj.mj_step
    tick=0
    info=None
    max_error=0.
    def advance(m,d,nstep=1):
        nonlocal tick
        while nstep:
            stride=min(nstep,20-(tick%20))
            original(m,d,nstep=stride)
            nstep-=stride
            tick+=stride
            if tick%20==0:
                states.append((tick*dt,d.qpos.copy(),d.mocap_pos.copy(),info))
    # Same 1 ms solver. Split the control interval to acquire genuine 50 Hz samples.
    with patch.object(mj,'mj_step',advance):
        for j,a in enumerate(actions):
            np.testing.assert_allclose(x,obs[j],atol=1e-6,rtol=0.)
            raw=actor(x)
            np.testing.assert_allclose(a,raw,atol=1e-6,rtol=0.)
            x,r,done,info=env.step(raw)
            max_error=max(max_error,float(np.max(abs(env.d.qpos-qpos[j+1]))))
            np.testing.assert_allclose(env.d.ctrl,ctrl[j],atol=1.e-7,rtol=0.)
            if tick%20==0: states[-1]=(tick*dt,env.d.qpos.copy(),mc[j+1],info)
            assert done==(j==len(actions)-1)
    if tick%20: states.append((tick*dt,env.d.qpos.copy(),mc[-1],info))
    if not info['success'] or max_error>1.e-6:
        raise ValueError('Policy replay diverged from the accepted trajectory')
    return states,dict(seed=int(z['seed']),seconds=tick*dt,frames=len(states),max_error=max_error,
                       return_sum=float(z['rewards'].sum()),success=True)


@lru_cache(None)
def font(sz,bold=True):
    w='Bold' if bold else 'Regular'
    return ImageFont.truetype(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{w}.ttc',sz,index=2)


def label(d,pos,txt,sz,col=WHITE,anchor='lm',bold=True):
    d.text(pos,txt,font=font(sz,bold),fill=col,anchor=anchor,stroke_width=1,stroke_fill='#172535')


@lru_cache(None)
def gradient(h,flip):
    g=np.zeros((h,W,4),dtype=np.uint8)
    g[:,:,:3]=[3,13,25]
    g[:,:,3]=(np.linspace(1,0,h)**1.6*192).astype('uint8')[:,None]
    return Image.fromarray(g[::-1] if flip else g)


@lru_cache(None)
def title(name,n,total,count,passed,updates):
    top=gradient(185,False).copy()
    shade=np.zeros((185,W,4),dtype=np.uint8)
    shade[:,:,:3]=[3,13,25]
    edge=np.clip((np.abs(np.arange(W)-W/2)-380)/200.,0,1)
    fade=np.clip((185-np.arange(185))/68.,0,1)
    shade[:,:,3]=np.rint(145*fade[:,None]*edge[None,:])
    top=Image.alpha_composite(top,Image.fromarray(shade))
    d=ImageDraw.Draw(top)
    d.rectangle([58,51,64,91],fill=MINT)
    label(d,(85,69),'CoArm7',42)
    label(d,(287,71),TITLES[name],37)
    label(d,(1860,53),f'MuJoCo   /   LeRobot SAC   ·   {updates} 次更新',25,GRAY,'rm',False)
    label(d,(1860,98),f'自主评测选段    本组完成 {passed} / {count}',28,MINT,'rm')
    return top


def credit(image,report,idx,shots,rec,t,info,fraction):
    name=report['task']
    top=title(name,idx,shots,report['total'],report['success'],report['updates'])
    image.paste(top,(0,0),top)
    bar=gradient(166,True)
    image.paste(bar,(0,H-bar.height),bar)
    d=ImageDraw.Draw(image)
    label(d,(60,1004),f'{idx:02d}  /  {shots:02d}',27,MINT)
    label(d,(215,1004),STAGES[name][info['stage'] if info else 0],31)
    if name=='balance':
        label(d,(433,1004),'双手预握',23,GRAY,bold=False)
    if name=='drawer':
        metric=f"拉开   {info['open_mm']:.0f} mm" if info else '随机初始开度'
    elif name=='balance':
        metric=f"距圆心   {info['error_mm']:.1f} mm" if info else '随机初始球速'
    else:
        metric=f"正确入筐   {info['sorted'] if info else 0} / 2"
    label(d,(1858,1004),metric,31,WHITE,'rm')
    d.rectangle((60,1042,W-60,1045),fill='#50647a')
    d.rectangle((60,1042,60+int((W-120)*fraction),1045),fill=MINT)


def encoder(path):
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24',
         '-video_size',f'{W}x{H}','-framerate',str(FPS),'-i','-','-an','-vf',
         'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-threads','2',
         '-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709',
         '-c:v','h264_nvenc','-preset','p5','-cq','16','-b:v','0',
         '-movflags','+faststart',str(path)]
    return subprocess.Popen(cmd,stdin=subprocess.PIPE)


def movie(folder,out,seeds,preview):
    report=json.loads((folder/'report.json').read_text())
    name=report['task']
    ck=folder.parent/report['checkpoint']
    assert checksum(ck)==report['sha256']
    actor=Player(ck)
    module=import_module(name)
    env=module.Task()
    m=env.m
    m.vis.quality.shadowsize=3072
    m.vis.quality.offsamples=4
    result=[]
    out.mkdir(exist_ok=True,parents=True)
    targets=[out/f'CoArm7-{name}{suffix}.mp4' for suffix in ('-clean','')]
    jobs=[] if preview else [encoder(p.with_suffix('.part.mp4')) for p in targets]
    started=time.monotonic()
    try:
        with mj.Renderer(m,H,W,max_geom=5000) as renderer:
            for j,seed in enumerate(seeds):
                frames,meta=replay(env,actor,folder/f'{seed}.npz')
                result.append(meta)
                print(name,meta,flush=True)
                display=mj.MjData(m)
                poster_at=int(len(frames)*(.24 if name=='balance' else .55))
                picks=[poster_at] if preview else range(len(frames))
                for k in picks:
                    t,q,mocap,info=frames[k]
                    frac=k/(len(frames)-1)
                    rot=(frac-.5)*(12 if j%2==0 else -7)
                    cam=view(ANGLES[name][j],rot)
                    arr=draw(renderer,m,display,q,mocap,cam)
                    image=Image.fromarray(arr)
                    if jobs: jobs[0].stdin.write(arr.tobytes())
                    credit(image,report,j+1,len(seeds),meta,t,info,frac)
                    if k==poster_at:
                        image.save(out/f'{name}-{j+1}.jpg',quality=94)
                    if jobs:
                        encoded=image.tobytes()
                        jobs[1].stdin.write(encoded)
                if jobs:
                    # Brief end card only in the captioned cut. The clean cut is unretimed.
                    for _ in range(18):
                        jobs[1].stdin.write(encoded)
                print('elapsed',round(time.monotonic()-started,2),flush=True)
    finally:
        for job in jobs:job.stdin.close()
        rc=[job.wait() for job in jobs]
    if preview:return
    if any(rc):raise RuntimeError(rc)
    for path in targets:
        path.with_suffix('.part.mp4').replace(path)
    record={k:v for k,v in report.items() if k!='trials'}
    record.update(shots=result,fps=FPS,caption_hold_frames=18)
    (out/f'{name}-film.json').write_text(json.dumps(record,indent=2))
    print('ENCODED',targets,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('seeds',type=int,nargs='+')
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    movie(a.folder,a.out,a.seeds,a.preview)
