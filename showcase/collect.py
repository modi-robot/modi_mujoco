"""Generate exactly 20 episodes with the separate simulation teacher, then read back LeRobot v3."""
import argparse
from importlib import import_module
from pathlib import Path
import json
import os
import numpy as np

def collect(task, folder, seed):
    module = import_module(task)
    env = module.Task()
    directory = folder/'demonstrations'
    directory.mkdir(parents=True,exist_ok=False)
    rows = []
    for i in range(20):
        x = env.reset(seed + i)
        samples = []
        for k in range(env.horizon):
            a = np.asarray(env.expert(),dtype=np.float32).clip(-1,1)
            y,r,done,info = env.step(a)
            samples.append((x.copy(),a.copy(),y.copy(),float(r),bool(done),int(info['stage']),bool(info['success'])))
            x = y
            if done: break
        row=dict(index=i,seed=seed+i,frames=len(samples),success=bool(info['success']),
                 reward=sum(s[3] for s in samples),end_stage=int(info['stage']))
        rows.append(row)
        print(row,flush=True)
        arrays={key:np.array(values,dtype=dtype) for key,dtype,values in zip(
            ('obs','action','next_obs','reward','done','stage','success'),
            ('f','f','f','f','?',np.int64,'?'),zip(*samples),strict=True)}
        assert done and all(np.isfinite(data).all() for data in arrays.values())
        np.savez_compressed(directory/f'{i:02d}.npz',**arrays)
    meta=dict(source='simulation_expert',task=task,period=env.dt,attempts=20,
              successes=sum(x['success'] for x in rows),episodes=rows,actions=list(module.LABELS))
    (folder/'demo.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    if meta['successes']!=20:
        raise RuntimeError('Some expert trials failed. Fix the teacher and record a new full batch.')
    return meta


def export(folder):
    meta=json.loads((folder/'demo.json').read_text())
    assert meta['successes']==20
    os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_HOME=str(folder/'hf_cache'))
    from lerobot.datasets import LeRobotDataset
    fields={'observation.state':'obs','action':'action','next.observation.state':'next_obs',
            'next.reward':'reward','next.done':'done','next.stage':'stage','next.success':'success'}
    episodes=[]
    for j in range(20):
        with np.load(folder/f'demonstrations/{j:02d}.npz') as record:
            episodes.append({key:record[field].reshape(len(record['obs']),-1) for key,field in fields.items()})
    features={key:dict(dtype=str(arr.dtype),shape=arr.shape[1:],names=meta['actions'] if key=='action' else None)
              for key,arr in episodes[0].items()}
    repo='local/coarm7_'+meta['task']
    root=folder/'lerobot'
    # 仅保存向量和标量。明确后端，避免在无 FFmpeg 的机器上探测视频解码器。
    dataset=LeRobotDataset.create(repo_id=repo,root=root,robot_type='coarm7',fps=1./meta['period'],
                                 features=features,use_videos=False,video_backend='pyav')
    try:
        for episode in episodes:
            for i in range(len(episode['action'])):
                dataset.add_frame(dict(task=meta['task'],**{key:arr[i] for key,arr in episode.items()}))
            dataset.save_episode()
    finally:
        dataset.finalize()
    read=LeRobotDataset(repo_id=repo,root=root,download_videos=False,video_backend='pyav')
    pos=0
    for j,episode in enumerate(episodes):
        n=len(episode['action'])
        batch=read[pos:pos+n]
        for key,expected in episode.items():
            actual=np.stack([row[key].numpy().reshape(-1) for row in batch])
            np.testing.assert_array_equal(actual,expected)
        assert all(int(row['episode_index'])==j for row in batch)
        pos+=n
    assert pos==len(read) and read.num_episodes==20
    meta.update(verified=True,frames=pos)
    (folder/'demo.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    print('Verified',root,pos,'steps',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['drawer','sorter','balance'])
    p.add_argument('folder',type=Path)
    p.add_argument('--seed',type=int,default=70140)
    p.add_argument('--export-only',action='store_true')
    a=p.parse_args()
    if not a.export_only:
        collect(a.task,a.folder.resolve(),a.seed)
    export(a.folder.resolve())
