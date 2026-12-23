"""Export MuJoCo states, not animation targets, for the two-camera preview."""
import argparse
import json
from pathlib import Path
import mujoco
from probe import build,run


def record(out):
    model=build()
    frames=[]
    def sample(m,d,phase):
        if len(frames)*.025 <= d.time+1e-9:
            frames.append(dict(t=round(d.time,5),belt=float(d.qpos[26]),phase=phase,
                          q=[d.qpos[:26].tolist()],p=[d.qpos[27:30].tolist()],r=[d.qpos[30:34].tolist()]))
    checks=run(model,on_frame=sample)
    if not checks['passed']:
        raise RuntimeError(checks)
    out.write_text(json.dumps(dict(frames=frames,checks=checks,engine=mujoco.__version__,
                          names=[model.joint(i).name for i in range(26)])))
    print(len(frames),'frames',checks['checks'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    record(p.parse_args().out)
