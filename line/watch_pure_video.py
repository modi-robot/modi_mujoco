"""Audit successful full-start PPO evaluations before producing any success video."""
import argparse
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import numpy as np
from check_actor import check
from audit_assembly import run as replay

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('runs',nargs='+',type=Path)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    video=Path(__file__).resolve().parent
    child=dict(os.environ,MUJOCO_GL='egl',
               COARM7_VIDEO=str(args.out.resolve()))
    while not (args.out/'STOP').exists():
        done=True
        for run in args.runs:
            tests=run.with_name(run.name+'_eval')
            if not (run/'finished.json').is_file():
                done=False
            for path in sorted(run.glob('iter_*.pt')):
                folder=tests/path.stem
                summary=folder/'summary.json'
                if not summary.exists():
                    done=False
                    continue
                if not json.loads(summary.read_text())['reached'][-1]:
                    continue
                prefix=run.name+'-'+path.stem
                record=args.out/(prefix+'.json')
                if record.exists(): continue
                actor=check(folder,path)
                physics=replay(folder)
                good=(physics['stages_control_step'].get(7) is not None
                      and physics['max_state_error']<1.e-6 and not physics['stage_mismatches']
                      and physics['arm_to_arm_contacts']==0 and physics['left_recontacts']==0
                      and physics['final']['seated'] and physics['final']['floor_contact'])
                if good:
                    subprocess.run([sys.executable,str(video/'show_assembly.py'),str(folder/'sample.json'),
                                    prefix,'--fps','55.555556'],env=child,check=True)
                record.write_text(json.dumps(dict(approved=good,physics=physics,actor=actor),indent=2))
                print(prefix,'verified:',good,flush=True)
        if done: break
        time.sleep(20)

if __name__=='__main__':
    main()
