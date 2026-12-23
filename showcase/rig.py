"""CoArm7 display and dynamics shared by three manipulation tasks."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

ASSETS = Path(__file__).resolve().parents[1] / 'assets'
SEEDS = json.loads((ASSETS.parent / 'line/data/starts.json').read_text())


def scene():
    root = ET.parse(ASSETS / 'robot.xml').getroot()
    root.remove(root.find('keyframe'))
    root.find('compiler').set('meshdir', str(ASSETS))
    for include in root.findall('include'):
        include.set('file', str((ASSETS / include.get('file')).resolve()))
    root.find('option').set('impratio', '30')
    for side in 'LR':
        for jaw in 'lr':
            pad = root.find(f".//geom[@name='{side}_4C2_{jaw}_3']")
            pad.attrib.update(condim='4', friction='1.35 .010 .0001', priority='2',
                              solref='.003 1', solimp='.985 .998 .001')
    style = ET.parse(ASSETS / 'line_scene.xml').getroot()
    style.find('visual/global').attrib.update(offwidth='1920', offheight='1080')
    for tag in ('visual', 'statistic'):
        root.append(style.find(tag))
    for tag in ('worldbody', 'asset'):
        root.find(tag).extend(style.find(tag))
    return root


def build(root):
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    return m, mj.MjData(m)


class IK:
    """Damped least squares. Only the 7 arm angles enter the scratch state."""
    def __init__(self, m, side):
        self.m, self.d = m, mj.MjData(m)
        self.idx = m.body(f'{side}_4C2_base_link').id
        a = 0 if side == 'L' else 13
        self.col = slice(a, a+7)
        self.lo, self.hi = m.jnt_range[self.col].T
        self.jac = np.empty((6, m.nv))
        self.damping = np.eye(6)*1.e-5

    def pose(self, q7):
        self.d.qpos[self.col] = q7
        mj.mj_kinematics(self.m, self.d)
        rot = self.d.xmat[self.idx].reshape(3,3).copy()
        return self.d.xpos[self.idx] + .13*rot[:,2], rot

    def solve(self, q7, pos3, rot3x3=None, iterations=12):
        q = np.asarray(q7, float).copy()
        for _ in range(iterations):
            pos, rot = self.pose(q)
            if rot3x3 is None:
                rot3x3 = rot
            R = rot3x3 @ rot.T
            # Small-angle axis error in the base frame, angular rows in metres.
            err = np.array([*np.subtract(pos3,pos), .09*(R[2,1]-R[1,2]),
                            .09*(R[0,2]-R[2,0]), .09*(R[1,0]-R[0,1])])
            if err.dot(err) < 1.e-13:
                break
            mj.mj_comPos(self.m, self.d)
            mj.mj_jac(self.m, self.d, self.jac[:3], self.jac[3:], pos, self.idx)
            J = self.jac[:,self.col]
            J[3:] *= .18
            for _ in range(8):
                dq = J.T @ np.linalg.solve(J @ J.T + self.damping, err)
                stuck = ((q <= self.lo + 1.e-8) & (dq < 0)) | ((q >= self.hi - 1.e-8) & (dq > 0))
                if not np.any(stuck):
                    break
                J[:,stuck] = 0.
            q = np.clip(q + dq * min(1.,.15/(np.max(np.abs(dq))+1.e-12)), self.lo, self.hi)
        return q
