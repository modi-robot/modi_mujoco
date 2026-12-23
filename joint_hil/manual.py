"""CoArm7 joint-level HIL window. Run with the parent of the three run directories."""
import argparse
import time
from pathlib import Path

import numpy as np
import panel
from panel import (BG, BLUE, CARD, DIM, GOLD, GREEN, HEIGHT, PAIRS, RULE,
                   TAB_W, TAB_X, TITLES, TOP, VIEW, W, WHITE, mj, pg, text)
from joint import Player, TASKS, environment

STAGES = (
    ('接近来料', '双爪抓稳', '提离带面', '移至料箱', '释放检查', '分拣完成'),
    ('接近把手', '夹稳把手', '拉出抽屉', '松爪撤离', '开柜完成'),
    ('接近把手', '双爪抓稳', '托盘抬起', '小球入圈', '保持稳定', '平衡完成'),
)
KEY_LABELS = [f'关节 J{i}' for i in range(1, 8)] + ['夹爪合 / 开']


def stopped(run):
    return (run / 'STOP').exists() or (run / 'finished.json').exists()


class Corrections:
    """Publish real operator transitions atomically, never count a hold as a correction."""

    def __init__(self, run):
        self.run = run
        self.rows = []
        self.sent = 0

    def append(self, obs, action, nxt, reward, done, proposal, truncated):
        self.rows.append((obs.copy(), action.copy(), nxt.copy(), reward,
                          done and not truncated, True, proposal.copy(), truncated))
        if done or len(self.rows) >= 12:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        if not stopped(self.run):
            target = self.run / 'inbox' / f'human_{time.time_ns()}.npz'
            target.parent.mkdir(exist_ok=True)
            tmp = target.with_suffix('.part')
            fields = ('obs', 'action', 'next_obs', 'reward', 'done', 'human', 'proposal', 'truncated')
            batch = {key: np.asarray(values, dtype=bool if key in ('done', 'human', 'truncated') else np.float32)
                     for key, values in zip(fields, zip(*self.rows), strict=True)}
            with tmp.open('wb') as fp:
                np.savez(fp, **batch)
            tmp.replace(target)
            self.sent += len(self.rows)
        self.rows.clear()


class JointWindow(panel.Dashboard):
    """Reuse the live camera, task tabs, keyboard focus handling and display loop."""

    def select(self, idx):
        if idx == self.index:
            return
        path = self.runs[idx] / 'latest.pt'
        if not path.is_file():
            self.alert(TITLES[idx] + '正在等待权重')
            return
        player = Player(path)
        env = environment(TASKS[idx])
        assert player.meta['task'] == TASKS[idx] and player.meta['dim'] == env.dim
        self.close_view()
        self.index, self.player, self.env = idx, player, env
        self.side = 0
        self.stats = {}
        self.display_data = mj.MjData(env.m)
        self.renderer = mj.Renderer(env.m, HEIGHT, VIEW, max_geom=5000)
        self.home()
        self.reset(reload=False)

    def reset(self, reload=True):
        if self.packet is not None:
            self.packet.flush()
        run = self.runs[self.index]
        if reload:
            self.player.load(run / 'latest.pt')
        self.obs = self.env.reset(int(self.rng.integers(10_000_000, 2_000_000_000)))
        self.packet = Corrections(run)
        self.frame, self.reward, self.total = 0, 0., 0.
        self.info = {}
        self.ended = False
        self.action = np.zeros(self.env.dim, dtype=np.float32)
        self.held.clear()
        self.taps.clear()
        self.next_draw = self.next_step = self.next_status = 0.

    def events(self):
        super().events()
        if self.index is None:
            return
        if self.paused or not self.manual:
            self.packet.flush()
        if pg.K_z in self.taps or pg.K_x in self.taps:
            self.side = int(pg.K_x in self.taps and self.env.dim == 16)
            self.alert('已选右臂' if self.side else '已选左臂')
            self.taps.discard(pg.K_z)
            self.taps.discard(pg.K_x)

    def keyboard_action(self):
        delta = np.zeros(self.env.dim, dtype=np.float32)
        start = 8*self.side
        delta[start:start+8] = super().keyboard_action()
        return delta

    def step(self):
        if self.ended:
            self.reset()
        proposal = self.player(self.obs)
        pressed = False
        if self.manual:
            delta = self.keyboard_action()
            pressed = bool(np.any(delta))
            action = self.env.manual_action(delta) if hasattr(self.env, 'manual_action') else delta
            action = np.asarray(action, dtype=np.float32).clip(-1., 1.)
        else:
            action = proposal
        self.taps.clear()
        nxt, reward, done, info = self.env.step(action)
        self.frame += 1
        if pressed and not stopped(self.packet.run):
            cut = done and not info['success'] and self.frame == self.env.horizon
            self.packet.append(self.obs, action, nxt, reward, done, proposal, cut)
        else:
            self.packet.flush()
        self.obs, self.action, self.info = nxt, action, info
        self.reward, self.total = reward, self.total + reward
        self.ended = done
        if done:
            self.next_draw = 0.

    def learner_label(self):
        run = self.runs[self.index]
        if stopped(run):
            return '已停止更新，接管仅预览', GOLD
        try:
            age = time.time() - (run/'status.json').stat().st_mtime
        except OSError:
            age = float('inf')
        if age > 30:
            return '未收到近期学习器状态', GOLD
        return '在线训练', GREEN

    def panel(self, d):
        i = self.index
        color = GOLD if self.manual or self.paused else GREEN
        arm = '右臂' if self.side else '左臂'
        title = ('暂停  ·  ' if self.paused else '') + ('人工接管  ' + arm if self.manual else '策略控制')
        text(d, 22, 33, 'CoArm7', 26, WHITE, True)
        text(d, 151, 33, '关节控制  /  SAC', 17, BLUE, True)
        for j, name in enumerate(TITLES):
            x = TAB_X + TAB_W*j
            d.rounded_rectangle((x, 13, x+TAB_W-7, 55), 5, fill=GREEN if i == j else CARD)
            fg = BG if i == j else WHITE if self.valid[j] else DIM
            text(d, x+72, 34, f'{j+1}   {name}', 17, fg, i == j, 'mm')
        text(d, 795, 34, title, 18, color, True)
        text(d, W-22, 34, f'{self.frame*self.env.dt:.2f} s', 18, DIM, False, 'rm')
        d.rectangle((VIEW, TOP, W, TOP+HEIGHT), fill=CARD)
        x, r = VIEW+19, W-22
        stage = int(self.info.get('stage', 0))
        label = '本局未完成' if self.ended and not self.info['success'] else STAGES[i][stage]
        text(d, x, 102, '本局阶段', 16, DIM)
        text(d, r, 102, f'{stage} / {len(STAGES[i])-1}', 16, BLUE, False, 'rm')
        text(d, x, 139, label, 26, color, True)
        for k, (key, value) in enumerate(self.readings()):
            text(d, x, 183+32*k, key, 16, DIM)
            text(d, r, 183+32*k, value, 17, WHITE, False, 'rm')
        d.line((x, 241, r, 241), RULE)
        for j, (key, num) in enumerate([('即时奖励', self.reward), ('本局回报', self.total)]):
            xx = x + 151*j
            text(d, xx, 268, key, 15, DIM)
            text(d, xx, 300, f'{num:+.3f}', 22, GREEN if num >= 0 else GOLD, True)
        d.line((x, 330, r, 330), RULE)
        label, tone = self.learner_label()
        text(d, x, 360, label, 17, tone, True)
        s = self.stats
        rows = [('窗口权重', self.player.meta['updates']),
                ('学习器更新', s.get('updates', '—')), ('训练步数', s.get('steps', '—')),
                ('训练成功 / 回合', f"{s.get('successes','—')} / {s.get('episodes','—')}"),
                ('学习器收到纠偏帧', s.get('human_steps', '—')),
                ('本局已送纠偏帧', self.packet.sent)]
        for j, (key, value) in enumerate(rows):
            text(d, x, 402+39*j, key, 16, DIM)
            text(d, r, 402+39*j, value, 17, WHITE, False, 'rm')
        d.line((0, TOP+HEIGHT, W, TOP+HEIGHT), RULE, width=2)
        text(d, 21, 661, 'Tab  '+('交还策略' if self.manual else '人工接管'), 17, color, True)
        text(d, 215, 661, '空格  '+('继续' if self.paused else '暂停'), 16)
        text(d, 365, 661, 'V  全景', 16)
        text(d, 495, 661, 'Home  视角复位', 16)
        text(d, 700, 661, '退格  新回合', 16)
        text(d, 883, 661, 'Shift  精细 ×0.25', 16)
        text(d, W-22, 661, 'Esc  退出', 16, DIM, False, 'rm')
        text(d, 21, 700, '左臂控制，右臂停放' if self.env.dim == 8 else
             f'接管后 Z 选左臂，X 选右臂    ·    当前{arm}', 16, BLUE, True)
        text(d, W-22, 700, '前键为正，后键为负    ·    松键保持，不计入纠偏', 15, DIM, False, 'rm')
        for j, label in enumerate(KEY_LABELS):
            bx, by = 20+(j%4)*294, 746+(j//4)*57
            d.rounded_rectangle((bx, by-22, bx+276, by+22), 5, fill=CARD)
            text(d, bx+11, by, ' / '.join(PAIRS[j].upper()), 15, BLUE, True)
            text(d, bx+76, by, label, 15)
            mid = bx + 231
            d.line((mid-33, by, mid+33, by), RULE, width=4)
            d.line((mid, by-6, mid, by+6), DIM)
            val = round(33.*self.action[j+8*self.side])
            if val:
                d.line((mid, by, mid+val, by), color, width=5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    board = JointWindow([args.root/name for name in TASKS], args.seed)
    pg.display.set_caption('CoArm7  |  Joint HIL-SERL  |  1 / 2 / 3')
    try:
        board.run()
    finally:
        board.close()
