"""Live MuJoCo / LeRobot dashboard. Only a network or operator can issue actions.

python panel.py --runs /path/sorter01/sac /path/drawer01/sac /path/balance01/sac
The learner receives complete transitions only for operator-assisted trials.
"""
import argparse
from functools import lru_cache
from importlib import import_module
import json
import os
from pathlib import Path
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
os.environ.setdefault('SDL_RENDER_DRIVER', 'software')
os.environ.setdefault('SDL_FRAMEBUFFER_ACCELERATION', '0')

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pygame as pg
from actor import Player

W, H, VIEW, HEIGHT, TOP = 1200, 850, 866, 564, 68
BG, CARD, RULE = '#0c1420', '#142235', '#2d4155'
WHITE, DIM, GREEN, BLUE, GOLD = '#eff7ff', '#a7bccf', '#6ce8bf', '#83cbff', '#ffc47d'
TASKS = ('sorter', 'drawer', 'balance')
TITLES = ('动态分拣', '拉开抽屉', '托盘平衡')
STAGES = (
    ('接近来料', '双爪抓稳', '提离带面', '移至料箱', '释放检查', '分拣完成'),
    ('接近把手', '夹稳把手', '拉出抽屉', '松爪撤离', '开柜完成'),
    ('调节倾角', '进入目标', '保持稳定', '平衡完成'),
)
PAIRS = ('qa', 'ws', 'ed', 'rf', 'uj', 'ik', 'ol', 'p;')
TAB_X, TAB_W = 310, 153


@lru_cache(None)
def font(size, bold):
    weight = 'Bold' if bold else 'Regular'
    path = f'/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc'
    return ImageFont.truetype(path, size, index=2)


def text(draw, x, y, value, size=16, color=WHITE, bold=False, anchor='lm'):
    draw.text((x,y), str(value), fill=color, font=font(size,bold), anchor=anchor)


class Corrections:
    """Keep the pre-intervention prefix so that only assisted episodes are sent."""
    def __init__(self, run):
        self.inbox = run/'inbox'
        self.rows = []
        self.assisted = False
        self.sent = 0

    def append(self, obs, action, next_obs, reward, done, manual):
        self.assisted |= manual
        human = manual and bool(np.any(action))
        self.rows.append((obs.copy(), action.copy(), next_obs.copy(), reward, done, human))
        if self.assisted and (len(self.rows) >= 24 or done):
            self.flush(end=done)

    def flush(self, end=True):
        # Interrupted transitions keep their real next observation, never
        # the initial state of the next trial. Only physical terminals are done.
        if self.assisted:
            self.inbox.mkdir(parents=True, exist_ok=True)
            fields = ('obs','action','next_obs','reward','done','human')
            while len(self.rows) >= 24 or (end and self.rows):
                chunk = self.rows[:24]
                batch = {name:np.asarray(values, dtype=bool if name in ('done','human') else np.float32)
                         for name,values in zip(fields,zip(*chunk),strict=True)}
                name = self.inbox/f'{time.time_ns()}.npz'
                tmp = name.with_suffix('.part')
                with tmp.open('wb') as fp:
                    np.savez(fp,**batch)
                tmp.replace(name)
                del self.rows[:len(chunk)]
                self.sent += int(batch['human'].sum())
        if end:
            self.rows.clear()


class Dashboard:
    def __init__(self, runs, seed):
        pg.display.init()
        self.screen = pg.display.set_mode((W,H))
        pg.display.set_caption('CoArm7  |  MuJoCo  •  LeRobot  •  HIL-SERL  |  1 / 2 / 3')
        self.runs = [Path(path).resolve() for path in runs]
        self.rng = np.random.default_rng(seed)
        self.index = None
        self.renderer = self.full = self.packet = None
        self.camera = mj.MjvCamera()
        self.held, self.taps = set(), set()
        self.valid = [False]*3
        self.keyboard = [[ord(k) for k in pair] for pair in PAIRS]
        self.focus, self.active = True, True
        self.manual = self.paused = self.wide = False
        self.next_status = self.next_draw = self.next_step = 0.
        self.notice, self.notice_until = '', 0.
        self.total, self.reward = 0., 0.
        self.frame, self.info = 0, {}
        self.ended = False
        self.stats = {}

    def close_view(self):
        if self.packet is not None:
            self.packet.flush()
            self.packet = None
        for renderer in (self.full,self.renderer):
            if renderer is not None:
                renderer.close()
        self.renderer = self.full = None

    def close(self):
        self.close_view()
        pg.display.quit()

    def alert(self, message):
        self.notice, self.notice_until = message, time.monotonic()+2.
        self.next_draw = 0.

    def home(self):
        az, el, distance, center = self.env.camera
        self.camera.azimuth, self.camera.elevation, self.camera.distance = az,el,distance
        self.camera.lookat[:] = center

    def select(self, idx):
        if idx == self.index:
            return
        path = self.runs[idx]/'latest.pt'
        if not path.is_file():
            self.alert(TITLES[idx]+'等待权重')
            return
        player = Player(path)
        module = import_module(TASKS[idx])
        env = module.Task()
        if not env.dim == len(module.LABELS) <= len(PAIRS):
            raise ValueError('Action labels must cover all controls')
        self.close_view()
        self.index, self.player, self.env = idx, player, env
        self.labels, self.stats = module.LABELS, {}
        self.display_data = mj.MjData(env.m)
        self.renderer = mj.Renderer(env.m,HEIGHT,VIEW,max_geom=5000)
        self.home()
        self.reset(reload=False)

    def reset(self, reload=True):
        if self.packet is not None:
            self.packet.flush()
        run = self.runs[self.index]
        if reload and (run/'latest.pt').is_file():
            self.player = Player(run/'latest.pt')
        self.obs = self.env.reset(int(self.rng.integers(10_000_000,2_000_000_000)))
        self.packet = Corrections(run)
        self.frame, self.reward, self.total = 0, 0., 0.
        self.info = {}
        self.ended = False
        self.action = np.zeros(self.env.dim,np.float32)
        self.held.clear()
        self.taps.clear()
        self.next_draw = self.next_step = self.next_status = 0.

    def status(self, now):
        if now < self.next_status:
            return
        self.next_status = now+.4
        self.valid = [(p/'latest.pt').is_file() for p in self.runs]
        if self.index is None and any(self.valid):
            self.select(self.valid.index(True))
        if self.index is not None:
            try:
                self.stats = json.loads((self.runs[self.index]/'status.json').read_text())
            except (OSError, ValueError):
                pass

    def mouse(self, e):
        x,y = getattr(e, 'pos', None) or pg.mouse.get_pos()
        if e.type == pg.MOUSEBUTTONDOWN:
            if not self.wide and e.button == 1 and 10 < y < 58 and TAB_X<=x<TAB_X+3*TAB_W:
                self.select((x-TAB_X)//TAB_W)
            return
        if self.index is None or (not self.wide and (x>=VIEW or not TOP<=y<TOP+HEIGHT)):
            return
        height = H if self.wide else HEIGHT
        if e.type == pg.MOUSEWHEEL:
            kind, dx, dy = mj.mjtMouse.mjMOUSE_ZOOM, 0., .05*e.y
        elif e.buttons[0] or e.buttons[2]:
            kind = mj.mjtMouse.mjMOUSE_ROTATE_V if e.buttons[0] else mj.mjtMouse.mjMOUSE_MOVE_V
            dx,dy = e.rel[0]/height,e.rel[1]/height
        else:
            return
        renderer = self.full if self.wide and self.full is not None else self.renderer
        mj.mjv_moveCamera(self.env.m,kind,dx,dy,renderer.scene,self.camera)
        self.next_draw = 0.

    def events(self):
        for e in pg.event.get():
            if e.type == pg.QUIT:
                self.active = False
                break
            if e.type in (pg.WINDOWFOCUSLOST, pg.WINDOWMINIMIZED):
                self.focus = False
                self.held.clear()
                self.taps.clear()
                if self.manual:
                    self.paused = True
                self.next_draw = 0.
            elif e.type == pg.WINDOWFOCUSGAINED:
                self.focus = True
            elif e.type in (pg.MOUSEMOTION,pg.MOUSEBUTTONDOWN,pg.MOUSEWHEEL) and self.focus:
                self.mouse(e)
            elif e.type == pg.KEYUP:
                self.held.discard(e.key)
            elif e.type == pg.KEYDOWN and self.focus and not getattr(e,'repeat',False):
                k = e.key
                self.next_draw = 0.
                if k == pg.K_ESCAPE:
                    self.active = False
                    break
                if pg.K_1 <= k <= pg.K_3:
                    self.select(k-pg.K_1)
                elif self.index is None:
                    continue
                elif k == pg.K_v:
                    self.wide = not self.wide
                elif k == pg.K_HOME:
                    self.home()
                elif k == pg.K_BACKSPACE:
                    self.reset()
                elif k in (pg.K_TAB,pg.K_SPACE):
                    if k == pg.K_TAB:
                        self.manual = not self.manual
                    else:
                        self.paused = not self.paused
                    self.held.clear()
                    self.taps.clear()
                    self.next_step = 0.
                elif self.manual and not self.paused:
                    self.held.add(k)
                    self.taps.add(k)

    def keyboard_action(self):
        keys = self.held | self.taps
        scale = .25 if pg.K_LSHIFT in keys or pg.K_RSHIFT in keys else 1.
        return scale*np.array([int(p in keys)-int(n in keys)
                               for p,n in self.keyboard[:self.env.dim]], dtype=np.float32)

    def step(self):
        if self.ended:
            self.reset()
        action = self.keyboard_action() if self.manual else self.player(self.obs)
        self.taps.clear()
        nxt, reward, done, info = self.env.step(action)
        self.packet.append(self.obs,action,nxt,reward,done,self.manual)
        self.obs, self.action, self.info = nxt, action, info
        self.reward, self.total = reward, self.total+reward
        self.frame += 1
        self.ended = done
        if done:
            self.next_draw = 0.

    def render(self):
        if self.wide and self.full is None:
            self.full = mj.Renderer(self.env.m,H,W,max_geom=5000)
        renderer = self.full if self.wide else self.renderer
        d, shown = self.env.d, self.display_data
        shown.qpos[:] = d.qpos
        shown.mocap_pos[:] = d.mocap_pos
        shown.mocap_quat[:] = d.mocap_quat
        mj.mj_forward(self.env.m,shown)
        # A vertical shadow map avoids grazing-angle speckles on the grid.
        shown.light_xdir[-1] = (0.,0.,-1.)
        renderer.update_scene(shown,camera=self.camera)
        return Image.fromarray(renderer.render())

    def readings(self):
        f = self.info
        if self.index == 0:
            return [('提离带面',f"{f.get('carried',0)} / 2"),('正确入箱',f"{f.get('sorted',0)} / 2")]
        if self.index == 1:
            return [('抽屉开度',f"{f.get('open_mm',0):.1f} mm"),('指垫采样峰值',f"{f.get('peak_N',0):.1f} N")]
        return [('距目标中心',f"{f.get('error_mm',0):.1f} mm"),('持续稳定',f"{f.get('stable_s',0):.2f} s")]

    def panel(self, d):
        i = self.index
        mode = '人工接管' if self.manual else '策略控制'
        if self.paused:
            mode = '已暂停  ·  '+mode
        color = GOLD if self.manual or self.paused else GREEN
        text(d,22,33,'CoArm7',26,WHITE,True)
        text(d,151,33,'MuJoCo  /  SAC',18,BLUE,True)
        for j, title in enumerate(TITLES):
            x = TAB_X+TAB_W*j
            fill = GREEN if i==j else CARD
            fg = BG if i==j else WHITE if self.valid[j] else DIM
            d.rounded_rectangle((x,13,x+TAB_W-7,55),5,fill=fill)
            text(d,x+72,34,f'{j+1}   {title}',17,fg,i==j,'mm')
        text(d,795,34,'●  '+mode,18,color,True)
        text(d,W-22,34,f'{self.frame*self.env.dt:.2f} s',18,DIM,False,'rm')
        d.rectangle((VIEW,TOP,W,TOP+HEIGHT),fill=CARD)
        x,r = VIEW+19,W-22
        stage = int(self.info.get('stage',0))
        label = STAGES[i][stage]
        if self.ended and not self.info.get('success'):
            label = '本局未完成'
        text(d,x,102,'当前阶段',16,DIM)
        text(d,r,102,f'{stage} / {len(STAGES[i])-1}',16,BLUE,False,'rm')
        text(d,x,139,label,26,color,True)
        for k,(key,value) in enumerate(self.readings()):
            text(d,x,183+32*k,key,16,DIM)
            text(d,r,183+32*k,value,17,WHITE,False,'rm')
        d.line((x,241,r,241),RULE)
        for j,(key,num) in enumerate([('即时奖励',self.reward),('本局回报',self.total)]):
            xx = x+151*j
            text(d,xx,268,key,15,DIM)
            text(d,xx,300,f'{num:+.3f}',22,GREEN if num>=0 else GOLD,True)
        d.line((x,330,r,330),RULE)
        text(d,x,360,'在线训练',18,WHITE,True)
        text(d,r,360,'LeRobot   /   HIL-SERL',14,BLUE,True,'rm')
        s = self.stats
        rows = [('窗口权重',self.player.meta.get('updates',0)),
                ('学习器更新',s.get('updates','—')),('训练步数',s.get('steps','—')),
                ('训练成功 / 回合',f"{s.get('successes','—')} / {s.get('episodes','—')}"),
                ('已学习纠偏帧',s.get('human_steps','—')),
                ('本局已送纠偏帧',self.packet.sent)]
        for j,(k,v) in enumerate(rows):
            text(d,x,402+39*j,k,16,DIM)
            text(d,r,402+39*j,v,17,WHITE,False,'rm')
        d.line((0,TOP+HEIGHT,W,TOP+HEIGHT),RULE,width=2)
        text(d,21,661,'Tab  '+('交还策略' if self.manual else '人工接管'),17,color,True)
        text(d,217,661,'空格  '+('继续' if self.paused else '暂停'),16)
        text(d,369,661,'V  全景',16)
        text(d,497,661,'Home  视角复位',16)
        text(d,711,661,'退格  新回合',16)
        text(d,896,661,'Shift  精细 ×0.25',16)
        text(d,1178,661,'Esc  退出',16,DIM,False,'rm')
        text(d,21,700,'接管按键     前键为正向，后键为反向',15,DIM)
        text(d,1178,700,'←    动作输出    →',15,DIM,False,'rm')
        for j,title in enumerate(self.labels):
            bx = 20+(j%4)*294
            by = 746+(j//4)*57
            d.rounded_rectangle((bx,by-22,bx+276,by+22),5,fill=CARD)
            text(d,bx+11,by,' / '.join(PAIRS[j].upper()),15,BLUE,True)
            text(d,bx+76,by,title,15)
            mid = bx+231
            d.line((mid-33,by,mid+33,by),RULE,width=4)
            d.line((mid,by-6,mid,by+6),DIM)
            val = round(33.*self.action[j])
            if val:
                d.line((mid,by,mid+val,by),color,width=5)
        if len(self.labels)<=4:
            text(d,21,805,'左键拖动旋转    ·    右键平移    ·    滚轮缩放',16,DIM)
            text(d,1178,805,'仅接管回合写入训练队列',15,BLUE,False,'rm')

    def draw(self, now):
        if self.index is None:
            image = Image.new('RGB',(W,H),BG)
            text(ImageDraw.Draw(image),W/2,H/2,'CoArm7    ·    正在等待首个策略权重',24,BLUE,True,'mm')
        elif self.wide:
            image = self.render()
            if self.manual or self.paused:
                suffix = ('已暂停   ' if self.paused else '')+('人工接管   ' if self.manual else '')
                text(ImageDraw.Draw(image),18,30,suffix+'V  返回面板',18,GOLD,True)
        else:
            image = Image.new('RGB',(W,H),BG)
            image.paste(self.render(),(0,TOP))
            self.panel(ImageDraw.Draw(image))
        if now < self.notice_until:
            text(ImageDraw.Draw(image),20,TOP+28,self.notice,17,GOLD,True)
        self.screen.blit(pg.image.fromstring(image.tobytes(),image.size,'RGB'),(0,0))
        pg.display.flip()

    def run(self):
        while self.active:
            self.events()
            if not self.active:
                break
            now = time.monotonic()
            self.status(now)
            if self.index is not None and not self.paused and now >= self.next_step:
                self.step()
                self.next_step = now + (.45 if self.ended else self.env.dt)
            if now >= self.next_draw:
                self.draw(now)
                self.next_draw = now + (.20 if self.paused or self.index is None else 1./30)
            pg.time.wait(2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,nargs=3,required=True,metavar=('SORTER','DRAWER','BALANCE'))
    parser.add_argument('--seed',type=int,default=None)
    args = parser.parse_args()
    board = Dashboard(args.runs,args.seed)
    try:
        board.run()
    finally:
        board.close()
