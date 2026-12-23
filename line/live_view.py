"""Read-only CoArm7 monitor. Run from the repository root. ESC closes only this viewer."""
import argparse
import bisect
from functools import lru_cache
import json
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ASSETS = Path(__file__).resolve().parents[1] / 'assets'
W, H, VIEW, HEIGHT = 1200, 850, 856, 590
BG, PANEL, GRID = '#0c1420', '#142235', '#2a4056'
TEXT, DIM, MINT, BLUE, GOLD = '#edf5fa', '#a4bbd0', '#64e6bd', '#75cfff', '#ffc482'
STAGES = ['左爪抓取', '左爪提起', '左臂递送', '双爪交接', '右臂对准', '下压插入', '松爪检查', '装配完成']
RUNS = ('pure02', 'pure01')


# Display-only geometry for live view and video export. No stepping or control.
def xyz(values):
    return ' '.join(f'{v:.9g}' for v in values)


def material(asset, name, rgb, spec='.22', shine='.36', emission='0'):
    ET.SubElement(asset, 'material', name=name, rgba=rgb + ' 1',
                  specular=spec, shininess=shine, emission=emission)


def solid(parent, mat, p, size, kind='box', **attrs):
    return ET.SubElement(parent, 'geom', type=kind, pos=xyz(p), size=xyz(size),
                         material=mat, contype='0', conaffinity='0', **attrs)


def box(parent, mat, p, full, **attrs):
    return solid(parent, mat, p, np.asarray(full) * .5, **attrs)


def studio(width, height):
    model = ET.parse(ASSETS / 'line_scene.xml').getroot()
    model.find('compiler').set('meshdir', str(ASSETS))
    model.find('visual/global').attrib.update(offwidth=str(width), offheight=str(height))
    robot = ET.parse(ASSETS / 'robot.xml').getroot()
    # Reuse every robot STL and all original link frames, without changing robot.xml.
    model.find('compiler').attrib.update(robot.find('compiler').attrib)
    for include in robot.findall('include'):
        include.set('file', str(ASSETS / include.get('file')))
    for child in robot:
        if child.tag != 'compiler':
            model.append(child)
    a = model.find('asset')
    material(a, 'slate', '.152 .201 .269', '.34')
    material(a, 'edge', '.328 .393 .481', '.39')
    material(a, 'navy', '.052 .079 .121')
    material(a, 'slot', '.085 .124 .169')
    material(a, 'light', '.84 .85 .83')
    material(a, 'dimm', '.03 .43 .275', '.19')
    material(a, 'gold', '.99 .674 .186', '.55', '.64', '.11')
    material(a, 'ic', '.059 .083 .114', '.28', '.34')
    material(a, 'etch', '.24 .30 .354')
    material(a, 'copper', '.047 .59 .405', '.19')
    material(a, 'pcb', '.029 .218 .229')
    material(a, 'pad', '.67 .726 .805', '.48')
    material(a, "rubber", ".076 .116 .143", ".11", ".29")
    material(a, "stripe", ".98 .694 .078", ".19", ".33", ".11")
    material(a, "turquoise", ".021 .475 .509", ".41", ".43")
    material(a, "roller", ".52 .59 .64", ".67", ".54")
    return model


def platform(world, x, y, bottom):
    """Machined stand, with its top flush against the underside of the socket."""
    surface = bottom - .006
    mount = ET.SubElement(world, 'body', name='bench', pos=xyz([x, y, surface]))
    box(mount, 'navy', (0, 0, -.0165), (.128, .338, .009))
    box(mount, 'edge', (0, 0, -.0105), (.13, .34, .003))
    box(mount, 'slate', (0, 0, -.0045), (.13, .34, .009))
    # The appearance of the mounting plate is ornamental. Its outer dimensions
    # match the training support, 130 mm across, 340 mm along the socket.
    for s in [-1, 1]:
        for sign in [-1, 1]:
            x, y = s*.051, sign*.156
            for mat, h, size in [('navy', .00002, .0048), ('edge', .00004, .0037),
                                 ('ic', .00006, .0019)]:
                solid(mount, mat, (x, y, h), (size, .00001), 'cylinder')
        for k in range(3):
            box(mount, 'navy', (s*(.052+k*.0032), 0, .000015), (.0015, .27, .00003))
        for k in range(2):
            box(mount, 'navy', (s*(.032+k*.0035), 0, .000015), (.0015, .27, .00003))
    for s in [-1,1]:
        p = s*.096
        col_h = .544
        box(mount, 'slate', (0, p, -.021-col_h*.5), (.068, .063, col_h))
        for sign in [-1, 1]:
            box(mount, 'edge', (sign*.033, p, -.021-col_h*.5), (.0022, .061, col_h))
            box(mount, 'navy', (sign*.0342, p-.011, -.021-col_h*.5), (.0002, .004, col_h))
            box(mount, 'navy', (sign*.0342, p+.011, -.021-col_h*.5), (.0002, .004, col_h))
    box(mount, 'navy', (0,0,-.5745), (.13, .34, .019))


def socket(world, x, y, bottom):
    housing = ET.SubElement(world, 'body', name='socket', pos=xyz([x, y, bottom]))
    # 24 x 178 mm real opening, 14 mm high. No hull spans the opening.
    box(housing, 'navy', (0,0,-.003), (.036, .190, .006))
    for s in (-1, 1):
        box(housing, 'slot', (s*.015,0,.0065), (.006, .178, .013))
        box(housing, 'edge', (s*.015,0,.0135), (.006, .178, .001))
        box(housing, 'light', (0,s*.092,.007), (.036, .006, .014))
        for k in range(-20,21):
            box(housing, 'ic', (s*.01801, k*.0042, .0065), (.00002, .0007, .010))
        # Short contacts sit on the inside wall, with no surfaces over the opening.
        for k in range(-36,37):
            if k != -4:
                box(housing, 'gold', (s*.01199,k*.0023,.008), (.00002, .0011, .007))


def memory(world, center, yaw):
    """170 x 60 x 16 mm training part; decorative detail stays inside these limits."""
    board = ET.SubElement(world, 'body', name='module', pos=xyz(center), euler=xyz([0,0,yaw]))
    # Gold contacts occupy the bottom 11 mm of the front and back faces.
    box(board, 'dimm', (0,0,.0055), (.013,.17,.049))
    box(board, 'dimm', (0,0,-.0245), (.0156,.170,.011))
    for sign in (-1,1):
        for k in range(-36,37):
            if k != -4:
                box(board, 'gold', (sign*.0079, k*.00218, -.025), (.0002,.00178,.009))
        # Solid flat end grips and an array of ICs in the recessed central panel.
        for end in (-1,1):
            box(board, 'dimm', (sign*.00725,end*.0675,.0055), (.0015,.035,.049))
        box(board, 'dimm', (sign*.00725,0,.02775), (.0015,.10,.0045))
        box(board, 'dimm', (sign*.00725,0,-.016), (.0015,.10,.006))
        for center_y in np.linspace(-.0405,.0405,6):
            for offset in np.arange(-3,4)*.0018:
                box(board, 'copper', (sign*.00656,center_y+offset,-.009),
                    (.00012,.00035,.010))
                box(board, 'gold', (sign*.00656,center_y+offset,.021),
                    (.00012,.0006,.0006))
            box(board, 'pcb', (sign*.0066,center_y,.006), (.0002,.0148,.026))
            box(board, 'ic', (sign*.00735,center_y,.006), (.0013,.014,.025))
            box(board, 'etch', (sign*.008,center_y-.0045,.0158), (.00001,.0012,.0012))
            for k in range(9):
                box(board, 'pad', (sign*.007,center_y+.00145*(k-4),-.0073),
                    (.0006,.00065,.0013))
            for j in (-1,0,1):
                offset = center_y + j*.0047
                box(board, 'etch', (sign*.00685,offset,.0233), (.0007,.0026,.00125))
                for end in (-1,1):
                    box(board, 'pad', (sign*.00685,offset+end*.0013,.0233),
                        (.00071,.00064,.0013))


def conveyor(world, x, y, z):
    """520 x 210 mm belt with a visual stripe layer advancing along X.

    x, y, z are the world coordinates of the centre of the upper belt surface.
    Set the 'stripes' mocap position to (x + distance % .04, y, z). All other
    parts are static. No visual part supplies forces or recorded joint poses.
    """
    body = ET.SubElement(world, 'body', name='conveyor', pos=xyz([x,y,z]))
    stripes = ET.SubElement(world, 'body', name='stripes', mocap='true', pos=xyz([x,y,z]))

    # The centre section and the exposed roller arcs span x = [-.26, .26].
    box(body, 'rubber', (0,0,-.0045), (.48,.21,.009))
    box(body, 'navy', (0,0,-.026), (.478,.205,.034))
    box(body, 'slate', (0,0,-.048), (.438,.21,.010))
    for side in (-1, 1):
        # A belt-edge guide and extruded rail stay below the moving surface.
        box(body, 'turquoise', (0,side*.109,-.026), (.477,.008,.04))
        box(body, 'pad', (0,side*.109,-.0069), (.46,.0084,.002))
        box(body, 'navy', (0,side*.1131,-.03), (.42,.00025,.004))
        box(body, 'slate', (0,side*.107,-.048), (.46,.012,.006))
        for x0 in np.linspace(-.196,.196,7):
            solid(body, 'roller', (x0,side*.1134,-.018), (.0028,.0005),
                  'cylinder', euler='1.57079633 0 0')
        # End rollers turn about Y. Showing the axle ends keeps the entry and
        # exit of the line legible without putting a frame across its top.
        for mat, radius, width in [('roller',.020,.210), ('slate',.018,.227),
                                   ('stripe',.013,.228), ('ic',.009,.229),
                                   ('roller',.005,.230)]:
            solid(body, mat, (side*.24,0,-.020), (radius,width/2),
                  'cylinder', euler='1.57079633 0 0')
        # Two stations each carry two upright legs with recessed T slots.
        for s in (-1, 1):
            x_leg, y_leg = side*.19, s*.083
            h = z-.070
            box(body, 'edge', (x_leg,y_leg,-.053-h*.5), (.032,.032,h))
            for outward in (-1,1):
                box(body, 'navy', (x_leg,y_leg+outward*.01605,-.053-h*.5),
                    (.005,.0002,h))
                box(body, 'navy', (x_leg+outward*.01605,y_leg,-.053-h*.5),
                    (.0002,.005,h))
            box(body, 'slate', (x_leg,y_leg,-.068), (.041,.041,.03))
            solid(body, 'slate', (x_leg,y_leg,-z+.008), (.025,.009), 'cylinder')
            solid(body, 'navy', (x_leg,y_leg,-z-.004), (.027,.003), 'cylinder')
        box(body, 'slate', (side*.19,0,-z+.111), (.025,.134,.027))

    # Repeat at 40 mm intervals. The 12 visible dashes always remain inside
    # the end rollers under translation by [0, 40) mm.
    for k in range(12):
        dx = -.24 + .04*k
        box(stripes, 'etch', (dx,0,.000016), (.001,.205,.000032))
        for side in (-1, 1):
            box(stripes,'stripe',(dx,side*.084,.000065),(.006,.033,.00005))
            box(stripes,'stripe',(dx,side*.058,.000065),(.006,.006,.00005))
    return stripes


def scene(width=VIEW, height=HEIGHT):
    root = studio(width, height)
    world = root.find('worldbody')
    platform(world, .35, -.26, .59)
    socket(world, .35, -.26, .59)
    memory(world, [.32, .26, .62], 0.)
    conveyor(world, .42, .26, .59)
    for name in ('module', 'socket', 'bench'):
        world.find(f'body[@name="{name}"]').set('mocap', 'true')
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m, cam)
    return m, mj.MjData(m), cam


def place(m, d, f):
    names = f.get('names')
    q = np.asarray(f['q']).reshape(26)
    d.qpos[:] = q[[names.index(m.joint(k).name) for k in range(26)]] if names else q
    mid = lambda name: m.body(name).mocapid[0]
    d.mocap_pos[mid('module')] = np.asarray(f['p']).reshape(3)
    d.mocap_quat[mid('module')] = np.asarray(f['r']).reshape(4)
    slot = np.asarray(f['slot']).reshape(3)
    d.mocap_pos[mid('socket')] = slot
    d.mocap_pos[mid('bench')] = slot - [0., 0., .006]
    d.mocap_pos[mid('stripes'), 0] = .42 + (f.get('speed', 0) * f['t']) % .04
    mj.mj_forward(m, d)


def load(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def stamp(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.


class Source:
    """Live frames have a short TTL. Replay is always labelled independently."""
    def __init__(self, root):
        self.root = root
        self.live = root / 'pure02_live'
        self.last_live, self.last_frame = 0., None
        self.idx, self.frames, self.check, self.updated = -1, [], 0., 0.

    def new_clip(self, now):
        clips = []
        for run in RUNS:
            files = sorted((self.root / (run + '_eval')).glob('iter_*/sample.json'))
            if files:
                clips.append((run, files[-1]))
        for name in ('pure02_live',):
            file = self.root / name / 'sample.json'
            if file.is_file():
                clips.append((name, file))
        self.frames = []
        for _ in clips:
            self.idx = (self.idx + 1) % len(clips)
            source, path = clips[self.idx]
            raw = load(path)
            meta = raw.get('sample', raw)
            if not isinstance(meta, dict) or not meta.get('frames'):
                continue
            self.frames = meta.pop('frames')
            self.times = [f['t'] for f in self.frames]
            self.meta = dict(meta, origin=source)
            self.start = now
            return

    def get(self):
        now = time.monotonic()
        path = self.live / 'frame.json'
        ts = stamp(path)
        if time.time() - ts < 2.0 and ts != self.last_live:
            frame = load(path)
            if all(k in frame for k in ('q', 'p', 'r', 'slot', 't', 'stage')):
                self.last_live, self.last_frame = ts, frame
                self.frames = []
        if time.time() - self.last_live < 2.0:
            return dict(self.last_frame, live=True, origin='pure02_live')
        if now >= self.check:
            self.check = now + .5
            ts = stamp(self.live / 'sample.json')
            if ts > self.updated:
                self.updated, self.idx, self.frames = ts, -2, []
            if not self.frames:
                self.new_clip(now)
        if not self.frames:
            return None
        t = now - self.start + self.times[0]
        k = bisect.bisect_right(self.times, t) - 1
        result = {**self.meta, **self.frames[k], 'live': False, 'end': self.times[-1]}
        if t > self.times[-1] + .7:
            self.frames, self.check = [], 0.
        return result


@lru_cache(None)
def font(size, bold):
    weight = 'Bold' if bold else 'Regular'
    path = f'/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc'
    return ImageFont.truetype(path, size, index=2)


def text(d, x, y, s, size=16, color=TEXT, bold=False, anchor='lm'):
    d.text((x, y), str(s), font=font(size, bold), fill=color, anchor=anchor)


def read_log(path, cem=False):
    rows = []
    if path.is_file():
        with path.open('rb') as fh:
            fh.seek(max(0, path.stat().st_size - 600000))
            for line in fh:
                try:
                    row = json.loads(line)
                    if cem and all(k in row for k in ('iteration', 'count', 'mean_reward', 'aligned',
                                                      'seated', 'success', 'peak_left', 'peak_right')):
                        rows.append(row)
                    elif not cem and 'full' in row.get('train', {}):
                        rows.append(row)
                except ValueError:
                    continue
    return rows[-240:]


def plot(d, y, curve, width):
    if not curve:
        return
    lo, hi = min(v for i, v in curve), max(v for i, v in curve)
    for h in (80, 114, 148):
        d.line((20, y+h, 322, y+h), GRID)
    points = [(20 + 300*i/max(1, width-1), y+148-66*(v-lo)/max(.01, hi-lo))
              for i, v in curve]
    if len(points) > 1:
        d.line(points, MINT, width=2)
    x, z = points[-1]
    d.ellipse((x-3, z-3, x+3, z+3), MINT)


def metrics(root):
    image = Image.new('RGB', (W - VIEW, HEIGHT), PANEL)
    d = ImageDraw.Draw(image)
    text(d, 20, 28, '训练记录', 20, TEXT, True)
    text(d, 322, 28, '传送带开局', 15, DIM, anchor='rm')
    for j, run in enumerate(RUNS):
        base = root / run
        path = base / 'metrics.jsonl'
        rows = read_log(path)
        y = 59 + j * 259
        d.line((20, y-4, 322, y-4), GRID)
        done = (base / 'finished.json').exists()
        active = not done and time.time() - stamp(path) < 20
        state = '已结束' if done else '更新中' if active else '历史记录'
        text(d, 20, y+21, 'PPO · ' + run, 17, BLUE, True)
        if not rows:
            text(d, 320, y+21, '等待记录', 15, DIM, anchor='rm')
            continue
        text(d, 322, y+21, f"第 {rows[-1]['iteration']} 轮  ·  {state}", 15,
             MINT if active else DIM, anchor='rm')
        full = [r['train']['full'] for r in rows]
        stats = full[-30:]
        n = sum(r['episodes'] for r in stats)
        mean = sum(r['reward_sum'] for r in stats) / n if n else None
        text(d, 20, y+55, '近 30 轮平均回报', 15, DIM)
        text(d, 322, y+55, f'{mean:+.2f}' if n else '—', 23, TEXT, True, 'rm')
        curve = []
        for i in range(len(full)):
            window = full[max(0, i-29):i+1]
            count = sum(r['episodes'] for r in window)
            if count:
                curve.append((i, sum(r['reward_sum'] for r in window) / count))
        plot(d, y, curve, len(full))
        text(d, 20, y+168, f"第 {rows[0]['iteration']} – {rows[-1]['iteration']} 轮", 13, DIM)
        text(d, 322, y+168, f'近 30 轮共 {n} 局', 13, DIM, anchor='rm')
        final = ('withdrawn', '撤离') if 'withdrawn' in stats[-1] else ('seated','入槽')
        for i, (key, title) in enumerate([('lift','提起'), ('handoff','交接'), final]):
            value = sum(r[key] for r in stats) / n if n else None
            x = 21 + 101*i
            text(d, x, y+201, title, 14, DIM)
            text(d, x, y+226, f'{value:.1%}' if n else '—', 18, TEXT, True)
    return image


def dashboard(rgb, record, panel):
    image = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(image)
    image.paste(panel, (VIEW, 76))
    text(d, 24, 36, 'CoArm7', 29, TEXT, True)
    text(d, 172, 38, '双臂内存条装配   /   MuJoCo', 20, DIM)
    text(d, W-22, 37, time.strftime('%H:%M:%S'), 20, DIM, anchor='rm')
    if record is None:
        text(d, 420, 360, '等待训练帧或评估回放', 24, DIM, anchor='mm')
        return image
    f = record
    image.paste(Image.fromarray(rgb), (0, 76))
    live = f['live']
    status = ('训练直播' if f.get('mode') == 'train' else '实时评估') if live else '评估回放'
    color = MINT if live else GOLD
    text(d, 560, 37, '●  ' + status, 18, color, True)
    title = f.get('label') or f['origin']
    iteration = f.get('iteration')
    if iteration is not None:
        title += f'   第 {iteration} 轮'
    text(d, 695, 37, title[:26], 16, TEXT)
    timecode = f"{float(f['t']):.2f} s"
    if not live:
        timecode += f"  /  {f['end']:.2f} s"
    text(d, 24, 699, '仿真时间    ' + timecode, 17, DIM)
    reward = f.get('reward')
    text(d, 366, 699, '即时奖励    ' + ('—' if reward is None else f'{reward:+.3f}'), 17)
    force = f.get('forces')
    text(d, 621, 699, '指垫接触力 (N)', 16, DIM)
    for j in range(2):
        pair = '—' if force is None else ' / '.join(f'{v:.2f}' for v in np.asarray(force).reshape(2, 2)[j])
        text(d, 788+201*j, 699, ['左爪  ', '右爪  '][j] + pair, 16, [GOLD, BLUE][j])
    k = min(7, max(0, int(f['stage'])))
    for i, label in enumerate(STAGES):
        x = 23 + i * 145
        d.rounded_rectangle((x, 737, x+136, 786), 6, fill=MINT if i == k else PANEL)
        text(d, x+68, 760, f'{i+1}  {label}', 16, BG if i == k else DIM, i == k, 'mm')
    text(d, 23, 816, '高亮表示当前动作阶段   ·   右栏统计与画面独立   ·   未记录的数据以 — 表示', 15, DIM)
    text(d, W-22, 816, 'Esc   关闭看板', 15, DIM, anchor='rm')
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('var/mjline'))
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--fps', type=int, default=20)
    args = parser.parse_args()
    if args.snapshot is None:
        os.environ.setdefault('SDL_RENDER_DRIVER', 'software')
        os.environ.setdefault('SDL_FRAMEBUFFER_ACCELERATION', '0')
        import pygame
        pygame.display.init()
        screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption('CoArm7  |  MuJoCo  •  DIMM')
        clock = pygame.time.Clock()
    m, d, cam = scene()
    source = Source(args.root)
    deadline = 0
    with mj.Renderer(m, HEIGHT, VIEW, max_geom=5000) as renderer:
        while True:
            if not args.snapshot:
                for e in pygame.event.get():
                    if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                        return
            if time.monotonic() >= deadline:
                panel = metrics(args.root)
                deadline = time.monotonic() + 1.
            f = source.get()
            rgb = None
            if f:
                place(m, d, f)
                renderer.update_scene(d, camera=cam)
                rgb = renderer.render()
            image = dashboard(rgb, f, panel)
            if args.snapshot:
                image.save(args.snapshot)
                return
            screen.blit(pygame.image.fromstring(image.tobytes(), image.size, 'RGB'), (0, 0))
            pygame.display.flip()
            clock.tick(args.fps)


if __name__ == '__main__':
    main()
