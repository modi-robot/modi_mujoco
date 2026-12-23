"""Side-by-side MuJoCo playback.

python3 show_assembly.py assembly.json CoArm7-assembly [--fps 24] [--preview]
Every displayed pose is sampled directly from the recorded physics states.
The wide shot is locked; only the close-up camera transitions to the socket.
Use --preview to save a still at every recorded task milestone.
"""
import argparse
import os
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from live_view import ET, conveyor, memory, mj, platform, socket, studio

W, H = 1440, 810
TOP, VIEW_H, SPLIT = 76, 602, 864
BG, WHITE, DIM = '#0d1623', '#f4f8fa', '#becddd'
MUTED, LINE = '#99aec2', '#304155'
RIGHT, LEFT, ACTIVE, WARN = '#76d8ff', '#ffc080', '#78e8bc', '#ffb17d'


@lru_cache(None)
def font(size, bold):
    weight = 'Bold' if bold else 'Medium'
    fonts = Path(os.getenv('COARM7_FONTS', '/usr/share/fonts')) / 'opentype/noto'
    name = fonts / f'NotoSansCJK-{weight}.ttc'
    return ImageFont.truetype(str(name if name.exists() else fonts/'NotoSansCJK-Regular.ttc'), size, index=2)


def setup(data, clean=False):
    root = studio(1920 if clean else SPLIT, 1080 if clean else VIEW_H)
    quality = root.find('visual/quality')
    quality.set('shadowsize', '3072' if clean else '1536')
    quality.set('offsamples', '4' if clean else '2')
    world = root.find('worldbody')
    platform(world, *data['slot'])
    socket(world, *data['slot'])
    memory(world, [.32, .26, .62], 0.)
    conveyor(world, .42, .26, .59)
    world.find('body[@name="module"]').set('mocap', 'true')
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    return model, mj.MjData(model)


def camera(azimuth, elevation, distance):
    view = mj.MjvCamera()
    view.azimuth, view.elevation, view.distance = azimuth, elevation, distance
    view.lookat[:] = [.245, .045, .736]
    return view


def player(data, prefix, preview, fps, clean=False):
    m, d = setup(data, clean)
    board = m.body('module').mocapid[0]
    belt = m.body('stripes').mocapid[0]
    order = [data['names'].index(m.joint(j).name) for j in range(m.njnt)]
    wide, close = mj.MjvCamera(), camera(166, -15, .644)
    mj.mjv_defaultFreeCamera(m, wide)
    frames = data['frames']
    times = np.array([f['t'] for f in frames], dtype=float)
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Expected finite, increasing frame timestamps')
    started_late = (data.get('test') == 'left_already_holding' or frames[0]['stage'] >= 2)
    scenario = '左爪持件开局' if started_late else '内存条装配'
    method = data.get('label') or '自主控制'
    if data.get('iteration') is not None:
        method += f"   第 {data['iteration']} 轮"
    if data.get('evaluation'):
        method += '    ·    ' + data['evaluation']
    elif data.get('seed') is not None:
        method += f"    ·    种子 {data['seed']}"
    method = 'MuJoCo    ·    ' + method
    out = Path(os.getenv('COARM7_VIDEO', 'var/mjline/video')) / prefix
    out.parent.mkdir(parents=True, exist_ok=True)
    slot = np.asarray(data['slot']).reshape(3)
    destination = out.with_name(out.name + '.mp4')
    poster = out.with_name(out.name + '.png')

    def place(f):
        d.qpos[:] = np.asarray(f['q']).reshape(-1)[order]
        d.mocap_pos[board] = np.asarray(f['p']).reshape(3)
        d.mocap_quat[board] = np.asarray(f['r']).reshape(4)
        d.mocap_pos[belt] = [.42 + ((data['speed'] * f['t']) % .04), .26, .59]
        mj.mj_forward(m, d)

    # Stage s denotes the next test in LineTask.score(). Never infer successful
    # insertion from proximity or a convenient camera angle.
    stages = np.array([int(f['stage']) for f in frames])
    if np.any((stages < 0) | (stages > 7)):
        raise ValueError('Expected task stages 0 through 7')
    milestones = np.flatnonzero(np.r_[True, stages[1:] != stages[:-1]])
    verified = (data.get('verified') is True and not started_late and
                stages[0] == 0 and stages[-1] == 7 and np.all(np.diff(stages) >= 0))
    best = len(frames) - 1 if verified else int(np.argmax(stages))
    print(f'{len(frames)} samples, {times[-1]:.3f}s, final stage {stages[-1]}, '
          f'verified={verified}', flush=True)

    def draw(k, r1, r2):
        f = frames[k]
        stage = stages[k]
        place(f)
        if clean:
            r1.update_scene(d, camera=wide)
            return Image.fromarray(r1.render())
        p = d.mocap_pos[board]
        # Follow the moving contacts until the socket can stay in frame.
        gap = np.linalg.norm((p - slot)[:2])
        a = float(np.clip((.183 - gap)/.158, 0, 1)) if stage >= 4 else 0.
        a = a*a*(3-2*a)
        close.lookat[:] = (1-a)*(p+[0., 0., .043]) + a*(slot+[0., 0., .064])
        close.azimuth = 166 - 15*a
        close.elevation = -15 - 5*a
        close.distance = .644 - .092*a
        close_label = '插槽近景' if a > .62 else '夹爪近景'

        force = np.asarray(f['forces'], float).reshape(2, 2) if 'forces' in f else None
        status = ['接近工件', '左爪提起', '左爪递送', '双爪交接', '右爪对准插槽',
                  '向下插入', '松爪后检查稳定性', '装配完成' if verified else '到达终点'][stage]
        alert = False
        if force is not None:
            if stage == 3 and force[0].max() < .02:
                status = '左爪松开'
            if stage >= 4 and force[0].max() >= .02:
                status, alert = '左爪再次接触', True
            elif stage in (4, 5) and force[1].min() <= .04:
                status, alert = '右爪接触不足', True
            elif stage == 4 and gap > .08 and f.get('right_only'):
                status = '右爪单独运送'
            elif stage == 6 and force.max() >= .02:
                status = '右爪卸力'
        # Show recorded contact samples, not the forces of this playback
        # model. Geometry is sufficient only for distances in older logs.
        R = d.body('module').xmat.reshape(3, 3)
        dy = np.array([[0., .085, 0.], [0., -.085, 0.]])
        delta = (p - slot) + (dy - [0., 0., .030]) @ R.T - dy
        xy = float(f.get('xy_mm', 1000*np.linalg.norm(delta[:, :2], axis=1).max()))
        z = float(f.get('z_mm', 1000*delta[:, 2].max()))
        fixture = f.get('socket_force')
        canvas = Image.new('RGB', (W, H), BG)
        for r, cam, x in ((r1, wide, 0), (r2, close, SPLIT + 3)):
            r.update_scene(d, camera=cam)
            canvas.paste(Image.fromarray(r.render()), (x, TOP))
        g = ImageDraw.Draw(canvas)

        def write(x, y, value, size, color=WHITE, bold=False, anchor='lm', width=None):
            while width and g.textlength(value, font=font(size, bold)) > width and size > 15:
                size -= 1
            if width and g.textlength(value, font=font(size, bold)) > width:
                while value and g.textlength(value+'…', font=font(size, bold)) > width:
                    value = value[:-1]
                value += '…'
            g.text((x, y), value, font=font(size, bold), anchor=anchor, fill=color)

        g.rectangle((30, 24, 35, 53), fill=ACTIVE)
        write(51, 38, 'CoArm7', 30, WHITE, True)
        write(204, 38, '双臂协作', 26, WHITE, True)
        write(333, 39, scenario, 21, DIM)
        write(1214, 39, method, 20, DIM, anchor='rm', width=705)
        g.line((1242, 23, 1242, 53), fill=LINE, width=2)
        write(1406, 38, f'{times[k]:.2f}  s', 26, WHITE, True, 'rm')
        for x, phrase, color in [(25, '机器人右臂', RIGHT), (SPLIT-169, '机器人左臂', LEFT),
                                 (SPLIT + 24, close_label, WHITE)]:
            width = 145 if x < SPLIT else 123
            g.rounded_rectangle((x, TOP+17, x+width, TOP+58), radius=6, fill='#101d2c')
            g.ellipse((x+14, TOP+33, x+23, TOP+42), fill=color)
            write(x+33, TOP+37, phrase, 19, color, True)

        def force_text(j):
            if force is None:
                return '未记录'
            return f'{force[j,0]:.2f} / {force[j,1]:.2f} N'

        cols = ((30, '当前动作', status, WARN if alert else ACTIVE),
                (267, '右爪双指受力', force_text(1), RIGHT),
                (535, '左爪双指受力', force_text(0), LEFT),
                (804, '两端最大水平偏差', f'{xy:.2f} mm', WHITE),
                (1036, '较高一端距槽底', f'{z:.2f} mm', WHITE),
                (1262, '插槽受力', '未记录' if fixture is None else f'{fixture:.2f} N', WHITE))
        for j, (x, text, val, color) in enumerate(cols):
            if j:
                g.line((x-18, 704, x-18, 766), fill=LINE, width=1)
            width = (cols[j+1][0] if j < len(cols)-1 else W) - x - 35
            write(x, 714, text, 19, DIM, width=width)
            write(x, 751, val, 25, color, True, width=width)
        g.rectangle((30, 787, W-30, 791), fill=LINE)
        progress = 30 + (times - times[0])*(W-60)/max(1e-6, times[-1]-times[0])
        g.rectangle((30, 787, round(progress[k]), 791), fill=ACTIVE)
        for idx in milestones[1:]:
            x = round(progress[idx])
            g.line((x, 785, x, 793), fill=BG, width=3)
        return canvas

    # Choose the closest logged timestamp for each playback frame. No
    # averaging positions, optical interpolation or joint smoothing.
    width, height = (1920,1080) if clean else (W,H)
    with mj.Renderer(m, height if clean else VIEW_H, width if clean else SPLIT, max_geom=5000) as r1, \
            mj.Renderer(m, VIEW_H, W-SPLIT-3, max_geom=5000) as r2:
        draw(best, r1, r2).save(poster)
        if preview:
            for k in sorted(set(milestones) | {len(frames)-1}):
                draw(k, r1, r2).save(out.with_name(f'{prefix}-{k}.png'))
            return
        n = max(2, round((times[-1]-times[0])*fps) + 1)
        picks = np.searchsorted((times[:-1]+times[1:])/2, np.linspace(times[0], times[-1], n))
        tmp = out.with_name(f'{prefix}.tmp.mp4')
        args = ['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
                '-s', f'{width}x{height}', '-r', str(fps), '-i','-','-an','-c:v','libx264',
                '-threads','3','-crf','16','-preset','fast','-pix_fmt','yuv420p',
                '-movflags','+faststart',str(tmp)]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
            for j, k in enumerate(picks):
                image = draw(k, r1, r2)
                encoder.stdin.write(image.tobytes())
                if j % 48 == 0:
                    print('frame', j, '/', n, flush=True)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError('Video encoding failed')
        tmp.replace(destination)
        print(destination, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sample', type=Path)
    parser.add_argument('prefix', type=str)
    parser.add_argument('--fps', type=float, default=24.)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--clean', action='store_true', help='Clean, locked 1080p wide view')
    cfg = parser.parse_args()
    if Path(cfg.prefix).name != cfg.prefix or not 1 <= cfg.fps <= 120:
        parser.error('Expected a plain filename and 1 to 120 frames per second')
    data = json.loads(cfg.sample.read_text())
    scores = cfg.sample.with_name('summary.json')
    if scores.is_file() and data.get('example') is not None:
        score = json.loads(scores.read_text())
        if (score.get('updates') == data.get('iteration') and score.get('seed') == data.get('seed')
                and score.get('example') == data['example'] and len(score.get('reached', [])) == 7):
            data['evaluation'] = (f"评测选段  ·  全程完成 {score['reached'][-1]}/{score['count']}")
    player(data, cfg.prefix, cfg.preview, cfg.fps, cfg.clean)
