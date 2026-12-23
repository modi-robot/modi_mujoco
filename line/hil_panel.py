"""Human-in-the-loop MuJoCo display and manual keyboard controls.

Call input() before every step, show(frame, stats) after it and close() in a
finally clause. Pass through policy outputs unchanged whenever manual is False.
The controller never reads the displayed object or fixture coordinates.
"""
import os
import time

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from . import live_view as view
else:
    import live_view as view


class Panel:
    """One keyboard, one simulated robot. All axes use the robot base frame."""

    def __init__(self, env):
        os.environ.setdefault("SDL_RENDER_DRIVER", "software")
        os.environ.setdefault("SDL_FRAMEBUFFER_ACCELERATION", "0")
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame
        self.pg = pygame
        pygame.display.init()
        self.screen = pygame.display.set_mode((view.W, view.H))
        pygame.display.set_caption("CoArm7  |  LeRobot  •  HIL-SERL")
        self.env = env
        self.manual = self.joint_mode = self.paused = self.quit = False
        self.arm = self.joint = 0
        self.held = set()
        self.focus = True
        self.frame = self.stats = None
        self.next_draw = 0.
        self.model, self.data, self.wide = view.scene(view.W, view.H)
        self.wide_only = False
        self.full = None
        self.closeup = mj.MjvCamera()
        self.closeup.azimuth, self.closeup.elevation, self.closeup.distance = 162, -23, .54
        self.r1 = mj.Renderer(self.model, view.HEIGHT, view.VIEW, max_geom=5000)
        self.r2 = mj.Renderer(self.model, 268, view.W - view.VIEW, max_geom=5000)
        self.fk = mj.MjData(env.model)
        self.wrists = [env.model.body(s + "_4C2_base_link").id for s in "LR"]
        self.shown = [self.model.body(s + "_4C2_base_link").id for s in "LR"]
        self.arm_rate = float(env.rate[0])
        self.grip_rate = float(env.rate[7])
        self.fine = False

    def close(self):
        for renderer in (self.full, self.r2, self.r1):
            if renderer is not None:
                renderer.close()
        self.full = self.r1 = self.r2 = None
        self.pg.display.quit()

    def _camera_event(self, event):
        """Use MuJoCo's free camera. No interaction with the physics data."""
        p = self.pg
        height = view.H if self.wide_only else view.HEIGHT
        if not self.wide_only:
            x, y = getattr(event, 'pos', None) or p.mouse.get_pos()
            if x >= view.VIEW or not 62 <= y < 62 + height:
                return False
        if event.type == p.MOUSEWHEEL:
            action, dx, dy = mj.mjtMouse.mjMOUSE_ZOOM, 0., .05 * event.y
        elif event.buttons[0] or event.buttons[2]:
            action = (mj.mjtMouse.mjMOUSE_ROTATE_V if event.buttons[0]
                      else mj.mjtMouse.mjMOUSE_MOVE_V)
            dx, dy = event.rel[0] / height, event.rel[1] / height
        else:
            return False
        renderer = self.full if self.wide_only and self.full is not None else self.r1
        mj.mjv_moveCamera(self.model, action, dx, dy, renderer.scene, self.wide)
        return True

    def _velocity(self, v, w):
        """Map a user-specified twist at the pad centre to normalized rates."""
        if not np.any(v) and not np.any(w):
            return np.zeros(7)
        m, d = self.env.model, self.fk
        cols = slice(8*self.arm, 8*self.arm+7)
        dofs = slice(13*self.arm, 13*self.arm+7)
        q = self.env.q[0, cols].cpu().numpy()
        d.qpos[dofs] = q
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        body = self.wrists[self.arm]
        point = d.xpos[body] + .130 * d.xmat[body].reshape(3,3)[:,2]
        J = np.empty((6, m.nv))
        mj.mj_jac(m, d, J[:3], J[3:], point, body)
        A = J[:, dofs]
        A[3:] *= .15
        target = np.r_[v, .15*w]
        lo, hi = m.actuator_ctrlrange[cols].T
        for _ in range(8):
            rate = A.T @ np.linalg.solve(A @ A.T + .00025*np.eye(6), target)
            limited = ((q < lo+.004) & (rate < 0)) | ((q > hi-.004) & (rate > 0))
            if not np.any(limited):
                break
            A[:, limited] = 0.
        return rate / max(self.arm_rate, np.max(np.abs(rate)))

    def _action(self, keys):
        p = self.pg
        out = np.zeros(16, dtype=np.float32)
        self.fine = p.K_LSHIFT in keys or p.K_RSHIFT in keys
        if not self.manual or not self.focus or not keys:
            return out

        def axis(plus, minus):
            return int(plus in keys) - int(minus in keys)

        def unit(x, y, z):
            a = np.array([x, y, z], dtype=float)
            return a / max(1., np.linalg.norm(a))

        first = 8*self.arm
        if self.joint_mode:
            out[first+self.joint] = .30 * axis(p.K_RIGHT,p.K_LEFT) / self.arm_rate
        else:
            v = unit(axis(p.K_s,p.K_w), axis(p.K_d,p.K_a), axis(p.K_q,p.K_e))
            w = unit(axis(p.K_u,p.K_j), axis(p.K_i,p.K_k), axis(p.K_o,p.K_l))
            out[first:first+7] = self._velocity(.075*v, .30*w)
        out[first+7] = .70 * axis(p.K_g,p.K_f) / self.grip_rate
        if self.fine:
            out *= .25
        return out.clip(-1., 1.)

    def input(self):
        """Return manual, action, reset, quit. A key tap lasts at least one tick."""
        p = self.pg
        taps = set()
        reset = False
        while True:
            changed = False
            for e in p.event.get():
                if e.type == p.QUIT:
                    self.quit = True
                elif e.type in (p.WINDOWFOCUSLOST, p.WINDOWMINIMIZED):
                    self.focus = False
                    self.held.clear()
                    taps.clear()
                    changed = True
                elif e.type == p.WINDOWFOCUSGAINED:
                    self.focus = True
                    changed = True
                elif e.type in (p.MOUSEMOTION, p.MOUSEWHEEL) and self.focus:
                    changed |= self._camera_event(e)
                elif e.type == p.KEYUP:
                    self.held.discard(e.key)
                elif e.type == p.KEYDOWN and self.focus and not getattr(e, 'repeat', False):
                    key = e.key
                    if key in (p.K_v, p.K_HOME):
                        if key == p.K_HOME:
                            mj.mjv_defaultFreeCamera(self.model, self.wide)
                        else:
                            self.wide_only = not self.wide_only
                        changed = True
                        continue
                    if key == p.K_ESCAPE:
                        self.quit = True
                    elif key == p.K_TAB:
                        self.manual = not self.manual
                    elif key in (p.K_z,p.K_x):
                        self.arm = int(key == p.K_x)
                    elif key == p.K_m:
                        self.joint_mode = not self.joint_mode
                    elif p.K_1 <= key <= p.K_7:
                        self.joint = key - p.K_1
                    elif key == p.K_r:
                        reset = True
                        self.paused = False
                    elif key == p.K_SPACE:
                        self.paused = not self.paused
                    else:
                        if not self.paused and self.manual:
                            self.held.add(key)
                            taps.add(key)
                        continue
                    self.held.clear()
                    taps.clear()
                    changed = True
            if changed:
                self.next_draw = 0.
            if not self.paused or self.quit:
                if self.quit or reset:
                    self.held.clear()
                    taps.clear()
                return self.manual, self._action(self.held | taps), reset, self.quit
            if changed and self.frame is not None:
                self.show(self.frame, self.stats)
            elif changed:
                p.display.set_caption("CoArm7  |  Paused  •  Space to resume")
            p.time.wait(16)

    def show(self, frame, stats):
        """Rendering and the close-up camera are independent of control."""
        self.frame, self.stats = frame, stats
        now = time.monotonic()
        if now < self.next_draw and int(frame["stage"]) != 7:
            return
        self.next_draw = now + 1./30
        view.place(self.model, self.data, frame)
        if self.wide_only:
            if self.full is None:
                self.full = mj.Renderer(self.model, view.H, view.W, max_geom=5000)
            self.full.update_scene(self.data, camera=self.wide)
            image = Image.fromarray(self.full.render())
            if self.manual or self.paused:
                note = ("已暂停  " if self.paused else "") + ("人工接管  " if self.manual else "")
                view.text(ImageDraw.Draw(image),20,29,note+"V 返回面板",18,view.GOLD,True)
            self.screen.blit(self.pg.image.fromstring(image.tobytes(), image.size, "RGB"), (0,0))
            self.pg.display.flip()
            return
        if self.manual:
            wrist = self.shown[self.arm]
            center = self.data.xpos[wrist] + self.data.xmat[wrist].reshape(3,3)[:,2]*.130
        else:
            center = np.asarray(frame["p"]).reshape(3)
        self.closeup.lookat[:] = center + [0., 0., .025]
        canvas = Image.new("RGB", (view.W,view.H), view.BG)
        d = ImageDraw.Draw(canvas)
        d.rectangle((view.VIEW,62,view.W,652),fill=view.PANEL)
        for renderer, cam, x in ((self.r1,self.wide,0),(self.r2,self.closeup,view.VIEW)):
            renderer.update_scene(self.data, camera=cam)
            canvas.paste(Image.fromarray(renderer.render()),(x,62))
        self._draw(d,frame,stats)
        self.screen.blit(self.pg.image.fromstring(canvas.tobytes(),canvas.size,"RGB"), (0,0))
        self.pg.display.flip()

    def _draw(self,d,f,s):
        dim, blue, mint, gold = view.DIM, view.BLUE, view.MINT, view.GOLD
        state = "已暂停" if self.paused else "人工接管" if self.manual else "策略控制"
        color = gold if self.manual or self.paused else mint
        limb = ["左臂", "右臂"][self.arm]
        mode = f"关节 J{self.joint+1}" if self.joint_mode else "末端"
        status = "  ·  请点击窗口" if self.manual and not self.focus else ""
        speed = "微动 ×0.25" if self.fine else "标准速度"
        text = view.text
        text(d,22,31,"CoArm7",26,view.TEXT,True)
        text(d,149,32,"MuJoCo  /  LeRobot HIL-SERL",17,blue,True)
        text(d,415,31,"●  "+state+status,19,color,True)
        text(d,740,32,f"{limb}  ·  {mode}  ·  {speed}",17,view.TEXT)
        text(d,1178,31,f"{float(f['t']):.2f} s",19,dim,anchor='rm')
        d.rounded_rectangle((870,74,1001,106),4,fill=view.BG)
        text(d,935,90,(limb+"夹爪" if self.manual else "工件")+"近景",15,blue,True,"mm")
        text(d,874,352,"指垫接触力",16,view.TEXT,True)
        text(d,1180,352,"单位  N",14,dim,anchor='rm')
        pads=np.asarray(f.get("forces",[0.]*4)).reshape(2,2)
        for j, fingers in enumerate(pads):
            text(d,874+156*j,384,["左","右"][j]+f"  {fingers[0]:.1f} / {fingers[1]:.1f}",16,[gold,blue][j])
        d.line((874,409,1180,409),view.GRID)
        text(d,874,432,"在线训练",17,view.TEXT,True)
        text(d,1180,432,"权重  "+str(s.get("policy","—")),15,mint,anchor='rm')
        loss = s.get("loss")
        loss_label = f"{float(loss):.4f}" if isinstance(loss, (float,int,np.number)) else "—"
        values = [("交互步数",s.get('steps',0),"更新数",s.get('updates',0)),
                  ("结束回合",s.get('episodes',0),"自主完成",s.get('success',0)),
                  ("接管段数",s.get('interventions',0),"接管帧",s.get('human_steps',0)),
                  ("示范帧",s.get('demo_steps',0),"损失",loss_label)]
        for i,(a,b,c,e) in enumerate(values):
            y=466+i*32
            for x,label,num in ((874,a,b),(1030,c,e)):
                text(d,x,y,label,14,dim)
                text(d,x+149,y,num,15,view.TEXT,anchor='rm')
        d.line((874,586,1180,586),view.GRID)
        for x,label,num in ((874,"即时奖励",f.get("reward",0)), (1030,"本局回报",s.get("return",0))):
            text(d,x,616,label,14,dim)
            text(d,x+149,616,f"{float(num or 0):+.3f}",16,mint,True,"rm")
        for i,label in enumerate(view.STAGES):
            x=19+146*i
            on=int(f["stage"])==i
            d.rounded_rectangle((x,665,x+138,703),5,fill=color if on else view.PANEL)
            text(d,x+69,684,f"{i+1}  {label}",16,view.BG if on else dim,on,"mm")
        toggle = "交还策略" if self.manual else "人工接管"
        resume = "继续" if self.paused else "暂停"
        text(d,24,731,"Tab  "+toggle,17,color,True)
        text(d,227,731,"Z / X   左臂 / 右臂",16)
        text(d,468,731,"M   末端 / 关节",16)
        text(d,681,731,"空格   "+resume,16)
        text(d,853,731,"R   重置回合",16)
        text(d,1173,731,"Esc   退出",16,dim,anchor="rm")
        if self.joint_mode:
            text(d,24,777,"1 – 7   选择关节              ← / →   负向 / 正向              关节速度上限  0.30 rad/s",17,blue)
        else:
            text(d,24,774,"W / S   前后 (−X / +X)     A / D   左右 (−Y / +Y)     Q / E   上下 (+Z / −Z)",16,blue)
            text(d,1174,774,"平移上限  75 mm/s",16,blue,anchor="rm")
        text(d,24,819,"F / G   张开 / 闭合",16,gold,True)
        text(d,218,819,"按住 Shift   微动",16,dim)
        text(d,409,819,"V  全景    Home  复位视角",15,mint)
        if not self.joint_mode:
            text(d,1174,819,"U/J  I/K  O/L   分别绕 X Y Z 正转 / 反转     角速度上限  0.30 rad/s",16,dim,anchor="rm")
        else:
            text(d,1174,819,"夹爪电机速度上限  0.70 rad/s",16,dim,anchor="rm")
