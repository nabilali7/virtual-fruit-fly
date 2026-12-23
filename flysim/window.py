"""The live 3D window. Physics runs on its own thread; this one only draws and reads keys."""
from __future__ import annotations

import threading
import time

import glfw
import mujoco as mj
import numpy as np
import psutil
from OpenGL import GL

from .body import LEGS
from .fly import Fly

SPEEDS = (0.05, 0.1, 0.25, 0.5, 1.0)
# Scripted stage-1 tour: (seconds, speed mm/s, turn, caption). No brain involved.
DEMO = (
    (2.0, 0, 0.0, "standing"),
    (3.0, 10, 0.0, "slow walk"),
    (2.5, 22, 0.0, "fast walk"),
    (2.0, 12, 0.5, "turning left"),
    (2.0, 12, -0.5, "turning right"),
    (1.5, 0, 0.0, "standing"),
    (2.0, -6, 0.0, "backing up"),
)
HELP = (
    ("Arrows", "walk / turn (you drive)"), ("D", "demo tour on"), ("Space", "pause"),
    ("- and =", "slower / faster time"), ("R", "reset"), ("C", "camera follow on/off"),
    ("Drag", "orbit (right button: pan)"), ("Wheel", "zoom"), ("H", "hide this help"),
    ("Esc", "quit"))


class Runner(threading.Thread):
    """Steps the fly in real time and publishes a snapshot for drawing."""
    chunk = 0.004

    def __init__(self, fly: Fly):
        super().__init__(daemon=True)
        self.fly = fly
        self.paused = False
        self.rate = 1.0          # wanted simulated seconds per real second
        self.achieved = 0.0
        self.demo = True
        self.manual = (0.0, 0.0)
        self.want_reset = False
        self.running = True
        self.error = None
        self.demo_t = 0.0
        self.caption = ""
        self.publish()

    def publish(self):
        d, b = self.fly.body.data, self.fly.body
        self.mocap = d.mocap_pos.copy()
        self.snapshot = (d.qpos.copy(), d.time, b.ground_contacts(), self.speed_estimate(),
                         self.caption)

    def speed_estimate(self) -> float:
        """Forward speed averaged over about 0.2 s of simulated time."""
        b = self.fly.body
        now, p = b.data.time, b.position()
        track = getattr(self, "_track", [])
        if track and now < track[-1][0]:
            track = []
        track = [q for q in track if now - q[0] <= 0.2] + [(now, p, b.heading())]
        self._track = track
        t0, p0, h = track[0]
        if now - t0 < 0.05:
            return 0.0
        move = (p - p0) / (now - t0)
        return float(move[0] * np.cos(h) + move[1] * np.sin(h))

    def steer(self, dt):
        if self.demo:
            self.demo_t = (self.demo_t + dt) % sum(s[0] for s in DEMO)
            t = self.demo_t
            for length, speed, turn, caption in DEMO:
                if t < length:
                    break
                t -= length
            self.fly.command(speed, turn)
            self.caption = "demo tour: " + caption
        else:
            self.fly.command(*self.manual)
            speed, turn = self.manual
            self.caption = "you drive: " + ("walking" if speed or turn else "standing")

    def run(self):
        try:
            self._loop()
        except Exception as e:  # shown by the window instead of freezing silently
            self.error = e

    def restart(self):
        self.fly.reset()

    def advance(self, dt):
        self.fly.advance(dt)

    def _loop(self):
        chunk = self.chunk
        due = time.perf_counter()
        mark_real, mark_sim = due, 0.0
        while self.running:
            if self.want_reset:
                self.want_reset = False
                self.demo_t = 0.0
                self.restart()
                self.publish()
                due = time.perf_counter()
            now = time.perf_counter()
            if now - mark_real > 0.5:
                self.achieved = mark_sim / (now - mark_real)
                mark_real, mark_sim = now, 0.0
            if self.paused:
                due = now
                time.sleep(0.01)
                continue
            if now < due:
                time.sleep(min(due - now, 0.005))
                continue
            self.steer(chunk)
            self.advance(chunk)
            mark_sim += chunk
            if not np.isfinite(self.fly.body.data.qpos).all():
                raise RuntimeError("physics became unstable")
            self.publish()
            # If the PC can't keep up, run slower instead of building up a backlog.
            due = max(due + chunk / self.rate, time.perf_counter() - 0.05)


class Window:
    title = "Virtual fruit fly - body only"

    def __init__(self, fly: Fly, size=(1200, 760), runner: Runner | None = None):
        self.runner = runner or Runner(fly)
        self.model = fly.body.model
        self.view = mj.MjData(self.model)  # private copy, so drawing never blocks physics
        self.thorax = fly.body.thorax
        if not glfw.init():
            raise RuntimeError("Could not open a window (GLFW failed to start).")
        glfw.window_hint(glfw.SAMPLES, 4)
        self.win = glfw.create_window(*size, self.title, None, None)
        if not self.win:
            raise RuntimeError("Could not open a 3D window (OpenGL is not available).")
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        self.gpu = GL.glGetString(GL.GL_RENDERER).decode(errors="replace")
        self.cam = mj.MjvCamera()
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 8.5, 130, -22
        self.opt = mj.MjvOption()
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = 640, 480
        self.scene = mj.MjvScene(self.model, maxgeom=2000)
        self.ctx = mj.MjrContext(self.model, mj.mjtFontScale.mjFONTSCALE_150)
        self.follow, self.help = True, True
        self.fps = 0.0
        self.last_draw = time.perf_counter()
        self.held = set()
        self.mouse = None
        glfw.set_key_callback(self.win, self.on_key)
        glfw.set_scroll_callback(self.win, self.on_scroll)
        glfw.set_cursor_pos_callback(self.win, self.on_move)
        glfw.set_window_focus_callback(self.win, self.on_focus)

    # ---- input
    def on_key(self, _w, key, _sc, action, _mods):
        r = self.runner
        arrows = (glfw.KEY_UP, glfw.KEY_DOWN, glfw.KEY_LEFT, glfw.KEY_RIGHT)
        if key in arrows:
            if action == glfw.PRESS:
                self.held.add(key)
                r.demo = False
            elif action == glfw.RELEASE:
                self.held.discard(key)
            self.drive()
            return
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(self.win, True)
        elif key == glfw.KEY_SPACE:
            r.paused = not r.paused
        elif key == glfw.KEY_R:
            r.want_reset = True
        elif key == glfw.KEY_C:
            self.follow = not self.follow
        elif key == glfw.KEY_D:
            r.demo, r.demo_t = True, 0.0
        elif key == glfw.KEY_H:
            self.help = not self.help
        elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT, glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
            step = -1 if key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT) else 1
            i = min(max(SPEEDS.index(r.rate) + step, 0), len(SPEEDS) - 1)
            r.rate = SPEEDS[i]

    def on_focus(self, _w, focused):
        if not focused:  # key releases are lost when you switch windows
            self.held.clear()
            self.drive()

    def drive(self):
        h = self.held
        forward = (glfw.KEY_UP in h) - (glfw.KEY_DOWN in h)
        turn = (glfw.KEY_LEFT in h) - (glfw.KEY_RIGHT in h)
        self.runner.manual = (15.0 if forward > 0 else -6.0 if forward < 0 else 0.0,
                              (0.5 if forward else 1.0) * turn)

    def on_scroll(self, _w, _dx, dy):
        self.cam.distance = float(np.clip(self.cam.distance * 0.9 ** dy, 2, 200))

    def on_move(self, w, x, y):
        last, self.mouse = self.mouse, (x, y)
        if last is None:
            return
        dx, dy = x - last[0], y - last[1]
        if glfw.get_mouse_button(w, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            self.cam.azimuth -= dx * 0.3
            self.cam.elevation = float(np.clip(self.cam.elevation - dy * 0.3, -89, 5))
        elif glfw.get_mouse_button(w, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            self.follow = False
            a, s = np.radians(self.cam.azimuth), self.cam.distance * 0.0015
            self.cam.lookat[0] += s * (dx * np.sin(a) + dy * np.cos(a))
            self.cam.lookat[1] += s * (-dx * np.cos(a) + dy * np.sin(a))

    # ---- drawing
    def draw(self):
        r = self.runner
        qpos = r.snapshot[0]
        now = time.perf_counter()
        frame_dt, self.last_draw = now - self.last_draw, now
        self.view.qpos[:] = qpos
        self.view.mocap_pos[:] = r.mocap
        mj.mj_kinematics(self.model, self.view)
        mj.mj_camlight(self.model, self.view)
        self.place_wings()
        if self.follow:
            target = self.view.xpos[self.thorax] * [1, 1, 0] + [0, 0, max(0.8, self.view.xpos[self.thorax][2] - 0.3)]
            self.cam.lookat += (target - self.cam.lookat) * (1 - np.exp(-frame_dt / 0.05))
        rect = mj.MjrRect(0, 0, *glfw.get_framebuffer_size(self.win))
        if rect.width == 0 or rect.height == 0:  # minimised
            time.sleep(0.05)
            return
        mj.mjv_updateScene(self.model, self.view, self.opt, None, self.cam,
                           mj.mjtCatBit.mjCAT_ALL, self.scene)
        self.decorate()
        mj.mjr_render(rect, self.scene, self.ctx)
        self.rect = rect
        self.panels(rect)

    def place_wings(self):
        """For windows with a flying fly."""

    def decorate(self):
        """Extra shapes that are only drawn."""

    def panels(self, rect):
        r = self.runner
        _, t, feet, speed, caption = r.snapshot
        grid, font = mj.mjtGridPos, mj.mjtFont.mjFONT_NORMAL
        state = "PAUSED" if r.paused else f"{r.achieved:.2f}x real time (asked {r.rate:g}x)"
        down = "  ".join(l.upper() if f else "--" for l, f in zip(LEGS, feet))
        mj.mjr_overlay(font, grid.mjGRID_TOPLEFT, rect,
                       "Doing\nSpeed\nFeet down\nClock\nTime flow\nFrames",
                       f"{caption}\n{speed:.0f} mm/s\n{down}\n{t:.1f} s\n{state}\n{self.fps:.0f} /s",
                       self.ctx)
        mj.mjr_overlay(font, grid.mjGRID_BOTTOMRIGHT, rect,
                       "Body only: no brain here. For brain and body together: start.bat", "", self.ctx)
        if self.help:
            mj.mjr_overlay(font, grid.mjGRID_BOTTOMLEFT, rect,
                           "\n".join(k for k, _ in HELP), "\n".join(v for _, v in HELP), self.ctx)

    def screenshot(self, path):
        from PIL import Image
        img = np.zeros((self.rect.height, self.rect.width, 3), np.uint8)
        mj.mjr_readPixels(img, None, self.rect, self.ctx)
        Image.fromarray(img[::-1]).save(path)

    def run(self, seconds: float | None = None, shots: dict | None = None):
        """Show the window until closed (or for `seconds`, for self-tests)."""
        r = self.runner
        r.start()
        start = mark = time.perf_counter()
        frames, log = 0, []
        shots = dict(shots or {})
        try:
            while not glfw.window_should_close(self.win):
                if r.error:
                    raise RuntimeError(f"Simulation stopped: {r.error}") from r.error
                self.draw()
                now = time.perf_counter()
                for at in [a for a in shots if now - start >= a]:
                    self.screenshot(shots.pop(at))
                glfw.swap_buffers(self.win)
                glfw.poll_events()
                frames += 1
                if now - mark >= 1:
                    self.fps = frames / (now - mark)
                    log.append((self.fps, r.achieved))
                    mark, frames = now, 0
                if seconds and now - start > seconds:
                    break
        finally:
            r.running = False
            r.join(timeout=2)
            glfw.terminate()
        print("drawn by:", self.gpu)
        memory = psutil.Process().memory_info().rss / 1e6
        return log, memory
