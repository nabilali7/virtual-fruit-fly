"""Stage 2 window: the whole brain live. Each dot is one neuron at its real position."""
from __future__ import annotations

import sys
import threading
import time

import glfw
import mujoco as mj  # used here only to draw text
import numba as nb
import numpy as np
import psutil
from OpenGL import GL

from .brain import Brain
from .probe import group

# key, label, neuron group, Hz, does it have usable left/right groups?
STIMULI = (
    ("1", "small target (LC10a)", "LC10a", 100, True),
    ("2", "LC9, walk drive", "LC9", 100, True),
    ("3", "close object (LC16)", "LC16", 100, True),
    ("4", "looming shadow (LC4+LPLC2)", "looming", 100, True),
    ("5", "sugar on mouth", "sugar", 150, True),
    ("6", "water on mouth", "neu_water", 200, False),
    ("7", "antenna touched (JO-C/E)", "neu_JON_CE", 150, False),
    ("8", "smell of vinegar etc.", "smell", 50, True),
)
READOUTS = (  # cell type in the annotations, short name, what it is known for
    ("DNa02", "DNa02", "turn to that side"), ("DNa01", "DNa01", "turn to that side"),
    ("DNp09", "DNp09", "walk forward"), ("DNg100", "DNg100", "walk forward"),
    ("MDN", "MDN", "walk backward"), ("DNp01", "DNp01", "escape (giant fibre)"),
    ("CB0701", "MN9", "extend mouth to feed"), ("DNg62", "aDN1", "groom antennae"),
)
SIDES = (("both", None), ("left", "left"), ("right", "right"))
CHUNK = 10.0  # ms


@nb.njit(nogil=True, cache=True, fastmath=True)
def _trace(recent, glow, spikes, keep):
    """Fade the firing traces and add new spikes. Returns how many neurons are active."""
    active = 0
    for i in range(recent.shape[0]):
        s = np.float32(spikes[i])
        recent[i] = recent[i] * keep + s
        glow[i] = np.float32(1) if s > 0 else glow[i] * np.float32(0.82)
        active += recent[i] > np.float32(0.35)  # fired in the last ~0.1 s
    return active


class BrainRunner(threading.Thread):
    def __init__(self, brain: Brain):
        super().__init__(daemon=True)
        self.brain = brain
        self.on: set[int] = set()
        self.side = 0
        self.paused = self.want_reset = False
        self.corrected = True
        self.changed = True
        self.running, self.error = True, None
        self.rate, self.achieved, self.ms = 1.0, 0.0, 0.0
        self.glow = np.zeros(brain.n, np.float32)
        self.hz = np.zeros((len(READOUTS), 2))
        self.cells = [[brain.find(t, s) for s in ("left", "right")] for t, _, _ in READOUTS]
        self.recent = np.zeros(brain.n, np.float32)
        self.active = 0

    def apply(self):
        b, side = self.brain, SIDES[self.side][1]
        if b.corrected != self.corrected:
            b.use(self.corrected)
        b.set_inputs([(group(b, STIMULI[k][2], side if STIMULI[k][4] else None), STIMULI[k][3])
                      for k in sorted(self.on)])

    def run(self):
        try:
            due = mark = time.perf_counter()
            done = 0.0
            while self.running:
                now = time.perf_counter()
                if now - mark > 0.5:
                    self.achieved, mark, done = done / 1000 / (now - mark), now, 0.0
                if self.want_reset:
                    self.want_reset = False
                    self.brain.reset(int(now * 1000) % 2**31)
                    self.recent[:] = 0
                    self.ms, self.changed = 0.0, True
                if self.changed:
                    self.changed = False
                    self.apply()
                if self.paused or now < due:
                    due = now if self.paused else due
                    time.sleep(0.002)
                    continue
                spikes = self.brain.run(CHUNK)
                keep = np.float32(np.exp(-CHUNK / 100))  # 0.1 s memory for the rates
                self.active = _trace(self.recent, self.glow, spikes, keep)
                scale = (1 - keep) / (CHUNK / 1000)
                self.hz = np.array([[self.recent[i].mean() * scale if len(i) else 0.0
                                     for i in pair] for pair in self.cells])
                self.ms += CHUNK
                done += CHUNK
                due = max(due + CHUNK / 1000 / self.rate, time.perf_counter() - 0.05)
        except Exception as e:
            self.error = e


class BrainCloud:
    """Every neuron as a dot at its real position; dots light up when they fire."""

    def __init__(self, brain: Brain):
        place = np.nan_to_num(brain.place, nan=0.0)
        ok = ~np.isnan(brain.place).any(1)
        middle = (np.min(brain.place[ok], 0) + np.max(brain.place[ok], 0)) / 2
        self.points = ((place - middle) * [1, -1, -1] / 420).astype(np.float32)
        self.points[~ok] = 99
        colours = {"optic": (.16, .24, .42), "visual_projection": (.20, .38, .52),
                   "visual_centrifugal": (.20, .38, .52), "sensory": (.18, .40, .26),
                   "descending": (.52, .30, .14), "motor": (.52, .30, .14)}
        self.base = np.full((brain.n, 3), (.30, .26, .40), np.float32)
        for name, c in colours.items():
            self.base[brain.super_class == name] = c
        self.base *= 0.75
        self.vbo = GL.glGenBuffers(2)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo[0])
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self.points.nbytes, self.points, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo[1])
        dim = self.base * 0.9
        GL.glBufferData(GL.GL_ARRAY_BUFFER, dim.nbytes, dim, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

    def draw(self, box, glow, zoom=1.0, spin=0.0, tilt=0.0, shift=(0, 0), dot=1.0):
        x, y, width, height = box
        GL.glUseProgram(0)
        GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
        GL.glViewport(x, y, width, height)
        for off in (GL.GL_LIGHTING, GL.GL_TEXTURE_2D, GL.GL_DEPTH_TEST, GL.GL_CULL_FACE):
            GL.glDisable(off)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_ONE, GL.GL_ONE)
        GL.glBlendEquation(GL.GL_MAX)  # brightest dot wins, so only firing looks bright
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        a = width / height
        # MuJoCo leaves only the far half of the depth range visible, so keep every dot in it
        GL.glOrtho(-a / zoom, a / zoom, -1 / zoom, 1 / zoom, -300, 100)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadIdentity()
        GL.glTranslatef(*shift, 0)
        GL.glRotatef(tilt, 1, 0, 0)
        GL.glRotatef(spin, 0, 1, 0)
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glEnableClientState(GL.GL_COLOR_ARRAY)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo[0])
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, None)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo[1])
        GL.glColorPointer(3, GL.GL_FLOAT, 0, None)
        GL.glPointSize(1.5 * dot)
        GL.glDrawArrays(GL.GL_POINTS, 0, len(self.points))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        lit = np.flatnonzero(glow > 0.05)
        if len(lit):
            p = self.points[lit]
            c = np.outer(glow[lit], (1.0, .75, .25)).astype(np.float32)
            GL.glVertexPointer(3, GL.GL_FLOAT, 0, p)
            GL.glColorPointer(3, GL.GL_FLOAT, 0, c)
            GL.glPointSize(4 * dot)
            GL.glDrawArrays(GL.GL_POINTS, 0, len(lit))
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
        GL.glDisableClientState(GL.GL_COLOR_ARRAY)
        GL.glPopAttrib()


class BrainWindow:
    def __init__(self, brain: Brain, size=(1280, 760)):
        self.runner = BrainRunner(brain)
        self.spin, self.tilt, self.zoom, self.mouse = 0.0, 0.0, 1.0, None
        self.fps = 0.0
        if not glfw.init():
            raise RuntimeError("Could not open a window (GLFW failed to start).")
        self.win = glfw.create_window(*size, "Virtual fruit fly - brain only", None, None)
        if not self.win:
            raise RuntimeError("Could not open a 3D window (OpenGL is not available).")
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        self.gpu = GL.glGetString(GL.GL_RENDERER).decode(errors="replace")
        self.text = mj.MjrContext(mj.MjModel.from_xml_string("<mujoco/>"),
                                  mj.mjtFontScale.mjFONTSCALE_150)
        self.cloud = BrainCloud(brain)
        glfw.set_key_callback(self.win, self.on_key)
        glfw.set_scroll_callback(self.win, self.on_scroll)
        glfw.set_cursor_pos_callback(self.win, self.on_move)

    def on_key(self, _w, key, _sc, action, _mods):
        if action != glfw.PRESS:
            return
        r = self.runner
        if glfw.KEY_1 <= key < glfw.KEY_1 + len(STIMULI):
            r.on = r.on ^ {key - glfw.KEY_1}
            r.changed = True
        elif key == glfw.KEY_0:
            r.on, r.changed = set(), True
        elif key == glfw.KEY_S:
            r.side, r.changed = (r.side + 1) % 3, True
        elif key == glfw.KEY_O:
            r.corrected = not r.corrected
            r.want_reset = True
        elif key == glfw.KEY_SPACE:
            r.paused = not r.paused
        elif key == glfw.KEY_R:
            r.want_reset = True
        elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
            r.rate = max(r.rate / 2, 1 / 64)
        elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
            r.rate = min(r.rate * 2, 1.0)
        elif key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(self.win, True)

    def on_scroll(self, _w, _dx, dy):
        self.zoom = float(np.clip(self.zoom * 1.1 ** dy, 0.4, 12))

    def on_move(self, w, x, y):
        last, self.mouse = self.mouse, (x, y)
        if last and glfw.get_mouse_button(w, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            self.spin += (x - last[0]) * 0.4
            self.tilt = float(np.clip(self.tilt + (y - last[1]) * 0.4, -90, 90))

    def draw(self):
        r = self.runner
        width, height = glfw.get_framebuffer_size(self.win)
        if not width or not height:
            time.sleep(0.05)
            return
        rect = self.rect = mj.MjrRect(0, 0, width, height)
        GL.glClearColor(.03, .03, .05, 1)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        self.cloud.draw((0, 0, width, height), r.glow, self.zoom, self.spin, self.tilt, (.12, .12))
        self.panels(rect)

    def panels(self, rect):
        r, g, font = self.runner, mj.mjtGridPos, mj.mjtFont.mjFONT_NORMAL
        side = SIDES[r.side][0]
        left = ["Stimulate"] + [f"[{k}]" for k, *_ in STIMULI]
        right = [f"side: {side}  (S changes it)"]
        for i, (_, label, _, _, sided) in enumerate(STIMULI):
            note = "" if sided else "  (left cells only)"
            right.append(("ON   " if i in r.on else "off  ") + label + note)
        mj.mjr_overlay(font, g.mjGRID_TOPLEFT, rect, "\n".join(left), "\n".join(right), self.text)
        names, rates = ["Key neurons"], ["left | right   known job in real flies"]
        for (_, name, job), (a, b) in zip(READOUTS, r.hz):
            names.append(name)
            rates.append(f"{a:3.0f} | {b:3.0f} Hz   {job}")
        mj.mjr_overlay(font, g.mjGRID_TOPRIGHT, rect, "\n".join(names), "\n".join(rates), self.text)
        flow = "PAUSED" if r.paused else f"{r.achieved:.2f}x real time (asked {r.rate:g}x)"
        wiring = "with smell-centre fixes" if r.corrected else "as published (can run away)"
        mj.mjr_overlay(font, g.mjGRID_BOTTOMLEFT, rect,
                       "Firing now\nBrain clock\nTime flow\nWiring\nFrames\n"
                       "Keys",
                       f"{r.active} of {len(r.glow)} neurons\n{r.ms / 1000:.1f} s\n{flow}\n"
                       f"{wiring}  (O switches)\n{self.fps:.0f} /s\n"
                       "0 all off   Space pause   - = speed   R reset   drag, wheel   Esc",
                       self.text)
        mj.mjr_overlay(font, g.mjGRID_BOTTOMRIGHT, rect,
                       "Brain only. For brain and body together: start.bat", "", self.text)

    def screenshot(self, path):
        from PIL import Image
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        raw = GL.glReadPixels(0, 0, self.rect.width, self.rect.height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
        img = np.frombuffer(raw, np.uint8).reshape(self.rect.height, self.rect.width, 3)
        Image.fromarray(img[::-1]).save(path)

    def run(self, seconds=None, shots=None, keys=None):
        """`shots` and `keys` ({time: value}) are for self-tests."""
        r = self.runner
        sys.setswitchinterval(0.0005)  # let the brain and drawing threads alternate quickly
        r.start()
        start = mark = time.perf_counter()
        frames, log = 0, []
        shots, keys = dict(shots or {}), dict(keys or {})
        try:
            while not glfw.window_should_close(self.win):
                if r.error:
                    raise RuntimeError(f"Brain stopped: {r.error}") from r.error
                now = time.perf_counter()
                for at in [a for a in keys if now - start >= a]:
                    self.on_key(None, keys.pop(at), 0, glfw.PRESS, 0)
                self.draw()
                for at in [a for a in shots if now - start >= a]:
                    self.screenshot(shots.pop(at))
                glfw.swap_buffers(self.win)
                glfw.poll_events()
                frames += 1
                if now - mark >= 1:
                    self.fps = frames / (now - mark)
                    log.append((round(now - start), round(self.fps), round(r.achieved, 2), r.active,
                                r.hz.round().astype(int).tolist()))
                    mark, frames = now, 0
                if seconds and now - start > seconds:
                    break
        finally:
            r.running = False
            r.join(timeout=2)
            glfw.terminate()
        return log, psutil.Process().memory_info().rss / 1e6
