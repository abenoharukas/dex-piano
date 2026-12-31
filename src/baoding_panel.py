"""GLFW viewer with two physical diameter controls and a live lap readout."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time

import glfw
import mujoco as mj

from src.baoding_motion import DEFAULT_PAIR, MIN_MM, MAX_MM
from scripts.plan_baoding import verified_policy, valid_orbit
from src.baoding_trial import Simulation
from src.baoding_policy import FastOrbitPolicy
from src.physics import CONTROL_DT
from src.visual_style import apply_unitree_dex5s_appearance, highlight_baoding_balls, translucent_fingers

PANEL = 310
ORBIT_SECONDS = 90.0
TRACK = (35, PANEL - 35)
ROWS = (190, 290)
BG = (.065, .085, .12)
CARD = (.12, .15, .2)
INK = (.91, .94, .98)
DIM = (.61, .7, .8)
MINT = (.35, .89, .74)
COLORS = ((1., .59, .22), (.18, .72, 1.))


def diameter_at(x):
    x = max(TRACK[0], min(TRACK[1], x))
    return MIN_MM + (x - TRACK[0]) * (MAX_MM - MIN_MM) / (TRACK[1] - TRACK[0])


def handle_at(diameter):
    left, right = TRACK
    return left + (right - left) * (diameter - MIN_MM) / (MAX_MM - MIN_MM)


class Trial(Simulation):
    def __init__(self, sizes):
        super().__init__(FastOrbitPolicy.configuration(*sizes))
        self.policy = None
        self.miss_command = False
        apply_unitree_dex5s_appearance(self.model)
        highlight_baoding_balls(self.model)
        self.fingers = set(translucent_fingers(self.model))

    @property
    def done(self):
        return self.policy is not None and (
            self.judge.dropped or self.data.time >= self.policy.duration_s - 1e-8
        )

    def advance(self):
        if self.policy is None or self.done:
            return
        self.step(self.policy, miss_command=self.miss_command)
        self.miss_command = False


class Panel:
    def __init__(self, window, sizes, camera):
        self.window = window
        self.sizes = list(sizes)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.verified = {}
        self.cancel = Event()
        self.pending = None
        self.attempt = 0
        self.cam = mj.MjvCamera()
        self.opt = mj.MjvOption()
        self.view = camera
        self.transparent = camera in ("palm_top", "orbit")
        self.paused = False
        self.drag = None
        self.restart()
        self.scene = mj.MjvScene(self.trial.model, maxgeom=1000)
        scale = glfw.get_framebuffer_size(window)[0] / glfw.get_window_size(window)[0]
        self.context = mj.MjrContext(self.trial.model, 200 if scale > 1.4 else 100)
        self.set_view(camera)
        glfw.set_mouse_button_callback(window, self.click)
        glfw.set_cursor_pos_callback(window, self.move)
        glfw.set_key_callback(window, self.key)
        glfw.set_scroll_callback(window, self.scroll)

    def set_view(self, name):
        self.view = name
        if name in ("free", "orbit"):
            self.cam.type = mj.mjtCamera.mjCAMERA_FREE
            self.cam.lookat[:] = [.004, .06, .165]
            self.cam.distance = .245
            self.cam.azimuth, self.cam.elevation = 108, -54
            if name == "orbit":
                self.cam.distance = .205
                self.cam.azimuth, self.cam.elevation = 72, -65
        else:
            self.cam.type = mj.mjtCamera.mjCAMERA_FIXED
            self.cam.fixedcamid = self.trial.model.camera(name).id

    def toggle_orbit(self):
        if self.view in ("free", "orbit"):
            # Keep the current angle and zoom when stopping or resuming.
            self.view = "free" if self.view == "orbit" else "orbit"
        else:
            self.set_view("orbit")

    def advance_camera(self, elapsed):
        if self.view != "orbit" or self.paused or self.drag is not None or self.trial.policy is None:
            return False
        self.cam.azimuth = (self.cam.azimuth + elapsed * 360 / ORBIT_SECONDS) % 360
        return True

    def restart(self, *, from_slider=False):
        self.cancel.set()
        if self.pending is not None:
            self.pending.cancel()
        self.cancel = token = Event()
        self.trial = Trial(self.sizes)
        self.paused = False
        self.drag = None
        self.message = "Checking two turns"
        self.error = False
        cached = self.verified.get(tuple(self.sizes))
        if cached is not None:
            cached.mode = "SETTLE"
            cached.feedback.reset()
            self.trial.policy = cached
            self.pending = None
            return

        sizes = tuple(self.sizes)
        attempt = self.attempt

        def progress(n, degrees):
            if not token.is_set():
                self.message = f"Planning {n}/2    {max(0., degrees)/360:.2f} turns"

        def prepare():
            # Let the user grab the second slider before spawning workers.
            if from_slider and token.wait(.25):
                raise InterruptedError("New size selected")
            return verified_policy(*sizes, progress=progress,
                                   cancelled=token.is_set, attempt=attempt)

        self.pending = self.executor.submit(prepare)

    def poll(self):
        if self.drag in (0, 1) or self.pending is None or not self.pending.done():
            return
        task, self.pending = self.pending, None
        try:
            policy = task.result()
            if policy.config != self.trial.config:
                raise ValueError("Unexpected plan dimensions")
            self.verified[tuple(self.sizes)] = policy
            self.trial.policy = policy
            self.attempt = 0
            print(f"Verified {self.sizes} mm. Starting playback.", flush=True)
        except Exception as exc:
            self.attempt += 1
            self.error = True
            self.message = "No verified motion"
            print(f"Planning failed for {self.sizes}: {exc}", flush=True)

    def close(self):
        self.cancel.set()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.context.free()

    def key(self, window, key, scancode, action, mods):
        if action != glfw.PRESS or self.drag is not None:
            return
        if key == glfw.KEY_SPACE:
            self.paused = not self.paused
        elif key == glfw.KEY_R and self.pending is None:
            self.restart()
        elif key == glfw.KEY_T:
            self.transparent = not self.transparent
        elif key == glfw.KEY_O:
            self.toggle_orbit()
        elif key == glfw.KEY_D and self.trial.policy is not None and not self.trial.done:
            self.trial.miss_command = True
            print(f"Skipping one control update at {self.trial.data.time:.2f}s", flush=True)
        elif key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)

    def click(self, window, button, action, mods):
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        x, y = glfw.get_cursor_pos(window)
        if action == glfw.RELEASE:
            if self.drag in (0, 1):
                self.move(window, x, y)
            self.release()
        else:
            self.press(x, y)

    def press(self, x, y):
        width, height = glfw.get_window_size(self.window)
        local = x - width + PANEL
        if local < 0:
            self.drag = "orbit"
            self.last = x, y
            return
        if not 20 <= local <= PANEL - 20:
            return
        for i, row in enumerate(ROWS):
            if abs(y - row) <= 22:
                self.cancel.set()
                self.drag = i
                self.attempt = 0
                offset = local - handle_at(self.sizes[i])
                self.grab_offset = offset if abs(offset) < 7 else 0.
                self.sizes[i] = diameter_at(local - self.grab_offset)
                return
        if 350 <= y <= 390:
            self.transparent = not self.transparent
        elif 402 <= y <= 442:
            if local < PANEL / 2:
                self.set_view("oblique" if self.view == "palm_top" else "palm_top")
            else:
                self.toggle_orbit()
        elif 454 <= y <= 494:
            self.sizes = list(DEFAULT_PAIR)
            self.attempt = 0
            self.restart()
        elif height - 83 <= y <= height - 35:
            if local < PANEL / 2:
                self.paused = not self.paused
            elif self.pending is None:
                self.restart()

    def release(self):
        if self.drag in (0, 1):
            self.restart(from_slider=True)
        self.drag = None

    def move(self, window, x, y):
        width, height = glfw.get_window_size(window)
        if self.drag in (0, 1):
            self.sizes[self.drag] = diameter_at(x - width + PANEL - self.grab_offset)
        elif self.drag == "orbit":
            self.orbit(mj.mjtMouse.mjMOUSE_ROTATE_V, (x-self.last[0])/height, (y-self.last[1])/height)
            self.last = x, y

    def scroll(self, window, dx, dy):
        if glfw.get_cursor_pos(window)[0] < glfw.get_window_size(window)[0] - PANEL:
            self.orbit(mj.mjtMouse.mjMOUSE_ZOOM, 0, -.04 * dy)

    def orbit(self, action, dx, dy):
        if self.view == "orbit" and action != mj.mjtMouse.mjMOUSE_ZOOM:
            self.view = "free"
        elif self.view not in ("free", "orbit"):
            self.set_view("free")
        mj.mjv_moveCamera(self.trial.model, action, dx, dy, self.cam)

    def draw(self):
        width, height = glfw.get_window_size(self.window)
        fw, fh = glfw.get_framebuffer_size(self.window)
        if min(width, height, fw, fh) <= 0:
            return
        sx, sy = fw/width, fh/height
        edge = round((width - PANEL)*sx)
        t, ctx = self.trial, self.context
        mj.mjv_updateScene(t.model, t.data, self.opt, None, self.cam, mj.mjtCatBit.mjCAT_ALL, self.scene)
        balls = (t.judge.ball_a_gid, t.judge.ball_b_gid)
        for geom in self.scene.geoms[:self.scene.ngeom]:
            if geom.objtype != mj.mjtObj.mjOBJ_GEOM:
                continue
            if self.transparent and geom.objid in t.fingers:
                geom.rgba[3] = .23
            if self.drag in (0, 1) and geom.objid in balls:
                # Preview only. Rebuild mass, inertia and collisions on release.
                geom.size[:] = self.sizes[balls.index(geom.objid)] / 2000
        mj.mjr_render(mj.MjrRect(0, 0, edge, fh), self.scene, ctx)

        def box(x, y, w, h, color, text="", ink=INK):
            rect = mj.MjrRect(edge + round(x*sx), fh-round((y+h)*sy), round(w*sx), round(h*sy))
            if text:
                mj.mjr_label(rect, mj.mjtFont.mjFONT_NORMAL, text, *color, 1., *ink, ctx)
            else:
                mj.mjr_rectangle(rect, *color, 1.)
        box(0, 0, PANEL, height, BG)
        box(0, 20, PANEL, 30, BG, "DEX5-S    /    BAODING", MINT)
        angle = math.degrees(t.judge.net_angle_rad)
        box(0, 55, PANEL, 30, BG, f"{angle / 360:.2f} turns     /     {t.data.time:.1f} s")
        box(24, 100, 262, 5, CARD)
        box(24, 100, 262*max(0, min(1, angle/720)), 5, MINT)
        for i, (row, color) in enumerate(zip(ROWS, COLORS)):
            value = self.sizes[i]
            box(24, row-52, 125, 32, BG, ("A   Orange", "B   Blue")[i], color)
            box(182, row-52, 104, 32, CARD, f"{value:.2f} mm")
            left, right = TRACK
            handle = handle_at(value)
            box(left, row-2, right-left, 4, CARD)
            box(left, row-2, handle-left, 4, color)
            for endpoint in (MIN_MM, MAX_MM):
                box(handle_at(endpoint)-20, row+10, 40, 24, BG, f"{endpoint:g}", DIM)
            box(handle-7, row-10, 14, 20, color)
        box(24, 350, 262, 40, CARD, "Fingers   /   " + ("Transparent" if self.transparent else "Solid"))
        box(24, 402, 125, 40, CARD, "Oblique" if self.view == "palm_top" else "Top view")
        rotating = self.view == "orbit"
        box(161, 402, 125, 40, CARD, "Orbit [O] " + ("On" if rotating else "Off"), MINT if rotating else INK)
        box(24, 454, 262, 40, CARD, f"Reset to {DEFAULT_PAIR[0]} / {DEFAULT_PAIR[1]} mm", MINT)
        if t.policy is None:
            status = self.message
        elif t.done:
            result = t.judge.summarize(t.data.time)
            status = "Two turns complete" if valid_orbit(result) else "Run incomplete"
            if t.policy.mode == "PROTECT" and not valid_orbit(result):
                status = "Stopped to hold balls"
        elif self.paused:
            status = "Paused"
        elif t.policy.mode == "PROTECT":
            status = "Protective hold"
        elif t.policy.mode == "ORBIT":
            status = "Orbit   |   D: test delay"
        else:
            status = t.policy.mode.title()
        if t.judge.dropped:
            status = "Dropped"
        if self.drag in (0, 1):
            status = "Preview"
        box(0, height-165, PANEL, 30, BG, status, MINT)
        if self.drag in (0, 1):
            hint = "Release slider to restart"
        elif self.error:
            hint = "Retry or adjust sizes"
        elif self.pending:
            hint = "Paused after check" if self.paused else "Starts after verification"
        elif t.policy and t.policy.feedback:
            fb = t.policy.feedback
            hint = f"Feedback 50 Hz   |   {fb.error_mm:.2f} mm"
            if fb.grip is not None:
                hint = f"Hold error {fb.error_mm:.2f} mm   |   R replay"
        else:
            hint = "R to replay"
        box(0, height-133, PANEL, 30, BG, hint, DIM)
        box(24, height-83, 125, 48, CARD, "Resume" if self.paused else "Pause")
        if self.pending:
            box(161, height-83, 125, 48, CARD, "Checking", DIM)
        else:
            box(161, height-83, 125, 48, MINT, "Retry" if self.error else "Replay", BG)


def run_panel(sizes, camera, duration):
    if not glfw.init():
        raise RuntimeError("GLFW could not connect to the display")
    panel = None
    try:
        window = glfw.create_window(1110, 760, f"Dex5-S | Baoding | {MIN_MM:g}-{MAX_MM:g} mm", None, None)
        if not window:
            raise RuntimeError("Could not open Baoding viewer")
        glfw.set_window_size_limits(window, 790, 680, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        panel = Panel(window, sizes, camera)
        last = time.perf_counter()
        remaining = 0.
        while not glfw.window_should_close(window):
            glfw.poll_events()
            panel.poll()
            now = time.perf_counter()
            t = panel.trial
            elapsed = min(.1, now-last)
            rotating = panel.advance_camera(elapsed)
            # Keep the verified final state on screen while waiting for replay.
            waiting = t.policy is None or t.done or panel.paused
            if not waiting and panel.drag not in (0, 1):
                remaining += elapsed
                while remaining >= CONTROL_DT:
                    t.advance()
                    remaining -= CONTROL_DT
            else:
                remaining = 0.
            last = now
            panel.draw()
            glfw.swap_buffers(window)
            if panel.drag is None and waiting and not rotating:
                glfw.wait_events_timeout(.1)
            if duration > 0 and panel.error:
                raise RuntimeError(panel.message)
            if duration > 0 and (t.data.time >= duration - 1e-8 or t.done):
                break
        result = panel.trial.judge.summarize(panel.trial.data.time)
        print(f"Net angle {result.signed_progress_deg:.1f} deg, dropped={result.dropped}")
        if duration > 0 and panel.trial.done and not valid_orbit(result):
            raise RuntimeError(result.drop_reason or "Two-lap replay failed validation")
    finally:
        if panel is not None:
            panel.close()
        glfw.terminate()
