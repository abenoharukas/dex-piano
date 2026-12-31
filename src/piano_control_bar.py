"""Compact floating Play/Pause/Replay control bar for `view_piano.py`.

Runs in a separate Python subprocess (using Tkinter's own main loop) so it never
conflicts with `mjpython` / Cocoa in `mujoco.viewer.launch_passive`.

Protocol (JSON lines over stdin/stdout):
  Parent -> Child (stdin):
    {"state": "ready|playing|paused|finished", "title": str, "cur_t": float, "dur": float, "audio": bool, "has_next": bool}
  Child -> Parent (stdout):
    {"cmd": "toggle_play" | "replay" | "next" | "toggle_orbit" | "close"}
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import tkinter as tk
from tkinter import ttk

BG = "#11161f"
CARD = "#1f2633"
INK = "#e8f0fa"
DIM = "#9bb3cc"
MINT = "#59e3bd"
MINT_DARK = "#0f151e"


def _send(cmd: str) -> None:
    try:
        sys.stdout.write(json.dumps({"cmd": cmd}) + "\n")
        sys.stdout.flush()
    except (BrokenPipeError, OSError):
        pass


def main() -> None:
    updates: queue.Queue[dict | None] = queue.Queue()

    def _reader() -> None:
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    updates.put(json.loads(line))
                except json.JSONDecodeError:
                    continue
        finally:
            updates.put(None)

    threading.Thread(target=_reader, daemon=True).start()

    root = tk.Tk()
    root.title("Piano Control")
    root.configure(bg=BG)
    root.resizable(False, False)
    root.attributes("-topmost", True)
    root.geometry("+80+60")

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(
        "Mint.Horizontal.TProgressbar",
        troughcolor=CARD,
        background=MINT,
        bordercolor=BG,
        lightcolor=MINT,
        darkcolor=MINT,
        thickness=5,
    )

    frame = tk.Frame(root, bg=BG, padx=12, pady=10)
    frame.pack(fill="both", expand=True)

    btn_row = tk.Frame(frame, bg=BG)
    btn_row.pack(fill="x")

    play_btn = tk.Button(
        btn_row,
        text="▶  Play",
        font=("Helvetica", 13, "bold"),
        bg=MINT,
        fg=MINT_DARK,
        activebackground="#76ecd0",
        activeforeground=MINT_DARK,
        relief="flat",
        padx=14,
        pady=5,
        cursor="hand2",
        command=lambda: _send("toggle_play"),
    )
    play_btn.pack(side="left", padx=(0, 8))

    replay_btn = tk.Button(
        btn_row,
        text="↺ Replay",
        font=("Helvetica", 12),
        bg=CARD,
        fg=INK,
        activebackground="#2c3547",
        activeforeground=INK,
        relief="flat",
        padx=10,
        pady=5,
        cursor="hand2",
        command=lambda: _send("replay"),
    )
    replay_btn.pack(side="left", padx=(0, 8))

    next_btn = tk.Button(
        btn_row,
        text="Next ⏭",
        font=("Helvetica", 12),
        bg=CARD,
        fg=INK,
        activebackground="#2c3547",
        activeforeground=INK,
        relief="flat",
        padx=10,
        pady=5,
        cursor="hand2",
        command=lambda: _send("next"),
    )

    orbit_btn = tk.Button(
        btn_row,
        text="Orbit [O] On",
        font=("Helvetica", 12),
        bg=CARD,
        fg=MINT,
        activebackground="#2c3547",
        activeforeground=MINT,
        relief="flat",
        padx=10,
        pady=5,
        cursor="hand2",
        command=lambda: _send("toggle_orbit"),
    )
    orbit_btn.pack(side="left", padx=(0, 8))

    status_var = tk.StringVar(value="Ready — click Play to start")
    status_lbl = tk.Label(
        frame,
        textvariable=status_var,
        font=("Helvetica", 11),
        bg=BG,
        fg=DIM,
        anchor="w",
    )
    status_lbl.pack(fill="x", pady=(8, 4))

    progress = ttk.Progressbar(
        frame,
        orient="horizontal",
        mode="determinate",
        maximum=100.0,
        length=320,
        style="Mint.Horizontal.TProgressbar",
    )
    progress.pack(fill="x")

    def _on_close() -> None:
        _send("close")
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    root.bind("<space>", lambda _e: _send("toggle_play"))
    root.bind("<r>", lambda _e: _send("replay"))
    root.bind("<n>", lambda _e: _send("next"))
    root.bind("<o>", lambda _e: _send("toggle_orbit"))
    root.bind("<Escape>", lambda _e: _on_close())

    next_packed = False

    def _apply_update(msg: dict) -> None:
        nonlocal next_packed
        state = msg.get("state", "ready")
        title = msg.get("title", "")
        cur_t = float(msg.get("cur_t", 0.0))
        dur = max(0.01, float(msg.get("dur", 1.0)))
        audio = bool(msg.get("audio", False))
        has_next = bool(msg.get("has_next", False))
        orbit = bool(msg.get("orbit", True))

        if orbit:
            orbit_btn.configure(text="Orbit [O] On", fg=MINT)
        else:
            orbit_btn.configure(text="Orbit [O] Off", fg=DIM)

        if has_next and not next_packed:
            next_btn.pack(side="left")
            next_packed = True
        elif not has_next and next_packed:
            next_btn.pack_forget()
            next_packed = False

        if state == "playing":
            play_btn.configure(text="⏸  Pause", bg=CARD, fg=MINT)
            state_label = "Playing"
            status_lbl.configure(fg=MINT)
        elif state == "paused":
            play_btn.configure(text="▶  Resume", bg=MINT, fg=MINT_DARK)
            state_label = "Paused"
            status_lbl.configure(fg=INK)
        elif state == "finished":
            play_btn.configure(text="▶  Play", bg=MINT, fg=MINT_DARK)
            state_label = "Finished"
            status_lbl.configure(fg=INK)
        else:
            play_btn.configure(text="▶  Play", bg=MINT, fg=MINT_DARK)
            state_label = "Ready"
            status_lbl.configure(fg=DIM)

        audio_tag = "Audio ON" if audio else "Audio OFF"
        status_var.set(f"{state_label}  |  {title}  |  {cur_t:.1f}/{dur:.1f}s  |  {audio_tag}")
        progress["value"] = max(0.0, min(100.0, 100.0 * cur_t / dur))

    def _poll() -> None:
        last_msg = None
        while True:
            try:
                item = updates.get_nowait()
            except queue.Empty:
                break
            if item is None:
                root.destroy()
                return
            last_msg = item
        if last_msg is not None:
            _apply_update(last_msg)
        root.after(40, _poll)

    root.after(40, _poll)
    root.mainloop()


if __name__ == "__main__":
    main()
