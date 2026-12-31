"""Real-time polyphonic piano synthesizer driven strictly by physical key events.

Uses sounddevice.OutputStream at 44.1 kHz with additive harmonic synthesis,
hammer-strike brightness envelope, natural decay, and soft damper release.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover
    sd = None


SAMPLE_RATE = 44100


def midi_to_freq(midi_note: int) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


@dataclass
class _Voice:
    midi_note: int
    freq: float
    velocity: float
    phase: float = 0.0
    age_s: float = 0.0
    key_down: bool = True
    released: bool = False
    release_age_s: float = 0.0
    amp_at_release: float = 1.0


class PianoSynth:
    """Thread-safe polyphonic piano synthesizer with physical damper pedal support."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, master_gain: float = 0.28):
        self.sample_rate = sample_rate
        self.master_gain = master_gain
        self._lock = threading.RLock()
        self._frame = 0
        self._origin = 0
        self._pending: deque[tuple[int,Callable,tuple]] = deque()
        self.late_events = 0
        self._voices: list[_Voice] = []
        self._sustain_engaged: bool = False
        self._paused: bool = False
        self._stream = None

    def start(self) -> bool:
        if sd is None:
            return False
        if self._stream is not None:
            return True
        try:
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=2,
                dtype="float32",
                blocksize=512,
                latency="low",
                callback=self._callback,
            )
            self._stream.start()
            return True
        except Exception:
            self._stream = None
            return False

    def begin_piece(self, lead_s: float = 0.060) -> None:
        """Reserve a short lookahead for the next batch of physical substeps."""
        with self._lock:
            self._pending.clear()
            self._voices.clear()
            self._sustain_engaged = False
            self._paused = False
            self._origin = self._frame + round(self.sample_rate * lead_s)
            self.late_events = 0

    def set_paused(self, paused: bool) -> None:
        """Freeze or resume playback clock without dropping queued events."""
        with self._lock:
            self._paused = bool(paused)

    def schedule(self, time_s: float, action: Callable, *args) -> None:
        """Queue observed key and pedal transitions in simulation order."""
        with self._lock:
            frame = self._origin + round(time_s * self.sample_rate)
            if frame < self._frame:
                self.late_events += 1
                # A missed deadline must not shift the rest of the performance.
                frame = self._frame
            self._pending.append((frame, action, args))

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None

    def note_on(self, midi_note: int, velocity: float = 0.8) -> None:
        vel = float(max(0.1, min(1.0, velocity)))
        freq = midi_to_freq(midi_note)
        with self._lock:
            # Gently release any existing voice on the same note (re-strike)
            for v in self._voices:
                if v.midi_note == midi_note and not v.released:
                    v.released = True
                    v.release_age_s = 0.0
                    v.amp_at_release = self._sustain_env(v.age_s, v.freq)
            self._voices.append(_Voice(midi_note=midi_note, freq=freq, velocity=vel))

    def note_off(self, midi_note: int) -> None:
        with self._lock:
            for v in self._voices:
                if v.midi_note == midi_note and not v.released:
                    v.key_down = False
                    if not self._sustain_engaged:
                        v.released = True
                        v.release_age_s = 0.0
                        v.amp_at_release = self._sustain_env(v.age_s, v.freq)

    def set_sustain(self, engaged: bool) -> None:
        """Update damper pedal state from physical pedal position (never triggers Note-On)."""
        with self._lock:
            was_engaged = self._sustain_engaged
            self._sustain_engaged = bool(engaged)
            if was_engaged and not self._sustain_engaged:
                for v in self._voices:
                    if not v.key_down and not v.released:
                        v.released = True
                        v.release_age_s = 0.0
                        v.amp_at_release = self._sustain_env(v.age_s, v.freq)

    @staticmethod
    def _sustain_env(age_s: float, freq: float) -> float:
        # Higher notes decay faster, like real piano strings
        tau = max(0.75, 2.6 * (261.63 / max(freq, 100.0)) ** 0.55)
        return math.exp(-age_s / tau)

    def _callback(self, outdata: np.ndarray, frames: int, _time_info, _status) -> None:
        with self._lock:
            if self._paused:
                outdata.fill(0)
                return
            end = self._frame + frames
            cur = 0
            while self._pending and self._pending[0][0] < end:
                frame, action, args = self._pending.popleft()
                pos = max(cur, frame - self._frame)
                if pos > cur:
                    self._render(outdata[cur:pos], pos - cur)
                action(*args)
                cur = pos
            if cur < frames:
                self._render(outdata[cur:], frames - cur)
            self._frame = end

    def _render(self, outdata: np.ndarray, frames: int) -> None:
        t = np.arange(frames, dtype=np.float64) / self.sample_rate
        left = np.zeros(frames, dtype=np.float64)
        right = np.zeros(frames, dtype=np.float64)

        with self._lock:
            alive: list[_Voice] = []
            for v in self._voices:
                age = v.age_s + t
                # Fast hammer attack (4 ms)
                attack = np.minimum(1.0, age / 0.004)
                tau = max(0.75, 2.6 * (261.63 / max(v.freq, 100.0)) ** 0.55)

                if not v.released:
                    env = attack * np.exp(-age / tau)
                else:
                    rel_t = v.release_age_s + t
                    env = v.amp_at_release * np.exp(-rel_t / 0.14)
                    v.release_age_s += frames / self.sample_rate

                # Harmonic spectrum with brightness decay (piano-like warmth)
                bright = np.exp(-age / 0.35)
                w = 2.0 * math.pi * v.freq
                ph = v.phase + w * t
                sig = (
                    1.00 * np.sin(ph)
                    + 0.42 * np.sin(2.0 * ph) * (0.4 + 0.6 * bright)
                    + 0.20 * np.sin(3.0 * ph) * (0.2 + 0.8 * bright)
                    + 0.10 * np.sin(4.0 * ph) * bright
                    + 0.04 * np.sin(5.0 * ph) * bright
                )
                # Subtle wooden hammer thump on initial 12 ms
                thump = 0.06 * np.exp(-age / 0.008) * np.sin(2.0 * math.pi * 110.0 * age)
                voice_out = (sig + thump) * env * v.velocity * self.master_gain

                # Gentle stereo placement (lower notes slightly left, higher slightly right)
                pan = max(-0.4, min(0.4, (v.midi_note - 66) / 24.0))
                gain_l = math.cos((pan + 1.0) * math.pi * 0.25)
                gain_r = math.sin((pan + 1.0) * math.pi * 0.25)
                left += voice_out * gain_l
                right += voice_out * gain_r

                v.phase = float((v.phase + w * (frames / self.sample_rate)) % (2.0 * math.pi))
                v.age_s += frames / self.sample_rate

                still_audible = (
                    (not v.released and float(env[-1]) > 1e-4)
                    or (v.released and float(env[-1]) > 1e-4)
                )
                if still_audible:
                    alive.append(v)

            self._voices = alive

        # Soft limiter to prevent clipping on loud chords
        outdata[:, 0] = np.tanh(left).astype(np.float32)
        outdata[:, 1] = np.tanh(right).astype(np.float32)
