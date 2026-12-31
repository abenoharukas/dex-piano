"""Real-time polyphonic concert grand piano engine driven strictly by physical key events.

Uses real Yamaha C5 recordings from the Salamander Grand Piano library
(Alexander Holm, CC BY 3.0) stored in `web/public/sim/piano/samples/*.mp3`,
decoded once via ffmpeg and cached locally for instant startup, with:
  - Automatic MP3 leading-silence trimming (zero strike latency)
  - Minor-third nearest-neighbor pitch shifting (<= 1 semitone across all 88 keys)
  - Velocity-to-timbre dynamic one-pole lowpass shaping
  - Authentic damper release (including undamped high treble >= F6 / MIDI 89)
  - Physical CC64 sustain pedal damper behavior
  - Automatic graceful fallback to warm additive synthesis if samples/ffmpeg are unavailable
"""

from __future__ import annotations

import concurrent.futures
import math
import os
import shutil
import subprocess
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover
    sd = None


SAMPLE_RATE = 44100
UNDAMPED_MIDI_THRESHOLD = 89

_SALAMANDER_NOTES: tuple[tuple[int, str], ...] = (
    (21, "A0"), (24, "C1"), (27, "Ds1"), (30, "Fs1"), (33, "A1"), (36, "C2"),
    (39, "Ds2"), (42, "Fs2"), (45, "A2"), (48, "C3"), (51, "Ds3"), (54, "Fs3"),
    (57, "A3"), (60, "C4"), (63, "Ds4"), (66, "Fs4"), (69, "A4"), (72, "C5"),
    (75, "Ds5"), (78, "Fs5"), (81, "A5"), (84, "C6"), (87, "Ds6"), (90, "Fs6"),
    (93, "A6"), (96, "C7"), (99, "Ds7"), (102, "Fs7"), (105, "A7"), (108, "C8"),
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_SAMPLE_DIR = _REPO_ROOT / "web" / "public" / "sim" / "piano" / "samples"
_BANK_CACHE: dict[tuple[str, int], dict[int, np.ndarray]] = {}
_BANK_LOCK = threading.Lock()


def midi_to_freq(midi_note: int) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def _trim_leading_silence(stereo: np.ndarray, sample_rate: int) -> np.ndarray:
    """Trim MP3 encoder padding while preserving 1.5 ms of felt hammer onset."""
    if stereo.shape[0] == 0:
        return stereo
    scan = min(stereo.shape[0], int(sample_rate * 0.08))
    env = np.max(np.abs(stereo[:scan]), axis=1)
    hits = np.flatnonzero(env >= 0.0022)
    if hits.size == 0:
        return stereo
    pre_roll = int(sample_rate * 0.0015)
    start = max(0, int(hits[0]) - pre_roll)
    return np.ascontiguousarray(stereo[start:])


def _decode_mp3_with_ffmpeg(path: Path, sample_rate: int) -> np.ndarray | None:
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-f", "f32le", "-ac", "2", "-ar", str(sample_rate), "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    arr = np.frombuffer(proc.stdout, dtype=np.float32)
    n_frames = arr.size // 2
    if n_frames <= 0:
        return None
    return _trim_leading_silence(arr[: n_frames * 2].reshape(n_frames, 2), sample_rate)


def _load_salamander_bank(sample_dir: Path, sample_rate: int) -> dict[int, np.ndarray]:
    """Load & cache decoded Salamander Grand Piano stereo PCM samples."""
    key = (str(sample_dir.resolve()), int(sample_rate))
    with _BANK_LOCK:
        cached = _BANK_CACHE.get(key)
        if cached is not None:
            return cached

    bank: dict[int, np.ndarray] = {}
    if not sample_dir.is_dir():
        with _BANK_LOCK:
            _BANK_CACHE[key] = bank
        return bank

    cache_dir = Path(os.path.expanduser("~/.cache/heuristic-dexhand"))
    cache_file = cache_dir / f"salamander_{sample_rate}_v1.npz"

    if cache_file.is_file():
        try:
            with np.load(cache_file) as data:
                for k in data.files:
                    arr = data[k]
                    if arr.dtype == np.int16:
                        bank[int(k)] = (arr.astype(np.float32) / 32767.0)
                    else:
                        bank[int(k)] = arr.astype(np.float32, copy=False)
            if len(bank) >= 20:
                with _BANK_LOCK:
                    _BANK_CACHE[key] = bank
                return bank
        except Exception:
            bank.clear()

    if shutil.which("ffmpeg") is None:
        with _BANK_LOCK:
            _BANK_CACHE[key] = bank
        return bank

    jobs = [(midi, sample_dir / f"{name}.mp3") for midi, name in _SALAMANDER_NOTES if (sample_dir / f"{name}.mp3").is_file()]
    if not jobs:
        with _BANK_LOCK:
            _BANK_CACHE[key] = bank
        return bank

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(jobs))) as ex:
        futs = {ex.submit(_decode_mp3_with_ffmpeg, p, sample_rate): midi for midi, p in jobs}
        for fut, midi in futs.items():
            pcm = fut.result()
            if pcm is not None:
                bank[midi] = pcm

    if len(bank) >= 20:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            # Store compact int16 PCM (~24 MB on disk) for ~50ms startup next time
            packed = {str(m): np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16) for m, arr in bank.items()}
            np.savez(cache_file, **packed)
        except Exception:
            pass

    with _BANK_LOCK:
        _BANK_CACHE[key] = bank
    return bank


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
    undamped: bool = False
    # Sampled playback fields (None => additive fallback)
    sample_pcm: np.ndarray | None = field(default=None, repr=False)
    sample_pos: float = 0.0
    playback_rate: float = 1.0
    lp_alpha: float = 1.0
    lp_state_l: float = 0.0
    lp_state_r: float = 0.0
    release_tau_s: float = 0.08


class PianoSynth:
    """Thread-safe polyphonic concert grand piano with physical damper pedal support."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        master_gain: float = 0.34,
        samples_dir: str | Path | None = None,
        use_samples: bool = True,
    ):
        self.sample_rate = sample_rate
        self.master_gain = master_gain
        self._lock = threading.RLock()
        self._frame = 0
        self._origin = 0
        self._pending: deque[tuple[int, Callable, tuple]] = deque()
        self.late_events = 0
        self._voices: list[_Voice] = []
        self._sustain_engaged: bool = False
        self._paused: bool = False
        self._stream = None

        self._sample_bank: dict[int, np.ndarray] = {}
        self._sample_midis: list[int] = []
        if use_samples:
            sdir = Path(samples_dir) if samples_dir is not None else _DEFAULT_SAMPLE_DIR
            self._sample_bank = _load_salamander_bank(sdir, self.sample_rate)
            self._sample_midis = sorted(self._sample_bank.keys())

    @property
    def using_samples(self) -> bool:
        return len(self._sample_midis) > 0

    def _nearest_sample(self, midi_note: int) -> tuple[int, np.ndarray] | None:
        if not self._sample_midis:
            return None
        best_m = min(self._sample_midis, key=lambda m: abs(m - midi_note))
        return best_m, self._sample_bank[best_m]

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
        vel = float(max(0.08, min(1.0, velocity)))
        freq = midi_to_freq(midi_note)
        pitch_norm = max(0.0, min(1.0, (midi_note - 21) / 87.0))
        damper_tau = 0.095 - 0.045 * pitch_norm

        sample_hit = self._nearest_sample(midi_note)
        if sample_hit is not None:
            base_midi, pcm = sample_hit
            rate = 2.0 ** ((midi_note - base_midi) / 12.0)
            # Velocity-to-timbre cutoff: warm when soft, bright when struck hard
            cutoff_hz = min(19000.0, (1400.0 + (vel ** 1.35) * 16500.0) * (0.75 + 0.50 * pitch_norm))
            rc = 1.0 / (2.0 * math.pi * cutoff_hz)
            dt = 1.0 / self.sample_rate
            lp_alpha = float(min(1.0, dt / (rc + dt)))
        else:
            pcm = None
            rate = 1.0
            lp_alpha = 1.0

        with self._lock:
            # Softly fade any existing active voice on the same note (natural re-strike)
            for v in self._voices:
                if v.midi_note == midi_note and not v.released:
                    v.released = True
                    v.release_age_s = 0.0
                    v.release_tau_s = 0.045
                    v.amp_at_release = 1.0 if v.sample_pcm is not None else self._sustain_env(v.age_s, v.freq)

            self._voices.append(
                _Voice(
                    midi_note=midi_note,
                    freq=freq,
                    velocity=vel,
                    undamped=(midi_note >= UNDAMPED_MIDI_THRESHOLD),
                    sample_pcm=pcm,
                    playback_rate=rate,
                    lp_alpha=lp_alpha,
                    release_tau_s=damper_tau,
                )
            )

    def note_off(self, midi_note: int) -> None:
        with self._lock:
            for v in self._voices:
                if v.midi_note == midi_note and not v.released:
                    v.key_down = False
                    if not self._sustain_engaged and not v.undamped:
                        v.released = True
                        v.release_age_s = 0.0
                        v.amp_at_release = 1.0 if v.sample_pcm is not None else self._sustain_env(v.age_s, v.freq)

    def set_sustain(self, engaged: bool) -> None:
        """Update damper pedal state from physical pedal position (never triggers Note-On)."""
        with self._lock:
            was_engaged = self._sustain_engaged
            self._sustain_engaged = bool(engaged)
            if was_engaged and not self._sustain_engaged:
                for v in self._voices:
                    if not v.key_down and not v.released and not v.undamped:
                        v.released = True
                        v.release_age_s = 0.0
                        v.amp_at_release = 1.0 if v.sample_pcm is not None else self._sustain_env(v.age_s, v.freq)

    @staticmethod
    def _sustain_env(age_s: float, freq: float) -> float:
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

    def _render_sampled(self, v: _Voice, frames: int, left: np.ndarray, right: np.ndarray) -> bool:
        pcm = v.sample_pcm
        assert pcm is not None
        n_src = pcm.shape[0]
        if v.sample_pos >= n_src - 2:
            return False

        idx_f = v.sample_pos + np.arange(frames, dtype=np.float64) * v.playback_rate
        valid_mask = idx_f < (n_src - 1)
        valid_n = int(np.count_nonzero(valid_mask))
        if valid_n == 0:
            return False

        idx_v = idx_f[:valid_n]
        i0 = idx_v.astype(np.int64)
        frac = (idx_v - i0).astype(np.float32)

        sig_l = pcm[i0, 0] * (1.0 - frac) + pcm[i0 + 1, 0] * frac
        sig_r = pcm[i0, 1] * (1.0 - frac) + pcm[i0 + 1, 1] * frac

        # Velocity-dependent soft-hammer warmth smoothing when struck lightly
        if v.lp_alpha < 0.92:
            a = v.lp_alpha
            b = 1.0 - a
            sl = v.lp_state_l
            sr = v.lp_state_r
            out_l = np.empty(valid_n, dtype=np.float32)
            out_r = np.empty(valid_n, dtype=np.float32)
            for k in range(valid_n):
                sl = a * float(sig_l[k]) + b * sl
                sr = a * float(sig_r[k]) + b * sr
                out_l[k] = sl
                out_r[k] = sr
            v.lp_state_l = sl
            v.lp_state_r = sr
            sig_l = out_l
            sig_r = out_r

        t_v = np.arange(valid_n, dtype=np.float64) / self.sample_rate
        age_v = v.age_s + t_v
        # 1.5 ms anti-click onset ramp
        env = np.minimum(1.0, age_v / 0.0015)

        still_alive = valid_n == frames and (v.sample_pos + frames * v.playback_rate) < (n_src - 2)
        if v.released:
            rel_t = v.release_age_s + t_v
            damper = v.amp_at_release * np.exp(-rel_t / max(0.025, v.release_tau_s))
            env = env * damper
            v.release_age_s += frames / self.sample_rate
            if float(damper[-1]) <= 2e-4:
                still_alive = False

        pitch_norm = max(0.0, min(1.0, (v.midi_note - 21) / 87.0))
        gain = (0.35 + 1.45 * (v.velocity ** 1.45)) * (0.95 + 0.25 * pitch_norm) * self.master_gain * 1.45
        env_g = env * gain

        # Subtle player-perspective stereo spread on top of natural stereo recording
        pan = (pitch_norm - 0.5) * 0.24
        gl = math.cos((pan + 1.0) * math.pi * 0.25) * 1.4142
        gr = math.sin((pan + 1.0) * math.pi * 0.25) * 1.4142

        left[:valid_n] += sig_l * env_g * gl
        right[:valid_n] += sig_r * env_g * gr

        v.sample_pos += frames * v.playback_rate
        v.age_s += frames / self.sample_rate
        return still_alive

    def _render(self, outdata: np.ndarray, frames: int) -> None:
        t = np.arange(frames, dtype=np.float64) / self.sample_rate
        left = np.zeros(frames, dtype=np.float64)
        right = np.zeros(frames, dtype=np.float64)

        with self._lock:
            alive: list[_Voice] = []
            for v in self._voices:
                if v.sample_pcm is not None:
                    if self._render_sampled(v, frames, left, right):
                        alive.append(v)
                    continue

                age = v.age_s + t
                attack = np.minimum(1.0, age / 0.004)
                tau = max(0.75, 2.6 * (261.63 / max(v.freq, 100.0)) ** 0.55)

                if not v.released:
                    env = attack * np.exp(-age / tau)
                else:
                    rel_t = v.release_age_s + t
                    env = v.amp_at_release * np.exp(-rel_t / 0.14)
                    v.release_age_s += frames / self.sample_rate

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
                thump = 0.06 * np.exp(-age / 0.008) * np.sin(2.0 * math.pi * 110.0 * age)
                voice_out = (sig + thump) * env * v.velocity * self.master_gain

                pan = max(-0.4, min(0.4, (v.midi_note - 66) / 24.0))
                gain_l = math.cos((pan + 1.0) * math.pi * 0.25)
                gain_r = math.sin((pan + 1.0) * math.pi * 0.25)
                left += voice_out * gain_l
                right += voice_out * gain_r

                v.phase = float((v.phase + w * (frames / self.sample_rate)) % (2.0 * math.pi))
                v.age_s += frames / self.sample_rate

                if float(env[-1]) > 1e-4:
                    alive.append(v)

            self._voices = alive

        # Soft limiter to prevent clipping on loud chords
        outdata[:, 0] = np.tanh(left).astype(np.float32)
        outdata[:, 1] = np.tanh(right).astype(np.float32)
