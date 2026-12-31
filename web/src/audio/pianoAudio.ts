/**
 * Pure physical-contact polyphonic Web Audio Concert Grand Piano engine.
 *
 * Uses real Yamaha C5 recordings from the Salamander Grand Piano library
 * (Alexander Holm, CC BY 3.0) sampled every minor third across the full 88-key
 * range (A0..C8, max pitch-shift <= 1 semitone), with:
 *   - Automatic MP3 leading-silence trimming for zero-latency key strikes
 *   - Velocity-to-timbre dynamic lowpass & soundboard warmth shaping
 *   - Authentic damper behavior (including undamped high treble >= F6 / MIDI 89)
 *   - Physical CC64 sustain pedal damper & sympathetic resonance ambience
 *   - Seamless warm-synth fallback while samples finish decoding
 *
 * Notes are ONLY triggered when MuJoCo's 88-key hinge joints physically cross
 * `PRESS_ANGLE_RAD` (0.026 rad) and damped when released below `RELEASE_ANGLE_RAD`
 * (0.011 rad).
 */

interface SampleEntry {
  midi: number;
  name: string;
}

interface DecodedSample {
  midi: number;
  buffer: AudioBuffer;
  onsetOffsetS: number;
}

interface ActiveVoice {
  midi: number;
  gain: GainNode;
  nodes: AudioScheduledSourceNode[];
  heldByKey: boolean;
  released: boolean;
  startTime: number;
  undamped: boolean;
}

export type PianoAudioStatus = 'loading' | 'sampled' | 'fallback';

const SALAMANDER_SAMPLES: SampleEntry[] = [
  { midi: 21, name: 'A0' },
  { midi: 24, name: 'C1' },
  { midi: 27, name: 'Ds1' },
  { midi: 30, name: 'Fs1' },
  { midi: 33, name: 'A1' },
  { midi: 36, name: 'C2' },
  { midi: 39, name: 'Ds2' },
  { midi: 42, name: 'Fs2' },
  { midi: 45, name: 'A2' },
  { midi: 48, name: 'C3' },
  { midi: 51, name: 'Ds3' },
  { midi: 54, name: 'Fs3' },
  { midi: 57, name: 'A3' },
  { midi: 60, name: 'C4' },
  { midi: 63, name: 'Ds4' },
  { midi: 66, name: 'Fs4' },
  { midi: 69, name: 'A4' },
  { midi: 72, name: 'C5' },
  { midi: 75, name: 'Ds5' },
  { midi: 78, name: 'Fs5' },
  { midi: 81, name: 'A5' },
  { midi: 84, name: 'C6' },
  { midi: 87, name: 'Ds6' },
  { midi: 90, name: 'Fs6' },
  { midi: 93, name: 'A6' },
  { midi: 96, name: 'C7' },
  { midi: 99, name: 'Ds7' },
  { midi: 102, name: 'Fs7' },
  { midi: 105, name: 'A7' },
  { midi: 108, name: 'C8' },
];

// Acoustic grand pianos have no dampers above ~F6 (MIDI 89); strings ring freely.
const UNDAMPED_MIDI_THRESHOLD = 89;

function detectOnsetOffsetSeconds(buffer: AudioBuffer): number {
  const ch0 = buffer.getChannelData(0);
  const ch1 = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : ch0;
  const maxScan = Math.min(ch0.length, Math.floor(buffer.sampleRate * 0.08));
  const threshold = 0.0022;
  let firstActive = 0;
  for (let i = 0; i < maxScan; i++) {
    if (Math.abs(ch0[i]) >= threshold || Math.abs(ch1[i]) >= threshold) {
      firstActive = i;
      break;
    }
  }
  // Keep 1.5 ms pre-roll so the felt hammer transient stays completely intact
  const preRoll = Math.floor(buffer.sampleRate * 0.0015);
  return Math.max(0, firstActive - preRoll) / buffer.sampleRate;
}

export class PhysicalPianoAudio {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private convolver: ConvolverNode | null = null;
  private dryGain: GainNode | null = null;
  private wetGain: GainNode | null = null;

  private rawBuffers = new Map<number, ArrayBuffer>();
  private decodedSamples: DecodedSample[] = [];
  private fetchPromise: Promise<void> | null = null;
  private decodePromise: Promise<void> | null = null;
  private status: PianoAudioStatus = 'loading';
  private statusListeners = new Set<(s: PianoAudioStatus) => void>();

  private voices = new Map<number, ActiveVoice[]>();
  private pedalDown = false;
  private muted = false;
  private volume = 0.88;

  private readonly baseDry = 0.9;
  private readonly baseWet = 0.17;
  private readonly pedalWet = 0.27;

  onStatusChange(listener: (status: PianoAudioStatus) => void): () => void {
    this.statusListeners.add(listener);
    listener(this.status);
    return () => {
      this.statusListeners.delete(listener);
    };
  }

  get audioStatus(): PianoAudioStatus {
    return this.status;
  }

  private setStatus(next: PianoAudioStatus): void {
    if (this.status === next) return;
    this.status = next;
    for (const cb of this.statusListeners) {
      cb(next);
    }
  }

  /**
   * Pre-fetch all 30 Salamander Yamaha C5 MP3 recordings (~1.96 MB total) in
   * the background. Safe to call before any user gesture; AudioContext decoding
   * begins automatically as soon as the context is created.
   */
  preloadSamples(baseUrl = 'sim/piano/samples'): Promise<void> {
    if (this.fetchPromise) return this.fetchPromise;
    this.fetchPromise = (async () => {
      try {
        const results = await Promise.allSettled(
          SALAMANDER_SAMPLES.map(async (entry) => {
            const resp = await fetch(`${baseUrl}/${entry.name}.mp3`);
            if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${entry.name}.mp3`);
            const ab = await resp.arrayBuffer();
            this.rawBuffers.set(entry.midi, ab);
          })
        );
        const okCount = results.filter((r) => r.status === 'fulfilled').length;
        if (okCount === 0) {
          this.setStatus('fallback');
          return;
        }
        if (this.ctx) {
          void this.decodeFetchedSamples(this.ctx);
        }
      } catch (err) {
        console.warn('[PhysicalPianoAudio] Failed to fetch Salamander samples, using synth fallback', err);
        this.setStatus('fallback');
      }
    })();
    return this.fetchPromise;
  }

  private decodeFetchedSamples(ctx: AudioContext): Promise<void> {
    if (this.decodePromise) return this.decodePromise;
    this.decodePromise = (async () => {
      if (this.fetchPromise) {
        await this.fetchPromise;
      } else {
        await this.preloadSamples();
      }
      if (this.rawBuffers.size === 0) {
        this.setStatus('fallback');
        return;
      }

      const decoded: DecodedSample[] = [];
      const entries = Array.from(this.rawBuffers.entries()).sort((a, b) => a[0] - b[0]);

      // Decode in small concurrent batches so main-thread UI stays silky smooth
      const batchSize = 6;
      for (let i = 0; i < entries.length; i += batchSize) {
        const chunk = entries.slice(i, i + batchSize);
        const settled = await Promise.allSettled(
          chunk.map(async ([midi, ab]) => {
            const copy = ab.slice(0);
            const audioBuffer = await ctx.decodeAudioData(copy);
            return {
              midi,
              buffer: audioBuffer,
              onsetOffsetS: detectOnsetOffsetSeconds(audioBuffer),
            };
          })
        );
        for (const r of settled) {
          if (r.status === 'fulfilled') {
            decoded.push(r.value);
          }
        }
      }

      if (decoded.length > 0) {
        decoded.sort((a, b) => a.midi - b.midi);
        this.decodedSamples = decoded;
        this.rawBuffers.clear();
        this.setStatus('sampled');
      } else {
        this.setStatus('fallback');
      }
    })();
    return this.decodePromise;
  }

  private ensureContext(): AudioContext | null {
    if (typeof window === 'undefined') return null;
    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return null;
      const ctx = new AudioCtx();

      const master = ctx.createGain();
      master.gain.value = this.muted ? 0 : this.volume;

      // Transparent mastering glue so rich 10-finger chords never clip
      const comp = ctx.createDynamicsCompressor();
      comp.threshold.value = -10;
      comp.knee.value = 16;
      comp.ratio.value = 3.2;
      comp.attack.value = 0.006;
      comp.release.value = 0.18;

      const dry = ctx.createGain();
      dry.gain.value = this.baseDry;
      const wet = ctx.createGain();
      wet.gain.value = this.pedalDown ? this.pedalWet : this.baseWet;

      // Warm studio recital-hall impulse response with progressive HF damping
      const irLen = Math.floor(ctx.sampleRate * 1.75);
      const irBuf = ctx.createBuffer(2, irLen, ctx.sampleRate);
      for (let ch = 0; ch < 2; ch++) {
        const d = irBuf.getChannelData(ch);
        let lp1 = 0;
        let lp2 = 0;
        const preDelay = Math.floor(ctx.sampleRate * (ch === 0 ? 0.011 : 0.015));
        for (let i = 0; i < irLen; i++) {
          if (i < preDelay) {
            d[i] = 0;
            continue;
          }
          const t = (i - preDelay) / (irLen - preDelay);
          const attack = i - preDelay < 600 ? (i - preDelay) / 600 : 1;
          const env = Math.pow(1 - t, 3.4) * attack;
          const white = (Math.random() * 2 - 1) * env;
          // Two-pole gentle lowpass that darkens naturally over the reverb tail
          const alpha = 0.18 * (1 - 0.55 * t);
          lp1 += alpha * (white - lp1);
          lp2 += alpha * (lp1 - lp2);
          d[i] = lp2 * 1.45;
        }
      }
      const conv = ctx.createConvolver();
      conv.buffer = irBuf;

      // Gentle high-pass on reverb return to keep bass registers clean & clear
      const reverbHp = ctx.createBiquadFilter();
      reverbHp.type = 'highpass';
      reverbHp.frequency.value = 140;

      comp.connect(dry);
      comp.connect(conv);
      conv.connect(reverbHp);
      reverbHp.connect(wet);
      dry.connect(master);
      wet.connect(master);
      master.connect(ctx.destination);

      this.ctx = ctx;
      this.masterGain = master;
      this.compressor = comp;
      this.convolver = conv;
      this.dryGain = dry;
      this.wetGain = wet;

      void this.decodeFetchedSamples(ctx);
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  unlock(): void {
    this.ensureContext();
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(muted ? 0 : this.volume, this.ctx.currentTime, 0.015);
    }
  }

  setVolume(vol: number): void {
    this.volume = Math.max(0, Math.min(1, vol));
    if (this.masterGain && this.ctx && !this.muted) {
      this.masterGain.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.015);
    }
  }

  get isMuted(): boolean {
    return this.muted;
  }

  private findNearestSample(midi: number): DecodedSample | null {
    const arr = this.decodedSamples;
    if (arr.length === 0) return null;
    let best = arr[0];
    let bestDist = Math.abs(midi - best.midi);
    for (let i = 1; i < arr.length; i++) {
      const dist = Math.abs(midi - arr[i].midi);
      if (dist < bestDist) {
        best = arr[i];
        bestDist = dist;
      }
    }
    return best;
  }

  noteOn(midi: number, velocityMidi: number): void {
    if (this.muted) return;
    const ctx = this.ensureContext();
    if (!ctx || !this.compressor) return;

    const sample = this.findNearestSample(midi);
    if (sample) {
      this.playSampledVoice(ctx, sample, midi, velocityMidi);
    } else {
      this.playFallbackVoice(ctx, midi, velocityMidi);
    }
  }

  private playSampledVoice(
    ctx: AudioContext,
    sample: DecodedSample,
    midi: number,
    velocityMidi: number
  ): void {
    const now = ctx.currentTime;
    const vNorm = Math.max(0.08, Math.min(1.0, velocityMidi / 127));
    const pitchNorm = Math.max(0, Math.min(1, (midi - 21) / 87));

    // Gently fade existing voices on rapid re-strike of the same key
    const list = this.voices.get(midi) ?? [];
    for (const prev of list) {
      if (!prev.released) {
        this.dampVoice(prev, 0.045);
      }
    }
    while (list.length >= 3) {
      const oldest = list.shift();
      if (oldest) this.dampVoice(oldest, 0.03);
    }

    const src = ctx.createBufferSource();
    src.buffer = sample.buffer;
    const semitoneDiff = midi - sample.midi;
    src.playbackRate.setValueAtTime(Math.pow(2, semitoneDiff / 12), now);

    // Velocity-to-timbre dynamic filter: soft strikes are warm & mellow, hard strikes ring brightly
    const toneFilter = ctx.createBiquadFilter();
    toneFilter.type = 'lowpass';
    const baseCutoff = 1350 + Math.pow(vNorm, 1.35) * 16500;
    const registerBoost = 0.72 + 0.55 * pitchNorm;
    toneFilter.frequency.setValueAtTime(Math.min(19500, baseCutoff * registerBoost), now);
    toneFilter.Q.value = 0.55;

    // Expressive logarithmic loudness curve + mild treble presence compensation
    const voiceGain = ctx.createGain();
    const gainLevel = (0.28 + 1.05 * Math.pow(vNorm, 1.48)) * (0.95 + 0.25 * pitchNorm);
    // Tiny 1.5 ms de-click attack preserves crisp hammer transient without any pop
    voiceGain.gain.setValueAtTime(0.0001, now);
    voiceGain.gain.linearRampToValueAtTime(gainLevel, now + 0.0018);

    // Subtle player-perspective stereo spread on top of the natural stereo recording
    const pan = ctx.createStereoPanner();
    pan.pan.value = (pitchNorm - 0.5) * 0.26;

    src.connect(toneFilter);
    toneFilter.connect(voiceGain);
    voiceGain.connect(pan);
    pan.connect(this.compressor!);

    src.start(now, sample.onsetOffsetS);

    const voice: ActiveVoice = {
      midi,
      gain: voiceGain,
      nodes: [src],
      heldByKey: true,
      released: false,
      startTime: now,
      undamped: midi >= UNDAMPED_MIDI_THRESHOLD,
    };
    list.push(voice);
    this.voices.set(midi, list);

    src.onended = () => {
      const arr = this.voices.get(midi);
      if (!arr) return;
      const idx = arr.indexOf(voice);
      if (idx >= 0) arr.splice(idx, 1);
    };
  }

  /**
   * Warm fallback synth used ONLY during the first few hundred milliseconds
   * if a key is struck before the Salamander MP3 buffers finish decoding.
   */
  private playFallbackVoice(ctx: AudioContext, midi: number, velocityMidi: number): void {
    const now = ctx.currentTime;
    const freq = 440 * Math.pow(2, (midi - 69) / 12);
    const vNorm = Math.max(0.08, Math.min(1.0, velocityMidi / 127));
    const pitchNorm = Math.max(0, Math.min(1, (midi - 21) / 87));
    const decayS = 4.2 - 2.9 * Math.pow(pitchNorm, 0.72);
    const peakGain = (0.14 + 0.2 * Math.pow(vNorm, 1.35)) * (1.0 - 0.16 * pitchNorm);

    const voiceGain = ctx.createGain();
    voiceGain.gain.setValueAtTime(0.0001, now);
    voiceGain.gain.linearRampToValueAtTime(peakGain, now + 0.005);
    voiceGain.gain.exponentialRampToValueAtTime(Math.max(0.0008, peakGain * 0.2), now + decayS * 0.42);
    voiceGain.gain.exponentialRampToValueAtTime(0.0001, now + decayS);

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(Math.min(8500, freq * (2.2 + 5.0 * vNorm)), now);
    filter.frequency.exponentialRampToValueAtTime(Math.max(260, freq * 1.5), now + Math.min(1.4, decayS * 0.5));
    filter.Q.value = 0.6;

    const pan = ctx.createStereoPanner();
    pan.pan.value = (pitchNorm - 0.5) * 0.45;

    filter.connect(voiceGain);
    voiceGain.connect(pan);
    pan.connect(this.compressor!);

    const partials: Array<{ mult: number; detune: number; amp: number }> = [
      { mult: 1.0, detune: -1.4, amp: 0.58 },
      { mult: 1.0, detune: 1.5, amp: 0.46 },
      { mult: 2.0008, detune: 0.4, amp: 0.22 * (0.5 + 0.6 * vNorm) },
      { mult: 3.0025, detune: -0.5, amp: 0.09 * vNorm },
    ];

    const oscs: AudioScheduledSourceNode[] = [];
    for (const p of partials) {
      const f = freq * p.mult;
      if (f > ctx.sampleRate * 0.42) continue;
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(f, now);
      osc.detune.setValueAtTime(p.detune, now);
      g.gain.value = p.amp;
      osc.connect(g);
      g.connect(filter);
      osc.start(now);
      osc.stop(now + decayS + 0.12);
      oscs.push(osc);
    }

    const list = this.voices.get(midi) ?? [];
    if (list.length >= 3) {
      const oldest = list.shift();
      if (oldest) this.dampVoice(oldest, 0.04);
    }
    const voice: ActiveVoice = {
      midi,
      gain: voiceGain,
      nodes: oscs,
      heldByKey: true,
      released: false,
      startTime: now,
      undamped: midi >= UNDAMPED_MIDI_THRESHOLD,
    };
    list.push(voice);
    this.voices.set(midi, list);

    const first = oscs[0];
    if (first) {
      first.onended = () => {
        const arr = this.voices.get(midi);
        if (!arr) return;
        const idx = arr.indexOf(voice);
        if (idx >= 0) arr.splice(idx, 1);
      };
    }
  }

  noteOff(midi: number): void {
    const list = this.voices.get(midi);
    if (!list || list.length === 0) return;
    const pitchNorm = Math.max(0, Math.min(1, (midi - 21) / 87));
    // Lower strings have heavier inertia so felt dampers take slightly longer to silence them
    const damperTau = 0.088 - 0.044 * pitchNorm;
    for (const v of list) {
      v.heldByKey = false;
      if (!this.pedalDown && !v.released && !v.undamped) {
        this.dampVoice(v, damperTau);
      }
    }
  }

  setSustainPedal(down: boolean): void {
    if (this.pedalDown === down) return;
    this.pedalDown = down;

    // Sympathetic string resonance lift when sustain pedal lifts all dampers off the strings
    if (this.wetGain && this.ctx) {
      this.wetGain.gain.setTargetAtTime(
        down ? this.pedalWet : this.baseWet,
        this.ctx.currentTime,
        0.08
      );
    }

    if (!down) {
      for (const [midi, list] of this.voices.entries()) {
        const pitchNorm = Math.max(0, Math.min(1, (midi - 21) / 87));
        const damperTau = 0.095 - 0.045 * pitchNorm;
        for (const v of list) {
          if (!v.heldByKey && !v.released && !v.undamped) {
            this.dampVoice(v, damperTau);
          }
        }
      }
    }
  }

  allNotesOff(): void {
    this.pedalDown = false;
    if (this.wetGain && this.ctx) {
      this.wetGain.gain.setTargetAtTime(this.baseWet, this.ctx.currentTime, 0.04);
    }
    for (const list of this.voices.values()) {
      for (const v of list) {
        this.dampVoice(v, 0.032);
      }
    }
    this.voices.clear();
  }

  private dampVoice(voice: ActiveVoice, tauS: number): void {
    if (!this.ctx || voice.released) return;
    voice.released = true;
    const now = this.ctx.currentTime;
    const stopAfter = Math.max(0.08, tauS * 5.2);
    try {
      voice.gain.gain.cancelScheduledValues(now);
      const cur = Math.max(0.0001, voice.gain.gain.value);
      voice.gain.gain.setValueAtTime(cur, now);
      voice.gain.gain.setTargetAtTime(0.00005, now, tauS);
      for (const node of voice.nodes) {
        node.stop(now + stopAfter);
      }
    } catch {
      // Already stopped
    }
  }
}
