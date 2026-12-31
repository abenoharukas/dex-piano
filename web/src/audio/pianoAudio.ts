/**
 * Pure physical-contact polyphonic Web Audio grand piano synthesizer.
 * Notes are ONLY triggered when MuJoCo's 88-key hinge joints physically cross
 * `PRESS_ANGLE_RAD` (0.026 rad) and damped when released below `RELEASE_ANGLE_RAD`
 * (0.011 rad) with physical CC64 sustain pedal damper behavior.
 */

interface ActiveVoice {
  midi: number;
  gain: GainNode;
  oscillators: OscillatorNode[];
  noiseSource?: AudioBufferSourceNode;
  heldByKey: boolean;
  released: boolean;
  startTime: number;
}

export class PhysicalPianoAudio {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private convolver: ConvolverNode | null = null;
  private dryGain: GainNode | null = null;
  private wetGain: GainNode | null = null;
  private hammerNoiseBuffer: AudioBuffer | null = null;

  private voices = new Map<number, ActiveVoice[]>();
  private pedalDown = false;
  private muted = false;
  private volume = 0.78;

  private ensureContext(): AudioContext | null {
    if (typeof window === 'undefined') return null;
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return null;
      const ctx = new AudioCtx();
      const master = ctx.createGain();
      master.gain.value = this.muted ? 0 : this.volume;

      const comp = ctx.createDynamicsCompressor();
      comp.threshold.value = -16;
      comp.knee.value = 18;
      comp.ratio.value = 4;
      comp.attack.value = 0.003;
      comp.release.value = 0.14;

      const dry = ctx.createGain();
      dry.gain.value = 0.84;
      const wet = ctx.createGain();
      wet.gain.value = 0.24;

      // Subtle studio concert-hall impulse response
      const irLen = Math.floor(ctx.sampleRate * 1.45);
      const irBuf = ctx.createBuffer(2, irLen, ctx.sampleRate);
      for (let ch = 0; ch < 2; ch++) {
        const d = irBuf.getChannelData(ch);
        let lp = 0;
        for (let i = 0; i < irLen; i++) {
          const t = i / irLen;
          const env = Math.pow(1 - t, 3.1) * (i < 420 ? i / 420 : 1);
          const n = (Math.random() * 2 - 1) * env;
          lp = lp * 0.72 + n * 0.28;
          d[i] = lp;
        }
      }
      const conv = ctx.createConvolver();
      conv.buffer = irBuf;

      // Short felt hammer thump buffer
      const hLen = Math.floor(ctx.sampleRate * 0.028);
      const hBuf = ctx.createBuffer(1, hLen, ctx.sampleRate);
      const hd = hBuf.getChannelData(0);
      for (let i = 0; i < hLen; i++) {
        hd[i] = (Math.random() * 2 - 1) * Math.exp(-i / (hLen * 0.22));
      }

      comp.connect(dry);
      comp.connect(conv);
      conv.connect(wet);
      dry.connect(master);
      wet.connect(master);
      master.connect(ctx.destination);

      this.ctx = ctx;
      this.masterGain = master;
      this.compressor = comp;
      this.convolver = conv;
      this.dryGain = dry;
      this.wetGain = wet;
      this.hammerNoiseBuffer = hBuf;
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

  noteOn(midi: number, velocityMidi: number): void {
    if (this.muted) return;
    const ctx = this.ensureContext();
    if (!ctx || !this.compressor) return;

    const now = ctx.currentTime;
    const freq = 440 * Math.pow(2, (midi - 69) / 12);
    const vNorm = Math.max(0.08, Math.min(1.0, velocityMidi / 127));

    // Register-dependent decay: bass rings longer, treble decays crisply
    const pitchNorm = Math.max(0, Math.min(1, (midi - 21) / 87));
    const decayS = 4.6 - 3.3 * Math.pow(pitchNorm, 0.72);
    const peakGain = (0.19 + 0.24 * Math.pow(vNorm, 1.35)) * (1.0 - 0.18 * pitchNorm);

    // Slight inharmonicity & warm piano string partials
    const voiceGain = ctx.createGain();
    voiceGain.gain.setValueAtTime(0.0001, now);
    voiceGain.gain.linearRampToValueAtTime(peakGain, now + 0.0045);
    voiceGain.gain.exponentialRampToValueAtTime(Math.max(0.0008, peakGain * 0.22), now + decayS * 0.42);
    voiceGain.gain.exponentialRampToValueAtTime(0.0001, now + decayS);

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    const brightHz = Math.min(12500, freq * (2.6 + 6.5 * vNorm));
    filter.frequency.setValueAtTime(brightHz, now);
    filter.frequency.exponentialRampToValueAtTime(Math.max(320, freq * 1.9), now + Math.min(1.8, decayS * 0.55));
    filter.Q.value = 0.7;

    // Gentle stereo panning across the 88-key soundboard
    const pan = ctx.createStereoPanner();
    pan.pan.value = (pitchNorm - 0.5) * 0.65;

    filter.connect(voiceGain);
    voiceGain.connect(pan);
    pan.connect(this.compressor);

    const partials: Array<{ mult: number; detune: number; amp: number; type: OscillatorType }> = [
      { mult: 1.0, detune: -1.6, amp: 0.62, type: 'triangle' },
      { mult: 1.0, detune: 1.8, amp: 0.45, type: 'sine' },
      { mult: 2.0006, detune: 0.5, amp: 0.24 * (0.6 + 0.6 * vNorm), type: 'sine' },
      { mult: 3.002, detune: -0.6, amp: 0.10 * vNorm, type: 'sine' },
      { mult: 4.006, detune: 0.9, amp: 0.045 * vNorm * vNorm, type: 'sine' },
    ];

    const oscs: OscillatorNode[] = [];
    for (const p of partials) {
      const f = freq * p.mult;
      if (f > ctx.sampleRate * 0.44) continue;
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = p.type;
      osc.frequency.setValueAtTime(f, now);
      osc.detune.setValueAtTime(p.detune, now);
      g.gain.value = p.amp;
      osc.connect(g);
      g.connect(filter);
      osc.start(now);
      osc.stop(now + decayS + 0.15);
      oscs.push(osc);
    }

    // Subtle felt hammer transient
    let noiseSource: AudioBufferSourceNode | undefined;
    if (this.hammerNoiseBuffer) {
      const ns = ctx.createBufferSource();
      ns.buffer = this.hammerNoiseBuffer;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.value = Math.min(4800, 650 + freq * 1.4);
      bp.Q.value = 1.4;
      const ng = ctx.createGain();
      ng.gain.value = 0.08 * vNorm;
      ns.connect(bp);
      bp.connect(ng);
      ng.connect(pan);
      ns.start(now);
      noiseSource = ns;
    }

    // Cap polyphony per pitch to avoid buildup on rapid repeats
    const list = this.voices.get(midi) ?? [];
    if (list.length >= 3) {
      const oldest = list.shift();
      if (oldest) this.dampVoice(oldest, 0.04);
    }
    const voice: ActiveVoice = {
      midi,
      gain: voiceGain,
      oscillators: oscs,
      noiseSource,
      heldByKey: true,
      released: false,
      startTime: now,
    };
    list.push(voice);
    this.voices.set(midi, list);

    // Cleanup on natural end
    const firstOsc = oscs[0];
    if (firstOsc) {
      firstOsc.onended = () => {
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
    for (const v of list) {
      v.heldByKey = false;
      if (!this.pedalDown && !v.released) {
        this.dampVoice(v, 0.14);
      }
    }
  }

  setSustainPedal(down: boolean): void {
    if (this.pedalDown === down) return;
    this.pedalDown = down;
    if (!down) {
      for (const list of this.voices.values()) {
        for (const v of list) {
          if (!v.heldByKey && !v.released) {
            this.dampVoice(v, 0.16);
          }
        }
      }
    }
  }

  allNotesOff(): void {
    this.pedalDown = false;
    for (const list of this.voices.values()) {
      for (const v of list) {
        this.dampVoice(v, 0.045);
      }
    }
    this.voices.clear();
  }

  private dampVoice(voice: ActiveVoice, releaseS: number): void {
    if (!this.ctx || voice.released) return;
    voice.released = true;
    const now = this.ctx.currentTime;
    try {
      voice.gain.gain.cancelScheduledValues(now);
      const cur = Math.max(0.0001, voice.gain.gain.value);
      voice.gain.gain.setValueAtTime(cur, now);
      voice.gain.gain.exponentialRampToValueAtTime(0.0001, now + releaseS);
      for (const osc of voice.oscillators) {
        osc.stop(now + releaseS + 0.02);
      }
    } catch {
      // Already stopped
    }
  }
}
