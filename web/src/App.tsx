import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  Camera,
  ChevronRight,
  Cpu,
  Disc,
  Eye,
  EyeOff,
  Music,
  Orbit,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Upload,
  Volume2,
  VolumeX,
  Zap,
} from 'lucide-react';
import { MujocoThreeViewport } from './mujoco/threeScene';
import { PhysicalPianoAudio, type PianoAudioStatus } from './audio/pianoAudio';
import {
  PIANO_CAMERA_PRESETS,
  PianoSimEngine,
  type PianoCatalogItem,
  type PianoTelemetry,
} from './piano/pianoEngine';
import {
  BAODING_CAMERA_PRESETS,
  BaodingSimEngine,
  type BaodingCatalogItem,
  type BaodingTelemetry,
} from './baoding/baodingEngine';
import { MIDI_TO_META } from './piano/constants';
import { JointControlPanel } from './components/JointControlPanel';
import { PianoKeyboardBar } from './components/PianoKeyboardBar';

type DemoMode = 'piano' | 'baoding';

const KEYBOARD_MIDI_MAP: Record<string, number> = {
  a: 60, // C4
  w: 61,
  s: 62,
  e: 63,
  d: 64,
  f: 65,
  t: 66,
  g: 67,
  y: 68,
  h: 69,
  u: 70,
  j: 71,
  k: 72, // C5
};

const SPEED_OPTIONS = [0.5, 0.75, 1.0, 1.25];

function fmtTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${rem.toString().padStart(2, '0')}`;
}

export const App: React.FC = () => {
  const viewportHostRef = useRef<HTMLDivElement | null>(null);
  const viewportRef = useRef<MujocoThreeViewport | null>(null);
  const audioRef = useRef<PhysicalPianoAudio | null>(null);
  const pianoEngineRef = useRef<PianoSimEngine | null>(null);
  const baodingEngineRef = useRef<BaodingSimEngine | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [mode, setMode] = useState<DemoMode>('piano');
  const [drawerOpen, setDrawerOpen] = useState(true);
  const [jointPanelOpen, setJointPanelOpen] = useState(true);
  const [muted, setMuted] = useState(false);
  const [audioStatus, setAudioStatus] = useState<PianoAudioStatus>('loading');
  const [speed, setSpeed] = useState(1.0);
  const [loading, setLoading] = useState<{ active: boolean; pct: number; text: string }>({
    active: true,
    pct: 0,
    text: 'Booting MuJoCo 4.2 WASM...',
  });
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [pianoCatalog, setPianoCatalog] = useState<PianoCatalogItem[]>([]);
  const [selectedPieceId, setSelectedPieceId] = useState<string>('chiquitita_abba');
  const [pianoTelem, setPianoTelem] = useState<PianoTelemetry>({
    simTimeS: 0,
    durationS: 332.92,
    playing: true,
    pieceTitle: 'ABBA《Chiquitita》 · Chiquitita',
    pieceMode: 'repertoire',
    struckNotesCount: 0,
    targetNotesCount: 2112,
    rawMidiNoteCount: 2333,
    hasActionJudge: true,
    matchedHitsCount: 0,
    dueTargetsCount: 0,
    falseStrikesCount: 0,
    meanOnsetErrorMs: null,
    activeKeys: [],
    pedalEngaged: false,
    rightWristMm: [0, 0, 10],
    leftWristMm: [0, 0, 10],
    realtimeRatio: 1.0,
    stribeckJoints: 44,
    activeCameraId: PIANO_CAMERA_PRESETS[0].id,
    actuatorMetas: [],
    actuatorSnapshot: null,
  });

  const [baodingCatalog, setBaodingCatalog] = useState<BaodingCatalogItem[]>([]);
  const [selectedBaodingId, setSelectedBaodingId] = useState<string>('30x30_closed_loop');
  const [baodingTelem, setBaodingTelem] = useState<BaodingTelemetry>({
    simTimeS: 0,
    durationS: 26.0,
    playing: true,
    diameterA: 30,
    diameterB: 30,
    massAG: 11.0,
    massBG: 11.0,
    netAngleDeg: 0,
    completedLaps: 0,
    mode: 'SETTLE',
    controllerType: 'closed_loop',
    dropped: false,
    dropReason: '',
    autoOrbit: true,
    transparentFingers: false,
    missedCmdCount: 0,
    realtimeRatio: 1.0,
    actuatorMetas: [],
    actuatorSnapshot: null,
  });

  // Unlock Web Audio on first user gesture
  useEffect(() => {
    const unlock = () => audioRef.current?.unlock();
    window.addEventListener('pointerdown', unlock, { once: true });
    window.addEventListener('keydown', unlock, { once: true });
    return () => {
      window.removeEventListener('pointerdown', unlock);
      window.removeEventListener('keydown', unlock);
    };
  }, []);

  // Load catalogs once
  useEffect(() => {
    fetch('sim/piano/catalog.json')
      .then((r) => r.json())
      .then((items: PianoCatalogItem[]) => setPianoCatalog(items))
      .catch((e) => console.error('Failed to load piano catalog', e));

    fetch('sim/baoding/catalog.json')
      .then((r) => r.json())
      .then((items: BaodingCatalogItem[]) => setBaodingCatalog(items))
      .catch((e) => console.error('Failed to load baoding catalog', e));
  }, []);

  // Initialize Three.js viewport & Web Audio singleton
  useEffect(() => {
    if (!viewportHostRef.current) return;
    const vp = new MujocoThreeViewport(viewportHostRef.current);
    const audio = new PhysicalPianoAudio();
    const unsubAudio = audio.onStatusChange(setAudioStatus);
    viewportRef.current = vp;
    audioRef.current = audio;

    return () => {
      unsubAudio();
      pianoEngineRef.current?.dispose();
      baodingEngineRef.current?.dispose();
      pianoEngineRef.current = null;
      baodingEngineRef.current = null;
      vp.dispose();
      viewportRef.current = null;
    };
  }, []);

  // Mount/unmount active MuJoCo WASM simulation engine when mode switches
  useEffect(() => {
    let cancelled = false;
    const vp = viewportRef.current;
    const audio = audioRef.current;
    if (!vp || !audio) return;

    // Tear down previous engine cleanly
    pianoEngineRef.current?.dispose();
    baodingEngineRef.current?.dispose();
    pianoEngineRef.current = null;
    baodingEngineRef.current = null;
    setErrorMsg(null);
    setLoading({ active: true, pct: 4, text: 'Preparing MuJoCo 4.2 WASM scene...' });

    const boot = async () => {
      try {
        if (mode === 'piano') {
          const engine = new PianoSimEngine(vp, audio, (t) => {
            if (!cancelled) setPianoTelem(t);
          });
          pianoEngineRef.current = engine;
          await engine.init((pct, text) => {
            if (!cancelled) setLoading({ active: true, pct, text });
          });
          if (cancelled) return;
          engine.setSpeed(speed);

          const list =
            pianoCatalog.length > 0
              ? pianoCatalog
              : ((await fetch('sim/piano/catalog.json').then((r) => r.json())) as PianoCatalogItem[]);
          const target = list.find((p) => p.id === selectedPieceId) ?? list[0];
          if (target) {
            setSelectedPieceId(target.id);
            await engine.loadCatalogPiece(target);
          }
          if (cancelled) return;
          engine.startLoop();
          setLoading({ active: false, pct: 100, text: 'Ready' });
        } else {
          const engine = new BaodingSimEngine(vp, (t) => {
            if (!cancelled) setBaodingTelem(t);
          });
          baodingEngineRef.current = engine;
          await engine.init((pct, text) => {
            if (!cancelled) setLoading({ active: true, pct, text });
          });
          if (cancelled) return;
          engine.setSpeed(speed);

          const list =
            baodingCatalog.length > 0
              ? baodingCatalog
              : ((await fetch('sim/baoding/catalog.json').then((r) => r.json())) as BaodingCatalogItem[]);
          const target = list.find((p) => p.id === selectedBaodingId) ?? list[0];
          if (target) {
            setSelectedBaodingId(target.id);
            await engine.loadDiameterPair(target);
          }
          if (cancelled) return;
          engine.startLoop();
          setLoading({ active: false, pct: 100, text: 'Ready' });
        }
      } catch (err) {
        if (!cancelled) {
          console.error(err);
          setErrorMsg(err instanceof Error ? err.message : String(err));
          setLoading({ active: false, pct: 0, text: 'Error' });
        }
      }
    };

    void boot();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode]);

  const handleTogglePlay = useCallback(() => {
    if (mode === 'piano') {
      pianoEngineRef.current?.setPlaying(!pianoTelem.playing);
    } else {
      baodingEngineRef.current?.setPlaying(!baodingTelem.playing);
    }
  }, [mode, pianoTelem.playing, baodingTelem.playing]);

  const handleRestart = useCallback(() => {
    if (mode === 'piano') pianoEngineRef.current?.restart();
    else baodingEngineRef.current?.replay();
  }, [mode]);

  const handleSpeedChange = useCallback((s: number) => {
    setSpeed(s);
    pianoEngineRef.current?.setSpeed(s);
    baodingEngineRef.current?.setSpeed(s);
  }, []);

  const handleSelectPiece = useCallback(async (item: PianoCatalogItem) => {
    setSelectedPieceId(item.id);
    setErrorMsg(null);
    audioRef.current?.unlock();
    await pianoEngineRef.current?.loadCatalogPiece(item);
  }, []);

  const handleSeekBarClick = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
      if (pianoTelem.durationS <= 0) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
      pianoEngineRef.current?.seekTo(ratio * pianoTelem.durationS);
    },
    [pianoTelem.durationS]
  );

  const handleSelectBaoding = useCallback(async (item: BaodingCatalogItem) => {
    setSelectedBaodingId(item.id);
    setLoading({ active: true, pct: 65, text: `Rebuilding wooden spheres (${item.label})...` });
    try {
      await baodingEngineRef.current?.loadDiameterPair(item);
    } finally {
      setLoading({ active: false, pct: 100, text: 'Ready' });
    }
  }, []);

  const handleMidiUpload = useCallback(async (file: File) => {
    try {
      setErrorMsg(null);
      audioRef.current?.unlock();
      const buf = await file.arrayBuffer();
      pianoEngineRef.current?.loadCustomMidi(file.name, buf);
      setSelectedPieceId('__custom__');
    } catch (err) {
      setErrorMsg(`MIDI 解析失败: ${err instanceof Error ? err.message : String(err)}`);
    }
  }, []);

  const handleToggleMute = useCallback(() => {
    const next = !muted;
    setMuted(next);
    audioRef.current?.setMuted(next);
  }, [muted]);

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.code === 'Space') {
        e.preventDefault();
        handleTogglePlay();
        return;
      }
      const k = e.key.toLowerCase();
      if (k === 'r') {
        handleRestart();
        return;
      }
      if (mode === 'baoding') {
        if (k === 'o') baodingEngineRef.current?.toggleAutoOrbit();
        else if (k === 't') baodingEngineRef.current?.toggleTransparency();
        else if (k === 'd') baodingEngineRef.current?.injectLatencyDrop();
      } else if (mode === 'piano') {
        const midi = KEYBOARD_MIDI_MAP[k];
        if (midi !== undefined && !e.repeat) {
          pianoEngineRef.current?.strikeInteractiveKey(midi);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mode, handleTogglePlay, handleRestart]);

  const isPlaying = mode === 'piano' ? pianoTelem.playing : baodingTelem.playing;
  const rtPct = Math.round((mode === 'piano' ? pianoTelem.realtimeRatio : baodingTelem.realtimeRatio) * 100);
  const pianoProgress =
    pianoTelem.durationS > 0 ? Math.min(100, (pianoTelem.simTimeS / pianoTelem.durationS) * 100) : 0;
  const baodingProgress =
    baodingTelem.durationS > 0 ? Math.min(100, (baodingTelem.simTimeS / baodingTelem.durationS) * 100) : 0;
  const featuredBaoding = baodingCatalog.filter((b) => b.featured);
  const activeCatalogPiece = pianoCatalog.find((p) => p.id === selectedPieceId);
  const zeroShotCount = pianoCatalog.filter((p) => p.zeroShot).length;
  const rehearsedCount = pianoCatalog.length - zeroShotCount;
  const liveRecallPct =
    pianoTelem.hasActionJudge && pianoTelem.dueTargetsCount > 0
      ? Math.round((pianoTelem.matchedHitsCount / pianoTelem.dueTargetsCount) * 1000) / 10
      : null;

  return (
    <div
      className="app-shell"
      onDragOver={(e) => {
        if (mode === 'piano') e.preventDefault();
      }}
      onDrop={(e) => {
        if (mode !== 'piano') return;
        e.preventDefault();
        const file = e.dataTransfer.files?.[0];
        if (file && /\.(mid|midi)$/i.test(file.name)) {
          void handleMidiUpload(file);
        }
      }}
    >
      {/* Full-bleed Three.js + MuJoCo WASM canvas */}
      <div ref={viewportHostRef} className="viewport-stage" />

      {/* Top Architectural Header */}
      <header className="top-bar">
        <div className="brand-card">
          <div className="brand-emblem">
            <Cpu size={18} />
          </div>
          <div className="brand-titles">
            <div className="brand-title-row">
              <span className="brand-name">Heuristic DexHand</span>
              <span className="brand-zh">启发式灵巧手</span>
            </div>
            <div className="brand-sub">Unitree Dex5-S · MuJoCo 4.2 WASM · Zero Neural Nets · 50 Hz Closed-Loop</div>
          </div>
        </div>

        <nav className="mode-switcher" aria-label="Simulation mode">
          <button
            type="button"
            className={`mode-btn${mode === 'piano' ? ' active' : ''}`}
            onClick={() => setMode('piano')}
          >
            <Music size={15} />
            <span>88 键双手钢琴</span>
          </button>
          <button
            type="button"
            className={`mode-btn${mode === 'baoding' ? ' active' : ''}`}
            onClick={() => setMode('baoding')}
          >
            <Disc size={15} />
            <span>单手盘双球</span>
          </button>
        </nav>

        <div className="top-actions">
          <div className="status-pill" title="Browser local CPU MuJoCo WASM physics">
            <span
              className={`live-dot${
                mode === 'baoding' && baodingTelem.dropped ? ' danger' : !isPlaying ? ' paused' : ''
              }`}
            />
            <span>WASM {rtPct}% RT</span>
          </div>

          {mode === 'piano' && (
            <button
              type="button"
              className={`icon-btn${!muted ? ' accent' : ''}`}
              onClick={handleToggleMute}
              title={
                muted
                  ? '开启 Yamaha C5 真实三角钢琴采样音效 (Salamander Grand Piano)'
                  : audioStatus === 'sampled'
                    ? 'Yamaha C5 真实三角钢琴采样已就绪 · 点击静音'
                    : audioStatus === 'loading'
                      ? '正在加载 Yamaha C5 三角钢琴采样...'
                      : '合成器回退模式 · 点击静音'
              }
            >
              {muted ? <VolumeX size={16} /> : <Volume2 size={16} />}
              <span>
                {muted
                  ? '静音'
                  : audioStatus === 'sampled'
                    ? '三角钢琴'
                    : audioStatus === 'loading'
                      ? '加载音色'
                      : '音效'}
              </span>
            </button>
          )}

          <button
            type="button"
            className={`icon-btn${jointPanelOpen ? ' accent' : ''}`}
            onClick={() => setJointPanelOpen((v) => !v)}
            title={jointPanelOpen ? '收起 MuJoCo 关节与控制状态面板' : '展开 MuJoCo 关节与控制状态面板'}
          >
            <Activity size={15} />
            <span>关节 / Control</span>
          </button>

          <button
            type="button"
            className="icon-btn"
            onClick={() => setDrawerOpen((v) => !v)}
            title={drawerOpen ? '收起控制面板' : '展开控制面板'}
          >
            {drawerOpen ? <ChevronRight size={16} /> : <SlidersHorizontal size={16} />}
            <span>{drawerOpen ? '收起' : '控制台'}</span>
          </button>
        </div>
      </header>

      {/* Live MuJoCo Joint State & Actuator Control Monitor (Right Dock, matching Python Control Panel) */}
      <JointControlPanel
        mode={mode}
        open={jointPanelOpen}
        solo={!drawerOpen}
        metas={mode === 'piano' ? pianoTelem.actuatorMetas : baodingTelem.actuatorMetas}
        snapshot={mode === 'piano' ? pianoTelem.actuatorSnapshot : baodingTelem.actuatorSnapshot}
        onClose={() => setJointPanelOpen(false)}
      />

      {/* Right Floating Precision Inspector */}
      <aside className={`inspector${mode === 'baoding' ? ' baoding-height' : ''}${drawerOpen ? '' : ' collapsed'}`}>
        <div className="inspector-scroll">
          {errorMsg && (
            <div
              style={{
                padding: '9px 11px',
                borderRadius: 9,
                background: 'rgba(226, 93, 93, 0.14)',
                border: '1px solid rgba(226, 93, 93, 0.45)',
                color: '#f5a1a1',
                fontSize: 12,
              }}
            >
              {errorMsg}
            </div>
          )}

          {mode === 'piano' ? (
            <>
              {/* Piano Transport */}
              <div className="section-block">
                <div className="section-header">
                  <span className="section-label">Performance Transport</span>
                  <span className="section-meta">
                    {fmtTime(pianoTelem.simTimeS)} / {fmtTime(pianoTelem.durationS)}
                  </span>
                </div>

                <div className="transport-card">
                  <div className="now-playing-row">
                    <div className="now-playing-title">{pianoTelem.pieceTitle}</div>
                    <span
                      className={`mode-tag ${
                        pianoTelem.pieceMode === 'zero_shot' || pianoTelem.pieceMode === 'custom_midi'
                          ? 'zeroshot'
                          : 'rehearsed'
                      }`}
                    >
                      {pianoTelem.pieceMode === 'zero_shot' || pianoTelem.pieceMode === 'custom_midi'
                        ? '零预训泛化'
                        : pianoTelem.pieceMode === 'interactive'
                          ? '实时交互'
                          : '预排练轨迹'}
                    </span>
                  </div>
                  <div
                    className="progress-track seekable"
                    onClick={handleSeekBarClick}
                    title="点击任意位置跳转播放进度"
                  >
                    <div className="progress-fill" style={{ width: `${pianoProgress}%` }} />
                  </div>
                  {activeCatalogPiece?.sections && activeCatalogPiece.sections.length > 0 && (
                    <div className="section-jumps">
                      {activeCatalogPiece.sections.map((sec) => (
                        <button
                          key={sec.label}
                          type="button"
                          className="section-jump-btn"
                          onClick={() => pianoEngineRef.current?.seekTo(sec.timeS)}
                        >
                          {sec.label}
                        </button>
                      ))}
                    </div>
                  )}
                  <div className="transport-row">
                    <div className="btn-group">
                      <button type="button" className="ctrl-btn primary" onClick={handleTogglePlay}>
                        {pianoTelem.playing ? <Pause size={14} /> : <Play size={14} />}
                        <span>{pianoTelem.playing ? '暂停' : '演奏'}</span>
                      </button>
                      <button type="button" className="ctrl-btn" onClick={handleRestart} title="从头重奏 (R)">
                        <RotateCcw size={14} />
                      </button>
                    </div>
                    <div className="speed-pills">
                      {SPEED_OPTIONS.map((s) => (
                        <button
                          key={s}
                          type="button"
                          className={`speed-pill${speed === s ? ' active' : ''}`}
                          onClick={() => handleSpeedChange(s)}
                        >
                          {s}×
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </div>

              {/* Showcase Repertoire */}
              <div className="section-block">
                <div className="section-header">
                  <span className="section-label">Piano Repertoire</span>
                  <span className="section-meta">
                    {zeroShotCount > 0
                      ? `${zeroShotCount} 零预训 · ${rehearsedCount} 预排练`
                      : `${pianoCatalog.length} 首`}
                  </span>
                </div>

                <div className="repertoire-list">
                  {pianoCatalog.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      className={`piece-item${item.zeroShot ? ' zeroshot-item' : ''}${
                        selectedPieceId === item.id ? ' active' : ''
                      }`}
                      onClick={() => void handleSelectPiece(item)}
                    >
                      <div className="piece-top">
                        <span className="piece-name">
                          {item.titleZh} · {item.title}
                        </span>
                        <span className={`piece-badge${item.zeroShot ? ' zeroshot' : ''}`}>
                          {item.badge}
                        </span>
                      </div>
                      <div className="piece-sub">
                        <span>
                          {item.composer} ·{' '}
                          {item.rawMidiNoteCount && item.rawMidiNoteCount !== item.noteCount
                            ? `${item.rawMidiNoteCount} 原谱 → ${item.noteCount} 规划音`
                            : `${item.noteCount} 音`}
                        </span>
                        <span className="hand-tags">
                          {item.hands.includes('left') && <span className="tag-l">L</span>}
                          {item.hands.includes('right') && <span className="tag-r">R</span>}
                          {item.hasPedal && <span className="tag-p">PED</span>}
                        </span>
                      </div>
                    </button>
                  ))}
                </div>

                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".mid,.midi"
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) void handleMidiUpload(file);
                    e.target.value = '';
                  }}
                />
                <button
                  type="button"
                  className="upload-box"
                  onClick={() => fileInputRef.current?.click()}
                >
                  <Upload size={14} />
                  <span>上传 / 拖入任意 .mid 乐谱（纯前端规划）</span>
                </button>
              </div>

              {/* Camera Presets */}
              <div className="section-block">
                <div className="section-header">
                  <span className="section-label">Camera Views</span>
                  <Camera size={12} color="var(--text-muted)" />
                </div>
                <div className="preset-grid">
                  {PIANO_CAMERA_PRESETS.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      className={`preset-btn${pianoTelem.activeCameraId === p.id ? ' active' : ''}`}
                      onClick={() => pianoEngineRef.current?.setCameraPreset(p.id)}
                    >
                      {p.labelZh}
                    </button>
                  ))}
                </div>
              </div>

              {/* Live Physics Telemetry */}
              <div className="section-block">
                <div className="section-header">
                  <span className="section-label">Physical Telemetry</span>
                  <span className="section-meta">Stribeck {pianoTelem.stribeckJoints} DoF</span>
                </div>
                <div className="telemetry-grid">
                  {pianoTelem.hasActionJudge ? (
                    <>
                      <div className="metric-card">
                        <span className="metric-label">Matched Hits (±180ms)</span>
                        <span className="metric-val jade">
                          {pianoTelem.matchedHitsCount}/{pianoTelem.dueTargetsCount}
                          {liveRecallPct !== null ? ` (${liveRecallPct.toFixed(1)}%)` : ''}
                        </span>
                      </div>
                      <div className="metric-card">
                        <span className="metric-label">Mis-Strikes · MAE</span>
                        <span className="metric-val brass">
                          {pianoTelem.falseStrikesCount} 误触 ·{' '}
                          {pianoTelem.meanOnsetErrorMs !== null ? `${pianoTelem.meanOnsetErrorMs}ms` : '—'}
                        </span>
                      </div>
                    </>
                  ) : null}
                  <div className="metric-card">
                    <span className="metric-label">Physical Strikes</span>
                    <span className="metric-val brass">
                      {pianoTelem.struckNotesCount} / {pianoTelem.targetNotesCount}
                    </span>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">Active Keys</span>
                    <span className="metric-val">
                      {pianoTelem.activeKeys.length > 0
                        ? pianoTelem.activeKeys
                            .slice(0, 3)
                            .map((m) => MIDI_TO_META.get(m)?.displayName ?? m)
                            .join(' ')
                        : '—'}
                    </span>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">Right Rail (mm)</span>
                    <span className="metric-val" style={{ fontSize: 11.5 }}>
                      {pianoTelem.rightWristMm[0]}, {pianoTelem.rightWristMm[1]}, {pianoTelem.rightWristMm[2]}
                    </span>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">Left Rail (mm)</span>
                    <span className="metric-val" style={{ fontSize: 11.5 }}>
                      {pianoTelem.leftWristMm[0]}, {pianoTelem.leftWristMm[1]}, {pianoTelem.leftWristMm[2]}
                    </span>
                  </div>
                </div>
              </div>
            </>
          ) : (
            <>
              {/* Baoding Hero Telemetry Dial */}
              <div className="section-block">
                <div className="section-header">
                  <span className="section-label">Planar Lap Judge</span>
                  <span className="section-meta">
                    {baodingTelem.simTimeS.toFixed(1)}s / {baodingTelem.durationS.toFixed(1)}s
                  </span>
                </div>
                <div className="baoding-hero-card">
                  <div>
                    <div className="metric-label" style={{ marginBottom: 4 }}>
                      NET ROTATION ANGLE
                    </div>
                    <div className="baoding-angle">{baodingTelem.netAngleDeg.toFixed(1)}°</div>
                  </div>
                  <div className="baoding-laps">
                    <span className="baoding-lap-num">{baodingTelem.completedLaps} 整圈</span>
                    <span
                      className={`metric-val ${baodingTelem.dropped ? 'danger' : 'jade'}`}
                      style={{ fontSize: 11 }}
                    >
                      {baodingTelem.dropped ? 'DROPPED' : baodingTelem.mode}
                    </span>
                  </div>
                </div>
                <div className="progress-track">
                  <div className="progress-fill" style={{ width: `${baodingProgress}%` }} />
                </div>
                {baodingTelem.dropped && (
                  <div style={{ fontSize: 11, color: '#f49797', fontFamily: 'var(--font-mono)' }}>
                    {baodingTelem.dropReason}
                  </div>
                )}
              </div>

              {/* Baoding Transport & Inspection */}
              <div className="section-block">
                <div className="section-header">
                  <span className="section-label">Simulation Controls</span>
                  <span className="section-meta">Fixed Wrist · 22 DoF</span>
                </div>
                <div className="transport-card">
                  <div className="transport-row">
                    <div className="btn-group">
                      <button type="button" className="ctrl-btn primary" onClick={handleTogglePlay}>
                        {baodingTelem.playing ? <Pause size={14} /> : <Play size={14} />}
                        <span>{baodingTelem.playing ? '暂停' : '继续'}</span>
                      </button>
                      <button type="button" className="ctrl-btn" onClick={handleRestart} title="重播 (R)">
                        <RotateCcw size={14} />
                      </button>
                    </div>
                    <div className="speed-pills">
                      {SPEED_OPTIONS.map((s) => (
                        <button
                          key={s}
                          type="button"
                          className={`speed-pill${speed === s ? ' active' : ''}`}
                          onClick={() => handleSpeedChange(s)}
                        >
                          {s}×
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="btn-group" style={{ width: '100%' }}>
                    <button
                      type="button"
                      className={`ctrl-btn${baodingTelem.autoOrbit ? ' active' : ''}`}
                      style={{ flex: 1 }}
                      onClick={() => baodingEngineRef.current?.toggleAutoOrbit()}
                      title="环绕镜头开关 (O)"
                    >
                      <Orbit size={14} />
                      <span>环绕 (O)</span>
                    </button>
                    <button
                      type="button"
                      className={`ctrl-btn${baodingTelem.transparentFingers ? ' active' : ''}`}
                      style={{ flex: 1 }}
                      onClick={() => baodingEngineRef.current?.toggleTransparency()}
                      title="切换手指半透明 (T)"
                    >
                      {baodingTelem.transparentFingers ? <EyeOff size={14} /> : <Eye size={14} />}
                      <span>透视 (T)</span>
                    </button>
                  </div>

                  <button
                    type="button"
                    className="ctrl-btn warn"
                    style={{ width: '100%' }}
                    onClick={() => baodingEngineRef.current?.injectLatencyDrop()}
                    title="模拟漏执行一帧 20ms 手指指令 (D)"
                  >
                    <Zap size={14} />
                    <span>注入 20ms 延迟丢帧 (D) · 已注入 {baodingTelem.missedCmdCount}</span>
                  </button>
                </div>
              </div>

              {/* Verified Ball Diameter Pairs */}
              <div className="section-block">
                <div className="section-header">
                  <span className="section-label">Ball Diameters (20–50 mm)</span>
                  <span className="section-meta">{baodingCatalog.length} 组验证</span>
                </div>
                <div className="diameter-grid">
                  {featuredBaoding.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      className={`diameter-btn${selectedBaodingId === item.id ? ' active' : ''}`}
                      onClick={() => void handleSelectBaoding(item)}
                      title={item.label}
                    >
                      {item.controller === 'closed_loop' ? `${item.diameterA}mm 闭环` : `${item.diameterA}×${item.diameterB}`}
                    </button>
                  ))}
                </div>
                <select
                  className="diameter-select"
                  value={selectedBaodingId}
                  onChange={(e) => {
                    const hit = baodingCatalog.find((b) => b.id === e.target.value);
                    if (hit) void handleSelectBaoding(hit);
                  }}
                >
                  {baodingCatalog.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.label} ({item.durationS}s)
                    </option>
                  ))}
                </select>
              </div>

              {/* Baoding Camera Presets */}
              <div className="section-block">
                <div className="section-header">
                  <span className="section-label">Camera Views</span>
                  <Camera size={12} color="var(--text-muted)" />
                </div>
                <div className="preset-grid three">
                  {BAODING_CAMERA_PRESETS.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      className="preset-btn"
                      onClick={() => baodingEngineRef.current?.setCameraPreset(p.id)}
                    >
                      {p.labelZh}
                    </button>
                  ))}
                </div>
              </div>

              {/* Physical Ball Specs */}
              <div className="section-block">
                <div className="section-header">
                  <span className="section-label">Free-Body Ball Specs</span>
                  <span className="section-meta">780 kg/m³ Wood</span>
                </div>
                <div className="telemetry-grid">
                  <div className="metric-card">
                    <span className="metric-label">Ball A (Amber)</span>
                    <span className="metric-val brass">
                      {baodingTelem.diameterA} mm · {baodingTelem.massAG.toFixed(1)} g
                    </span>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">Ball B (Cobalt)</span>
                    <span className="metric-val" style={{ color: 'var(--accent-cerulean)' }}>
                      {baodingTelem.diameterB} mm · {baodingTelem.massBG.toFixed(1)} g
                    </span>
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      </aside>

      {/* Subtle Bottom-Left Camera Controls Hint */}
      <div className={`stage-hint${mode === 'baoding' ? ' baoding' : ''}`}>
        左键旋转 · 右键平移 · 滚轮缩放 · Space 暂停 · R 重播
      </div>

      {/* Bottom 88-Key Physical Keyboard Strip (Piano Mode) */}
      {mode === 'piano' && (
        <PianoKeyboardBar
          activeKeys={pianoTelem.activeKeys}
          pedalEngaged={pianoTelem.pedalEngaged}
          onStrikeKey={(midi) => pianoEngineRef.current?.strikeInteractiveKey(midi)}
        />
      )}

      {/* Fullscreen Loading Overlay */}
      {loading.active && (
        <div className="loading-overlay">
          <div className="loading-card">
            <div className="loading-title">Heuristic DexHand · 启发式灵巧手</div>
            <div className="loading-sub">{loading.text}</div>
            <div className="loading-bar">
              <div className="loading-bar-fill" style={{ width: `${loading.pct}%` }} />
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
