import React, { useMemo, useState } from 'react';
import { Activity, ChevronRight } from 'lucide-react';
import type { ActuatorMeta, ActuatorSnapshot } from '../mujoco/actuatorTelemetry';

interface JointControlPanelProps {
  mode: 'piano' | 'baoding';
  open: boolean;
  solo?: boolean;
  metas: readonly ActuatorMeta[];
  snapshot: ActuatorSnapshot | null;
  onClose: () => void;
}

type PianoFilter = 'all' | 'right' | 'left' | 'rail_pedal';
type BaodingFilter = 'all' | 'thumb' | 'index_mid' | 'ring_lit';

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function fmtVal(v: number, isSlide: boolean): string {
  if (isSlide) {
    const mm = Math.round(v * 1000);
    return `${mm >= 0 ? '+' : ''}${mm}`;
  }
  return `${v >= 0 ? '+' : ''}${v.toFixed(2)}`;
}

export const JointControlPanel: React.FC<JointControlPanelProps> = React.memo(
  ({ mode, open, solo = false, metas, snapshot, onClose }) => {
    const [pianoFilter, setPianoFilter] = useState<PianoFilter>('all');
    const [baodingFilter, setBaodingFilter] = useState<BaodingFilter>('all');

    const filteredIndices = useMemo(() => {
      const out: number[] = [];
      for (let i = 0; i < metas.length; i++) {
        const m = metas[i];
        if (mode === 'piano') {
          if (pianoFilter === 'right' && m.group !== 'right_rail' && m.group !== 'right_hand') {
            continue;
          }
          if (pianoFilter === 'left' && m.group !== 'left_rail' && m.group !== 'left_hand') {
            continue;
          }
          if (
            pianoFilter === 'rail_pedal' &&
            m.group !== 'right_rail' &&
            m.group !== 'left_rail' &&
            m.group !== 'pedal'
          ) {
            continue;
          }
        } else {
          if (baodingFilter === 'thumb' && m.finger !== 'thumb') continue;
          if (baodingFilter === 'index_mid' && m.finger !== 'index' && m.finger !== 'middle') {
            continue;
          }
          if (baodingFilter === 'ring_lit' && m.finger !== 'ring' && m.finger !== 'little') {
            continue;
          }
        }
        out.push(i);
      }
      return out;
    }, [metas, mode, pianoFilter, baodingFilter]);

    const totalActuators = metas.length || (mode === 'piano' ? 51 : 22);
    const ncon = snapshot?.ncon ?? 0;
    const torqueSum = snapshot?.handTorqueSumNm ?? 0;
    const maxErr = snapshot?.maxHandTrackErrRad ?? 0;
    const activeCount = snapshot?.activeCount ?? 0;

    return (
      <aside
        className={`joint-panel${mode === 'baoding' ? ' baoding-height' : ''}${
          solo ? ' solo' : ''
        }${open ? '' : ' collapsed'}`}
        aria-label="MuJoCo Joint and Control Monitor"
      >
        <div className="joint-panel-head">
          <div className="joint-head-title">
            <Activity size={13} className="joint-pulse-icon" />
            <span>JOINT &amp; CONTROL</span>
            <span className="joint-head-badge">{totalActuators} DoF · 50Hz PD</span>
          </div>
          <button
            type="button"
            className="joint-close-btn"
            onClick={onClose}
            title="收起关节与控制面板"
          >
            <ChevronRight size={14} />
          </button>
        </div>

        {/* Live MuJoCo Solver Proof Strip */}
        <div className="joint-solver-strip">
          <div className="solver-cell">
            <span className="solver-lbl">3D CONTACTS</span>
            <span className={`solver-val${ncon > 0 ? ' jade' : ''}`}>{ncon} pts</span>
          </div>
          <div className="solver-cell">
            <span className="solver-lbl">HAND Σ|τ|</span>
            <span className="solver-val brass">{torqueSum.toFixed(2)} N·m</span>
          </div>
          <div className="solver-cell">
            <span className="solver-lbl">MAX |u−q|</span>
            <span className="solver-val cerulean">{maxErr.toFixed(2)} rad</span>
          </div>
          <div className="solver-cell">
            <span className="solver-lbl">ACTIVE DOF</span>
            <span className="solver-val">
              {activeCount}/{totalActuators}
            </span>
          </div>
        </div>

        {/* Group Filter Tabs */}
        <div className="joint-filter-bar">
          {mode === 'piano' ? (
            <>
              <button
                type="button"
                className={`joint-filter-btn${pianoFilter === 'all' ? ' active' : ''}`}
                onClick={() => setPianoFilter('all')}
              >
                全部 ({totalActuators})
              </button>
              <button
                type="button"
                className={`joint-filter-btn${pianoFilter === 'right' ? ' active' : ''}`}
                onClick={() => setPianoFilter('right')}
              >
                右手 R (25)
              </button>
              <button
                type="button"
                className={`joint-filter-btn${pianoFilter === 'left' ? ' active' : ''}`}
                onClick={() => setPianoFilter('left')}
              >
                左手 L (25)
              </button>
              <button
                type="button"
                className={`joint-filter-btn${pianoFilter === 'rail_pedal' ? ' active' : ''}`}
                onClick={() => setPianoFilter('rail_pedal')}
              >
                导轨/踏板
              </button>
            </>
          ) : (
            <>
              <button
                type="button"
                className={`joint-filter-btn${baodingFilter === 'all' ? ' active' : ''}`}
                onClick={() => setBaodingFilter('all')}
              >
                全部 ({totalActuators})
              </button>
              <button
                type="button"
                className={`joint-filter-btn${baodingFilter === 'thumb' ? ' active' : ''}`}
                onClick={() => setBaodingFilter('thumb')}
              >
                拇指 (5)
              </button>
              <button
                type="button"
                className={`joint-filter-btn${baodingFilter === 'index_mid' ? ' active' : ''}`}
                onClick={() => setBaodingFilter('index_mid')}
              >
                食/中指 (8)
              </button>
              <button
                type="button"
                className={`joint-filter-btn${baodingFilter === 'ring_lit' ? ' active' : ''}`}
                onClick={() => setBaodingFilter('ring_lit')}
              >
                无名/小 (9)
              </button>
            </>
          )}
        </div>

        {/* Column Header Legend */}
        <div className="joint-col-legend">
          <span>ACTUATOR (rad / mm)</span>
          <span className="legend-bars">
            <i className="leg-bar" /> qpos
            <i className="leg-tick" /> ctrl
          </span>
          <span className="legend-nums">qpos / ctrl</span>
        </div>

        {/* Live 51-Actuator Rows (matching Python render_control_video.py) */}
        <div className="joint-rows-scroll">
          {filteredIndices.map((idx) => {
            const m = metas[idx];
            const q = snapshot ? snapshot.qpos[idx] : 0;
            const u = snapshot ? snapshot.ctrl[idx] : 0;
            const v = snapshot ? snapshot.qvel[idx] : 0;
            const span = Math.max(1e-6, m.hi - m.lo);
            const qPct = clamp01((q - m.lo) / span) * 100;
            const uPct = clamp01((u - m.lo) / span) * 100;
            const err = Math.abs(u - q);
            const isMoving = m.isSlide
              ? Math.abs(v) > 0.008 || err > 0.002
              : Math.abs(v) > 0.06 || err > 0.025;

            const toneClass =
              m.group === 'pedal' || m.group === 'right_rail' || m.group === 'left_rail'
                ? 'brass'
                : m.group === 'left_hand'
                  ? 'jade'
                  : 'cerulean';

            return (
              <div
                key={m.actuatorName}
                className={`joint-row ${toneClass}${isMoving ? ' moving' : ''}`}
              >
                <span className="joint-name" title={`${m.jointName} (kp=${m.kp})`}>
                  <i className="joint-dot" />
                  {m.shortName}
                </span>
                <div className="joint-slider-track">
                  <div className={`joint-qpos-fill ${toneClass}`} style={{ width: `${qPct}%` }} />
                  <div className="joint-ctrl-tick" style={{ left: `${uPct}%` }} />
                </div>
                <span className="joint-num">
                  <span className="jn-q">{fmtVal(q, m.isSlide)}</span>
                  <span className="jn-sep">/</span>
                  <span className="jn-u">{fmtVal(u, m.isSlide)}</span>
                </span>
              </div>
            );
          })}
        </div>
      </aside>
    );
  }
);
