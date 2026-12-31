import React, { useMemo } from 'react';
import { KEY_METAS } from '../piano/constants';

interface PianoKeyboardBarProps {
  activeKeys: number[];
  pedalEngaged: boolean;
  onStrikeKey: (midi: number) => void;
}

export const PianoKeyboardBar: React.FC<PianoKeyboardBarProps> = ({
  activeKeys,
  pedalEngaged,
  onStrikeKey,
}) => {
  const activeSet = useMemo(() => new Set(activeKeys), [activeKeys]);
  const whiteKeys = useMemo(() => KEY_METAS.filter((k) => !k.isBlack), []);
  const blackKeys = useMemo(() => KEY_METAS.filter((k) => k.isBlack), []);
  const totalWhites = whiteKeys.length; // 52

  return (
    <div className="keyboard-dock" aria-label="88-key physical piano strip">
      <div className="keyboard-dock-header">
        <div className="keyboard-hint">
          <span>88 键实时物理触键（点击任意琴键或按 A–K 键，机械手实时滑移物理击键）</span>
          <span className="kbd-chip">A0–C8</span>
        </div>
        <div className="keyboard-hint">
          <span style={{ color: pedalEngaged ? 'var(--accent-brass)' : 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
            CC64 SUSTAIN: {pedalEngaged ? 'ENGAGED' : 'OFF'}
          </span>
        </div>
      </div>

      <div className="piano-strip">
        {whiteKeys.map((k) => {
          const isDown = activeSet.has(k.midi);
          const showLabel = k.midi % 12 === 0; // C1..C8
          return (
            <button
              key={k.midi}
              type="button"
              className={`white-key-btn${isDown ? ' active' : ''}`}
              title={`${k.displayName} (MIDI ${k.midi})`}
              onMouseDown={(e) => {
                e.preventDefault();
                onStrikeKey(k.midi);
              }}
            >
              {showLabel && <span className="white-key-label">{k.displayName}</span>}
            </button>
          );
        })}

        {blackKeys.map((k) => {
          const isDown = activeSet.has(k.midi);
          const widthPct = (0.62 / totalWhites) * 100;
          const leftPct = (k.whiteIndex / totalWhites) * 100 - widthPct / 2;
          return (
            <button
              key={k.midi}
              type="button"
              className={`black-key-btn${isDown ? ' active' : ''}`}
              style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
              title={`${k.displayName} (MIDI ${k.midi})`}
              onMouseDown={(e) => {
                e.preventDefault();
                onStrikeKey(k.midi);
              }}
            />
          );
        })}
      </div>
    </div>
  );
};
