import { useMemo } from 'react';
import { CartesianGrid, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts';
import { chartColors } from '../../config/theme';
import type { PredictionLabel, WindowResult } from '../../types/prediction';
import { fmtTime } from '../../utils/format';

interface Props {
  windows: WindowResult[];
  threshold: number;
  analysedSeconds: number;
  currentTime: number;
  onSeek: (seconds: number) => void;
}

interface Point { x: number; y: number; start: number; end: number; pred: PredictionLabel }

const colorOf = (p: PredictionLabel) => (p === 'spoof' ? chartColors.danger : chartColors.success);
const labelOf = (p: PredictionLabel) => (p === 'spoof' ? 'Spoof' : 'Bona fide');

function Tip({ active, payload }: { active?: boolean; payload?: { payload: Point }[] }) {
  const pt = active && payload?.length ? payload[0].payload : null;
  if (!pt) return null;
  return (
    <div className="seg-tip">
      <b>{fmtTime(pt.start)}–{fmtTime(pt.end)}</b>
      <span>Score {pt.y.toFixed(2)} · {labelOf(pt.pred)}</span>
    </div>
  );
}

// Each dot is a real button: keyboard focusable, with a larger invisible hit area.
function Dot({ cx, cy, payload, onSeek }: { cx?: number; cy?: number; payload?: Point; onSeek: (s: number) => void }) {
  if (cx === undefined || cy === undefined || !payload) return null;
  const go = () => onSeek(payload.start);
  return (
    <g
      role="button"
      tabIndex={0}
      aria-label={`Jump to ${fmtTime(payload.start)}, score ${payload.y.toFixed(2)}, ${labelOf(payload.pred)}`}
      onClick={go}
      onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } }}
      style={{ cursor: 'pointer', outline: 'none' }}
    >
      <circle cx={cx} cy={cy} r={11} fill="transparent" />
      <circle cx={cx} cy={cy} r={5} fill={colorOf(payload.pred)} stroke="#fff" strokeWidth={1.5} />
    </g>
  );
}

export default function SegmentTimeline({ windows, threshold, analysedSeconds, currentTime, onSeek }: Props) {
  const points = useMemo<Point[]>(
    () => windows.map((w) => ({ x: (w.start_seconds + w.end_seconds) / 2, y: w.spoof_score, start: w.start_seconds, end: w.end_seconds, pred: w.prediction })),
    [windows],
  );
  const flagged = windows.filter((w) => w.prediction === 'spoof').length;

  if (windows.length <= 1) {
    return <p className="seg-note">Short recording: analysed as a single segment.</p>;
  }

  return (
    <div>
      <div className="seg-head">
        <span className={`badge-s ${flagged > 0 ? 'b-bad' : 'b-ok'}`}>{flagged} of {windows.length} segments flagged</span>
        <small>Select a point to jump to that segment.</small>
      </div>
      <div className="seg-chart" role="group" aria-label="Spoof score for each 4 second segment, with the decision threshold">
        <ResponsiveContainer width="100%" height={140}>
          <ScatterChart margin={{ top: 8, right: 10, left: -18, bottom: 0 }}>
            <CartesianGrid stroke={chartColors.grid} vertical={false} />
            <XAxis type="number" dataKey="x" domain={[0, Math.max(analysedSeconds, 1)]} tickFormatter={(v: number) => `${Math.round(v)}s`} tick={{ fill: 'currentColor', fontSize: 11 }} />
            <YAxis type="number" dataKey="y" domain={[0, 1]} ticks={[0, 0.5, 1]} tick={{ fill: 'currentColor', fontSize: 11 }} />
            <Tooltip cursor={false} content={<Tip />} />
            <ReferenceLine y={threshold} stroke={chartColors.violet} strokeDasharray="4 4" label={{ value: threshold.toFixed(2), fill: chartColors.violet, fontSize: 10, position: 'insideTopRight' }} />
            {currentTime > 0 && <ReferenceLine x={currentTime} stroke="currentColor" strokeOpacity={0.35} />}
            <Scatter data={points} shape={(props: any) => <Dot {...props} onSeek={onSeek} />} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
