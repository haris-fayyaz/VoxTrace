import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { chartColors } from '../../config/theme';
import type { DriftPoint } from '../../types/monitoring';

export default function DriftChart({ data, threshold }: { data: DriftPoint[]; threshold: number }) {
  return (
    <div style={{ height: 300, color: 'var(--mute)' }} role="img" aria-label="Line chart of the drift score over time with the alert threshold">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 16, left: -12, bottom: 8 }}>
          <CartesianGrid stroke={chartColors.grid} vertical={false} />
          <XAxis dataKey="date" tick={{ fill: 'currentColor', fontSize: 12 }} />
          <YAxis tick={{ fill: 'currentColor', fontSize: 12 }} />
          <Tooltip />
          <ReferenceLine y={threshold} stroke={chartColors.danger} strokeDasharray="5 5" label={{ value: 'Threshold', fill: chartColors.danger, fontSize: 12, position: 'insideTopRight' }} />
          <Line type="monotone" dataKey="score" name="Drift score" stroke={chartColors.violet} strokeWidth={3} dot={{ r: 3 }} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
