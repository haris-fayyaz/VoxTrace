import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { chartColors } from '../../config/theme';
import type { ModelComparisonRow } from '../../types/monitoring';

export default function ModelComparison({ rows }: { rows: ModelComparisonRow[] }) {
  return (
    <div style={{ height: 320, color: 'var(--mute)' }} role="img" aria-label="Bar chart comparing accuracy, F1-score and equal error rate across models">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ top: 8, right: 8, left: -8, bottom: 8 }}>
          <CartesianGrid stroke={chartColors.grid} vertical={false} />
          <XAxis dataKey="model" tick={{ fill: 'currentColor', fontSize: 12 }} />
          <YAxis domain={[0, 1]} tick={{ fill: 'currentColor', fontSize: 12 }} />
          <Tooltip />
          <Legend />
          <Bar dataKey="accuracy" name="Accuracy" fill={chartColors.violet} radius={[6, 6, 0, 0]} />
          <Bar dataKey="f1" name="F1-score" fill={chartColors.blue} radius={[6, 6, 0, 0]} />
          <Bar dataKey="eer" name="EER (lower is better)" fill={chartColors.cyan} radius={[6, 6, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
