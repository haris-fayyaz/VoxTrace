import type { ModelMetrics } from '../../types/monitoring';
import { pct } from '../../utils/format';

export default function MetricsCards({ metrics }: { metrics: ModelMetrics }) {
  const latency = metrics.latency_ms;
  const items: [string, string, string?][] = [
    ['Accuracy', pct(metrics.accuracy)],
    ['Precision (spoof class)', pct(metrics.precision)],
    ['Recall (spoof class)', pct(metrics.recall)],
    ['F1-score', pct(metrics.f1)],
    ['Equal Error Rate', pct(metrics.eer), 'Lower is better'],
    ['Median latency', latency === null ? 'n/a' : `${Math.round(latency)} ms`, latency === null ? 'Not measured yet' : 'Per recording'],
  ];
  return (
    <div className="grid3">
      {items.map(([label, value, note]) => (
        <div key={label} className="card stat reveal">
          <p>{label}</p><b>{value}</b>{note && <small>{note}</small>}
        </div>
      ))}
    </div>
  );
}
