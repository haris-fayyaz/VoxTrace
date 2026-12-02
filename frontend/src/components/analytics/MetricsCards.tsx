import type { ModelMetrics } from '../../types/monitoring';
import { pct } from '../../utils/format';

export default function MetricsCards({ metrics }: { metrics: ModelMetrics }) {
  const items: [string, string, string?][] = [
    ['Accuracy', pct(metrics.accuracy)],
    ['Precision', pct(metrics.precision)],
    ['Recall', pct(metrics.recall)],
    ['F1-score', pct(metrics.f1)],
    ['Equal Error Rate', pct(metrics.eer), 'Lower is better'],
    ['Inference latency', `${metrics.latency_ms} ms`, 'Per recording'],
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
