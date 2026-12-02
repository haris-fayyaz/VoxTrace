import type { StatsResponse } from '../../types/monitoring';

const ms = (v: number | null) => (v === null ? 'n/a' : `${Math.round(v)} ms`);

export default function RequestStatsCard({ s }: { s: StatsResponse }) {
  const since = new Date(s.since);
  const sinceText = Number.isNaN(since.getTime()) ? s.since : since.toLocaleString();
  const items: [string, string][] = [
    ['Requests', s.requests_total.toLocaleString()],
    ['Error rate', `${(s.error_rate * 100).toFixed(1)}%`],
    ['Latency p50', ms(s.latency_ms_p50)],
    ['Latency p95', ms(s.latency_ms_p95)],
  ];
  return (
    <div className="card">
      <h2>Request statistics</h2>
      <p style={{ margin: 0, color: 'var(--mute)', fontSize: 13.5 }}>Since {sinceText}</p>
      <div className="grid4">
        {items.map(([k, v]) => <div className="stat" key={k}><p>{k}</p><b>{v}</b></div>)}
      </div>
    </div>
  );
}
