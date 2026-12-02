import type { DriftStatus } from '../../types/monitoring';

export default function DriftOverview({ d }: { d: DriftStatus }) {
  return (
    <div className="card">
      <h2>Monitoring history</h2>
      <div style={{ overflowX: 'auto', marginTop: 10 }}>
        <table className="tbl">
          <thead><tr><th>Period</th><th>Drift score</th><th>Against threshold ({d.threshold})</th></tr></thead>
          <tbody>
            {[...d.history].reverse().map((p) => (
              <tr key={p.date}><td>{p.date}</td><td style={{ fontFamily: 'ui-monospace,monospace' }}>{p.score.toFixed(2)}</td><td>{p.score > d.threshold ? 'Above' : 'Within'}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
