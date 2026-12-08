import { useEffect, useRef } from 'react';
import { AlertTriangle, CheckCircle2 } from 'lucide-react';
import { prefersReducedMotion } from '../../animations/animationConfig';
import { pulseAlert } from '../../animations/dashboardAnimations';
import type { DriftStatus } from '../../types/monitoring';
import Badge from '../ui/Badge';

const RETRAIN = {
  idle: 'No retraining scheduled',
  pending: 'Retraining pending',
  evaluating: 'Candidate model under evaluation',
  promoted: 'New model promoted',
  rolled_back: 'Candidate rolled back',
};

export default function MonitoringStatus({ d }: { d: DriftStatus }) {
  const alert = d.status === 'drift_detected';
  const collecting = d.status === 'insufficient_data';
  const badge = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    if (!alert || prefersReducedMotion() || !badge.current) return;
    const t = pulseAlert(badge.current);
    return () => { t.kill(); };
  }, [alert]);

  const stats: [string, string][] = [
    ['Reference samples', d.reference_samples.toLocaleString()],
    ['Incoming samples', d.incoming_samples.toLocaleString()],
    ['Highest feature PSI', d.max_psi != null ? d.max_psi.toFixed(3) : '—'],
    ['Model version', d.model_version],
    ['Last checked', d.last_checked ? new Date(d.last_checked).toLocaleString() : '—'],
    ['Retraining', RETRAIN[d.retraining]],
  ];
  return (
    <div className="card">
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
        {alert ? <AlertTriangle className="i" style={{ fontSize: 24, color: '#E65C75' }} /> : <CheckCircle2 className="i" style={{ fontSize: 24, color: '#12B98A' }} />}
        <h2 style={{ margin: 0 }}>Drift status</h2>
        <span ref={badge} style={{ display: 'inline-block' }}><Badge t={alert ? 'bad' : collecting ? 'info' : 'ok'}>{alert ? 'Drift detected' : collecting ? 'Collecting data' : 'Stable'}</Badge></span>
      </div>
      <dl style={{ margin: '14px 0 0' }}>
        {stats.map(([k, v]) => <div className="kv" key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
      </dl>
    </div>
  );
}
