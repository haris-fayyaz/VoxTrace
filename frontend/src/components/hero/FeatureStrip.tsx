import { BarChart3, CloudUpload, ShieldCheck, Zap } from 'lucide-react';
import { useReveal } from '../../hooks/useReveal';

// `planned: true` shows a small "Planned" tag so the page never claims something that is not built yet.
const ITEMS = [
  { icon: ShieldCheck, title: 'Segment-Level Detection', sub: '4-second windows', planned: false },
  { icon: Zap, title: 'Latency Tracking', sub: 'p50 and p95 per request', planned: false },
  { icon: CloudUpload, title: 'AWS Deployment', sub: 'for Scalability', planned: true },
  { icon: BarChart3, title: 'MLflow Tracking', sub: 'for Transparency', planned: true },
];

export default function FeatureStrip() {
  const ref = useReveal<HTMLElement>('.feat');
  return (
    <section ref={ref} className="features" aria-label="Features">
      {ITEMS.map(({ icon: Icon, title, sub, planned }, i) => (
        <div key={title} className="feat">
          <span className="ic" style={{ '--d': `${-i}s` } as React.CSSProperties}><Icon className="i" /></span>
          <div><b>{title}{planned && <span className="planned">Planned</span>}</b><small>{sub}</small></div>
        </div>
      ))}
    </section>
  );
}
