import AsyncState from '../components/ui/AsyncState';
import DemoBanner from '../components/ui/DemoBanner';
import PageHeader from '../components/ui/PageHeader';
import MetricsCards from '../components/analytics/MetricsCards';
import ModelComparison from '../components/analytics/ModelComparison';
import { useLoad } from '../hooks/useLoad';
import { useReveal } from '../hooks/useReveal';
import { getMetrics } from '../services/monitoringService';

export default function Analytics() {
  const { data, loading, error, reload } = useLoad(getMetrics);
  const ref = useReveal<HTMLDivElement>('.reveal', [loading]);
  return (
    <div ref={ref} className="page">
      <PageHeader title="Analytics" subtitle="How the selected model performs on held-out evaluation data." />
      <AsyncState loading={loading} error={error} onRetry={reload}>
        {data && (
          <div className="stack">
            {data.isDemo && <DemoBanner />}
            <MetricsCards metrics={data.data.metrics} />
            <div className="card reveal">
              <h2>Model comparison</h2>
              <p style={{ margin: '0 0 14px', color: 'var(--mute)', fontSize: 14 }}>Higher is better for accuracy and F1-score. Lower is better for equal error rate.</p>
              <ModelComparison rows={data.data.comparison} />
            </div>
          </div>
        )}
      </AsyncState>
    </div>
  );
}
