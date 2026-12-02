import { useState } from 'react';
import AsyncState from '../components/ui/AsyncState';
import DemoBanner from '../components/ui/DemoBanner';
import PageHeader from '../components/ui/PageHeader';
import MetricsCards from '../components/analytics/MetricsCards';
import ModelComparison from '../components/analytics/ModelComparison';
import { useLoad } from '../hooks/useLoad';
import { useReveal } from '../hooks/useReveal';
import { getPerformance } from '../services/monitoringService';

type Split = 'test' | 'dev';

export default function Analytics() {
  const { data, loading, error, reload } = useLoad(getPerformance);
  const [split, setSplit] = useState<Split>('test');
  const ref = useReveal<HTMLDivElement>('.reveal', [loading]);
  const perf = data?.data;
  const metrics = perf ? (split === 'test' ? perf.metrics : perf.dev_metrics) : null;
  return (
    <div ref={ref} className="page">
      <PageHeader title="Analytics" subtitle="How the selected model performs on held-out evaluation data." />
      <AsyncState loading={loading} error={error} onRetry={reload}>
        {data && perf && (
          <div className="stack">
            {data.isDemo && <DemoBanner />}
            <div className="seg" role="group" aria-label="Evaluation split" style={{ marginBottom: 0, alignSelf: 'start' }}>
              <button type="button" aria-pressed={split === 'test'} onClick={() => setSplit('test')}>Test</button>
              <button type="button" aria-pressed={split === 'dev'} onClick={() => setSplit('dev')}>Dev</button>
            </div>
            {split === 'test' && <p className="note">Test data includes attack types the model never saw in training, so scores are lower than on dev.</p>}
            {metrics
              ? <MetricsCards metrics={metrics} />
              : <div className="empty-state"><b>No metrics for this split</b><p>The API did not return {split} metrics.</p></div>}
            <div className="card reveal">
              <h2>Model comparison ({perf.comparison_split} split)</h2>
              <p style={{ margin: '0 0 14px', color: 'var(--mute)', fontSize: 14 }}>All three models are compared on the {perf.comparison_split} split, the only split available for each of them. Higher is better for accuracy and F1-score. Lower is better for equal error rate.</p>
              {perf.comparison.length > 0
                ? <ModelComparison rows={perf.comparison} />
                : <div className="empty-state"><b>No comparison yet</b><p>No model results have been recorded.</p></div>}
            </div>
          </div>
        )}
      </AsyncState>
    </div>
  );
}
