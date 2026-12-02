import AsyncState from '../components/ui/AsyncState';
import DemoBanner from '../components/ui/DemoBanner';
import PageHeader from '../components/ui/PageHeader';
import DriftChart from '../components/monitoring/DriftChart';
import DriftOverview from '../components/monitoring/DriftOverview';
import MonitoringStatus from '../components/monitoring/MonitoringStatus';
import { useLoad } from '../hooks/useLoad';
import { useReveal } from '../hooks/useReveal';
import { getDrift } from '../services/monitoringService';

export default function Monitoring() {
  const { data, loading, error, reload } = useLoad(getDrift);
  const ref = useReveal<HTMLDivElement>('.reveal', [loading]);
  return (
    <div ref={ref} className="page">
      <PageHeader title="Drift Monitoring" subtitle="Compares newly received audio with the fixed reference sample the model was trained on." />
      <AsyncState loading={loading} error={error} onRetry={reload}>
        {data && (
          <div className="stack">
            {data.isDemo && <DemoBanner />}
            <div className="reveal"><MonitoringStatus d={data.data} /></div>
            <div className="card reveal"><h2>Drift score over time</h2><DriftChart data={data.data.history} threshold={data.data.threshold} /></div>
            <div className="reveal"><DriftOverview d={data.data} /></div>
            <div className="card reveal" style={{ color: 'var(--mute)', fontSize: 14, lineHeight: 1.65 }}>
              <h2 style={{ color: 'var(--ink)' }}>Reading this page</h2>
              <p style={{ margin: 0 }}>The reference data is a fixed sample of the original training distribution. Incoming data is newly received audio. A drift alert means the incoming distribution has changed. It does not by itself prove that predictions are wrong. A retrained model is only promoted to production after it passes evaluation checks.</p>
            </div>
          </div>
        )}
      </AsyncState>
    </div>
  );
}
